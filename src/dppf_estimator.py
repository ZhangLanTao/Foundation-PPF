"""
DPPF (Deep Point Pair Feature) Estimator
"""

import os
from os.path import join
import time
import math
import warnings
import faiss
from tqdm import tqdm
import cv2
import open3d as o3d
import numpy as np
import colorama
from sklearn.cluster import DBSCAN
from colorama import Back, Style
from utils import structs
from utils import pointcloud_util
from utils import misc
from utils import json_util
from utils import image_util
from utils import geometry_util
from utils.FoundationModel import DINO_FeatureExtractor


colorama.init(autoreset=True)

PATCH_PF_TYPE = "concat"  # "diff" or "concat"
PATCH_PF_DISTANCE_METRIC = faiss.METRIC_L2  #  faiss.METRIC_INNER_PRODUCT    faiss.METRIC_L2


class Voter:
    def __init__(self):
        self.accumulator_poxyz = []
        self.accumulator_T = []

    def add(self, vote: np.ndarray, T=None):
        po, px, py, pz = vote
        nx = px - po
        ny = py - po
        nz = pz - po
        px = po + 100 * nx
        py = po + 100 * ny
        pz = po + 100 * nz
        self.accumulator_poxyz.append(np.hstack([po, px, py, pz]))
        if T is not None:
            self.accumulator_T.append(T)

    def get_vote_result(self, n_top=1):
        results = []

        if self.accumulator_poxyz is None or len(self.accumulator_poxyz) == 0:
            return results

        self.accumulator_poxyz = np.array(self.accumulator_poxyz)

        clustering = DBSCAN(eps=60, min_samples=5).fit(self.accumulator_poxyz)

        unique_labels, counts = np.unique(
            clustering.labels_[clustering.labels_ != -1], return_counts=True
        )
        sorted_labels = unique_labels[np.argsort(counts)[::-1]]

        if len(sorted_labels) == 0:
            return results

        for i in range(min(n_top, len(sorted_labels))):
            label_i = sorted_labels[i]
            ind = clustering.labels_ == label_i

            oxyz_data = self.accumulator_poxyz[ind]
            mean_oxyz = oxyz_data.mean(axis=0)

            t = mean_oxyz[:3]

            x = mean_oxyz[3:6] - t
            x /= np.linalg.norm(x)

            y = mean_oxyz[6:9] - t
            y /= np.linalg.norm(y)

            z = np.cross(x, y)
            z /= np.linalg.norm(z)

            y = np.cross(z, x)
            y /= np.linalg.norm(y)

            T = np.eye(4)
            T[:3, 0] = x
            T[:3, 1] = y
            T[:3, 2] = z
            T[:3, 3] = t

            results.append(T)
        return results


class DPPFEstimator:
    """main class for DPPF estimator"""

    def __init__(self, cfg):
        print("Init DPPF estimator: ", cfg.__module__)

        self.config = cfg
        self.obj_id = None
        self.test_frame = None

        self.templates = []
        self.tempalte_cls_tokens = []

        self.patch_pair_inds = []
        self.patch_pfs = []  # patch pair features
        self.patch_pf_lut = None

        self.point_pair_inds = []  # point pair indexes (in 2d)
        self.point_pairs_3d = []  # template point pairs (in 3d)
        self.point_pfs = []  # point pair features
        self.point_pf_luts = []

        self.feature_extractor = DINO_FeatureExtractor(cfg.model_version, [cfg.use_layer])
        print("Feature extractor: DINOv2")

        self.time_recorder = misc.time_recorder()

    def __get_patch_pair_indexes(
        self, patch_mask: np.ndarray = None, height: int = 0, width: int = 0, template_number=None
    ) -> np.ndarray:
        """Sample a series of point pair indices from mask array or a specified size.
        Args:
            mask (np.ndarray): 1 for valid, pair are sampled from valid points
            neighbor_mode (int, optional): 8/12 neighbor. Defaults to 8.
        Returns:
            np.ndarray: N x 4, each row is a pair index (row1, col1, row2, col2)
            if template_number > 0, return Nx5, the first column is the template number
        """
        assert (patch_mask is not None) + (
            height > 0 and width > 0
        ) == 1, "Usage: either mask or (h,w) should be provided, not both"

        if patch_mask is not None:
            height, width = patch_mask.shape[:2]

        neighbor_bias = None
        if self.config.patch_neighbor_mode == 8:
            neighbor_bias = np.array([[0, 1], [0, -1], [1, 0], [-1, 0], [1, 1], [1, -1], [-1, 1], [-1, -1]])
        elif self.config.patch_neighbor_mode == 12:
            neighbor_bias = np.array(
                [[0, 1], [0, -1], [1, 0], [-1, 0], [1, 1], [1, -1], [-1, 1], [-1, -1], [0, 2], [0, -2], [2, 0], [-2, 0]]
            )

        p1_index_ij = np.meshgrid(range(height), range(width), indexing="ij")
        p1_index_ij = np.dstack(p1_index_ij).reshape(-1, 2)  # (height*width, 2) indexes
        if patch_mask is not None:
            p1_index_ij = p1_index_ij[patch_mask[p1_index_ij[:, 0], p1_index_ij[:, 1]] > 0]

        result = []
        for p in p1_index_ij:
            neighbors = p + neighbor_bias
            neighbors = neighbors[
                (neighbors[:, 0] >= 0) & (neighbors[:, 0] < height) & (neighbors[:, 1] >= 0) & (neighbors[:, 1] < width)
            ]
            if patch_mask is not None:
                neighbors = neighbors[patch_mask[neighbors[:, 0], neighbors[:, 1]] > 0]
            pairs = np.concatenate([np.tile(p, (neighbors.shape[0], 1)), neighbors], axis=1)
            if template_number is not None:
                pairs = np.insert(pairs, 0, template_number, axis=1).astype(np.uint8)
            result.append(pairs)

        if len(result) == 0:
            return None
        return np.concatenate(result, axis=0)

    def __get_point_pair_indexes_bias(self, patch_size: int, sample_step: int = 1) -> np.ndarray:
        """
        From two patches with the top-left corner at (0, 0), combine any two points to obtain point pair indices.
        Adding the offset of the top-left corner will allow for easy calculation of the actual point pair indices.
        Returns:
            np.ndarray: N x 4, Each row represents the offset of a point pair's indices (b11 b12 b21 b22)
            Add the top-left corner coordinates of the patch to get final points,
            P1 = P1 + [b11, b12], P2 = P2 + [b21, b22]
        """
        grid = [i for i in range(0, patch_size, sample_step)]
        mesh_grid = np.meshgrid(grid, grid, indexing="ij")
        mesh_grid = np.dstack(mesh_grid).reshape(-1, 2).astype(np.uint8)  # (height*width, 2) indexes

        num_points = len(mesh_grid)
        bias1 = np.repeat(mesh_grid, num_points, axis=0)
        bias2 = np.tile(mesh_grid, (num_points, 1))
        return np.concatenate([bias1, bias2], axis=1)

    def __load_templates_from_dir(self, obj_id, skip=1):
        """
        Load templates from directory, example:
        -- lmo
            -- obj_id,
                -- depth
                -- mask
                -- coordinate_in_model_frame
                -- normal_in_model_frame
                -- rgb
            -- config.json
            -- metadata.json
        -- ......
        """
        print(f"[info]  Load templates for object {obj_id}.")
        self.templates: list[structs.ObjectTemplate] = []
        self.tempalte_rotations = []
        template_tdir = self.config.template_tdir
        template_tpath = self.config.template_tpath
        if "dino" in self.config.model_version:
            feat_name = "DINO_feature"
        else:
            raise NotImplementedError

        meta_data = json_util.load_json(join(template_tdir.format(obj_id=obj_id), "metadata.json"))
        num_templates = len(meta_data)
        print(f"[info]  Total {num_templates} templates.")
        print(f"[info]  Load every {skip} templates.")
        for i in tqdm(range(0, num_templates, skip), desc="Load Template"):
            rgb_path = template_tpath.format(obj_id=obj_id, category="rgb", im_id=i, suffix='', ext="png")
            depth_path = template_tpath.format(obj_id=obj_id, category="depth", im_id=i, suffix='', ext="npy")
            mask_path = template_tpath.format(obj_id=obj_id, category="mask", im_id=i, suffix='', ext="png")
            coordinate_path = template_tpath.format(
                obj_id=obj_id, category="coordinate_in_model_frame", im_id=i, suffix='', ext="npy"
            )
            normal_path = template_tpath.format(
                obj_id=obj_id, category="normal_in_model_frame", im_id=i, suffix='', ext="npy"
            )

            cls_token_path = template_tpath.format(
                obj_id=obj_id, category=feat_name, im_id=i, suffix=f'_cls_token_layer{self.config.use_layer}', ext="npy"
            )

            patch_token_path = template_tpath.format(
                obj_id=obj_id,
                category=feat_name,
                im_id=i,
                suffix=f'_patch_token_layer{self.config.use_layer}',
                ext="npy",
            )

            template = structs.ObjectTemplate(
                rgb_path,
                depth_path,
                mask_path,
                coordinate_path,
                normal_path,
                cls_token_path,
                patch_token_path,
            )
            template.cls_token /= np.linalg.norm(template.cls_token)
            self.templates.append(template)

            rotation_i = np.array(meta_data[i]['cameras']['T_WorldFromCamera'])[:3, :3].T
            self.tempalte_rotations.append(rotation_i)
        print("[info]  Loaded.")

    def __process_template(self):
        """load template data and get patch pair and point pair features, and point pairs, save cache if needed"""
        patch_size = self.config.patch_size

        ''' To record memory usage
        mem_size_patch_pair_features = 0
        mem_size_point_pairs = 0
        mem_size_point_pair_features = 0'''
        point_pair_indexes_bias = self.__get_point_pair_indexes_bias(
            patch_size, sample_step=self.config.point_pair_sample_step_template
        )

        cnt = 0

        for template in tqdm(self.templates, desc="Process Template"):
            self.tempalte_cls_tokens.append(template.cls_token)
            # caution !!!!!!! maybe strange behavior
            # mask_sub = cv2.resize(template.mask, template.feature.shape[1::-1], cv2.INTER_AREA)
            mask_sub = image_util.down_sample(template.mask, patch_size)
            _, mask_sub = cv2.threshold(mask_sub, 50, 255, cv2.THRESH_BINARY)

            patch_pair_inds = self.__get_patch_pair_indexes(patch_mask=mask_sub, template_number=cnt)
            self.patch_pair_inds.append(patch_pair_inds)

            # F = F1 - F2 or F = [F1, F2], calcualted in calc_patch_pf
            patch_pfs = self.calc_patch_pf(
                template.patch_token[patch_pair_inds[:, 1], patch_pair_inds[:, 2]],
                template.patch_token[patch_pair_inds[:, 3], patch_pair_inds[:, 4]],
                feature_type=PATCH_PF_TYPE,
            )
            self.patch_pfs.append(patch_pfs)
            # mem_size_patch_pair_features += patch_pair_features.nbytes
            for patch_pair_ind in patch_pair_inds:
                point_pair_inds = patch_pair_ind[1:5].astype(np.uint16) * patch_size + point_pair_indexes_bias
                valid_mask1 = template.mask[point_pair_inds[:, 0], point_pair_inds[:, 1]]
                valid_mask2 = template.mask[point_pair_inds[:, 2], point_pair_inds[:, 3]]
                valid_mask = (valid_mask1 > 0) & (valid_mask2 > 0)
                point_pair_inds = point_pair_inds[valid_mask]

                # point_pairs is N x 12 (x1 y1 z1 x2 y2 z2, nx1, ny1, nz1, nx2, ny2, nz2)
                point_pairs = np.hstack(
                    (
                        template.coordinate[point_pair_inds[:, 0], point_pair_inds[:, 1]],
                        template.coordinate[point_pair_inds[:, 2], point_pair_inds[:, 3]],
                        template.normal[point_pair_inds[:, 0], point_pair_inds[:, 1]],
                        template.normal[point_pair_inds[:, 2], point_pair_inds[:, 3]],
                    )
                ).astype(np.float32)
                self.point_pair_inds.append(point_pair_inds)
                self.point_pairs_3d.append(point_pairs)
                self.point_pfs.append(self.calc_point_pf(point_pairs))
            cnt += 1

        self.patch_pfs = np.concatenate(self.patch_pfs, axis=0)
        self.patch_pair_inds = np.concatenate(self.patch_pair_inds, axis=0)


    def __init_lut(self):
        """Init faiss indexes for patch pair / point pair features."""
        # faiss.IndexFlatL2(self.patch_pfs.shape[1])
        self.patch_pf_lut = faiss.IndexFlat(self.patch_pfs.shape[1], PATCH_PF_DISTANCE_METRIC)
        assert self.patch_pfs.dtype == np.float32
        self.patch_pf_lut.add(self.patch_pfs)
        print("patch_pair_feature_lut.ntotal: ", self.patch_pf_lut.ntotal)

        assert len(self.point_pfs) == self.patch_pfs.shape[0]
        self.point_pf_luts = [faiss.IndexFlat(3, faiss.METRIC_L1) for i in range(len(self.point_pfs))]
        self.point_pf_distances = []
        for i, point_pf in tqdm(enumerate(self.point_pfs), desc="Init point_pair_feature_luts"):
            assert point_pf[1].dtype == np.float32
            self.point_pf_luts[i].add(point_pf[1])  # [d, [f2, f3, f4]], use f2, f3, f4 for lut

    def calc_point_pf(self, point_pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate the PPF (Point Pair Feature) features.
        The input normals should be already normalized.
        """
        assert point_pairs.shape[1] == 12  # N x 12  [[p1, p2, n1, n2],...]
        p1 = point_pairs[:, :3]
        p2 = point_pairs[:, 3:6]
        n1 = point_pairs[:, 6:9]
        n2 = point_pairs[:, 9:12]

        p1p2 = p2 - p1
        distance = np.linalg.norm(p1p2, axis=1)

        # save old settings
        old_settings = np.seterr(all='ignore')

        # np arccos could be Nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            f2 = np.arccos(np.sum(p1p2 * n1, axis=1) / distance)
            f3 = np.arccos(np.sum(p1p2 * n2, axis=1) / distance)
            f4 = np.arccos(np.sum(n1 * n2, axis=1))
        # restore the previous settings
        np.seterr(**old_settings)

        return distance[:, None], np.concatenate(
            [f2[:, None], f3[:, None], f4[:, None]], axis=1
        )  # d is used to filter out invalid pairs

    def calc_patch_pf(self, F1, F2, feature_type="diff"):
        if feature_type == "diff":
            # F1 - F2
            patch_pfs = F1 - F2
        elif feature_type == "concat":
            # concat F1, F2
            patch_pfs = np.concatenate([F1, F2], axis=1)
        patch_pfs = patch_pfs / np.linalg.norm(patch_pfs, axis=1)[:, np.newaxis]
        return patch_pfs

    def init_object(self, obj_id):
        """read template data and prepare features"""
        self.obj_id = obj_id

        obj_info = self.config.bop_models_info[str(obj_id)]
        self.obj_diameter = obj_info['diameter']

        model_path = self.config.model_tpath.format(obj_id=self.obj_id)

        self.model_pcd = o3d.io.read_point_cloud(model_path)

        # Features and other data
        self.__load_templates_from_dir(self.obj_id, skip=self.config.load_template_skip)

        print("[info]  Processing templates.")
        self.tempalte_cls_tokens = []
        self.patch_pair_inds = []
        self.patch_pfs = []
        self.point_pair_inds = []
        self.point_pairs_3d = []
        self.point_pfs = []
        self.__process_template()
        self.__init_lut()

    def init_test_frame(self, color, depth, camera_K, frame_info=None):
        # 1) 有效深度掩码
        mask = depth != 0

        # 2) 用 mask 生成只包含有效点的点云（确保点数与有效像素一致）
        pcd = pointcloud_util.depth_to_pointcloud(depth, camera_K, color, mask=mask, depth_trunc=None)

        # 3) 法向估计（仅在有效点上进行）
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=10, max_nn=20))
        pcd.orient_normals_towards_camera_location()

        # 4) 取有效点的结果（1D：长度=有效像素数）
        pts_valid = np.asarray(pcd.points)  # (N_valid, 3)
        nrm_valid = np.asarray(pcd.normals)  # (N_valid, 3)

        # 5) 将结果散回到 depth/color 的 2D 网格（避免直接 reshape）
        H, W = depth.shape[:2]
        coordinate = np.zeros((H, W, 3), dtype=pts_valid.dtype)
        normal = np.zeros((H, W, 3), dtype=nrm_valid.dtype)

        valid_indices = np.where(mask)  # (idx_y, idx_x)，长度为 N_valid
        coordinate[valid_indices] = pts_valid
        normal[valid_indices] = nrm_valid

        # iio.imwrite("output/this_test_frame_color.png", color)
        # iio.imwrite("output/this_test_frame_depth.png", depth)
        # o3d.io.write_point_cloud("output/this_test_frame.ply", pcd)
        self.test_frame = structs.TestFrame()
        self.test_frame.color = color
        self.test_frame.depth = depth
        self.test_frame.pcd = pcd
        self.test_frame.coordinate = coordinate
        self.test_frame.normal = normal

    def match_patch_pairs(self, cropped_test_frame: structs.TestFrame):
        """
        Extract and match patch pair features, then use point pair features to get final pose.
        Args:
            box (list[]): [h1, h2, w1, w2]
        Returns:
            query_patch_pairs : np.ndarray N*4 (row1, col1, row2, col2)
            matched_template_patch_pair_inds : np.ndarray N (index of lut)
        """
        patch_size = self.config.patch_size
        mask_down = image_util.down_sample(cropped_test_frame.rgb_mask, patch_size) > 150

        # get all query patch pair features
        # return: N x 1024 array
        query_patch_pairs = self.__get_patch_pair_indexes(patch_mask=mask_down)
        if query_patch_pairs is None:
            print("No valid patch pair found")
            return None, None, None
        query_patch_pair_features = self.calc_patch_pf(
            cropped_test_frame.feature[query_patch_pairs[:, 0], query_patch_pairs[:, 1]],
            cropped_test_frame.feature[query_patch_pairs[:, 2], query_patch_pairs[:, 3]],
            feature_type=PATCH_PF_TYPE,
        )

        # search for the best patch pair match
        feature_distance, matched_template_patch_pair_inds = self.patch_pf_lut.search(query_patch_pair_features, 1)
        matched_template_patch_pair_inds = matched_template_patch_pair_inds.flatten()
        feature_distance = feature_distance.flatten()

        return query_patch_pairs, matched_template_patch_pair_inds, feature_distance

    def match_point_pairs(
        self, query_patch_pair, matched_template_patch_pair_ind, cropped_test_frame: structs.TestFrame
    ):
        """
        search for PPF match in a patch pair match
        matched_template_patch_pair_ind  is also the index of lut
        """
        patch_size = self.config.patch_size
        point_pair_indexes_bias = self.__get_point_pair_indexes_bias(
            patch_size, sample_step=self.config.point_pair_sample_step_scene
        )
        # get all query point pairs, grouped by patch pair
        query_point_pair_inds = query_patch_pair * patch_size + point_pair_indexes_bias

        if self.config.use_segmentation:
            valid_mask = cropped_test_frame.d_mask[query_point_pair_inds[:, 0], query_point_pair_inds[:, 1]]
            query_point_pair_inds = query_point_pair_inds[valid_mask>0]

        query_point_pairs = np.hstack(
            (
                cropped_test_frame.coordinate[query_point_pair_inds[:, 0], query_point_pair_inds[:, 1]],
                cropped_test_frame.coordinate[query_point_pair_inds[:, 2], query_point_pair_inds[:, 3]],
                cropped_test_frame.normal[query_point_pair_inds[:, 0], query_point_pair_inds[:, 1]],
                cropped_test_frame.normal[query_point_pair_inds[:, 2], query_point_pair_inds[:, 3]],
            )
        ).astype(np.float32)
        # caculate PPF for point pairs
        query_point_pair_features = self.calc_point_pf(query_point_pairs)

        # filter out not good point pairs
        query_pps_valid_ind_angle3 = (query_point_pair_features[1][:, 2] > math.radians(3)).ravel()  # angle3>3 deg
        query_pps_valid_ind_distance = (query_point_pair_features[0] > 10).ravel()  # distance>10mm
        ind = query_pps_valid_ind_angle3 & query_pps_valid_ind_distance

        query_point_pairs = query_point_pairs[ind]
        query_point_pair_features = [
            query_point_pair_features[0][ind],
            query_point_pair_features[1][ind],
        ]

        # For now, search for one best point pair match, maybe more in the future
        f_distance, matched_template_point_pair_inds = self.point_pf_luts[matched_template_patch_pair_ind].search(
            query_point_pair_features[1], 1
        )

        f_valid_ind = (f_distance < (self.config.ppf_match_angle_thresh / 180 * np.pi)).ravel()
        model_pp_distance = self.point_pfs[matched_template_patch_pair_ind][0][matched_template_point_pair_inds.ravel()]
        d_valid_ind = (
            abs(model_pp_distance - query_point_pair_features[0])
            < (self.config.ppf_match_distance_ratio_thresh * model_pp_distance)
        ).ravel()
        valid_ind = f_valid_ind & d_valid_ind
        matched_point_pairs = self.point_pairs_3d[matched_template_patch_pair_ind][
            matched_template_point_pair_inds.ravel()
        ]
        return query_point_pairs[valid_ind], matched_point_pairs[valid_ind]

    def get_template_pcd_similar_to_R(self, R):
        angles = []
        for template_R in self.tempalte_rotations:
            angle = geometry_util.rotation_angle_error(R, template_R)
            angles.append(angle)
        angles = np.array(angles)
        argmin = np.argmin(angles)
        points = self.templates[argmin].coordinate.reshape(-1, 3)

        points = points[(points != 0).all(axis=1)]
        pcd = pointcloud_util.np_to_pcd(points)
        return pcd

    def refine_results(self, T_init_results, scene_pcd):
        """
        Choose and refine results with ICP
        """
        voxel_radius = self.config.icp_voxel_radius
        max_iters = self.config.icp_max_iters
        assert len(voxel_radius) == len(max_iters), "voxel_radius and max_iters should have the same length"
        if self.config.use_symetric_prior and (self.obj_id in self.config.symetric_prior.keys()):
            symetric_prior = self.config.symetric_prior[self.obj_id]
            T_symetrics = [T_init @ symetric_prior for T_init in T_init_results]
            T_init_results.extend(T_symetrics)
        T_results = []
        for T_init in T_init_results:
            skip_this_T = False
            current_transformation = T_init
            for scale in range(len(voxel_radius)):
                iter = max_iters[scale]
                radius = voxel_radius[scale]
                if self.config.model_hidden_point_removal:
                    source = self.get_template_pcd_similar_to_R(current_transformation[:3, :3])
                else:
                    source = self.model_pcd
                target = scene_pcd
                # 1. Downsample
                source_down = source.voxel_down_sample(radius)
                target_down = target.voxel_down_sample(radius)

                # 2. Applying point cloud registration
                if self.config.refine_method == "icp":
                    result_icp = o3d.pipelines.registration.registration_icp(
                        source_down,
                        target_down,
                        2 * radius,
                        current_transformation,
                        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                        o3d.pipelines.registration.ICPConvergenceCriteria(
                            relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=iter
                        ),
                    )
                elif self.config.refine_method == "colored_icp":
                    result_icp = o3d.pipelines.registration.registration_colored_icp(
                        source_down,
                        target_down,
                        2 * radius,
                        current_transformation,
                        o3d.pipelines.registration.TransformationEstimationForColoredICP(),
                        o3d.pipelines.registration.ICPConvergenceCriteria(
                            relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=iter
                        ),
                    )

                current_transformation = result_icp.transformation
            if skip_this_T:
                continue
            T_results.append(result_icp)
        return T_results

    def crop_test_frame(self, det_box, det_seg_mask=None):
        camera_K = self.config.camera_K.copy()

        if det_seg_mask is None:
            depth_roi = self.test_frame.depth[det_box[0] : det_box[1], det_box[2] : det_box[3]]
            average_z = np.mean(depth_roi[depth_roi > 0])
        else:
            average_z = np.mean(self.test_frame.depth[det_seg_mask > 0])
        average_z = max(average_z, 500)
        idle_bbx_size = round(self.obj_diameter / average_z * self.config.camera_f)
        box_center_row = (det_box[0] + det_box[1]) / 2
        box_center_col = (det_box[2] + det_box[3]) / 2
        image_height, image_width = self.test_frame.depth.shape[:2]
        pad_up = -(box_center_row - idle_bbx_size / 2)
        pad_down = -(image_height - box_center_row - idle_bbx_size / 2)
        pad_left = -(box_center_col - idle_bbx_size / 2)
        pad_right = -(image_width - box_center_col - idle_bbx_size / 2)
        rgb = image_util.pad_image(self.test_frame.color, pad_up, pad_down, pad_left, pad_right)
        depth = image_util.pad_image(self.test_frame.depth, pad_up, pad_down, pad_left, pad_right)
        coordinate = image_util.pad_image(self.test_frame.coordinate, pad_up, pad_down, pad_left, pad_right)
        normal = image_util.pad_image(self.test_frame.normal, pad_up, pad_down, pad_left, pad_right)
        if det_seg_mask is not None:
            mask = image_util.pad_image(det_seg_mask, pad_up, pad_down, pad_left, pad_right)
        else:
            mask = image_util.pad_image(depth_roi, pad_up, pad_down, pad_left, pad_right)

        camera_K[0, 2] += pad_left
        camera_K[1, 2] += pad_up

        scale = self.config.template_size / idle_bbx_size
        rgb = cv2.resize(rgb, (self.config.template_size, self.config.template_size), interpolation=cv2.INTER_CUBIC)
        rgb_mask = cv2.resize(
            mask, (self.config.template_size, self.config.template_size), interpolation=cv2.INTER_NEAREST
        )
        d_mask = image_util.resize_image_no_interpolation(mask, (self.config.template_size, self.config.template_size))
        depth = image_util.resize_image_no_interpolation(depth, (self.config.template_size, self.config.template_size))
        coordinate = image_util.resize_image_no_interpolation(
            coordinate, (self.config.template_size, self.config.template_size)
        )
        normal = image_util.resize_image_no_interpolation(
            normal, (self.config.template_size, self.config.template_size)
        )
        camera_K[0, 0] *= scale
        camera_K[1, 1] *= scale
        camera_K[0, 2] = camera_K[0, 2] * scale
        camera_K[1, 2] = camera_K[1, 2] * scale

        pcd = pointcloud_util.depth_to_pointcloud(depth, camera_K, rgb, normal_map=normal, mask=None, depth_trunc=10)

        test_frame = structs.TestFrame()
        test_frame.color = rgb
        test_frame.depth = depth
        test_frame.coordinate = coordinate
        test_frame.normal = normal
        test_frame.pcd = pcd
        test_frame.rgb_mask = rgb_mask
        test_frame.d_mask = d_mask
        return test_frame


    def process(self, det_box, det_seg_mask, frame_info=None):
        """
        box: [x1, y1, w, h]
        """
        x1, y1, w, h = det_box
        box_rrcc = [int(y1), int(y1 + h), int(x1), int(x1 + w)]
        self.time_recorder.start()

        cropped_test_frame = self.crop_test_frame(box_rrcc, det_seg_mask)
        out = self.feature_extractor.extract_features(cropped_test_frame.color)[0]

        patch_token = out[0]
        patch_token = patch_token.squeeze().cpu().numpy().transpose(1, 2, 0)
        cropped_test_frame.feature = patch_token
        cls_token = out[1]
        cls_token = cls_token.squeeze().cpu().numpy()
        cls_token /= np.linalg.norm(cls_token)
        cropped_test_frame.cls_token = cls_token

        query_patch_pairs, matched_template_patch_pair_inds, patch_feature_distances = self.match_patch_pairs(
            cropped_test_frame
        )

        self.time_recorder.record("match_patch_pair")
        if query_patch_pairs is None:
            print("No valid patch pair found")
            return [], []

        patch_match_cnt = 0
        process_bar1 = tqdm(
            total=len(query_patch_pairs), desc=Back.GREEN + "Patch" + Style.RESET_ALL, position=3, leave=False
        )

        T_results = []
        feature_distances = []
        pose_voter_all = Voter()
        for query_patch_pair, template_patch_pair_ind, patch_feature_distance in zip(
            query_patch_pairs, matched_template_patch_pair_inds, patch_feature_distances
        ):
            process_bar1.update(1)

            template_cnt = self.patch_pair_inds[template_patch_pair_ind][0]
            template_cls_token = self.tempalte_cls_tokens[template_cnt]
            cls_token_distance = np.linalg.norm(template_cls_token - cropped_test_frame.cls_token)
            # match point pairs in matched patch pair
            query_point_pairs, matched_point_pairs = self.match_point_pairs(
                query_patch_pair, template_patch_pair_ind, cropped_test_frame
            )

            process_bar2 = tqdm(total=len(query_point_pairs), desc="Point", position=4, leave=False)
            pose_voter = Voter()
            for scene_point_pair, matched_model_point_pair in zip(query_point_pairs, matched_point_pairs):
                process_bar2.update(1)
                model_T_pplocal = geometry_util.get_global_T_pplocal(matched_model_point_pair)
                camera_T_scenepplocal = geometry_util.get_global_T_pplocal(scene_point_pair)
                if model_T_pplocal is None or camera_T_scenepplocal is None:
                    # degenerate point pair (near-parallel n_x and n_1), discard it
                    continue
                pplocal_T_model = model_T_pplocal.inv
                camera_T_model = camera_T_scenepplocal @ pplocal_T_model
                vote = camera_T_model @ np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
                pose_voter.add(vote)
                pose_voter_all.add(vote)


            process_bar2.close()
            patch_match_cnt += 1

            T_vote_results = pose_voter.get_vote_result(self.config.vote_result_num)
            T_results.extend(T_vote_results)
            feature_distances.extend([[cls_token_distance, patch_feature_distance]] * len(T_vote_results))

        self.time_recorder.record("match_point_pair")
        icp_T_results = self.refine_results(T_results, cropped_test_frame.pcd)
        self.time_recorder.record("refine_results")

        process_bar1.close()
        return icp_T_results, feature_distances
