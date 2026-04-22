import json
from os.path import join, basename, exists
from os import makedirs
import numpy as np
from scipy.spatial import KDTree
import imageio.v3 as iio 
from bop_toolkit_lib import dataset_params
from bop_toolkit_lib import config as bop_config
from tqdm import tqdm
import open3d as o3d
from utils import image_util, pointcloud_util
from utils.misc import rmdir
from utils.FoundationModel import DINO_FeatureExtractor

DATASETS_PATH = "sample_data/"
TEMPLATE_DIR = 'temp/template_224/'
# DATASET_NAMES = ["hb", "icbin", "itodd", "lm", "lmo", "tless", "tudl", "ycbv"]
DATASET_NAMES = ['lmo']


# Deprecated, use convert_coordinate instead
# read depth image and camera intrinsics, convert to nocs image
def convert_nocs(dataset_name):
    # model size in json is slightly smaller, so scale to garantee all nocs are in the range of [0,1]
    MODEL_SIZE_SCALE = 1.1

    MODEL_PARAMS = dataset_params.get_model_params(DATASETS_PATH, dataset_name)
    OBJ_IDS = MODEL_PARAMS['obj_ids']
    MODELS_INFO = json.load(open(MODEL_PARAMS['models_info_path']))

    for obj_id in tqdm(OBJ_IDS, desc="OBJ_IDS"):
        obj_dir = join(TEMPLATE_DIR, dataset_name, str(obj_id))
        frames_info = json.load(open(join(obj_dir, 'metadata.json')))
        model_info = MODELS_INFO[str(obj_id)]

        nocs_folder = join(obj_dir, 'nocs')
        rmdir(nocs_folder)

        for frame_info in tqdm(frames_info, desc="frames of obj:%d" % obj_id):
            camera_info = frame_info['cameras']
            camera_K = np.array(
                [[camera_info['fx'], 0, camera_info['cx']], [0, camera_info['fy'], camera_info['cy']], [0, 0, 1]]
            )
            T_c2o = np.array(camera_info['T_WorldFromCamera'])
            # T_o2c = np.array(camera_info['ModelViewMatrix'])
            template_rgb = iio.imread(frame_info['rgb_image_path'])
            template_d = iio.imread(frame_info['depth_map_path'])
            # template_mask = iio.imread(frame_info['binary_mask_path'])

            # point cloud in camera frame
            pcd = pointcloud_util.depth_to_pointcloud(
                template_d, camera_K, template_rgb, mask=None, normal_map=None, depth_trunc=0
            )  # trunc=0 to keep all points
            unvalid_mask = template_d == 0
            unvalid_mask = unvalid_mask.flatten()

            pcd.transform(T_c2o)
            # save_pointcloud(pcd, 'output/test_before_nocs.ply')
            nocs = np.asarray(pcd.points)
            min_xyz_bias = np.array([model_info['min_x'], model_info['min_y'], model_info['min_z']]) * MODEL_SIZE_SCALE
            size_xyz_bias = (
                np.array([model_info['size_x'], model_info['size_y'], model_info['size_z']]) * MODEL_SIZE_SCALE
            )
            nocs -= min_xyz_bias
            nocs /= size_xyz_bias
            nocs[unvalid_mask] = 0
            unvalid_mask_2 = np.max(nocs, axis=1) > 1
            unvalid_mask_3 = np.min(nocs, axis=1) < 0
            nocs[unvalid_mask_2] = 0
            nocs[unvalid_mask_3] = 0

            nocs = nocs.reshape(template_rgb.shape)

            file_name = frame_info['rgb_image_path'].split('/')[-1]
            nocs_path = join(nocs_folder, file_name)
            np.save(nocs_path, nocs)
            # plt.imsave(nocs_image_path, nocs)
            # save_pointcloud(pcd, 'output/test_after_nocs.ply')


def convert_coordinate_to_model_frame(dataset_name):
    MODEL_PARAMS = dataset_params.get_model_params(DATASETS_PATH, dataset_name)
    OBJ_IDS = MODEL_PARAMS['obj_ids']
    # MODELS_INFO = json.load(open(MODEL_PARAMS['models_info_path']))

    for obj_id in tqdm(OBJ_IDS, desc="OBJ_IDS"):
        obj_dir = join(TEMPLATE_DIR, dataset_name, str(obj_id))
        frames_info = json.load(open(join(obj_dir, 'metadata.json')))
        # model_info = MODELS_INFO[str(obj_id)]

        coordinate_folder = join(obj_dir, 'coordinate_in_model_frame')
        rmdir(coordinate_folder, wait_confirm=False)
        makedirs(coordinate_folder)

        for frame_info in tqdm(frames_info, desc="frames of obj:%d" % obj_id):
            camera_info = frame_info['cameras']
            camera_K = np.array(
                [[camera_info['fx'], 0, camera_info['cx']], [0, camera_info['fy'], camera_info['cy']], [0, 0, 1]]
            )
            T_c2o = np.array(camera_info['T_WorldFromCamera'])
            # T_o2c = np.array(camera_info['ModelViewMatrix'])
            template_rgb = iio.imread(frame_info['rgb_image_path'])
            # template_d = iio.imread(frame_info['depth_map_path'])
            template_d = np.load(frame_info['depth_map_path'])
            # template_mask = iio.imread(frame_info['binary_mask_path'])

            # point cloud in camera frame. Trunc=0 to keep all points
            pcd = pointcloud_util.depth_to_pointcloud(template_d, camera_K, template_rgb, depth_trunc=0)
            invalid_mask = template_d == 0
            invalid_mask = invalid_mask.flatten()

            pcd.transform(T_c2o)
            coordinate = np.asarray(pcd.points)
            coordinate[invalid_mask] = 0

            coordinate = coordinate.reshape(template_rgb.shape)

            file_name = basename(frame_info['rgb_image_path']).split('.')[0] + '.npy'
            file_path = join(coordinate_folder, file_name)
            np.save(file_path, coordinate)


def look_up_normal_in_model(dataset_name):
    # 3D Model path
    datasets_dir = bop_config.datasets_path
    model_tpath = join(datasets_dir, dataset_name, "models", "obj_{obj_id:06d}.ply")

    MODEL_PARAMS = dataset_params.get_model_params(DATASETS_PATH, dataset_name)
    OBJ_IDS = MODEL_PARAMS['obj_ids']

    for obj_id in tqdm(OBJ_IDS, desc="OBJ_IDS"):
        obj_model_pcd = o3d.io.read_point_cloud(model_tpath.format(obj_id=obj_id))
        model_points = np.asarray(obj_model_pcd.points)
        model_normals = np.asarray(obj_model_pcd.normals)
        model_kdtree = KDTree(model_points)

        obj_dir = join(TEMPLATE_DIR, dataset_name, str(obj_id))
        frames_info = json.load(open(join(obj_dir, 'metadata.json')))
        # model_info = MODELS_INFO[str(obj_id)]

        coordinate_folder = join(obj_dir, 'coordinate_in_model_frame')
        assert exists(coordinate_folder), f"coordinate_in_model_frame folder{coordinate_folder} not found"
        mask_folder = join(obj_dir, 'mask')
        normal_folder = join(obj_dir, 'normal_in_model_frame')
        rmdir(normal_folder, wait_confirm=False)
        makedirs(normal_folder)

        for frame_info in tqdm(frames_info, desc="frames of obj:%d" % obj_id):
            file_name = basename(frame_info['rgb_image_path']).split('.')[0]
            coord_file_path = join(coordinate_folder, file_name + '.npy')
            points = np.load(coord_file_path)

            mask_file_path = join(mask_folder, file_name + ".png")
            mask = iio.imread(mask_file_path)

            original_shape = points.shape
            points = points.reshape(-1, 3)
            mask = mask.reshape(-1)
            normals = np.zeros_like(points)

            valid_inds = np.where(mask)
            # search for the nearest point in the model
            d, idx = model_kdtree.query(points[valid_inds], 5)
            nn_normals = model_normals[idx]

            normals[valid_inds] = nn_normals.mean(axis=1)
            normals = normals.reshape(original_shape)
            # save the normal map
            coord_file_path = join(normal_folder, file_name + '.npy')
            np.save(coord_file_path, normals)


def get_feature(dataset_name, bg_mode='random'):
    use_layers = [18]
    predictor = DINO_FeatureExtractor('dinov2_vitg14_reg', use_layers=use_layers)

    MODEL_PARAMS = dataset_params.get_model_params(DATASETS_PATH, dataset_name)
    OBJ_IDS = MODEL_PARAMS['obj_ids']

    for obj_id in tqdm(OBJ_IDS, desc="OBJ_IDS"):
        obj_dir = join(TEMPLATE_DIR, dataset_name, str(obj_id))

        feature_map_folder = join(obj_dir, 'DINO_feature')
        rmdir(feature_map_folder, wait_confirm=False)
        makedirs(feature_map_folder)

        frames_info = json.load(open(join(obj_dir, 'metadata.json')))
        for frame_info in tqdm(frames_info, desc="frames of obj:%d" % obj_id):
            template_rgb = iio.imread(frame_info['rgb_image_path'])

            # Output path
            file_name = basename(frame_info['rgb_image_path']).split('.')[0]

            # Extract feature
            features = predictor.extract_features(template_rgb)

            for f_layer_ind in range(len(features)):
                patch_token_path = join(feature_map_folder, file_name + f'_patch_token_layer{use_layers[f_layer_ind]}' + '.npy')
                patch_token = features[f_layer_ind][0]
                patch_token = patch_token.squeeze().cpu().numpy().transpose(1, 2, 0)
                np.save(patch_token_path, patch_token)
                cls_token_path = join(feature_map_folder, file_name + f'_cls_token_layer{use_layers[f_layer_ind]}.npy')
                cls_token = features[f_layer_ind][1]
                cls_token = cls_token.squeeze().cpu().numpy()
                np.save(cls_token_path, cls_token)


def main():
    for dataset_name in DATASET_NAMES:
        get_feature(dataset_name, bg_mode='gray')
        convert_coordinate_to_model_frame(dataset_name)
        look_up_normal_in_model(dataset_name)



if __name__ == "__main__":
    main()
