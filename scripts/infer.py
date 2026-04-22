#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from tqdm import tqdm

import imageio.v3 as iio
import pandas as pd
import numpy as np

import config.infer_config_lmo as config
from dppf_estimator import DPPFEstimator
from utils import misc

def infer():
    using_config = config.Config()
    object_ids = using_config.test_targets.get_object_ids()

    dppf = DPPFEstimator(using_config)
    time_recorder = misc.time_recorder()

    for obj_id in tqdm(object_ids, desc="Object", position=1):
        # save for every object
        result_data = {
            'scene_id': [],
            'im_id': [],
            'obj_id': [],
            'score': [],
            'R': [],
            't': [],
            'time': [],
        }

        dppf.init_object(obj_id)
        targets_list = using_config.test_targets.get_targets_of_obj(obj_id)

        for target in tqdm(targets_list, desc="Test Target", position=2):
            scene_id = target["scene_id"]
            im_id = target["im_id"]
            color_image_path = using_config.color_tpath.format(scene_id=scene_id, im_id=im_id)
            depth_image_path = using_config.depth_tpath.format(scene_id=scene_id, im_id=im_id)

            color_image = iio.imread(color_image_path)
            depth_image = iio.imread(depth_image_path) * using_config.camera_depth_scale
            dppf.init_test_frame(color_image, depth_image, using_config.camera_K)

            time_recorder.start()

            if color_image.ndim == 2:
                color_image = color_image[:, :, None].repeat(3, axis=2)
            assert color_image.ndim == 3 and depth_image.ndim == 2
            assert color_image.shape[:2] == depth_image.shape[:2]

            # read detection result
            key = (scene_id, im_id, obj_id)
            if key not in using_config.detections:
                continue
            detection_result = using_config.detections[key]
            detection_ntop = using_config.use_detection_ntop

            detection_result = sorted(detection_result, key=lambda x: x["score"], reverse=True)
            ntop = min(detection_ntop, len(detection_result))
            target_boxes = [detection_result[i]["bbox"] for i in range(ntop)]  # [x1, y1, w, h]
            target_segmentations = [detection_result[i]["segmentation"] for i in range(ntop)]
            target_masks = misc.segmentations_to_masks(target_segmentations)

            for det_box, det_seg in zip(target_boxes, target_masks):
                icp_results, feature_distances = dppf.process(
                    det_box, det_seg, frame_info={"scene_id": scene_id, "im_id": im_id}
                )
                num_results = len(icp_results)
                if num_results == 0:
                    continue

                ind = np.argsort(np.array(feature_distances)[:, 1])
                sorted_icp_results = [icp_results[i] for i in ind]
                sorted_feature_distances = [feature_distances[i] for i in ind]
                # 只取前num_results个结果
                num_results = int(num_results)
                icp_results = sorted_icp_results[:num_results]
                feature_distances = sorted_feature_distances[:num_results]

                for result_i, feature_score_i in zip(icp_results, feature_distances):
                    fitness = result_i.fitness
                    # inlier_rmse = result_i.inlier_rmse
                    # cls_token_distance = feature_score_i[0]
                    # patch_token_distance = feature_score_i[1]

                    T_i = result_i.transformation
                    result_data['scene_id'].append(scene_id)
                    result_data['im_id'].append(im_id)
                    result_data['obj_id'].append(obj_id)
                    result_data['score'].append(fitness)
                    result_data['R'].append(" ".join(map(str, T_i[:3, :3].ravel())))
                    result_data['t'].append(" ".join(map(str, T_i[:3, 3].ravel())))
                    result_data['time'].append(0.0) # time will be updated later

            time_recorder.record(f"{scene_id}_{im_id}")

        print(f"[INFO] Object {obj_id} finished, total {len(result_data['scene_id'])} results.")

        df = pd.DataFrame(result_data)
        # 先按 score 降序排序，再按组取前 3 条
        df = df.sort_values('score', ascending=False).groupby(['scene_id', 'im_id', 'obj_id']).head(3).reset_index(drop=True)
        
        if os.path.exists(using_config.results_csv_output_path):
            df.to_csv(using_config.results_csv_output_path, mode='a', header=False, index=False)
        else:
            os.makedirs(os.path.dirname(using_config.results_csv_output_path), exist_ok=True)
            df.to_csv(using_config.results_csv_output_path, index=False)
    
    # get average time for each image
    df = pd.read_csv(using_config.results_csv_output_path)
    for scene_id, im_id in zip(df["scene_id"], df["im_id"]):
        sum_time = time_recorder.get_records_sum(f"{scene_id}_{im_id}")
        df.loc[(df["scene_id"] == scene_id) & (df["im_id"] == im_id), "time"] = sum_time
    df.to_csv(using_config.results_csv_output_path, index=False)

if __name__ == "__main__":
    infer()
