from collections import defaultdict
import numpy as np
from os.path import join
from tqdm import tqdm
import open3d as o3d
from bop_toolkit_lib import inout
from imageio.v3 import imread

from utils import misc, pointcloud_util, json_util

# Dataset paths
DATASET_DIR = "sample_data"
DATASET_NAME = 'lmo'
MODEL_DIR = join(DATASET_DIR, f"{DATASET_NAME}/models")

# Test frame name patterns
TEST_DATA_PATHS = {
    'rgb': f'{DATASET_DIR}/{DATASET_NAME}/test/{{scene_id:06d}}/rgb/{{image_id:06d}}.png',
    'depth': f'{DATASET_DIR}/{DATASET_NAME}/test/{{scene_id:06d}}/depth/{{image_id:06d}}.png',
    'camera_info': f'{DATASET_DIR}/{DATASET_NAME}/camera.json',
}

# Result file and vis output dir
RESULT_FILENAME = 'FoundationPPF_output'
RESULT_FILE = f'temp/output/{RESULT_FILENAME}.csv'
OUTPUT_DIR = join('temp/output', f'{RESULT_FILENAME}')

# Data Reader
class TestDataReader:
    def __init__(self, data_paths):
        self.data_paths = data_paths

    def get_test_data(self, idx: list[int]) -> dict:
        scene_id, image_id, obj_id = idx
        rgb_path = self.data_paths['rgb'].format(scene_id=scene_id, image_id=image_id)
        depth_path = self.data_paths['depth'].format(scene_id=scene_id, image_id=image_id)
        rgb = imread(rgb_path)
        depth = imread(depth_path)
        camera_info = json_util.load_json(self.data_paths['camera_info'])
        return {'rgb': rgb, 'depth': depth, 'camera_info': camera_info}
DATA_READER = TestDataReader(TEST_DATA_PATHS)


def main() -> None:
    ests = inout.load_bop_results(RESULT_FILE)
    ests.sort(key=lambda x: (x['scene_id'], x['im_id'], x['obj_id'], x['score']), reverse=True)
    scene_im_obj_visited = set()
    for est in tqdm(ests):
        scene_id = est['scene_id']
        im_id = est['im_id']
        obj_id = est['obj_id']
        if (scene_id, im_id, obj_id) in scene_im_obj_visited:
            continue
        else:
            scene_im_obj_visited.add((scene_id, im_id, obj_id))
        R = est['R']
        t = est['t']
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t.ravel()

        test_frame = DATA_READER.get_test_data([scene_id, im_id, obj_id])
        if test_frame is None:
            continue
        camera_K = misc.camera_info_to_K(test_frame['camera_info'])
        camera_depth_scale = test_frame['camera_info']['depth_scale']

        # Scene pcd
        scene_pcd = pointcloud_util.depth_to_pointcloud(
            test_frame['depth'] * camera_depth_scale, camera_K, color=test_frame['rgb']
        )
        # Model pcd and frame (transfromed to show the pose)
        model_pcd = pointcloud_util.load_mesh(join(MODEL_DIR, f'obj_{obj_id:06d}.ply'))
        model_pcd.transform(T)
        model_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=240)
        model_frame.transform(T)

        # Save
        scene_save_path = join(OUTPUT_DIR, f'scene_{scene_id:02d}_img_{im_id:06d}.ply')
        model_save_path = join(OUTPUT_DIR, f'scene_{scene_id:02d}_img_{im_id:06d}_obj_{obj_id:06d}_transfromed.ply')
        model_frame_save_path = join(
            OUTPUT_DIR, f'scene_{scene_id:02d}_img_{im_id:06d}_obj_{obj_id:06d}_frame_transformed.ply'
        )
        mashlab_proj_path = join(OUTPUT_DIR, f'scene_{scene_id:02d}_img_{im_id:06d}_obj_{obj_id:06d}.mlp')
        pointcloud_util.save_pcd(scene_save_path, scene_pcd)
        pointcloud_util.save_mesh(model_save_path, model_pcd)
        pointcloud_util.save_mesh(model_frame_save_path, model_frame)
        pointcloud_util.save_meshlab_proj(mashlab_proj_path, [scene_save_path, model_save_path, model_frame_save_path])
        
if __name__ == "__main__":
    main()
