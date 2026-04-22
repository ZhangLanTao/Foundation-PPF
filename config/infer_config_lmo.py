"""an example config"""

from os.path import join
from glob import glob
from dataclasses import dataclass, field
from bop_toolkit_lib import dataset_params, inout
from utils import misc, structs

print("Load lmo config")


@dataclass
class Config:
    """all the config for the data path and parameters"""

    ################################################## Output ##################################################
    output_filename = f"FoundationPPF_output"
    results_csv_output_path: str = join('temp/output/', f'{output_filename}.csv')

    ################################################## Output ##################################################

    #################################### Dataset #####################################
    # Set these paths
    datasets_dir = "sample_data/"
    dataset_name: str = "lmo"
    test_folder = "test"
    color_mod = "rgb"
    template_dir = "temp/template_224/"
    detections_dir: str = join(datasets_dir, "default_detections", "classic_bop23_model_based_unseen", "cnos-fastsam")

    # 3D Model path
    model_tpath = join(datasets_dir, dataset_name, "models", "obj_{obj_id:06d}.ply")

    # Images path
    color_tpath = join(datasets_dir, dataset_name, test_folder, f"{{scene_id:06d}}/{color_mod}/{{im_id:06d}}.png")
    depth_tpath = join(datasets_dir, dataset_name, test_folder, "{scene_id:06d}/depth/{im_id:06d}.png")

    # Templates path
    template_tdir: str = join(template_dir, dataset_name, "{obj_id:d}")
    template_tpath: str = join(template_tdir, "{category}/template_{im_id:04d}{suffix}.{ext}")
    load_template_skip: int = 2


    # Load default detections
    use_detection: bool = True
    use_segmentation: bool = True
    use_detection_ntop: int = 1  # how many detections to use, -1 means all
    detections = {}
    if use_detection:
        detection_path: str = glob(join(detections_dir, f"cnos-fastsam_{dataset_name}-test_*.json"))[0]
        print("use detection", detection_path)
        detections = misc.load_detections_in_bop_format(detection_path)

    # Original camera infomation
    __camera_info = dataset_params.get_camera_params(datasets_dir, dataset_name)
    __camera_K = __camera_info['K']

    bop_model_params = dataset_params.get_model_params(datasets_path=datasets_dir, dataset_name=dataset_name)
    bop_models_info = inout.load_json(bop_model_params['models_info_path'])

    # Load BOP test targets
    test_targhts_path = join(datasets_dir, dataset_name, "random_300_targets.json")
    test_targets = structs.TestTargets(test_targhts_path)
    use_symetric_prior: bool = False
    symetric_prior = {}

    #################################### Dataset ###################################

    ###################################### DPPF ######################################
    # Feature/normal all in one usage
    model_version = 'dinov2_vitg14_reg'
    use_layer = 18
    template_size: int = 224

    # Optimal patch size for feature extractor
    patch_size = 14

    camera_K = __camera_K
    camera_fx = camera_K[0][0]
    camera_fy = camera_K[1][1]
    camera_f = (camera_fx + camera_fy) / 2
    camera_cx = camera_K[0][2]
    camera_cy = camera_K[1][2]
    camera_depth_scale = __camera_info['depth_scale']
    camera_depth_trunc = 1500.0

    patch_neighbor_mode: int = 8

    point_pair_sample_step_template: int = 4
    point_pair_sample_step_scene: int = 3

    ppf_match_angle_thresh: float = 9  # sum of three angles, degree
    ppf_match_distance_ratio_thresh: float = 0.1  # distance ratio to matched point pair

    vote_result_num: int = 3  # max number of votes, used as init T in icp

    model_hidden_point_removal = False
    refine_method: str = "icp"  # icp or colored_icp
    icp_voxel_radius: list[float] = field(default_factory=lambda: [6, 3])  # mm
    icp_max_iters: list[int] = field(default_factory=lambda: [10, 5])  # max number of iterations
    
    ###################################### DPPF ######################################
