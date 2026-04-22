from os import makedirs
from os.path import exists, dirname
import shutil
from dataclasses import asdict
from collections import defaultdict
import time
import sys
import pickle
from tqdm import tqdm
import json
import numpy as np
import colorama
from colorama import Fore, Back, Style
from . import structs
from . import json_util

colorama.init()


class time_recorder:
    def __init__(self):
        self.time = {}
        self.start_time = time.time()

    def start(self):
        self.start_time = time.time()

    def record(self, name):
        if name not in self.time:
            self.time[name] = []
        self.time[name].append(time.time() - self.start_time)
        self.start_time = time.time()

    def print(self, msg=None):
        if msg:
            print(f"[INFO] {msg}")
        for name, times in self.time.items():
            print(f"[INFO] Average {name} time: {sum(times)/len(times):.4f} seconds")

    def get_records(self, name=None):
        if name:
            return self.time.get(name, [])
        else:
            return self.time

    def get_records_sum(self, name=None):
        if name:
            times = self.time.get(name, [])
            if times:
                return sum(times)
            else:
                return None
        else:
            sums = {}
            for name, times in self.time.items():
                if times:
                    sums[name] = sum(times)
            return sums


def deep_getsizeof(obj, seen=None):
    """Recursively finds size of objects"""
    if seen is None:
        seen = set()

    obj_id = id(obj)
    if obj_id in seen:
        return 0
    seen.add(obj_id)

    size = sys.getsizeof(obj)

    if isinstance(obj, dict):
        size += sum([deep_getsizeof(v, seen) for v in obj.values()])
        size += sum([deep_getsizeof(k, seen) for k in obj.keys()])
    elif hasattr(obj, '__dict__'):
        size += deep_getsizeof(obj.__dict__, seen)
    elif hasattr(obj, '__iter__') and not isinstance(obj, (str, bytes, bytearray)):
        size += sum([deep_getsizeof(i, seen) for i in obj])

    return size


# 定义一个函数用来统计传入函数的运行时间
def timmer(func):  # 传入的参数是一个函数
    def deco(*args, **kwargs):  # 本应传入运行函数的各种参数
        print('\n函数：{_funcname_}开始运行：'.format(_funcname_=func.__name__))
        start_time = time.time()  # 调用代运行的函数，并将各种原本的参数传入
        res = func(*args, **kwargs)
        end_time = time.time()
        print(
            '函数:{_funcname_}运行了 {_time_}秒'.format(_funcname_=func.__name__, _time_=(end_time - start_time))
        )  # 返回值为函数的运行结果
        return res

    # 返回值为函数
    return deco


def get_rigid_matrix(trans: structs.RigidTransform) -> np.ndarray:
    """Creates a 4x4 transformation matrix from a 3x3 rotation and 3x1 translation.
    Args:
        trans: A rigid transformation defined by a 3x3 rotation matrix and
            a 3x1 translation vector.
    Returns:
        A 4x4 rigid transformation matrix.
    """

    matrix = np.eye(4)
    matrix[:3, :3] = trans.R
    matrix[:3, 3:] = trans.t
    return matrix


def crop_image(image: np.ndarray, crop_info: list) -> np.ndarray:
    """Crop an image.
    Args:
        image: An image to crop.
        crop_info: A CropInfo object containing the cropping information.
    Returns:
        The cropped image.
    """
    return image[crop_info[0] : crop_info[1], crop_info[2] : crop_info[3]]


def crop_images(images: list[np.ndarray], crop_info: list) -> list[np.ndarray]:
    """Crop a list of images.
    Args:
        images: A list of images to crop.
        crop_info: A CropInfo object containing the cropping information.
    Returns:
        The cropped images.
    """
    return [crop_image(image, crop_info) for image in images]


def crop_boxes(bbox: list, crop_info: list) -> list:
    """Crop a bounding box.
    Args:
        bbox: A bounding box to crop.  # [x1, y1, w, h]
        crop_info: A CropInfo object containing the cropping information.
    Returns:
        The cropped bounding box. # [row1, row2, col1, col2]
    """
    crop_h, crop_w = crop_info[0], crop_info[2]
    result = []
    for x in bbox:
        result.append([int(x[1] - crop_h), int(x[1] - crop_h + x[3]), int(x[0] - crop_w), int(x[0] - crop_w + x[2])])
    return result


def segmentation_to_mask(segmentation: dict) -> np.ndarray:
    """Convert a segmentation to a mask.
    Args:
        segmentation: A segmentation to convert.
    Returns:
        The converted mask.
    """
    size = segmentation['size']
    mask = np.zeros(size[0]*size[1], dtype=np.uint8)
    prev = 0
    is_background = True
    for cnt in segmentation['counts']:
        mask[prev:prev + cnt] = 0 if is_background else 255
        prev += cnt
        is_background = not is_background
    mask.resize(size[1], size[0])
    return mask.T


def segmentations_to_masks(segmentations: list[dict]) -> list[np.ndarray]:
    """Convert segmentations to masks.
    Args:
        segmentations: A list of segmentations to convert.
    Returns:
        The converted masks.
    """
    return [segmentation_to_mask(segmentation) for segmentation in segmentations]


def get_crop_camera_K(camera_K, box):
    """Get camera intrinsic matrix after cropping and scaling.
    Args:
        box (list): [h1, h2, w1, w2]
    Returns:
        np.ndarray: 3x3 camera intrinsic matrix
    """
    new_camera_K = camera_K.copy()
    new_camera_K[0, 2] -= box[2]
    new_camera_K[1, 2] -= box[0]
    return camera_K


def change_box_to_square(bbox, scale=1):
    """change a rectangle box to a square box
    Args:
        bbox: [r1, r2, c1, c2]
        target_size: int
    """
    center = [(bbox[1] + bbox[0]) / 2, (bbox[3] + bbox[2]) / 2]
    w = bbox[1] - bbox[0]
    h = bbox[3] - bbox[2]
    max_size = max(w, h)*scale
    new_bbox = [
        int(center[0] - max_size / 2),
        int(center[0] + max_size / 2),
        int(center[1] - max_size / 2),
        int(center[1] + max_size / 2),
    ]
    return new_bbox


def save_np(path: str, data: np.ndarray):
    folder = dirname(path)
    if not exists(folder):
        makedirs(folder)
    np.save(path, data)


def load_np(path: str) -> np.ndarray:
    assert exists(path), f"File {path} does not exist."
    return np.load(path)


def save_pkl(path: str, data):
    with open(path, 'wb') as f:
        pickle.dump(data, f)
        

def load_pkl(path: str):
    assert exists(path), f"File {path} does not exist."
    with open(path, 'rb') as f:
        return pickle.load(f)


def rmdir(folder_path, wait_confirm=True):
    if exists(folder_path):
        if wait_confirm:
            input(
                Fore.YELLOW
                + Back.RED
                + "!! Warning: %s already exists, press any key to delete it." % folder_path
                + Style.RESET_ALL
            )
        else:
            print(Fore.YELLOW + Back.RED + "!! Warning: %s already exists, delete it." % folder_path + Style.RESET_ALL)
        shutil.rmtree(folder_path)


def rmdir_mkdir(folder_path, wait_confirm=True):
    rmdir(folder_path, wait_confirm)
    makedirs(folder_path)


def save_dataclass_json(dataclass, path):
    if not exists(dirname(path)):
        makedirs(dirname(path))
    with open(path, 'w') as f:
        json.dump(asdict(dataclass), f, indent=4)

def load_dataclass_json(dataclass, path):
    if not exists(path):
        raise FileNotFoundError(f"File {path} does not exist.")
    with open(path, 'r') as f:
        return dataclass(**json.load(f))

def load_detections_in_bop_format(path: str):
    """Load detections saved in the BOP format."""

    pred_mask_list = json_util.load_json(path)
    detections = defaultdict(list)

    for pred in pred_mask_list:
        key = (pred["scene_id"], pred["image_id"], pred["category_id"])
        detections[key].append(
            {
                "bbox": pred["bbox"],
                "score": pred["score"],
                "time": pred["time"],
                "segmentation": pred["segmentation"],
            }
        )

    return detections

def camera_info_to_K(camera_info):
    return np.array(
        [
            [camera_info['fx'], 0, camera_info['cx']],
            [0, camera_info['fy'], camera_info['cy']],
            [0, 0, 1],
        ]
    )