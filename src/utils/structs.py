from __future__ import annotations
from typing import NamedTuple, Optional, Tuple, Union
import abc
import math
from os.path import exists

import numpy as np
import torch
import imageio.v3 as iio

from utils import geometry_util, json_util


ArrayData = Union[np.ndarray, torch.Tensor]
Color = Tuple[float, float, float]


class ObjectTemplate:
    def __init__(self, rgb_path, depth_path, mask_path, coordinate_path, normal_path, cls_token_path, patch_token_path):
        assert exists(rgb_path), f"File not found: {rgb_path}"
        assert exists(depth_path), f"File not found: {depth_path}"
        assert exists(mask_path), f"File not found: {mask_path}"
        assert exists(coordinate_path), f"File not found: {coordinate_path}"
        assert exists(normal_path), f"File not found: {normal_path}"
        assert exists(cls_token_path), f"File not found: {cls_token_path}"
        assert exists(patch_token_path), f"File not found: {patch_token_path}"

        self.rgb = iio.imread(rgb_path)[:, :, :3]
        self.depth = np.load(depth_path)
        self.mask = iio.imread(mask_path)
        self.coordinate = np.load(coordinate_path)
        self.normal = np.load(normal_path)
        self.cls_token = np.load(cls_token_path)
        self.patch_token = np.load(patch_token_path)


class TestFrame:
    def __init__(self):
        self.camera_K = None
        self.color = None  # RGB or gray
        self.depth = None  # d
        self.coordinate = None  # h*w*3, 3D coordinate
        self.normal = None  # array h*w*3
        self.feature = None  # Net output h*w*N
        self.pcd = None  # o3d pointcloud with o3d computed normal for future use
        self.desk_plane_param = None  # desk plane normal, if used
        self.rgb_mask = None
        self.d_mask = None
        self.cls_token = None


class TestTargets:
    def __init__(self, json_file_path):
        self.info = json_util.load_json(json_file_path)
        self.info_per_object = {}
        for __target in self.info:
            self.info_per_object.setdefault(__target["obj_id"], list()).append(__target)

    def get_object_ids(self):
        return list(self.info_per_object.keys())

    def get_targets_of_obj(self, n):
        return self.info_per_object[n]

    def get_obj_cnt_of_frame(self, key: tuple):
        assert len(key) == 3
        scene_id, im_id, obj_id = key
        for __target in self.info_per_object[obj_id]:
            if __target["scene_id"] == scene_id and __target["im_id"] == im_id:
                return __target["inst_count"]
        return 0

class RigidTransform(NamedTuple):
    """An N-D rigid transformation.

    R: An NxN rotation matrix.
    t: An Nx1 translation vector
    """

    R: ArrayData
    t: ArrayData


class AlignedBox2f:
    """
    An 2D axis aligned box in floating point.

    Assumptions:
    * The origin is at top-left corner
    * `right` and `bottom` are not inclusive in the region, i.e. the width and
        height can be simply calculated by `right - left` and `bottom - top`.
    * This is the implementation of definition 2 in this doc:
        https://docs.google.com/document/d/14YNR6ebjMgnPaeP0-RsNTEjyCHznwRLDqWmHKBNXMLo/edit
    """

    def __init__(self, left: float, top: float, right: float, bottom: float):
        """Initializes the bounding box given (left, top, right, bottom)"""
        self._left: float = left
        self._top: float = top
        self._right: float = right
        self._bottom: float = bottom

    def __repr__(self):
        return f"AlignedBox2f(left: {self._left}, top: {self._top}, right: {self._right}, bottom: {self._bottom})"

    @property
    def left(self) -> float:
        """Left of the aligned box on x-axis."""
        return self._left

    @property
    def top(self) -> float:
        """Top of the aligned box on y-axis."""
        return self._top

    @property
    def right(self) -> float:
        """Right of the aligned box on x-axis."""
        return self._right

    @property
    def bottom(self) -> float:
        """Bottom of the aligned box on y-axis."""
        return self._bottom

    @property
    def width(self) -> float:
        """Width of the aligned box.

        Returns:
            Width computed by right - left
        """
        return self.right - self.left

    @property
    def height(self) -> float:
        """Height of the aligned box.

        Returns:
            Height computed by bottom - top
        """
        return self.bottom - self.top

    def pad(self, width: float, height: float) -> AlignedBox2f:
        """Pads the region by extending `width` and `height` on four sides.

        Args:
            width (float): length to pad on left and right sides
            height (float): length to pad on top and bottom sides
        Returns:
            a new AlignedBox2f object with padded region
        """
        return AlignedBox2f(
            self.left - width,
            self.top - height,
            self.right + width,
            self.bottom + height,
        )

    def array_ltrb(self) -> np.ndarray:
        """Converts the box into a float np.ndarray of shape (4,):  (left, top, right, bottom).

        Returns:
            a float np.ndarray of shape (4,) representing (left, top, right, bottom)
        """
        return np.array([self.left, self.top, self.right, self.bottom])

    def array_ltwh(self) -> np.ndarray:
        """Converts the box into a float np.ndarray of shape (4,): (left, top, width, height).

        Returns:
            a float np.ndarray of shape (4,) representing (left, top, width, height)
        """
        return np.array([self.left, self.top, self.width, self.height])

    def int_array_ltrb(self) -> np.ndarray:
        """Converts the box into an int np.ndarray of shape (4,): (left, top, width, height).

        Returns:
            an int np.ndarray of shape (4,) representing (left, top, right, bottom)
        """
        return self.array_ltrb().astype(int)

    def int_array_ltwh(self) -> np.ndarray:
        """Converts the box into an int np.ndarray of shape (4,): (left, top, width, height).

        Returns:
            an int np.ndarray of shape (4,) representing (left, top, width, height)
        """
        return self.array_ltwh().astype(int)

    def round(self) -> AlignedBox2f:
        """Rounds the float values to int.

        Returns:
            a new AlignedBox2f object with rounded values (still float)
        """
        return AlignedBox2f(
            np.round(self.left),
            np.round(self.top),
            np.round(self.right),
            np.round(self.bottom),
        )

    def clip(self, boundary: AlignedBox2f) -> AlignedBox2f:
        """Clips the region by the boundary

        Args:
            boundary (AlignedBox2f): boundary of box to be clipped
                (boundary.left: minimum left / right value,
                 boundary.top: minimum top / bottom value,
                 boundary.right: maximum left / right value,
                 boundary.bottom: maximum top / bottom value)
        Returns:
            a new clipped AlignedBox2f object
        """
        return AlignedBox2f(
            min(max(self.left, boundary.left), boundary.right),
            min(max(self.top, boundary.top), boundary.bottom),
            min(max(self.right, boundary.left), boundary.right),
            min(max(self.bottom, boundary.top), boundary.bottom),
        )


class CameraModel(abc.ABC):
    """
    Parameters
    ----------
    width, height : int
        Size of the sensor window

    f : float or tuple(float, float)
        Focal length

    c : tuple(float, float)
        Optical center in window coordinates

    T_world_from_eye : np.ndarray
        Camera's position and orientation in world space, represented as
        a 3x4 or 4x4 matrix.

        The matrix be a rigid transform (only rotation and translation).

        You can change a camera's extrinsics after construction by
        assigning to or modifying this matrix.

    serial : string
        Arbitrary string identifying the specific camera.

    Attributes
    ----------
    Most attributes are the same as constructor parameters.

    zmin
        Smallest z coordinate of a visible unit-length eye vector.
        (Unit-length) eye rays with z < zmin are known not to be visible
        without doing any extra work.

        This check is needed because for points far outside the window,
        as the distortion polynomial explodes and incorrectly maps some
        distant points back to coordinates inside the window.

        `zmin = cos(max_angle)`

    max_angle
        Maximum angle from +Z axis of a visible eye vector.
    """
    width: int
    height: int

    f: Tuple[float, float]
    c: Tuple[float, float]

    T_world_from_eye: np.ndarray

    _zmin: Optional[float]
    _max_angle: Optional[float]

    def __init__(
        self,
        width,
        height,
        f,
        c,
        T_world_from_eye=None,
        serial="",
    ):  # pylint: disable=super-init-not-called (see issue 4790 on pylint github)
        self.width = width
        self.height = height
        self.serial = serial

        # f can be either a scalar or (fx,fy) pair. We only fit scalars,
        # but may load (fx, fy) from a stored file.
        self.f = tuple(np.broadcast_to(f, 2))
        self.c = tuple(c)

        if T_world_from_eye is None:
            self.T_world_from_eye = np.eye(4)
        else:
            self.T_world_from_eye = geometry_util.as_4x4(T_world_from_eye, copy=True)
            if np.abs((self.T_world_from_eye.T @ self.T_world_from_eye)[:3, :3] - np.eye(3)).max() >= 1.0e-5:
                info_str = "camera T_world_from_eye must be a rigid transform\n"
                info_str = info_str + "T\n{}\n".format(self.T_world_from_eye.T)
                info_str = info_str + "(T*T_t - I).max()\n{}\n".format(
                    np.abs((self.T_world_from_eye.T @ self.T_world_from_eye)[:3, :3] - np.eye(3)).max()
                )
                raise ValueError(info_str)

        # These are computed only when needed, use the getters zmin() and max_angle()
        self._zmin = None
        self._max_angle = None

    def to_json(self):
        js = {}
        js["ImageSizeX"] = self.width
        js["ImageSizeY"] = self.height
        js["T_WorldFromCamera"] = self.T_world_from_eye.tolist()

        js["ModelViewMatrix"] = np.linalg.inv(self.T_world_from_eye).tolist()

        js["fx"], js["fy"] = np.asarray(self.f).tolist()
        js["cx"], js["cy"] = np.asarray(self.c).tolist()

        return js
