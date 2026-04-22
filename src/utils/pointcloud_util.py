import os
import open3d as o3d
import numpy as np
import pymeshlab


# depth image to pointcloud
def depth_to_pointcloud(
    depth, camera_matrix, color=None, mask=None, normal_map=None, depth_trunc=None, point_bias=None
):
    """depth image to pointcloud

    Args:
        depth (ndarray): depth image
        camera_matrix (ndarray): camera intrinsic matrix
        color (optional): color image.
        mask (optional): invalid pixels will be removed from the output.
        normal_map (optional): shape h*w*3.
        depth_trunc (optional): int, pixels will be removed from the output if d < depth_trunc.

    Returns:
        _type_: _description_
    """
    points = colors = normals = None
    if mask is None:
        mask = np.ones(depth.shape, dtype=np.uint8)
    if depth_trunc is not None and depth_trunc > 0:
        mask_trunc = depth >= depth_trunc
        mask = mask & mask_trunc
    pixels = np.array(np.where(mask)).T
    z = depth[pixels[:, 0], pixels[:, 1]]
    x = (pixels[:, 1] - camera_matrix[0, 2]) * z / camera_matrix[0, 0]
    y = (pixels[:, 0] - camera_matrix[1, 2]) * z / camera_matrix[1, 1]

    if color is not None:
        colors = color[pixels[:, 0], pixels[:, 1]]
    if normal_map is not None:
        normals = normal_map[pixels[:, 0], pixels[:, 1]]

    points = np.stack([x, y, z], axis=1)
    if point_bias is not None:
        points += point_bias
    return np_to_pcd(points, colors, normals)


def np_to_pcd(points, colors=None, normals=None):
    """Convert numpy array to open3d pointcloud
    Args:
        points colors normals (np.array): shape (N, 3), or (N1, N2, 3)
        The data is collapsed to (-1, 3) anyway.
    """
    pcd = o3d.geometry.PointCloud()
    if points.size == 0:
        return pcd

    pcd.points = o3d.utility.Vector3dVector(points.reshape(-1, 3))
    if colors is not None:
        assert colors.shape == points.shape, "colors shape must be same as points shape"
        max_color = np.max(colors)
        if max_color > 1:
            pcd.colors = o3d.utility.Vector3dVector(colors.reshape(-1, 3) / 255.0)
        else:
            pcd.colors = o3d.utility.Vector3dVector(colors.reshape(-1, 3))
    if normals is not None:
        assert normals.shape == points.shape, "normals shape must be same as points shape"
        pcd.normals = o3d.utility.Vector3dVector(normals.reshape(-1, 3).astype(np.float64))
    return pcd


def crop_pointcloud_roi_bbx(pcd, original_image_shape, roi_box):
    """crop pointcloud by roi_box, the pointcloud should match the original depth image shape,
    points are stacked to shape (-1, 3)

    Args:
        pcd (o3d.geometry.PointCloud)
        roi_box (list[]): [h1, h2, w1, w2]
    """
    assert isinstance(pcd, o3d.geometry.PointCloud), "pcd must be an instance of open3d.geometry.PointCloud"
    assert isinstance(roi_box, list), "roi_box must be an instance of list"
    assert len(roi_box) == 4, "roi_box must be a list of 4 elements"
    points = np.asarray(pcd.points).reshape((original_image_shape[0], original_image_shape[1], 3))[
        roi_box[0] : roi_box[1], roi_box[2] : roi_box[3], :
    ]
    if pcd.normals is not None:
        normals = np.asarray(pcd.normals).reshape((original_image_shape[0], original_image_shape[1], 3))[
            roi_box[0] : roi_box[1], roi_box[2] : roi_box[3], :
        ]
    else:
        normals = None
    if pcd.colors is not None:
        colors = np.asarray(pcd.colors).reshape((original_image_shape[0], original_image_shape[1], 3))[
            roi_box[0] : roi_box[1], roi_box[2] : roi_box[3], :
        ]
    else:
        colors = None
    return np_to_pcd(points, colors=colors, normals=normals)


def crop_pointcloud_roi_mask(pcd, original_image_shape, roi_mask):
    """crop pointcloud by roi_mask, the pointcloud should match the original depth image shape,
    points are stacked to shape (-1, 3)

    Args:
        pcd (o3d.geometry.PointCloud)
        roi_mask (ndarray): mask with same shape as depth image
    """
    assert isinstance(pcd, o3d.geometry.PointCloud), "pcd must be an instance of open3d.geometry.PointCloud"
    assert isinstance(roi_mask, np.ndarray), "roi_mask must be an instance of np.ndarray"
    assert len(roi_mask.shape) == 2, "roi_mask must be a 2D array"
    points = np.asarray(pcd.points).reshape((original_image_shape[0], original_image_shape[1], 3))[roi_mask > 0]
    if pcd.normals is not None:
        normals = np.asarray(pcd.normals).reshape((original_image_shape[0], original_image_shape[1], 3))[roi_mask > 0]
    else:
        normals = None
    if pcd.colors is not None:
        colors = np.asarray(pcd.colors).reshape((original_image_shape[0], original_image_shape[1], 3))[roi_mask > 0]
    else:
        colors = None
    return np_to_pcd(points, colors=colors, normals=normals)


def save_pcd(path, pcd):
    dir = os.path.dirname(path)
    if (dir != '') and (not os.path.exists(dir)):
        os.makedirs(dir)
    o3d.io.write_point_cloud(path, pcd, write_ascii=True)


def save_mesh(path, mesh):
    if not os.path.exists(os.path.dirname(path)):
        os.makedirs(os.path.dirname(path))
    o3d.io.write_triangle_mesh(path, mesh, write_ascii=True)

def load_mesh(path: str, to_open3d_t=False) -> o3d.geometry.TriangleMesh:
    """Load mesh from file."""
    if not isinstance(path, str):
        raise TypeError("path must be str")
    if not os.path.exists(path):
        raise FileNotFoundError(f"File {path} does not exist")

    mesh = o3d.io.read_triangle_mesh(path, True)
    if not mesh.has_triangles():
        raise ValueError(f"Mesh in {path} is empty or invalid")
    if to_open3d_t:
        mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    return mesh

def save_meshlab_proj(filename: str, component_files: list[str]) -> None:
    dir_path = os.path.dirname(filename)
    if dir_path != '' and not os.path.exists(dir_path):
        os.makedirs(dir_path)
    ms = pymeshlab.MeshSet()
    for f in component_files:
        ms.load_new_mesh(f)
    ms.save_project(os.path.abspath(filename))