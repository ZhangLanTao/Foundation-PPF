"""Synthesizes object templates."""

import os
import math
from functools import partial
from typing import Dict, Tuple, List, NamedTuple
import cv2
import numpy as np
from bop_toolkit_lib import inout, dataset_params
from bop_toolkit_lib.rendering import renderer
import bop_toolkit_lib.config as bop_config
from utils import json_util, geometry_util, misc
import utils.structs as structs
import multiprocessing


# Rendering parameters.
ambient_weight = 0.5  # Weight of ambient light [0, 1]
shading = "phong"  # 'flat', 'phong'

# Type of the renderer. Options: 'vispy', 'cpp', 'python'.
renderer_type = "vispy"


class GenTemplatesOpts(NamedTuple):
    """Options that can be specified via the command line."""

    output_dir: str = ""
    version: str = ""
    object_dataset: str = ""
    object_lids: list = ""

    # Viewpoint options.
    num_viewspheres: int = 1
    min_num_viewpoints: int = 57
    azimuth_range: Tuple[float, float] = (0.0, 360.0)
    elev_range: Tuple[float, float] = (-90.0, 90.0)
    num_inplane_rotations: int = 14
    inplane_rotation_range_degree: float = 360.0
    images_per_view: int = 1

    # Rendering options.
    ssaa_factor: float = 4.0

    # Cropping options.
    crop: bool = True
    crop_size: list[int, int] = [448, 448]

    # Other options.
    features_patch_size: int = 14
    save_templates: bool = True
    overwrite: bool = True
    debug: bool = False

    @classmethod
    def from_json(cls, json_file: str):
        config = json_util.load_json(json_file)

        # 读取 gen_templates_opts 部分
        opts = config.get("gen_templates_opts", {})

        return cls(
            output_dir=opts.get("output_dir", ""),
            version=opts.get("version", ""),
            object_dataset=opts.get("object_dataset", ""),
            object_lids=opts.get("object_lids"),
            num_viewspheres=opts.get("num_viewspheres", 1),
            min_num_viewpoints=opts.get("min_num_viewpoints", 57),
            azimuth_range=tuple(opts.get("azimuth_range", (0, 360))),
            elev_range=tuple(opts.get("elev_range", (-90, 90))),
            num_inplane_rotations=opts.get("num_inplane_rotations", 14),
            inplane_rotation_range_degree=opts.get("inplane_rotation_range_degree", 360),
            images_per_view=opts.get("images_per_view", 1),
            ssaa_factor=opts.get("ssaa_factor", 4.0),
            crop=opts.get("crop", True),
            crop_size=tuple(opts.get("crop_size", (448, 448))),
            features_patch_size=opts.get("features_patch_size", 14),
            save_templates=opts.get("save_templates", True),
            overwrite=opts.get("overwrite", True),
            debug=opts.get("debug", False),
        )


def fibonacci_sampling(n_pts: int, radius: float = 1.0) -> List[Tuple[float, float, float]]:
    """Fibonacci-based sampling of points on a sphere.

    Samples an odd number of almost equidistant 3D points from the Fibonacci
    lattice on a unit sphere.

    Ref:
    [1] https://arxiv.org/pdf/0912.4540.pdf
    [2] http://stackoverflow.com/questions/34302938/map-point-to-closest-point-on-fibonacci-lattice
    [3] http://stackoverflow.com/questions/9600801/evenly-distributing-n-points-on-a-sphere
    [4] https://www.openprocessing.org/sketch/41142

    Args:
        n_pts: Number of 3D points to sample (an odd number).
        radius: Radius of the sphere.
    Returns:
        List of 3D points on the sphere surface.
    """

    # Needs to be an odd number [1].
    assert n_pts % 2 == 1

    n_pts_half = int(n_pts / 2)

    phi = (math.sqrt(5.0) + 1.0) / 2.0  # Golden ratio.
    phi_inv = phi - 1.0
    ga = 2.0 * math.pi * phi_inv  # Complement to the golden angle.

    pts = []
    for i in range(-n_pts_half, n_pts_half + 1):
        lat = math.asin((2 * i) / float(2 * n_pts_half + 1))
        lon = (ga * i) % (2 * math.pi)

        # Convert the latitude and longitude angles to 3D coordinates.
        # Latitude (elevation) represents the rotation angle around the X axis.
        # Longitude (azimuth) represents the rotation angle around the Z axis.
        s = math.cos(lat) * radius
        x, y, z = math.cos(lon) * s, math.sin(lon) * s, math.tan(lat) * s
        pts.append([x, y, z])

    return pts


def sample_views(
    min_n_views: int,
    radius: float = 1.0,
    azimuth_range: Tuple[float, float] = (0, 360.0),
    elev_range: Tuple[float, float] = (-90.0, 90.0),
    mode: str = "fibonacci",
) -> Tuple[List[Dict[str, np.ndarray]], List[int]]:
    """Viewpoint sampling from a view sphere.

    Args:
        min_n_views: The min. number of points to sample on the whole sphere.
        radius: Radius of the sphere.
        azimuth_range: Azimuth range from which the viewpoints are sampled.
        elev_range: Elevation range from which the viewpoints are sampled.
        mode: Type of sampling (options: "fibonacci").
    Returns:
        List of views, each represented by a 3x3 ndarray with a rotation
        matrix and a 3x1 ndarray with a translation vector.
    """

    # Get points on a sphere.
    if mode == "fibonacci":
        n_views = min_n_views
        if n_views % 2 != 1:
            n_views += 1

        pts = fibonacci_sampling(n_views, radius=radius)
        pts_level = [0 for _ in range(len(pts))]
    else:
        raise ValueError("Unknown view sampling mode.")

    views = []
    for pt in pts:
        # Azimuth from (0, 2 * pi).
        azimuth = math.atan2(pt[1], pt[0])
        if azimuth < 0:
            azimuth += 2.0 * math.pi
        azimuth = math.degrees(azimuth)

        # Elevation from (-0.5 * pi, 0.5 * pi).
        a = np.linalg.norm(pt)
        b = np.linalg.norm([pt[0], pt[1], 0])
        elev = math.acos(b / a)
        if pt[2] < 0:
            elev = -elev
        elev = math.degrees(elev)

        if not (azimuth_range[0] <= azimuth <= azimuth_range[1] and elev_range[0] <= elev <= elev_range[1]):
            continue

        # Rotation matrix.
        # Adopted from gluLookAt function (uses OpenGL coordinate system):
        # [1] http://stackoverflow.com/questions/5717654/glulookat-explanation
        # [2] https://www.opengl.org/wiki/GluLookAt_code
        f = -np.array(pt)  # Forward direction.
        f /= np.linalg.norm(f)
        u = np.array([0.0, 0.0, 1.0])  # Up direction.
        s = np.cross(f, u)  # Side direction.
        if np.count_nonzero(s) == 0:
            # f and u are parallel, i.e. we are looking along or against Z axis.
            s = np.array([1.0, 0.0, 0.0])
        s /= np.linalg.norm(s)
        u = np.cross(s, f)  # Recompute up.
        R = np.array([[s[0], s[1], s[2]], [u[0], u[1], u[2]], [-f[0], -f[1], -f[2]]])

        # Convert from OpenGL to OpenCV coordinate system.
        R_yz_flip = geometry_util.rotation_matrix_numpy(math.pi, np.array([1, 0, 0]))[:3, :3]
        R = R_yz_flip.dot(R)

        # Translation vector.
        t = -R.dot(np.array(pt).reshape((3, 1)))

        views.append({"R": R, "t": t})

    return views, pts_level


def resize_image(
    image: np.ndarray,
    size: Tuple[int, int],
    interpolation=None,
) -> np.ndarray:
    """Resizes an image.

    Args:
      image: An input image.
      size: The size of the output image (width, height).
      interpolation: An interpolation method (a suitable one is picked if undefined).
    Returns:
      The resized image.
    """

    if interpolation is None:
        interpolation = cv2.INTER_AREA if image.shape[0] >= size[1] else cv2.INTER_LINEAR
    return cv2.resize(image, size, interpolation=interpolation)


def synthesize_templates(object_id, opts):
    OUTPUT_DIR = opts.output_dir
    datasets_path = bop_config.datasets_path
    bop_model_params = dataset_params.get_model_params(datasets_path=datasets_path, dataset_name=opts.object_dataset)
    bop_models_info = inout.load_json(bop_model_params['models_info_path'])

    # Generate templates for each specified object.
    model_info = bop_models_info[str(object_id)]
    # Use F that fills the whole image.
    render_radii = 500
    obj_diameter = model_info['diameter']
    width = opts.crop_size[0]
    height = opts.crop_size[1]
    fx = 0.9 * render_radii * width / obj_diameter
    fy = 0.9 * render_radii * height / obj_diameter
    template_camera_model = structs.CameraModel(
        width=width,
        height=height,
        f=(fx, fy),
        c=(width / 2, height / 2),
    )

    # Prepare a camera for rendering, upsampled for SSAA (supersampling anti-aliasing).
    render_camera_model = structs.CameraModel(
        width=int(template_camera_model.width * opts.ssaa_factor),
        height=int(template_camera_model.height * opts.ssaa_factor),
        f=(
            template_camera_model.f[0] * opts.ssaa_factor,
            template_camera_model.f[1] * opts.ssaa_factor,
        ),
        c=(template_camera_model.c[0] * opts.ssaa_factor, template_camera_model.c[1] * opts.ssaa_factor),
    )
    render_rgbd = renderer.create_renderer(
        render_camera_model.width, render_camera_model.height, renderer_type, mode="rgb+depth", shading=shading
    )
    render_rgbd.set_light_ambient_weight(ambient_weight)

    # Generate viewpoints from which the object model will be rendered.
    views_sphere = sample_views(
        min_n_views=opts.min_num_viewpoints,
        radius=render_radii,
        azimuth_range=opts.azimuth_range,
        elev_range=opts.elev_range,
        mode="fibonacci",
    )[0]

    # Add in-plane rotations.
    if opts.num_inplane_rotations == 1:
        views = views_sphere
    else:
        inplane_angle = math.pi * opts.inplane_rotation_range_degree / 180.0 / opts.num_inplane_rotations
        views = []
        for view_sphere in views_sphere:
            for inplane_id in range(opts.num_inplane_rotations):
                R_inplane = geometry_util.rotation_matrix_numpy(
                    inplane_angle * (inplane_id - opts.num_inplane_rotations / 2.0), np.array([0, 0, 1])
                )[:3, :3]
                views.append(
                    {
                        "R": R_inplane.dot(view_sphere["R"]),
                        "t": R_inplane.dot(view_sphere["t"]),
                    }
                )

    # Add the model to the renderer.
    model_path = bop_model_params["model_tpath"].format(obj_id=object_id)
    render_rgbd.add_object(object_id, model_path)

    # Prepare output folder.
    output_dir = os.path.join(
        OUTPUT_DIR,
        opts.version,
        opts.object_dataset,
        str(object_id),
    )
    print("output_dir: ", OUTPUT_DIR)
    if os.path.exists(output_dir) and not opts.overwrite:
        raise ValueError(f"Output directory already exists: {output_dir}")
    os.makedirs(output_dir, exist_ok=True)

    # Save parameters to a file.
    config_path = os.path.join(output_dir, "config.json")
    json_util.save_json(config_path, opts)

    # Prepare folder for saving templates.
    templates_rgb_dir = os.path.join(output_dir, "rgb")
    if opts.save_templates:
        os.makedirs(templates_rgb_dir, exist_ok=True)

    templates_depth_dir = os.path.join(output_dir, "depth")
    if opts.save_templates:
        os.makedirs(templates_depth_dir, exist_ok=True)

    templates_mask_dir = os.path.join(output_dir, "mask")
    if opts.save_templates:
        os.makedirs(templates_mask_dir, exist_ok=True)

    # Prepare a metadata list.
    metadata_list = []

    template_counter = 0
    for view_id, view in enumerate(views):
        print(f"Rendering object {object_id} from {opts.object_dataset}, view {view_id}/{len(views)}...")
        for _ in range(opts.images_per_view):
            # Transformation from model to camera.
            trans_m2c = structs.RigidTransform(R=view["R"], t=view["t"])

            # Transformation from camera to model.
            R_c2m = trans_m2c.R.T
            trans_c2m = structs.RigidTransform(R=R_c2m, t=-R_c2m.dot(trans_m2c.t))

            # Camera pose for rendering.
            trans_c2m_matrix = misc.get_rigid_matrix(trans_c2m)

            # Camera model for final template.
            template_camera_model_c2w = structs.CameraModel(
                width=template_camera_model.width,
                height=template_camera_model.height,
                f=template_camera_model.f,
                c=template_camera_model.c,
                T_world_from_eye=trans_c2m_matrix,
            )

            # Rendering.
            output = render_rgbd.render_object(
                object_id, view["R"], view["t"], *render_camera_model.f, *render_camera_model.c
            )

            # Downsample the renderings to the target size in case of SSAA.
            if opts.ssaa_factor != 1.0:
                target_size = (template_camera_model.width, template_camera_model.height)
                for output_key in output.keys():
                    if output_key == "rgb":
                        interpolation = cv2.INTER_AREA
                    else:
                        interpolation = cv2.INTER_NEAREST

                    output[output_key] = resize_image(
                        image=output[output_key],
                        size=target_size,
                        interpolation=interpolation,
                    )

            # Model and world coordinate frames are aligned.
            trans_m2w = structs.RigidTransform(R=np.eye(3), t=np.zeros((3, 1)))

            rgb_image = output["rgb"]
            depth_image = output["depth"]
            mask_image = np.where(depth_image > 0, 255, 0).astype(np.uint8)

            # Save template rgb, depth and mask.
            rgb_path = os.path.join(templates_rgb_dir, f"template_{template_counter:04d}.png")
            inout.save_im(rgb_path, rgb_image)

            depth_path = os.path.join(templates_depth_dir, f"template_{template_counter:04d}.npy")
            # inout.save_depth(depth_path, depth_image)
            np.save(depth_path, depth_image)

            # Save template mask.
            mask_path = os.path.join(templates_mask_dir, f"template_{template_counter:04d}.png")
            inout.save_im(mask_path, mask_image)

            data = {
                "dataset": opts.object_dataset,
                "lid": object_id,
                "template_id": template_counter,
                "pose": trans_m2w,
                "cameras": template_camera_model_c2w.to_json(),
                "rgb_image_path": rgb_path,
                "depth_map_path": depth_path,
                "binary_mask_path": mask_path,
            }

            metadata_list.append(data)

            template_counter += 1

    # Save the metadata to be read from object repre.
    metadata_path = os.path.join(output_dir, "metadata.json")
    json_util.save_json(metadata_path, metadata_list)


def main() -> None:
    num_workers = 8

    datasets_path = bop_config.datasets_path
    opts = GenTemplatesOpts().from_json("config/render_config/lmo.json")

    # Get IDs of objects to process.
    object_ids = opts.object_lids
    bop_model_params = dataset_params.get_model_params(datasets_path=datasets_path, dataset_name=opts.object_dataset)
    if object_ids is None:
        object_ids = bop_model_params["obj_ids"]

    # process in parallel
    with multiprocessing.Pool(num_workers) as pool:
        func = partial(synthesize_templates, opts=opts)
        pool.map(func, object_ids)
    # process sequentially for debug
    # for object_id in object_ids:
        # synthesize_templates(object_id, opts)


if __name__ == "__main__":
    main()
