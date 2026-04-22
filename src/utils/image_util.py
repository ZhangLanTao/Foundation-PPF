import numpy as np
import cv2


def down_sample(img, patch_size):
    """Downsamples the input image by dividing it into patches of a specified size
    and calculating the mean value of each patch to form the new image.
    """
    row, col = img.shape
    assert row % patch_size == 0 and col % patch_size == 0
    row = row // patch_size
    col = col // patch_size
    img_sub = np.zeros((row, col))
    for i in range(row):
        for j in range(col):
            img_sub[i, j] = img[
                i * patch_size : i * patch_size + patch_size, j * patch_size : j * patch_size + patch_size
            ].mean()
    return img_sub.astype(np.uint8)


def stamp_image(background_image, stamp_image, stamp_mask, stamp_position=None):
    """stamp image with mask

    Args:
        background_image: image to be stamped on
        stamp_image: image to be stamped
        stamp_mask: mask of the stamp image
        stamp_position: (up_pad, left_pad)

    Returns:
        result image, same shape as background_image
    """
    assert background_image.ndim == stamp_image.ndim
    channel = background_image.ndim
    image_h, image_w = background_image.shape[:2]
    stamp_h, stamp_w = stamp_image.shape[:2]

    if stamp_position is None:
        # default to center
        stamp_position = ((image_h - stamp_h) // 2, (image_w - stamp_w) // 2)

    pad_h, pad_w = image_h - stamp_h, image_w - stamp_w
    pad_u = stamp_position[0]
    pad_d = pad_h - pad_u
    pad_l = stamp_position[1]
    pad_r = pad_w - pad_l

    stamp_image_padded = cv2.copyMakeBorder(stamp_image, pad_u, pad_d, pad_l, pad_r, cv2.BORDER_CONSTANT, value=0)
    stamp_mask_padded = cv2.copyMakeBorder(stamp_mask, pad_u, pad_d, pad_l, pad_r, cv2.BORDER_CONSTANT, value=0)

    # clip mask to [0, 1], for (1-mask_value) convinence
    stamp_mask_padded = stamp_mask_padded.clip(0, 1)

    if channel == 3:
        return stamp_image_padded + background_image * (1 - stamp_mask_padded[:, :, np.newaxis].repeat(3, axis=2))
    if channel == 2:
        return stamp_image_padded + background_image * (1 - stamp_mask_padded)


def pad_image(image, up, down, left, right, default_value=None):
    """pad image with up, down, left, right. Allowing negative padding."""
    up = int(up)
    down = int(down)
    left = int(left)
    right = int(right)
    
    if default_value is None:
        default_value = 0
    h, w = image.shape[:2]

    # Calculate new dimensions
    new_h = h + up + down
    new_w = w + left + right

    # Check if the new dimensions are valid
    if new_h <= 0 or new_w <= 0:
        raise ValueError("Padding would result in an image with zero or negative size")

    # Determine the number of channels
    if len(image.shape) == 2:
        # Grayscale image
        padded = np.full((new_h, new_w), default_value, dtype=image.dtype)
    else:
        # Color image (RGB or RGBA)
        padded = np.full((new_h, new_w, image.shape[2]), default_value, dtype=image.dtype)

    # Calculate source and destination regions
    src_top = max(0, -up)
    src_bottom = min(h, h + down)
    src_left = max(0, -left)
    src_right = min(w, w + right)

    dst_top = max(0, up)
    dst_bottom = dst_top + (src_bottom - src_top)
    dst_left = max(0, left)
    dst_right = dst_left + (src_right - src_left)

    # Copy the original image to the padded image
    padded[dst_top:dst_bottom, dst_left:dst_right] = image[src_top:src_bottom, src_left:src_right]

    return padded


def crop_image_to_match_patch_size(image, patch_size):
    """Crop image to match the patch size"""
    __image_height, __image_width = image.shape[:2]
    num_patches_h = 2 * (__image_height // (2 * patch_size))  # 2* garentee the number of patches is even
    num_patches_w = 2 * (__image_width // (2 * patch_size))
    image_height = num_patches_h * patch_size
    image_width = num_patches_w * patch_size
    image_crop_info = np.array(
        [
            __image_height // 2 - image_height // 2,
            __image_height // 2 + image_height // 2,
            __image_width // 2 - image_width // 2,
            __image_width // 2 + image_width // 2,
        ]
    )
    return image[image_crop_info[0] : image_crop_info[1], image_crop_info[2] : image_crop_info[3]]

def resize_image_no_interpolation(image, target_size):
    """Resize image to target size without interpolation, only remain original pixels. New pixels are set to 0."""
    h, w = image.shape[:2]
    new_h, new_w = target_size
    scale_h = new_h / h
    scale_w = new_w / w

    if image.ndim == 2:
        new_image = np.zeros((new_h, new_w), dtype=image.dtype)
    elif image.ndim == 3:
        new_image = np.zeros((new_h, new_w, image.shape[2]), dtype=image.dtype)
    for i in range(h):
        for j in range(w):
            new_i = int(i * scale_h)
            new_j = int(j * scale_w)
            new_image[new_i, new_j] = image[i, j]
    return new_image
