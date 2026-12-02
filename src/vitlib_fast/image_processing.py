"""VitLib-compatible image processing helpers (excluding file utilities)."""

from __future__ import annotations

import cv2
import numpy as np


def gamma_correction(img: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """Apply gamma correction and return uint8 pixels."""
    return (np.power(img / 255, 1 / gamma) * 255).astype(np.uint8)


def change_hue(img: np.ndarray, hue_degree: int) -> np.ndarray:
    """Shift the hue of a BGR image in OpenCV HSV space."""
    if len(img.shape) == 3:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[:, :, 0] = (hsv[:, :, 0] + hue_degree) % 180
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return img


def random_hue(img_list: list, hue_degree_range: tuple) -> list:
    """Apply one randomly selected hue shift to every image."""
    degree = np.random.randint(hue_degree_range[0], hue_degree_range[1])
    return [change_hue(img, degree) for img in img_list]


def change_saturation(img: np.ndarray, saturation_ratio: float) -> np.ndarray:
    """Scale saturation of a BGR image."""
    if len(img.shape) == 3:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation_ratio, 0, 255).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return img


def random_saturation(img_list: list, saturation_ratio_range: tuple) -> list:
    """Apply one random saturation ratio to every image."""
    ratio = np.random.uniform(saturation_ratio_range[0], saturation_ratio_range[1])
    return [change_saturation(img, ratio) for img in img_list]


def change_value(img: np.ndarray, value_ratio: float) -> np.ndarray:
    """Scale HSV value of a BGR image."""
    if len(img.shape) == 3:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * value_ratio, 0, 255).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return img


def random_value(img_list: list, value_ratio_range: tuple) -> list:
    """Apply one random value ratio to every image."""
    ratio = np.random.uniform(value_ratio_range[0], value_ratio_range[1])
    return [change_value(img, ratio) for img in img_list]


def change_contrast(img: np.ndarray, contrast_ratio: float) -> np.ndarray:
    """Scale BGR image contrast using OpenCV saturation arithmetic."""
    return cv2.convertScaleAbs(img, alpha=contrast_ratio) if len(img.shape) == 3 else img


def random_contrast(img_list: list, contrast_ratio_range: tuple) -> list:
    """Apply one random contrast ratio to every image."""
    ratio = np.random.uniform(contrast_ratio_range[0], contrast_ratio_range[1])
    return [change_contrast(img, ratio) for img in img_list]


def cut_image(img: np.ndarray, top_left: tuple, size: tuple) -> np.ndarray:
    """Crop an image from ``top_left`` with ``size=(height,width)``."""
    return img[top_left[0] : top_left[0] + size[0], top_left[1] : top_left[1] + size[1]]


def random_cut_image(img_list: list, size: tuple) -> list:
    """Crop all images at one shared random position."""
    shape = img_list[0].shape
    top_left = (np.random.randint(0, shape[0] - size[0]), np.random.randint(0, shape[1] - size[1]))
    return [cut_image(img, top_left, size) for img in img_list]


def select_cut_image(img_list: list, top_left: tuple, size: tuple) -> list:
    """Crop all images at one explicitly selected position."""
    return [cut_image(img, top_left, size) for img in img_list]


def rotate_image(img: np.ndarray, rotate_times: int) -> np.ndarray:
    """Rotate an image clockwise in 90-degree increments."""
    remainder = rotate_times % 4
    if remainder == 0:
        return img
    codes = {1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_COUNTERCLOCKWISE}
    return cv2.rotate(img, codes[remainder])


def random_rotate_image(img_list: list) -> list:
    """Rotate all images by one shared random right angle."""
    times = np.random.randint(0, 3)
    return [rotate_image(img, times) for img in img_list]


def flip_image(img: np.ndarray, flip_code: int) -> np.ndarray:
    """Flip an image using an OpenCV flip code."""
    return cv2.flip(img, flip_code)


def random_flip_image(img_list: list) -> list:
    """Flip all images with one shared random flip code."""
    flip_code = np.random.randint(-1, 2)
    if flip_code == 2:  # Kept for exact VitLib compatibility (currently unreachable).
        return img_list
    return [flip_image(img, flip_code) for img in img_list]


def img_show(img: np.ndarray):
    """Display an image in an OpenCV window until a key is pressed."""
    cv2.imshow("image", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
