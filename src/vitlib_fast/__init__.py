"""Fast, result-compatible implementations of VitLib's evaluation functions."""

from __future__ import annotations

import importlib.util
import os
import warnings
from importlib.metadata import PackageNotFoundError, version as distribution_version
from typing import Literal

import cv2
import numpy as np

from . import _native
from .async_eval import AsyncEvaluator
from .image_processing import (
    change_contrast,
    change_hue,
    change_saturation,
    change_value,
    cut_image,
    flip_image,
    gamma_correction,
    img_show,
    random_contrast,
    random_cut_image,
    random_flip_image,
    random_hue,
    random_rotate_image,
    random_saturation,
    random_value,
    rotate_image,
    select_cut_image,
)

try:
    __version__ = distribution_version("vitlib-fast")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    "AsyncEvaluator",
    "small_area_reduction_nofix",
    "small_area_reduction",
    "detect_deleted_area_candidates",
    "extract_threshold_values",
    "NWG_nofix",
    "NWG",
    "modify_line_width",
    "evaluate_membrane_prediction",
    "evaluate_membrane_prediction_nwg",
    "evaluate_membrane_prediction_range",
    "evaluate_membrane_prediction_map",
    "calc_contour_areas",
    "calc_standard_nuclear_area",
    "make_nuclear_evaluate_images",
    "euclidean_distance",
    "evaluate_nuclear_prediction",
    "evaluate_nuclear_prediction_range",
    "gamma_correction",
    "change_hue",
    "random_hue",
    "change_saturation",
    "random_saturation",
    "change_value",
    "random_value",
    "change_contrast",
    "random_contrast",
    "cut_image",
    "random_cut_image",
    "select_cut_image",
    "rotate_image",
    "random_rotate_image",
    "flip_image",
    "random_flip_image",
    "img_show",
    "backend_info",
]


def _image(value: np.ndarray, name: str) -> np.ndarray:
    # Keep torch optional: training environments already provide it, while the
    # standalone CPU wheel does not need to depend on a multi-gigabyte package.
    if value.__class__.__module__.split(".", 1)[0] == "torch":
        import torch

        tensor = value.detach()
        if tensor.ndim != 2:
            raise ValueError(f"{name} must be a 2-D grayscale image")
        # Convert on the source device first so CUDA->host traffic stays at one
        # byte/pixel. This is the exact CPU fallback until fused CUDA kernels
        # are selected by the dispatcher.
        tensor = tensor.to(dtype=torch.uint8)
        if tensor.device.type != "cpu":
            tensor = tensor.to(device="cpu")
        value = tensor.contiguous().numpy()
    elif hasattr(value, "__cuda_array_interface__"):
        from .cuda_backend import _as_cpu

        value = _as_cpu(value)
    array = np.asarray(value)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-D grayscale image")
    return np.ascontiguousarray(array, dtype=np.uint8)


def _use_cuda(value) -> bool:
    if os.environ.get("VITLIB_FAST_BACKEND", "auto").lower() == "cpu":
        return False
    from .cuda_backend import is_cuda_input

    return is_cuda_input(value) and importlib.util.find_spec("cupy") is not None


def _batch_view(value, name: str):
    """Return an [N,H,W] view, or None when value is one [H,W] image."""
    shape = tuple(int(v) for v in getattr(value, "shape", ()))
    if len(shape) == 2:
        return None
    if len(shape) == 3:
        if shape[0] == 0:
            raise ValueError(f"{name} batch must not be empty")
        return value
    if len(shape) == 4:
        if shape[0] == 0:
            raise ValueError(f"{name} batch must not be empty")
        if shape[1] != 1:
            raise ValueError(f"{name} must have one channel when shaped [N,C,H,W]")
        return value[:, 0]
    raise ValueError(f"{name} must be shaped [H,W], [N,H,W], or [N,1,H,W]")


def _batch_pair(pred_img, ans_img):
    pred_batch = _batch_view(pred_img, "pred_img")
    if pred_batch is None:
        if _batch_view(ans_img, "ans_img") is not None:
            raise ValueError("ans_img cannot be batched when pred_img is a single image")
        return None
    ans_batch = _batch_view(ans_img, "ans_img")
    pred_shape = tuple(int(v) for v in pred_batch.shape)
    if ans_batch is None:
        ans_shape = tuple(int(v) for v in ans_img.shape)
        if pred_shape[1:] != ans_shape:
            raise ValueError("pred_img and ans_img spatial shapes must match")
        return pred_batch, ans_img, True
    ans_shape = tuple(int(v) for v in ans_batch.shape)
    if pred_shape != ans_shape:
        raise ValueError("pred_img and ans_img batch shapes must match")
    return pred_batch, ans_batch, False


def _stack_images(images):
    first_module = images[0].__class__.__module__.split(".", 1)[0]
    if first_module == "torch":
        import torch

        return torch.stack(images)
    if first_module == "cupy":
        import cupy as cp

        return cp.stack(images)
    return np.stack(images)


def _thresholds(image: np.ndarray, min_th: int, max_th: int, step_th: int, otsu: bool) -> list[int]:
    if step_th <= 0:
        raise ValueError("step_th must be greater than zero")
    if otsu:
        return [int(cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])]
    values = np.unique(image[image != 0]).astype(np.int16) - 1
    values = values[(values >= min_th) & (values < max_th)][::step_th]
    if values.size == 0:
        # Preserve VitLib's observable CPython integer-set iteration order.
        values = np.asarray(list(set((min_th, max_th))), dtype=np.uint8)
    return [int(v) for v in values]


def small_area_reduction_nofix(img: np.ndarray, area_th: int = 100) -> np.ndarray:
    """Compatibility alias of :func:`small_area_reduction`."""
    return small_area_reduction(img, area_th)


def small_area_reduction(img: np.ndarray, area_th: int = 100) -> np.ndarray:
    """Remove 8-connected foreground components whose area is at most ``area_th``.

    CUDA inputs stay on their source device. Batched inputs may be shaped
    ``[N,H,W]`` or ``[N,1,H,W]``.
    """
    batch = _batch_view(img, "img")
    if batch is not None:
        return _stack_images([small_area_reduction(batch[i], area_th) for i in range(len(batch))])
    if _use_cuda(img):
        from .cuda_backend import small_area_reduction as cuda_reduce

        try:
            return cuda_reduce(img, area_th)
        except MemoryError:
            pass
    src = _image(img, "img")
    _, labels, stats, _ = cv2.connectedComponentsWithStats(src)
    areas = stats[:, cv2.CC_STAT_AREA]
    return np.ascontiguousarray(((labels != 0) & (areas[labels] > area_th)).astype(np.uint8))


def detect_deleted_area_candidates(
    img: np.ndarray, min_area: int = 0, max_area: int | None = None
) -> np.ndarray:
    """Return sorted component areas eligible as deletion thresholds."""
    src = _image(img, "img")
    stats = cv2.connectedComponentsWithStats(src)[2][:, cv2.CC_STAT_AREA].copy()
    stats[0] = 0
    if max_area is not None:
        stats = stats[stats < max_area]
    return np.unique(stats[stats >= min_area]).astype(np.int32, copy=False)


def extract_threshold_values(img: np.ndarray, min_th: int = 0, max_th: int = 255) -> np.ndarray:
    """Extract VitLib-compatible threshold candidates from nonzero intensities."""
    src = _image(img, "img")
    values = np.unique(src[src != 0]) - np.uint8(1)
    return values[(values >= min_th) & (values < max_th)]


def NWG(img: np.ndarray, symmetric: bool = False, multithread: bool = True) -> np.ndarray:
    """Apply NWG thinning to a binary image or batch.

    Input pixels follow VitLib's ``0``/``255`` convention. CUDA PyTorch and
    CuPy inputs are evaluated on-device and returned in the same framework.
    ``multithread`` is retained for source compatibility; scheduling is chosen
    automatically by the native backend.
    """
    del multithread  # Native scheduling is selected from image size and memory budget.
    batch = _batch_view(img, "img")
    if batch is not None:
        return _stack_images([NWG(batch[i], symmetric=symmetric) for i in range(len(batch))])
    if _use_cuda(img):
        from .cuda_backend import nwg as cuda_nwg

        try:
            return cuda_nwg(img, symmetric)
        except MemoryError:
            pass
    return _native.nwg(_image(img, "img"), bool(symmetric))


def NWG_nofix(img: np.ndarray, symmetric: bool = False) -> np.ndarray:
    """Compatibility alias of :func:`NWG`."""
    return NWG(img, symmetric=symmetric)


def modify_line_width(img: np.ndarray, radius: int = 1) -> np.ndarray:
    """Dilate a ``0``/``1`` binary image with an integer-radius disk."""
    batch = _batch_view(img, "img")
    if batch is not None:
        return _stack_images([modify_line_width(batch[i], radius) for i in range(len(batch))])
    if _use_cuda(img):
        from .cuda_backend import modify_line_width as cuda_modify

        try:
            return cuda_modify(img, radius)
        except MemoryError:
            pass
    return _native.dilate_disk(_image(img, "img"), int(radius))


def _membrane_metrics(pred_thin: np.ndarray, ans_thin: np.ndarray, del_area: int, radius: int) -> dict[str, float | int]:
    pred01 = (pred_thin // 255).astype(np.uint8)
    ans01 = (ans_thin // 255).astype(np.uint8)
    kept = small_area_reduction(pred01, del_area)
    pred_fat = modify_line_width(kept, radius)
    ans_fat = modify_line_width(ans01, radius)
    membrane = int(np.sum(ans01, dtype=np.int64))
    tip = int(np.count_nonzero((pred_fat == 1) & (ans01 == 1)))
    miss = int(np.count_nonzero((kept == 1) & (ans_fat != 1)))
    precision = tip / (tip + miss) if tip + miss else 0.0
    recall = tip / membrane if membrane else 0.0
    fmeasure = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "fmeasure": fmeasure,
            "membrane_length": membrane, "tip_length": tip, "miss_length": miss}


def evaluate_membrane_prediction(
    pred_img: np.ndarray,
    ans_img: np.ndarray,
    threshold: int = 127,
    del_area: int = 100,
    symmetric: bool = False,
    radius: int = 3,
    otsu: bool = False,
) -> dict:
    """Evaluate one membrane prediction at one threshold and deletion area."""
    pred = _image(pred_img, "pred_img")
    ans = _image(ans_img, "ans_img")
    if otsu:
        threshold, pred_th = cv2.threshold(pred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        threshold = int(threshold)
    else:
        pred_th = cv2.threshold(pred, threshold, 255, cv2.THRESH_BINARY)[1]
    ans_th = cv2.threshold(ans, 127, 255, cv2.THRESH_BINARY)[1]
    result = _membrane_metrics(NWG(pred_th, symmetric), NWG(ans_th, symmetric), del_area, radius)
    result.update(threshold=threshold, del_area=del_area, radius=radius)
    return result


def evaluate_membrane_prediction_nwg(
    pred_img_th_nwg: np.ndarray,
    ans_img_th_nwg: np.ndarray,
    threshold: int = 127,
    del_area: int = 100,
    radius: int = 3,
) -> dict:
    """Evaluate membrane metrics from images already thinned by NWG."""
    result = _membrane_metrics(
        _image(pred_img_th_nwg, "pred_img_th_nwg"),
        _image(ans_img_th_nwg, "ans_img_th_nwg"),
        del_area,
        radius,
    )
    result.update(threshold=threshold, del_area=del_area, radius=radius)
    return result


def evaluate_membrane_prediction_range(
    pred_img: np.ndarray,
    ans_img: np.ndarray,
    radius: int = 3,
    min_th: int = 0,
    max_th: int = 255,
    step_th: int = 1,
    min_area: int = 0,
    max_area: int | None = None,
    step_area: int = 1,
    symmetric: bool = False,
    otsu: bool = False,
    verbose: bool = False,
) -> np.ndarray:
    """Evaluate membrane metrics over threshold and component-area candidates.

    A single image returns an ``[K,8]`` float64 array with columns
    ``threshold, del_area, precision, recall, fmeasure, membrane_length,
    tip_length, miss_length``. A batch returns one such array per image because
    ``K`` may differ. CUDA batches are processed sequentially to bound VRAM.
    """
    batch = _batch_pair(pred_img, ans_img)
    if batch is not None:
        pred_batch, ans_batch, broadcast_answer = batch
        return [
            evaluate_membrane_prediction_range(
                pred_batch[i], ans_batch if broadcast_answer else ans_batch[i],
                radius, min_th, max_th, step_th, min_area, max_area, step_area,
                symmetric, otsu, verbose,
            )
            for i in range(len(pred_batch))
        ]
    if _use_cuda(pred_img):
        from .cuda_backend import evaluate_membrane_prediction_range as cuda_evaluate

        try:
            return cuda_evaluate(
                pred_img, ans_img, radius, min_th, max_th, step_th, min_area,
                max_area, step_area, symmetric, otsu, verbose,
            )
        except MemoryError:
            pass
    pred = _image(pred_img, "pred_img")
    ans = _image(ans_img, "ans_img")
    result = _native.membrane_range(
        pred,
        ans,
        int(radius),
        _thresholds(pred, min_th, max_th, step_th, otsu),
        int(min_area),
        max_area,
        int(step_area),
        bool(symmetric),
    )
    if verbose:
        print(f"Evaluated {len(result)} membrane parameter combinations")
    return result


def evaluate_membrane_prediction_map(
    pred_img: np.ndarray,
    ans_img: np.ndarray,
    threshold: int = 127,
    del_area: int = 100,
    symmetric: bool = False,
    radius: int = 3,
    otsu: bool = False,
    eval_size: int = 256,
    map_step: int = 1,
) -> np.ndarray:
    """Create a dense map of local membrane F-measures.

    Batched inputs return ``[N,H,W]`` on the host. The potentially large map
    result is float64 for VitLib compatibility.
    """
    batch = _batch_pair(pred_img, ans_img)
    if batch is not None:
        pred_batch, ans_batch, broadcast_answer = batch
        return np.stack([
            evaluate_membrane_prediction_map(
                pred_batch[i], ans_batch if broadcast_answer else ans_batch[i],
                threshold, del_area, symmetric, radius, otsu, eval_size, map_step,
            )
            for i in range(len(pred_batch))
        ])
    if _use_cuda(pred_img):
        from .cuda_backend import evaluate_membrane_prediction_map as cuda_evaluate

        try:
            return cuda_evaluate(
                pred_img, ans_img, threshold, del_area, symmetric, radius,
                otsu, eval_size, map_step,
            )
        except MemoryError:
            pass
    pred = _image(pred_img, "pred_img")
    ans = _image(ans_img, "ans_img")
    if otsu:
        threshold = int(cv2.threshold(pred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    return _native.membrane_map(
        pred,
        ans,
        int(threshold),
        int(del_area),
        bool(symmetric),
        int(radius),
        int(eval_size),
        int(map_step),
    )


def calc_contour_areas(img: np.ndarray) -> np.ndarray:
    """Return OpenCV contour areas as float32 values."""
    src = _image(img, "img")
    contours = cv2.findContours(src, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)[0]
    return np.asarray([cv2.contourArea(contour) for contour in contours], dtype=np.float32)


def calc_standard_nuclear_area(
    ans_img: np.ndarray, lower_ratio: float = 17, higher_ratio: float = 0
) -> float:
    """Estimate the representative nuclear area after trimming area tails."""
    if lower_ratio + higher_ratio < 0 or lower_ratio + higher_ratio > 100:
        raise ValueError("lower_ratio + higher_ratio must be in the range of 0-100")
    ans = _image(ans_img, "ans_img")
    if len(np.unique(ans)) not in (1, 2):
        warnings.warn("ans_imgは二値画像ではありません。閾値127で二値化を行います。", UserWarning)
        ans = cv2.threshold(ans, 127, 255, cv2.THRESH_BINARY)[1]
    areas = calc_contour_areas(ans)
    lower = int(len(areas) * lower_ratio / 100)
    higher = int(len(areas) * higher_ratio / 100)
    return float(np.float32(np.mean(np.sort(areas)[lower : len(areas) - higher], dtype=np.float32)))


def make_nuclear_evaluate_images(
    ans_img: np.ndarray,
    bf_img: np.ndarray,
    care_rate: float = 75,
    lower_ratio: float = 17,
    higher_ratio: float = 0,
) -> dict[str, np.ndarray]:
    """Build the colored, care, and no-care reference images used for evaluation."""
    ans = _image(ans_img, "ans_img")
    if len(np.unique(ans)) not in (1, 2):
        warnings.warn("ans_imgは二値画像ではありません。閾値127で二値化を行います。", UserWarning)
        ans = cv2.threshold(ans, 127, 255, cv2.THRESH_BINARY)[1]
    contours = cv2.findContours(ans, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)[0]
    standard = calc_standard_nuclear_area(ans, lower_ratio, higher_ratio)
    boundary = float(care_rate) / 100.0 * standard
    red_contours = [c for c in contours if cv2.contourArea(c) < boundary]
    green_contours = [c for c in contours if cv2.contourArea(c) >= boundary]
    eval_img = np.asarray(bf_img, dtype=np.uint8).copy()
    red_img = np.zeros_like(ans)
    green_img = np.zeros_like(ans)
    for contour in red_contours:
        points = contour[:, 0, :]
        cv2.fillPoly(eval_img, [points], (0, 0, 255), lineType=cv2.LINE_8)
        cv2.fillPoly(red_img, [points], 255, lineType=cv2.LINE_8)
    for contour in green_contours:
        points = contour[:, 0, :]
        cv2.fillPoly(eval_img, [points], (0, 255, 0), lineType=cv2.LINE_8)
        cv2.fillPoly(green_img, [points], 255, lineType=cv2.LINE_8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    red_img = cv2.morphologyEx(red_img, cv2.MORPH_OPEN, kernel, iterations=2)
    return {"eval_img": eval_img, "red_img": red_img, "green_img": green_img}


def euclidean_distance(ext_centroid, ans_centroids) -> np.ndarray:
    """Return the closest centroid index and Euclidean distance."""
    ext = np.asarray(ext_centroid, dtype=np.float64)
    answers = np.asarray(ans_centroids, dtype=np.float64)
    best = np.float32(np.finfo(np.float32).max)
    index = -1
    for i in range(len(answers)):
        distance = np.float32((ext[0] - answers[i, 0]) ** 2 + (ext[1] - answers[i, 1]) ** 2)
        if distance < best:
            best = distance
            index = i
    return np.asarray([index, np.sqrt(best)], dtype=np.float64)


def _nuclear_reference_images(
    ans_img: np.ndarray, care_rate: float, lower_ratio: float, higher_ratio: float
) -> tuple[np.ndarray, np.ndarray]:
    if lower_ratio + higher_ratio < 0 or lower_ratio + higher_ratio > 100:
        raise ValueError("lower_ratio + higher_ratio must be in the range of 0-100")
    if len(np.unique(ans_img)) not in (1, 2):
        warnings.warn("ans_imgは二値画像ではありません。閾値127で二値化を行います。", UserWarning)
        ans_img = cv2.threshold(ans_img, 127, 255, cv2.THRESH_BINARY)[1]
    contours = cv2.findContours(ans_img, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)[0]
    areas = np.asarray([cv2.contourArea(c) for c in contours], dtype=np.float32)
    lo = int(len(areas) * lower_ratio / 100)
    hi = int(len(areas) * higher_ratio / 100)
    selected = np.sort(areas)[lo : len(areas) - hi]
    standard = np.mean(selected, dtype=np.float32)
    # Cython promotes the division/multiplication expression to double even
    # though the stored standard area is float32.
    boundary = float(care_rate) / 100.0 * float(standard)
    red = np.zeros_like(ans_img)
    green = np.zeros_like(ans_img)
    for contour in contours:
        # VitLib recomputes contourArea here (double) instead of comparing its
        # float32 cache from calc_contour_areas.
        target = green if cv2.contourArea(contour) >= boundary else red
        cv2.fillPoly(target, [contour[:, 0, :]], 255, lineType=cv2.LINE_8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return green, cv2.morphologyEx(red, cv2.MORPH_OPEN, kernel, iterations=2)


def evaluate_nuclear_prediction(
    pred_img: np.ndarray,
    ans_img: np.ndarray,
    care_rate: float = 75,
    lower_ratio: float = 17,
    higher_ratio: float = 0,
    threshold: int = 127,
    del_area: int = 0,
    eval_mode: Literal["inclusion", "proximity", "iou"] = "inclusion",
    distance: int = 5,
) -> dict:
    """Evaluate one nuclear prediction using inclusion, proximity, or IoU."""
    pred = _image(pred_img, "pred_img")
    ans = _image(ans_img, "ans_img")
    if pred.shape != ans.shape:
        raise ValueError("pred_img and ans_img must have the same shape")
    green, red = _nuclear_reference_images(ans, care_rate, lower_ratio, higher_ratio)
    _, care_labels, care_stats, care_centroids = cv2.connectedComponentsWithStats(green)
    _, no_labels, _, no_centroids = cv2.connectedComponentsWithStats(red)
    binary = cv2.threshold(pred, threshold, 255, cv2.THRESH_BINARY)[1]
    _, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
    metrics = _native.nuclear_eval(
        labels,
        stats,
        centroids,
        [int(del_area)],
        care_labels,
        care_stats,
        care_centroids,
        no_labels,
        no_centroids,
        eval_mode,
        int(distance),
    )[0]
    if eval_mode == "iou":
        return {"iou": float(metrics[0]), "threshold": threshold, "del_area": del_area}
    return {
        "precision": float(metrics[0]),
        "recall": float(metrics[1]),
        "fmeasure": float(metrics[2]),
        "threshold": threshold,
        "del_area": del_area,
        "correct_num": int(metrics[3]),
        "conformity_bottom": int(metrics[4]),
        "care_num": int(metrics[5]),
    }


def evaluate_nuclear_prediction_range(
    pred_img: np.ndarray,
    ans_img: np.ndarray,
    care_rate: float = 75,
    lower_ratio: float = 17,
    higher_ratio: float = 0,
    min_th: int = 0,
    max_th: int = 255,
    step_th: int = 1,
    min_area: int = 0,
    max_area: int | None = None,
    step_area: int = 1,
    eval_mode: Literal["inclusion", "proximity", "iou"] = "inclusion",
    distance: int = 5,
    otsu: bool = False,
    verbose: bool = False,
) -> np.ndarray:
    """Evaluate nuclear metrics over threshold and component-area candidates.

    A single image returns an ``[K,8]`` array. For inclusion and proximity the
    columns are ``threshold, del_area, precision, recall, fmeasure,
    correct_num, conformity_bottom, care_num``. IoU uses its compatible VitLib
    layout. A batch returns one array per image.
    """
    batch = _batch_pair(pred_img, ans_img)
    if batch is not None:
        pred_batch, ans_batch, broadcast_answer = batch
        return [
            evaluate_nuclear_prediction_range(
                pred_batch[i], ans_batch if broadcast_answer else ans_batch[i],
                care_rate, lower_ratio, higher_ratio, min_th, max_th, step_th,
                min_area, max_area, step_area, eval_mode, distance, otsu, verbose,
            )
            for i in range(len(pred_batch))
        ]
    if _use_cuda(pred_img):
        from .cuda_backend import evaluate_nuclear_prediction_range as cuda_evaluate

        try:
            return cuda_evaluate(
                pred_img, ans_img, care_rate, lower_ratio, higher_ratio, min_th,
                max_th, step_th, min_area, max_area, step_area, eval_mode,
                distance, otsu, verbose,
            )
        except MemoryError:
            pass
    if step_area <= 0:
        raise ValueError("step_area must be greater than zero")
    pred = _image(pred_img, "pred_img")
    ans = _image(ans_img, "ans_img")
    if pred.shape != ans.shape:
        raise ValueError("pred_img and ans_img must have the same shape")
    green, red = _nuclear_reference_images(ans, care_rate, lower_ratio, higher_ratio)
    _, care_labels, care_stats, care_centroids = cv2.connectedComponentsWithStats(green)
    _, no_labels, _, no_centroids = cv2.connectedComponentsWithStats(red)
    blocks: list[np.ndarray] = []
    upper = np.iinfo(np.int32).max if max_area is None else max_area
    for threshold in _thresholds(pred, min_th, max_th, step_th, otsu):
        binary = cv2.threshold(pred, threshold, 255, cv2.THRESH_BINARY)[1]
        _, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
        candidates = stats[:, cv2.CC_STAT_AREA].copy()
        candidates[0] = 0
        candidates = np.unique(candidates[(candidates >= min_area) & (candidates < upper)])[::step_area]
        metrics = _native.nuclear_eval(
            labels,
            stats,
            centroids,
            [int(v) for v in candidates],
            care_labels,
            care_stats,
            care_centroids,
            no_labels,
            no_centroids,
            eval_mode,
            int(distance),
        )
        prefix = np.empty((len(candidates), 2), dtype=np.float64)
        prefix[:, 0] = threshold
        prefix[:, 1] = candidates
        blocks.append(np.concatenate((prefix, metrics), axis=1))
    result = np.concatenate(blocks) if blocks else np.empty((0, 8), dtype=np.float64)
    if verbose:
        print(f"Evaluated {len(result)} nuclear parameter combinations")
    return result


def backend_info() -> dict[str, object]:
    """Return native/OpenMP/CUDA capability information for diagnostics."""
    return {
        "backend": "native-cpp",
        "openmp": bool(_native.openmp),
        "opencv": cv2.__version__,
        "cuda_optional": importlib.util.find_spec("cupy") is not None,
        "torch_tensor_input": "cuda-direct-or-cpu-fallback",
    }
