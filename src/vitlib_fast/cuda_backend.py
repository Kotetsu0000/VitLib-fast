"""Optional CUDA evaluators using DLPack and a private CuPy memory pool."""

from __future__ import annotations

import os
from contextlib import contextmanager
from functools import wraps
from threading import local

import cv2
import numpy as np


def is_cuda_input(value) -> bool:
    device = getattr(value, "device", None)
    return bool(getattr(value, "is_cuda", False) or getattr(device, "type", None) == "cuda" or hasattr(value, "__cuda_array_interface__"))


def _cp():
    import cupy as cp

    return cp


def _as_cuda(value):
    cp = _cp()
    if isinstance(value, cp.ndarray):
        array = value.astype(cp.uint8, copy=False)
    elif value.__class__.__module__.split(".", 1)[0] == "torch":
        array = cp.from_dlpack(value.detach()).astype(cp.uint8, copy=False)
    else:
        array = cp.asarray(value, dtype=cp.uint8)
    # Raw kernels use flat C-order addressing. Contiguous tensors remain
    # zero-copy; unusual strided views get one bounded device-side copy.
    return cp.ascontiguousarray(array)


def _as_cpu(value) -> np.ndarray:
    if is_cuda_input(value):
        return _cp().asnumpy(_as_cuda(value))
    return np.ascontiguousarray(np.asarray(value), dtype=np.uint8)


_pool_state = local()


def _workspace_bytes(value, bytes_per_pixel: int) -> int:
    shape = getattr(value, "shape", ())
    if len(shape) != 2:
        return 0
    return int(shape[0]) * int(shape[1]) * bytes_per_pixel


@contextmanager
def _private_pool(required_bytes: int = 0):
    cp = _cp()
    free, _ = cp.cuda.runtime.memGetInfo()
    minimum = int(os.environ.get("VITLIB_FAST_CUDA_MIN_FREE_MB", "512")) << 20
    if free < minimum + required_bytes:
        raise MemoryError(
            f"CUDA free memory ({free >> 20} MiB) cannot preserve the configured "
            f"reserve ({minimum >> 20} MiB) plus estimated workspace "
            f"({required_bytes >> 20} MiB)"
        )
    pool = cp.cuda.MemoryPool()
    try:
        with cp.cuda.using_allocator(pool.malloc):
            yield cp
    finally:
        # The caller's CUDA-array locals are still alive while a context
        # manager exits. Defer freeing until the decorated function frame has
        # returned and released those arrays.
        pending = getattr(_pool_state, "pending", None)
        if pending is None:
            pending = []
            _pool_state.pending = pending
        pending.append(pool)


def _release_private_pools(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        finally:
            pending = getattr(_pool_state, "pending", ())
            for pool in pending:
                pool.free_all_blocks()
            if pending:
                pending.clear()

    return wrapped


def _return_like(result, source):
    """Copy a private-pool CUDA result into the source framework allocator."""
    cp = _cp()
    result = result.astype(cp.uint8, copy=False)
    if source.__class__.__module__.split(".", 1)[0] == "torch":
        import torch

        output = torch.empty(tuple(result.shape), dtype=torch.uint8, device=source.device)
        output.copy_(torch.from_dlpack(result))
        return output
    with cp.cuda.using_allocator(cp.get_default_memory_pool().malloc):
        return result.copy()


_NWG_STEP = r'''
extern "C" __global__ void nwg_step(
    const unsigned char* src, unsigned char* dst, int h, int w,
    int g, int symmetric, unsigned int* removed) {
  int idx = blockDim.x * blockIdx.x + threadIdx.x;
  int n = h * w;
  if (idx >= n) return;
  int y = idx / w, x = idx - y * w;
  unsigned char center = src[idx];
  dst[idx] = center;
  if (!center || x == 0 || y == 0 || x == w-1 || y == h-1) return;
  int p[9];
  p[0]=src[idx-w]; p[1]=src[idx-w+1]; p[2]=src[idx+1]; p[3]=src[idx+w+1];
  p[4]=src[idx+w]; p[5]=src[idx+w-1]; p[6]=src[idx-1]; p[7]=src[idx-w-1]; p[8]=p[0];
  int sum=0; for(int i=0;i<8;++i) sum+=p[i];
  if(sum<=1 || sum>=7) return;
  int transitions=0; for(int i=1;i<9;++i) transitions += p[i-1]==0 && p[i]==1;
  bool a=p[0]+p[1]+p[2]+p[5]==0 && p[4]+p[6]==2;
  bool b=p[2]+p[3]+p[4]+p[7]==0 && p[0]+p[6]==2;
  bool special=a||b;
  if(symmetric && g){
    bool c=p[1]+p[4]+p[5]+p[6]==0 && p[0]+p[2]==2;
    bool d=p[0]+p[3]+p[6]+p[7]==0 && p[2]+p[4]==2;
    special=c||d;
  }
  if(transitions!=1 && !special) return;
  bool cond4 = g==0 ? (p[2]+p[4])*p[0]*p[6]==0 : (p[0]+p[6])*p[2]*p[4]==0;
  if(cond4){ dst[idx]=0; atomicAdd(removed,1u); }
}
'''


def _nwg(binary, symmetric: bool):
    cp = _cp()
    kernel = cp.RawKernel(_NWG_STEP, "nwg_step")
    src = cp.pad(binary.astype(cp.uint8, copy=False), 1)
    dst = cp.empty_like(src)
    removed = cp.empty(1, dtype=cp.uint32)
    g = 1
    blocks = (src.size + 255) // 256
    while True:
        g = 1 - g
        removed.fill(0)
        kernel((blocks,), (256,), (src, dst, src.shape[0], src.shape[1], g, int(symmetric), removed))
        src, dst = dst, src
        if int(removed.get()[0]) == 0:
            return src[1:-1, 1:-1]


@_release_private_pools
def nwg(img, symmetric: bool = False):
    with _private_pool(_workspace_bytes(img, 16)) as cp:
        src = _as_cuda(img)
        if src.ndim != 2:
            raise ValueError("img must be a 2-D image")
        result = _nwg(src // cp.uint8(255), bool(symmetric)) * cp.uint8(255)
        return _return_like(result, img)


@_release_private_pools
def modify_line_width(img, radius: int = 1):
    with _private_pool(_workspace_bytes(img, 32)) as cp:
        from cupyx.scipy import ndimage

        src = _as_cuda(img)
        if src.ndim != 2:
            raise ValueError("img must be a 2-D image")
        result = ndimage.binary_dilation(src != 0, structure=_disk(int(radius))).astype(cp.uint8)
        return _return_like(result, img)


@_release_private_pools
def small_area_reduction(img, area_th: int = 100):
    with _private_pool(_workspace_bytes(img, 48)) as cp:
        from cupyx.scipy import ndimage

        src = _as_cuda(img)
        if src.ndim != 2:
            raise ValueError("img must be a 2-D image")
        labels, count = ndimage.label(src != 0, structure=cp.ones((3, 3), dtype=cp.uint8))
        areas = cp.bincount(labels.ravel(), minlength=int(count) + 1)
        result = ((labels != 0) & (areas[labels] > int(area_th))).astype(cp.uint8)
        return _return_like(result, img)


def _disk(radius: int):
    cp = _cp()
    y, x = cp.ogrid[-radius : radius + 1, -radius : radius + 1]
    return x * x + y * y <= radius * radius


def _thresholds(pred, min_th: int, max_th: int, step_th: int, otsu: bool) -> list[int]:
    cp = _cp()
    if otsu:
        cpu = cp.asnumpy(pred)
        return [int(cv2.threshold(cpu, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])]
    values = cp.unique(pred[pred != 0]).astype(cp.int16) - 1
    values = values[(values >= min_th) & (values < max_th)][::step_th]
    result = [int(v) for v in values.get()]
    return result or [int(v) for v in list(set((min_th, max_th)))]


def _candidates(areas, min_area: int, max_area: int | None, step_area: int):
    cp = _cp()
    values = areas.copy()
    values[0] = 0
    unique = cp.unique(values)
    if max_area is not None:
        unique = unique[unique < max_area]
    unique = unique[unique >= min_area][::step_area]
    return unique.astype(cp.int64, copy=False)


def _suffix_counts(values, maximum: int):
    cp = _cp()
    # One extra zero slot makes candidate == largest component area yield zero.
    hist = cp.bincount(values.astype(cp.int64, copy=False), minlength=maximum + 2)
    return cp.cumsum(hist[::-1], dtype=cp.int64)[::-1]


@_release_private_pools
def evaluate_membrane_prediction_range(
    pred_img,
    ans_img,
    radius=3,
    min_th=0,
    max_th=255,
    step_th=1,
    min_area=0,
    max_area=None,
    step_area=1,
    symmetric=False,
    otsu=False,
    verbose=False,
):
    del verbose
    if step_th <= 0 or step_area <= 0:
        raise ValueError("step_th and step_area must be greater than zero")
    with _private_pool(_workspace_bytes(pred_img, 96)) as cp:
        from cupyx.scipy import ndimage

        pred = _as_cuda(pred_img)
        ans_raw = _as_cuda(ans_img)
        if pred.shape != ans_raw.shape or pred.ndim != 2:
            raise ValueError("pred_img and ans_img must be same-shaped 2-D images")
        thresholds = _thresholds(pred, min_th, max_th, step_th, otsu)
        # Preserve VitLib range's compatibility quirk: target is non-symmetric.
        ans = _nwg(ans_raw > 127, False) != 0
        ans_fat = ndimage.binary_dilation(ans, structure=_disk(radius))
        membrane = int(cp.count_nonzero(ans).get())
        rows = []
        footprint = _disk(radius)
        for threshold in thresholds:
            thin = _nwg(pred > threshold, bool(symmetric)) != 0
            labels, count = ndimage.label(thin, structure=cp.ones((3, 3), dtype=cp.uint8))
            areas = cp.bincount(labels.ravel(), minlength=int(count) + 1)
            candidates = _candidates(areas, min_area, max_area, step_area)
            areas[0] = 0
            if candidates.size == 0:
                continue
            component_area = areas[labels]
            max_neighbor_area = ndimage.maximum_filter(component_area, footprint=footprint, mode="constant", cval=0)
            max_value = int(cp.max(areas).get()) if areas.size else 0
            tip_suffix = _suffix_counts(max_neighbor_area[ans], max_value)
            miss_values = component_area[thin & ~ans_fat]
            miss_suffix = _suffix_counts(miss_values, max_value)
            cand_cpu = candidates.get()
            tip = tip_suffix[candidates + 1].get() if max_value else np.zeros(len(cand_cpu), dtype=np.int64)
            miss = miss_suffix[candidates + 1].get() if max_value else np.zeros(len(cand_cpu), dtype=np.int64)
            for area, tip_value, miss_value in zip(cand_cpu, tip, miss, strict=True):
                tip_i, miss_i = int(tip_value), int(miss_value)
                precision = tip_i / (tip_i + miss_i) if tip_i + miss_i else 0.0
                recall = tip_i / membrane if membrane else 0.0
                fmeasure = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
                rows.append((threshold, int(area), precision, recall, fmeasure, membrane, tip_i, miss_i))
            del thin, labels, areas, component_area, max_neighbor_area, tip_suffix, miss_suffix
        return np.asarray(rows, dtype=np.float64).reshape((-1, 8))


@_release_private_pools
def evaluate_membrane_prediction_map(
    pred_img,
    ans_img,
    threshold=127,
    del_area=100,
    symmetric=False,
    radius=3,
    otsu=False,
    eval_size=256,
    map_step=1,
):
    with _private_pool(_workspace_bytes(pred_img, 256)) as cp:
        from cupyx.scipy import ndimage

        pred = _as_cuda(pred_img)
        ans_raw = _as_cuda(ans_img)
        h, w = pred.shape
        if pred.shape != ans_raw.shape or pred.ndim != 2:
            raise ValueError("pred_img and ans_img must be same-shaped 2-D images")
        if h < eval_size or w < eval_size or eval_size <= 0 or map_step <= 0:
            raise ValueError("eval_size must fit inside the image and map_step must be positive")
        if otsu:
            threshold = _thresholds(pred, 0, 255, 1, True)[0]
        pred_thin = _nwg(pred > threshold, bool(symmetric)) != 0
        ans = _nwg(ans_raw > 127, bool(symmetric)) != 0
        labels, count = ndimage.label(pred_thin, structure=cp.ones((3, 3), dtype=cp.uint8))
        areas = cp.bincount(labels.ravel(), minlength=int(count) + 1)
        kept = (labels != 0) & (areas[labels] > del_area)
        disk = _disk(radius)
        pred_fat = ndimage.binary_dilation(kept, structure=disk)
        ans_fat = ndimage.binary_dilation(ans, structure=disk)
        masks = (ans, pred_fat & ans, kept & ~ans_fat)
        integrals = []
        for mask in masks:
            ii = cp.pad(cp.cumsum(cp.cumsum(mask, axis=0, dtype=cp.int64), axis=1, dtype=cp.int64), ((1, 0), (1, 0)))
            integrals.append(ii)
        nx = (w - eval_size + map_step - 1) // map_step + 1
        ny = (h - eval_size + map_step - 1) // map_step + 1
        y1 = cp.minimum(cp.arange(ny, dtype=cp.int64) * map_step + eval_size, h)[:, None]
        x1 = cp.minimum(cp.arange(nx, dtype=cp.int64) * map_step + eval_size, w)[None, :]
        y0, x0 = y1 - eval_size, x1 - eval_size
        sums = [ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0] for ii in integrals]
        membrane, tip, miss = sums
        precision_denominator = tip + miss
        precision = cp.where(precision_denominator != 0, tip / precision_denominator, 0.0)
        recall = cp.where(membrane != 0, tip / membrane, 0.0)
        fmeasure_denominator = precision + recall
        fmeasure = cp.where(fmeasure_denominator != 0, 2 * precision * recall / fmeasure_denominator, 0.0)
        diff = cp.zeros((h + 1, w + 1), dtype=cp.float64)
        counts = cp.zeros_like(diff)
        yy0 = cp.broadcast_to(y0, (ny, nx)); xx0 = cp.broadcast_to(x0, (ny, nx))
        yy1 = cp.broadcast_to(y1, (ny, nx)); xx1 = cp.broadcast_to(x1, (ny, nx))
        for target, values in ((diff, fmeasure), (counts, cp.ones_like(fmeasure))):
            cp.add.at(target, (yy0, xx0), values)
            cp.add.at(target, (yy0, xx1), -values)
            cp.add.at(target, (yy1, xx0), -values)
            cp.add.at(target, (yy1, xx1), values)
        total = cp.cumsum(cp.cumsum(diff[:-1, :-1], axis=0), axis=1)
        number = cp.cumsum(cp.cumsum(counts[:-1, :-1], axis=0), axis=1)
        return cp.asnumpy(total / number)


@_release_private_pools
def evaluate_nuclear_prediction_range(
    pred_img,
    ans_img,
    care_rate=75,
    lower_ratio=17,
    higher_ratio=0,
    min_th=0,
    max_th=255,
    step_th=1,
    min_area=0,
    max_area=None,
    step_area=1,
    eval_mode="inclusion",
    distance=5,
    otsu=False,
    verbose=False,
):
    del verbose
    from . import _native, _nuclear_reference_images

    with _private_pool(_workspace_bytes(pred_img, 64)) as cp:
        from cupyx.scipy import ndimage

        pred = _as_cuda(pred_img)
        ans_cpu = _as_cpu(ans_img)
        if pred.shape != ans_cpu.shape or pred.ndim != 2:
            raise ValueError("pred_img and ans_img must be same-shaped 2-D images")
        green, red = _nuclear_reference_images(ans_cpu, care_rate, lower_ratio, higher_ratio)
        _, care_labels, care_stats, care_centroids = cv2.connectedComponentsWithStats(green)
        _, no_labels, _, no_centroids = cv2.connectedComponentsWithStats(red)
        thresholds = _thresholds(pred, min_th, max_th, step_th, otsu)
        rows = []
        h, w = pred.shape
        yy, xx = cp.indices((h, w), dtype=cp.float64)
        for threshold in thresholds:
            labels, count = ndimage.label(pred > threshold, structure=cp.ones((3, 3), dtype=cp.uint8))
            count = int(count)
            flat = labels.ravel()
            areas = cp.bincount(flat, minlength=count + 1)
            candidates = _candidates(areas, min_area, max_area, step_area)
            if candidates.size == 0:
                continue
            sum_x = cp.bincount(flat, weights=xx.ravel(), minlength=count + 1)
            sum_y = cp.bincount(flat, weights=yy.ravel(), minlength=count + 1)
            area_cpu = areas.get().astype(np.int32, copy=False)
            centroids = np.zeros((count + 1, 2), dtype=np.float64)
            nonzero = area_cpu != 0
            centroids[nonzero, 0] = sum_x.get()[nonzero] / area_cpu[nonzero]
            centroids[nonzero, 1] = sum_y.get()[nonzero] / area_cpu[nonzero]
            stats = np.zeros((count + 1, 5), dtype=np.int32)
            stats[:, cv2.CC_STAT_AREA] = area_cpu
            labels_cpu = cp.asnumpy(labels) if eval_mode == "iou" else np.zeros((1, 1), dtype=np.int32)
            metrics = _native.nuclear_eval(
                labels_cpu, stats, centroids, [int(v) for v in candidates.get()],
                care_labels, care_stats, care_centroids, no_labels, no_centroids,
                eval_mode, int(distance),
            )
            prefix = np.empty((len(metrics), 2), dtype=np.float64)
            prefix[:, 0] = threshold
            prefix[:, 1] = candidates.get()
            rows.append(np.concatenate((prefix, metrics), axis=1))
            del labels, areas, sum_x, sum_y
        return np.concatenate(rows) if rows else np.empty((0, 8), dtype=np.float64)
