from __future__ import annotations

import contextlib
import io
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import numpy as np
import pytest

import VitLib
import vitlib_fast

cv2.setNumThreads(1)


def _median_seconds(function, *args, repeat: int = 3, **kwargs) -> float:
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        function(*args, **kwargs)
        samples.append(time.perf_counter() - start)
    return float(np.median(samples))


def _images(size: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261130)
    membrane_pred = rng.integers(0, 256, (size, size), dtype=np.uint8)
    membrane_ans = np.zeros((size, size), dtype=np.uint8)
    nuclear_pred = np.zeros_like(membrane_ans)
    nuclear_ans = np.zeros_like(membrane_ans)
    for _ in range(size // 2):
        x, y = rng.integers(3, size - 3, size=2)
        radius = int(rng.integers(1, 4))
        cv2.circle(membrane_ans, (int(x), int(y)), radius, 255, 1)
    for _ in range(size // 12):
        x, y = rng.integers(7, size - 7, size=2)
        radius = int(rng.integers(3, 7))
        cv2.circle(nuclear_ans, (int(x), int(y)), radius, 255, -1)
        cv2.circle(
            nuclear_pred,
            (int(x + rng.integers(-2, 3)), int(y + rng.integers(-2, 3))),
            radius,
            int(rng.integers(130, 256)),
            -1,
        )
    return membrane_pred, membrane_ans, nuclear_pred, nuclear_ans


@pytest.mark.performance
def test_membrane_range_is_faster_than_vitlib():
    pred, ans, _, _ = _images()
    kwargs = dict(min_th=31, max_th=240, step_th=8, min_area=0, max_area=80, step_area=2, radius=3)
    expected = VitLib.evaluate_membrane_prediction_range(pred, ans, **kwargs)
    actual = vitlib_fast.evaluate_membrane_prediction_range(pred, ans, **kwargs)
    np.testing.assert_array_equal(actual[:, [0, 1, 5, 6, 7]], expected[:, [0, 1, 5, 6, 7]])
    reference_time = _median_seconds(VitLib.evaluate_membrane_prediction_range, pred, ans, repeat=2, **kwargs)
    fast_time = _median_seconds(vitlib_fast.evaluate_membrane_prediction_range, pred, ans, repeat=3, **kwargs)
    assert fast_time < reference_time, f"fast={fast_time:.6f}s reference={reference_time:.6f}s"


@pytest.mark.performance
def test_membrane_map_is_faster_than_vitlib():
    pred, ans, _, _ = _images(96)
    kwargs = dict(threshold=127, del_area=3, radius=3, eval_size=32, map_step=8)
    with contextlib.redirect_stdout(io.StringIO()):
        expected = VitLib.evaluate_membrane_prediction_map(pred, ans, **kwargs)
    actual = vitlib_fast.evaluate_membrane_prediction_map(pred, ans, **kwargs)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-7, equal_nan=True)
    with contextlib.redirect_stdout(io.StringIO()):
        reference_time = _median_seconds(VitLib.evaluate_membrane_prediction_map, pred, ans, repeat=2, **kwargs)
    fast_time = _median_seconds(vitlib_fast.evaluate_membrane_prediction_map, pred, ans, repeat=3, **kwargs)
    assert fast_time < reference_time, f"fast={fast_time:.6f}s reference={reference_time:.6f}s"


@pytest.mark.performance
def test_nuclear_range_is_faster_than_vitlib():
    _, _, pred, ans = _images()
    kwargs = dict(min_th=100, max_th=255, step_th=4, min_area=0, max_area=120, step_area=1, eval_mode="proximity")
    expected = VitLib.evaluate_nuclear_prediction_range(pred, ans, **kwargs)
    actual = vitlib_fast.evaluate_nuclear_prediction_range(pred, ans, **kwargs)
    np.testing.assert_array_equal(actual[:, [0, 1, 5, 6, 7]], expected[:, [0, 1, 5, 6, 7]])
    reference_time = _median_seconds(VitLib.evaluate_nuclear_prediction_range, pred, ans, repeat=2, **kwargs)
    fast_time = _median_seconds(vitlib_fast.evaluate_nuclear_prediction_range, pred, ans, repeat=3, **kwargs)
    assert fast_time < reference_time, f"fast={fast_time:.6f}s reference={reference_time:.6f}s"
