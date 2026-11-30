from __future__ import annotations

import contextlib
import io
import os
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "2")

import cv2
from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

import VitLib
import vitlib_fast

cv2.setNumThreads(1)


@st.composite
def grayscale_pairs(draw, min_side: int = 8, max_side: int = 24):
    height = draw(st.integers(min_side, max_side))
    width = draw(st.integers(min_side, max_side))
    seed = draw(st.integers(0, 2**32 - 1))
    rng = np.random.default_rng(seed)
    palette = np.asarray([0, 31, 63, 95, 127, 159, 191, 223, 255], dtype=np.uint8)
    pred = rng.choice(palette, size=(height, width)).astype(np.uint8)
    ans = (rng.random((height, width)) > 0.72).astype(np.uint8) * 255
    ans[height // 2 - 1 : height // 2 + 2, width // 2 - 1 : width // 2 + 2] = 255
    return pred, ans


@given(grayscale_pairs())
@settings(max_examples=20, deadline=None)
def test_nwg_matches_reference(pair):
    pred, _ = pair
    for symmetric in (False, True):
        expected = VitLib.NWG(pred, symmetric=symmetric, multithread=False)
        actual = vitlib_fast._native.nwg(pred, symmetric)
        np.testing.assert_array_equal(actual, expected)


@given(grayscale_pairs())
@settings(max_examples=20, deadline=None)
def test_membrane_range_integer_outputs_are_exact(pair):
    pred, ans = pair
    kwargs = dict(
        radius=2,
        min_th=0,
        max_th=255,
        step_th=2,
        min_area=0,
        max_area=30,
        step_area=2,
        symmetric=bool(pred[0, 0] & 1),
    )
    expected = VitLib.evaluate_membrane_prediction_range(pred, ans, **kwargs)
    actual = vitlib_fast.evaluate_membrane_prediction_range(pred, ans, **kwargs)
    np.testing.assert_array_equal(actual[:, [0, 1, 5, 6, 7]], expected[:, [0, 1, 5, 6, 7]])
    np.testing.assert_allclose(actual[:, 2:5], expected[:, 2:5], rtol=2e-6, atol=2e-7)


@given(grayscale_pairs(min_side=10, max_side=20))
@settings(max_examples=8, deadline=None)
def test_membrane_map_matches_reference(pair):
    pred, ans = pair
    eval_size = min(pred.shape) // 2
    kwargs = dict(threshold=111, del_area=2, radius=2, eval_size=eval_size, map_step=3)
    with contextlib.redirect_stdout(io.StringIO()):
        expected = VitLib.evaluate_membrane_prediction_map(pred, ans, **kwargs)
    actual = vitlib_fast.evaluate_membrane_prediction_map(pred, ans, **kwargs)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-7, equal_nan=True)


@given(pair=grayscale_pairs(min_side=12, max_side=24), mode=st.sampled_from(["inclusion", "proximity", "iou"]))
@settings(max_examples=100, deadline=None)
def test_nuclear_range_integer_outputs_are_exact(pair, mode):
    pred, ans = pair
    kwargs = dict(
        min_th=30,
        max_th=240,
        step_th=2,
        min_area=0,
        max_area=40,
        step_area=2,
        eval_mode=mode,
        distance=4,
    )
    expected = VitLib.evaluate_nuclear_prediction_range(pred, ans, **kwargs)
    actual = vitlib_fast.evaluate_nuclear_prediction_range(pred, ans, **kwargs)
    np.testing.assert_array_equal(actual[:, :2], expected[:, :2])
    if mode != "iou":
        np.testing.assert_array_equal(actual[:, 5:8], expected[:, 5:8])
    np.testing.assert_allclose(actual[:, 2:5], expected[:, 2:5], rtol=2e-6, atol=2e-7)


def test_github_reference_is_the_expected_release():
    assert VitLib.USE_CYTHON is True


@pytest.mark.parametrize("fill", [0, 255])
@pytest.mark.parametrize("otsu", [False, True])
def test_empty_threshold_candidate_fallback_and_otsu(fill, otsu):
    pred = np.full((16, 19), fill, dtype=np.uint8)
    ans = np.zeros_like(pred)
    membrane_kwargs = dict(
        min_th=50,
        max_th=200,
        step_th=3,
        min_area=0,
        max_area=None,
        symmetric=True,
        otsu=otsu,
    )
    expected = VitLib.evaluate_membrane_prediction_range(pred, ans, **membrane_kwargs)
    actual = vitlib_fast.evaluate_membrane_prediction_range(pred, ans, **membrane_kwargs)
    np.testing.assert_array_equal(actual[:, [0, 1, 5, 6, 7]], expected[:, [0, 1, 5, 6, 7]])

    nuclear_kwargs = dict(min_th=50, max_th=200, step_th=3, max_area=None, otsu=otsu)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = VitLib.evaluate_nuclear_prediction_range(pred, ans, **nuclear_kwargs)
        actual = vitlib_fast.evaluate_nuclear_prediction_range(pred, ans, **nuclear_kwargs)
    np.testing.assert_array_equal(actual[:, [0, 1, 5, 6, 7]], expected[:, [0, 1, 5, 6, 7]])


def test_backend_is_native_and_memory_budget_is_configurable(monkeypatch):
    info = vitlib_fast.backend_info()
    assert info["backend"] == "native-cpp"
    assert isinstance(info["openmp"], bool)
    monkeypatch.setenv("VITLIB_FAST_MEMORY_BUDGET_MB", "64")
    assert vitlib_fast._native.planned_workers(4096, 4096, 20) == 1
    assert 1 <= vitlib_fast._native.planned_workers(64, 64, 20) <= 8
