from __future__ import annotations

import contextlib
import io

import cv2
import numpy as np
import pytest

import VitLib
import vitlib_fast

cp = pytest.importorskip("cupy")
torch = pytest.importorskip("torch")
try:
    _CUDA_AVAILABLE = cp.cuda.runtime.getDeviceCount() > 0 and torch.cuda.is_available()
except (cp.cuda.runtime.CUDARuntimeError, RuntimeError):
    _CUDA_AVAILABLE = False

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA device is unavailable")]


def _fixture():
    rng = np.random.default_rng(1200)
    pred = rng.integers(0, 256, (48, 53), dtype=np.uint8)
    ans = np.zeros_like(pred)
    for _ in range(12):
        x = int(rng.integers(3, 50))
        y = int(rng.integers(3, 45))
        cv2.circle(ans, (x, y), int(rng.integers(1, 5)), 255, -1)
    return pred, ans


def test_cuda_membrane_range_matches_vitlib():
    pred, ans = _fixture()
    kwargs = dict(radius=2, min_th=20, max_th=240, step_th=20, min_area=0, max_area=30, step_area=2, symmetric=True)
    expected = VitLib.evaluate_membrane_prediction_range(pred, ans, **kwargs)
    actual = vitlib_fast.evaluate_membrane_prediction_range(cp.asarray(pred), ans, **kwargs)
    np.testing.assert_array_equal(actual[:, [0, 1, 5, 6, 7]], expected[:, [0, 1, 5, 6, 7]])
    np.testing.assert_allclose(actual[:, 2:5], expected[:, 2:5], atol=2e-7, rtol=2e-6)


def test_cuda_membrane_map_matches_vitlib():
    pred, ans = _fixture()
    kwargs = dict(threshold=110, del_area=2, radius=2, eval_size=16, map_step=3)
    with contextlib.redirect_stdout(io.StringIO()):
        expected = VitLib.evaluate_membrane_prediction_map(pred, ans, **kwargs)
    actual = vitlib_fast.evaluate_membrane_prediction_map(cp.asarray(pred), ans, **kwargs)
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=2e-6)


@pytest.mark.parametrize("mode", ["inclusion", "proximity", "iou"])
def test_cuda_nuclear_range_matches_vitlib(mode):
    pred, ans = _fixture()
    kwargs = dict(min_th=30, max_th=240, step_th=10, min_area=0, max_area=40, step_area=2, eval_mode=mode, distance=4)
    expected = VitLib.evaluate_nuclear_prediction_range(pred, ans, **kwargs)
    actual = vitlib_fast.evaluate_nuclear_prediction_range(cp.asarray(pred), ans, **kwargs)
    np.testing.assert_array_equal(actual[:, [0, 1, 5, 6, 7]], expected[:, [0, 1, 5, 6, 7]])
    np.testing.assert_allclose(actual[:, 2:5], expected[:, 2:5], atol=2e-7, rtol=2e-6)


def test_torch_cuda_tensor_is_shared_through_dlpack():
    from vitlib_fast.cuda_backend import _as_cuda

    tensor = torch.arange(256, dtype=torch.uint8, device="cuda").reshape(16, 16)
    shared = _as_cuda(tensor)
    assert shared.data.ptr == tensor.data_ptr()
    np.testing.assert_array_equal(cp.asnumpy(shared), tensor.cpu().numpy())


def test_torch_cuda_target_entry_points_match_vitlib():
    pred, ans = _fixture()
    pred_tensor = torch.as_tensor(pred, device="cuda")
    ans_tensor = torch.as_tensor(ans, device="cuda")

    range_kwargs = dict(radius=2, min_th=20, max_th=240, step_th=20, min_area=0, max_area=30, step_area=2)
    expected_range = VitLib.evaluate_membrane_prediction_range(pred, ans, **range_kwargs)
    actual_range = vitlib_fast.evaluate_membrane_prediction_range(pred_tensor, ans_tensor, **range_kwargs)
    np.testing.assert_array_equal(actual_range[:, [0, 1, 5, 6, 7]], expected_range[:, [0, 1, 5, 6, 7]])
    np.testing.assert_allclose(actual_range[:, 2:5], expected_range[:, 2:5], atol=2e-7, rtol=2e-6)

    map_kwargs = dict(threshold=110, del_area=2, radius=2, eval_size=16, map_step=3)
    with contextlib.redirect_stdout(io.StringIO()):
        expected_map = VitLib.evaluate_membrane_prediction_map(pred, ans, **map_kwargs)
    actual_map = vitlib_fast.evaluate_membrane_prediction_map(pred_tensor, ans_tensor, **map_kwargs)
    np.testing.assert_allclose(actual_map, expected_map, atol=2e-7, rtol=2e-6)

    nuclear_kwargs = dict(min_th=30, max_th=240, step_th=10, min_area=0, max_area=40, step_area=2)
    expected_nuclear = VitLib.evaluate_nuclear_prediction_range(pred, ans, **nuclear_kwargs)
    actual_nuclear = vitlib_fast.evaluate_nuclear_prediction_range(pred_tensor, ans_tensor, **nuclear_kwargs)
    np.testing.assert_array_equal(actual_nuclear[:, [0, 1, 5, 6, 7]], expected_nuclear[:, [0, 1, 5, 6, 7]])
    np.testing.assert_allclose(actual_nuclear[:, 2:5], expected_nuclear[:, 2:5], atol=2e-7, rtol=2e-6)


def test_async_evaluator_stages_torch_cuda_tensor_to_cpu():
    pred, ans = _fixture()
    pred_tensor = torch.as_tensor(pred, device="cuda")
    ans_tensor = torch.as_tensor(ans, device="cuda")
    kwargs = dict(threshold=110, del_area=2, radius=2)
    expected = vitlib_fast.evaluate_membrane_prediction(pred, ans, **kwargs)
    with vitlib_fast.AsyncEvaluator(max_workers=1, max_pending=2) as evaluator:
        actual = evaluator.submit(
            vitlib_fast.evaluate_membrane_prediction,
            pred_tensor,
            ans_tensor,
            **kwargs,
        ).result(timeout=5)
    assert actual == expected


def test_cuda_reserve_guard_falls_back_to_cpu(monkeypatch):
    pred, ans = _fixture()
    pred_tensor = torch.as_tensor(pred, device="cuda")
    total_mib = cp.cuda.runtime.memGetInfo()[1] // (1024 * 1024)
    monkeypatch.setenv("VITLIB_FAST_CUDA_MIN_FREE_MB", str(total_mib + 1))
    kwargs = dict(radius=2, min_th=20, max_th=240, step_th=20, min_area=0, max_area=30, step_area=2)
    expected = vitlib_fast.evaluate_membrane_prediction_range(pred, ans, **kwargs)
    actual = vitlib_fast.evaluate_membrane_prediction_range(pred_tensor, ans, **kwargs)
    np.testing.assert_array_equal(actual, expected)
