"""Dependency-light smoke test executed against every release wheel."""

from __future__ import annotations

import cv2
import importlib.metadata
import numpy as np

import vitlib_fast


pred = np.zeros((32, 36), dtype=np.uint8)
ans = np.zeros_like(pred)
cv2.circle(pred, (14, 16), 7, 200, -1)
cv2.circle(ans, (15, 16), 6, 255, -1)

membrane = vitlib_fast.evaluate_membrane_prediction_range(
    pred,
    ans,
    min_th=100,
    max_th=255,
    step_th=5,
    min_area=0,
    max_area=40,
    step_area=2,
)
nuclear = vitlib_fast.evaluate_nuclear_prediction_range(
    pred,
    ans,
    min_th=100,
    max_th=255,
    step_th=5,
    min_area=0,
    max_area=80,
    step_area=2,
)

assert membrane.ndim == 2 and membrane.shape[1] == 8
assert nuclear.ndim == 2 and nuclear.shape[1] == 8
assert vitlib_fast.NWG(ans).shape == ans.shape
assert isinstance(vitlib_fast.backend_info()["openmp"], bool)
assert vitlib_fast.__version__ == importlib.metadata.version("vitlib-fast")
