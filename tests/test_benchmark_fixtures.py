from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest


FIXTURES = Path(__file__).resolve().parents[1] / "benchmarks" / "fixtures"


@pytest.mark.parametrize("name", ["img_mem.png", "prod_mem.png", "img_nuc.png", "prod_nuc.png"])
def test_benchmark_fixture_is_full_size_grayscale(name: str) -> None:
    image = cv2.imread(str(FIXTURES / name), cv2.IMREAD_UNCHANGED)
    assert image is not None, name
    assert image.shape == (1200, 1600)
    assert image.dtype == np.uint8


def test_benchmark_fixtures_exercise_thresholds_and_components() -> None:
    membrane_answer = cv2.imread(str(FIXTURES / "img_mem.png"), cv2.IMREAD_GRAYSCALE)
    membrane_prediction = cv2.imread(str(FIXTURES / "prod_mem.png"), cv2.IMREAD_GRAYSCALE)
    nuclear_answer = cv2.imread(str(FIXTURES / "img_nuc.png"), cv2.IMREAD_GRAYSCALE)
    nuclear_prediction = cv2.imread(str(FIXTURES / "prod_nuc.png"), cv2.IMREAD_GRAYSCALE)

    assert set(np.unique(membrane_answer)) == {0, 255}
    assert set(np.unique(nuclear_answer)) == {0, 255}
    assert np.unique(membrane_prediction).size >= 128
    assert np.unique(nuclear_prediction).size >= 128

    membrane_components = cv2.connectedComponents((membrane_prediction > 127).astype(np.uint8))[0] - 1
    nuclear_components = cv2.connectedComponents((nuclear_prediction > 127).astype(np.uint8))[0] - 1
    assert membrane_components >= 100
    assert nuclear_components >= 100
