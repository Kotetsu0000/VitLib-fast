from __future__ import annotations

import warnings

import cv2
import numpy as np
import pytest

import VitLib
import vitlib_fast


def _binary_fixture() -> np.ndarray:
    image = np.zeros((48, 57), dtype=np.uint8)
    cv2.circle(image, (10, 12), 4, 255, -1)
    cv2.rectangle(image, (24, 8), (34, 22), 255, -1)
    cv2.circle(image, (43, 35), 7, 255, -1)
    image[2, 52] = 255
    return image


def test_common_api_matches_vitlib():
    image = _binary_fixture()
    for area in (0, 1, 20, 100):
        np.testing.assert_array_equal(vitlib_fast.small_area_reduction(image, area), VitLib.small_area_reduction(image, area))
        np.testing.assert_array_equal(vitlib_fast.small_area_reduction_nofix(image, area), VitLib.small_area_reduction_nofix(image, area))
    np.testing.assert_array_equal(
        vitlib_fast.detect_deleted_area_candidates(image, 1, 200),
        VitLib.detect_deleted_area_candidates(image, 1, 200),
    )
    gray = np.arange(256, dtype=np.uint8).reshape(16, 16)
    np.testing.assert_array_equal(vitlib_fast.extract_threshold_values(gray, 20, 220), VitLib.extract_threshold_values(gray, 20, 220))


def test_membrane_single_api_matches_vitlib():
    ans = _binary_fixture()
    pred = cv2.GaussianBlur(ans, (7, 7), 0)
    for symmetric in (False, True):
        np.testing.assert_array_equal(vitlib_fast.NWG(ans, symmetric), VitLib.NWG(ans, symmetric, multithread=False))
        np.testing.assert_array_equal(vitlib_fast.NWG_nofix(ans, symmetric), VitLib.NWG_nofix(ans, symmetric))
    thin = VitLib.NWG(ans, multithread=False)
    np.testing.assert_array_equal(vitlib_fast.modify_line_width(thin // 255, 3), VitLib.modify_line_width(thin // 255, 3))
    expected = VitLib.evaluate_membrane_prediction(pred, ans, threshold=90, del_area=2, radius=3)
    actual = vitlib_fast.evaluate_membrane_prediction(pred, ans, threshold=90, del_area=2, radius=3)
    for key in ("threshold", "del_area", "radius", "membrane_length", "tip_length", "miss_length"):
        assert actual[key] == expected[key]
    for key in ("precision", "recall", "fmeasure"):
        assert actual[key] == pytest.approx(expected[key], abs=2e-7)
    expected = VitLib.evaluate_membrane_prediction_nwg(thin, thin, threshold=90, del_area=2, radius=3)
    actual = vitlib_fast.evaluate_membrane_prediction_nwg(thin, thin, threshold=90, del_area=2, radius=3)
    assert {k: actual[k] for k in ("membrane_length", "tip_length", "miss_length")} == {
        k: expected[k] for k in ("membrane_length", "tip_length", "miss_length")
    }


def test_nuclear_helper_and_single_api_matches_vitlib():
    ans = _binary_fixture()
    pred = cv2.GaussianBlur(ans, (5, 5), 0)
    expected_areas = VitLib.calc_contour_areas(ans)
    np.testing.assert_array_equal(vitlib_fast.calc_contour_areas(ans), expected_areas)
    assert vitlib_fast.calc_standard_nuclear_area(ans) == pytest.approx(VitLib.calc_standard_nuclear_area(ans), abs=1e-6)
    bf = np.zeros((*ans.shape, 3), dtype=np.uint8)
    expected_images = VitLib.make_nuclear_evaluate_images(ans, bf)
    actual_images = vitlib_fast.make_nuclear_evaluate_images(ans, bf)
    for key in expected_images:
        np.testing.assert_array_equal(actual_images[key], expected_images[key])
    ext = np.asarray([12.5, 20.25])
    centers = np.asarray([[2.0, 3.0], [11.0, 19.0], [30.0, 40.0]])
    np.testing.assert_allclose(vitlib_fast.euclidean_distance(ext, centers), np.asarray(VitLib.euclidean_distance(ext, centers)), atol=1e-7)
    for mode in ("inclusion", "proximity", "iou"):
        expected = VitLib.evaluate_nuclear_prediction(pred, ans, threshold=90, del_area=2, eval_mode=mode, distance=5)
        actual = vitlib_fast.evaluate_nuclear_prediction(pred, ans, threshold=90, del_area=2, eval_mode=mode, distance=5)
        assert actual.keys() == expected.keys()
        for key in actual:
            if key in ("precision", "recall", "fmeasure", "iou"):
                assert actual[key] == pytest.approx(expected[key], abs=2e-7)
            else:
                assert actual[key] == expected[key]


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("gamma_correction", (2.0,)),
        ("change_hue", (37,)),
        ("change_saturation", (0.7,)),
        ("change_value", (0.8,)),
        ("change_contrast", (1.3,)),
        ("cut_image", ((2, 3), (6, 7))),
        ("rotate_image", (3,)),
        ("flip_image", (-1,)),
    ],
)
def test_deterministic_image_processing_matches_vitlib(name, args):
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (12, 15, 3), dtype=np.uint8)
    expected = getattr(VitLib, name)(image.copy(), *args)
    actual = getattr(vitlib_fast, name)(image.copy(), *args)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("random_hue", ((0, 180),)),
        ("random_saturation", ((0.3, 1.2),)),
        ("random_value", ((0.3, 1.2),)),
        ("random_contrast", ((0.3, 1.2),)),
        ("random_cut_image", ((6, 7),)),
        ("random_rotate_image", ()),
        ("random_flip_image", ()),
    ],
)
def test_random_image_processing_matches_vitlib(name, args):
    rng = np.random.default_rng(73)
    images = [rng.integers(0, 256, (12, 15, 3), dtype=np.uint8) for _ in range(2)]
    np.random.seed(991)
    expected = getattr(VitLib, name)([image.copy() for image in images], *args)
    np.random.seed(991)
    actual = getattr(vitlib_fast, name)([image.copy() for image in images], *args)
    for lhs, rhs in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(lhs, rhs)


def test_no_old_or_file_api_is_exported():
    assert not any("_old" in name.lower() for name in vitlib_fast.__all__)
    assert "create_directory" not in vitlib_fast.__all__


def test_async_evaluator_is_bounded_and_returns_result():
    ans = _binary_fixture()
    pred = cv2.GaussianBlur(ans, (5, 5), 0)
    with vitlib_fast.AsyncEvaluator(max_workers=1, max_pending=2) as evaluator:
        future = evaluator.submit(
            vitlib_fast.evaluate_membrane_prediction,
            pred,
            ans,
            threshold=90,
            del_area=2,
        )
        actual = future.result(timeout=5)
    expected = vitlib_fast.evaluate_membrane_prediction(pred, ans, threshold=90, del_area=2)
    assert actual == expected
