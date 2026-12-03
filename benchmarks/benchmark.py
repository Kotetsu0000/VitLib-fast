"""Compare uv-locked VitLib and vitlib-fast on the bundled full-size fixtures."""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
import gc
import io
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Callable

os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2
import numpy as np

import VitLib
import vitlib_fast


FIXTURES = Path(__file__).resolve().parent / "fixtures"
GROUPS = ("evaluation", "kernels", "image", "random")


@dataclass(frozen=True)
class Case:
    name: str
    group: str
    reference: Callable[..., Any]
    fast: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    iterations: int = 1


def _read(directory: Path, name: str) -> np.ndarray:
    image = cv2.imread(str(directory / name), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(directory / name)
    return image


def _seeded(function: Callable[..., Any]) -> Callable[..., Any]:
    def call(*args, **kwargs):
        np.random.seed(991)
        return function(*args, **kwargs)

    return call


def _cases(directory: Path, map_step: int) -> list[Case]:
    membrane_pred = _read(directory, "prod_mem.png")
    membrane_ans = _read(directory, "img_mem.png")
    nuclear_pred = _read(directory, "prod_nuc.png")
    nuclear_ans = _read(directory, "img_nuc.png")

    membrane_binary = cv2.threshold(membrane_pred, 127, 255, cv2.THRESH_BINARY)[1]
    answer_binary = cv2.threshold(membrane_ans, 127, 255, cv2.THRESH_BINARY)[1]
    # Setup is outside all timed regions. Both implementations are checked
    # against each other again in the dedicated NWG cases below.
    membrane_thin = vitlib_fast.NWG(membrane_binary)
    answer_thin = vitlib_fast.NWG(answer_binary)
    membrane_thin01 = membrane_thin // 255

    color = np.dstack((membrane_pred, nuclear_pred, membrane_ans))
    color_pair = [color, np.roll(color, 11, axis=1)]
    brightfield = cv2.cvtColor(nuclear_pred, cv2.COLOR_GRAY2BGR)
    _, _, _, centroids = cv2.connectedComponentsWithStats((nuclear_ans > 127).astype(np.uint8))

    membrane_range = dict(
        radius=3,
        min_th=127,
        max_th=255,
        step_th=5,
        min_area=0,
        max_area=100,
        step_area=5,
    )
    membrane_map = dict(threshold=127, del_area=0, radius=3, eval_size=256, map_step=map_step)
    nuclear_range = dict(
        min_th=127,
        max_th=255,
        step_th=5,
        min_area=0,
        max_area=None,
        step_area=5,
        eval_mode="inclusion",
    )

    return [
        Case(
            "evaluate_membrane_prediction_range",
            "evaluation",
            VitLib.evaluate_membrane_prediction_range,
            vitlib_fast.evaluate_membrane_prediction_range,
            (membrane_pred, membrane_ans),
            membrane_range,
        ),
        Case(
            "evaluate_membrane_prediction_map",
            "evaluation",
            VitLib.evaluate_membrane_prediction_map,
            vitlib_fast.evaluate_membrane_prediction_map,
            (membrane_pred, membrane_ans),
            membrane_map,
        ),
        Case(
            "evaluate_nuclear_prediction_range",
            "evaluation",
            VitLib.evaluate_nuclear_prediction_range,
            vitlib_fast.evaluate_nuclear_prediction_range,
            (nuclear_pred, nuclear_ans),
            nuclear_range,
        ),
        Case(
            "evaluate_membrane_prediction",
            "evaluation",
            VitLib.evaluate_membrane_prediction,
            vitlib_fast.evaluate_membrane_prediction,
            (membrane_pred, membrane_ans),
            dict(threshold=127, del_area=20, radius=3),
        ),
        Case(
            "evaluate_membrane_prediction_nwg",
            "evaluation",
            VitLib.evaluate_membrane_prediction_nwg,
            vitlib_fast.evaluate_membrane_prediction_nwg,
            (membrane_thin, answer_thin),
            dict(threshold=127, del_area=20, radius=3),
        ),
        Case(
            "evaluate_nuclear_prediction",
            "evaluation",
            VitLib.evaluate_nuclear_prediction,
            vitlib_fast.evaluate_nuclear_prediction,
            (nuclear_pred, nuclear_ans),
            dict(threshold=127, del_area=5, eval_mode="inclusion"),
        ),
        Case(
            "NWG",
            "kernels",
            VitLib.NWG,
            vitlib_fast.NWG,
            (membrane_binary,),
            dict(symmetric=False, multithread=True),
        ),
        Case(
            "NWG_nofix",
            "kernels",
            VitLib.NWG_nofix,
            vitlib_fast.NWG_nofix,
            (membrane_binary,),
            dict(symmetric=False),
        ),
        Case(
            "small_area_reduction",
            "kernels",
            VitLib.small_area_reduction,
            vitlib_fast.small_area_reduction,
            (membrane_thin01,),
            dict(area_th=20),
            3,
        ),
        Case(
            "small_area_reduction_nofix",
            "kernels",
            VitLib.small_area_reduction_nofix,
            vitlib_fast.small_area_reduction_nofix,
            (membrane_thin01,),
            dict(area_th=20),
            3,
        ),
        Case(
            "detect_deleted_area_candidates",
            "kernels",
            VitLib.detect_deleted_area_candidates,
            vitlib_fast.detect_deleted_area_candidates,
            (membrane_thin,),
            dict(min_area=0, max_area=100),
            5,
        ),
        Case(
            "extract_threshold_values",
            "kernels",
            VitLib.extract_threshold_values,
            vitlib_fast.extract_threshold_values,
            (membrane_pred,),
            dict(min_th=127, max_th=255),
            5,
        ),
        Case(
            "modify_line_width",
            "kernels",
            VitLib.modify_line_width,
            vitlib_fast.modify_line_width,
            (membrane_thin01,),
            dict(radius=3),
            3,
        ),
        Case(
            "calc_contour_areas",
            "kernels",
            VitLib.calc_contour_areas,
            vitlib_fast.calc_contour_areas,
            (nuclear_ans,),
            {},
            5,
        ),
        Case(
            "calc_standard_nuclear_area",
            "kernels",
            VitLib.calc_standard_nuclear_area,
            vitlib_fast.calc_standard_nuclear_area,
            (nuclear_ans,),
            dict(lower_ratio=17.0, higher_ratio=0.0),
            5,
        ),
        Case(
            "make_nuclear_evaluate_images",
            "kernels",
            VitLib.make_nuclear_evaluate_images,
            vitlib_fast.make_nuclear_evaluate_images,
            (nuclear_ans, brightfield),
            {},
            3,
        ),
        Case(
            "euclidean_distance",
            "kernels",
            VitLib.euclidean_distance,
            vitlib_fast.euclidean_distance,
            (centroids[1], centroids[1:]),
            {},
            50,
        ),
        Case("gamma_correction", "image", VitLib.gamma_correction, vitlib_fast.gamma_correction, (color,), dict(gamma=2.2), 3),
        Case("change_hue", "image", VitLib.change_hue, vitlib_fast.change_hue, (color,), dict(hue_degree=37), 3),
        Case("change_saturation", "image", VitLib.change_saturation, vitlib_fast.change_saturation, (color,), dict(saturation_ratio=0.7), 3),
        Case("change_value", "image", VitLib.change_value, vitlib_fast.change_value, (color,), dict(value_ratio=0.8), 3),
        Case("change_contrast", "image", VitLib.change_contrast, vitlib_fast.change_contrast, (color,), dict(contrast_ratio=1.3), 5),
        Case("cut_image", "image", VitLib.cut_image, vitlib_fast.cut_image, (color,), dict(top_left=(100, 200), size=(800, 1000)), 100),
        Case("select_cut_image", "image", VitLib.select_cut_image, vitlib_fast.select_cut_image, (color_pair,), dict(top_left=(100, 200), size=(800, 1000)), 50),
        Case("rotate_image", "image", VitLib.rotate_image, vitlib_fast.rotate_image, (color,), dict(rotate_times=3), 3),
        Case("flip_image", "image", VitLib.flip_image, vitlib_fast.flip_image, (color,), dict(flip_code=-1), 3),
        Case("random_hue", "random", _seeded(VitLib.random_hue), _seeded(vitlib_fast.random_hue), (color_pair,), dict(hue_degree_range=(0, 180)), 2),
        Case("random_saturation", "random", _seeded(VitLib.random_saturation), _seeded(vitlib_fast.random_saturation), (color_pair,), dict(saturation_ratio_range=(0.3, 1.2)), 2),
        Case("random_value", "random", _seeded(VitLib.random_value), _seeded(vitlib_fast.random_value), (color_pair,), dict(value_ratio_range=(0.3, 1.2)), 2),
        Case("random_contrast", "random", _seeded(VitLib.random_contrast), _seeded(vitlib_fast.random_contrast), (color_pair,), dict(contrast_ratio_range=(0.3, 1.2)), 2),
        Case("random_cut_image", "random", _seeded(VitLib.random_cut_image), _seeded(vitlib_fast.random_cut_image), (color_pair,), dict(size=(800, 1000)), 25),
        Case("random_rotate_image", "random", _seeded(VitLib.random_rotate_image), _seeded(vitlib_fast.random_rotate_image), (color_pair,), {}, 2),
        Case("random_flip_image", "random", _seeded(VitLib.random_flip_image), _seeded(vitlib_fast.random_flip_image), (color_pair,), {}, 2),
    ]


def _measure(case: Case, function: Callable[..., Any], repeat: int) -> tuple[float, Any]:
    samples: list[float] = []
    result = None
    for _ in range(repeat):
        gc.collect()
        with contextlib.redirect_stdout(io.StringIO()):
            start = time.perf_counter()
            for _ in range(case.iterations):
                result = function(*case.args, **case.kwargs)
            elapsed = time.perf_counter() - start
        samples.append(elapsed / case.iterations)
    return statistics.median(samples), result


def _assert_recursive(actual: Any, expected: Any, label: str) -> None:
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise AssertionError(f"{label}: dictionary keys differ")
        for key in expected:
            _assert_recursive(actual[key], expected[key], f"{label}.{key}")
        return
    if isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            raise AssertionError(f"{label}: sequence lengths differ")
        for index, (lhs, rhs) in enumerate(zip(actual, expected, strict=True)):
            _assert_recursive(lhs, rhs, f"{label}[{index}]")
        return
    if isinstance(expected, np.ndarray) or isinstance(actual, np.ndarray) or hasattr(expected, "shape"):
        expected_array = np.asarray(expected)
        actual_array = np.asarray(actual)
        if np.issubdtype(expected_array.dtype, np.integer):
            np.testing.assert_array_equal(actual_array, expected_array, err_msg=label)
        else:
            np.testing.assert_allclose(
                actual_array,
                expected_array,
                rtol=2e-6,
                atol=2e-7,
                equal_nan=True,
                err_msg=label,
            )
        return
    if isinstance(expected, (float, np.floating)):
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-7, equal_nan=True, err_msg=label)
        return
    if actual != expected:
        raise AssertionError(f"{label}: {actual!r} != {expected!r}")


def _assert_compatible(name: str, actual: Any, expected: Any) -> None:
    if name == "evaluate_membrane_prediction_range":
        np.testing.assert_array_equal(actual[:, [0, 1, 5, 6, 7]], expected[:, [0, 1, 5, 6, 7]])
        np.testing.assert_allclose(actual[:, 2:5], expected[:, 2:5], rtol=2e-6, atol=2e-7)
    elif name == "evaluate_nuclear_prediction_range":
        np.testing.assert_array_equal(actual[:, [0, 1, 5, 6, 7]], expected[:, [0, 1, 5, 6, 7]])
        np.testing.assert_allclose(actual[:, 2:5], expected[:, 2:5], rtol=2e-6, atol=2e-7)
    else:
        _assert_recursive(actual, expected, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--map-step",
        type=int,
        default=32,
        help="map stride; use 1 for production settings (very slow in reference VitLib)",
    )
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--case", action="append", dest="case_names", help="run only this case; repeatable")
    parser.add_argument("--implementation", choices=("both", "vitlib", "fast"), default="both")
    parser.add_argument("--list", action="store_true", help="list available cases and exit")
    args = parser.parse_args()
    if args.repeat <= 0 or args.map_step <= 0:
        parser.error("--repeat and --map-step must be positive")

    cases = _cases(args.fixtures, args.map_step)
    if args.list:
        for case in cases:
            print(f"{case.group:10} {case.name}")
        return
    selected = [case for case in cases if case.group in args.groups]
    if args.case_names:
        requested = set(args.case_names)
        selected = [case for case in selected if case.name in requested]
        missing = requested - {case.name for case in selected}
        if missing:
            parser.error(f"unknown or filtered case(s): {', '.join(sorted(missing))}")

    report: dict[str, Any] = {
        "metadata": {
            "fixtures": str(args.fixtures.resolve()),
            "shape": [1200, 1600],
            "repeat": args.repeat,
            "map_step": args.map_step,
            "implementation": args.implementation,
            "opencv_threads": cv2.getNumThreads(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        },
        "cases": {},
    }
    for case in selected:
        entry: dict[str, Any] = {"group": case.group, "iterations_per_sample": case.iterations}
        reference_result = fast_result = None
        if args.implementation in ("both", "vitlib"):
            reference_seconds, reference_result = _measure(case, case.reference, args.repeat)
            entry["vitlib_seconds"] = reference_seconds
        if args.implementation in ("both", "fast"):
            fast_seconds, fast_result = _measure(case, case.fast, args.repeat)
            entry["vitlib_fast_seconds"] = fast_seconds
        if args.implementation == "both":
            _assert_compatible(case.name, fast_result, reference_result)
            entry["speedup"] = reference_seconds / fast_seconds
            entry["verified"] = True
        report["cases"][case.name] = entry
        print(json.dumps({case.name: entry}), file=sys.stderr, flush=True)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
