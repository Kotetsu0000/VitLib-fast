"""Reproducible wall-time benchmark against the uv-locked GitHub VitLib."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import resource
import statistics
import time

import cv2
import numpy as np

import VitLib
import vitlib_fast


def images(size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261130)
    membrane_pred = rng.integers(0, 256, (size, size), dtype=np.uint8)
    membrane_ans = np.zeros_like(membrane_pred)
    nuclear_pred = np.zeros_like(membrane_pred)
    nuclear_ans = np.zeros_like(membrane_pred)
    for _ in range(size // 2):
        x, y = rng.integers(3, size - 3, size=2)
        cv2.circle(membrane_ans, (int(x), int(y)), int(rng.integers(1, 4)), 255, 1)
    for _ in range(max(4, size // 9)):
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


def median(function, args, kwargs, repeat: int) -> float:
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        function(*args, **kwargs)
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--implementation", choices=("both", "vitlib", "fast"), default="both")
    args = parser.parse_args()
    mp, ma, npred, na = images(args.size)
    range_kwargs = dict(min_th=31, max_th=240, step_th=4, min_area=0, max_area=120, step_area=1, radius=3)
    map_kwargs = dict(threshold=127, del_area=3, radius=3, eval_size=args.size // 4, map_step=8)
    nuclear_kwargs = dict(min_th=100, max_th=255, step_th=2, min_area=0, max_area=120, step_area=1, eval_mode="proximity")
    cases = [
        ("membrane_range", VitLib.evaluate_membrane_prediction_range, vitlib_fast.evaluate_membrane_prediction_range, (mp, ma), range_kwargs),
        ("membrane_map", VitLib.evaluate_membrane_prediction_map, vitlib_fast.evaluate_membrane_prediction_map, (mp, ma), map_kwargs),
        ("nuclear_range", VitLib.evaluate_nuclear_prediction_range, vitlib_fast.evaluate_nuclear_prediction_range, (npred, na), nuclear_kwargs),
    ]
    report = {}
    for name, reference, fast, function_args, kwargs in cases:
        if args.implementation == "both":
            with contextlib.redirect_stdout(io.StringIO()):
                reference_seconds = median(reference, function_args, kwargs, args.repeat)
            fast_seconds = median(fast, function_args, kwargs, args.repeat)
            report[name] = {
                "vitlib_seconds": reference_seconds,
                "fast_seconds": fast_seconds,
                "speedup": reference_seconds / fast_seconds,
            }
        elif args.implementation == "vitlib":
            with contextlib.redirect_stdout(io.StringIO()):
                report[name] = {"seconds": median(reference, function_args, kwargs, args.repeat)}
        else:
            report[name] = {"seconds": median(fast, function_args, kwargs, args.repeat)}
    report["process_peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
