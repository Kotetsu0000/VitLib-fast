"""Compare VitLib CPU, vitlib-fast CPU, and resident PyTorch CUDA tensors."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import statistics
import threading
import time

import cv2
import cupy as cp
import numpy as np
import torch

import VitLib
import vitlib_fast


FIXTURES = Path(__file__).resolve().parent / "fixtures"
CASE_NAMES = (
    "membrane_range",
    "membrane_map",
    "nuclear_range",
    "nwg",
    "small_area_reduction",
    "modify_line_width",
)


def _read(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def _median(function, args, kwargs, repeat: int, cuda: bool, quiet: bool = False) -> float:
    samples = []
    for _ in range(repeat):
        if cuda:
            torch.cuda.synchronize()
        output = io.StringIO()
        with contextlib.redirect_stdout(output) if quiet else contextlib.nullcontext():
            start = time.perf_counter()
            function(*args, **kwargs)
            if cuda:
                torch.cuda.synchronize()
            samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def _peak_workspace(function, args, kwargs, repeat: int = 8) -> int:
    """Sample incremental device memory while repeatedly evaluating."""
    torch.cuda.synchronize()
    baseline_free = cp.cuda.runtime.memGetInfo()[0]
    minimum_free = baseline_free
    stopped = threading.Event()

    def sample() -> None:
        nonlocal minimum_free
        cp.cuda.Device().use()
        while not stopped.is_set():
            minimum_free = min(minimum_free, cp.cuda.runtime.memGetInfo()[0])
            time.sleep(0.0005)

    monitor = threading.Thread(target=sample, name="cuda-memory-monitor")
    monitor.start()
    try:
        for _ in range(repeat):
            function(*args, **kwargs)
        torch.cuda.synchronize()
    finally:
        stopped.set()
        monitor.join()
    return max(0, baseline_free - minimum_free)


def _host(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, cp.ndarray):
        return cp.asnumpy(value)
    return np.asarray(value)


def _verify(name: str, actual, expected) -> None:
    actual_array = _host(actual)
    expected_array = _host(expected)
    if name == "membrane_range":
        np.testing.assert_array_equal(actual_array[:, [0, 1, 5, 6, 7]], expected_array[:, [0, 1, 5, 6, 7]])
        np.testing.assert_allclose(actual_array[:, 2:5], expected_array[:, 2:5], rtol=2e-6, atol=2e-7)
    elif name == "nuclear_range":
        np.testing.assert_array_equal(actual_array[:, [0, 1, 5, 6, 7]], expected_array[:, [0, 1, 5, 6, 7]])
        np.testing.assert_allclose(actual_array[:, 2:5], expected_array[:, 2:5], rtol=2e-6, atol=2e-7)
    elif np.issubdtype(expected_array.dtype, np.integer):
        np.testing.assert_array_equal(actual_array, expected_array)
    else:
        np.testing.assert_allclose(actual_array, expected_array, rtol=2e-6, atol=2e-7, equal_nan=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument(
        "--map-step",
        type=int,
        default=32,
        help="map stride; use 1 for production settings (very slow in reference VitLib)",
    )
    parser.add_argument("--case", action="append", choices=CASE_NAMES, dest="case_names")
    parser.add_argument(
        "--skip-vitlib",
        action="store_true",
        help="compare Fast CPU and CUDA only, useful for map-step 1",
    )
    args = parser.parse_args()

    membrane_pred = _read(args.fixtures / "prod_mem.png")
    membrane_ans = _read(args.fixtures / "img_mem.png")
    nuclear_pred = _read(args.fixtures / "prod_nuc.png")
    nuclear_ans = _read(args.fixtures / "img_nuc.png")
    membrane_binary = ((membrane_pred > 127) * 255).astype(np.uint8)
    membrane_binary01 = membrane_binary // 255

    cpu_inputs = {
        "membrane_range": (membrane_pred, membrane_ans),
        "membrane_map": (membrane_pred, membrane_ans),
        "nuclear_range": (nuclear_pred, nuclear_ans),
        "nwg": (membrane_binary,),
        "small_area_reduction": (membrane_binary01,),
        "modify_line_width": (membrane_binary01,),
    }
    gpu_inputs = {
        name: tuple(torch.as_tensor(image, device="cuda") for image in values)
        for name, values in cpu_inputs.items()
    }
    cases = (
        (
            "membrane_range",
            VitLib.evaluate_membrane_prediction_range,
            vitlib_fast.evaluate_membrane_prediction_range,
            dict(radius=3, min_th=127, max_th=255, step_th=5, min_area=0, max_area=100, step_area=5),
        ),
        (
            "membrane_map",
            VitLib.evaluate_membrane_prediction_map,
            vitlib_fast.evaluate_membrane_prediction_map,
            dict(threshold=127, del_area=0, radius=3, eval_size=256, map_step=args.map_step),
        ),
        (
            "nuclear_range",
            VitLib.evaluate_nuclear_prediction_range,
            vitlib_fast.evaluate_nuclear_prediction_range,
            dict(min_th=127, max_th=255, step_th=5, min_area=0, max_area=None, step_area=5, eval_mode="inclusion"),
        ),
        ("nwg", VitLib.NWG, vitlib_fast.NWG, dict(symmetric=False)),
        (
            "small_area_reduction",
            VitLib.small_area_reduction,
            vitlib_fast.small_area_reduction,
            dict(area_th=20),
        ),
        ("modify_line_width", VitLib.modify_line_width, vitlib_fast.modify_line_width, dict(radius=3)),
    )

    report = {}
    for name, reference, fast, kwargs in cases:
        if args.case_names and name not in args.case_names:
            continue
        cpu_args = cpu_inputs[name]
        gpu_args = gpu_inputs[name]

        # Verify both optimized paths before timing. The first CUDA call also
        # excludes one-time CUDA module/NVRTC setup from steady-state samples.
        fast_cpu_result = fast(*cpu_args, **kwargs)
        fast_cuda_result = fast(*gpu_args, **kwargs)
        torch.cuda.synchronize()
        if args.skip_vitlib:
            _verify(name, fast_cuda_result, fast_cpu_result)
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                expected = reference(*cpu_args, **kwargs)
            _verify(name, fast_cpu_result, expected)
            _verify(name, fast_cuda_result, expected)

        cpu_seconds = _median(fast, cpu_args, kwargs, args.repeat, False)
        cuda_seconds = _median(fast, gpu_args, kwargs, args.repeat, True)
        entry = {
            "vitlib_fast_cpu_seconds": cpu_seconds,
            "vitlib_fast_cuda_seconds": cuda_seconds,
            "cuda_over_fast_cpu": cpu_seconds / cuda_seconds,
            "sampled_cuda_workspace_mib": _peak_workspace(fast, gpu_args, kwargs) / (1024 * 1024),
            "verified": True,
        }
        if not args.skip_vitlib:
            reference_seconds = _median(reference, cpu_args, kwargs, args.repeat, False, quiet=True)
            entry.update(
                vitlib_cpu_seconds=reference_seconds,
                fast_cpu_speedup=reference_seconds / cpu_seconds,
                fast_cuda_speedup=reference_seconds / cuda_seconds,
            )
        report[name] = entry

    report["metadata"] = {
        "shape": list(membrane_pred.shape),
        "fixtures": str(args.fixtures.resolve()),
        "repeat": args.repeat,
        "map_step": args.map_step,
        "vitlib_skipped": args.skip_vitlib,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
