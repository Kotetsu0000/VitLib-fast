"""Benchmark resident PyTorch CUDA tensors against the optimized CPU path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import threading
import time

import cv2
import cupy as cp
import numpy as np
import torch

import vitlib_fast


def _read(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def _median(function, args, kwargs, repeat: int, cuda: bool) -> float:
    samples = []
    for _ in range(repeat):
        if cuda:
            torch.cuda.synchronize()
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures", type=Path, default=Path("ref/VitLib/tests"))
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()

    membrane_pred = _read(args.fixtures / "prod_mem.png")
    membrane_ans = _read(args.fixtures / "img_mem.png")
    nuclear_pred = _read(args.fixtures / "prod_nuc.png")
    nuclear_ans = _read(args.fixtures / "img_nuc.png")
    cpu_inputs = ((membrane_pred, membrane_ans), (membrane_pred, membrane_ans), (nuclear_pred, nuclear_ans))
    gpu_inputs = tuple(
        tuple(torch.as_tensor(image, device="cuda") for image in pair)
        for pair in cpu_inputs
    )
    cases = (
        (
            "membrane_range",
            vitlib_fast.evaluate_membrane_prediction_range,
            dict(radius=3, min_th=127, max_th=255, step_th=5, min_area=0, max_area=100, step_area=5),
        ),
        (
            "membrane_map",
            vitlib_fast.evaluate_membrane_prediction_map,
            dict(threshold=127, del_area=0, radius=3, eval_size=256, map_step=1),
        ),
        (
            "nuclear_range",
            vitlib_fast.evaluate_nuclear_prediction_range,
            dict(min_th=127, max_th=255, step_th=5, min_area=0, max_area=None, step_area=5, eval_mode="inclusion"),
        ),
    )
    report = {}
    for (name, function, kwargs), cpu_args, gpu_args in zip(cases, cpu_inputs, gpu_inputs, strict=True):
        function(*gpu_args, **kwargs)  # Exclude one-time CUDA module/JIT setup.
        cpu_seconds = _median(function, cpu_args, kwargs, args.repeat, False)
        cuda_seconds = _median(function, gpu_args, kwargs, args.repeat, True)
        report[name] = {
            "cpu_seconds": cpu_seconds,
            "torch_cuda_seconds": cuda_seconds,
            "cuda_over_cpu": cpu_seconds / cuda_seconds,
            "sampled_cuda_workspace_mib": _peak_workspace(function, gpu_args, kwargs) / (1024 * 1024),
        }
    binary_cpu = ((membrane_pred > 127) * 255).astype(np.uint8)
    binary_gpu = torch.as_tensor(binary_cpu, device="cuda")
    vitlib_fast.NWG(binary_gpu)
    nwg_cpu_seconds = _median(vitlib_fast.NWG, (binary_cpu,), {}, args.repeat, False)
    nwg_cuda_seconds = _median(vitlib_fast.NWG, (binary_gpu,), {}, args.repeat, True)
    report["nwg"] = {
        "cpu_seconds": nwg_cpu_seconds,
        "torch_cuda_seconds": nwg_cuda_seconds,
        "cuda_over_cpu": nwg_cpu_seconds / nwg_cuda_seconds,
        "sampled_cuda_workspace_mib": _peak_workspace(vitlib_fast.NWG, (binary_gpu,), {}) / (1024 * 1024),
    }
    report["shape"] = list(membrane_pred.shape)
    report["torch"] = torch.__version__
    report["torch_cuda"] = torch.version.cuda
    report["device"] = torch.cuda.get_device_name()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
