# VitLib-fast

[![CI](https://github.com/Kotetsu0000/VitLib-fast/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/Kotetsu0000/VitLib-fast/actions/workflows/ci.yml)
[![Documentation](https://github.com/Kotetsu0000/VitLib-fast/actions/workflows/docs.yml/badge.svg?branch=master)](https://kotetsu0000.github.io/VitLib-fast/)
[![GitHub Release](https://img.shields.io/github/v/release/Kotetsu0000/VitLib-fast?display_name=tag&sort=semver&logo=github)](https://github.com/Kotetsu0000/VitLib-fast/releases/latest)
[![Python](https://img.shields.io/badge/Python-3.11--3.14-3776AB?logo=python&logoColor=white)](https://github.com/Kotetsu0000/VitLib-fast#supported-environments)
[![Platforms](https://img.shields.io/badge/platform-Linux%20%7C%20Windows%20%7C%20macOS-555555)](https://github.com/Kotetsu0000/VitLib-fast#supported-environments)
[![CPU](https://img.shields.io/badge/CPU-C%2B%2B20%20%7C%20OpenMP-00599C?logo=cplusplus&logoColor=white)](https://github.com/Kotetsu0000/VitLib-fast/blob/master/docs/performance.md)
[![CUDA](https://img.shields.io/badge/CUDA-optional-76B900?logo=nvidia&logoColor=white)](https://github.com/Kotetsu0000/VitLib-fast/blob/master/docs/guides/pytorch.md)

VitLib-fast is a result-compatible, high-performance implementation of
[VitLib](https://github.com/Kotetsu0000/VitLib)'s cell membrane and cell nucleus
evaluation routines. It is designed to evaluate segmentation predictions
directly inside a training loop, without first writing evaluation images to
disk.

The main evaluation paths use C++20 and OpenMP on CPU, with optional CUDA
kernels for GPU-resident PyTorch tensors and CuPy arrays. The library also
provides bounded-memory batching and asynchronous CPU evaluation for workloads
where the GPU should remain dedicated to model training.

## Highlights

- Accelerates the three expensive VitLib entry points:
  `evaluate_membrane_prediction_range`,
  `evaluate_membrane_prediction_map`, and
  `evaluate_nuclear_prediction_range`.
- Preserves VitLib's integer metric counts exactly. Only insignificant
  floating-point differences caused by calculation order are accepted.
- Accepts NumPy arrays, CPU tensors, PyTorch CUDA tensors, and CuPy arrays.
- Accepts individual images and `[N,H,W]` or `[N,1,H,W]` batches.
- Shares CUDA PyTorch tensors with CuPy through DLPack when possible.
- Bounds CPU working memory, CUDA workspace, and asynchronous queue depth.
- Includes every non-`old` API from VitLib's `common`, `membrane`, `nucleus`,
  and `image_processing` modules. `file_utils.py` is intentionally excluded.
- Ships type information through `py.typed` and a generated pybind11 stub.

## Supported environments

| Component | Supported configuration |
|---|---|
| Python | CPython 3.11, 3.12, 3.13, and 3.14 |
| Linux | x86_64 and aarch64 manylinux wheels |
| Windows | x86_64 wheels |
| macOS | Intel x86_64 and Apple Silicon arm64 wheels |
| CPU backend | C++20, with OpenMP when available |
| CUDA backend | Optional CuPy backend; PyTorch itself remains user-managed |
| Vulkan | Not provided |

CUDA is optional. The same VitLib-fast wheel works as a CPU-only installation
or with the `cuda` extra installed.

## Installation

VitLib-fast is distributed through GitHub Releases, not PyPI. A stable flat
wheel index allows `uv` to select the correct Python ABI, operating system, and
CPU architecture automatically:

```bash
uv add \
  --find-links https://github.com/Kotetsu0000/VitLib-fast/releases/latest/download/vitlib-fast-wheels.html \
  vitlib-fast
```

Install the optional CUDA dependencies with:

```bash
uv add \
  --find-links https://github.com/Kotetsu0000/VitLib-fast/releases/latest/download/vitlib-fast-wheels.html \
  "vitlib-fast[cuda]"
```

For an unsupported platform, a stable source archive is available. Building it
locally requires a C++ compiler:

```bash
uv add "vitlib-fast @ https://github.com/Kotetsu0000/VitLib-fast/releases/latest/download/vitlib-fast-latest.tar.gz"
```

See the [installation guide](docs/installation.md) for CUDA setup, source-build
fallbacks, and refreshing an existing installation to a newer release.

## Quick start

VitLib-compatible images are two-dimensional `uint8` grayscale arrays in the
0–255 range. The example below searches membrane thresholds and component-area
filters:

```python
import numpy as np
import vitlib_fast as vf

prediction = np.asarray(prediction_image, dtype=np.uint8)
answer = np.asarray(answer_image, dtype=np.uint8)

rows = vf.evaluate_membrane_prediction_range(
    prediction,
    answer,
    radius=3,
    min_th=127,
    max_th=255,
    step_th=5,
    min_area=0,
    max_area=100,
    step_area=5,
)

# Columns: threshold, del_area, precision, recall, fmeasure,
#          membrane_length, tip_length, miss_length
best = rows[np.argmax(rows[:, 4])]
```

### PyTorch CUDA tensors and batches

Model output can remain on the GPU. Convert probabilities to the required
0–255 `uint8` representation once on-device:

```python
import torch
import vitlib_fast as vf

# logits: [N,1,H,W]
prediction_u8 = logits.sigmoid().mul(255).to(dtype=torch.uint8)

# This example assumes the target is already encoded as 0 or 255.
answer_u8 = target.to(device=prediction_u8.device, dtype=torch.uint8)

rows_per_image = vf.evaluate_membrane_prediction_range(
    prediction_u8,
    answer_u8,
    radius=3,
    min_th=127,
    max_th=255,
    step_th=5,
    min_area=0,
    max_area=100,
    step_area=5,
)
```

Range evaluators return a list of `[K,8]` NumPy arrays for a batch because the
number of candidates can differ per image. Membrane map evaluation returns an
`[N,H,W]` NumPy `float64` array. CUDA implementations of `NWG`,
`modify_line_width`, and `small_area_reduction` return data in the source
framework instead of copying it to NumPy.

## Backends and API coverage

| Operation | Native CPU | CUDA | Batched |
|---|:---:|:---:|:---:|
| `evaluate_membrane_prediction_range` | Yes | Yes | Yes |
| `evaluate_membrane_prediction_map` | Yes | Yes | Yes |
| `evaluate_nuclear_prediction_range` | Yes | Yes | Yes |
| `NWG` / `NWG_nofix` | Yes | Yes | Yes |
| `modify_line_width` | Yes | Yes | Yes |
| `small_area_reduction` | Yes | Yes | Yes |
| Remaining non-`old` VitLib APIs | Yes | Not applicable | Function-dependent |

NumPy arrays and CPU tensors use the native CPU implementation. A CUDA tensor
or CuPy array selects CUDA for the accelerated operations when the CUDA extra
is available and enough VRAM remains. Otherwise, evaluation falls back to the
compatible CPU path.

Inspect the active capabilities with:

```python
import vitlib_fast as vf

print(vf.backend_info())
```

The complete API is grouped into:

- [Common processing and NWG](docs/api/common.md)
- [Cell membrane evaluation](docs/api/membrane.md)
- [Cell nucleus evaluation](docs/api/nucleus.md)
- [Image processing and augmentation](docs/api/image_processing.md)
- [Asynchronous evaluation](docs/api/async.md)

## Memory behavior

VitLib-fast processes batched images sequentially, so CUDA workspace does not
grow in proportion to batch size. Result arrays still occupy their full host
memory: a `24 × 1200 × 1600` membrane map in `float64` is approximately
352 MiB.

| Environment variable | Default | Purpose |
|---|---:|---|
| `VITLIB_FAST_BACKEND` | `auto` | Set to `cpu` to disable CUDA dispatch |
| `VITLIB_FAST_MEMORY_BUDGET_MB` | 512 MiB | Limits aggregate native worker workspace |
| `VITLIB_FAST_CUDA_MIN_FREE_MB` | 512 MiB | VRAM reserve preserved before CUDA evaluation |

`AsyncEvaluator` can overlap CPU evaluation with the next training epoch. Its
bounded queue applies backpressure instead of allowing pinned host memory to
grow without limit:

```python
with vf.AsyncEvaluator(max_workers=1, max_pending=2) as evaluator:
    future = evaluator.submit(
        vf.evaluate_nuclear_prediction_range,
        prediction_u8,
        answer_u8,
        min_th=127,
        max_th=255,
        step_th=5,
        min_area=0,
        max_area=None,
        step_area=5,
        eval_mode="inclusion",
    )
    # Continue training here.
    rows_per_image = future.result()
```

## Compatibility guarantees

Compatibility and property-based tests compare VitLib-fast against VitLib
installed directly from its GitHub repository.

- Integer outputs such as `membrane_length`, `tip_length`, `miss_length`, and
  nucleus counts must match exactly.
- Floating-point metrics may differ only by normal floating-point calculation
  order.
- Threshold, component-area, and output ordering follow VitLib behavior.
- VitLib is a development and test dependency only; it is not included in
  VitLib-fast wheels.

VitLib-fast is API-compatible with the covered functions, but it is not a full
package-level replacement because `old` modules and `file_utils.py` are not
included.

## Performance

The following warmed three-run medians were measured on an Intel Core
i7-12700T and NVIDIA GeForce RTX 5070 Ti using the bundled synthetic 1600×1200
fixtures. CUDA inputs were GPU-resident PyTorch `uint8` tensors. Every row was
checked against VitLib before it was timed; the membrane map used
`eval_size=256, map_step=32` so that the reference implementation completes in
a practical time.

| Operation | VitLib CPU | Fast CPU | Fast CUDA | CPU speedup | CUDA speedup | CUDA workspace |
|---|---:|---:|---:|---:|---:|---:|
| Membrane range | 1697.38 ms | 103.95 ms | 35.63 ms | 16.33× | 47.63× | 68 MiB |
| Membrane map | 194.31 ms | 53.82 ms | 5.90 ms | 3.61× | 32.96× | 160 MiB |
| Nuclear range | 1311.93 ms | 41.52 ms | 124.74 ms | 31.59× | 10.52× | 50 MiB |
| NWG | 5.21 ms | 4.87 ms | 0.69 ms | 1.07× | 7.51× | 6 MiB |
| Small-area reduction | 1.75 ms | 5.36 ms | 1.14 ms | 0.33× | 1.54× | 28 MiB |
| Line-width modification | 13.11 ms | 5.42 ms | 0.60 ms | 2.42× | 21.69× | 4 MiB |

Nuclear range was faster on the optimized CPU path than CUDA in this
environment. Small-area reduction is also faster in VitLib than the optimized
CPU wrapper for this input, while the CUDA path is faster. Use CUDA when freeing
CPU resources is important, or use `AsyncEvaluator` when the GPU should remain
focused on training. One-time CUDA NVRTC/JIT setup is excluded.

With the production `map_step=1`, membrane map took 60.46 ms on Fast CPU and
7.18 ms on Fast CUDA with 282 MiB of sampled CUDA workspace. VitLib did not
finish that single call within a 45-second limit, so no misleading exact
speedup is reported for that setting.

See [performance and memory](docs/performance.md) for methodology, the
1200-image workload estimate, and reproduction commands.

## Documentation

The full Japanese documentation is built with Zensical, mkdocstrings, and a
generated pybind11 stub:

- Published documentation: <https://kotetsu0000.github.io/VitLib-fast/>
- [PyTorch, CUDA, and batch guide](docs/guides/pytorch.md)
- [Membrane evaluation guide](docs/guides/membrane.md)
- [Nucleus evaluation guide](docs/guides/nuclear.md)
- [Release process](docs/release.md)

Run the documentation locally:

```bash
uv sync --extra docs
uv run --extra docs zensical serve
```

To expose the preview to other devices on the local network:

```bash
uv run --extra docs zensical serve --dev-addr 0.0.0.0:8000
```

## Development

```bash
uv sync --extra test --extra docs
uv run pytest
OMP_NUM_THREADS=4 uv run python benchmarks/benchmark.py
```

This compares all deterministic and random-compatible public functions on the
bundled fixtures and fails immediately if outputs differ. Use `--groups`,
repeatable `--case`, and `--map-step` to narrow or adjust a run.

CUDA tests and benchmarks require the optional extra and an accessible NVIDIA
GPU:

```bash
uv sync --extra test --extra docs --extra cuda --group cuda-test
uv run pytest tests/test_cuda.py
OMP_NUM_THREADS=4 uv run --extra cuda --group cuda-test python benchmarks/benchmark_torch_cuda.py
```

Local builds use `-O3 -march=native` and link-time optimization when supported.
Release wheels set `VITLIB_FAST_PORTABLE=ON` to avoid host-specific CPU
instructions. See the [development guide](docs/development.md) for wheel and
stub generation. Contributions should follow [CONTRIBUTING.md](CONTRIBUTING.md),
and vulnerabilities should be reported according to [SECURITY.md](SECURITY.md).
