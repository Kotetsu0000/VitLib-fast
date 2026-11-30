# VitLib-fast

`VitLib-fast` accelerates VitLib's three expensive evaluation entry points with
pybind11/C++, native CPU code, and OpenMP where useful.

- `evaluate_membrane_prediction_range`
- `evaluate_membrane_prediction_map`
- `evaluate_nuclear_prediction_range`

All non-`old` VitLib APIs from `common`, `membrane`, `nucleus`, and
`image_processing` are available from `vitlib_fast`; `file_utils` is
intentionally excluded. PyTorch tensors are accepted without creating image
files. The three range/map entry points dispatch CUDA tensors directly to the
optional fused CUDA backend; CPU fallback remains available for constrained
VRAM and for workloads where it benchmarks faster.

Install the optional CUDA backend with `uv sync --extra cuda`. CUDA/CuPy and
PyTorch CUDA tensors are consumed through DLPack. If GPU memory cannot preserve
`VITLIB_FAST_CUDA_MIN_FREE_MB` (512 MiB by default) in addition to a
conservative operation-specific workspace estimate, evaluation falls back to
CPU. `AsyncEvaluator` provides a bounded pinned-memory queue for overlapping
CPU evaluation with the next training epoch.

Inputs retain VitLib's grayscale contract: prediction and answer values are
interpreted as `uint8` in the 0--255 range. Convert a probability tensor once
on the device before evaluation; a CUDA `uint8` tensor is then shared with
CuPy without a device-to-host copy:

```python
import torch
import vitlib_fast

prediction_u8 = prediction.sigmoid().mul(255).to(dtype=torch.uint8)
rows = vitlib_fast.evaluate_membrane_prediction_range(
    prediction_u8[0, 0],
    answer_u8[0, 0],
    radius=3,
    min_th=127,
    max_th=255,
    step_th=5,
    min_area=0,
    max_area=100,
    step_area=5,
)
```

The same calls accept `[N,H,W]` and single-channel `[N,1,H,W]` batches. Range
evaluators return one result array per image because candidate counts can
differ; map evaluation returns an `[N,H,W]` NumPy array. Images are evaluated
sequentially while remaining resident on the GPU, so workspace does not grow
with batch size. Be aware that a 24×1200×1600 float64 map result itself occupies
about 352 MiB on the host.

`NWG`, `NWG_nofix`, `modify_line_width`, and `small_area_reduction` also accept
CUDA tensors and batches. Their CUDA results stay in the source framework
(PyTorch or CuPy) instead of being copied to NumPy.

When preserving VRAM or leaving the GPU entirely to training is preferable,
stage the same tensor into a bounded pinned-memory queue. Submission applies
backpressure at `max_pending`, so delayed evaluation cannot grow host memory
without bound:

```python
with vitlib_fast.AsyncEvaluator(max_workers=1, max_pending=2) as evaluator:
    future = evaluator.submit(
        vitlib_fast.evaluate_nuclear_prediction_range,
        prediction_u8[0, 0],
        answer_u8[0, 0],
        min_th=127,
        max_th=255,
        step_th=5,
    )
    # Continue training; collect future.result() before its score is needed.
```

Set `VITLIB_FAST_BACKEND=cpu` to force the CPU path. The native worker budget
is controlled by `VITLIB_FAST_MEMORY_BUDGET_MB`; the CUDA safety reserve is
controlled by `VITLIB_FAST_CUDA_MIN_FREE_MB`.

The unrestricted build uses `-O3 -march=native` and link-time optimization.
Range evaluation labels each threshold only once, and processes one threshold
at a time instead of retaining every derived image. Peak working memory is
therefore bounded by a small number of image-sized buffers, rather than by the
number of parameter combinations. Map evaluation uses integral images and a
2-D difference array.

```bash
UV_CACHE_DIR=/tmp/vitlib-fast-uv-cache uv sync --extra test
UV_CACHE_DIR=/tmp/vitlib-fast-uv-cache uv run pytest
OMP_NUM_THREADS=4 UV_CACHE_DIR=/tmp/vitlib-fast-uv-cache uv run python benchmarks/benchmark.py
```

The reference VitLib used by compatibility and performance tests is installed
from <https://github.com/Kotetsu0000/VitLib.git> through uv.

`VITLIB_FAST_MEMORY_BUDGET_MB` controls the default 512 MiB budget used to
limit concurrent native workers. Independent threshold results are emitted as
small metric rows; threshold-sized work images are discarded immediately.

On the development i7-12700T (`OMP_NUM_THREADS=4`, 256×256 synthetic fixture,
2026-11-30), the reproducible benchmark measured 24.76× for membrane range,
3.35× for membrane map, and 7.91× for nuclear range. Isolated one-pass process
peak RSS was 75.3 MiB for VitLib-fast versus 245.5 MiB for VitLib.

On the RTX 5070 Ti with the 1600×1200 VitLib cell fixtures already resident as
PyTorch CUDA tensors, steady-state CUDA speedups over this optimized CPU
backend were 5.47× for membrane range and 8.34× for membrane map. Nuclear
range was slower on CUDA (0.82×), so asynchronous CPU evaluation remains
useful for that path. Sampled transient CUDA workspaces were 70 MiB, 282 MiB,
and 50 MiB respectively, and the private pool is released after every call.
The first call additionally pays CUDA module/JIT setup; the reported values
are warmed medians over five calls.

Standalone NWG on the same 1600×1200 fixture measured 0.76 ms on CUDA versus
6.88 ms on the native CPU path (9.00×), with about 6 MiB of sampled workspace.
