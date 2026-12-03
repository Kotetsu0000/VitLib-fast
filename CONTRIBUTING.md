# Contributing

Thank you for contributing to VitLib-fast. Changes should preserve VitLib
compatibility, bounded memory use, and measurable performance.

## Development setup

```bash
uv sync --extra test --extra docs
```

VitLib is fetched from its GitHub repository as a development-only dependency.
It must not become a runtime dependency of VitLib-fast.

## Checks

Run the CPU test suite and documentation build before opening a pull request:

```bash
uv run pytest
uv run --extra docs python scripts/generate_stubs.py
uv run --extra docs zensical build --clean
uv lock --check
```

CUDA changes also require an NVIDIA GPU and the optional dependencies:

```bash
uv sync --extra test --extra docs --extra cuda --group cuda-test
uv run pytest tests/test_cuda.py
```

## Compatibility and performance

- Integer metric outputs must match VitLib exactly.
- Floating-point differences are accepted only when caused by calculation
  order.
- New acceleration must not make an existing supported input slower than the
  VitLib reference in the controlled performance tests.
- Avoid workspaces that grow with the number of threshold/area combinations or
  batch size.

Include tests for observable behavior changes. Performance changes should also
include reproducible benchmark results and peak-memory observations.

## Pull requests

Keep pull requests focused and explain the affected backend, compatibility
impact, memory impact, and validation performed. Do not commit generated build
directories, local environments, benchmark output, model data, or credentials.
