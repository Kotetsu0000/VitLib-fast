# Synthetic benchmark fixtures

These four 1600 x 1200 grayscale PNG files are deterministic, synthetic
microscopy-like segmentation fixtures. They contain no external dataset,
personal information, or copied VitLib test asset.

- `img_mem.png`: reference cell-membrane boundaries
- `prod_mem.png`: membrane confidence prediction with offsets, omissions, and
  small false-positive fragments
- `img_nuc.png`: reference nuclear regions
- `prod_nuc.png`: nuclear confidence prediction with offsets, omissions, size
  variation, and small false-positive components

Regenerate them from the repository root with:

```bash
uv run python scripts/generate_benchmark_fixtures.py
```

Verify that the committed files match the deterministic generator with:

```bash
uv run python scripts/generate_benchmark_fixtures.py --check
```

Compare the complete compatible CPU API against the uv-locked VitLib:

```bash
OMP_NUM_THREADS=4 uv run python benchmarks/benchmark.py
```

The CUDA comparison covers functions with useful CUDA implementations and
accepts GPU-resident PyTorch tensors:

```bash
OMP_NUM_THREADS=4 uv run --extra cuda python benchmarks/benchmark_torch_cuda.py
```
