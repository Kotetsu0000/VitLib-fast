# 性能とメモリ

## 開発機

- CPU: Intel Core i7-12700T
- GPU: NVIDIA GeForce RTX 5070 Ti 16 GiB
- 画像: VitLibの1600×1200細胞画像
- CUDA入力: GPU常駐PyTorch `uint8` Tensor
- 計測: 初回CUDA JITを除く5回の中央値

| 処理 | CPU | CUDA | CUDA / CPU | sampled CUDA workspace |
|---|---:|---:|---:|---:|
| membrane range | 64.64 ms | 11.50 ms | 5.62× | 70 MiB |
| membrane map | 60.45 ms | 7.27 ms | 8.32× | 282 MiB |
| nuclear range | 32.94 ms | 39.38 ms | 0.84× | 50 MiB |
| NWG | 6.88 ms | 0.76 ms | 9.00× | 6 MiB |

結果は入力内容、閾値候補数、領域数、CPU/GPU競合で変わります。CUDAの初回呼び出しには
NVRTC/JIT初期化が加わります。

## 1200枚の目安

24枚×50 epochの1200枚について、定常時の単純合計は細胞膜range＋mapで約22.5秒、
細胞核rangeはCPUで約39.5秒です。学習と非同期評価を重ねた場合の実時間はCPU/GPU・
ストレージ・DataLoaderの競合で変わるため、実際のtraining loop内でも計測してください。

## 再現

```bash
OMP_NUM_THREADS=4 uv run python benchmarks/benchmark.py
OMP_NUM_THREADS=4 uv run --extra cuda python benchmarks/benchmark_torch_cuda.py
```
