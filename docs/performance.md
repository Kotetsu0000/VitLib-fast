# 性能とメモリ

## 開発機

- CPU: Intel Core i7-12700T
- GPU: NVIDIA GeForce RTX 5070 Ti 16 GiB
- 画像: リポジトリ同梱の決定論的な合成1600×1200細胞画像
- CUDA入力: GPU常駐PyTorch `uint8` Tensor
- 計測: 結果一致の確認後、初回CUDA JITを除く3回の中央値
- membrane map: `eval_size=256`, `map_step=32`

| 処理 | VitLib CPU | Fast CPU | Fast CUDA | CPU高速化 | CUDA高速化 | CUDA workspace |
|---|---:|---:|---:|---:|---:|---:|
| membrane range | 1697.38 ms | 103.95 ms | 35.63 ms | 16.33× | 47.63× | 68 MiB |
| membrane map | 194.31 ms | 53.82 ms | 5.90 ms | 3.61× | 32.96× | 160 MiB |
| nuclear range | 1311.93 ms | 41.52 ms | 124.74 ms | 31.59× | 10.52× | 50 MiB |
| NWG | 5.21 ms | 4.87 ms | 0.69 ms | 1.07× | 7.51× | 6 MiB |
| small-area reduction | 1.75 ms | 5.36 ms | 1.14 ms | 0.33× | 1.54× | 28 MiB |
| line-width modification | 13.11 ms | 5.42 ms | 0.60 ms | 2.42× | 21.69× | 4 MiB |

結果は入力内容、閾値候補数、領域数、CPU/GPU競合で変わります。nuclear rangeはこの入力では
Fast CPUの方がFast CUDAより高速です。small-area reductionもこの入力ではVitLib CPUが
Fast CPUより高速であり、すべての補助関数が高速化されるという意味ではありません。
CUDAの初回呼び出しにはNVRTC/JIT初期化が加わります。

本来の`map_step=1`では、Fast CPUが60.46 ms、Fast CUDAが7.18 ms、sampled CUDA
workspaceが282 MiBでした。VitLibは1回の呼び出しが45秒以内に完了しなかったため、正確な
倍率は記載していません。

## 1200枚の目安

24枚×50 epochの1200枚について、`map_step=1`の定常時の単純合計は細胞膜range＋mapが
Fast CPUで約197秒、Fast CUDAで約51秒、細胞核rangeがFast CPUで約50秒、Fast CUDAで
約150秒です。学習と非同期評価を重ねた場合の実時間はCPU/GPU・
ストレージ・DataLoaderの競合で変わるため、実際のtraining loop内でも計測してください。

## 再現

```bash
OMP_NUM_THREADS=4 uv run python benchmarks/benchmark.py
OMP_NUM_THREADS=4 uv run --extra cuda --group cuda-test python benchmarks/benchmark_torch_cuda.py
```

CPU版は評価関数、NWGを含む補助カーネル、画像処理、random系ラッパーを同一入力で比較し、
出力が一致しなければ失敗します。グループまたは関数を限定できます。

```bash
OMP_NUM_THREADS=4 uv run python benchmarks/benchmark.py --groups evaluation kernels
OMP_NUM_THREADS=4 uv run python benchmarks/benchmark.py --case NWG --repeat 5
```

`evaluate_membrane_prediction_map`の本来の`map_step=1`を測る場合は`--map-step 1`を指定します。
VitLib側は非常に時間がかかるため、通常の比較では`32`を既定値にしています。fixtureは
`scripts/generate_benchmark_fixtures.py`で再生成でき、`--check`で同一性を検証できます。

VitLibを待たずに`map_step=1`のFast CPU/CUDAだけを比較する場合:

```bash
OMP_NUM_THREADS=4 uv run --extra cuda --group cuda-test python benchmarks/benchmark_torch_cuda.py \
  --case membrane_map --map-step 1 --skip-vitlib
```
