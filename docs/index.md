# VitLib-fast

VitLib-fastは、細胞膜・細胞核画像の評価処理をVitLib互換の結果で高速化するライブラリです。
主要な評価処理はC++20、OpenMP、CUDAで実装され、NumPy配列に加えてPyTorch CUDA
TensorとCuPy配列を直接受け取れます。

## 現在の実装範囲

- `evaluate_membrane_prediction_range`
- `evaluate_membrane_prediction_map`
- `evaluate_nuclear_prediction_range`
- NWG細線化、小領域削除、線幅変更のCPU/CUDA実装
- `[H,W]`、`[N,H,W]`、`[N,1,H,W]`入力
- VitLibの非`old` API（`file_utils.py`を除く）
- VRAM予約量を考慮したCPUフォールバック
- pinned memoryを使った非同期CPU評価

!!! note "互換性"

    整数カウントはVitLibと完全一致させます。浮動小数点値についてのみ、計算順による
    微小な差を許容しています。互換性はGitHubからuvで取得したVitLibに対するPBTで
    検証しています。

## バックエンド選択

NumPy配列とCPU TensorはネイティブCPU実装を利用します。CUDA TensorまたはCuPy配列を
主要評価関数へ渡し、CUDA extraがインストール済みならCUDA実装を自動選択します。
空きVRAMが安全予約量と推定作業領域を満たさない場合はCPUへフォールバックします。

```python
import vitlib_fast

print(vitlib_fast.backend_info())
```

Vulkanバックエンドは提供しません。

## 次に読む

- [インストール](installation.md)
- [PyTorch・CUDA・バッチ](guides/pytorch.md)
- [細胞膜評価](guides/membrane.md)
- [細胞核評価](guides/nuclear.md)
- [性能とメモリ](performance.md)
