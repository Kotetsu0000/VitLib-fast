# PyTorch・CUDA・バッチ

## CUDA Tensorを直接評価する

```python
import torch
import vitlib_fast

# model_output: [N,1,H,W]のlogitを想定
prediction_u8 = model_output.sigmoid().mul(255).to(torch.uint8)
answer_u8 = answer.to(device=prediction_u8.device, dtype=torch.uint8)

rows_per_image = vitlib_fast.evaluate_membrane_prediction_range(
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

CUDA入力は`[H,W]`、`[N,H,W]`、`[N,1,H,W]`に対応します。多クラス出力は対象の
チャンネルを`prediction[:, channel:channel + 1]`で選択してください。

## バッチの戻り値

- range関数: 画像ごとの`[K,8]`配列を格納したlist。候補数`K`は画像ごとに異なります。
- map関数: `[N,H,W]`のNumPy float64配列。
- NWG・小領域削除・線幅変更: 入力と同じPyTorch/CuPyフレームワークのTensor。

画像は順次評価されるため、CUDA作業領域はバッチ数倍になりません。一方、mapの戻り値
自体は大きく、24×1200×1600のfloat64配列は約352 MiBです。

## CPUへ固定する

細胞核rangeは、この開発機ではCUDAよりCPUが高速でした。環境変数でCPUを強制できます。

```bash
export VITLIB_FAST_BACKEND=cpu
```

## 学習とCPU評価を重ねる

`AsyncEvaluator`は専用CUDA streamからpinned host memoryへ非同期コピーし、CPU workerで
評価します。`max_pending`を超えるsubmitは待機するため、評価遅延でメモリが無制限に
増加しません。

```python
with vitlib_fast.AsyncEvaluator(max_workers=1, max_pending=2) as evaluator:
    future = evaluator.submit(
        vitlib_fast.evaluate_nuclear_prediction_range,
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
    # 次エポックの学習を進める
    rows_per_image = future.result()
```

## メモリ設定

- `VITLIB_FAST_MEMORY_BUDGET_MB`: CPU native workerの合計作業領域。既定512 MiB。
- `VITLIB_FAST_CUDA_MIN_FREE_MB`: 評価中も残すVRAM予約量。既定512 MiB。

CUDA評価前に、予約量と処理別の保守的な作業領域見積りを満たすか確認します。不足時は
Tensorを1 byte/pixelへ変換してCPUへ転送し、互換CPU実装で評価します。
