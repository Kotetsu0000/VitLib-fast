# 細胞核評価

## 範囲評価

```python
rows = vitlib_fast.evaluate_nuclear_prediction_range(
    pred_img,
    ans_img,
    min_th=127,
    max_th=255,
    step_th=5,
    min_area=0,
    max_area=None,
    step_area=5,
    eval_mode="inclusion",
    distance=5,
)
```

`inclusion`と`proximity`の列は次の順序です。

| 列 | 内容 |
|---:|---|
| 0 | 二値化閾値 |
| 1 | 小領域削除面積 |
| 2 | precision |
| 3 | recall |
| 4 | F-measure |
| 5 | `correct_num` |
| 6 | `conformity_bottom` |
| 7 | `care_num` |

## 評価モード

- `inclusion`: 予測領域の重心が正解核に含まれるかを評価します。
- `proximity`: 予測重心と正解重心の距離を`distance`で判定します。
- `iou`: 正解核ごとのIoUを集計します。

`care_rate`、`lower_ratio`、`higher_ratio`は評価対象と小さすぎる核を分ける標準面積の
計算に使われます。

## CPUとCUDA

1600×1200の実測では核rangeは最適化CPU版の方がCUDA版より高速です。学習中にCPUを
空けたい場合はCUDAを使い、GPUを学習へ集中させたい場合は`AsyncEvaluator`でCPU評価を
重ねる使い分けを推奨します。
