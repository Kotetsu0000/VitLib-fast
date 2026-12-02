# 細胞膜評価

## 範囲評価

```python
rows = vitlib_fast.evaluate_membrane_prediction_range(
    pred_img,
    ans_img,
    radius=3,
    min_th=127,
    max_th=255,
    step_th=5,
    min_area=0,
    max_area=100,
    step_area=5,
)
```

戻り値の列は次の順序です。

| 列 | 内容 |
|---:|---|
| 0 | 二値化閾値 |
| 1 | 小領域削除面積 |
| 2 | precision |
| 3 | recall |
| 4 | F-measure |
| 5 | `membrane_length` |
| 6 | `tip_length` |
| 7 | `miss_length` |

閾値ごとにNWGとconnected componentsを一度だけ計算し、面積候補間で再利用します。

## 評価map

```python
score_map = vitlib_fast.evaluate_membrane_prediction_map(
    pred_img,
    ans_img,
    threshold=127,
    del_area=0,
    radius=3,
    eval_size=256,
    map_step=1,
)
```

積分画像と2次元差分配列を使い、各評価窓のF-measureを画素ごとに平均します。
`map_step`を大きくすると評価窓数が減りますが、VitLibと同じ配置規則を維持します。

## NWG

`NWG`は0/255画像を受け取り0/255画像を返します。`modify_line_width`と
`small_area_reduction`は0/1画像を扱います。CUDA Tensorを渡した場合は結果もCUDA
Tensorです。
