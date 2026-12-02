# インストール

## 固定URLから最新版wheelを追加

公開済みの最新GitHub Releaseでは、固定URLのwheel一覧から利用環境に合うwheelを`uv`が
自動選択します。

```bash
uv add --find-links https://github.com/Kotetsu0000/VitLib-fast/releases/latest/download/vitlib-fast-wheels.html vitlib-fast
```

このURLはリリースごとに変わりません。CPython 3.11–3.14とOS/CPUに対応する正規のversion付き
wheelから選ぶため、利用環境でのC++ビルドは不要です。GitHub Releaseをdraftまたはprereleaseの
まま作成した場合は`releases/latest`の対象にならないため、通常のReleaseとして公開後に利用できます。

通常の固定URLはrepositoryがpublicになってから利用します。private期間中に認証済みのGitHub CLIで
検証する場合は、assetをダウンロードしてローカルパスから追加します。

```bash
gh release download --repo Kotetsu0000/VitLib-fast --pattern "*.whl" --dir ./vitlib-fast-wheels
uv add --find-links ./vitlib-fast-wheels vitlib-fast
```

既に固定URLを依存として追加しており、新しいリリースへ更新する場合はキャッシュも更新します。

```bash
uv lock --refresh-package vitlib-fast --find-links https://github.com/Kotetsu0000/VitLib-fast/releases/latest/download/vitlib-fast-wheels.html
uv sync
```

## CPU版

固定URLの一覧から対応wheelをインストールします。VitLibは比較テスト専用であり、利用時の依存には
含まれません。

```bash
uv add --find-links https://github.com/Kotetsu0000/VitLib-fast/releases/latest/download/vitlib-fast-wheels.html vitlib-fast
```

対応予定の配布対象はCPython 3.11–3.14、Linux、Windows、macOSです。

## CUDA版

CUDA処理は任意依存のCuPyを使います。同じ固定URLで`cuda` extraを指定します。

```bash
uv add --find-links https://github.com/Kotetsu0000/VitLib-fast/releases/latest/download/vitlib-fast-wheels.html "vitlib-fast[cuda]"
```

## source distribution fallback

対応wheelがない環境では、従来の固定URLからsource distributionをビルドできます。

```bash
uv add "vitlib-fast @ https://github.com/Kotetsu0000/VitLib-fast/releases/latest/download/vitlib-fast-latest.tar.gz"
```

この場合のみC++コンパイラが必要です。

PyTorchは学習環境側のものを利用するため、VitLib-fastのランタイム依存には含みません。
PyTorch CUDA TensorはDLPackでCuPyと共有され、連続な`uint8` Tensorでは入力コピーを
行いません。

!!! warning "入力値域"

    VitLibと同じく、予測値は0–255の`uint8`グレースケール画像として解釈します。
    0–1の確率Tensorを直接渡さず、GPU上で変換してください。

```python
prediction_u8 = prediction.sigmoid().mul(255).to(torch.uint8)
```

## 開発環境

```bash
uv sync --extra test --extra docs
uv run pytest
uv run zensical serve
```

CUDA実機テストも導入する場合は次のようにします。

```bash
uv sync --extra test --extra docs --extra cuda
uv run pytest tests/test_cuda.py
```
