# 開発

## セットアップ

```bash
uv sync --extra test --extra docs
```

VitLibはdevelopment groupからGitHubリポジトリをuvで取得し、互換性・PBT・性能比較だけに
利用します。リリースwheelには含まれません。

## テスト

```bash
uv run pytest
uv sync --extra test --extra cuda --group cuda-test
uv run pytest tests/test_cuda.py
```

通常の隔離環境でGPUが見えない場合、CUDAテストはskipされます。

## ドキュメント

```bash
uv run --extra docs zensical serve
uv run --extra docs zensical build --clean
```

## pybind11 stub

ネイティブ拡張を再ビルドした後に生成します。

```bash
uv sync --extra docs --reinstall-package vitlib-fast
uv run --extra docs python scripts/generate_stubs.py
```

生成物`src/vitlib_fast/_native.pyi`と`py.typed`はwheelへ同梱されます。CIでは再生成後の
差分を確認し、C++シグネチャとstubのずれを検出します。

## ローカルwheel

この開発機向けの無制約ビルドは`-march=native`を使用します。

```bash
uv build --wheel
```

配布wheelは`VITLIB_FAST_PORTABLE=ON`でホスト固有命令を無効化します。
