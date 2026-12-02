# リリース

GitHub Actionsの`Build and release` workflowは`workflow_dispatch`のみで起動します。tag pushや
main pushでは自動実行されません。

## 対象

- CPython 3.11、3.12、3.13、3.14
- manylinux x86_64 / aarch64
- Windows x86_64
- macOS 15 Intel / Apple Silicon
- source distribution

CUDAは任意のCuPy runtime backendであり、CUDA Toolkitをwheelへ同梱しません。同じwheelを
CPUのみでもCUDA環境でも利用できます。

## 手順

1. `pyproject.toml`のversionを更新します。
2. テスト、stub生成、ドキュメントbuildをローカルで確認します。
3. 変更をdefault branchへ反映します。
4. Actionsから`Build and release`を選び、`tag`へ`v<version>`を入力します。

workflowは入力tagと`pyproject.toml`のversion一致を検証し、wheel/sdistをGitHub Releaseへ
添付します。配布先はGitHub Releaseのみであり、PyPI公開処理は含みません。

## 固定latest wheel URL

release jobは全wheelへのリンクとSHA-256を記録したflat indexを
`vitlib-fast-wheels.html`という固定名で添付します。公開済みの最新の通常リリースは常に次の
URLから参照できます。

```text
https://github.com/Kotetsu0000/VitLib-fast/releases/latest/download/vitlib-fast-wheels.html
```

利用側では次の1コマンドで、Python ABI、OS、CPU architectureに合うwheelが選択されます。

```bash
uv add --find-links https://github.com/Kotetsu0000/VitLib-fast/releases/latest/download/vitlib-fast-wheels.html vitlib-fast
```

wheelのファイル名はversionと互換性tagを含む正規名のままです。flat indexだけを固定名にするため、
ファイル名と内部metadataの不一致は発生しません。固定名のsource distributionも、対応wheelがない
環境向けのfallbackとして引き続き添付します。

!!! note "draftと更新キャッシュ"

    draftまたはprereleaseは`releases/latest`から参照されません。通常のReleaseとして公開した
    時点で固定URLが切り替わります。利用プロジェクトを新しいリリースへ更新する場合は、固定URLを
    `--find-links`へ再指定して`uv lock --refresh-package vitlib-fast`を実行します。

private repositoryの通常のasset URLは匿名では取得できません。private期間中は認証済みの
`gh release download`でwheelをディレクトリへ取得し、そのディレクトリを`--find-links`へ渡します。

## ドキュメントartifact

公開後のドキュメントはGitHub Pagesで配信し、default branchの更新に合わせて自動build・deploy
する運用を想定しています。private repositoryでの開発期間中だけは自動実行を無効にしており、
`Build documentation` workflowを`workflow_dispatch`で実行すると、Zensical build、stubの鮮度、
テストを確認して生成した`site/`をartifactとして保存します。repository公開時に
`.github/workflows/docs.yml`のコメントアウトされたbranch triggerを有効化し、Pages deployを設定します。
