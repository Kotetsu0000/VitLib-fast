# リリース

GitHub Actionsの`Build and release` workflowは`v*` tagのpushで自動実行されます。
`workflow_dispatch`も、失敗したリリースの復旧やdraft/prerelease作成用として利用できます。
通常のbranch pushでは起動しません。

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
4. versionに対応するtagを作成し、pushします。

```bash
git tag v0.1.0
git push origin v0.1.0
```

workflowはpushされたtagと、tagが指すコミットの`pyproject.toml`のversionが一致することを
検証します。成功するとdraftではない通常のGitHub Releaseを自動作成し、wheel/sdistを添付します。
配布先はGitHub Releaseのみであり、PyPI公開処理は含みません。全assetの`SHA256SUMS`も生成し、
public repositoryではGitHub artifact attestationによるbuild provenanceを記録します。

手動実行する場合も既存tagを指定する必要があります。手動実行ではdraftとprereleaseを選択でき、
自動tagリリースではどちらも`false`になります。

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

sdist jobはmetadata検査に加え、隔離venvへsource distributionをインストールして公開APIの
smoke testを実行します。release jobが使用する外部Actionsは完全commit SHAへ固定し、Dependabotで
uv依存とActionsの更新を監視します。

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

## repository公開時のGitHub設定

repositoryをpublicへ変更した直後に、次をGitHub上で設定します。

1. PagesのSourceを`GitHub Actions`へ変更します。
2. `master`対象のrulesetを作成し、force push・削除を禁止してCI成功を必須にします。
3. `v*`対象のtag rulesetを作成し、公開済みversion tagの更新・削除を制限します。
4. Dependabot alerts、secret scanning、private vulnerability reportingを有効にします。
5. Actionsの過去ログに公開すべきでない情報がないことを確認します。

依存関係のversion updateは`.github/dependabot.yml`でuvとGitHub Actionsを毎週確認します。
脆弱性は公開Issueへ記載せず、GitHubの`Report a vulnerability`から非公開で受け付けます。
