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

## ドキュメント公開

`Documentation` workflowはdefault branchへのpushまたは手動実行でZensical siteをbuildし、
`github-pages` environmentを経由してGitHub Pagesへdeployします。GitHubのPages Sourceは
`GitHub Actions`に設定します。

## repository公開時のGitHub設定

repositoryをpublicへ変更した直後に、次をGitHub上で設定します。

1. repositoryのAboutに説明、`https://kotetsu0000.github.io/VitLib-fast/`、および
   `python`・`cpp`・`cuda`・`image-segmentation`・`cell-segmentation`・`pybind11`などのtopicsを設定します。
2. **Settings > Pages > Build and deployment**のSourceを`GitHub Actions`へ変更します。
3. 最初の`CI` workflowが成功した後、`master`対象のrulesetを作成し、force push・削除を
   禁止します。必須status checkに`Tests (Python 3.11–3.14)`、`Performance regression`、
   3 OSの`Native smoke`を登録します。
4. `github-pages` environmentのdeployment branch/tag ruleを`master`に制限します。
5. `v*`対象のtag rulesetを作成し、公開済みversion tagの更新・削除を制限します。
6. **Settings > Actions > General**でGitHub公式に加え、Astral、PyPA、SoftpropsのActionsが
   実行可能であることを確認します。
7. Dependabot alerts、secret scanning、private vulnerability reportingを有効にします。
8. Actionsの過去ログに公開すべきでない情報がないことを確認します。

`Documentation` workflowの最初のdeploy成功後、AboutのwebsiteとREADMEのDocumentation badgeが
公開siteを開くことを確認します。

依存関係のversion updateは`.github/dependabot.yml`でuvとGitHub Actionsを毎週確認します。
脆弱性は公開Issueへ記載せず、GitHubの`Report a vulnerability`から非公開で受け付けます。
