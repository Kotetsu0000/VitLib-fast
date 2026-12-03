from __future__ import annotations

from pathlib import Path


WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "release.yml"


def test_release_workflow_runs_for_version_tags() -> None:
    document = WORKFLOW.read_text(encoding="utf-8")

    assert 'tags: ["v*"]' in document
    assert "github.event_name == 'push' && github.ref_name || inputs.tag" in document


def test_every_release_job_checks_out_the_release_tag() -> None:
    document = WORKFLOW.read_text(encoding="utf-8")

    assert document.count("ref: ${{ env.RELEASE_TAG }}") == 4
    assert "tag_name: ${{ env.RELEASE_TAG }}" in document
    assert "releases/download/${{ env.RELEASE_TAG }}/" in document


def test_automatic_tag_release_is_public_and_stable() -> None:
    document = WORKFLOW.read_text(encoding="utf-8")

    assert "github.event_name == 'workflow_dispatch' && inputs.draft || false" in document
    assert "github.event_name == 'workflow_dispatch' && inputs.prerelease || false" in document
