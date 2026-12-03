from __future__ import annotations

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def test_all_external_actions_are_pinned_to_full_commit_shas() -> None:
    for workflow in WORKFLOWS.glob("*.yml"):
        document = workflow.read_text(encoding="utf-8")
        references = re.findall(r"^\s*-?\s*uses:\s*[^@\s]+@([^\s#]+)", document, re.MULTILINE)
        assert references, workflow.name
        for reference in references:
            assert re.fullmatch(r"[0-9a-f]{40}", reference), f"{workflow.name}: {reference}"


def test_documentation_workflow_deploys_pages_from_master() -> None:
    document = (WORKFLOWS / "docs.yml").read_text(encoding="utf-8")

    assert "branches: [master]" in document
    assert "actions/upload-pages-artifact@" in document
    assert "actions/deploy-pages@" in document
    assert "pages: write" in document
    assert "id-token: write" in document
    assert "name: github-pages" in document


def test_ci_covers_supported_python_and_native_platforms() -> None:
    document = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")

    assert 'python-version: ["3.11", "3.12", "3.13", "3.14"]' in document
    assert "ubuntu-latest" in document
    assert "windows-latest" in document
    assert "macos-15" in document
    assert "tests/test_performance.py" in document
