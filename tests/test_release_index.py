from __future__ import annotations

import hashlib
import runpy
from pathlib import Path


generate_index = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts" / "generate_release_index.py")
)["generate_index"]


def test_generate_release_index_lists_only_hash_pinned_wheels(tmp_path):
    wheel = tmp_path / "vitlib_fast-1.2.3-cp314-cp314-linux_x86_64.whl"
    wheel.write_bytes(b"wheel payload")
    (tmp_path / "vitlib_fast-1.2.3.tar.gz").write_bytes(b"source payload")
    output = tmp_path / "vitlib-fast-wheels.html"

    generate_index(tmp_path, "https://example.test/releases/download/v1.2.3/", output)

    document = output.read_text(encoding="utf-8")
    digest = hashlib.sha256(b"wheel payload").hexdigest()
    assert wheel.name in document
    assert f"#sha256={digest}" in document
    assert "vitlib_fast-1.2.3.tar.gz" not in document


def test_generate_release_index_requires_a_wheel(tmp_path):
    output = tmp_path / "vitlib-fast-wheels.html"

    try:
        generate_index(tmp_path, "https://example.test/", output)
    except RuntimeError as error:
        assert "no wheels found" in str(error)
    else:
        raise AssertionError("generate_index accepted an empty wheel directory")
