"""Regenerate the shipped pybind11 type stub."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
subprocess.run(
    [
        sys.executable,
        "-m",
        "pybind11_stubgen",
        "vitlib_fast._native",
        "-o",
        str(ROOT / "src"),
        "--exit-code",
    ],
    cwd=ROOT,
    check=True,
)
stub = ROOT / "src" / "vitlib_fast" / "_native.pyi"
text = stub.read_text(encoding="utf-8")
text = re.sub(r"^openmp: bool = (?:True|False)$", "openmp: bool", text, flags=re.MULTILINE)
stub.write_text(text, encoding="utf-8")
