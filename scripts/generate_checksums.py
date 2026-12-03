"""Generate a deterministic SHA-256 manifest for release assets."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate_checksums(directory: Path, output: Path) -> None:
    output = output.resolve()
    assets = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and not path.name.startswith(".") and path.resolve() != output
    )
    if not assets:
        raise RuntimeError(f"no release assets found in {directory}")
    lines = [f"{_sha256(path)}  {path.name}" for path in assets]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate_checksums(args.directory, args.output)


if __name__ == "__main__":
    main()
