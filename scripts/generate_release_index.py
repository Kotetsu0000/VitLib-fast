"""Generate a hash-pinned flat wheel index for a GitHub Release."""

from __future__ import annotations

import argparse
import hashlib
import html
from pathlib import Path
from urllib.parse import quote, urljoin


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate_index(directory: Path, base_url: str, output: Path) -> None:
    wheels = sorted(directory.glob("*.whl"))
    if not wheels:
        raise RuntimeError(f"no wheels found in {directory}")

    links = []
    for wheel in wheels:
        url = urljoin(base_url.rstrip("/") + "/", quote(wheel.name))
        href = f"{url}#sha256={_sha256(wheel)}"
        links.append(
            f'    <a href="{html.escape(href, quote=True)}">'
            f"{html.escape(wheel.name)}</a><br>"
        )

    document = "\n".join(
        [
            "<!doctype html>",
            '<html lang="en">',
            "  <head>",
            '    <meta charset="utf-8">',
            "    <title>VitLib-fast wheels</title>",
            "  </head>",
            "  <body>",
            *links,
            "  </body>",
            "</html>",
            "",
        ]
    )
    output.write_text(document, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate_index(args.directory, args.base_url, args.output)


if __name__ == "__main__":
    main()
