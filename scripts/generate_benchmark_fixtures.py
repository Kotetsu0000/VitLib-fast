"""Generate deterministic synthetic microscopy fixtures for benchmarks.

The images are deliberately synthetic: they may be redistributed with the
project and do not carry licensing or privacy concerns from a real dataset.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


HEIGHT = 1200
WIDTH = 1600
SEED = 20261203
FILENAMES = ("img_mem.png", "prod_mem.png", "img_nuc.png", "prod_nuc.png")


def _cell_contour(
    center: tuple[int, int],
    radii: tuple[int, int],
    phase: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a gently irregular closed contour resembling a cell boundary."""
    angles = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
    wobble = 1.0 + 0.09 * np.sin(3.0 * angles + phase) + 0.05 * np.sin(7.0 * angles - phase)
    wobble += rng.normal(0.0, 0.012, angles.shape)
    x = center[0] + radii[0] * wobble * np.cos(angles)
    y = center[1] + radii[1] * wobble * np.sin(angles)
    return np.rint(np.column_stack((x, y))).astype(np.int32).reshape((-1, 1, 2))


def _membrane_images(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    answer = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    prediction_lines = np.zeros_like(answer)

    contours: list[np.ndarray] = []
    row_index = 0
    for y in range(65, HEIGHT - 45, 105):
        x_offset = 45 if row_index % 2 else 0
        for x in range(60 + x_offset, WIDTH - 40, 105):
            center = (x + int(rng.integers(-13, 14)), y + int(rng.integers(-11, 12)))
            radii = (int(rng.integers(43, 57)), int(rng.integers(40, 55)))
            contour = _cell_contour(center, radii, float(rng.uniform(0, 2 * np.pi)), rng)
            contours.append(contour)
            cv2.polylines(answer, [contour], True, 255, 2, lineType=cv2.LINE_8)
        row_index += 1

    # Shift or omit a minority of boundaries and vary their confidence. This
    # makes threshold selection meaningful while retaining recognisable cells.
    for index, contour in enumerate(contours):
        if index % 19 == 0:
            continue
        shifted = contour.copy()
        shifted[:, 0, 0] += int(rng.integers(-3, 4))
        shifted[:, 0, 1] += int(rng.integers(-3, 4))
        confidence = int(rng.integers(155, 256))
        cv2.polylines(prediction_lines, [shifted], True, confidence, 2, lineType=cv2.LINE_8)

    # A few low-confidence membrane fragments and tiny false components exercise
    # small-area reduction without turning the fixture into random noise.
    for _ in range(180):
        x = int(rng.integers(8, WIDTH - 8))
        y = int(rng.integers(8, HEIGHT - 8))
        length = int(rng.integers(2, 12))
        angle = float(rng.uniform(0, 2 * np.pi))
        endpoint = (x + int(length * np.cos(angle)), y + int(length * np.sin(angle)))
        cv2.line(prediction_lines, (x, y), endpoint, int(rng.integers(130, 221)), 1, cv2.LINE_8)

    halo = cv2.GaussianBlur(prediction_lines, (0, 0), 1.35)
    prediction = np.maximum(prediction_lines, np.rint(halo * 0.72).astype(np.uint8))

    # Deterministic, smooth background texture stays below the evaluation range.
    yy, xx = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    background = 14.0 + 8.0 * np.sin(xx / 73.0) + 6.0 * np.cos(yy / 61.0)
    background += rng.normal(0.0, 2.2, (HEIGHT, WIDTH))
    prediction = np.maximum(prediction, np.clip(np.rint(background), 0, 55).astype(np.uint8))
    return answer, prediction


def _nuclear_images(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    answer = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    prediction_core = np.zeros_like(answer)

    nuclei: list[tuple[tuple[int, int], tuple[int, int], float]] = []
    row_index = 0
    for y in range(70, HEIGHT - 50, 92):
        x_offset = 42 if row_index % 2 else 0
        for x in range(70 + x_offset, WIDTH - 45, 92):
            center = (x + int(rng.integers(-18, 19)), y + int(rng.integers(-15, 16)))
            axes = (int(rng.integers(14, 27)), int(rng.integers(11, 23)))
            angle = float(rng.uniform(0.0, 180.0))
            nuclei.append((center, axes, angle))
            cv2.ellipse(answer, center, axes, angle, 0, 360, 255, -1, cv2.LINE_8)
        row_index += 1

    for index, (center, axes, angle) in enumerate(nuclei):
        if index % 17 == 0:  # missed nuclei
            continue
        shifted_center = (
            center[0] + int(rng.integers(-5, 6)),
            center[1] + int(rng.integers(-5, 6)),
        )
        predicted_axes = (
            max(5, axes[0] + int(rng.integers(-4, 5))),
            max(5, axes[1] + int(rng.integers(-4, 5))),
        )
        confidence = int(rng.integers(165, 256))
        cv2.ellipse(
            prediction_core,
            shifted_center,
            predicted_axes,
            angle + float(rng.uniform(-9.0, 9.0)),
            0,
            360,
            confidence,
            -1,
            cv2.LINE_8,
        )

    # Add small false positives, plus a few touching pairs that challenge
    # component-based inclusion/proximity evaluation.
    for _ in range(95):
        center = (int(rng.integers(10, WIDTH - 10)), int(rng.integers(10, HEIGHT - 10)))
        radius = int(rng.integers(1, 6))
        cv2.circle(prediction_core, center, radius, int(rng.integers(130, 221)), -1, cv2.LINE_8)

    blurred = cv2.GaussianBlur(prediction_core, (0, 0), 2.1)
    prediction = np.maximum(prediction_core, blurred)
    yy, xx = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    background = 24.0 + 9.0 * np.sin((xx + yy) / 91.0) + 5.0 * np.cos(xx / 47.0)
    background += rng.normal(0.0, 2.5, (HEIGHT, WIDTH))
    prediction = np.maximum(prediction, np.clip(np.rint(background), 0, 65).astype(np.uint8))
    return answer, prediction


def generate() -> dict[str, np.ndarray]:
    """Build all four benchmark fixtures in memory."""
    rng = np.random.default_rng(SEED)
    membrane_answer, membrane_prediction = _membrane_images(rng)
    nuclear_answer, nuclear_prediction = _nuclear_images(rng)
    return {
        "img_mem.png": membrane_answer,
        "prod_mem.png": membrane_prediction,
        "img_nuc.png": nuclear_answer,
        "prod_nuc.png": nuclear_prediction,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "benchmarks" / "fixtures",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if committed fixtures differ from freshly generated arrays",
    )
    args = parser.parse_args()
    images = generate()

    if args.check:
        mismatches = []
        for name, expected in images.items():
            actual = cv2.imread(str(args.output / name), cv2.IMREAD_GRAYSCALE)
            if actual is None or not np.array_equal(actual, expected):
                mismatches.append(name)
        if mismatches:
            raise SystemExit(f"fixture mismatch: {', '.join(mismatches)}")
        print(f"verified {len(images)} fixtures in {args.output}")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    for name, image in images.items():
        destination = args.output / name
        if not cv2.imwrite(str(destination), image, [cv2.IMWRITE_PNG_COMPRESSION, 9]):
            raise RuntimeError(f"failed to write {destination}")
        print(f"wrote {destination} ({image.shape[1]}x{image.shape[0]})")


if __name__ == "__main__":
    main()
