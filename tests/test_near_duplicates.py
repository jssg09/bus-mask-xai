"""Pruebas del hash perceptual (average hash) usado para candidatos a duplicado visual."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.data.near_duplicates import (
    average_hash,
    compute_hashes,
    find_near_duplicate_pairs,
    hamming_distance,
)


def test_identical_images_have_zero_distance(tmp_path: Path):
    image = np.random.default_rng(0).integers(0, 255, size=(32, 32), dtype=np.uint8)
    path_a = tmp_path / "a.png"
    path_b = tmp_path / "b.png"
    cv2.imwrite(str(path_a), image)
    cv2.imwrite(str(path_b), image)

    assert hamming_distance(average_hash(path_a), average_hash(path_b)) == 0


def test_very_different_images_are_not_flagged_as_candidates(tmp_path: Path):
    checkerboard = np.indices((32, 32)).sum(axis=0) % 2 * 255
    checkerboard = checkerboard.astype(np.uint8)
    gradient = np.tile(np.linspace(0, 255, 32, dtype=np.uint8), (32, 1))
    cv2.imwrite(str(tmp_path / "checkerboard.png"), checkerboard)
    cv2.imwrite(str(tmp_path / "gradient.png"), gradient)

    hashes = compute_hashes(tmp_path, ["checkerboard", "gradient"])
    candidates = find_near_duplicate_pairs(hashes, max_distance=5)

    assert candidates.empty


def test_find_near_duplicate_pairs_flags_identical_content(tmp_path: Path):
    image = np.random.default_rng(1).integers(0, 255, size=(32, 32), dtype=np.uint8)
    for name in ("x", "y", "z"):
        cv2.imwrite(str(tmp_path / f"{name}.png"), image)

    hashes = compute_hashes(tmp_path, ["x", "y", "z"])
    candidates = find_near_duplicate_pairs(hashes, max_distance=0)

    assert len(candidates) == 3  # las 3 combinaciones posibles entre x, y, z
