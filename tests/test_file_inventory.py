"""Pruebas del inventario plano de archivos."""

from __future__ import annotations

from pathlib import Path

from src.data.file_inventory import build_file_inventory, find_duplicate_files
from src.data.hashing import sha256_of_file


def test_inventory_lists_every_file_with_correct_hash(tmp_path: Path):
    (tmp_path / "sub").mkdir()
    file_a = tmp_path / "a.png"
    file_b = tmp_path / "sub" / "b.csv"
    file_a.write_bytes(b"hello")
    file_b.write_bytes(b"world")

    inventory = build_file_inventory(tmp_path)

    assert len(inventory) == 2
    assert set(inventory["path"]) == {"a.png", "sub/b.csv"}

    row_a = inventory.loc[inventory["path"] == "a.png"].iloc[0]
    assert row_a["sha256"] == sha256_of_file(file_a)
    assert row_a["size_bytes"] == 5
    assert row_a["extension"] == ".png"


def test_inventory_raises_for_missing_root(tmp_path: Path):
    missing = tmp_path / "does_not_exist"
    try:
        build_file_inventory(missing)
        assert False, "se esperaba FileNotFoundError"
    except FileNotFoundError:
        pass


def test_find_duplicate_files_detects_repeated_content(tmp_path: Path):
    (tmp_path / "a.png").write_bytes(b"same content")
    (tmp_path / "b.png").write_bytes(b"same content")
    (tmp_path / "c.png").write_bytes(b"different content")

    inventory = build_file_inventory(tmp_path)
    duplicates = find_duplicate_files(inventory)

    assert set(duplicates["path"]) == {"a.png", "b.png"}
