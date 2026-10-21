import zipfile

import pytest

from src.data.bus_bra import download


def test_sha256_of(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"abc")
    assert download.sha256_of(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_extract_strips_top_folder_and_rejects_path_traversal(tmp_path):
    z = tmp_path / "z.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("BUSBRA/bus_data.csv", "ID\n")
        zf.writestr("BUSBRA/Images/a.png", "x")
    root = tmp_path / "out"
    download.extract(z, root)
    assert (root / "bus_data.csv").is_file() and (root / "Images" / "a.png").is_file()
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("BUSBRA/../../evil.txt", "x")
    with pytest.raises(ValueError):
        download.extract(bad, tmp_path / "out2")


def test_check_local_reports_missing(tmp_path):
    assert any("bus_data.csv" in p for p in download.check_local(tmp_path))
