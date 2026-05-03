"""Offline tests for UIUC dataset name parsing."""

from pathlib import Path

import pytest

import uiuc_dataset as ud


def test_extract_dat_filenames_order_and_unique() -> None:
    html = """
    ag35.dat \\ Drela \\ ag35.gif
    ag03.dat \\ Drela \\
    ag35.dat \\ duplicate
    naca0012.dat \\ NACA
    """
    names = ud.extract_dat_filenames(html)
    assert names == ["ag35.dat", "ag03.dat", "naca0012.dat"]


def test_build_y100_from_ag35_only(tmp_path) -> None:
    import shutil

    root = tmp_path / "proj"
    data = root / "data"
    data.mkdir(parents=True)
    ag = (
        Path(__file__).resolve().parent.parent / "data" / "ag35.dat"
    )
    if not ag.is_file():
        pytest.skip("data/ag35.dat not present")
    shutil.copy(ag, data / "ag35.dat")
    y, names = ud.build_y100_array_from_data_dir(data)
    assert y.ndim == 2 and y.shape[1] == 100
    assert len(names) >= 1
