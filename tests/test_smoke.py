"""Smoke tests for geometry, surrogate, and RL env wiring."""

from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

import geometry
import main
from surrogate_model import AirfoilEfficiencyMLP


def test_ag35_load_and_standardized_y100() -> None:
    x, y = geometry.load_ag35_baseline()
    assert x.shape == y.shape
    y100 = geometry.standardized_y_input(x, y, n=100)
    assert y100.shape == (100,)
    assert np.isfinite(y100).all()
    x100, y100b = geometry.standardized_xy(x, y, n=100)
    assert x100.shape == (100,) and y100b.shape == (100,)
    assert np.allclose(y100, y100b)


def test_control_handles_from_ag35_spline_finite() -> None:
    x, y = geometry.load_ag35_baseline()
    y_cp = geometry.control_y_from_selig_airfoil(x, y, n_cp=10)
    assert y_cp.shape == (10,)
    xs, ys = geometry.airfoil_from_control_points(y_cp, n_surface=64)
    assert xs.shape == ys.shape
    assert np.isfinite(xs).all() and np.isfinite(ys).all()


def test_mock_cl_cd_finite() -> None:
    import aerodynamics

    y = np.zeros(100, dtype=np.float64)
    cl, cd = aerodynamics.mock_cl_cd_from_y100(y)
    assert np.isfinite(cl) and np.isfinite(cd) and cd > 0


def test_flight_regime_resolve() -> None:
    import aerodynamics as ad

    re, ma, _ = ad.resolve_re_mach("low_altitude", None, None)
    assert re == 1.2e6 and ma == 0.05
    re2, ma2, _ = ad.resolve_re_mach("low_altitude", 9e5, None)
    assert re2 == 9e5 and ma2 == 0.05
    re3, ma3, _ = ad.resolve_re_mach("default", None, 0.02)
    assert re3 == 500_000.0 and ma3 == 0.02


def test_label_data_mock_and_train_surrogate(tmp_path: Path) -> None:
    data_dir = Path(geometry.__file__).resolve().parent / "data"
    npz = tmp_path / "lab.npz"
    ckpt = tmp_path / "surrogate.pt"
    main.cmd_label_data(
        Namespace(
            data_dir=str(data_dir),
            max_files=1,
            label_source="mock",
            regime="default",
            re=500_000.0,
            mach=None,
            alpha=5.0,
            timeout=45.0,
            xfoil=None,
            out=str(npz),
        )
    )
    blob = np.load(npz, allow_pickle=True)
    assert blob["y100"].shape[0] == 1 and blob["cl_cd"].shape == (1, 2)

    main.cmd_train_surrogate(
        Namespace(
            data=str(npz),
            device="cpu",
            epochs=2,
            batch=4,
            lr=1e-3,
            cd_weight=80.0,
            val_frac=0.0,
            seed=0,
            out=str(ckpt),
        )
    )
    assert ckpt.is_file()


def test_drone_wing_env_step() -> None:
    m = AirfoilEfficiencyMLP()
    m.eval()
    env = main.DroneWingDesignEnv(m, device="cpu", reward_source="mock")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (10,)
    obs2, reward, term, trunc, info = env.step(np.zeros(10, dtype=np.float32))
    assert obs2.shape == (10,)
    assert "CL" in info and "CD" in info
    assert np.isfinite(reward)


def test_finalize_closed_te_snap() -> None:
    x = np.array([1.0, 0.5, 0.0, 0.5, 1.0 + 3e-5])
    y = np.array([0.0, 0.1, 0.0, -0.1, 0.0 - 2e-5])
    xc, yc = geometry.finalize_closed_airfoil_xy(x, y)
    assert xc[0] == xc[-1] and yc[0] == yc[-1]
    assert len(xc) == len(x)


def test_finalize_closed_te_append() -> None:
    x = np.array([1.0, 0.0, 1.0])
    y = np.array([0.01, 0.0, -0.01])
    xc, yc = geometry.finalize_closed_airfoil_xy(x, y)
    assert xc[0] == xc[-1] and yc[0] == yc[-1]
    assert len(xc) == len(x) + 1


def test_surrogate_forward_shape() -> None:
    m = AirfoilEfficiencyMLP()
    x = torch.randn(4, 100)
    y = m(x)
    assert y.shape == (4, 2)


def test_xfoil_optional() -> None:
    import aerodynamics

    try:
        aerodynamics.resolve_xfoil_executable(None)
    except FileNotFoundError:
        pytest.skip("XFOIL not on PATH and no bundled tools/xfoil/xfoil.exe")

    x, y = geometry.load_ag35_baseline()
    poly = geometry.reorder_to_te_top_le_bottom_te(x, y)
    cl, cd, _ = aerodynamics.run_xfoil_single_point(
        poly.x, poly.y, airfoil_name="ag35", timeout_sec=45.0
    )
    assert np.isfinite(cl) and np.isfinite(cd)
