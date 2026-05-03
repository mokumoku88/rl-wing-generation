"""Smoke tests for geometry, surrogate, and RL env wiring."""

import numpy as np
import pytest
import torch

import geometry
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


def test_drone_wing_env_step() -> None:
    from main import DroneWingDesignEnv

    m = AirfoilEfficiencyMLP()
    m.eval()
    env = DroneWingDesignEnv(m, device="cpu", reward_source="mock")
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
    import shutil

    if shutil.which("xfoil") is None and shutil.which("xfoil.exe") is None:
        pytest.skip("XFOIL not on PATH")

    import aerodynamics

    x, y = geometry.load_ag35_baseline()
    poly = geometry.reorder_to_te_top_le_bottom_te(x, y)
    cl, cd, _ = aerodynamics.run_xfoil_single_point(
        poly.x, poly.y, airfoil_name="ag35", timeout_sec=5.0
    )
    assert np.isfinite(cl) and np.isfinite(cd)
