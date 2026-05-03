"""
XFOIL automation for final airfoil validation.

Coordinate files use the Selig *.dat convention documented at:
https://m-selig.ae.illinois.edu/ads/coord_database.html
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Tuple

import numpy as np

import geometry

XFOIL_TIMEOUT_SEC = 5.0

_RE_CL = re.compile(r"CL\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", re.IGNORECASE)
_RE_CD = re.compile(r"CD\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", re.IGNORECASE)


def default_xfoil_executable() -> str:
    return os.environ.get("XFOIL_PATH", "xfoil.exe" if os.name == "nt" else "xfoil")


def resolve_xfoil_executable(xfoil_exe: str | None) -> str:
    exe = xfoil_exe or default_xfoil_executable()
    p = Path(exe)
    if p.is_file():
        return str(p)
    found = shutil.which(exe)
    if found:
        return found
    raise FileNotFoundError(
        f"XFOIL executable not found: {exe!r}. Install XFOIL or set XFOIL_PATH."
    )


def run_xfoil_single_point(
    x: np.ndarray,
    y: np.ndarray,
    airfoil_name: str = "airfoil",
    reynolds: float = 500_000.0,
    alpha_deg: float = 5.0,
    xfoil_exe: str | None = None,
    timeout_sec: float = XFOIL_TIMEOUT_SEC,
) -> Tuple[float, float, str]:
    """
    Run XFOIL at one angle of attack; return (CL, CD, combined stdout/stderr).

    **Closed contour:** XFOIL expects a Selig-style coordinate file whose first and
    last points are the **same** trailing-edge point. This function runs
    ``geometry.finalize_closed_airfoil_xy`` on the arrays before writing the temp
    ``.dat`` file.

    Raises FileNotFoundError, subprocess.TimeoutExpired, or RuntimeError.
    """
    xfoil_bin = resolve_xfoil_executable(xfoil_exe)
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError("x and y must match")
    x, y = geometry.finalize_closed_airfoil_xy(x, y)

    lines = [airfoil_name.strip() or "airfoil"]
    for xi, yi in zip(x, y):
        lines.append(f"{xi:12.6f}{yi:12.6f}")
    body = "\n".join(lines) + "\n"

    with tempfile.TemporaryDirectory(prefix="xfoil_") as tmp:
        tmp_path = Path(tmp)
        dat = tmp_path / "foil.dat"
        dat.write_text(body, newline="\n")
        dat_path = dat.as_posix()
        script = (
            f"LOAD {dat_path}\n"
            "PANE\n"
            "OPER\n"
            f"VISC {reynolds:g}\n"
            "MACH 0.0\n"
            "ITER 150\n"
            f"ALFA {alpha_deg:g}\n"
            "\n"
            "QUIT\n"
        )
        proc = subprocess.run(
            [xfoil_bin],
            input=script,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            cwd=tmp,
            check=False,
        )

    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0 and not _RE_CL.search(out):
        raise RuntimeError(
            f"XFOIL exited with code {proc.returncode} and no CL parsed. Output tail:\n{out[-2000:]}"
        )

    m_cl = None
    m_cd = None
    for line in out.splitlines():
        if m_cl is None:
            m_cl = _RE_CL.search(line)
        if m_cd is None:
            m_cd = _RE_CD.search(line)
        if m_cl is not None and m_cd is not None:
            break
    if m_cl is None or m_cd is None:
        raise RuntimeError(
            "Could not parse CL/CD from XFOIL output. "
            "Ensure XFOIL is installed and the airfoil is valid.\n" + out[-3000:]
        )
    return float(m_cl.group(1)), float(m_cd.group(1)), out


def mock_cl_cd_from_y100(y100: np.ndarray) -> Tuple[float, float]:
    """
    **Development-only** lift/drag when XFOIL is unavailable.

    Maps the 100 standardized ``y`` samples (50 upper TE→LE, 50 lower LE→TE) to
    smooth, finite ``(CL, CD)`` so geometry → RL → optimization can run end-to-end.
    **Not physical**—replace with XFOIL (or tunnel) labels for real work.

    Uses rough camber/thickness proxies by pairing upper/lower indices (acceptable
    only as a toy signal for coding the pipeline).
    """
    y = np.asarray(y100, dtype=np.float64).ravel()
    if y.size != 100:
        raise ValueError(f"mock_cl_cd_from_y100 expects 100 values, got {y.size}")
    yu, yl = y[:50], y[50:]
    yl_pair = yl[::-1]
    cam = float(np.mean(0.5 * (yu + yl_pair)))
    thick = float(np.mean(np.abs(yu - yl_pair)))
    d2 = np.diff(y, n=2)
    curv_pen = float(np.mean(d2 * d2)) if d2.size else 0.0

    cl = 0.35 + 2.2 * np.tanh(4.0 * cam) - 0.12 * thick - 0.0008 * curv_pen
    cd = 0.012 + 0.45 * (thick**2) + 0.00003 * float(np.var(y)) + 1.5e-5 * curv_pen
    cd = max(cd, 5e-5)
    return float(cl), float(cd)
