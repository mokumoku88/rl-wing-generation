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
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np

import geometry

XFOIL_TIMEOUT_SEC = 5.0


@dataclass(frozen=True)
class FlightRegimeParams:
    """Section conditions for XFOIL / surrogate labels (match to your chord and speed)."""

    reynolds: float
    mach: float
    note: str


# ``low_altitude``: denser air near the ground vs ISA cruise altitude → higher Re for the
# same chord and true airspeed; low subsonic Mach. Numbers are a reasonable starting point
# for small UAS / model-scale sections—always set ``--re`` / ``--mach`` from your actual
# chord, speed, and altitude when you have them.
FLIGHT_REGIMES: dict[str, FlightRegimeParams] = {
    "default": FlightRegimeParams(
        reynolds=500_000.0,
        mach=0.0,
        note="Legacy reference (often used in UIUC-style examples).",
    ),
    "low_altitude": FlightRegimeParams(
        reynolds=1.2e6,
        mach=0.05,
        note="Low-altitude / sea-level density bias; override --re from ρ V c / μ.",
    ),
}


def flight_regime_params(regime: str) -> FlightRegimeParams:
    key = regime.strip().lower().replace("-", "_")
    try:
        return FLIGHT_REGIMES[key]
    except KeyError as e:
        choices = ", ".join(sorted(FLIGHT_REGIMES))
        raise ValueError(f"Unknown flight regime {regime!r}; use one of: {choices}") from e


def resolve_re_mach(
    regime: str,
    reynolds: float | None,
    mach: float | None,
) -> tuple[float, float, FlightRegimeParams]:
    """Apply ``--re`` / ``--mach`` overrides on top of a named regime."""
    rp = flight_regime_params(regime)
    re = float(rp.reynolds if reynolds is None else reynolds)
    ma = float(rp.mach if mach is None else mach)
    return re, ma, rp

_PROJECT_DIR = Path(__file__).resolve().parent
_BUNDLED_XFOIL = _PROJECT_DIR / "tools" / "xfoil"

_RE_CL = re.compile(r"CL\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", re.IGNORECASE)
_RE_CD = re.compile(r"CD\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", re.IGNORECASE)
# Viscous polar line: CD = ... => CDf = ... CDp = ...
_RE_CD_DECOMP = re.compile(
    r"CD\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*=>\s*"
    r"CDf\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+"
    r"CDp\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
    re.IGNORECASE,
)


def default_xfoil_executable() -> str:
    if p := os.environ.get("XFOIL_PATH"):
        return p
    name = "xfoil.exe" if os.name == "nt" else "xfoil"
    bundled = _BUNDLED_XFOIL / name
    if bundled.is_file():
        return str(bundled)
    return name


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
    mach: float = 0.0,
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
            f"MACH {mach:g}\n"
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

    # Use last polar lines so we pick the final iteration, not early echoes.
    m_cl = None
    m_cd_plain = None
    m_cd_decomp = None
    for line in out.splitlines():
        if _RE_CL.search(line):
            m_cl = _RE_CL.search(line)
        if _RE_CD_DECOMP.search(line):
            m_cd_decomp = _RE_CD_DECOMP.search(line)
        elif _RE_CD.search(line) and "=>" not in line:
            m_cd_plain = _RE_CD.search(line)
    if m_cl is None:
        raise RuntimeError(
            "Could not parse CL from XFOIL output. "
            "Ensure XFOIL is installed and the airfoil is valid.\n" + out[-3000:]
        )
    cl = float(m_cl.group(1))
    if m_cd_decomp is not None:
        cdf = float(m_cd_decomp.group(2))
        cdp = float(m_cd_decomp.group(3))
        # XFOIL can print near-zero total CD when CDp is strongly negative (e.g. poor
        # convergence). CDf + max(CDp, 0) is a stable effective profile drag for ranking.
        cd = cdf + max(cdp, 0.0)
    elif m_cd_plain is not None:
        cd = float(m_cd_plain.group(1))
    else:
        raise RuntimeError(
            "Could not parse CD from XFOIL output. "
            "Ensure XFOIL is installed and the airfoil is valid.\n" + out[-3000:]
        )
    return cl, cd, out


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
