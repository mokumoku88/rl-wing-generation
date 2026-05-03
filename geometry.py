"""
Airfoil geometry: UIUC Selig *.dat parsing, wrap order, cosine clustering at the
leading edge, cubic-spline control curves, and resampling to 100 points.

Coordinate order and file format follow the UIUC Airfoil Coordinates Database:
https://m-selig.ae.illinois.edu/ads/coord_database.html

Per that source: points start at the upper-surface trailing edge, wrap counter-
clockwise around the leading edge to the lower-surface trailing edge. Lines
beginning with # are comments and may appear anywhere in the file.
Individual files are served from the coord directory, e.g.:
https://m-selig.ae.illinois.edu/ads/coord/ag35.dat
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
from urllib.request import Request, urlopen

import numpy as np
from scipy.interpolate import CubicSpline


SELIG_COORD_DATABASE_PAGE = "https://m-selig.ae.illinois.edu/ads/coord_database.html"
SELIG_COORD_FILE_TEMPLATE = "https://m-selig.ae.illinois.edu/ads/coord/{basename}"

ORDER_TE_TOP_LE_BOTTOM_TE = "te_top_le_bottom_te"


@dataclass
class AirfoilPolyline:
    """Polyline in TE -> upper -> LE -> lower -> TE order."""

    x: np.ndarray
    y: np.ndarray

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=np.float64).ravel()
        self.y = np.asarray(self.y, dtype=np.float64).ravel()
        if self.x.shape != self.y.shape:
            raise ValueError("x and y must have the same shape")


def selig_dat_url(basename: str) -> str:
    """HTTPS URL for a Selig-format .dat file in the UIUC `coord` folder."""
    b = basename.strip()
    if not b.lower().endswith(".dat"):
        b = f"{b}.dat"
    return SELIG_COORD_FILE_TEMPLATE.format(basename=b)


def fetch_selig_dat(
    basename: str,
    dest_dir: Path | None = None,
    *,
    skip_existing: bool = False,
    timeout_sec: float = 60.0,
) -> Path:
    """
    Download an airfoil coordinate file from the UIUC site into `data/`.

    Example: ``fetch_selig_dat("ag35")`` -> ``data/ag35.dat``

    If ``skip_existing`` is True and the file already exists, returns without
    downloading again.
    """
    dest_dir = dest_dir or Path(__file__).resolve().parent / "data"
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = basename.strip()
    if not name.lower().endswith(".dat"):
        name = f"{name}.dat"
    out = dest_dir / name.lower()
    if skip_existing and out.is_file():
        return out
    url = selig_dat_url(name)
    req = Request(
        url,
        headers={
            "User-Agent": "rl-wing-geometry/1.0 (educational; UIUC Selig coord per https://m-selig.ae.illinois.edu/ads/coord_database.html)"
        },
    )
    with urlopen(req, timeout=timeout_sec) as resp:
        out.write_bytes(resp.read())
    return out


def selig_dat_path(basename: str) -> Path:
    """Resolved path to ``data/<name>.dat`` (lowercase filename on disk)."""
    name = basename.strip()
    if not name.lower().endswith(".dat"):
        name = f"{name}.dat"
    p = Path(__file__).resolve().parent / "data" / name.lower()
    if not p.is_file():
        raise FileNotFoundError(
            f"Missing airfoil file: {p}\n"
            f"Index and format: {SELIG_COORD_DATABASE_PAGE}\n"
            f"Fetch with: geometry.fetch_selig_dat({basename!r})"
        )
    return p


def _read_uiuc_selig_lines(path: Path | str) -> Tuple[str, np.ndarray, np.ndarray]:
    """
    Read Selig *.dat: first line is usually the airfoil name; following lines are
    x y pairs. Per UIUC database spec, skip any line that begins with #.
    """
    path = Path(path)
    raw = path.read_text().strip().splitlines()
    if len(raw) < 3:
        raise ValueError(f"Airfoil file too short: {path}")

    name = "airfoil"
    xs: list[float] = []
    ys: list[float] = []
    seen_coord = False
    for line in raw:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", " ").split()
        if len(parts) < 2:
            if not seen_coord:
                name = line
            continue
        try:
            xs.append(float(parts[0]))
            ys.append(float(parts[1]))
        except ValueError:
            if not seen_coord:
                name = line
            continue
        seen_coord = True
    if len(xs) < 4:
        raise ValueError(f"Not enough coordinate pairs in {path}")
    return name, np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64)


def read_selig_dat_file(path: Path | str) -> Tuple[str, np.ndarray, np.ndarray]:
    """Public alias for reading a Selig-format coordinate file."""
    return _read_uiuc_selig_lines(path)


def _strictly_increasing_chordwise(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Drop points that would make chordwise ``x`` non-increasing (needed for
    ``CubicSpline``). Selig files sometimes repeat or micro-reverse x at the TE.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return x, y
    keep = [0]
    for i in range(1, len(x)):
        if x[i] > x[keep[-1]] + 1e-9:
            keep.append(i)
    keep = np.array(keep, dtype=int)
    return x[keep], y[keep]


def _split_upper_lower(
    x: np.ndarray, y: np.ndarray
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """
    Split Selig-ordered coordinates (upper TE->LE, then lower LE->TE) into upper
    and lower polylines oriented from TE toward LE on the upper surface and
    LE->TE on the lower surface.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    i_le = int(np.argmin(x))
    x_u, y_u = x[: i_le + 1], y[: i_le + 1]
    x_l, y_l = x[i_le:], y[i_le:]
    if x_u[0] < x_u[-1]:
        x_u, y_u = x_u[::-1], y_u[::-1]
    if x_l[0] > x_l[-1]:
        x_l, y_l = x_l[::-1], y_l[::-1]
    x_l, y_l = _strictly_increasing_chordwise(x_l, y_l)
    return (x_u, y_u), (x_l, y_l)


def finalize_closed_airfoil_xy(
    x: np.ndarray, y: np.ndarray, atol: float = 1e-4
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Enforce a **closed** airfoil polyline for XFOIL / Selig: the last vertex must be
    the **same** trailing edge as the first (upper TE → … → lower TE → same point).

    If the endpoints already agree within ``atol``, the last point is **snapped** to
    the first (bit-identical floats). Otherwise the first point is **appended** at
    the end. This is separate from how ``CubicSpline`` is built: splines here are
    **not** periodic around the loop; closure is applied to the **output** ``(x,y)``
    ring before writing a ``.dat`` file.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if len(x) < 2:
        return x, y
    if np.allclose(x[0], x[-1], atol=atol) and np.allclose(y[0], y[-1], atol=atol):
        x2 = x.copy()
        y2 = y.copy()
        x2[-1] = x2[0]
        y2[-1] = y2[0]
        return x2, y2
    return np.concatenate([x, x[:1]]), np.concatenate([y, y[:1]])


def reorder_to_te_top_le_bottom_te(x: np.ndarray, y: np.ndarray) -> AirfoilPolyline:
    """
    Enforce wrap: Trailing Edge -> Top -> Leading Edge -> Bottom -> Trailing Edge.
    The returned polyline is **closed** (``finalize_closed_airfoil_xy``).
    """
    (xu, yu), (xl, yl) = _split_upper_lower(x, y)
    x_full = np.concatenate([xu, xl[1:]])
    y_full = np.concatenate([yu, yl[1:]])
    x_full, y_full = finalize_closed_airfoil_xy(x_full, y_full)
    return AirfoilPolyline(x_full, y_full)


def cosine_chord_positions(n: int) -> np.ndarray:
    """n samples in (0, 1) biased toward 0 (leading edge) in chord fraction."""
    if n < 1:
        raise ValueError("n must be >= 1")
    k = np.arange(n, dtype=np.float64)
    return 0.5 * (1.0 - np.cos(np.pi * (k + 0.5) / n))


def resample_polyline_cosine_le(
    poly: AirfoilPolyline, n_total: int = 100
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exactly ``n_total`` points with cosine chordwise clustering toward the LE:
    ``n_total/2`` on the upper surface (x: TE->LE), then ``n_total/2`` on the lower
    (x: LE->TE), using ``CubicSpline`` for y(x) on each surface.

    The 50+50 chain is **not** forced to repeat the first point at the end: it is a
    sampling grid for the surrogate (upper TE through lower TE). For **XFOIL**,
    always pass a full closed ring from ``reorder_to_te_top_le_bottom_te`` /
    ``finalize_closed_airfoil_xy``, not this resample alone.
    """
    if n_total < 4 or n_total % 2 != 0:
        raise ValueError("n_total must be even and >= 4 (e.g. 100)")

    (xu, yu), (xl, yl) = _split_upper_lower(poly.x, poly.y)
    n_half = n_total // 2

    j = np.linspace(0.0, 1.0, n_half)
    t_up = 0.5 * np.pi * j
    x_up = (np.cos(t_up) ** 2).clip(0.0, 1.0)
    x_up[0] = max(x_up[0], xu[0])
    x_up[-1] = min(x_up[-1], xu[-1])

    xu_s = xu[::-1]
    yu_s = yu[::-1]
    cs_u = CubicSpline(xu_s, yu_s, bc_type="natural")
    y_up = cs_u(x_up)

    t_lo = 0.5 * np.pi * j
    x_lo = (np.sin(t_lo) ** 2).clip(0.0, 1.0)
    x_lo[0] = max(x_lo[0], xl[0])
    x_lo[-1] = min(x_lo[-1], xl[-1])

    cs_l = CubicSpline(xl, yl, bc_type="natural")
    y_lo = cs_l(x_lo)

    x_out = np.concatenate([x_up, x_lo])
    y_out = np.concatenate([y_up, y_lo])
    return x_out, y_out


def standardized_xy(x_ref: np.ndarray, y_ref: np.ndarray, n: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """
    Raw Selig-order ``x_ref, y_ref`` -> ``(x, y)`` each of length ``n`` at cosine
    chordwise stations (50 upper TE→LE, 50 lower LE→TE). Same sampling as
    ``standardized_y_input``; use this when you need coordinates for plotting.
    """
    poly = reorder_to_te_top_le_bottom_te(x_ref, y_ref)
    x_s, y_s = resample_polyline_cosine_le(poly, n_total=n)
    return x_s.astype(np.float64), y_s.astype(np.float64)


def standardized_y_input(x_ref: np.ndarray, y_ref: np.ndarray, n: int = 100) -> np.ndarray:
    """Raw Selig-order x,y -> n Y-values at cosine-spaced chord stations."""
    _, y_s = standardized_xy(x_ref, y_ref, n=n)
    return y_s.astype(np.float64)


def default_control_point_fractions(n_cp: int = 10) -> np.ndarray:
    """Chordwise fractions for n_cp handles (legacy helper)."""
    return cosine_chord_positions(n_cp)


def control_y_from_selig_airfoil(x: np.ndarray, y: np.ndarray, n_cp: int = 10) -> np.ndarray:
    """
    Sample Y at the default control-point chord locations for RL initialization
    (e.g. AG35 baseline). ``n_cp`` must be even: half upper, half lower.
    """
    if n_cp % 2 != 0:
        raise ValueError("n_cp must be even")
    poly = reorder_to_te_top_le_bottom_te(x, y)
    (xu, yu), (xl, yl) = _split_upper_lower(poly.x, poly.y)
    n_half = n_cp // 2
    j = np.linspace(0.0, 1.0, n_half)
    t_up = 0.5 * np.pi * j
    x_tgt_up = (np.cos(t_up) ** 2).clip(0.0, 1.0)
    t_lo = 0.5 * np.pi * j
    x_tgt_lo = (np.sin(t_lo) ** 2).clip(0.0, 1.0)

    cs_u = CubicSpline(xu[::-1], yu[::-1], bc_type="natural")
    x_up_eval = np.clip(x_tgt_up, cs_u.x.min(), cs_u.x.max())
    y_up = cs_u(x_up_eval)

    x_lo_eval = np.clip(x_tgt_lo, xl.min(), xl.max())
    cs_l = CubicSpline(xl, yl, bc_type="natural")
    y_lo = cs_l(x_lo_eval)
    return np.concatenate([y_up, y_lo])


def airfoil_from_control_points(
    y_controls: np.ndarray,
    x_controls: np.ndarray | None = None,
    n_surface: int = 80,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Ten handles: first half upper (TE->LE), second half lower (LE->TE).
    Each surface is a parametric cubic spline in t in [0,1] through (x,y) control
    vertices; default x matches cosine chordwise clustering toward the LE.
    """
    y_controls = np.asarray(y_controls, dtype=np.float64).ravel()
    n = y_controls.size
    if n % 2 != 0:
        raise ValueError("y_controls must have even length (half upper, half lower)")
    n_half = n // 2
    if x_controls is None:
        j = np.linspace(0.0, 1.0, n_half)
        t = 0.5 * np.pi * j
        x_up = (np.cos(t) ** 2).clip(0, 1)
        x_lo = (np.sin(t) ** 2).clip(0, 1)
    else:
        x_controls = np.asarray(x_controls, dtype=np.float64).ravel()
        if x_controls.size != n:
            raise ValueError("x_controls must match y_controls length")
        x_up = x_controls[:n_half]
        x_lo = x_controls[n_half:]

    y_up = y_controls[:n_half]
    y_lo = y_controls[n_half:]

    tau_u = np.linspace(0, 1, n_half)
    cs_u = CubicSpline(tau_u, np.column_stack([x_up, y_up]), axis=0, bc_type="natural")
    tau_f = np.linspace(0, 1, n_surface)
    xy_u = cs_u(tau_f)
    xu, yu = xy_u[:, 0], xy_u[:, 1]

    tau_l = np.linspace(0, 1, n_half)
    cs_l = CubicSpline(tau_l, np.column_stack([x_lo, y_lo]), axis=0, bc_type="natural")
    xy_l = cs_l(tau_f)
    xl, yl = xy_l[:, 0], xy_l[:, 1]

    x_full = np.concatenate([xu, xl[1:]])
    y_full = np.concatenate([yu, yl[1:]])
    x_full, y_full = finalize_closed_airfoil_xy(x_full, y_full, atol=1e-3)
    return x_full, y_full


def ag35_baseline_path() -> Path:
    return selig_dat_path("ag35")


def load_ag35_baseline() -> Tuple[np.ndarray, np.ndarray]:
    """AG35 Drela airfoil from the UIUC database (``data/ag35.dat``)."""
    p = ag35_baseline_path()
    _, x, y = read_selig_dat_file(p)
    poly = reorder_to_te_top_le_bottom_te(x, y)
    return poly.x, poly.y
