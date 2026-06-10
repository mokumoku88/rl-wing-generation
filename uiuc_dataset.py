"""
Bulk helpers for the UIUC Selig coordinate database
(https://m-selig.ae.illinois.edu/ads/coord_database.html): parse the A–Z listing,
download many ``.dat`` files into ``data/``, and optionally stack standardized
``y100`` vectors for surrogate training (labels still need XFOIL or mock).
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import List, Sequence
from urllib.error import URLError
from urllib.request import urlopen

import geometry
import numpy as np

# Lines in the database page list entries like: ag35.dat \\ Drela AG35 ...
_DAT_TOKEN = re.compile(r"\b([A-Za-z0-9][A-Za-z0-9._-]*\.dat)\b")


def load_coord_database_html(source: str | Path, *, timeout: float = 90.0) -> str:
    """
    Load the coord database page text from a local path or ``https://`` URL.
    """
    s = str(source).strip()
    if s.startswith("http://") or s.startswith("https://"):
        with urlopen(s, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    return Path(source).read_text(encoding="utf-8", errors="replace")


def extract_dat_filenames(html_text: str) -> List[str]:
    """
    Extract unique ``*.dat`` basenames mentioned in the database HTML/markdown.
    Preserves first-seen order; names are lowercased on disk by ``fetch_selig_dat``.
    """
    seen: set[str] = set()
    out: List[str] = []
    for m in _DAT_TOKEN.finditer(html_text):
        name = m.group(1).strip()
        if not name.lower().endswith(".dat"):
            continue
        low = name.lower()
        if low in seen:
            continue
        seen.add(low)
        out.append(name)
    return out


def fetch_uiuc_coord_files(
    basenames: Sequence[str],
    *,
    dest_dir: Path | None = None,
    delay_sec: float = 0.12,
    skip_existing: bool = True,
    max_files: int | None = None,
) -> dict[str, int | list[str]]:
    """
    Download Selig ``.dat`` files from the UIUC ``coord`` folder into ``dest_dir``.

    Uses ``geometry.fetch_selig_dat`` (same URLs as the live database). Small
    ``delay_sec`` between requests avoids hammering the server.

    Returns ``{"ok": n, "skipped": n, "failed": [...]}``.
    """
    dest_dir = dest_dir or Path(__file__).resolve().parent / "data"
    dest_dir.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    ok = 0
    skipped = 0
    names = list(basenames)
    if max_files is not None:
        names = names[: int(max_files)]
    for i, base in enumerate(names):
        stem = base.strip()
        if stem.lower().endswith(".dat"):
            stem = stem[:-4]
        path = dest_dir / f"{stem.lower()}.dat"
        existed_before = path.is_file()
        try:
            geometry.fetch_selig_dat(
                stem, dest_dir=dest_dir, skip_existing=skip_existing, timeout_sec=60.0
            )
            if skip_existing and existed_before:
                skipped += 1
            else:
                ok += 1
        except (URLError, OSError, ValueError) as e:
            failed.append(f"{stem}: {e}")
        if i + 1 < len(names) and delay_sec > 0:
            time.sleep(delay_sec)
    return {"ok": ok, "skipped": skipped, "failed": failed}


def build_y100_array_from_data_dir(
    data_dir: Path | None = None,
    *,
    pattern: str = "*.dat",
    n: int = 100,
) -> tuple[np.ndarray, list[str]]:
    """
    Read every ``*.dat`` under ``data_dir``, convert to ``standardized_y_input``,
    and return ``(Y, names)`` with ``Y.shape == (N, n)``. Files that fail to parse
    are skipped (best-effort for messy third-party coords).
    """
    data_dir = data_dir or Path(__file__).resolve().parent / "data"
    paths = sorted(data_dir.glob(pattern))
    rows: list[np.ndarray] = []
    names: list[str] = []
    for p in paths:
        try:
            label, x, y = geometry.read_selig_dat_file(p)
            y100 = geometry.standardized_y_input(x, y, n=n)
            if y100.shape != (n,) or not np.isfinite(y100).all():
                continue
            rows.append(y100.astype(np.float32))
            names.append(label.strip() or p.stem)
        except Exception:
            continue
    if not rows:
        return np.zeros((0, n), dtype=np.float32), []
    return np.stack(rows, axis=0), names


def save_y100_npz(
    out_path: str | Path,
    y: np.ndarray,
    names: Sequence[str],
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, y100=y, names=np.array(names, dtype=object))


def save_labeled_y100_npz(
    out_path: str | Path,
    y: np.ndarray,
    names: Sequence[str],
    cl_cd: np.ndarray,
    *,
    flight_regime: str | None = None,
    reynolds: float | None = None,
    mach: float | None = None,
) -> None:
    """Write ``y100`` (N,100), ``names`` (N,), and ``cl_cd`` (N,2) as [CL, CD].

    Optional scalars ``flight_regime``, ``reynolds``, ``mach`` document the XFOIL
    section conditions used for labels (when ``label-source xfoil``).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cc = np.asarray(cl_cd, dtype=np.float64)
    if cc.ndim != 2 or cc.shape[1] != 2:
        raise ValueError("cl_cd must have shape (N, 2)")
    payload: dict[str, np.ndarray] = {
        "y100": np.asarray(y, dtype=np.float32),
        "names": np.array(list(names), dtype=object),
        "cl_cd": cc,
    }
    if flight_regime is not None:
        payload["flight_regime"] = np.array(flight_regime, dtype=object)
    if reynolds is not None:
        payload["reynolds"] = np.array(float(reynolds), dtype=np.float64)
    if mach is not None:
        payload["mach"] = np.array(float(mach), dtype=np.float64)
    np.savez_compressed(out_path, **payload)
