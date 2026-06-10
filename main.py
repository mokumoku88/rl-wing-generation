"""
Drone wing optimization entry: RL design env, visualization, optional XFOIL check.

Airfoil coordinates follow the UIUC Selig standard described at:
https://m-selig.ae.illinois.edu/ads/coord_database.html
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import torch
from gymnasium import Env, spaces

import aerodynamics
import geometry
from surrogate_model import AirfoilEfficiencyMLP, load_checkpoint, save_checkpoint


def _effective_flight_regime(regime_cli: str | None) -> str:
    raw = regime_cli or os.environ.get("WING_FLIGHT_REGIME") or "low_altitude"
    return raw.strip().lower().replace("-", "_")


def plot_geometry_standardizer(
    x_poly: np.ndarray,
    y_poly: np.ndarray,
    x_std100: np.ndarray,
    y_std100: np.ndarray,
    x_control_spline: np.ndarray | None = None,
    y_control_spline: np.ndarray | None = None,
    title: str | None = None,
    save_path: str | None = None,
) -> None:
    """
    Visual explainer for ``geometry``: original polyline vs 100 cosine‑LE samples
    (``CubicSpline`` resample), optionally vs the 10‑handle design spline.
    """
    _, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(
        x_poly,
        y_poly,
        "ko",
        markersize=3.5,
        markeredgewidth=0.6,
        label="Input polyline (Selig file, reordered TE→top→LE→bottom→TE)",
    )
    ax.plot(
        x_std100,
        y_std100,
        "g-",
        linewidth=1.0,
        alpha=0.45,
        label="Path through 100 cosine‑LE stations",
    )
    ax.plot(
        x_std100,
        y_std100,
        "g^",
        markersize=5.5,
        alpha=0.9,
        label="100 standardized points (surrogate input sampling)",
    )
    if x_control_spline is not None and y_control_spline is not None:
        ax.plot(
            x_control_spline,
            y_control_spline,
            "r-",
            linewidth=1.6,
            alpha=0.95,
            label="10 control handles → cubic splines (RL designer)",
        )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x/c")
    ax.set_ylabel("y/c")
    ax.set_title(
        title
        or "Geometry: original coordinates vs code-generated samples"
    )
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_airfoil_overlay(
    x_orig: np.ndarray,
    y_orig: np.ndarray,
    x_spline: np.ndarray,
    y_spline: np.ndarray,
    title: str = "Original vs spline-generated airfoil",
    save_path: str | None = None,
) -> None:
    """Legacy overlay: raw polyline vs one spline curve (used by older scripts)."""
    plot_geometry_standardizer(
        x_orig,
        y_orig,
        *geometry.standardized_xy(x_orig, y_orig, n=100),
        x_control_spline=x_spline,
        y_control_spline=y_spline,
        title=title,
        save_path=save_path,
    )


RewardSource = Literal["mock", "surrogate"]


class DroneWingDesignEnv(Env):
    """
    RL environment: the agent adjusts 10 Y-handles (5 upper TE→LE, 5 lower LE→TE).

    A cubic spline produces a closed contour; ``geometry.standardized_y_input``
    yields 100 Y values. Reward uses either:

    - **mock** — ``aerodynamics.mock_cl_cd_from_y100`` (no XFOIL; toy physics for dev), or
    - **surrogate** — PyTorch MLP on those 100 Ys (train on XFOIL or mock labels first).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        surrogate: AirfoilEfficiencyMLP,
        initial_y_controls: np.ndarray | None = None,
        y_scale: float = 0.15,
        max_episode_steps: int = 50,
        device: str = "cpu",
        reward_source: RewardSource = "mock",
    ) -> None:
        super().__init__()
        self.reward_source: RewardSource = reward_source
        self.surrogate = surrogate.to(device)
        self.device = torch.device(device)
        self.y_scale = float(y_scale)
        self._max_episode_steps = int(max_episode_steps)
        self._step_count = 0

        if initial_y_controls is None:
            x0, y0 = geometry.load_ag35_baseline()
            initial_y_controls = geometry.control_y_from_selig_airfoil(x0, y0, n_cp=10)
        self._y_center = np.asarray(initial_y_controls, dtype=np.float64).copy()
        self._y = self._y_center.copy()

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(10,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(10,), dtype=np.float32
        )

    def _get_obs(self) -> np.ndarray:
        return ((self._y - self._y_center) / self.y_scale).astype(np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._y = self._y_center.copy()
        self._step_count = 0
        return self._get_obs(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._step_count += 1
        a = np.asarray(action, dtype=np.float64).ravel()
        self._y = self._y + a * (0.05 * self.y_scale)

        x_poly, y_poly = geometry.airfoil_from_control_points(self._y, n_surface=120)
        y100 = geometry.standardized_y_input(x_poly, y_poly, n=100)
        if self.reward_source == "mock":
            cl, cd = aerodynamics.mock_cl_cd_from_y100(y100)
        else:
            with torch.no_grad():
                t = torch.from_numpy(y100.astype(np.float32)).view(1, -1).to(self.device)
                pred = self.surrogate(t).cpu().numpy().ravel()
            cl, cd = float(pred[0]), float(pred[1])
        eff = cl / (cd + 1e-6)
        reward = float(eff)

        terminated = False
        truncated = self._step_count >= self._max_episode_steps
        info = {
            "CL": cl,
            "CD": cd,
            "CL_CD": eff,
            "reward_source": self.reward_source,
        }
        return self._get_obs(), reward, terminated, truncated, info


def cmd_visualize(args: argparse.Namespace) -> None:
    path = geometry.selig_dat_path(args.airfoil)
    name, x, y = geometry.read_selig_dat_file(path)
    poly = geometry.reorder_to_te_top_le_bottom_te(x, y)
    x100, y100 = geometry.standardized_xy(poly.x, poly.y, n=100)
    x_cp_spline: np.ndarray | None = None
    y_cp_spline: np.ndarray | None = None
    if not args.resample_only:
        y_cp = geometry.control_y_from_selig_airfoil(poly.x, poly.y, n_cp=10)
        x_cp_spline, y_cp_spline = geometry.airfoil_from_control_points(
            y_cp, n_surface=160
        )
    plot_geometry_standardizer(
        poly.x,
        poly.y,
        x100,
        y100,
        x_control_spline=x_cp_spline,
        y_control_spline=y_cp_spline,
        title=f"{name.strip()} — geometry: original vs 100-point standardizer"
        + ("" if args.resample_only else " vs RL spline"),
        save_path=args.out,
    )


def cmd_demo_env(args: argparse.Namespace) -> None:
    if args.ckpt:
        model = load_checkpoint(args.ckpt, map_location=args.device)
    else:
        model = AirfoilEfficiencyMLP()
    model = model.to(args.device)
    model.eval()
    rs: RewardSource = "mock" if args.reward == "mock" else "surrogate"
    env = DroneWingDesignEnv(model, device=args.device, reward_source=rs)
    env.reset(seed=args.seed)
    for _ in range(5):
        a = env.action_space.sample()
        _, r, _, _, info = env.step(a)
        print(
            f"[{info['reward_source']}] reward={r:.4f} CL={info['CL']:.4f} "
            f"CD={info['CD']:.6f} CL/CD={info['CL_CD']:.2f}"
        )
    if rs == "surrogate":
        if args.ckpt:
            print(f"(Surrogate mode: loaded checkpoint {args.ckpt!r}.)")
        else:
            print(
                "(Surrogate mode: random weights—use `train-surrogate` or `train-mock`, "
                "or pass --ckpt.)"
            )
    else:
        print("(Mock mode: toy CL/CD from geometry—no XFOIL required.)")


def cmd_train_mock(args: argparse.Namespace) -> None:
    """Fit the surrogate MLP to ``mock_cl_cd_from_y100`` so surrogate RL matches mock signal."""
    import torch.nn.functional as F
    import torch.optim as optim

    xb, yb = geometry.load_ag35_baseline()
    y_ref = geometry.standardized_y_input(xb, yb, n=100)
    model = AirfoilEfficiencyMLP().to(args.device)
    model.train()
    opt = optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        losses = []
        for _ in range(args.steps_per_epoch):
            noise = np.random.randn(args.batch, 100) * args.noise
            y_batch = np.clip(y_ref + noise, -0.35, 0.35).astype(np.float32)
            tgt = np.array(
                [aerodynamics.mock_cl_cd_from_y100(y_batch[i]) for i in range(args.batch)],
                dtype=np.float32,
            )
            x_t = torch.from_numpy(y_batch).to(args.device)
            y_t = torch.from_numpy(tgt).to(args.device)
            pred = model(x_t)
            loss = F.mse_loss(pred, y_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        if (epoch + 1) % max(1, args.epochs // 5) == 0 or epoch == 0:
            print(f"epoch {epoch + 1}/{args.epochs}  mse_loss={np.mean(losses):.6f}")

    save_checkpoint(model, args.out)
    print(f"Saved mock-trained surrogate to {args.out}")


def cmd_build_y100(args: argparse.Namespace) -> None:
    """Stack standardized y100 from all data/*.dat into one .npz (no downloads)."""
    import uiuc_dataset as ud

    data_dir = Path(args.data_dir).resolve() if args.data_dir else None
    y, nms = ud.build_y100_array_from_data_dir(data_dir)
    outp = Path(args.out).resolve()
    ud.save_y100_npz(outp, y, nms)
    print(f"Wrote y100 shape {y.shape} ({len(nms)} airfoils) -> {outp}")


def cmd_label_data(args: argparse.Namespace) -> None:
    """
    For each Selig ``.dat`` under ``--data-dir``, compute ``y100`` (same rule as
    ``build-y100``) and CL/CD with ``--label-source mock`` or ``xfoil`` (one Re, α).
    """
    import uiuc_dataset as ud

    try:
        regime = _effective_flight_regime(getattr(args, "regime", None))
        re_use, mach_use, rp = aerodynamics.resolve_re_mach(regime, args.re, args.mach)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    print(
        f"Flight regime: {regime}  Re={re_use:g}  Mach={mach_use:g}  ({rp.note})"
    )

    data_dir = Path(args.data_dir).resolve() if args.data_dir else Path(__file__).resolve().parent / "data"
    paths = sorted(data_dir.glob("*.dat"))
    if args.max_files is not None:
        paths = paths[: int(args.max_files)]
    ys: list[np.ndarray] = []
    nms: list[str] = []
    labs: list[tuple[float, float]] = []
    failed: list[str] = []

    for p in paths:
        try:
            label, x, y = geometry.read_selig_dat_file(p)
            poly = geometry.reorder_to_te_top_le_bottom_te(x, y)
            y100 = geometry.standardized_y_input(x, y, n=100)
            if y100.shape != (100,) or not np.isfinite(y100).all():
                failed.append(f"{p.name}: bad y100")
                continue
            if args.label_source == "mock":
                cl, cd = aerodynamics.mock_cl_cd_from_y100(y100)
            else:
                cl, cd, _ = aerodynamics.run_xfoil_single_point(
                    poly.x,
                    poly.y,
                    airfoil_name=p.stem,
                    reynolds=re_use,
                    alpha_deg=args.alpha,
                    mach=mach_use,
                    xfoil_exe=args.xfoil,
                    timeout_sec=args.timeout,
                )
            ys.append(y100.astype(np.float32))
            nms.append(label.strip() or p.stem)
            labs.append((float(cl), float(cd)))
        except (FileNotFoundError, subprocess.TimeoutExpired, RuntimeError, OSError, ValueError) as e:
            failed.append(f"{p.name}: {e}")

    if not ys:
        print("No labeled rows; check --data-dir and failures below.")
        for f in failed[:40]:
            print(" ", f)
        return

    y_stack = np.stack(ys, axis=0)
    cl_cd = np.asarray(labs, dtype=np.float64)
    outp = Path(args.out).resolve()
    ud.save_labeled_y100_npz(
        outp,
        y_stack,
        nms,
        cl_cd,
        flight_regime=regime,
        reynolds=re_use,
        mach=mach_use,
    )
    print(f"Labeled {len(nms)} airfoils -> {outp}  ({len(failed)} skipped/failed)")
    for f in failed[:40]:
        print(" ", f)
    if len(failed) > 40:
        print(f"  ... and {len(failed) - 40} more failures")


def cmd_train_surrogate(args: argparse.Namespace) -> None:
    """Supervised MSE training on ``label-data`` output (y100 + cl_cd)."""
    import torch.nn.functional as F
    import torch.optim as optim

    data_path = Path(args.data).resolve()
    blob = np.load(data_path, allow_pickle=True)
    y = np.asarray(blob["y100"], dtype=np.float32)
    tgt = np.asarray(blob["cl_cd"], dtype=np.float32)
    if y.ndim != 2 or y.shape[1] != 100:
        raise SystemExit(f"Expected y100 (N,100), got {y.shape}")
    if tgt.shape != (y.shape[0], 2):
        raise SystemExit(f"Expected cl_cd (N,2), got {tgt.shape}")
    if "flight_regime" in blob.files:
        rg = np.asarray(blob["flight_regime"])
        re_m = float(blob["reynolds"]) if "reynolds" in blob.files else None
        ma_m = float(blob["mach"]) if "mach" in blob.files else None
        rgs = str(rg.item()) if rg.ndim == 0 else str(rg.ravel()[0])
        print(f"Dataset flight regime: {rgs}  Re={re_m}  Mach={ma_m}")
    n = y.shape[0]
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    val_n = int(round(n * float(args.val_frac)))
    if n >= 5 and val_n < 1:
        val_n = 1
    if val_n >= n:
        val_n = max(1, n // 5)
    val_idx = perm[:val_n]
    train_idx = perm[val_n:]
    if train_idx.size == 0:
        train_idx, val_idx = perm, perm[:0]

    x_tr = torch.from_numpy(y[train_idx]).to(args.device)
    t_tr = torch.from_numpy(tgt[train_idx]).to(args.device)
    x_va = torch.from_numpy(y[val_idx]).to(args.device) if val_idx.size else None
    t_va = torch.from_numpy(tgt[val_idx]).to(args.device) if val_idx.size else None

    model = AirfoilEfficiencyMLP().to(args.device)
    model.train()
    opt = optim.Adam(model.parameters(), lr=args.lr)
    w_cd = float(args.cd_weight)

    for epoch in range(int(args.epochs)):
        model.train()
        losses: list[float] = []
        order = rng.permutation(train_idx.size)
        for start in range(0, order.size, int(args.batch)):
            idx = order[start : start + int(args.batch)]
            xb = x_tr[idx]
            tb = t_tr[idx]
            pred = model(xb)
            loss = F.mse_loss(pred[:, 0], tb[:, 0]) + w_cd * F.mse_loss(pred[:, 1], tb[:, 1])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        msg = f"epoch {epoch + 1}/{args.epochs}  train_mse={np.mean(losses):.6f}"
        if x_va is not None and x_va.shape[0] > 0:
            model.eval()
            with torch.no_grad():
                pv = model(x_va)
                vloss = float(
                    (
                        F.mse_loss(pv[:, 0], t_va[:, 0])
                        + w_cd * F.mse_loss(pv[:, 1], t_va[:, 1])
                    ).cpu()
                )
            msg += f"  val_mse={vloss:.6f}"
            model.train()
        if (epoch + 1) % max(1, int(args.epochs) // 5) == 0 or epoch == 0:
            print(msg)

    outp = Path(args.out).resolve()
    save_checkpoint(model, outp)
    print(f"Saved surrogate checkpoint to {outp}")


def cmd_fetch_uiuc(args: argparse.Namespace) -> None:
    """Download many Selig .dat files from the UIUC coord folder; optional y100 .npz."""
    import uiuc_dataset as ud

    text = ud.load_coord_database_html(args.source, timeout=args.timeout)
    names = ud.extract_dat_filenames(text)
    if args.prefix:
        names = [n for n in names if n.lower().startswith(args.prefix.lower())]
    if args.contains:
        sub = args.contains.lower()
        names = [n for n in names if sub in n.lower()]
    data_dir = Path(args.data_dir).resolve() if args.data_dir else None
    n_req = len(names) if args.max is None else min(len(names), int(args.max))
    stats = ud.fetch_uiuc_coord_files(
        names,
        dest_dir=data_dir,
        delay_sec=args.delay,
        skip_existing=not args.no_skip_existing,
        max_files=args.max,
    )
    print(
        f"UIUC fetch: ok={stats['ok']} skipped={stats['skipped']} "
        f"failed={len(stats['failed'])} (attempted up to {n_req} files)"
    )
    for f in stats["failed"][:25]:
        print("  FAIL", f)
    if len(stats["failed"]) > 25:
        print(f"  ... and {len(stats['failed']) - 25} more failures")

    if args.export_y100:
        y, nms = ud.build_y100_array_from_data_dir(data_dir)
        outp = Path(args.export_y100).resolve()
        ud.save_y100_npz(outp, y, nms)
        print(f"Wrote y100 shape {y.shape} ({len(nms)} airfoils) -> {outp}")


def cmd_xfoil(args: argparse.Namespace) -> None:
    path = geometry.selig_dat_path(args.airfoil)
    _, x, y = geometry.read_selig_dat_file(path)
    poly = geometry.reorder_to_te_top_le_bottom_te(x, y)
    try:
        regime = _effective_flight_regime(getattr(args, "regime", None))
        re_use, mach_use, rp = aerodynamics.resolve_re_mach(regime, args.re, args.mach)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    print(
        f"Flight regime: {regime}  Re={re_use:g}  Mach={mach_use:g}  ({rp.note})"
    )
    try:
        cl, cd, _ = aerodynamics.run_xfoil_single_point(
            poly.x,
            poly.y,
            airfoil_name=path.stem,
            reynolds=re_use,
            alpha_deg=args.alpha,
            mach=mach_use,
            xfoil_exe=args.xfoil,
            timeout_sec=args.timeout,
        )
        print(f"CL={cl:.4f} CD={cd:.6f} CL/CD={cl/(cd+1e-12):.2f}")
    except (FileNotFoundError, subprocess.TimeoutExpired, RuntimeError) as e:
        print(f"XFOIL run failed: {e}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Drone wing optimization pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser(
        "visualize",
        help="Plot original airfoil vs 100 cosine-LE standardized points (+ optional RL spline)",
    )
    v.add_argument(
        "--airfoil",
        default="ag35",
        help="Basename without .dat (UIUC coord listing, e.g. ag35)",
    )
    v.add_argument("--out", default=None, help="Optional PNG path")
    v.add_argument(
        "--resample-only",
        action="store_true",
        help="Show only original + 100 standardized points (hide 10-handle spline)",
    )
    v.set_defaults(func=cmd_visualize)

    d = sub.add_parser("demo-rl", help="Random steps on design env (smoke test)")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--device", default="cpu")
    d.add_argument(
        "--reward",
        choices=("mock", "surrogate"),
        default="mock",
        help="mock = toy CL/CD without XFOIL; surrogate = neural net on y100",
    )
    d.add_argument(
        "--ckpt",
        default=None,
        help="Path to surrogate .pt (with --reward surrogate); from train-surrogate / train-mock",
    )
    d.set_defaults(func=cmd_demo_env)

    t = sub.add_parser(
        "train-mock",
        help="Train surrogate MSE against mock_cl_cd (no XFOIL); then use demo-rl --reward surrogate",
    )
    t.add_argument("--device", default="cpu")
    t.add_argument("--epochs", type=int, default=80)
    t.add_argument("--batch", type=int, default=128)
    t.add_argument("--steps-per-epoch", type=int, default=16, dest="steps_per_epoch")
    t.add_argument("--noise", type=float, default=0.02, help="Gaussian noise std on AG35 y100")
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument(
        "--out",
        default="checkpoints/mock_surrogate.pt",
        help="Where to save the trained checkpoint",
    )
    t.set_defaults(func=cmd_train_mock)

    f = sub.add_parser(
        "fetch-uiuc",
        help="Parse coord_database page and bulk-download .dat into data/ (optional y100 .npz)",
    )
    f.add_argument(
        "--source",
        default=geometry.SELIG_COORD_DATABASE_PAGE,
        help="URL or local path to coord_database.html (see UIUC Airfoil Coordinates Database)",
    )
    f.add_argument(
        "--data-dir",
        default=None,
        help="Destination for .dat files (default: project data/)",
    )
    f.add_argument(
        "--max",
        type=int,
        default=None,
        help="Cap number of downloads (default: no cap)",
    )
    f.add_argument(
        "--delay",
        type=float,
        default=0.15,
        help="Seconds between UIUC coord downloads (be polite; try 0.2+ if bulk-fetching)",
    )
    f.add_argument(
        "--timeout",
        type=float,
        default=90.0,
        help="Timeout seconds when reading --source URL",
    )
    f.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Re-download even if data/<name>.dat already exists",
    )
    f.add_argument(
        "--prefix",
        default=None,
        help="Only names starting with this prefix, e.g. ag",
    )
    f.add_argument(
        "--contains",
        default=None,
        help="Only names containing this substring (case-insensitive)",
    )
    f.add_argument(
        "--export-y100",
        default=None,
        metavar="PATH",
        help="After downloads, save stacked standardized y (N,100) + names to this .npz",
    )
    f.set_defaults(func=cmd_fetch_uiuc)

    b = sub.add_parser(
        "build-y100",
        help="Build datasets/<name>.npz from existing data/*.dat (no network)",
    )
    b.add_argument(
        "--data-dir",
        default=None,
        help="Folder containing Selig .dat files (default: project data/)",
    )
    b.add_argument(
        "--out",
        default="datasets/uiuc_y100.npz",
        help="Output .npz path (arrays: y100, names)",
    )
    b.set_defaults(func=cmd_build_y100)

    lab = sub.add_parser(
        "label-data",
        help="Build y100 + CL/CD labels from data/*.dat (mock or XFOIL; no HTTP)",
    )
    lab.add_argument(
        "--data-dir",
        default=None,
        help="Folder of Selig .dat files (default: project data/)",
    )
    lab.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Only first N files after sort (for dry runs)",
    )
    lab.add_argument(
        "--label-source",
        choices=("mock", "xfoil"),
        default="mock",
        help="mock = fast toy labels; xfoil = one viscous point per airfoil",
    )
    lab.add_argument(
        "--regime",
        default=None,
        metavar="NAME",
        help=(
            "Preset Re/Mach: default | low_altitude (denser low-alt air). "
            "Default: env WING_FLIGHT_REGIME or low_altitude. Override with --re/--mach."
        ),
    )
    lab.add_argument(
        "--re",
        type=float,
        default=None,
        help="Reynolds number (section); default comes from --regime",
    )
    lab.add_argument(
        "--mach",
        type=float,
        default=None,
        help="Freestream Mach for XFOIL; default comes from --regime",
    )
    lab.add_argument("--alpha", type=float, default=5.0)
    lab.add_argument("--timeout", type=float, default=45.0, help="Per-airfoil XFOIL timeout (seconds)")
    lab.add_argument("--xfoil", default=None, help="Path to xfoil executable")
    lab.add_argument(
        "--out",
        default="datasets/uiuc_labeled.npz",
        help="Output .npz (y100, names, cl_cd)",
    )
    lab.set_defaults(func=cmd_label_data)

    tr = sub.add_parser(
        "train-surrogate",
        help="Train MLP from label-data .npz (supervised CL/CD)",
    )
    tr.add_argument("--data", required=True, help="labeled .npz from label-data")
    tr.add_argument("--device", default="cpu")
    tr.add_argument("--epochs", type=int, default=100)
    tr.add_argument("--batch", type=int, default=64)
    tr.add_argument("--lr", type=float, default=1e-3)
    tr.add_argument(
        "--cd-weight",
        type=float,
        default=80.0,
        help="MSE weight on CD vs CL (CD is smaller in magnitude)",
    )
    tr.add_argument("--val-frac", type=float, default=0.1, dest="val_frac")
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument(
        "--out",
        default="checkpoints/uiuc_surrogate.pt",
        help="Output checkpoint path",
    )
    tr.set_defaults(func=cmd_train_surrogate)

    x = sub.add_parser("xfoil", help="Validate with XFOIL (Re, alpha from flags)")
    x.add_argument("--airfoil", default="ag35")
    x.add_argument(
        "--regime",
        default=None,
        metavar="NAME",
        help="Preset Re/Mach: default | low_altitude. Env WING_FLIGHT_REGIME overrides default.",
    )
    x.add_argument(
        "--re",
        type=float,
        default=None,
        help="Reynolds number; default from --regime (see aerodynamics.FLIGHT_REGIMES)",
    )
    x.add_argument(
        "--mach",
        type=float,
        default=None,
        help="Mach number; default from --regime",
    )
    x.add_argument("--alpha", type=float, default=5.0)
    x.add_argument(
        "--timeout",
        type=float,
        default=45.0,
        help="Subprocess timeout (s); viscous runs at higher Re may need more time",
    )
    x.add_argument("--xfoil", default=None, help="Path to xfoil executable")
    x.set_defaults(func=cmd_xfoil)

    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
