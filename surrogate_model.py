"""
Surrogate neural network: 100 standardized Y-coordinates -> CL, CD.

Train on XFOIL or wind-tunnel labels; untrained weights return arbitrary values
until a training loop is run.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass
class SurrogateConfig:
    n_y_in: int = 100
    hidden: Tuple[int, ...] = (256, 128, 64)
    dropout: float = 0.1


class AirfoilEfficiencyMLP(nn.Module):
    """MLP mapping standardized surface Y (100,) to (CL, CD)."""

    def __init__(self, cfg: SurrogateConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or SurrogateConfig()
        layers: list[nn.Module] = []
        d_in = self.cfg.n_y_in
        for h in self.cfg.hidden:
            layers.append(nn.Linear(d_in, h))
            layers.append(nn.ReLU(inplace=True))
            if self.cfg.dropout > 0:
                layers.append(nn.Dropout(self.cfg.dropout))
            d_in = h
        layers.append(nn.Linear(d_in, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, y100: torch.Tensor) -> torch.Tensor:
        """
        y100: (batch, 100) surface Y samples from `geometry.standardized_y_input`.
        Returns (batch, 2) with columns [CL, CD].
        """
        return self.net(y100)

    @torch.no_grad()
    def predict_numpy(self, y100: np.ndarray) -> Tuple[float, float]:
        t = torch.from_numpy(np.asarray(y100, dtype=np.float32).reshape(1, -1))
        out = self.forward(t).cpu().numpy().ravel()
        return float(out[0]), float(out[1])


def save_checkpoint(model: AirfoilEfficiencyMLP, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": model.cfg, "state_dict": model.state_dict()}, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> AirfoilEfficiencyMLP:
    path = Path(path)
    try:
        blob = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location=map_location)
    model = AirfoilEfficiencyMLP(blob["cfg"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model
