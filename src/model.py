"""Modular PyTorch Residual MLP and feature preprocessor for CMS b-jet tagging."""

import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

FEATURE_COLS = [
    "jet_pt", "jet_eta", "jet_abs_eta", "jet_mass", "jet_mass_pt_ratio",
    "jet_area", "jet_nConstituents", "jet_nElectrons", "jet_nMuons",
    "jet_chEmEF", "jet_chHEF", "jet_neEmEF", "jet_neHEF", "jet_muEF",
    "has_sv", "sv_count", "sv_dlen", "sv_dlenSig", "sv_dxy", "sv_dxySig",
    "sv_mass", "sv_pt_ratio", "sv_ntracks", "sv_pAngle", "sv_chi2_ndof",
    "sv_deltaR",
]

LOG1P_COLS = [
    "jet_pt", "jet_mass", "sv_dlen", "sv_dlenSig",
    "sv_dxy", "sv_dxySig", "sv_mass", "sv_chi2_ndof",
]


class BTagPreprocessor:
    """Apply log1p to heavy-tailed kinematics/SV features and z-score normalize."""

    def __init__(self, feature_cols=None, log1p_cols=None):
        self.feature_cols = feature_cols or FEATURE_COLS
        self.log1p_cols = log1p_cols or LOG1P_COLS
        self.log1p_idx = [self.feature_cols.index(c) for c in self.log1p_cols]
        self.mean_ = None
        self.std_ = None

    def _apply_log1p(self, x: np.ndarray) -> np.ndarray:
        out = np.nan_to_num(x.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
        for idx in self.log1p_idx:
            out[:, idx] = np.log1p(np.maximum(out[:, idx], 0.0))
        return out

    def fit(self, x: np.ndarray) -> "BTagPreprocessor":
        x_log = self._apply_log1p(x)
        self.mean_ = x_log.mean(axis=0).astype(np.float32)
        self.std_ = np.maximum(x_log.std(axis=0), 1e-6).astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        x_log = self._apply_log1p(x)
        return ((x_log - self.mean_) / self.std_).astype(np.float32)

    def save(self, path: str | Path) -> None:
        payload = {
            "feature_cols": self.feature_cols,
            "log1p_cols": self.log1p_cols,
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BTagPreprocessor":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls(payload["feature_cols"], payload["log1p_cols"])
        obj.mean_ = np.array(payload["mean"], dtype=np.float32)
        obj.std_ = np.array(payload["std"], dtype=np.float32)
        return obj


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class BTagResMLP(nn.Module):
    """Physics-informed Residual MLP for binary heavy-flavor (b-jet) tagging."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.15):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.res1 = ResidualBlock(hidden_dim, dropout=dropout)
        self.res2 = ResidualBlock(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h).squeeze(-1)
