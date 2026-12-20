"""Skill differences (NBA vs NCAA) from DreamTeam4D.

* **Probing.** :class:`ClipLinearProbe` reads a clip's league from frozen per-player
  embeddings (``decoder_state`` of :mod:`.forecast`), linear in the embeddings.
* **From the forecast.** Two DreamTeam4D forecasters are trained on one league each.
  For a clip, both forecast the same 2 s future; :class:`ForecastContrastClassifier`
  compares each forecast with the real future in a learned latent space and decides
  which league's forecaster explains the clip better. Players are weighted by an
  importance score computed from their full 8 s motion.

Label convention: NBA = 0, NCAA = 1.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from ..data import normalize_translation

LEAGUE_LABEL = {"NBA": 0, "NCAA": 1}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Area under the ROC curve for "higher score = NCAA" (rank-based, ties averaged)."""
    pairs = sorted((float(s), int(l)) for s, l in zip(scores, labels) if math.isfinite(float(s)))
    n_pos = sum(l for _, l in pairs)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC needs samples from both classes")
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        rank_sum += ((i + j) / 2.0 + 1.0) * sum(l for _, l in pairs[i:j + 1])
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def accuracy_at(scores: Sequence[float], labels: Sequence[int], threshold: float) -> float:
    """Accuracy of "score > threshold => NCAA"."""
    pred = np.asarray(scores, dtype=float) > threshold
    return float((pred == (np.asarray(labels) == 1)).mean())


def best_accuracy_threshold(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Threshold maximizing accuracy of "score > threshold => NCAA" (ties -> smaller threshold).

    Candidates are midpoints between consecutive distinct scores plus both open ends.
    """
    distinct = sorted({float(s) for s in scores if math.isfinite(float(s))})
    candidates = [distinct[0] - 1.0] + [(a + b) / 2.0 for a, b in zip(distinct, distinct[1:])] + [distinct[-1] + 1.0]
    return max(candidates, key=lambda t: (accuracy_at(scores, labels, t), -t))


# ---------------------------------------------------------------------------
# Linear probe
# ---------------------------------------------------------------------------


class ClipLinearProbe(nn.Module):
    """``logit = w . mean_{valid players} (e_i - mu) / sigma + b``."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sigma", torch.ones(dim))
        self.head = nn.Linear(dim, 1)

    @torch.no_grad()
    def fit_standardizer(self, emb: torch.Tensor, valid: torch.Tensor) -> None:
        x = emb[valid].float()
        self.mu.copy_(x.mean(dim=0))
        self.sigma.copy_(x.std(dim=0).clamp_min(1e-6))

    def forward(self, emb: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = (emb.float() - self.mu) / self.sigma
        w = valid.unsqueeze(-1).to(x.dtype)
        return self.head((x * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)).squeeze(-1)


# ---------------------------------------------------------------------------
# Forecast-contrast classifier
# ---------------------------------------------------------------------------


class MaskedPlayerEncoder(nn.Module):
    """Per-player recurrent encoder: shared frame projection + GRU cell that only advances
    on valid frames. ``[B,P,T,D_in]`` -> ``[B,P,H]``."""

    def __init__(self, input_dim: int, frame_hidden_dim: int, player_hidden_dim: int) -> None:
        super().__init__()
        self.player_hidden_dim = player_hidden_dim
        self.frame_proj = nn.Linear(input_dim, frame_hidden_dim)
        self.cell = nn.GRUCell(frame_hidden_dim, player_hidden_dim)

    def forward(self, feature: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        b, p, t, _ = feature.shape
        projected = self.frame_proj(feature.reshape(b * p, t, -1))
        valid = valid_mask.reshape(b * p, t)
        hidden = projected.new_zeros(b * p, self.player_hidden_dim)
        for step in range(t):
            hidden = torch.where(valid[:, step].unsqueeze(-1), self.cell(projected[:, step], hidden), hidden)
        return hidden.reshape(b, p, self.player_hidden_dim)


class AttentionBlock(nn.Module):
    """Pre-norm Transformer block; ``key_padding_mask`` True = ignored key."""

    def __init__(self, hidden_dim: int, num_heads: int, dim_feedforward: int, dropout: float) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} not divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, dim_feedforward), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_feedforward, hidden_dim),
        )
        self.resid_dropout = nn.Dropout(dropout)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        return x.reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, tokens: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(tokens)
        q, k, v = self._heads(self.q_proj(normed)), self._heads(self.k_proj(normed)), self._heads(self.v_proj(normed))
        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = torch.softmax(scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf")), dim=-1)
        context = torch.matmul(self.attn_dropout(attn), v)
        b, _, s, _ = context.shape
        tokens = tokens + self.resid_dropout(self.out_proj(context.transpose(1, 2).reshape(b, s, -1)))
        return tokens + self.resid_dropout(self.ffn(self.norm2(tokens)))


class _LatentEncoder(nn.Module):
    """Per-frame latent of a 2 s motion segment: linear + learned position + one attention block."""

    def __init__(self, input_dim: int, latent_dim: int, num_heads: int, steps: int, dropout: float) -> None:
        super().__init__()
        self.inp = nn.Linear(input_dim, latent_dim)
        self.pos = nn.Parameter(torch.zeros(1, steps, latent_dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.block = AttentionBlock(latent_dim, num_heads, 4 * latent_dim, dropout)

    def forward(self, motion: torch.Tensor) -> torch.Tensor:
        b, p, t, _ = motion.shape
        x = self.inp(motion.reshape(b * p, t, -1)) + self.pos[:, :t]
        x = self.block(x, x.new_zeros(b * p, t, dtype=torch.bool))
        return x.reshape(b, p, t, -1)


class ForecastContrastClassifier(nn.Module):
    """Which league's forecaster better explains a clip?

    * Player weights: a masked GRU encodes each player's full 8 s motion (observed + real
      future), attention across players, softmax over players of a per-player score.
    * Per player and frame, ``d_NBA = E_pred(forecast_NBA) - E_gt(future)`` and
      ``d_NCAA = E_pred(forecast_NCAA) - E_gt(future)`` (masked to visible frames); a
      temporal Transformer with a CLS token summarizes ``[d_NBA || d_NCAA]``.
    * ``logit(NCAA) = head(sum_players weight * LayerNorm(summary))``.
    """

    def __init__(
        self,
        input_dim: int = 147,
        hidden_dim: int = 256,
        frame_hidden_dim: int = 256,
        num_heads: int = 4,
        num_temporal_layers: int = 2,
        num_player_layers: int = 2,
        dropout: float = 0.2,
        future_steps: int = 50,
        latent_dim: int = 256,
    ) -> None:
        super().__init__()
        self.hparams = dict(
            input_dim=input_dim, hidden_dim=hidden_dim, frame_hidden_dim=frame_hidden_dim, num_heads=num_heads,
            num_temporal_layers=num_temporal_layers, num_player_layers=num_player_layers, dropout=dropout,
            future_steps=future_steps, latent_dim=latent_dim,
        )
        # Player weights.
        self.obs_encoder = MaskedPlayerEncoder(input_dim, frame_hidden_dim, hidden_dim)
        self.obs_player_blocks = nn.ModuleList(
            AttentionBlock(hidden_dim, num_heads, 4 * hidden_dim, dropout) for _ in range(num_player_layers)
        )
        self.obs_norm = nn.LayerNorm(hidden_dim)
        self.obs_player_head = nn.Linear(hidden_dim, 1)
        # Latent encoders for the real future and for the forecasts.
        self.gt_encoder = _LatentEncoder(input_dim, latent_dim, num_heads, future_steps, dropout)
        self.pred_encoder = _LatentEncoder(input_dim, latent_dim, num_heads, future_steps, dropout)
        # Temporal summary of the two latent differences.
        self.err_feat_drop = nn.Dropout(dropout)
        self.err_in = nn.Linear(2 * latent_dim, frame_hidden_dim)
        self.err_pos = nn.Parameter(torch.zeros(1, future_steps, frame_hidden_dim))
        nn.init.trunc_normal_(self.err_pos, std=0.02)
        self.err_temporal_cls = nn.Parameter(torch.zeros(1, 1, frame_hidden_dim))
        nn.init.trunc_normal_(self.err_temporal_cls, std=0.02)
        self.err_temporal_blocks = nn.ModuleList(
            AttentionBlock(frame_hidden_dim, num_heads, 4 * frame_hidden_dim, dropout) for _ in range(num_temporal_layers)
        )
        self.err_player_proj = nn.Linear(frame_hidden_dim, hidden_dim)
        self.err_norm = nn.LayerNorm(hidden_dim)
        self.err_head = nn.Linear(hidden_dim, 1)

    def player_weights(self, motion: torch.Tensor, valid: torch.Tensor, player_mask: torch.Tensor) -> torch.Tensor:
        embed = self.obs_encoder(motion, valid.bool())
        padded = ~player_mask.bool()
        for block in self.obs_player_blocks:
            embed = block(embed, padded)
        scores = self.obs_player_head(self.obs_norm(embed)).squeeze(-1).masked_fill(padded, float("-inf"))
        return torch.softmax(scores, dim=-1)

    def player_contrast(self, gt: torch.Tensor, forecasts: torch.Tensor, gt_valid: torch.Tensor) -> torch.Tensor:
        b, p, t, _ = gt.shape
        valid = gt_valid.to(gt.dtype).unsqueeze(-1)
        lat_gt = self.gt_encoder(gt)
        d_nba = (self.pred_encoder(forecasts[..., 0, :]) - lat_gt) * valid
        d_ncaa = (self.pred_encoder(forecasts[..., 1, :]) - lat_gt) * valid
        tokens = self.err_in(self.err_feat_drop(torch.cat([d_nba, d_ncaa], dim=-1))).reshape(b * p, t, -1)
        tokens = torch.cat([self.err_temporal_cls.expand(b * p, 1, -1), tokens + self.err_pos[:, :t]], dim=1)
        valid_flat = gt_valid.reshape(b * p, t).bool()
        padded = ~torch.cat([valid_flat.new_ones(b * p, 1), valid_flat], dim=1)
        for block in self.err_temporal_blocks:
            tokens = block(tokens, padded)
        return self.err_player_proj(tokens[:, 0]).reshape(b, p, -1)

    def forward(self, obs, gt, forecasts, *, obs_valid, gt_valid, player_mask) -> torch.Tensor:
        """``obs [B,P,T_obs,147]``, ``gt [B,P,T_fut,147]``, ``forecasts [B,P,T_fut,2,147]``
        (NBA forecaster at index 0, NCAA at 1), validity masks and ``player_mask [B,P]``
        (True = real player). Returns ``logit(NCAA) [B]``."""
        weights = self.player_weights(torch.cat([obs, gt], 2), torch.cat([obs_valid, gt_valid], 2), player_mask)
        contrast = self.player_contrast(gt, forecasts, gt_valid)
        return self.err_head((self.err_norm(contrast) * weights.unsqueeze(-1)).sum(dim=1)).squeeze(-1)

    def save(self, path, **extra) -> None:
        torch.save({"hparams": self.hparams, "state_dict": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, map_location="cpu") -> "ForecastContrastClassifier":
        payload = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(**payload["hparams"])
        model.load_state_dict(payload["state_dict"])
        return model


class ForecastContrastDataset(Dataset):
    """Clips of one split with their real motion and the two cached league forecasts.

    ``clips`` wraps a :class:`~dreamteam4d.data.BasketDataset`; ``forecast_dirs`` maps
    ``"NBA"`` / ``"NCAA"`` to folders of ``<shot>.npz`` files with a ``forecast``
    array ``[P, T_fut, 147]`` (written by ``tools/skill_forecast_cache.py``).
    Invalid frames are zeroed in the real-motion features.
    """

    def __init__(self, clips: Dataset, cfg: dict, forecast_dirs: Dict[str, str | Path]) -> None:
        self.clips = clips
        self.cfg = cfg
        self.observed = int(cfg["data"]["input_steps"])
        self.forecast_dirs = [Path(forecast_dirs["NBA"]), Path(forecast_dirs["NCAA"])]

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        item = self.clips[index]
        pose, trans = item["pose_world_6d"], normalize_translation(item["trans_world"], self.cfg)
        p, t = pose.shape[:2]
        valid = ~item["invalid_mask"].bool()
        feat = torch.cat([pose.reshape(p, t, -1), trans], dim=-1) * valid.unsqueeze(-1).to(pose.dtype)
        name = item["video_name"]
        forecasts = []
        for folder in self.forecast_dirs:
            path = folder / f"{name}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"Missing cached forecast {path}; run tools/skill_forecast_cache.py first")
            forecasts.append(torch.from_numpy(np.load(path)["forecast"]).float())
        return {
            "obs": feat[:, :self.observed],
            "gt": feat[:, self.observed:],
            "forecasts": torch.stack(forecasts, dim=2),
            "obs_valid": valid[:, :self.observed],
            "gt_valid": valid[:, self.observed:],
            "player_mask": item["player_ids"] >= 0,
            "label": torch.tensor(LEAGUE_LABEL[item["league"]], dtype=torch.long),
            "video_name": name,
        }


def load_split(path: str | Path) -> Dict[str, List[str]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def batch_to(batch: Dict[str, Any], device: torch.device) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    keys = ("obs", "gt", "forecasts", "obs_valid", "gt_valid", "player_mask")
    return {k: batch[k].to(device) for k in keys}, batch["label"].to(device)
