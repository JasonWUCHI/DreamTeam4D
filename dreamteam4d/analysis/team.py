"""Team assignment: pairwise same-team classifier, bilinear probe, losses and metrics.

Two ways to ask whether DreamTeam4D understands who plays with whom:

* **From the forecast.** A :class:`TeamPairClassifier` is trained on ground-truth motion
  to predict, for every pair of players in a 2 s window, whether they are teammates. It
  is then frozen and applied to DreamTeam4D's 2 s forecast: a forecast that keeps the
  team structure is classified like the real future.
* **Probing.** A low-rank :class:`BilinearProbe` is fit on frozen per-player embeddings
  (``memory_mean`` of :mod:`.forecast`), linear in each player's embedding.

Both output symmetric pair logits ``[B, P, P]`` scored against ``team_ids`` over the
upper-triangular pairs of supervised players.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..data import normalize_translation

# ---------------------------------------------------------------------------
# Targets and loss
# ---------------------------------------------------------------------------


def same_team_pair_targets(team_ids: torch.Tensor, team_valid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``targets [B,P,P]`` (1 = same team) and ``pair_valid [B,P,P]`` (i < j, both supervised)."""
    valid = team_valid.bool() & team_ids.ge(0)
    targets = team_ids.unsqueeze(2).eq(team_ids.unsqueeze(1)).float()
    pair_valid = valid.unsqueeze(2) & valid.unsqueeze(1)
    pair_valid &= torch.triu(torch.ones_like(pair_valid, dtype=torch.bool), diagonal=1)
    return targets, pair_valid


def same_team_pair_loss(logits: torch.Tensor, team_ids: torch.Tensor, team_valid: torch.Tensor) -> torch.Tensor:
    """Focal (gamma = 2) binary cross-entropy averaged over valid pairs."""
    targets, pair_valid = same_team_pair_targets(team_ids, team_valid)
    if not pair_valid.any():
        return logits.sum() * 0.0
    p = torch.sigmoid(logits.float())
    bce = F.binary_cross_entropy_with_logits(logits.float(), targets, reduction="none")
    focal = (1 - torch.where(targets.bool(), p, 1 - p)) ** 2
    return (focal * bce)[pair_valid].mean()


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def segment_length(cfg: dict) -> int:
    return int(cfg["data"]["window_length"]) - int(cfg["data"]["input_steps"])


def segment_inputs(batch: Dict[str, Any], cfg: dict, start: int):
    """Ground-truth 2 s segment ``[start, start + T_fut)`` as classifier inputs.

    Returns ``feat [B,P,T,147]``, ``invalid [B,P,T]``, ``team_ids [B,P]`` and ``team_valid
    [B,P]``; a player is supervised only if labeled and visible at least once in the segment.
    """
    end = start + segment_length(cfg)
    pose = batch["pose_world_6d"][:, :, start:end]
    b, p, t = pose.shape[:3]
    trans = normalize_translation(batch["trans_world"][:, :, start:end], cfg)
    feat = torch.cat([pose.reshape(b, p, t, -1), trans], dim=-1)
    invalid = batch["invalid_mask"][:, :, start:end].bool()
    team_valid = batch["team_valid_mask"].bool() & (~invalid).any(dim=-1)
    return feat, invalid, batch["team_ids"], team_valid


def forecast_inputs(forecast: torch.Tensor, batch: Dict[str, Any], cfg: dict):
    """Classifier inputs from a forecast ``[B,P,T_fut,147]``.

    Player presence over the future window is taken from the ground truth, so the forecast
    is scored on exactly the players and frames of the real future segment.
    """
    observed = int(cfg["data"]["input_steps"])
    invalid = batch["invalid_mask"][:, :, observed:observed + segment_length(cfg)].bool()
    team_valid = batch["team_valid_mask"].bool() & (~invalid).any(dim=-1)
    return forecast, invalid, batch["team_ids"], team_valid


def future_team_valid(batch: Dict[str, Any], cfg: dict) -> torch.Tensor:
    """Supervised players of the future window (labeled and visible at least once there)."""
    observed = int(cfg["data"]["input_steps"])
    return batch["team_valid_mask"].bool() & (~batch["invalid_mask"][:, :, observed:].bool()).any(dim=-1)


def sample_segment_start(batch: Dict[str, Any], cfg: dict, n_try: int = 4) -> int:
    """Random training segment start, preferring starts where many clips have both teams visible."""
    seg = segment_length(cfg)
    max_start = int(cfg["data"]["window_length"]) - seg
    if max_start <= 0:
        return 0
    invalid = batch["invalid_mask"].bool()
    team_ids, team_valid = batch["team_ids"], batch["team_valid_mask"].bool()
    best_start, best_score = 0, -1
    for _ in range(max(1, n_try)):
        s = random.randint(0, max_start)
        supervised = team_valid & (~invalid[:, :, s:s + seg]).any(dim=-1) & team_ids.ge(0)
        both = ((supervised & team_ids.eq(0)).sum(1) >= 1) & ((supervised & team_ids.eq(1)).sum(1) >= 1)
        score = int(both.sum())
        if score > best_score:
            best_start, best_score = s, score
        if best_score == invalid.shape[0]:
            break
    return best_start


# ---------------------------------------------------------------------------
# Pairwise classifier (applied to forecasts)
# ---------------------------------------------------------------------------


def _encoder(d_model: int, nhead: int, num_layers: int, dim_ff: int, dropout: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=d_model, nhead=nhead, dim_feedforward=dim_ff, dropout=dropout,
        activation="gelu", batch_first=True, norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=num_layers)


def _run_encoder(enc: nn.TransformerEncoder, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
    """Run ``enc`` with key padding ``pad``; fully padded rows are run unmasked and zeroed."""
    fully_masked = pad.all(dim=1)
    if fully_masked.any():
        pad = pad.clone()
        pad[fully_masked] = False
    out = enc(x, src_key_padding_mask=pad)
    if fully_masked.any():
        out = out.masked_fill(fully_masked[:, None, None], 0.0)
    return out


class _TemporalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.shape[1]].unsqueeze(0)


class TeamPairClassifier(nn.Module):
    """Same-team classifier over a multi-player motion segment.

    1. per-player temporal encoder, 2. cross-player encoder per frame, 3. per-player
    temporal encoder with a CLS token, 4. MLP on each pair of CLS embeddings
    (symmetrized). ``feat [B,P,T,147]``, ``invalid [B,P,T]`` -> ``logits [B,P,P]``.
    """

    def __init__(
        self,
        feature_dim: int = 147,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hparams = dict(feature_dim=feature_dim, d_model=d_model, nhead=nhead, num_layers=num_layers,
                            dim_feedforward=dim_feedforward, dropout=dropout)
        self.d_model = d_model
        self.input_proj = nn.Linear(feature_dim, d_model)
        self.temporal_pe = _TemporalPositionalEncoding(d_model)
        self.single1 = _encoder(d_model, nhead, num_layers, dim_feedforward, dropout)
        self.cross = _encoder(d_model, nhead, num_layers, dim_feedforward, dropout)
        self.single2 = _encoder(d_model, nhead, num_layers, dim_feedforward, dropout)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.pair_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1),
        )

    def forward(self, feat: torch.Tensor, invalid: torch.Tensor) -> torch.Tensor:
        b, p, t, _ = feat.shape
        d = self.d_model
        invalid = invalid.bool()

        x = self.temporal_pe(self.input_proj(feat).reshape(b * p, t, d))
        x = _run_encoder(self.single1, x, invalid.reshape(b * p, t)).reshape(b, p, t, d)

        xc = x.permute(0, 2, 1, 3).reshape(b * t, p, d)
        xc = _run_encoder(self.cross, xc, invalid.permute(0, 2, 1).reshape(b * t, p))
        x = xc.reshape(b, t, p, d).permute(0, 2, 1, 3)

        x = self.temporal_pe(x.reshape(b * p, t, d))
        x = torch.cat([self.cls_token.expand(b * p, 1, d), x], dim=1)
        pad = torch.cat([torch.zeros(b * p, 1, dtype=torch.bool, device=feat.device), invalid.reshape(b * p, t)], 1)
        emb = _run_encoder(self.single2, x, pad)[:, 0].reshape(b, p, d)

        ci = emb.unsqueeze(2).expand(b, p, p, d)
        cj = emb.unsqueeze(1).expand(b, p, p, d)
        logits = self.pair_head(torch.cat([ci, cj], dim=-1)).squeeze(-1)
        return 0.5 * (logits + logits.transpose(1, 2))

    def save(self, path, **extra) -> None:
        torch.save({"hparams": self.hparams, "state_dict": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, map_location="cpu") -> "TeamPairClassifier":
        payload = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(**payload["hparams"])
        model.load_state_dict(payload["state_dict"])
        return model


# ---------------------------------------------------------------------------
# Linear probe (applied to embeddings)
# ---------------------------------------------------------------------------


class BilinearProbe(nn.Module):
    """``z_i = W (e_i - mu) / sigma`` (W: d -> rank, no bias); ``logit_ij = z_i . z_j + b``.

    ``mu`` / ``sigma`` are train-split statistics over supervised players, so the probe is
    one linear map followed by a dot product: symmetric and linear in each embedding.
    """

    def __init__(self, dim: int, rank: int = 64) -> None:
        super().__init__()
        self.dim, self.rank = dim, rank
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sigma", torch.ones(dim))
        self.proj = nn.Linear(dim, rank, bias=False)
        nn.init.normal_(self.proj.weight, std=dim ** -0.5 * rank ** -0.25)
        self.bias = nn.Parameter(torch.zeros(()))

    @torch.no_grad()
    def fit_standardizer(self, emb: torch.Tensor, valid: torch.Tensor) -> None:
        x = emb[valid].float()
        self.mu.copy_(x.mean(dim=0))
        self.sigma.copy_(x.std(dim=0).clamp_min(1e-6))

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        z = self.proj((emb.float() - self.mu) / self.sigma)
        return z @ z.transpose(1, 2) + self.bias


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


class PairwiseAccumulator:
    """Same-team accuracy over all valid pairs (``logit >= 0`` = same team)."""

    def __init__(self) -> None:
        self.correct = self.total = 0
        self.same_correct = self.same_total = 0
        self.diff_correct = self.diff_total = 0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, team_ids: torch.Tensor, team_valid: torch.Tensor) -> None:
        targets, pair_valid = same_team_pair_targets(team_ids, team_valid)
        if not bool(pair_valid.any()):
            return
        pred, tgt = logits.ge(0), targets.bool()
        same, diff = pair_valid & tgt, pair_valid & ~tgt
        self.correct += int((pred.eq(tgt) & pair_valid).sum())
        self.total += int(pair_valid.sum())
        self.same_correct += int((pred & same).sum())
        self.same_total += int(same.sum())
        self.diff_correct += int((~pred & diff).sum())
        self.diff_total += int(diff.sum())

    def result(self) -> Dict[str, float]:
        r = lambda a, b: (a / b) if b else float("nan")  # noqa: E731
        return {
            "pair_acc": r(self.correct, self.total),
            "same_team_acc": r(self.same_correct, self.same_total),
            "diff_team_acc": r(self.diff_correct, self.diff_total),
            "num_pairs": self.total,
        }


def cluster_two_teams(affinity: np.ndarray) -> np.ndarray:
    """Split players into two teams from a symmetric affinity matrix (spectral clustering;
    sign of the Fiedler vector if clustering fails)."""
    try:
        from sklearn.cluster import SpectralClustering

        return SpectralClustering(
            n_clusters=2, affinity="precomputed", assign_labels="discretize", random_state=0
        ).fit_predict(affinity)
    except Exception:
        k = affinity.shape[0]
        d_inv_sqrt = 1.0 / np.sqrt(np.clip(affinity.sum(axis=1), 1e-9, None))
        lap = np.eye(k) - d_inv_sqrt[:, None] * affinity * d_inv_sqrt[None, :]
        _, vecs = np.linalg.eigh(lap)
        return (vecs[:, 1 if k > 1 else 0] >= 0).astype(int)


class TeamAssignmentAccumulator:
    """Clip-level team assignment from pair logits.

    For each clip with at least two supervised players from both teams, the affinity
    ``sigmoid(logits)`` is split into two teams and compared with the labels up to a swap.

    * ``team_acc``: fraction of supervised players assigned to the right team.
    * ``clip_acc``: fraction of clips with every supervised player right.
    * ``player_full_acc``: fraction of players whose relation (same / different team) to
      every other supervised player in the clip is right.
    """

    def __init__(self) -> None:
        self.correct = self.total = 0
        self.clips = self.clips_full = 0
        self.players_full = 0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, team_ids: torch.Tensor, team_valid: torch.Tensor) -> None:
        aff = torch.sigmoid(logits).float().cpu().numpy()
        valid = (team_valid.bool() & team_ids.ge(0)).cpu().numpy()
        tids = team_ids.cpu().numpy()
        for i in range(aff.shape[0]):
            idx = np.where(valid[i])[0]
            if idx.size < 2:
                continue
            labels = tids[i, idx]
            if np.unique(labels).size < 2:
                continue
            sub = aff[i][np.ix_(idx, idx)]
            sub = 0.5 * (sub + sub.T)
            np.fill_diagonal(sub, 0.0)
            pred = cluster_two_teams(sub)
            acc = (pred == labels).mean()
            acc = max(acc, 1.0 - acc)
            self.correct += int(round(acc * idx.size))
            self.total += int(idx.size)
            self.clips += 1
            self.clips_full += int(acc >= 1.0 - 1e-9)
            same_pred = pred[:, None] == pred[None, :]
            same_gt = labels[:, None] == labels[None, :]
            wrong = (same_pred != same_gt) & ~np.eye(idx.size, dtype=bool)
            self.players_full += int((~wrong.any(axis=1)).sum())

    def result(self) -> Dict[str, float]:
        r = lambda a, b: (a / b) if b else float("nan")  # noqa: E731
        return {
            "team_acc": r(self.correct, self.total),
            "clip_acc": r(self.clips_full, self.clips),
            "player_full_acc": r(self.players_full, self.total),
            "num_players": self.total,
            "num_clips": self.clips,
        }


def team_metrics(outputs: Iterable[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> Dict[str, float]:
    """All team metrics over an iterable of ``(logits, team_ids, team_valid)``."""
    pairs, teams = PairwiseAccumulator(), TeamAssignmentAccumulator()
    for logits, team_ids, team_valid in outputs:
        pairs.update(logits, team_ids, team_valid)
        teams.update(logits, team_ids, team_valid)
    return {**teams.result(), **pairs.result()}
