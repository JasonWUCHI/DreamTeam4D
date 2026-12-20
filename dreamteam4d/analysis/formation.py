"""Group formation scoring: does a forecast keep how the group moves together?

Both scores compare the forecast future with the real future of the same scene over
the forecast window (``T`` frames at ``fps``). Only ground-plane root positions are
used. A member is *eligible* when it is visible in every frame of the last ``T``
observed frames and of the ``T`` future frames; a scene needs at least two.

* **Formation change accuracy.** For every pair of eligible members, the
  least-squares slope of their distance over time is labeled approaching
  (< -``stable_threshold``), stable, or separating (> ``stable_threshold``). The scene
  score is the percentage of pairs whose label matches the real future; the result is
  the mean over scenes.
* **Movement direction similarity.** Each member's position relative to the group
  center (of the same sequence) gives a per-axis least-squares velocity. The score is
  the cosine between forecast and real velocities (0 if the forecast velocity
  vanishes), over members whose real velocity exceeds ``move_threshold``; averaged per
  scene, then over scenes with at least one such member.

Velocities are in units of the positions per second; the thresholds assume meters.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

STABLE_THRESHOLD = 0.05  # m/s
MOVE_THRESHOLD = 0.05  # m/s


def slope(x: np.ndarray, fps: float, axis: int = -1) -> np.ndarray:
    """Least-squares slope per second along ``axis``."""
    x = np.moveaxis(x, axis, -1)
    t = np.arange(x.shape[-1]) / fps
    t = t - t.mean()
    return ((x - x.mean(-1, keepdims=True)) * t).sum(-1) / (t ** 2).sum()


def distance_trend(xz: np.ndarray, fps: float, stable_threshold: float = STABLE_THRESHOLD) -> np.ndarray:
    """``xz [N, T, 2]`` -> per pair (i < j) trend in {-1 approaching, 0 stable, 1 separating}."""
    iu = np.triu_indices(xz.shape[0], 1)
    dist = np.linalg.norm(xz[:, None] - xz[None], axis=-1)
    s = slope(dist[iu], fps)
    return np.where(s > stable_threshold, 1, np.where(s < -stable_threshold, -1, 0))


def relative_velocity(xz: np.ndarray, fps: float) -> np.ndarray:
    """``xz [N, T, 2]`` -> velocity of each member relative to the group center ``[N, 2]``."""
    return slope(xz - xz.mean(0, keepdims=True), fps, axis=1)


def score_scene(
    real_xz: np.ndarray,
    pred_xz: np.ndarray,
    fps: float,
    stable_threshold: float = STABLE_THRESHOLD,
    move_threshold: float = MOVE_THRESHOLD,
) -> Dict[str, float]:
    """Scores of one scene; ``real_xz`` / ``pred_xz`` are ``[N, T, 2]`` for the eligible members."""
    agree = distance_trend(real_xz, fps, stable_threshold) == distance_trend(pred_xz, fps, stable_threshold)
    v_real, v_pred = relative_velocity(real_xz, fps), relative_velocity(pred_xz, fps)
    n_real, n_pred = np.linalg.norm(v_real, axis=-1), np.linalg.norm(v_pred, axis=-1)
    cos = (v_real * v_pred).sum(-1) / np.maximum(n_real * n_pred, 1e-9)
    moving = n_real > move_threshold
    return {
        "formation_change_acc": float(agree.mean() * 100) if agree.size else float("nan"),
        "direction_similarity": float(np.where(n_pred > 1e-6, cos, 0.0)[moving].mean()) if moving.any() else float("nan"),
    }


def score_scenes(
    real_trans: np.ndarray,
    real_invalid: np.ndarray,
    pred_trans: np.ndarray,
    fps: float,
    unit_scale: float = 1.0,
    stable_threshold: float = STABLE_THRESHOLD,
    move_threshold: float = MOVE_THRESHOLD,
    scene_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Mean scores over scenes.

    Args:
        real_trans: ``[S, P, 2T, 3]`` real root translation over the last ``T`` observed and
            the ``T`` future frames.
        real_invalid: ``[S, P, 2T]`` True where a member is missing.
        pred_trans: ``[S, P, T, 3]`` forecast root translation (same units as ``real_trans``).
        fps: frame rate of the sequences.
        unit_scale: factor converting the translation units to meters (e.g. 0.3048 for feet).
        scene_mask: optional ``[S]`` bool; scenes to score.
    """
    t = pred_trans.shape[2]
    per_scene = {"formation_change_acc": [], "direction_similarity": []}
    for s in range(real_trans.shape[0]):
        if scene_mask is not None and not scene_mask[s]:
            continue
        eligible = ~real_invalid[s].any(-1)
        if eligible.sum() < 2:
            continue
        real = real_trans[s, eligible, t:][..., [0, 2]] * unit_scale
        pred = pred_trans[s, eligible][..., [0, 2]] * unit_scale
        for key, value in score_scene(real, pred, fps, stable_threshold, move_threshold).items():
            per_scene[key].append(value)
    out = {}
    for key, values in per_scene.items():
        values = np.asarray(values, dtype=float)
        ok = ~np.isnan(values)
        out[key] = float(values[ok].mean()) if ok.any() else float("nan")
        out[f"{key}_num_scenes"] = int(ok.sum())
    return out
