"""Validation / test loop."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from ..data import denormalize_translation, prepare_batch
from ..model import POSE_DIM
from .metrics import (
    METRIC_NAMES,
    PoseMetricEvaluator,
    displacement_metrics_by_scene,
    pose_metrics_by_scene,
)


def _to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader,
    cfg: dict,
    device: torch.device,
    evaluator: Optional[PoseMetricEvaluator] = None,
    active_player_mask: bool = False,
    max_batches: int = 0,
    seed: int = 42,
) -> tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Run the forecaster over ``loader`` and return (scene-averaged metrics, per-scene records).

    Args:
        active_player_mask: score only players with at least one valid observed frame
            and one valid future frame (the protocol of multi-person forecasting baselines
            that drop players unseen in the observation window).
    """
    if evaluator is None:
        evaluator = PoseMetricEvaluator(cfg["paths"]["body_model_root"], device, cfg["dataset"]["coordinate_mode"])
    coordinate_mode = cfg["dataset"]["coordinate_mode"]
    was_training = model.training
    model.eval()

    totals = {name: 0.0 for name in METRIC_NAMES}
    records: List[Dict[str, Any]] = []
    for batch_index, raw in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        batch = prepare_batch(_to_device(raw, device), cfg)
        invalid = batch["target_invalid_mask"].bool()
        if active_player_mask:
            active = (~batch["invalid_mask"].bool()).any(dim=-1) & (~invalid).any(dim=-1)
            invalid = invalid | (~active).unsqueeze(-1)

        # The model is deterministic in eval mode; the seed only fixes any stochastic layers.
        with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
            torch.manual_seed(seed + batch_index)
            if device.type == "cuda":
                torch.cuda.manual_seed(seed + batch_index)
            prediction = model(
                batch["motion"],
                batch["gaze_direction"],
                invalid_mask=batch["invalid_mask"],
                gaze_invalid_mask=batch["gaze_invalid_mask"],
            )

        pred_pose = prediction[..., :POSE_DIM].reshape(*prediction.shape[:3], 24, 6)
        pred_trans = denormalize_translation(prediction[..., POSE_DIM:], cfg)
        scene = pose_metrics_by_scene(
            evaluator, pred_pose, batch["target_pose_6d"], pred_trans,
            batch["target_trans"], batch["target_betas"], invalid,
        )
        scene.update(displacement_metrics_by_scene(pred_trans, batch["target_trans"], invalid, coordinate_mode))

        for i in range(prediction.shape[0]):
            metrics = {name: float(scene[name][i]) for name in METRIC_NAMES}
            for name, value in metrics.items():
                totals[name] += value
            records.append({
                "sample_index": len(records),
                "video_name": str(raw["video_name"][i]),
                "start_frame": int(raw["start_frame"][i]),
                **metrics,
            })

    if was_training:
        model.train()
    if not records:
        raise RuntimeError("Evaluation produced no samples")
    return {name: value / len(records) for name, value in totals.items()}, records


__all__ = ["METRIC_NAMES", "PoseMetricEvaluator", "evaluate"]
