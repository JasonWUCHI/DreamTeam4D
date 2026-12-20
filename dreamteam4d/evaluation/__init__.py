"""Validation / test loop."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from ..data import denormalize_translation, prepare_batch
from .metrics import (
    METRIC_NAMES,
    PoseMetricEvaluator,
    displacement_metrics_by_scene,
    keypoint_metrics_by_scene,
    path_length_m,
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
    min_path_length: float = 0.0,
    max_batches: int = 0,
    seed: int = 42,
) -> tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Run the forecaster over ``loader`` and return (scene-averaged metrics, per-scene records).

    Args:
        active_player_mask: score only players with at least one valid observed frame
            and one valid future frame (the protocol of multi-person forecasting baselines
            that drop players unseen in the observation window).
        min_path_length: if > 0, score only players whose root travels at least this many
            meters over the whole window; scenes without such a player are skipped.
    """
    keypoints = getattr(model, "pose_representation", "smpl") == "keypoints"
    if evaluator is None and not keypoints:
        evaluator = PoseMetricEvaluator(cfg["paths"]["body_model_root"], device, cfg["dataset"]["coordinate_mode"])
    coordinate_mode = cfg["dataset"]["coordinate_mode"]
    pose_dim = int(getattr(model, "pose_dim", 144))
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
        if min_path_length > 0:
            movers = path_length_m(raw["trans_world"].to(device).float(), raw["invalid_mask"].to(device), coordinate_mode)
            invalid = invalid | (movers < float(min_path_length)).unsqueeze(-1)

        # Forecasts use the latent prior mean (temperature 0); the seed only fixes any stochastic layers.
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

        pred_trans = denormalize_translation(prediction[..., pose_dim:], cfg)
        if keypoints:
            target_rel = batch["target_pose"].reshape(*prediction.shape[:3], pose_dim)
            scene = keypoint_metrics_by_scene(prediction[..., :pose_dim], pred_trans, target_rel, batch["target_trans"], invalid)
        else:
            pred_pose = prediction[..., :pose_dim].reshape(*prediction.shape[:3], 24, 6)
            scene = pose_metrics_by_scene(
                evaluator, pred_pose, batch["target_pose"], pred_trans,
                batch["target_trans"], batch["target_betas"], invalid,
            )
            scene.update(displacement_metrics_by_scene(pred_trans, batch["target_trans"], invalid, coordinate_mode))

        for i in range(prediction.shape[0]):
            if min_path_length > 0 and float(scene["num_valid_frames"][i]) <= 0:
                continue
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
