"""Forecasting metrics.

Pose metrics use SMPL forward kinematics and the 14 H36M-regressed joints:

* ``mpjpe_mm``    pelvis-aligned mean per-joint position error (mm)
* ``pa_mpjpe_mm`` MPJPE after per-frame Procrustes (similarity) alignment (mm)
* ``w_mpjpe_mm``  world-frame MPJPE, no alignment (mm); captures pose and trajectory
* ``ade_m`` / ``fde_m``  average / final root displacement error (m)

Keypoint datasets (no SMPL) use the dataset's joints directly; see
:func:`keypoint_metrics_by_scene`.

Every metric is first averaged over the valid (player, frame) entries of a scene,
then averaged over scenes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from ..utils.rotation import matrix_to_axis_angle, rotation_6d_to_matrix
from .smpl import build_body_model


METRIC_NAMES = ("mpjpe_mm", "pa_mpjpe_mm", "w_mpjpe_mm", "ade_m", "fde_m")
FT_TO_M = 0.3048
H36M_TO_J14 = [6, 5, 4, 1, 2, 3, 16, 15, 14, 11, 12, 13, 8, 10]
PELVIS_J14 = [2, 3]


def translation_to_meters(values: torch.Tensor, coordinate_mode: str) -> torch.Tensor:
    """``meters``: as is. ``basketball_mixed``: ground-plane (x, z) in feet, height (y) in meters."""
    if coordinate_mode == "meters":
        return values
    if coordinate_mode == "basketball_mixed":
        return values * values.new_tensor([FT_TO_M, 1.0, FT_TO_M])
    raise ValueError(f"Unknown coordinate_mode: {coordinate_mode}")


def similarity_align(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Procrustes-align ``source`` [N, J, 3] to ``target`` [N, J, 3] (rotation, scale, translation)."""
    s1, s2 = source.permute(0, 2, 1), target.permute(0, 2, 1)
    mu1, mu2 = s1.mean(dim=-1, keepdim=True), s2.mean(dim=-1, keepdim=True)
    x1, x2 = s1 - mu1, s2 - mu2
    var1 = x1.square().sum(dim=(1, 2)).clamp_min(1e-12)
    covariance = x1.bmm(x2.permute(0, 2, 1))
    try:
        u, _, v = torch.svd(covariance)
    except RuntimeError:  # rare cuSOLVER failures: the [N,3,3] SVD is cheap on CPU
        u, _, v = (x.to(covariance) for x in torch.svd(covariance.detach().cpu()))
    correction = torch.eye(3, device=source.device, dtype=source.dtype).unsqueeze(0).repeat(u.shape[0], 1, 1)
    correction[:, -1, -1] *= torch.sign(torch.det(u.bmm(v.permute(0, 2, 1))))
    rotation = v.bmm(correction.bmm(u.permute(0, 2, 1)))
    scale = torch.diagonal(rotation.bmm(covariance), dim1=-2, dim2=-1).sum(-1) / var1
    translation = mu2 - scale[:, None, None] * rotation.bmm(mu1)
    return (scale[:, None, None] * rotation.bmm(s1) + translation).permute(0, 2, 1)


class PoseMetricEvaluator:
    def __init__(self, body_model_root: str | Path, device: torch.device, coordinate_mode: str) -> None:
        root = Path(body_model_root)
        self.body_model = build_body_model(root, device)
        regressor = torch.from_numpy(np.load(root / "J_regressor_h36m.npy"))[H36M_TO_J14]
        self.regressor = regressor.unsqueeze(0).float().to(device)
        self.coordinate_mode = coordinate_mode

    def _joints(self, pose_6d: torch.Tensor, trans: torch.Tensor, betas: torch.Tensor):
        aa = matrix_to_axis_angle(rotation_6d_to_matrix(pose_6d)).reshape(-1, 72)
        out = self.body_model.get_output(body_pose=aa[:, 3:], global_orient=aa[:, :3], betas=betas, transl=trans)
        return torch.matmul(self.regressor, out.vertices)

    @torch.no_grad()
    def per_frame(self, pred_pose, target_pose, pred_trans, target_trans, betas):
        """Inputs flattened over valid frames: pose [N,24,6], trans [N,3], betas [N,10]. Returns 3 x [N] (mm)."""
        pred_joints = self._joints(pred_pose, pred_trans, betas)
        target_joints = self._joints(target_pose, target_trans, betas)
        # World joints: translation re-expressed in meters on every axis.
        pred_world = pred_joints + (translation_to_meters(pred_trans, self.coordinate_mode) - pred_trans).unsqueeze(1)
        target_world = target_joints + (translation_to_meters(target_trans, self.coordinate_mode) - target_trans).unsqueeze(1)
        w_mpjpe = torch.linalg.vector_norm(pred_world - target_world, dim=-1).mean(-1) * 1000.0

        pred_local = pred_joints - pred_joints[:, PELVIS_J14].mean(dim=1, keepdim=True)
        target_local = target_joints - target_joints[:, PELVIS_J14].mean(dim=1, keepdim=True)
        mpjpe = torch.linalg.vector_norm(pred_local - target_local, dim=-1).mean(-1) * 1000.0
        pa_mpjpe = torch.linalg.vector_norm(similarity_align(pred_local, target_local) - target_local, dim=-1).mean(-1) * 1000.0
        return mpjpe, pa_mpjpe, w_mpjpe


@torch.no_grad()
def pose_metrics_by_scene(
    evaluator: PoseMetricEvaluator,
    pred_pose: torch.Tensor,
    target_pose: torch.Tensor,
    pred_trans: torch.Tensor,
    target_trans: torch.Tensor,
    betas: torch.Tensor,
    invalid_mask: Optional[torch.Tensor],
    chunk_size: int = 128,
) -> Dict[str, torch.Tensor]:
    """Per-scene MPJPE / PA-MPJPE / W-MPJPE averaged over valid (player, frame) entries.

    pred_pose/target_pose: [B, P, T, 24, 6]; trans: [B, P, T, 3] (raw dataset units); betas [B, P, T, 10].
    """
    b, p, t = pred_pose.shape[:3]
    device = pred_pose.device
    valid = torch.ones(b, p, t, dtype=torch.bool, device=device) if invalid_mask is None else ~invalid_mask.bool()
    flat_valid = valid.reshape(-1)
    scene_ids = torch.arange(b, device=device)[:, None, None].expand(b, p, t).reshape(-1)[flat_valid]
    tensors = [
        pred_pose.reshape(-1, 24, 6)[flat_valid],
        target_pose.reshape(-1, 24, 6)[flat_valid],
        pred_trans.reshape(-1, 3)[flat_valid],
        target_trans.reshape(-1, 3)[flat_valid],
        betas.reshape(-1, 10)[flat_valid],
    ]
    sums = [torch.zeros(b, device=device) for _ in range(3)]
    counts = torch.zeros(b, device=device)
    for start in range(0, tensors[0].shape[0], chunk_size):
        chunk = [x[start:start + chunk_size] for x in tensors]
        ids = scene_ids[start:start + chunk_size]
        for total, values in zip(sums, evaluator.per_frame(*chunk)):
            total.scatter_add_(0, ids, values)
        counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=counts.dtype))
    denom = counts.clamp_min(1)
    return {
        "mpjpe_mm": sums[0] / denom,
        "pa_mpjpe_mm": sums[1] / denom,
        "w_mpjpe_mm": sums[2] / denom,
        "num_valid_frames": counts,
    }


def displacement_metrics_by_scene(
    pred_trans: torch.Tensor,
    target_trans: torch.Tensor,
    invalid_mask: Optional[torch.Tensor],
    coordinate_mode: str,
) -> Dict[str, torch.Tensor]:
    """Per-scene ADE (mean over valid frames) and FDE (mean over players of the last valid frame), meters."""
    distance = torch.linalg.vector_norm(translation_to_meters(pred_trans - target_trans, coordinate_mode), dim=-1)
    valid = torch.ones_like(distance, dtype=torch.bool) if invalid_mask is None else ~invalid_mask.bool()
    b = distance.shape[0]
    ade = torch.zeros(b, device=distance.device)
    fde = torch.zeros(b, device=distance.device)
    for i in range(b):
        values = distance[i][valid[i]]
        if values.numel():
            ade[i] = values.mean()
        finals = []
        for trajectory, trajectory_valid in zip(distance[i], valid[i]):
            idx = torch.nonzero(trajectory_valid, as_tuple=False).flatten()
            if idx.numel():
                finals.append(trajectory[idx[-1]])
        if finals:
            fde[i] = torch.stack(finals).mean()
    return {"ade_m": ade, "fde_m": fde}


@torch.no_grad()
def keypoint_metrics_by_scene(
    pred_rel: torch.Tensor,
    pred_trans: torch.Tensor,
    target_rel: torch.Tensor,
    target_trans: torch.Tensor,
    invalid_mask: Optional[torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Per-scene metrics for keypoint datasets (meters in; mm / m out).

    pred_rel/target_rel: ``[B, P, T, J*3]`` pelvis-relative joints; pred_trans/target_trans:
    ``[B, P, T, 3]`` pelvis positions. MPJPE is measured on pelvis-relative joints, PA-MPJPE after
    per-frame Procrustes alignment of those, W-MPJPE on world joints.
    """
    b, p, t = pred_trans.shape[:3]
    device = pred_trans.device
    valid = torch.ones(b, p, t, dtype=torch.bool, device=device) if invalid_mask is None else ~invalid_mask.bool()
    flat_valid = valid.reshape(-1)
    scene_ids = torch.arange(b, device=device)[:, None, None].expand(b, p, t).reshape(-1)[flat_valid]
    pred_world = pred_rel.reshape(b, p, t, -1, 3) + pred_trans.unsqueeze(3)
    target_world = target_rel.reshape(b, p, t, -1, 3) + target_trans.unsqueeze(3)
    j = pred_world.shape[3]
    pred_world = pred_world.reshape(-1, j, 3)[flat_valid].float()
    target_world = target_world.reshape(-1, j, 3)[flat_valid].float()
    pred_local = pred_world - pred_world[:, :1]
    target_local = target_world - target_world[:, :1]
    per_frame = (
        torch.linalg.vector_norm(pred_local - target_local, dim=-1).mean(-1) * 1000.0,
        torch.linalg.vector_norm(similarity_align(pred_local, target_local) - target_local, dim=-1).mean(-1) * 1000.0,
        torch.linalg.vector_norm(pred_world - target_world, dim=-1).mean(-1) * 1000.0,
    )
    sums = [torch.zeros(b, device=device).scatter_add_(0, scene_ids, v) for v in per_frame]
    counts = torch.zeros(b, device=device).scatter_add_(0, scene_ids, torch.ones_like(per_frame[0]))
    denom = counts.clamp_min(1)
    return {
        "mpjpe_mm": sums[0] / denom,
        "pa_mpjpe_mm": sums[1] / denom,
        "w_mpjpe_mm": sums[2] / denom,
        "num_valid_frames": counts,
        **displacement_metrics_by_scene(pred_trans, target_trans, invalid_mask, "meters"),
    }


def path_length_m(trans: torch.Tensor, invalid_mask: torch.Tensor, coordinate_mode: str) -> torch.Tensor:
    """Root path length ``[B, P]`` in meters over consecutive valid frames of ``trans [B, P, T, 3]``."""
    step = torch.linalg.vector_norm(translation_to_meters(trans[:, :, 1:] - trans[:, :, :-1], coordinate_mode), dim=-1)
    valid = ~invalid_mask[:, :, 1:].bool() & ~invalid_mask[:, :, :-1].bool()
    return (step * valid).sum(dim=-1)
