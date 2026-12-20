"""Run DreamTeam4D on a loader batch and read out the representations used by the analyses."""

from __future__ import annotations

from typing import Any, Dict

import torch

from ..data import prepare_batch


def memory_mean(enc: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Per-player mean of the decoder memory: the ``C`` pooled temporal tokens plus the
    summary token, averaged over the tokens the decoder's key-padding mask keeps. ``[B, P, H]``."""
    memory, summary = enc["memory"], enc["summary"]  # [B,P,C,H], [B,P,H]
    b, p = memory.shape[:2]
    tokens = torch.cat([memory, summary.unsqueeze(2)], dim=2)
    if enc["memory_invalid"] is None:
        keep = torch.ones(tokens.shape[:3], dtype=torch.bool, device=tokens.device)
    else:
        keep = ~torch.cat([enc["memory_invalid"].reshape(b, p, -1), enc["player_mask"].reshape(b, p, 1)], dim=2).bool()
    w = keep.unsqueeze(-1).to(tokens.dtype)
    return (tokens * w).sum(dim=2) / w.sum(dim=2).clamp_min(1.0)


@torch.no_grad()
def forecast_with_embeddings(model, batch: Dict[str, Any], cfg: dict, device: torch.device) -> Dict[str, torch.Tensor]:
    """Forecast the future window (latent = prior mean) and collect per-player embeddings.

    Returns:
        forecast        ``[B, P, T_fut, 147]`` in the normalized feature space.
        decoder_state   ``[B, P, H]`` regressor-head output at the last forecast step (the
                        state that produces the final pose / translation update).
        memory_mean     ``[B, P, H]`` mean of the encoder memory the decoder attends to.
    """
    inputs = {k: v.to(device) for k, v in prepare_batch(batch, cfg).items()}
    motion, invalid = inputs["motion"], inputs["invalid_mask"].bool()
    states = []
    handle = model.regressor_head.register_forward_hook(lambda _m, _a, out: states.append(out))
    try:
        enc = model.encode(motion, invalid, inputs["gaze_direction"], inputs["gaze_invalid_mask"].bool())
        forecast, _ = model.decode(motion, invalid, enc)
    finally:
        handle.remove()
    b, p = motion.shape[:2]
    if len(states) != forecast.shape[2]:
        raise RuntimeError(f"regressor head ran {len(states)} times for {forecast.shape[2]} forecast steps")
    return {
        "forecast": forecast,
        "decoder_state": states[-1].reshape(b, p, -1),
        "memory_mean": memory_mean(enc),
    }


def load_forecaster(cfg: dict, checkpoint, device: torch.device):
    """Frozen DreamTeam4D forecaster in eval mode."""
    from .. import build_model, load_weights

    model = build_model(cfg)
    load_weights(model, checkpoint)
    model.to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def seed_everything(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
