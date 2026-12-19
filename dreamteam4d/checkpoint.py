"""Checkpoint loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch


def _extract_state_dict(payload: Any) -> Dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if isinstance(payload.get(key), dict):
                return payload[key]
    if isinstance(payload, dict) and all(torch.is_tensor(v) for v in payload.values()):
        return payload
    raise ValueError("Could not find a model state dict in the checkpoint")


def clean_state_dict(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Strip wrapper prefixes and empty bookkeeping buffers left by training runs."""
    cleaned = {}
    for key, value in state.items():
        for prefix in ("module.", "model."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        if key.endswith("_marker") and value.numel() == 0:
            continue
        cleaned[key] = value
    return cleaned


def load_weights(model: torch.nn.Module, path: str | Path, strict: bool = True) -> Dict[str, Any]:
    """Load weights into ``model``; returns the raw checkpoint payload."""
    payload = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=False)
    model.load_state_dict(clean_state_dict(_extract_state_dict(payload)), strict=strict)
    return payload if isinstance(payload, dict) else {}
