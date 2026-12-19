"""YAML config loading with ``key.sub=value`` command-line overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Iterable

import yaml


def apply_overrides(cfg: dict, overrides: Iterable[str]) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"Override must look like key.sub=value, got {item!r}")
        node = cfg
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = apply_overrides(cfg, overrides)
    data = cfg["data"]
    if int(data["input_steps"]) >= int(data["window_length"]):
        raise ValueError("data.input_steps must be smaller than data.window_length")
    return cfg


def forecast_steps(cfg: dict) -> tuple[int, int]:
    """(observed, future) frame counts."""
    observed = int(cfg["data"]["input_steps"])
    return observed, int(cfg["data"]["window_length"]) - observed
