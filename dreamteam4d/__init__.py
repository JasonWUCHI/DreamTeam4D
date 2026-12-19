"""DreamTeam4D: Collaborative Motion Understanding via Forecasting."""

from .checkpoint import load_weights
from .config import forecast_steps, load_config
from .model import DreamTeam4D


def build_model(cfg: dict) -> DreamTeam4D:
    observed, future = forecast_steps(cfg)
    return DreamTeam4D.from_config(cfg["model"], input_steps=observed, future_steps=future)


__all__ = ["DreamTeam4D", "build_model", "forecast_steps", "load_config", "load_weights"]
__version__ = "0.1.0"
