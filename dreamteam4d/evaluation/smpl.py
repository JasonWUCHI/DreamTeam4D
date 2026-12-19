"""SMPL body model wrapper used for joint-based metrics (adapted from WHAM)."""

from __future__ import annotations

import contextlib
import inspect
import os
from collections import namedtuple
from pathlib import Path

import numpy as np
import torch

# smplx / chumpy still reference a few APIs removed from recent Python / NumPy.
if not hasattr(inspect, "getargspec"):
    _ArgSpec = namedtuple("ArgSpec", "args varargs keywords defaults")

    def _getargspec(function):
        spec = inspect.getfullargspec(function)
        return _ArgSpec(spec.args, spec.varargs, spec.varkw, spec.defaults)

    inspect.getargspec = _getargspec  # type: ignore[attr-defined]
for _alias, _value in {"bool": bool, "int": int, "float": float, "complex": complex, "object": object, "str": str, "unicode": str}.items():
    if not hasattr(np, _alias):
        setattr(np, _alias, _value)

from smplx import SMPL as _SMPL  # noqa: E402
from smplx.lbs import vertices2joints  # noqa: E402
from smplx.utils import SMPLOutput  # noqa: E402


class SMPL(_SMPL):
    """SMPL whose outputs are re-centered so the hip midpoint sits at ``transl`` (WHAM convention)."""

    def __init__(self, body_model_root: str | Path, **kwargs) -> None:
        root = Path(body_model_root)
        with open(os.devnull, "w", encoding="utf-8") as sink, contextlib.redirect_stdout(sink):
            super().__init__(model_path=str(root / "smpl"), **kwargs)
        self.register_buffer("J_regressor_wham", torch.from_numpy(np.load(root / "J_regressor_wham.npy")).float())
        self.register_buffer("J_regressor_feet", torch.from_numpy(np.load(root / "J_regressor_feet.npy")).float())

    def get_output(self, *args, **kwargs) -> SMPLOutput:
        kwargs["get_skin"] = True
        output = super().forward(*args, **kwargs)
        joints = vertices2joints(self.J_regressor_wham, output.vertices)
        offset = joints[..., [11, 12], :].mean(-2)
        if "transl" in kwargs:
            offset = offset - kwargs["transl"]
        return SMPLOutput(
            vertices=output.vertices - offset.unsqueeze(-2),
            global_orient=output.global_orient,
            body_pose=output.body_pose,
            joints=joints - offset.unsqueeze(-2),
            betas=output.betas,
            full_pose=output.full_pose,
        )


def build_body_model(body_model_root: str | Path, device: str | torch.device, batch_size: int = 1) -> SMPL:
    model = SMPL(body_model_root, gender="neutral", batch_size=batch_size, create_transl=False)
    return model.to(device)
