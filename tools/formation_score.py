"""Group formation scores of DreamTeam4D forecasts.

Forecasts every window of a split and compares the forecast with the real future on
formation change accuracy and movement direction similarity (see
``dreamteam4d/analysis/formation.py``). Scores can also be computed for forecasts saved
elsewhere, given as an ``.npz`` with ``real_trans [S,P,2T,3]``, ``real_invalid [S,P,2T]``
and ``pred_trans [S,P,T,3]`` (``--predictions``).

Example:
    python tools/formation_score.py --config configs/basket.yaml \
        --checkpoint checkpoints/dreamteam4d_basket.pt --split test --save outputs/formation_basket.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dreamteam4d import load_config  # noqa: E402
from dreamteam4d.analysis import forecast_with_embeddings, load_forecaster, seed_everything  # noqa: E402
from dreamteam4d.analysis.formation import score_scenes  # noqa: E402
from dreamteam4d.data import build_dataloader, denormalize_translation  # noqa: E402


@torch.no_grad()
def collect(cfg, args, device) -> dict:
    model = load_forecaster(cfg, args.checkpoint, device)
    loader = build_dataloader(cfg, args.split, args.batch_size, args.num_workers)
    observed = int(cfg["data"]["input_steps"])
    future = int(cfg["data"]["window_length"]) - observed
    real, invalid, pred = [], [], []
    for i, batch in enumerate(loader):
        if args.max_batches and i >= args.max_batches:
            break
        forecast = forecast_with_embeddings(model, batch, cfg, device)["forecast"]
        pred.append(denormalize_translation(forecast[..., -3:], cfg).float().cpu().numpy())
        window = slice(observed - future, observed + future)
        real.append(batch["trans_world"][:, :, window].numpy())
        invalid.append(batch["invalid_mask"][:, :, window].numpy().astype(bool))
    return {"real_trans": np.concatenate(real), "real_invalid": np.concatenate(invalid), "pred_trans": np.concatenate(pred)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=None, help="DreamTeam4D checkpoint")
    ap.add_argument("--predictions", type=Path, default=None, help="score saved arrays instead of forecasting")
    ap.add_argument("--split", choices=("val", "test"), default="test")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--fps", type=float, default=None, help="default: analysis.fps")
    ap.add_argument("--unit-scale", type=float, default=None, help="translation unit -> meters; default: analysis.unit_scale")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--max-batches", type=int, default=0, help="debug: stop after this many batches")
    ap.add_argument("--save", type=Path, default=None, help="save the collected arrays as .npz")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if (args.checkpoint is None) == (args.predictions is None):
        ap.error("give exactly one of --checkpoint and --predictions")

    cfg = load_config(args.config, args.overrides)
    analysis = cfg.get("analysis", {})
    fps = args.fps or float(analysis.get("fps", 25))
    unit_scale = args.unit_scale or float(analysis.get("unit_scale", 1.0))
    if args.predictions is not None:
        arrays = dict(np.load(args.predictions))
    else:
        seed_everything(42)
        arrays = collect(cfg, args, torch.device(args.device))
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.save, **arrays)
    scores = score_scenes(arrays["real_trans"], arrays["real_invalid"], arrays["pred_trans"], fps=fps, unit_scale=unit_scale)
    print(json.dumps({"dataset": cfg["dataset"]["name"], "split": args.split, "fps": fps,
                      "unit_scale": unit_scale, **scores}, indent=2))


if __name__ == "__main__":
    main()
