"""Cache one league-specific DreamTeam4D forecaster's forecasts on the skill split.

The forecast-based skill classifier compares two forecasters, one trained on NBA clips
only and one on NCAA clips only (``analysis.skill_forecaster_splits``; both are disjoint
from the classifier's clips). Run this once per forecaster; each clip of the classifier
split gets ``<out-dir>/<shot>.npz`` with ``forecast [P, 50, 147]``.

Example:
    python tools/skill_forecast_cache.py --config configs/basket.yaml \
        --checkpoint checkpoints/dreamteam4d_basket_nba.pt --out-dir outputs/skill_forecasts/NBA
    python tools/skill_forecast_cache.py --config configs/basket.yaml \
        --checkpoint checkpoints/dreamteam4d_basket_ncaa.pt --out-dir outputs/skill_forecasts/NCAA
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dreamteam4d import load_config  # noqa: E402
from dreamteam4d.analysis import forecast_with_embeddings, load_forecaster  # noqa: E402
from dreamteam4d.data import build_dataloader  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True, help="league-specific DreamTeam4D checkpoint")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--max-batches", type=int, default=0, help="debug: batches per split")
    ap.add_argument("--force", action="store_true", help="overwrite cached clips")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = load_config(args.config, ["data.random_mirror_probability=0.0", *args.overrides])
    device = torch.device(args.device)
    model = load_forecaster(cfg, args.checkpoint, device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        loader = build_dataloader(cfg, split, args.batch_size, args.num_workers,
                                  split_file=cfg["analysis"]["skill_split"], ordered=True)
        written = 0
        for i, batch in enumerate(loader):
            if args.max_batches and i >= args.max_batches:
                break
            names = list(batch["video_name"])
            todo = [j for j, name in enumerate(names) if args.force or not (args.out_dir / f"{name}.npz").is_file()]
            if not todo:
                continue
            forecast = forecast_with_embeddings(model, batch, cfg, device)["forecast"].float().cpu().numpy()
            for j in todo:
                np.savez_compressed(args.out_dir / f"{names[j]}.npz", forecast=forecast[j])
                written += 1
        print(f"[{split}] wrote {written} forecasts to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
