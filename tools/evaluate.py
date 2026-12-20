"""Evaluate a DreamTeam4D checkpoint on the validation or test split.

Example:
    python tools/evaluate.py --config configs/basket.yaml \
        --checkpoint checkpoints/dreamteam4d_basket.pt --split test
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dreamteam4d import build_model, load_config, load_weights  # noqa: E402
from dreamteam4d.data import build_dataloader  # noqa: E402
from dreamteam4d.evaluation import evaluate  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="Override a config entry, e.g. --set paths.wham_root=/data/basket/motion")
    parser.add_argument("--active-player-mask", action="store_true",
                        help="Score only players with >=1 valid observed and >=1 valid future frame.")
    parser.add_argument("--min-path-length", type=float, default=0.0, metavar="M",
                        help="Score only players whose root travels >= M meters over the window (HiK: 1.5).")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=0, help="Debug: stop after this many batches.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Write evaluation.json and per_sample_metrics.csv here.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = load_config(args.config, args.overrides)
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    model = build_model(cfg).to(device)
    load_weights(model, args.checkpoint)

    loader = build_dataloader(cfg, args.split, args.batch_size, args.num_workers)
    metrics, records = evaluate(
        model, loader, cfg, device,
        active_player_mask=args.active_player_mask,
        min_path_length=args.min_path_length,
        max_batches=args.max_batches,
        seed=args.seed,
    )
    result = {
        "checkpoint": str(args.checkpoint),
        "dataset": cfg["dataset"]["name"],
        "split": args.split,
        "active_player_mask": args.active_player_mask,
        "min_path_length": args.min_path_length,
        "num_samples": len(records),
        "metrics": metrics,
    }
    print(json.dumps(result, indent=2))

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        with (args.output_dir / "per_sample_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
