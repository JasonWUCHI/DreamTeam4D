"""Team assignment from DreamTeam4D forecasts.

DreamTeam4D forecasts the 2 s future of every clip; the frozen team classifier
(``tools/team_classifier_train.py``) predicts same-team relations from the forecast, and
the relations are scored against the team labels. The same classifier applied to the
real future is reported alongside as a reference.

Example:
    python tools/team_from_forecast.py --config configs/basket.yaml \
        --checkpoint checkpoints/dreamteam4d_basket.pt \
        --classifier checkpoints/team_classifier_basket.pt --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dreamteam4d import load_config  # noqa: E402
from dreamteam4d.analysis import forecast_with_embeddings, load_forecaster, seed_everything  # noqa: E402
from dreamteam4d.analysis.team import (  # noqa: E402
    PairwiseAccumulator,
    TeamAssignmentAccumulator,
    TeamPairClassifier,
    forecast_inputs,
    segment_inputs,
)
from dreamteam4d.data import build_dataloader  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True, help="DreamTeam4D checkpoint")
    ap.add_argument("--classifier", type=Path, required=True, help="team classifier checkpoint")
    ap.add_argument("--split", choices=("val", "test"), default="test")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--batch-size", type=int, default=None, help="default: analysis.team_batch_size")
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--max-batches", type=int, default=0, help="debug: stop after this many batches")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--output", type=Path, default=None, help="write the metrics here as JSON")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed_everything(42)
    device = torch.device(args.device)
    forecaster = load_forecaster(cfg, args.checkpoint, device)
    classifier = TeamPairClassifier.load(args.classifier, map_location=device).to(device).eval()
    batch_size = args.batch_size or int(cfg.get("analysis", {}).get("team_batch_size", cfg["data"]["batch_size"]))
    loader = build_dataloader(cfg, args.split, batch_size, args.num_workers, team_labels=True)
    observed = int(cfg["data"]["input_steps"])

    acc = {k: (PairwiseAccumulator(), TeamAssignmentAccumulator()) for k in ("forecast", "real_future")}
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if args.max_batches and i >= args.max_batches:
                break
            forecast = forecast_with_embeddings(forecaster, batch, cfg, device)["forecast"]
            gt = {k: batch[k].to(device) for k in ("pose_world_6d", "trans_world", "invalid_mask", "team_ids",
                                                     "team_valid_mask")}
            for key, inputs in (("forecast", forecast_inputs(forecast, gt, cfg)),
                                ("real_future", segment_inputs(gt, cfg, observed))):
                feat, invalid, team_ids, team_valid = inputs
                logits = classifier(feat, invalid)
                for accumulator in acc[key]:
                    accumulator.update(logits, team_ids, team_valid)
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(loader)} batches", flush=True)

    result = {
        "dataset": cfg["dataset"]["name"],
        "split": args.split,
        **{key: {**teams.result(), **pairs.result()} for key, (pairs, teams) in acc.items()},
    }
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
