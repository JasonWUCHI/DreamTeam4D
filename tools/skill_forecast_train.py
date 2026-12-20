"""Train and evaluate the forecast-based skill classifier.

Needs the cached forecasts of the NBA-only and NCAA-only forecasters
(``tools/skill_forecast_cache.py``). Trains on the train clips of the skill split,
keeps the checkpoint with the lowest validation BCE, and reports on test the accuracy of
"p(NCAA) >= 0.5 => NCAA" and the AUC.

Example:
    python tools/skill_forecast_train.py --config configs/basket.yaml \
        --nba-forecasts outputs/skill_forecasts/NBA --ncaa-forecasts outputs/skill_forecasts/NCAA \
        --work-dir outputs/skill_forecast
    # evaluate a trained classifier only
    python tools/skill_forecast_train.py ... --eval-only --classifier outputs/skill_forecast/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dreamteam4d import load_config  # noqa: E402
from dreamteam4d.analysis import seed_everything  # noqa: E402
from dreamteam4d.analysis.skill import (  # noqa: E402
    ForecastContrastClassifier,
    ForecastContrastDataset,
    batch_to,
    roc_auc,
)
from dreamteam4d.data import BasketDataset  # noqa: E402


def make_dataset(cfg: dict, split: str, args) -> ForecastContrastDataset:
    data = cfg["data"]
    clips = BasketDataset(
        data_root=cfg["paths"]["data_root"],
        mode=split,
        split_file=cfg["analysis"]["skill_split"],
        max_players=int(cfg["dataset"]["max_players"]),
        window_length=int(data["window_length"]),
        use_universal_beta=bool(data.get("use_universal_beta", True)),
        canonicalize_side_left=bool(data.get("canonicalize_side_left", True)),
        random_mirror_probability=0.0,
        court_length=float(data.get("court_length", 94.0)),
        court_width=float(data.get("court_width", 50.0)),
        side_threshold=float(data.get("side_threshold", 0.65)),
        side_margin=float(data.get("side_margin", 8.0)),
        include_gaze_direction=False,
    )
    return ForecastContrastDataset(clips, cfg, {"NBA": args.nba_forecasts, "NCAA": args.ncaa_forecasts})


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    logits, labels, names = [], [], []
    for batch in loader:
        inputs, label = batch_to(batch, device)
        logits.append(model(**inputs))
        labels.append(label)
        names.extend(batch["video_name"])
    logits, labels = torch.cat(logits), torch.cat(labels)
    return {
        "bce": float(F.binary_cross_entropy_with_logits(logits, labels.float())),
        "acc": float(((logits >= 0).long() == labels).float().mean()),
        "auc": roc_auc(logits.tolist(), labels.tolist()),
        "num_clips": len(names),
        "logits": dict(zip(names, logits.tolist())),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--nba-forecasts", type=Path, required=True, help="cached NBA-only forecaster outputs")
    ap.add_argument("--ncaa-forecasts", type=Path, required=True, help="cached NCAA-only forecaster outputs")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train-batches", type=int, default=0, help="debug: batches per epoch")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--classifier", type=Path, default=None, help="checkpoint for --eval-only")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed_everything(args.seed)
    device = torch.device(args.device)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    loader = lambda split, train=False: DataLoader(  # noqa: E731
        make_dataset(cfg, split, args), batch_size=args.batch_size, shuffle=train, drop_last=train,
        num_workers=args.num_workers,
    )
    best_path = args.work_dir / "best.pt"

    if not args.eval_only:
        train_loader, val_loader = loader("train", train=True), loader("val")
        model = ForecastContrastClassifier(future_steps=int(cfg["data"]["window_length"]) - int(cfg["data"]["input_steps"]))
        model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        best_bce, history = float("inf"), []
        for epoch in range(args.epochs):
            model.train()
            running, n = 0.0, 0
            for i, batch in enumerate(train_loader):
                if args.max_train_batches and i >= args.max_train_batches:
                    break
                inputs, label = batch_to(batch, device)
                loss = F.binary_cross_entropy_with_logits(model(**inputs), label.float())
                opt.zero_grad()
                loss.backward()
                if args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                opt.step()
                running, n = running + float(loss), n + 1
            val = evaluate(model, val_loader, device)
            history.append({"epoch": epoch, "train_bce": running / max(1, n), "val_bce": val["bce"], "val_acc": val["acc"]})
            print(f"epoch {epoch:3d} | train BCE {running / max(1, n):.4f} | val BCE {val['bce']:.4f} "
                  f"acc {val['acc']:.4f} auc {val['auc']:.4f}", flush=True)
            if val["bce"] < best_bce:
                best_bce = val["bce"]
                model.save(best_path, epoch=epoch, val_bce=val["bce"], val_acc=val["acc"])
        (args.work_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    path = args.classifier or best_path
    model = ForecastContrastClassifier.load(path, map_location=device).to(device)
    test = evaluate(model, loader("test"), device)
    (args.work_dir / "test_logits.json").write_text(json.dumps(test.pop("logits"), indent=2), encoding="utf-8")
    result = {"classifier": str(path), "test": test}
    print(json.dumps(result, indent=2))
    (args.work_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
