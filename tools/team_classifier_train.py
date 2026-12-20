"""Train the pairwise team-assignment classifier on ground-truth motion.

Each training batch uses a random 2 s segment of the 8 s window; the checkpoint is
selected by validation pair accuracy on the future window (the frames DreamTeam4D
forecasts), which is where the classifier is applied later.

Example:
    python tools/team_classifier_train.py --config configs/basket.yaml \
        --out checkpoints/team_classifier_basket.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dreamteam4d import load_config  # noqa: E402
from dreamteam4d.analysis import seed_everything  # noqa: E402
from dreamteam4d.analysis.team import (  # noqa: E402
    PairwiseAccumulator,
    TeamPairClassifier,
    same_team_pair_loss,
    sample_segment_start,
    segment_inputs,
)
from dreamteam4d.data import build_dataloader  # noqa: E402

_KEYS = ("pose_world_6d", "trans_world", "invalid_mask", "team_ids", "team_valid_mask")


def _to(batch: dict, device) -> dict:
    return {k: batch[k].to(device) for k in _KEYS}


@torch.no_grad()
def evaluate(model, loader, cfg, device, limit=None) -> dict:
    model.eval()
    acc = PairwiseAccumulator()
    start = int(cfg["data"]["input_steps"])
    for i, batch in enumerate(loader):
        if limit and i >= limit:
            break
        feat, invalid, team_ids, team_valid = segment_inputs(_to(batch, device), cfg, start)
        acc.update(model(feat, invalid), team_ids, team_valid)
    return acc.result()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output checkpoint")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=None, help="default: analysis.team_batch_size")
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit-train", type=int, default=0, help="debug: train batches per epoch")
    ap.add_argument("--limit-val", type=int, default=0, help="debug: validation batches")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed_everything(args.seed)
    device = torch.device(args.device)
    batch_size = args.batch_size or int(cfg.get("analysis", {}).get("team_batch_size", cfg["data"]["batch_size"]))
    train_loader = build_dataloader(cfg, "train", batch_size, args.num_workers, team_labels=True)
    val_loader = build_dataloader(cfg, "val", batch_size, args.num_workers, team_labels=True)

    model = TeamPairClassifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    best_acc, best_epoch = -1.0, -1
    for epoch in range(args.epochs):
        model.train()
        t0, running, n = time.time(), 0.0, 0
        for i, batch in enumerate(train_loader):
            if args.limit_train and i >= args.limit_train:
                break
            batch = _to(batch, device)
            feat, invalid, team_ids, team_valid = segment_inputs(batch, cfg, sample_segment_start(batch, cfg))
            loss = same_team_pair_loss(model(feat, invalid), team_ids, team_valid)
            opt.zero_grad()
            loss.backward()
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            opt.step()
            running, n = running + float(loss), n + 1
        val = evaluate(model, val_loader, cfg, device, args.limit_val)
        print(f"epoch {epoch:3d} | train loss {running / max(1, n):.4f} | val pair acc {val['pair_acc']:.4f} "
              f"({val['num_pairs']} pairs) | {time.time() - t0:.0f}s", flush=True)
        if val["pair_acc"] > best_acc:
            best_acc, best_epoch = val["pair_acc"], epoch
            model.save(args.out, epoch=epoch, val=val)
        elif epoch - best_epoch >= args.patience:
            break
    print(f"best val pair acc {best_acc:.4f} at epoch {best_epoch} -> {args.out}")


if __name__ == "__main__":
    main()
