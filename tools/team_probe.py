"""Linear probe for team assignment on frozen DreamTeam4D embeddings.

1. Extract each player's ``memory_mean`` embedding (mean of the encoder memory the
   decoder attends to) on train / val / test, together with the team labels of the
   future window.
2. Fit a low-rank bilinear probe on train, select it by validation pair accuracy, and
   report the team metrics on test.

Example:
    python tools/team_probe.py --config configs/basket.yaml \
        --checkpoint checkpoints/dreamteam4d_basket.pt --work-dir outputs/team_probe_basket
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dreamteam4d import load_config  # noqa: E402
from dreamteam4d.analysis import forecast_with_embeddings, load_forecaster  # noqa: E402
from dreamteam4d.analysis.team import (  # noqa: E402
    BilinearProbe,
    PairwiseAccumulator,
    future_team_valid,
    same_team_pair_loss,
    team_metrics,
)
from dreamteam4d.data import build_dataloader  # noqa: E402

SPLITS = ("train", "val", "test")


@torch.no_grad()
def extract(cfg, args, device) -> None:
    model = load_forecaster(cfg, args.checkpoint, device)
    batch_size = args.batch_size or int(cfg.get("analysis", {}).get("team_batch_size", cfg["data"]["batch_size"]))
    for split in SPLITS:
        path = args.work_dir / f"emb_{split}.pt"
        if path.is_file() and not args.force:
            continue
        torch.manual_seed(0)
        loader = build_dataloader(cfg, split, batch_size, args.num_workers, team_labels=True)
        emb, team_ids, team_valid = [], [], []
        for i, batch in enumerate(loader):
            if args.max_batches and i >= args.max_batches:
                break
            emb.append(forecast_with_embeddings(model, batch, cfg, device)["memory_mean"].half().cpu())
            team_ids.append(batch["team_ids"].long())
            team_valid.append(future_team_valid(batch, cfg))
            if (i + 1) % 100 == 0:
                print(f"[{split}] {i + 1}/{len(loader)} batches", flush=True)
        torch.save({"emb": torch.cat(emb), "team_ids": torch.cat(team_ids), "team_valid": torch.cat(team_valid)}, path)
        print(f"wrote {path}")


def _load(path: Path, device) -> dict:
    d = torch.load(path, map_location="cpu", weights_only=False)
    valid = d["team_valid"].bool()
    emb = torch.nan_to_num(d["emb"].float())
    emb[~valid] = 0.0
    return {"emb": emb.to(device), "team_ids": d["team_ids"].to(device), "team_valid": valid.to(device)}


def _batches(data: dict, bs: int, shuffle: bool):
    n = data["emb"].shape[0]
    order = torch.randperm(n) if shuffle else torch.arange(n)
    for s in range(0, n, bs):
        idx = order[s:s + bs].to(data["emb"].device)
        yield data["emb"][idx], data["team_ids"][idx], data["team_valid"][idx]


def fit(args, device) -> dict:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train, val, test = (_load(args.work_dir / f"emb_{s}.pt", device) for s in SPLITS)
    probe = BilinearProbe(train["emb"].shape[-1], rank=args.rank).to(device)
    probe.fit_standardizer(train["emb"], train["team_valid"] & train["team_ids"].ge(0))
    opt = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_acc, best_epoch, best_state = -1.0, -1, None
    for epoch in range(args.epochs):
        probe.train()
        for emb, team_ids, team_valid in _batches(train, args.probe_batch_size, shuffle=True):
            loss = same_team_pair_loss(probe(emb), team_ids, team_valid)
            opt.zero_grad()
            loss.backward()
            opt.step()
        probe.eval()
        acc = PairwiseAccumulator()
        with torch.no_grad():
            for emb, team_ids, team_valid in _batches(val, args.probe_batch_size, shuffle=False):
                acc.update(probe(emb), team_ids, team_valid)
        val_acc = acc.result()["pair_acc"]
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = {k: v.detach().clone() for k, v in probe.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break

    probe.load_state_dict(best_state)
    probe.eval()
    torch.save({"state_dict": best_state, "dim": probe.dim, "rank": probe.rank}, args.work_dir / "probe.pt")
    with torch.no_grad():
        test_metrics = team_metrics((probe(e), t, v) for e, t, v in _batches(test, args.probe_batch_size, shuffle=False))
    return {"val_pair_acc": best_acc, "best_epoch": best_epoch, "test": test_metrics}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True, help="DreamTeam4D checkpoint")
    ap.add_argument("--work-dir", type=Path, required=True, help="embeddings, probe and results go here")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--batch-size", type=int, default=None, help="extraction batch size")
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--max-batches", type=int, default=0, help="debug: batches per split")
    ap.add_argument("--force", action="store_true", help="re-extract embeddings")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--probe-batch-size", type=int, default=256, help="clips per probe step")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    device = torch.device(args.device)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    extract(cfg, args, device)
    result = {"dataset": cfg["dataset"]["name"], **fit(args, device)}
    print(json.dumps(result, indent=2))
    (args.work_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
