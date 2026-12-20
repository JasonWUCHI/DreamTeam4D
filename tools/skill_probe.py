"""Linear probe for skill (NBA vs NCAA) on frozen DreamTeam4D embeddings.

1. On the skill split (``analysis.skill_split``), extract each player's
   ``decoder_state`` embedding: the decoder state that produces the last forecast frame.
2. Fit a clip-level linear probe (mean over players with at least one observed frame)
   on train, select it by validation AUC, and report on test the AUC and the accuracy at
   logit 0 and at the accuracy-maximizing validation threshold.

Example:
    python tools/skill_probe.py --config configs/basket.yaml \
        --checkpoint checkpoints/dreamteam4d_basket.pt --work-dir outputs/skill_probe
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dreamteam4d import load_config  # noqa: E402
from dreamteam4d.analysis import forecast_with_embeddings, load_forecaster  # noqa: E402
from dreamteam4d.analysis.skill import (  # noqa: E402
    LEAGUE_LABEL,
    ClipLinearProbe,
    accuracy_at,
    best_accuracy_threshold,
    roc_auc,
)
from dreamteam4d.data import build_dataloader  # noqa: E402

SPLITS = ("train", "val", "test")


@torch.no_grad()
def extract(cfg, args, device) -> None:
    model = load_forecaster(cfg, args.checkpoint, device)
    split_file = cfg["analysis"]["skill_split"]
    observed = int(cfg["data"]["input_steps"])
    for split in SPLITS:
        path = args.work_dir / f"emb_{split}.pt"
        if path.is_file() and not args.force:
            continue
        loader = build_dataloader(cfg, split, args.batch_size, args.num_workers, split_file=split_file, ordered=True)
        emb, valid, labels, shots = [], [], [], []
        for i, batch in enumerate(loader):
            if args.max_batches and i >= args.max_batches:
                break
            emb.append(forecast_with_embeddings(model, batch, cfg, device)["decoder_state"].half().cpu())
            valid.append((~batch["invalid_mask"][:, :, :observed].bool()).any(dim=-1))
            labels.append(torch.tensor([LEAGUE_LABEL[lg] for lg in batch["league"]]))
            shots.extend(batch["video_name"])
            if (i + 1) % 50 == 0:
                print(f"[{split}] {i + 1}/{len(loader)} batches", flush=True)
        torch.save({"emb": torch.cat(emb), "player_valid": torch.cat(valid), "label": torch.cat(labels),
                    "shot": shots}, path)
        print(f"wrote {path}")


def _load(path: Path, device) -> dict:
    d = torch.load(path, map_location="cpu", weights_only=False)
    valid = d["player_valid"].bool()
    emb = torch.nan_to_num(d["emb"].float())
    emb[~valid] = 0.0
    return {"emb": emb.to(device), "valid": valid.to(device), "label": d["label"].float().to(device)}


def _batches(data: dict, bs: int, shuffle: bool):
    n = data["emb"].shape[0]
    order = torch.randperm(n) if shuffle else torch.arange(n)
    for s in range(0, n, bs):
        idx = order[s:s + bs].to(data["emb"].device)
        yield data["emb"][idx], data["valid"][idx], data["label"][idx]


@torch.no_grad()
def _scores(probe, data, bs) -> list:
    probe.eval()
    return torch.cat([probe(e, v) for e, v, _ in _batches(data, bs, shuffle=False)]).tolist()


def fit(args, device) -> dict:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train, val, test = (_load(args.work_dir / f"emb_{s}.pt", device) for s in SPLITS)
    val_labels = val["label"].long().tolist()
    probe = ClipLinearProbe(train["emb"].shape[-1]).to(device)
    probe.fit_standardizer(train["emb"], train["valid"])
    opt = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_auc, best_epoch, best_state = -1.0, -1, None
    for epoch in range(args.epochs):
        probe.train()
        for emb, valid, label in _batches(train, args.probe_batch_size, shuffle=True):
            loss = F.binary_cross_entropy_with_logits(probe(emb, valid), label)
            opt.zero_grad()
            loss.backward()
            opt.step()
        auc = roc_auc(_scores(probe, val, args.probe_batch_size), val_labels)
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            best_state = {k: v.detach().clone() for k, v in probe.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break

    probe.load_state_dict(best_state)
    threshold = best_accuracy_threshold(_scores(probe, val, args.probe_batch_size), val_labels)
    test_scores, test_labels = _scores(probe, test, args.probe_batch_size), test["label"].long().tolist()
    torch.save({"state_dict": best_state, "dim": probe.dim, "val_threshold": threshold}, args.work_dir / "probe.pt")
    return {
        "val_auc": best_auc,
        "best_epoch": best_epoch,
        "val_threshold": threshold,
        "test": {
            "auc": roc_auc(test_scores, test_labels),
            "acc@0": accuracy_at(test_scores, test_labels, 0.0),
            "acc@val_threshold": accuracy_at(test_scores, test_labels, threshold),
            "num_clips": len(test_labels),
        },
    }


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
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--probe-batch-size", type=int, default=128, help="clips per probe step")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    # Embeddings are read without court-mirroring augmentation.
    cfg = load_config(args.config, ["data.random_mirror_probability=0.0", *args.overrides])
    device = torch.device(args.device)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    extract(cfg, args, device)
    result = fit(args, device)
    print(json.dumps(result, indent=2))
    (args.work_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
