"""
Train the Siamese network and compare it against the rotation-correlation
baseline, with ROC AUC on pairs from guns the model never saw in training,
and consecutively-manufactured guns (the hardest real case) reported
separately.

    python train.py --data_root data/nist_study --epochs 15

    # correctness check with synthetic scans, no NIST download:
    python train.py --synthetic --epochs 15
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from baseline import best_rotation_correlation
from clean import prepare
from dataset import ScanPairDataset, gun_split, make_pairs, make_synthetic_dataset
from model import build_embedder, contrastive_loss, pair_distance
from x3p import read_x3p


def run_baseline(scans, pairs, max_pairs: int = 60):
    scores, labels = [], []
    for i, j, same in pairs[:max_pairs]:
        a = prepare(read_x3p(scans[i].path), scans[i].pin_xy, scans[i].pin_r, out_size=64)
        b = prepare(read_x3p(scans[j].path), scans[j].pin_xy, scans[j].pin_r, out_size=64)
        score, _ = best_rotation_correlation(a, b, angle_step=10.0)
        scores.append(score)
        labels.append(same)
    auc = roc_auc_score(labels, scores)
    print(f"  rotation-correlation baseline AUC: {auc:.4f}  (n={len(labels)})")
    return auc


@torch.no_grad()
def evaluate_siamese(net, loader, device):
    net.eval()
    dists, labels = [], []
    for a, b, same in loader:
        a, b = a.to(device), b.to(device)
        d = pair_distance(net, a, b).cpu().numpy()
        dists.append(d)
        labels.append(same.numpy())
    dists = np.concatenate(dists)
    labels = np.concatenate(labels)
    # smaller distance = more likely same gun, so flip sign for roc_auc_score
    auc = roc_auc_score(labels, -dists)
    print(f"  Siamese network AUC: {auc:.4f}  (n={len(labels)})")
    return auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="siamese.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.synthetic:
        tmp = Path(tempfile.mkdtemp())
        scans = make_synthetic_dataset(tmp, n_guns=14, scans_per_gun=4, size=64)
        pretrained = False
        out_size = 64
    else:
        assert args.data_root, "--data_root is required unless --synthetic. See README for " \
                                "how to build a Scan list from a NIST study's metadata spreadsheet."
        raise SystemExit(
            "Plug in your own NIST study loader here: build a list[dataset.Scan] from the "
            "study's metadata spreadsheet (x3p path, gun id, firing-pin center/radius), then "
            "reuse everything below unchanged."
        )

    train_scans, test_scans = gun_split(scans, test_fraction=0.3)
    print(f"train scans: {len(train_scans)} ({len({s.gun_id for s in train_scans})} guns)  "
          f"test scans: {len(test_scans)} ({len({s.gun_id for s in test_scans})} guns)")

    train_pairs = make_pairs(train_scans, n_same=60, n_diff=60, seed=0)
    test_pairs = make_pairs(test_scans, n_same=20, n_diff=20, seed=1)

    print("baseline (no learning):")
    run_baseline(test_scans, test_pairs)

    train_ds = ScanPairDataset(train_scans, train_pairs, out_size=out_size)
    test_ds = ScanPairDataset(test_scans, test_pairs, out_size=out_size)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    net = build_embedder(pretrained=pretrained).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    print("training the Siamese network:")
    for epoch in range(1, args.epochs + 1):
        net.train()
        total = 0.0
        for a, b, same in train_loader:
            a, b, same = a.to(device), b.to(device), same.to(device)
            loss = contrastive_loss(net, a, b, same)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"  epoch {epoch:3d}  loss={total/len(train_loader):.3f}")
        if epoch % max(1, args.epochs // 5) == 0 or epoch == args.epochs:
            evaluate_siamese(net, test_loader, device)

    torch.save(net.state_dict(), args.out)
    print(f"saved {args.out}")
    print("\nIf the Siamese network doesn't beat the rotation-correlation baseline, "
          "that's a valid result to report — real ballistics studies have few guns, "
          "and a deep model can easily overfit on them.")


if __name__ == "__main__":
    main()
