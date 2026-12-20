"""
Pairs of cleaned breech-face scans for the Siamese network, split by gun so
no firearm appears on both sides of train/test.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from clean import prepare
from x3p import make_synthetic_x3p, read_x3p


@dataclass
class Scan:
    path: Path
    gun_id: str
    pin_xy: tuple[float, float]
    pin_r: float


def gun_split(scans: list[Scan], test_fraction: float = 0.3, seed: int = 0):
    guns = sorted({s.gun_id for s in scans})
    rng = random.Random(seed)
    rng.shuffle(guns)
    n_test = max(1, int(len(guns) * test_fraction))
    test_guns = set(guns[:n_test])
    train = [s for s in scans if s.gun_id not in test_guns]
    test = [s for s in scans if s.gun_id in test_guns]
    return train, test


def make_pairs(scans: list[Scan], n_same: int, n_diff: int, seed: int = 0):
    """Balanced same-gun / different-gun index pairs."""
    rng = random.Random(seed)
    by_gun: dict[str, list[int]] = {}
    for i, s in enumerate(scans):
        by_gun.setdefault(s.gun_id, []).append(i)

    same_pairs = []
    for idxs in by_gun.values():
        same_pairs.extend(itertools.combinations(idxs, 2))
    rng.shuffle(same_pairs)
    same_pairs = same_pairs[:n_same]

    all_idx = list(range(len(scans)))
    diff_pairs = []
    tries = 0
    while len(diff_pairs) < n_diff and tries < n_diff * 50:
        i, j = rng.choice(all_idx), rng.choice(all_idx)
        tries += 1
        if scans[i].gun_id != scans[j].gun_id:
            diff_pairs.append((i, j))

    pairs = [(i, j, 1.0) for i, j in same_pairs] + [(i, j, 0.0) for i, j in diff_pairs]
    rng.shuffle(pairs)
    return pairs


class ScanPairDataset(Dataset):
    def __init__(self, scans: list[Scan], pairs: list[tuple[int, int, float]], out_size: int = 128):
        self.scans = scans
        self.pairs = pairs
        self.out_size = out_size
        self._cache: dict[int, np.ndarray] = {}

    def _load(self, idx: int) -> np.ndarray:
        if idx not in self._cache:
            s = self.scans[idx]
            raw = read_x3p(s.path)
            self._cache[idx] = prepare(raw, s.pin_xy, s.pin_r, out_size=self.out_size)
        return self._cache[idx]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, k: int):
        i, j, same = self.pairs[k]
        a = torch.from_numpy(self._load(i)).unsqueeze(0).float()
        b = torch.from_numpy(self._load(j)).unsqueeze(0).float()
        return a, b, torch.tensor(same, dtype=torch.float32)


def make_synthetic_dataset(root: Path, n_guns: int = 10, scans_per_gun: int = 4,
                            size: int = 64, seed: int = 0,
                            consecutive_manufacture_frac: float = 0.3) -> list[Scan]:
    """Each gun gets its own random breech-face 'signature' pattern; every
    scan from that gun is the signature plus independent noise, the way real
    repeat test-fires of one gun share the same tool marks but differ in
    exact pin strike and debris. A fraction of guns share a *very similar*
    signature (consecutively manufactured slides are the hardest real case
    to tell apart) so the synthetic task isn't trivially easy either.
    """
    rng = np.random.RandomState(seed)
    root.mkdir(parents=True, exist_ok=True)
    signatures = {}
    prev_sig = None
    for g in range(n_guns):
        if prev_sig is not None and rng.rand() < consecutive_manufacture_frac:
            sig = prev_sig + rng.randn(size, size) * 0.1  # near-identical to the last gun
        else:
            sig = rng.randn(size, size)
        signatures[f"gun{g:03d}"] = sig
        prev_sig = sig

    scans = []
    for gun_id, sig in signatures.items():
        for c in range(scans_per_gun):
            path = root / f"{gun_id}_{c}.x3p"
            make_synthetic_x3p(path, size=size, seed=rng.randint(0, 1_000_000), signature=sig)
            pin_xy = (size * 0.5 + rng.uniform(-2, 2), size * 0.5 + rng.uniform(-2, 2))
            scans.append(Scan(path=path, gun_id=gun_id, pin_xy=pin_xy, pin_r=size * 0.08))
    return scans
