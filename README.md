# Project 5 — Match a Bullet Casing to the Gun That Fired It

A Siamese network compares 3D surface scans of two cartridge cases and
decides whether the same gun fired both, benchmarked against a classical
rotation-correlation baseline.

- **Task**: verification — same gun or not, from a pair of scans
- **Model**: a Siamese CNN (shared ResNet-18, 1 input channel) with
  contrastive loss
- **Metric**: ROC AUC on pairs from guns the model never saw in training

## 1. Quick correctness check (no download, ~20 seconds, CPU)

```bash
pip install torch timm numpy scipy scikit-learn
python demo.py
```

This writes small synthetic X3P files (same zip/XML layout as real scans),
each "gun" with its own random breech-face pattern — a fraction of guns
deliberately share a near-identical pattern, standing in for consecutively
manufactured slides, the hardest real case. It runs the real X3P reader, the
real cleaning pipeline, the real rotation-correlation baseline, and the real
Siamese network + contrastive loss end to end. Both should clearly separate
same-gun from different-gun pairs here, since the synthetic signal is clean.

## 2. Full run on real NIST data

1. Browse the **NIST Ballistics Toolmark Research Database**:
   https://tsapps.nist.gov/NRBTD — free to download without an account,
   organized by study and firearm. Pick one study and download its breech
   face scans (X3P files) plus the metadata spreadsheet that maps each scan
   to its firearm. It includes test-fires from consecutively manufactured
   slides and barrels, the hardest case to tell apart.
2. Build a `list[dataset.Scan]` from that spreadsheet (file path, gun id,
   and the firing-pin dent's approximate center/radius in pixels — eyeball
   it once per study, scans from the same study share roughly the same
   geometry). `src/train.py`'s `--data_root` path raises a clear stub
   telling you where to plug this in — swap it for your loader and
   everything else (cleaning, baseline, Siamese training, evaluation) runs
   unchanged.
3. Run:
   ```bash
   python src/train.py --data_root data/nist_study --epochs 15
   ```
   This is light enough (ResNet-18, small scans) to run on a modest GPU —
   `notebooks/train_on_kaggle_or_colab.ipynb` has a free-GPU version too.

## Build steps (what the code does)

1. **Pick one study, read the scans** — `x3p.read_x3p()` unzips an X3P file
   and decodes its height-map payload.
2. **Clean the scans** — `clean.prepare()`: remove the tilt (a scanner
   artifact, fit-and-subtract a plane), mask the firing-pin dent (its shape
   comes from the pin, not the gun), band-pass filter to keep the
   mid-frequency tool-mark texture and discard both noise and gross shape.
3. **Run the baseline** — `baseline.best_rotation_correlation()`: rotate one
   scan through a range of angles, correlate against the other at each
   angle, keep the best score.
4. **Train the Siamese network** — `model.py` + `train.py`: same-gun and
   different-gun pairs, built by `dataset.make_pairs()`, split by gun with
   `dataset.gun_split()` so no gun is in both train and test.
5. **Evaluate** — ROC AUC for both the baseline and the trained network;
   `dataset.make_synthetic_dataset()`'s `consecutive_manufacture_frac` shows
   you how to carve out consecutively-manufactured guns as their own, harder
   evaluation slice once you have real study metadata to identify them.

## Results to expect

On real studies with only a handful of guns, the Siamese network can easily
overfit and fail to beat the rotation-correlation baseline — the code's own
closing message says so, and that is a valid, reportable result, not a bug.
Always report consecutively-manufactured guns as a separate, harder number
from the rest of the study.

## Data license & ethics

NIST's Ballistics Toolmark Research Database is free to download without an
account; check the specific study's own notes for any additional usage
terms. Treat a same-gun match as a lead for a firearms examiner to verify
under their own protocol, never as a standalone identification.
