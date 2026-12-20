"""
Rotation-correlation baseline: rotate one cleaned scan through a range of
angles, cross-correlate against the other at each angle, and keep the best
score. This is the classical forensic-toolmark approach (no learning), and
every learned model here should be compared against it.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def best_rotation_correlation(a: np.ndarray, b: np.ndarray,
                               angle_step: float = 2.0) -> tuple[float, float]:
    """Returns (best_score, best_angle_degrees). Score is Pearson correlation
    on the overlapping region at the best rotation of b relative to a.
    """
    best_score, best_angle = -1.0, 0.0
    for angle in np.arange(0, 360, angle_step):
        rotated = ndimage.rotate(b, angle, reshape=False, order=1, mode="constant", cval=0.0)
        va, vb = a.ravel(), rotated.ravel()
        if va.std() < 1e-9 or vb.std() < 1e-9:
            continue
        score = float(np.corrcoef(va, vb)[0, 1])
        if score > best_score:
            best_score, best_angle = score, float(angle)
    return best_score, best_angle
