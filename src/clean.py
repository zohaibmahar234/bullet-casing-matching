"""
Clean a raw breech-face height-map scan: remove the overall tilt (a scanner
artifact, not a tool mark), mask out the firing pin dent (its shape depends
on the pin, not the gun), and band-pass filter to keep only the fine tool
marks that actually distinguish one gun from another.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def remove_tilt(z: np.ndarray) -> np.ndarray:
    """Fit and subtract a plane through the valid (non-NaN) points."""
    z = z.copy()
    yy, xx = np.indices(z.shape)
    ok = ~np.isnan(z)
    if ok.sum() < 3:
        return z
    A = np.c_[xx[ok], yy[ok], np.ones(ok.sum())]
    coeffs, *_ = np.linalg.lstsq(A, z[ok], rcond=None)
    z[ok] -= A @ coeffs
    return z


def mask_firing_pin(z_ok: np.ndarray, pin_xy: tuple[float, float], pin_r: float) -> np.ndarray:
    """Returns an updated validity mask with the firing-pin dent excluded."""
    yy, xx = np.indices(z_ok.shape)
    dist2 = (xx - pin_xy[0]) ** 2 + (yy - pin_xy[1]) ** 2
    return z_ok & (dist2 > pin_r ** 2)


def bandpass_tool_marks(z: np.ndarray, low_sigma: float = 2.0, high_sigma: float = 16.0) -> np.ndarray:
    """Tool marks are a mid-frequency texture: a narrow blur keeps noise, a
    wide blur keeps only shape. Subtracting them isolates the marks.
    """
    return ndimage.gaussian_filter(z, low_sigma) - ndimage.gaussian_filter(z, high_sigma)


def prepare(z_raw: np.ndarray, pin_xy: tuple[float, float], pin_r: float,
            out_size: int = 256) -> np.ndarray:
    """Full cleaning pipeline: tilt removal -> firing-pin mask -> band-pass ->
    resize -> per-scan standardize. Returns a normalized (out_size, out_size) array.
    """
    ok = ~np.isnan(z_raw)
    z = remove_tilt(z_raw)
    ok = mask_firing_pin(ok, pin_xy, pin_r)
    f = np.where(ok, z, 0.0)
    f = bandpass_tool_marks(f)
    f[~ok] = 0
    if f.shape != (out_size, out_size):
        f = ndimage.zoom(f, np.array([out_size, out_size]) / np.array(f.shape), order=1)
    return (f - f.mean()) / (f.std() + 1e-9)
