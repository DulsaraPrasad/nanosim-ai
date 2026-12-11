"""Mean squared displacement from UNWRAPPED coordinates."""
from __future__ import annotations

import numpy as np


def msd(unwrapped: np.ndarray, remove_com_drift: bool = True) -> np.ndarray:
    """MSD(t) relative to frame 0, averaged over atoms.

    unwrapped: (n_frames, n_atoms, 3) positions in Å. Wrapped coordinates
    would give spurious jumps at periodic boundaries and are not accepted
    here by design; pass LAMMPS xu/yu/zu columns.
    """
    x = np.asarray(unwrapped, float)
    if x.ndim != 3 or x.shape[2] != 3:
        raise ValueError("expected array of shape (frames, atoms, 3)")
    if remove_com_drift:
        x = x - x.mean(axis=1, keepdims=True)
    disp = x - x[0]
    return (disp ** 2).sum(axis=2).mean(axis=1)


def msd_multi_origin(unwrapped: np.ndarray, max_lag: int,
                     remove_com_drift: bool = True) -> np.ndarray:
    """MSD averaged over all available time origins for lags 0..max_lag."""
    x = np.asarray(unwrapped, float)
    if remove_com_drift:
        x = x - x.mean(axis=1, keepdims=True)
    if max_lag >= len(x):
        raise ValueError("max_lag must be < n_frames")
    out = np.zeros(max_lag + 1)
    for lag in range(1, max_lag + 1):
        d = x[lag:] - x[:-lag]
        out[lag] = (d ** 2).sum(axis=2).mean()
    return out
