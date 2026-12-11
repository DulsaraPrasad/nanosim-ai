"""Energy and temperature analysis of thermodynamic time series."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def block_average(x: np.ndarray, n_blocks: int = 5) -> tuple[float, float]:
    """Mean and standard error from non-overlapping block means.

    Block averaging accounts (approximately) for time correlation, which a
    naive std/sqrt(N) ignores. Report n_blocks with any quoted error.
    """
    x = np.asarray(x, dtype=float)
    if n_blocks < 2 or len(x) < n_blocks:
        raise ValueError("need at least 2 blocks and len(x) >= n_blocks")
    usable = len(x) - len(x) % n_blocks
    means = x[:usable].reshape(n_blocks, -1).mean(axis=1)
    return float(x.mean()), float(means.std(ddof=1) / np.sqrt(n_blocks))


@dataclass
class EnergyDrift:
    slope_eV_per_atom_per_ps: float
    total_change_eV_per_atom: float
    fluctuation_std_eV_per_atom: float


def energy_drift(time_ps: np.ndarray, etotal_eV: np.ndarray, n_atoms: int) -> EnergyDrift:
    """Linear drift of total energy, for NVE conservation checks."""
    t = np.asarray(time_ps, float)
    e = np.asarray(etotal_eV, float) / n_atoms
    if len(t) < 3:
        raise ValueError("need at least 3 points")
    slope, intercept = np.polyfit(t, e, 1)
    resid = e - (slope * t + intercept)
    return EnergyDrift(float(slope), float(e[-1] - e[0]), float(resid.std(ddof=1)))


def expected_temperature_std(T: float, n_atoms: int) -> float:
    """Canonical-ensemble kinetic temperature fluctuation, T*sqrt(2/(3N)).

    Valid for an ideal canonical distribution of the kinetic energy; used as a
    sanity check of NVT thermostatting, not as an exact acceptance criterion.
    """
    return T * np.sqrt(2.0 / (3.0 * n_atoms))
