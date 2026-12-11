"""Radial distribution function and coordination numbers."""
from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list


def rdf(atoms: Atoms, r_max: float, n_bins: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """g(r) for a fully periodic system (minimum image handled by ASE).

    Normalised by the ideal-gas pair count N * rho * 4*pi*r^2*dr with
    rho = N/V, so g(r) -> 1 at large r for a homogeneous bulk system.
    r_max must not exceed half the shortest perpendicular cell width.
    """
    if not all(atoms.pbc):
        raise ValueError("bulk g(r) needs full periodicity; use pair_distance_density "
                         "for isolated particles")
    cell = atoms.cell
    widths = atoms.get_volume() / np.linalg.norm(
        np.cross(cell[[1, 2, 0]], cell[[2, 0, 1]]), axis=1)
    if r_max > widths.min() / 2:
        raise ValueError(f"r_max {r_max} exceeds half the cell width {widths.min()/2:.3f}")
    d = neighbor_list("d", atoms, r_max)
    hist, edges = np.histogram(d, bins=n_bins, range=(0.0, r_max))
    n = len(atoms)
    rho = n / atoms.get_volume()
    shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    return 0.5 * (edges[1:] + edges[:-1]), hist / (n * rho * shell)


def pair_distance_density(atoms: Atoms, r_max: float, n_bins: int = 200
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Neighbour count per atom per Å (no density normalisation).

    For isolated nanoparticles a bulk density is ill-defined, so this
    returns dn/dr averaged over all atoms; its integral to r gives the mean
    number of neighbours within r.
    """
    d = neighbor_list("d", atoms, r_max)
    hist, edges = np.histogram(d, bins=n_bins, range=(0.0, r_max))
    dr = edges[1] - edges[0]
    return 0.5 * (edges[1:] + edges[:-1]), hist / (len(atoms) * dr)


def coordination_numbers(atoms: Atoms, cutoff: float) -> np.ndarray:
    """Number of neighbours of each atom within ``cutoff`` Å."""
    i = neighbor_list("i", atoms, cutoff)
    return np.bincount(i, minlength=len(atoms))
