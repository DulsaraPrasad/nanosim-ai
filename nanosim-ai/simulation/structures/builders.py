"""Atomic structure construction (ASE constructs; LAMMPS calculates).

All lengths are in angstrom.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.io import write
from ase.neighborlist import neighbor_list


def fcc_supercell(symbol: str, a: float, reps: tuple[int, int, int] = (3, 3, 3)) -> Atoms:
    """Periodic FCC supercell built from the 4-atom conventional cubic cell."""
    if a <= 0 or min(reps) < 1:
        raise ValueError("lattice constant must be > 0 and repetitions >= 1")
    atoms = bulk(symbol, "fcc", a=a, cubic=True).repeat(reps)
    atoms.pbc = True
    return atoms


def spherical_nanoparticle(symbol: str, a: float, diameter_nm: float,
                           vacuum: float = 15.0) -> Atoms:
    """Cut a sphere of FCC lattice sites centred on a lattice atom.

    The particle is placed in a cubic, non-periodic box with ``vacuum``
    angstrom of empty space on every side. No relaxation is applied here;
    the surface relaxes during LAMMPS energy minimisation.
    """
    if diameter_nm <= 0:
        raise ValueError("diameter must be positive")
    radius = 5.0 * diameter_nm  # nm -> angstrom, halved
    n = math.ceil(2 * radius / a) + 2
    block = bulk(symbol, "fcc", a=a, cubic=True).repeat((n, n, n))
    pos = block.get_positions()
    centre_idx = np.argmin(np.linalg.norm(pos - pos.mean(axis=0), axis=1))
    rel = pos - pos[centre_idx]
    keep = np.linalg.norm(rel, axis=1) <= radius + 1e-9
    particle = Atoms(symbol * int(keep.sum()), positions=rel[keep])
    edge = 2 * radius + 2 * vacuum
    particle.set_cell([edge, edge, edge])
    particle.center()
    particle.pbc = False
    return particle


def min_interatomic_distance(atoms: Atoms, search_cutoff: float = 6.0) -> float:
    """Smallest pair distance, honouring periodic boundaries."""
    d = neighbor_list("d", atoms, search_cutoff)
    if d.size == 0:
        raise ValueError(f"no pairs within {search_cutoff} Å")
    return float(d.min())


def write_lammps_data(atoms: Atoms, path: Path, species: list[str]) -> str:
    """Write a LAMMPS atomic data file and return its SHA-256."""
    path = Path(path)
    write(path, atoms, format="lammps-data", atom_style="atomic",
          specorder=species, masses=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()
