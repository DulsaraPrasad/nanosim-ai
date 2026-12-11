"""Validate the Au EAM potential: lattice constant, cohesive energy, bulk modulus.

E(a) is computed with LAMMPS for a periodic 4x4x4 FCC cell and fitted with a
Birch-Murnaghan equation of state (ASE). Results are written to
storage/analyses/au_potential_validation.json.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from ase.eos import EquationOfState
from ase.units import GPa

from simulation.engine.runner import single_point_energy
from simulation.potentials.registry import load_potential
from simulation.structures.builders import fcc_supercell

ROOT = Path(__file__).resolve().parents[1]


def main() -> dict:
    pot = load_potential("au_eam_foiles1986")
    lattice = np.linspace(3.98, 4.18, 21)
    vols, energies = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for a in lattice:
            atoms = fcc_supercell("Au", float(a), (4, 4, 4))  # 16.3 Å > 2 x cutoff
            vols.append(atoms.get_volume() / len(atoms))
            energies.append(single_point_energy(atoms, pot, Path(tmp)) / len(atoms))
    eos = EquationOfState(vols, energies, eos="birchmurnaghan")
    v0, e0, b = eos.fit()
    result = {
        "potential_id": pot.id,
        "potential_sha256": pot.sha256,
        "method": "LAMMPS single points, 4x4x4 FCC (256 atoms), 21 lattice constants "
                  "3.98-4.18 Å, Birch-Murnaghan fit",
        "lattice_constant_angstrom": (4 * v0) ** (1 / 3),
        "cohesive_energy_eV_per_atom": -e0,
        "bulk_modulus_GPa": b / GPa,
        "max_fit_residual_eV_per_atom": float(np.max(np.abs(
            np.array(energies) - eos.func(np.array(vols), *eos.eos_parameters)))),
        "file_header_lattice_constant_angstrom": pot.extra["file_header_lattice_constant_angstrom"],
    }
    out = ROOT / "storage/analyses/au_potential_validation.json"
    out.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
