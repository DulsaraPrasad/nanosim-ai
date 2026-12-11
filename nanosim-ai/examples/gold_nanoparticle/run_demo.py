"""Phase 1 demonstration: Au nanoparticle, EAM (Foiles 1986), NVT at 300 K.

Run from the repository root:
    python -m examples.gold_nanoparticle.run_demo --diameter 5 --equil-ps 20 --prod-ps 50

Outputs go to storage/simulations/<run name>/ : LAMMPS input, log, trajectory,
run_metadata.json, thermo_production.csv and analysis_summary.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from types import SimpleNamespace

from ase import Atoms

from analysis.energy import block_average, expected_temperature_std
from analysis.msd import msd
from analysis.rdf import coordination_numbers, pair_distance_density
from analysis.trajectory import read_dump
from simulation.engine.log_parser import parse_thermo_blocks
from simulation.engine.runner import MDSettings, run_simulation
from simulation.potentials.registry import load_potential
from simulation.structures.builders import spherical_nanoparticle

ROOT = Path(__file__).resolve().parents[2]
NN_CUTOFF = 3.5  # Å, between Au 1st (2.88 Å) and 2nd (4.08 Å) FCC shells


def analyse(res, atoms: Atoms, T: float) -> dict:
    p = res.production
    n = res.n_atoms
    half = len(p["PotEng"]) // 2
    pe_mean, pe_sem = block_average(p["PotEng"] / n, 5)
    pe1, s1 = block_average(p["PotEng"][:half] / n, 5)
    pe2, s2 = block_average(p["PotEng"][half:] / n, 5)
    T_mean, T_sem = block_average(p["Temp"], 5)

    frames = read_dump(res.trajectory)
    last = atoms.copy()
    last.set_positions(frames[-1].array("x", "y", "z"))
    last.pbc = False
    cn = coordination_numbers(last, NN_CUTOFF)
    r, dndr = pair_distance_density(last, NN_CUTOFF, 350)

    u = np.stack([f.array("xu", "yu", "zu") for f in frames])
    cn0 = coordination_numbers(last, NN_CUTOFF)
    surface = cn0 < 12
    m_all = msd(u)
    m_core = msd(u[:, ~surface])
    m_surf = msd(u[:, surface])
    late = slice(len(frames) // 2, None)
    return {
        "n_atoms": n,
        "production_frames": len(frames),
        "temperature_K": {"mean": T_mean, "sem_block5": T_sem, "target": T,
                          "std_observed": float(np.std(p["Temp"])),
                          "std_expected_canonical": expected_temperature_std(T, n)},
        "potential_energy_eV_per_atom": {"mean": pe_mean, "sem_block5": pe_sem,
                                         "first_half": [pe1, s1], "second_half": [pe2, s2],
                                         "halves_agree_within_2_combined_sem":
                                             bool(abs(pe1 - pe2) < 2 * np.hypot(s1, s2))},
        # peak searched only inside the first shell: dn/dr is not r^2-normalised,
        # so the 24-atom third FCC shell at a*sqrt(1.5) would otherwise dominate
        "first_neighbour_peak_angstrom": float(r[np.argmax(dndr)]),
        "msd_core_angstrom2_at_25ps_and_50ps": [float(m_core[len(frames) // 2]),
                                                 float(m_core[-1])],
        "coordination_cutoff_angstrom": NN_CUTOFF,
        "coordination_histogram": {int(k): int(v) for k, v in zip(*np.unique(cn, return_counts=True))},
        "surface_atom_fraction": float(surface.mean()),
        "msd_angstrom2_plateau_second_half_mean": {
            "all": float(m_all[late].mean()), "core_cn12": float(m_core[late].mean()),
            "surface_cn_lt12": float(m_surf[late].mean())},
        "msd_note": "Solid particle: MSD plateaus at the vibrational amplitude; no diffusion "
                    "coefficient is fitted because no diffusive (linear) regime exists.",
    }


def load_existing_run(workdir: Path, n_atoms: int) -> SimpleNamespace:
    meta = json.loads((workdir / "run_metadata.json").read_text())
    if meta["n_atoms"] != n_atoms:
        raise ValueError("structure arguments do not match the stored run")
    blocks = parse_thermo_blocks(workdir / "log.lammps")
    return SimpleNamespace(workdir=workdir, n_atoms=n_atoms, production=blocks[-1],
                           trajectory=workdir / "trajectory.lammpstrj",
                           wall_time_s=meta["wall_time_s"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diameter", type=float, default=5.0, help="nm")
    ap.add_argument("--temperature", type=float, default=300.0)
    ap.add_argument("--timestep-fs", type=float, default=1.0)
    ap.add_argument("--equil-ps", type=float, default=20.0)
    ap.add_argument("--prod-ps", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=4928459)
    ap.add_argument("--name", default=None)
    ap.add_argument("--analyze-only", action="store_true",
                    help="re-analyse an existing run directory without running LAMMPS")
    a = ap.parse_args()

    pot = load_potential("au_eam_foiles1986")
    atoms = spherical_nanoparticle("Au", 4.08, a.diameter, vacuum=15.0)
    steps = lambda ps: int(round(ps * 1000 / a.timestep_fs))
    s = MDSettings(temperature_K=a.temperature, timestep_fs=a.timestep_fs,
                   production_ensemble="nvt", equilibration_steps=steps(a.equil_ps),
                   production_steps=steps(a.prod_ps), thermo_every=100,
                   dump_every=500, seed=a.seed, boundary="s s s")
    name = a.name or f"au_np_{a.diameter:g}nm_{a.temperature:g}K"
    workdir = ROOT / "storage/simulations" / name
    if a.analyze_only:
        res = load_existing_run(workdir, len(atoms))
    else:
        res = run_simulation(atoms, pot, s, workdir)

    p = res.production
    cols = list(p)
    np.savetxt(res.workdir / "thermo_production.csv",
               np.column_stack([p[c] for c in cols]), delimiter=",",
               header=",".join(cols), comments="")
    summary = analyse(res, atoms, a.temperature)
    summary["wall_time_s"] = res.wall_time_s
    (res.workdir / "analysis_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
