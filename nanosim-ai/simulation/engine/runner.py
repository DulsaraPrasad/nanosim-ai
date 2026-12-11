"""Generate LAMMPS inputs and execute them through the LAMMPS Python module.

Workflow: (optional) energy minimisation -> NVT equilibration ->
production in NVT or NVE. Every run directory contains the exact input
script, the structure data file, the log, the trajectory and a
``run_metadata.json`` with versions, checksums, seed and settings.

NOTE: this executes LAMMPS in the calling process. The API (Phase 4) must call
it from an isolated worker process, never from the web server process.
"""
from __future__ import annotations

import json
import platform
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms

from simulation.engine.log_parser import parse_thermo_blocks
from simulation.potentials.registry import Potential
from simulation.structures.builders import write_lammps_data

THERMO_COLUMNS = "step time temp pe ke etotal press"


@dataclass
class MDSettings:
    temperature_K: float = 300.0
    timestep_fs: float = 1.0
    production_ensemble: str = "nvt"  # "nvt" or "nve"
    equilibration_steps: int = 20_000
    production_steps: int = 50_000
    thermo_every: int = 100
    dump_every: int = 500
    seed: int = 4928459
    tdamp_fs: float = 100.0  # Nose-Hoover damping time (~100 timesteps)
    minimize: bool = True
    boundary: str = "p p p"  # use "s s s" for an isolated particle

    def validate(self) -> None:
        if self.production_ensemble not in ("nvt", "nve"):
            raise ValueError("production_ensemble must be 'nvt' or 'nve'")
        if self.temperature_K <= 0 or self.timestep_fs <= 0:
            raise ValueError("temperature and timestep must be positive")
        if self.seed <= 0:
            raise ValueError("LAMMPS velocity seed must be a positive integer")
        if min(self.thermo_every, self.dump_every) <= 0:
            raise ValueError("output intervals must be positive")
        if self.equilibration_steps < 0 or self.production_steps <= 0:
            raise ValueError("invalid step counts")


@dataclass
class RunResult:
    workdir: Path
    n_atoms: int
    minimization: dict[str, np.ndarray] | None
    equilibration: dict[str, np.ndarray] | None
    production: dict[str, np.ndarray]
    trajectory: Path
    wall_time_s: float
    metadata: dict = field(default_factory=dict)


def build_input(pot: Potential, s: MDSettings, data_file: str = "structure.data") -> str:
    """Return a complete LAMMPS input script as text."""
    s.validate()
    dt_ps = s.timestep_fs / 1000.0
    tdamp_ps = s.tdamp_fs / 1000.0
    isolated = "s" in s.boundary or "f" in s.boundary
    lines = [
        "# NanoSim AI generated input",
        f"units {pot.units}",
        "atom_style atomic",
        f"boundary {s.boundary}",
        f"read_data {data_file}",
        *pot.lammps_commands(file_ref=pot.file),  # copied into the run directory
        "neighbor 2.0 bin",
        "neigh_modify every 1 delay 0 check yes",
        f"thermo_style custom {THERMO_COLUMNS}",
        "thermo_modify norm no flush yes lost error",
        f"thermo {s.thermo_every}",
        f"timestep {dt_ps}",
    ]
    if s.minimize:
        lines += ["min_style cg", "minimize 1.0e-12 1.0e-8 20000 200000"]
    lines += [
        "reset_timestep 0",
        # zero linear (and, for isolated particles, angular) momentum
        f"velocity all create {s.temperature_K} {s.seed} mom yes "
        f"rot {'yes' if isolated else 'no'} dist gaussian",
    ]
    if s.equilibration_steps > 0:
        lines += [
            f"fix thermostat all nvt temp {s.temperature_K} {s.temperature_K} {tdamp_ps}",
            f"run {s.equilibration_steps}",
        ]
        if s.production_ensemble == "nve":
            lines.append("unfix thermostat")
    if s.production_ensemble == "nve" or s.equilibration_steps == 0:
        if s.production_ensemble == "nve":
            lines.append("fix integrator all nve")
        else:
            lines.append(f"fix thermostat all nvt temp {s.temperature_K} "
                         f"{s.temperature_K} {tdamp_ps}")
    lines += [
        f"dump traj all custom {s.dump_every} trajectory.lammpstrj "
        "id type x y z xu yu zu vx vy vz",
        "dump_modify traj sort id",
        f"run {s.production_steps}",
    ]
    return "\n".join(lines) + "\n"


def _versions(lmp) -> dict[str, str]:
    import ase
    import scipy
    return {
        "lammps": str(lmp.version()),
        "ase": ase.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }


def run_simulation(atoms: Atoms, pot: Potential, settings: MDSettings,
                   workdir: Path) -> RunResult:
    """Execute a simulation and return parsed thermodynamic output."""
    from lammps import lammps

    settings.validate()
    missing = set(atoms.get_chemical_symbols()) - set(pot.elements)
    if missing:
        raise ValueError(f"Potential {pot.id} does not cover elements {missing}")

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    struct_sha = write_lammps_data(atoms, workdir / "structure.data", pot.elements)
    shutil.copyfile(pot.path, workdir / pot.file)  # self-contained, portable run
    script = build_input(pot, settings)
    (workdir / "in.lammps").write_text(script)

    lmp = lammps(cmdargs=["-log", str(workdir / "log.lammps"), "-screen", "none"])
    t0 = time.perf_counter()
    cwd = Path.cwd()
    try:
        import os
        os.chdir(workdir)
        lmp.file("in.lammps")
    finally:
        os.chdir(cwd)
        wall = time.perf_counter() - t0
        versions = _versions(lmp)
        lmp.close()

    blocks = parse_thermo_blocks(workdir / "log.lammps")
    expected = int(settings.minimize) + int(settings.equilibration_steps > 0) + 1
    if len(blocks) != expected:
        raise RuntimeError(f"expected {expected} thermo blocks, found {len(blocks)}")
    minim = blocks[0] if settings.minimize else None
    equil = blocks[-2] if settings.equilibration_steps > 0 else None

    metadata = {
        "potential_id": pot.id,
        "potential_sha256": pot.sha256,
        "structure_sha256": struct_sha,
        "n_atoms": len(atoms),
        "settings": asdict(settings),
        "versions": versions,
        "wall_time_s": wall,
    }
    (workdir / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    return RunResult(workdir, len(atoms), minim, equil, blocks[-1],
                     workdir / "trajectory.lammpstrj", wall, metadata)


def single_point_energy(atoms: Atoms, pot: Potential, workdir: Path) -> float:
    """Total potential energy (eV) of a fixed configuration (``run 0``)."""
    from lammps import lammps
    import os

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    write_lammps_data(atoms, workdir / "sp.data", pot.elements)
    bnd = " ".join("p" if p else "s" for p in atoms.pbc)
    lmp = lammps(cmdargs=["-log", "none", "-screen", "none"])
    cwd = Path.cwd()
    try:
        os.chdir(workdir)
        lmp.commands_list([f"units {pot.units}", "atom_style atomic", f"boundary {bnd}",
                           "read_data sp.data", *pot.lammps_commands(), "run 0"])
        return float(lmp.get_thermo("pe"))
    finally:
        os.chdir(cwd)
        lmp.close()
