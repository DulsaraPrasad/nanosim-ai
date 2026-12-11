"""End-to-end scientific workflow tests (run real LAMMPS simulations)."""
import numpy as np
import pytest

from analysis.energy import energy_drift, expected_temperature_std
from analysis.msd import msd
from analysis.rdf import coordination_numbers, rdf
from analysis.trajectory import read_dump
from simulation.engine.runner import MDSettings, run_simulation
from simulation.potentials.registry import load_potential
from simulation.structures.builders import fcc_supercell

pytestmark = pytest.mark.slow

# Foiles, Baskes & Daw (1986) Table I values for Au, reported to 3 significant
# figures; tolerance = half a unit in the last reported digit.
REF = {"a0": (4.08, 0.005), "Ec": (3.93, 0.005), "B_GPa": (167.0, 0.5)}


def test_au_potential_reproduces_published_fit_targets():
    from scripts.validate_au_potential import main
    r = main()
    assert r["lattice_constant_angstrom"] == pytest.approx(REF["a0"][0], abs=REF["a0"][1])
    assert r["cohesive_energy_eV_per_atom"] == pytest.approx(REF["Ec"][0], abs=REF["Ec"][1])
    assert r["bulk_modulus_GPa"] == pytest.approx(REF["B_GPa"][0], abs=REF["B_GPa"][1])


@pytest.fixture(scope="module")
def bulk_nve_run(tmp_path_factory):
    pot = load_potential("au_eam_foiles1986")
    atoms = fcc_supercell("Au", 4.08, (3, 3, 3))
    s = MDSettings(temperature_K=300, timestep_fs=1.0, production_ensemble="nve",
                   equilibration_steps=5000, production_steps=10000,
                   thermo_every=50, dump_every=100, boundary="p p p")
    return atoms, run_simulation(atoms, pot, s, tmp_path_factory.mktemp("bulk_nve"))


def test_minimisation_of_perfect_crystal_is_at_fit_energy(bulk_nve_run):
    atoms, res = bulk_nve_run
    pe = res.minimization["PotEng"]
    assert pe[-1] / len(atoms) == pytest.approx(-3.93, abs=0.005)


def test_nve_energy_conservation(bulk_nve_run):
    atoms, res = bulk_nve_run
    p = res.production
    d = energy_drift(p["Time"], p["TotEng"], len(atoms))
    ke_fluct = np.std(p["KinEng"]) / len(atoms)
    # Project-defined acceptance criterion (see docs/validation.md): both the
    # linear drift over the run and the residual total-energy noise must be
    # < 1 % of the physical kinetic-energy fluctuation, so integration error is
    # negligible against the thermal signal. Measured margin is ~100x.
    run_length = p["Time"][-1] - p["Time"][0]
    assert abs(d.slope_eV_per_atom_per_ps * run_length) < 0.01 * ke_fluct
    assert d.fluctuation_std_eV_per_atom < 0.01 * ke_fluct


def test_nvt_equilibration_temperature(bulk_nve_run):
    atoms, res = bulk_nve_run
    T = res.equilibration["Temp"]
    late = T[len(T) // 2:]
    # mean within 3 expected standard deviations of the target
    assert abs(late.mean() - 300) < 3 * expected_temperature_std(300, len(atoms))


def test_trajectory_rdf_msd_on_real_output(bulk_nve_run):
    atoms, res = bulk_nve_run
    frames = read_dump(res.trajectory)
    assert len(frames) == 10000 // 100 + 1
    f = frames[-1]
    snap = atoms.copy()
    snap.set_positions(f.array("x", "y", "z"))
    r, g = rdf(snap, r_max=6.0, n_bins=120)
    assert r[np.argmax(g)] == pytest.approx(4.08 / np.sqrt(2), abs=0.15)
    assert np.median(coordination_numbers(snap, 3.5)) == 12  # still FCC at 300 K
    u = np.stack([fr.array("xu", "yu", "zu") for fr in frames])
    m = msd(u)
    # solid: MSD plateaus at vibrational amplitude, far below a nearest-neighbour hop
    assert m[-1] < 0.1 * (4.08 / np.sqrt(2)) ** 2
