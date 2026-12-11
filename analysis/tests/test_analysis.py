import numpy as np
import pytest

from analysis.energy import block_average, energy_drift
from analysis.msd import msd, msd_multi_origin
from analysis.rdf import coordination_numbers, pair_distance_density, rdf
from simulation.structures.builders import fcc_supercell, spherical_nanoparticle

A = 4.08


def test_rdf_perfect_fcc_shells():
    atoms = fcc_supercell("Au", A, (4, 4, 4))
    r, g = rdf(atoms, r_max=7.0, n_bins=700)
    dr = r[1] - r[0]
    rho = len(atoms) / atoms.get_volume()
    lo, hi = r - dr / 2, r + dr / 2
    n_of_r = np.cumsum(rho * g * 4 / 3 * np.pi * (hi**3 - lo**3))  # exact shell volumes
    # FCC shells: 12 at a/sqrt2, 6 at a, 24 at a*sqrt(1.5)
    assert n_of_r[r < 0.5 * (A / np.sqrt(2) + A)][-1] == pytest.approx(12, abs=1e-9)
    assert n_of_r[r < 0.5 * (A + A * np.sqrt(1.5))][-1] == pytest.approx(18, abs=1e-9)
    assert r[np.argmax(g)] == pytest.approx(A / np.sqrt(2), abs=dr)


def test_rdf_rejects_too_large_rmax_and_nonperiodic():
    atoms = fcc_supercell("Au", A, (2, 2, 2))
    with pytest.raises(ValueError):
        rdf(atoms, r_max=5.0)
    with pytest.raises(ValueError):
        rdf(spherical_nanoparticle("Au", A, 1.5), r_max=5.0)


def test_coordination_bulk_and_particle():
    assert np.all(coordination_numbers(fcc_supercell("Au", A), 3.3) == 12)
    p = spherical_nanoparticle("Au", A, 2.0)
    cn = coordination_numbers(p, 3.3)
    assert cn.max() == 12 and cn.min() < 12  # surface atoms are under-coordinated
    r, dndr = pair_distance_density(p, 3.3, 330)
    assert dndr.sum() * (r[1] - r[0]) == pytest.approx(cn.mean())


def test_msd_ballistic_analytic():
    t = np.arange(20.0)
    v = np.array([[0.1, 0.0, 0.0], [0.0, 0.2, 0.0]])
    x = t[:, None, None] * v[None]
    expected = t**2 * (0.1**2 + 0.2**2) / 2
    assert np.allclose(msd(x, remove_com_drift=False), expected)
    assert np.allclose(msd_multi_origin(x, 10, remove_com_drift=False), expected[:11])


def test_msd_com_drift_removed():
    t = np.arange(10.0)
    x = np.repeat((t[:, None] * np.array([1.0, 0, 0]))[:, None, :], 5, axis=1)
    assert np.allclose(msd(x), 0.0)


def test_energy_drift_and_block_average():
    t = np.linspace(0, 10, 101)
    e = 100 * (-3.9 + 1e-4 * t)  # 100 atoms, known slope
    d = energy_drift(t, e, 100)
    assert d.slope_eV_per_atom_per_ps == pytest.approx(1e-4)
    mean, sem = block_average(np.ones(100) * 2.0)
    assert mean == 2.0 and sem == 0.0


def test_first_shell_peak_of_particle_is_nearest_neighbour():
    # regression: global argmax of un-normalised dn/dr picks the 24-atom
    # third shell (a*sqrt(1.5)); peak must be searched inside the first shell
    p = spherical_nanoparticle("Au", A, 3.0)
    r, d = pair_distance_density(p, 6.0, 600)
    assert r[np.argmax(d)] == pytest.approx(A * np.sqrt(1.5), abs=0.02)
    r, d = pair_distance_density(p, 3.5, 350)
    assert r[np.argmax(d)] == pytest.approx(A / np.sqrt(2), abs=0.01)
