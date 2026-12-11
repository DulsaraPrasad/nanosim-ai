import numpy as np
import pytest

from simulation.structures.builders import (fcc_supercell, min_interatomic_distance,
                                            spherical_nanoparticle)

A_AU = 4.08


def test_3x3x3_fcc_has_108_atoms():
    atoms = fcc_supercell("Au", A_AU, (3, 3, 3))
    assert len(atoms) == 108
    assert np.allclose(atoms.cell.lengths(), 3 * A_AU)
    assert np.allclose(atoms.cell.angles(), 90.0)
    assert all(atoms.pbc)


def test_fcc_nearest_neighbour_distance():
    atoms = fcc_supercell("Au", A_AU)
    assert min_interatomic_distance(atoms) == pytest.approx(A_AU / np.sqrt(2), rel=1e-12)


def test_nanoparticle_geometry():
    p = spherical_nanoparticle("Au", A_AU, diameter_nm=2.0, vacuum=10.0)
    r = np.linalg.norm(p.get_positions() - p.get_positions().mean(axis=0), axis=1)
    assert r.max() <= 10.0 + 1e-9
    assert not any(p.pbc)
    assert min_interatomic_distance(p) == pytest.approx(A_AU / np.sqrt(2), rel=1e-12)
    # atom count close to the continuum estimate (surface makes it inexact)
    expected = 4 / A_AU**3 * 4 / 3 * np.pi * 10.0**3
    assert abs(len(p) - expected) / expected < 0.1
    # vacuum on every side
    pos = p.get_positions()
    assert pos.min() >= 10.0 - 1e-6 and (p.cell.lengths() - pos.max(axis=0)).min() >= 10.0 - 1e-6


def test_invalid_inputs():
    with pytest.raises(ValueError):
        fcc_supercell("Au", -1.0)
    with pytest.raises(ValueError):
        spherical_nanoparticle("Au", A_AU, 0.0)
