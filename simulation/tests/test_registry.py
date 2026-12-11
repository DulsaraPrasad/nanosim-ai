import shutil

import pytest

from simulation.potentials import registry


def test_au_potential_loads_and_checksum_matches():
    pot = registry.load_potential("au_eam_foiles1986")
    assert pot.elements == ["Au"] and pot.units == "metal" and pot.pair_style == "eam"
    assert pot.doi == "10.1103/PhysRevB.33.7983"


def test_checksum_mismatch_is_rejected(tmp_path, monkeypatch):
    files = tmp_path / "files"
    shutil.copytree(registry.FILES_DIR, files)
    (files / "Au_u3.eam").write_text("corrupted")
    monkeypatch.setattr(registry, "FILES_DIR", files)
    with pytest.raises(registry.PotentialIntegrityError):
        registry.load_potential("au_eam_foiles1986")


def test_unknown_potential():
    with pytest.raises(KeyError):
        registry.load_potential("does_not_exist")
