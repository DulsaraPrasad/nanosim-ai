import json

import pytest
from ase.collections import g2

from frontend import app
from frontend.app import validate_run_request


def test_validate_run_request_normalizes_values():
    assert validate_run_request({
        "diameter": 2.5,
        "temperature": 300,
        "equil_ps": 5,
        "prod_ps": 10,
        "seed": 42,
    }) == {
        "diameter": 2.5,
        "temperature": 300.0,
        "equil_ps": 5.0,
        "prod_ps": 10.0,
        "seed": 42,
    }


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {"diameter": True, "temperature": 300, "equil_ps": 1, "prod_ps": 2, "seed": 1},
        {"diameter": 5.1, "temperature": 300, "equil_ps": 1, "prod_ps": 2, "seed": 1},
        {"diameter": 2.5, "temperature": float("inf"), "equil_ps": 1, "prod_ps": 2, "seed": 1},
        {"diameter": 2.5, "temperature": 300, "equil_ps": 1, "prod_ps": 0, "seed": 1},
        {"diameter": 2.5, "temperature": 300, "equil_ps": 1, "prod_ps": 2, "seed": 0},
    ],
)
def test_validate_run_request_rejects_invalid_values(payload):
    with pytest.raises(ValueError):
        validate_run_request(payload)


def test_get_run_reads_decimal_run_ids_and_thermo(tmp_path, monkeypatch):
    run_dir = tmp_path / "au_np_2.5nm_300K_test"
    run_dir.mkdir()
    (run_dir / "analysis_summary.json").write_text(json.dumps({"n_atoms": 12}))
    (run_dir / "run_metadata.json").write_text(json.dumps({"n_atoms": 12}))
    (run_dir / "thermo_production.csv").write_text(
        "Step,Time,Temp,PotEng,KinEng,TotEng,Press\n"
        "0,0,300,-40,1,-39,0\n"
        "100,0.1,301,-39,1,-38,0\n"
    )
    monkeypatch.setattr(app, "RUNS_DIR", tmp_path)

    record = app.get_run(run_dir.name)

    assert record["summary"]["n_atoms"] == 12
    assert record["thermo"] == [
        {"Time": 0.0, "Temp": 300.0, "PotEng": -40.0, "TotEng": -39.0},
        {"Time": 0.1, "Temp": 301.0, "PotEng": -39.0, "TotEng": -38.0},
    ]


def test_get_structure_preserves_dump_coordinates_and_neighbor_counts(tmp_path, monkeypatch):
    run_dir = tmp_path / "au_np_1nm_300K_test"
    run_dir.mkdir()
    (run_dir / "run_metadata.json").write_text(json.dumps({
        "n_atoms": 2,
        "settings": {"timestep_fs": 1.0},
    }))
    (run_dir / "analysis_summary.json").write_text(json.dumps({
        "n_atoms": 2,
        "production_frames": 2,
        "coordination_cutoff_angstrom": 3.5,
    }))
    header = (
        "ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n2\n"
        "ITEM: BOX BOUNDS ss ss ss\n-5 5\n-5 5\n-5 5\n"
        "ITEM: ATOMS id type x y z xu yu zu\n"
    )
    trajectory = (
        header.format(step=100)
        + "2 1 2.88 0 0 2.88 0 0\n"
        + "1 1 0 0 0 0 0 0\n"
        + header.format(step=200)
        + "2 1 2.98 0 0 2.98 0 0\n"
        + "1 1 0.1 0 0 0.1 0 0\n"
    )
    (run_dir / "trajectory.lammpstrj").write_text(trajectory)
    monkeypatch.setattr(app, "RUNS_DIR", tmp_path)

    structure = app.get_structure(run_dir.name)

    assert structure["atom_count"] == 2
    assert structure["atom_ids"] == [1, 2]
    assert structure["source_frame_count"] == 2
    assert structure["frames"][0]["positions_angstrom"] == [
        [0.0, 0.0, 0.0],
        [2.88, 0.0, 0.0],
    ]
    assert structure["frames"][1]["positions_angstrom"] == [
        [0.1, 0.0, 0.0],
        [2.98, 0.0, 0.0],
    ]
    assert structure["frames"][0]["coordination"] == [1, 1]
    assert structure["frames"][1]["time_ps"] == 0.2

    summary_path = run_dir / "analysis_summary.json"
    summary_path.write_text(json.dumps({
        "n_atoms": 2,
        "production_frames": 3,
        "coordination_cutoff_angstrom": 3.5,
    }))
    with pytest.raises(ValueError, match="trajectory contains 2"):
        app.get_structure(run_dir.name)


def test_molecule_catalog_includes_all_ase_reference_models():
    catalog = app.list_molecules()

    assert len(catalog) == len(g2.names)
    assert {molecule["name"] for molecule in catalog} == set(g2.names)
    assert all(molecule["atom_count"] > 0 for molecule in catalog)


def test_every_catalog_entry_has_a_displayable_geometry():
    for name in g2.names:
        molecule = app.get_molecule(name)
        assert molecule is not None, name
        assert len(molecule["frames"][0]["positions_angstrom"]) == molecule["atom_count"], name


def test_reference_molecule_preserves_ase_geometry_and_bonds():
    molecule = app.get_molecule("H2O")
    reference = g2["H2O"]

    assert molecule["formula"] == "H2O"
    assert molecule["elements"] == ["O", "H", "H"]
    assert molecule["frames"][0]["positions_angstrom"] == reference.positions.tolist()
    assert len(molecule["bonds"]) == 2
    assert molecule["source"] == "ASE G2 reference geometry"
    assert app.get_molecule("not-a-molecule") is None
