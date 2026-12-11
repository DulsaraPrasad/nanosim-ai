"""Local web interface for running and inspecting NanoSim simulations."""
from __future__ import annotations

import csv
import json
import math
import re
import subprocess
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from ase.collections import g2
from ase.data import chemical_symbols, covalent_radii
from ase.neighborlist import neighbor_list
from analysis.trajectory import iter_dump
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_DIR = Path(__file__).resolve().parent / "public"
RUNS_DIR = ROOT / "storage" / "simulations"
RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9_.-]{1,80}\Z")
JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


def list_molecules() -> list[dict[str, Any]]:
    """List the ASE G2 reference geometries available for display."""
    catalog = []
    for name in g2.names:
        atoms = g2[name]
        catalog.append({
            "name": name,
            "formula": atoms.get_chemical_formula(),
            "atom_count": len(atoms),
        })
    return sorted(catalog, key=lambda molecule: molecule["name"].casefold())


def get_molecule(name: str) -> dict[str, Any] | None:
    """Return a reference molecular geometry for display, not simulation."""
    if name not in g2.names:
        return None
    atoms = g2[name]
    atoms.set_pbc(False)
    positions = atoms.get_positions()
    elements = [chemical_symbols[number] for number in atoms.numbers]
    radii = np.maximum(covalent_radii[atoms.numbers] * 0.8, 0.2)
    pair_cutoffs = covalent_radii[atoms.numbers] * 1.2
    pair_indices = neighbor_list("ij", atoms, pair_cutoffs)
    bonds = sorted({
        (int(left), int(right))
        for left, right in zip(*pair_indices)
        if left < right
    })
    coordination = np.zeros(len(atoms), dtype=int)
    for left, right in bonds:
        coordination[left] += 1
        coordination[right] += 1
    return {
        "kind": "molecule",
        "name": name,
        "formula": atoms.get_chemical_formula(),
        "atom_count": len(atoms),
        "atom_ids": list(range(1, len(atoms) + 1)),
        "elements": elements,
        "radii_angstrom": radii.tolist(),
        "bonds": [list(bond) for bond in bonds],
        "source": "ASE G2 reference geometry",
        "frames": [{
            "timestep": 0,
            "time_ps": 0.0,
            "positions_angstrom": positions.tolist(),
            "coordination": coordination.tolist(),
        }],
    }


def _coordination_counts(positions: np.ndarray, cutoff: float) -> list[int]:
    neighbors = cKDTree(positions).query_ball_point(
        positions, np.nextafter(cutoff, 0.0), return_length=True
    )
    return (neighbors - 1).astype(int).tolist()


def validate_run_request(payload: Any) -> dict[str, int | float]:
    """Validate and normalize values accepted by the local run endpoint."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")

    fields = {
        "diameter": (1.0, 5.0),
        "temperature": (1.0, 3000.0),
        "equil_ps": (0.0, 100.0),
        "prod_ps": (0.1, 100.0),
        "seed": (1, 2_147_483_647),
    }
    values: dict[str, int | float] = {}
    for name, (minimum, maximum) in fields.items():
        value = payload.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number.")
        if not math.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(f"{name} must be between {minimum:g} and {maximum:g}.")
        values[name] = int(value) if name == "seed" else float(value)
    return values


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def list_runs() -> list[dict[str, Any]]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    with JOBS_LOCK:
        jobs = {key: value.copy() for key, value in JOBS.items()}
    for directory in RUNS_DIR.iterdir():
        if not directory.is_dir():
            continue
        metadata = _read_json(directory / "run_metadata.json")
        summary = _read_json(directory / "analysis_summary.json")
        job = jobs.get(directory.name, {})
        if not metadata and not summary and not job:
            continue
        records.append({
            "id": directory.name,
            "status": job.get("status", "completed" if summary else "unknown"),
            "error": job.get("error"),
            "metadata": metadata,
            "summary": summary,
            "updated_at": datetime.fromtimestamp(
                directory.stat().st_mtime, timezone.utc
            ).isoformat(),
        })
    known_ids = {record["id"] for record in records}
    for run_id, job in jobs.items():
        if run_id not in known_ids:
            records.append({
                "id": run_id,
                "status": job.get("status", "unknown"),
                "error": job.get("error"),
                "metadata": None,
                "summary": None,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })
    records.sort(key=lambda item: item["updated_at"], reverse=True)
    return records


def get_run(run_id: str) -> dict[str, Any] | None:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        return None
    directory = RUNS_DIR / run_id
    if not directory.is_dir():
        return None
    record = next((item for item in list_runs() if item["id"] == run_id), None)
    if record is None:
        return None

    thermo = []
    thermo_path = directory / "thermo_production.csv"
    if thermo_path.is_file():
        with thermo_path.open(newline="") as file:
            for row in csv.DictReader(file):
                try:
                    thermo.append({
                        key: float(row[key])
                        for key in ("Time", "Temp", "PotEng", "TotEng")
                    })
                except (KeyError, ValueError):
                    continue
    record["thermo"] = thermo
    return record


def get_structure(run_id: str, max_frames: int = 24) -> dict[str, Any] | None:
    """Return exact atom positions and coordination for sampled trajectory frames."""
    if max_frames < 1:
        raise ValueError("max_frames must be positive.")
    record = get_run(run_id)
    if record is None or record["summary"] is None:
        return None

    directory = RUNS_DIR / run_id
    expected_frames = int(record["summary"]["production_frames"])
    if expected_frames < 1:
        raise ValueError("Run summary has no production frames.")
    selected = {
        round(index * (expected_frames - 1) / (min(expected_frames, max_frames) - 1))
        for index in range(min(expected_frames, max_frames))
    } if expected_frames > 1 else {0}
    timestep_fs = float(record["metadata"]["settings"]["timestep_fs"])
    cutoff = float(record["summary"]["coordination_cutoff_angstrom"])
    if not math.isfinite(timestep_fs) or timestep_fs <= 0:
        raise ValueError("Run metadata has an invalid timestep.")
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Run summary has an invalid coordination cutoff.")

    frames = []
    atom_ids: list[int] | None = None
    frame_count = 0
    for frame_index, frame in enumerate(iter_dump(directory / "trajectory.lammpstrj")):
        frame_count += 1
        if frame_index not in selected:
            continue
        positions = frame.array("x", "y", "z")
        ids = frame.columns["id"].astype(int).tolist()
        if atom_ids is None:
            atom_ids = ids
        elif ids != atom_ids:
            raise ValueError(f"Atom identities changed at timestep {frame.timestep}.")
        coordination = _coordination_counts(positions, cutoff)
        frames.append({
            "timestep": frame.timestep,
            "time_ps": frame.timestep * timestep_fs / 1000.0,
            "positions_angstrom": positions.tolist(),
            "coordination": coordination,
        })

    if frame_count != expected_frames:
        raise ValueError(
            f"Run summary declares {expected_frames} frames but trajectory contains "
            f"{frame_count}."
        )
    if not frames or atom_ids is None:
        raise ValueError("Trajectory contains no atom frames.")
    expected_atoms = int(record["summary"]["n_atoms"])
    if len(atom_ids) != expected_atoms:
        raise ValueError(
            f"Run summary declares {expected_atoms} atoms but trajectory contains "
            f"{len(atom_ids)}."
        )
    return {
        "kind": "trajectory",
        "run_id": run_id,
        "atom_count": len(atom_ids),
        "atom_ids": atom_ids,
        "source_frame_count": frame_count,
        "coordination_cutoff_angstrom": cutoff,
        "frames": frames,
    }


def _run_simulation(run_id: str, values: dict[str, int | float]) -> None:
    with JOBS_LOCK:
        JOBS[run_id]["status"] = "running"
    command = [
        sys.executable, "-m", "examples.gold_nanoparticle.run_demo",
        "--diameter", str(values["diameter"]),
        "--temperature", str(values["temperature"]),
        "--equil-ps", str(values["equil_ps"]),
        "--prod-ps", str(values["prod_ps"]),
        "--seed", str(values["seed"]),
        "--name", run_id,
    ]
    try:
        result = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, check=False
        )
        if result.returncode:
            message = result.stderr.strip() or result.stdout.strip()
            with JOBS_LOCK:
                JOBS[run_id].update(
                    status="failed",
                    error=(message[-2000:] or f"Simulation exited with {result.returncode}."),
                )
            return
        if not (RUNS_DIR / run_id / "analysis_summary.json").is_file():
            with JOBS_LOCK:
                JOBS[run_id].update(
                    status="failed", error="Simulation finished without an analysis summary."
                )
            return
        with JOBS_LOCK:
            JOBS[run_id].update(status="completed", error=None)
    except OSError as error:
        with JOBS_LOCK:
            JOBS[run_id].update(status="failed", error=str(error))


class NanoSimHandler(BaseHTTPRequestHandler):
    server_version = "NanoSimGUI/1.0"

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if path == "/api/runs":
            self._send_json(200, {"runs": list_runs()})
            return
        if path == "/api/molecules":
            self._send_json(200, {"molecules": list_molecules()})
            return
        if path.startswith("/api/molecules/"):
            name = path.removeprefix("/api/molecules/")
            try:
                molecule = get_molecule(name)
            except (ValueError, RuntimeError, KeyError, NotImplementedError) as error:
                self._send_json(500, {"error": str(error)})
                return
            if molecule is None:
                self._send_json(404, {"error": "Molecule not found."})
            else:
                self._send_json(200, molecule)
            return
        if path.startswith("/api/runs/") and path.endswith("/structure"):
            run_id = path.removeprefix("/api/runs/").removesuffix("/structure")
            try:
                record = get_structure(run_id.rstrip("/"))
            except (OSError, ValueError, RuntimeError, KeyError, NotImplementedError) as error:
                self._send_json(500, {"error": str(error)})
                return
            if record is None:
                self._send_json(404, {"error": "Simulation structure not found."})
            else:
                self._send_json(200, record)
            return
        if path.startswith("/api/runs/"):
            record = get_run(path.removeprefix("/api/runs/"))
            if record is None:
                self._send_json(404, {"error": "Simulation not found."})
            else:
                self._send_json(200, record)
            return
        if path not in ("/", "/index.html"):
            self._send_json(404, {"error": "Not found."})
            return
        body = (PUBLIC_DIR / "index.html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/runs":
            self._send_json(404, {"error": "Not found."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 4096:
                raise ValueError("Request body must be between 1 and 4096 bytes.")
            payload = json.loads(self.rfile.read(length))
            values = validate_run_request(payload)
        except (ValueError, json.JSONDecodeError) as error:
            self._send_json(400, {"error": str(error)})
            return

        with JOBS_LOCK:
            if any(job["status"] in ("queued", "running") for job in JOBS.values()):
                self._send_json(409, {"error": "A simulation is already running."})
                return
            run_id = (
                f"au_np_{values['diameter']:g}nm_{values['temperature']:g}K_"
                f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
            )
            JOBS[run_id] = {"status": "queued", "error": None}
        threading.Thread(
            target=_run_simulation, args=(run_id, values), daemon=True
        ).start()
        self._send_json(202, {"id": run_id, "status": "queued"})

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[NanoSim] {self.address_string()} {format % args}")


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8765), NanoSimHandler)
    print("NanoSim GUI is ready at http://127.0.0.1:8765 (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping NanoSim GUI.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
