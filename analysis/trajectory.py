"""Reader for LAMMPS ``dump custom`` text trajectories."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Frame:
    timestep: int
    box_bounds: np.ndarray          # (3, 2) lo/hi in Å
    boundary: list[str]             # e.g. ["pp","pp","pp"]
    columns: dict[str, np.ndarray]  # per-atom columns, sorted by id

    def array(self, *names: str) -> np.ndarray:
        return np.column_stack([self.columns[n] for n in names])


def iter_dump(path: Path) -> Iterator[Frame]:
    """Yield frames from a LAMMPS text dump without retaining earlier frames."""
    with Path(path).open() as file:
        line = file.readline()
        while line:
            if not line.startswith("ITEM: TIMESTEP"):
                line = file.readline()
                continue

            step_line = file.readline()
            atom_count_header = file.readline()
            atom_count_line = file.readline()
            box_header = file.readline().split()
            if not step_line or not atom_count_header.startswith("ITEM: NUMBER OF ATOMS"):
                raise ValueError(f"malformed dump header in {path}")
            if not atom_count_line or not box_header or box_header[0:2] != ["ITEM:", "BOX"]:
                raise ValueError(f"malformed box header in {path}")
            step = int(step_line)
            atom_count = int(atom_count_line)
            if "xy" in box_header:
                raise NotImplementedError("triclinic dumps not supported yet")
            bounds_rows = []
            for _ in range(3):
                row = file.readline().split()
                if len(row) < 2:
                    raise ValueError(f"truncated box bounds at timestep {step}")
                bounds_rows.append([float(value) for value in row[:2]])
            bounds = np.array(bounds_rows)
            atom_header = file.readline().split()
            if atom_header[:2] != ["ITEM:", "ATOMS"]:
                raise ValueError(f"malformed atom header at timestep {step}")
            names = atom_header[2:]
            data = np.empty((atom_count, len(names)), dtype=float)
            for index in range(atom_count):
                fields = file.readline().split()
                if len(fields) != len(names):
                    raise ValueError(f"truncated frame at timestep {step}")
                data[index] = fields
            order = np.argsort(data[:, names.index("id")]) if "id" in names else slice(None)
            columns = {name: data[order, index] for index, name in enumerate(names)}
            yield Frame(step, bounds, box_header[3:6], columns)
            line = file.readline()


def read_dump(path: Path) -> list[Frame]:
    """Read every frame. Requires orthogonal boxes (no tilt factors)."""
    frames = list(iter_dump(path))
    if not frames:
        raise ValueError(f"no frames in {path}")
    return frames
