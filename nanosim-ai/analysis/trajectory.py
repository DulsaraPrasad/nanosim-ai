"""Reader for LAMMPS ``dump custom`` text trajectories."""
from __future__ import annotations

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


def read_dump(path: Path) -> list[Frame]:
    """Read every frame. Requires orthogonal boxes (no tilt factors)."""
    lines = Path(path).read_text().splitlines()
    frames: list[Frame] = []
    i = 0
    while i < len(lines):
        if not lines[i].startswith("ITEM: TIMESTEP"):
            i += 1
            continue
        step = int(lines[i + 1])
        n = int(lines[i + 3])
        box_hdr = lines[i + 4].split()
        if "xy" in box_hdr:
            raise NotImplementedError("triclinic dumps not supported yet")
        boundary = box_hdr[3:6]
        bounds = np.array([[float(v) for v in lines[i + 5 + k].split()[:2]] for k in range(3)])
        names = lines[i + 8].split()[2:]
        data = np.array([l.split() for l in lines[i + 9:i + 9 + n]], dtype=float)
        if data.shape != (n, len(names)):
            raise ValueError(f"truncated frame at timestep {step}")
        order = np.argsort(data[:, names.index("id")]) if "id" in names else slice(None)
        cols = {nm: data[order, k] for k, nm in enumerate(names)}
        frames.append(Frame(step, bounds, boundary, cols))
        i += 9 + n
    if not frames:
        raise ValueError(f"no frames in {path}")
    return frames
