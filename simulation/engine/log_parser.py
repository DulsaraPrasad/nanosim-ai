"""Parse thermodynamic output blocks from a LAMMPS log file."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def parse_thermo_blocks(log_path: Path) -> list[dict[str, np.ndarray]]:
    """Return one dict of column -> array per ``run``/``minimize`` block.

    A block starts at a header line beginning with ``Step`` and ends at the
    ``Loop time`` line LAMMPS prints when the run finishes. Lines that are not
    purely numeric (warnings) inside a block are skipped. An unterminated block
    raises, because it means the run did not finish.
    """
    blocks: list[dict[str, np.ndarray]] = []
    header: list[str] | None = None
    rows: list[list[float]] = []
    for line in Path(log_path).read_text().splitlines():
        parts = line.split()
        if parts and parts[0] == "Step":
            header, rows = parts, []
            continue
        if header is None:
            continue
        if line.startswith("Loop time"):
            data = np.array(rows, dtype=float).reshape(-1, len(header))
            blocks.append({name: data[:, i] for i, name in enumerate(header)})
            header = None
            continue
        if len(parts) == len(header):
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                pass
    if header is not None:
        raise RuntimeError(f"{log_path}: thermo block not terminated; run incomplete")
    return blocks
