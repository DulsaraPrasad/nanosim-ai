"""Interatomic potential registry.

Each potential is described by a JSON file in ``metadata/`` and its parameter
file in ``files/``. Loading a potential always verifies the SHA-256 checksum,
so a modified or corrupted parameter file can never be used silently.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
METADATA_DIR = _ROOT / "metadata"
FILES_DIR = _ROOT / "files"


class PotentialIntegrityError(RuntimeError):
    """Raised when a potential file is missing or its checksum does not match."""


@dataclass(frozen=True)
class Potential:
    id: str
    material: str
    elements: list[str]
    family: str
    pair_style: str
    pair_coeff: str
    file: str
    sha256: str
    units: str
    cutoff_angstrom: float
    source_publication: str
    doi: str
    repository: str
    license: str
    applicability: str
    known_limitations: list[str]
    validation_status: str
    extra: dict = field(default_factory=dict)

    @property
    def path(self) -> Path:
        return FILES_DIR / self.file

    def lammps_commands(self, file_ref: str | None = None) -> list[str]:
        """Return the pair_style / pair_coeff lines for a LAMMPS input.

        ``file_ref`` overrides how the parameter file is referenced (e.g. a
        bare file name copied into a self-contained run directory).
        """
        ref = file_ref if file_ref is not None else str(self.path)
        return [
            f"pair_style {self.pair_style}",
            f"pair_coeff {self.pair_coeff.format(file=ref)}",
        ]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_KNOWN = set(Potential.__dataclass_fields__) - {"extra"}


def load_potential(potential_id: str) -> Potential:
    meta_path = METADATA_DIR / f"{potential_id}.json"
    if not meta_path.exists():
        raise KeyError(f"Unknown potential '{potential_id}'")
    raw = json.loads(meta_path.read_text())
    pot = Potential(**{k: v for k, v in raw.items() if k in _KNOWN},
                    extra={k: v for k, v in raw.items() if k not in _KNOWN})
    if not pot.path.exists():
        raise PotentialIntegrityError(f"Parameter file missing: {pot.path}")
    actual = sha256_of(pot.path)
    if actual != pot.sha256:
        raise PotentialIntegrityError(
            f"Checksum mismatch for {pot.file}: expected {pot.sha256}, got {actual}")
    return pot


def list_potentials() -> list[str]:
    return sorted(p.stem for p in METADATA_DIR.glob("*.json"))
