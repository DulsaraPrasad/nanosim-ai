# Potential registry

One JSON per potential in `simulation/potentials/metadata/` and its parameter file in `files/`. Required fields: id, material, elements, family, pair_style, pair_coeff template, file, sha256, units, cutoff, source publication, DOI, repository URL, license, applicability, known limitations, validation status.

| ID | Elements | Style | Source | Status |
|---|---|---|---|---|
| au_eam_foiles1986 | Au | eam (funcfl) | Foiles, Baskes & Daw, PRB 33, 7983 (1986), doi:10.1103/PhysRevB.33.7983; file from LAMMPS tag stable_22Jul2025 (GPL-2.0) | Bulk EOS validated |

**Adding a potential:** obtain the file from an authoritative source (LAMMPS distribution, NIST IPR, OpenKIM), record provenance and licence, compute its SHA-256, then add a validation test against the publication's reported properties *before* exposing the material.
