# NanoSim AI – Intelligent Molecular Dynamics Laboratory

**Status: Phase 1 core (simulation engine + basic analysis) – working and tested. Local browser GUI implemented.**
The production API, database, AI assistant and ML are **NOT IMPLEMENTED** yet.

> LAMMPS calculates. ASE constructs. Python analyzes. The browser visualizes. ML discovers patterns. AI explains.

## What works now
- FCC supercells and spherical nanoparticles (ASE), exported as LAMMPS data files.
- Potential registry with provenance and enforced SHA-256 checksums (Au EAM, Foiles et al. 1986).
- LAMMPS runs via the Python module: CG minimisation → NVT equilibration → NVT or NVE production.
- Local browser GUI for configuring gold nanoparticle runs, viewing thermodynamic output, and exploring 3D trajectories plus ASE G2 reference molecules (display-only).
- Every run directory is self-contained: input, structure, potential copy, log, trajectory and `run_metadata.json` (versions, checksums, seed, settings).
- Analysis: energy drift, block-averaged statistics, RDF (periodic), pair-distance density (isolated particles), coordination numbers and MSD from unwrapped coordinates.
- 31 tests, including real LAMMPS runs. See `docs/validation.md` for numbers.

## Install (Linux, Miniforge, isolated – system Python untouched)
```bash
bash scripts/check_environment.sh > env_report.txt   # read-only inspection
bash scripts/setup_env.sh                              # creates conda env "nanosim"
conda deactivate && conda activate nanosim             # picks up LD_LIBRARY_PATH for MPI
pytest -q                                              # expect 31 passed
```
The LAMMPS PyPI wheel needs `libmpi.so.12`; it comes from the `mpich` wheel, and `setup_env.sh` puts `$CONDA_PREFIX/lib` on `LD_LIBRARY_PATH`.

## First simulation
```bash
python -m scripts.validate_au_potential                     # bulk a0, Ecoh, B (≈1 s)
python -m examples.gold_nanoparticle.run_demo               # 5 nm Au, 300 K, 20+50 ps
python -m examples.gold_nanoparticle.run_demo --diameter 2.5 --prod-ps 10   # quick test
```
The full demo took about 3 minutes on one 2.3 GHz Xeon core. Output goes to `storage/simulations/au_np_5nm_300K/`.

## Local GUI
Start the browser-based interface from the repository root in the environment set up above:
```bash
python -m frontend.app
```
Open `http://127.0.0.1:8765` to configure gold nanoparticle runs, launch simulations, and inspect saved thermodynamic output and analysis summaries. Simulations run locally in a separate process; stop the GUI with `Ctrl+C`.
The 3D structure studio also includes the ASE G2 reference molecule library for browsing; these reference geometries are display-only and are not simulation-ready.

![NanoSim dashboard with the interactive 3D gold nanoparticle viewer and simulation controls](docs/images/nanosim-dashboard.png)

## Interpreting the output
- `thermo_production.csv`: Step, Time (ps), Temp (K), PotEng/KinEng/TotEng (eV, whole system), Press.
- `analysis_summary.json`:
  - `temperature_K`: should average the target; σ should be near T·√(2/3N).
  - `potential_energy_eV_per_atom`: first and second production halves should agree (equilibration check).
  - `coordination_histogram`: 12 = bulk-like FCC interior; < 12 = surface, edge and vertex atoms.
  - `msd_*`: a plateau means a vibrating solid; linear growth would mean diffusion.
- The pressure column is **not** a meaningful hydrostatic pressure for an isolated particle (shrink-wrapped vacuum box).

A reference copy of these outputs (excluding the 32 MB trajectory) is in `examples/gold_nanoparticle/reference_run/`.

## Layout
`simulation/` (structures, potentials, engine) · `analysis/` · `scripts/` · `examples/` · `docs/` · `tests/`.
`frontend/` contains the local browser GUI; `backend/`, `ai/`, `database/` and `docker/` remain placeholders for later phases.
