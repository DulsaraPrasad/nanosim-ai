# Architecture (Phase 1)

```
ASE builders ──► LAMMPS data file ──┐
Potential registry (checksummed) ───┼─► runner.build_input ─► LAMMPS (Python module) ─► log, dump
MDSettings (validated) ─────────────┘                                                    │
analysis/* ◄── log_parser, trajectory reader ◄──────────────────────────────────────────┘
```
- `simulation/structures/builders.py`: geometry only, no physics.
- `simulation/potentials/registry.py`: metadata + integrity. Loading always verifies SHA-256.
- `simulation/engine/runner.py`: input generation and execution, writing reproducibility metadata. It runs LAMMPS **in-process**; the Phase 4 API must call it from an isolated worker process (Celery or subprocess) with CPU, memory and time limits.
- `analysis/`: pure functions on NumPy arrays and ASE Atoms, independently unit-tested.

Implemented locally: a browser GUI served by `python -m frontend.app`; it launches simulations in separate Python processes and visualizes trajectory coordinates plus ASE G2 reference molecules in an interactive 3D atom viewer. Reference molecules are display-only; simulation potentials remain Au-only.

Planned (NOT IMPLEMENTED): production FastAPI + WebSocket API, managed workers, PostgreSQL, AI assistant and ML.
