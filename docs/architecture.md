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

Planned (NOT IMPLEMENTED): FastAPI + WebSocket progress, Celery/Redis workers, PostgreSQL, React/Three.js viewer, AI assistant, ML.
