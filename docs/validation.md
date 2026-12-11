# Validation record

All values below were produced by code in this repository; nothing is hard-coded.
Verified on 2026-12-11: Ubuntu 24.04, Python 3.12, LAMMPS 22 Jul 2025 (PyPI wheel 2025.7.22.4.0), 1 CPU core.

## Structure (simulation/tests/test_structures.py) — PASS
- 3x3x3 conventional FCC Au supercell: 108 atoms, cubic 12.24 Å cell, periodic.
- Nearest-neighbour distance a/√2 = 2.885 Å, no overlaps.
- Spherical particles: radius bound respected, vacuum on all sides, atom count within 10 % of the continuum estimate.

## Potential: au_eam_foiles1986 — PASS (bulk equation of state)
Method: LAMMPS single-point energies of a 256-atom periodic cell at 21 lattice constants (3.98–4.18 Å), Birch–Murnaghan fit (`scripts/validate_au_potential.py`).

| Property | NanoSim AI | Foiles–Baskes–Daw 1986 fit target | Tolerance |
|---|---|---|---|
| a₀ (Å) | 4.0800 | 4.08 | ±0.005 |
| E_coh (eV/atom) | 3.9300 | 3.93 | ±0.005 |
| B (GPa) | 166.7 | 167 (1.67×10¹² erg/cm³) | ±0.5 |

Tolerance = half a unit in the last digit reported by the reference. These functions are constructed so that FCC energy follows the Rose universal equation of state with these three inputs, so exact reproduction is expected; agreement verifies file integrity, atom mapping, units and our pipeline, not predictive accuracy. Note the experimental Au cohesive energy is often quoted as 3.81 eV/atom; the potential's 3.93 eV is its own fitting target.

## Physical: NVE energy conservation (tests/test_workflow.py) — PASS
108-atom bulk, 5 ps NVT at 300 K, then 10 ps NVE.

| Δt (fs) | Drift over 10 ps (eV/atom) | E_tot noise (eV/atom) | KE fluctuation (eV/atom) |
|---|---|---|---|
| 1 | +3.2e-07 | 1.8e-07 | 2.2e-03 |
| 2 | −7.9e-07 | 6.4e-07 | 2.2e-03 |
| 5 | +5.7e-06 | 3.9e-06 | 2.2e-03 |

Noise scales ≈ Δt², as expected for velocity Verlet. Project acceptance criterion: drift and noise < 1 % of the kinetic-energy fluctuation. 1 fs passes with ~100× margin; 2 fs would also pass.

## Physical: NVT thermostat — PASS
Equilibration mean temperature within 3 canonical standard deviations, T·√(2/3N), of the target.

## Analysis modules (analysis/tests) — PASS
- RDF of a perfect FCC lattice integrates to exactly 12 then 18 neighbours; peak at a/√2.
- MSD reproduces the analytic ballistic result and removes centre-of-mass drift.
- Energy drift recovers a known slope.
- Regression test: the first-shell peak must be searched below the first minimum (see the reference run notes).

## Reference run: 5 nm Au particle, NVT 300 K — results, not a validation pass
`examples/gold_nanoparticle/reference_run/`. 3925 atoms, `boundary s s s`, minimise → 20 ps NVT → 50 ps NVT, Δt = 1 fs, Nose–Hoover τ = 100 fs, seed 4928459.
- T = 300.03 ± 0.09 K (5-block SEM); observed σ_T 4.08 K vs canonical estimate 3.91 K.
- PE = −3.76700 eV/atom; first and second production halves agree within 2 combined SEM (equilibrated by this criterion).
- First-shell peak 2.875 Å (bin 0.01 Å). 71 % of atoms are 12-coordinated at a 3.5 Å cutoff; 23 atoms show 13, attributed to second-shell neighbours crossing the cutoff thermally in this snapshot.
- MSD (centre-of-mass removed) plateaus: core 0.081 → 0.080 Å² from 25 to 50 ps; surface atoms 0.133 Å² vs core 0.083 Å². Solid, no diffusive regime, so no diffusion coefficient is reported.
- Determinism: a repeat run with the same seed and build gave bit-identical results.

## NOT YET VALIDATED
- Comparison of vibrational amplitudes with experimental Debye–Waller factors.
- Independent cross-check of RDF/coordination against OVITO.
- Finite-size and run-length sensitivity; melting behaviour; surface energies.
- Rotational contributions to nanoparticle MSD (angular momentum is zeroed at start only).
