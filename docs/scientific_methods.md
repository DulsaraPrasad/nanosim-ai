# Scientific methods

**Units:** LAMMPS `metal` (Å, eV, ps, K, bar). Energies in thermo output are totals (`thermo_modify norm no`).

**Integration:** velocity Verlet. Nose–Hoover thermostat with damping τ = 100 fs (100 steps at 1 fs). The time step was justified by an NVE Δt scan (docs/validation.md).

**Initialisation:** CG minimisation (etol 1e-12, ftol 1e-8 eV/Å), then Gaussian velocities at T with zero linear momentum. For isolated particles, angular momentum is also zeroed (`rot yes`). Seeds are recorded.

**Isolated nanoparticles:** `boundary s s s` (shrink-wrapped, non-periodic); the particle starts with 15 Å of vacuum. The sphere is cut from ideal FCC sites centred on an atom, with no faceting. Global pressure is not interpretable. NPT is not used.

**Temperature:** LAMMPS subtracts 3 degrees of freedom for zeroed momentum. For a 3925-atom particle, the 3 additional rotational DOF change T by < 0.03 % (not corrected).

**Statistics:** means ± standard error from 5 non-overlapping blocks (`analysis.energy.block_average`). This approximates time correlation; it is not exact.

**RDF:** g(r) normalised by N·ρ·(exact shell volume), periodic minimum image via ASE neighbour lists, r_max ≤ half the cell width. For particles, dn/dr per atom is used instead (bulk density undefined). Peaks must be searched inside the shell of interest.

**Coordination:** neighbours within 3.5 Å, between the Au 1st (2.885 Å) and 2nd (4.08 Å) FCC shells.

**MSD:** from unwrapped coordinates (`xu yu zu`) with centre-of-mass drift removed. A diffusion coefficient (Einstein relation, D = slope/6) is only meaningful in a demonstrated linear regime and is not computed for solids.
