#!/usr/bin/env bash
# Create an isolated NanoSim AI environment with Miniforge. Does NOT touch system Python.
# Prerequisite: Miniforge installed (https://github.com/conda-forge/miniforge).
set -euo pipefail
ENV=nanosim
mamba create -y -n "$ENV" python=3.12
eval "$(conda shell.bash hook)"
conda activate "$ENV"
pip install -r "$(dirname "$0")/../requirements.lock.txt"
# The LAMMPS wheel loads libmpi.so.12 shipped by the `mpich` wheel into $CONDA_PREFIX/lib.
conda env config vars set LD_LIBRARY_PATH="$CONDA_PREFIX/lib"
echo "Done. Run: conda deactivate && conda activate $ENV && pytest -q"
