#!/usr/bin/env bash
# NanoSim AI - Task 1: inspect the development machine. Read-only: installs nothing.
# Usage: bash scripts/check_environment.sh > env_report.txt
echo "== OS ==";        cat /etc/os-release 2>/dev/null | grep -E '^(PRETTY_NAME|VERSION_ID|UBUNTU_CODENAME)='; uname -srm
echo "== CPU ==";       lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket'; grep -qw avx2 /proc/cpuinfo && echo 'AVX2: yes' || echo 'AVX2: no'
echo "== Memory ==";    free -h | head -2
echo "== Disk (home) =="; df -h "$HOME" | tail -1
echo "== GPU ==";       lspci 2>/dev/null | grep -iE 'vga|3d|display'; command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "== Python ==";    for p in python3 python3.11 python3.12 python3.13; do command -v $p >/dev/null && echo "$p -> $($p --version 2>&1) ($(command -v $p))"; done
echo "== Package managers =="
for t in pip3 conda mamba micromamba pipx git node npm docker; do
  if command -v $t >/dev/null; then echo "$t: $($t --version 2>&1 | head -1)"; else echo "$t: not found"; fi
done
echo "== LAMMPS =="
for t in lmp lmp_serial lmp_mpi; do command -v $t >/dev/null && { echo "$t at $(command -v $t)"; $t -h 2>/dev/null | grep -A2 -E 'Large-scale|Installed packages' | head -6; }; done
python3 -c "import lammps; print('python lammps module', lammps.__version__)" 2>/dev/null || echo "python lammps module: not importable with system python3"
echo "== Selected system Python packages =="
python3 - <<'PY' 2>/dev/null
import importlib
for m in ("numpy","scipy","ase","pandas","matplotlib","MDAnalysis","ovito","sklearn"):
    try: print(m, importlib.import_module(m).__version__)
    except Exception: print(m, "not installed")
PY
