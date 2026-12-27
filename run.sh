#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
jobscount=${2:-6}
mkdir -p results weights data logs paper
case "$1" in
    full)
        if [[ -n "$(find data weights -type f -print -quit)" ]]; then
            echo "For a fresh run, extract just the scripts and notes into an empty directory (see README.md)." >&2
            exit 2
        fi
        bash build.sh
        python design.py "$jobscount"
        python extra_data.py "$jobscount"
        python neural.py "$jobscount"
        python bond.py "$jobscount"
        python balanced.py "$jobscount"
        python extra.py "$jobscount"
        python response.py "$jobscount"
        ;;
    verify)
        bash build.sh
        ;;
    tables) ;;
    *) echo "Use bash run.sh {tables|verify|full} N"; exit 2 ;;
esac
if [[ "$1" != tables ]]; then
    python validation.py
    python limits.py
    python local.py
    python certify.py
    python audit.py
fi
python analysis.py
python robustness.py
python figures.py
python verify.py
