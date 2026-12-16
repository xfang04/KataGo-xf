# Source from the run directory with the training environment already active.
set -euo pipefail
D="$(pwd -P)"
export KATAGO_BASEDIR="$D" KATAGO_ELO_ANCHOR=random
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$D/deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
unset KATAGO_PERF_CONFIG
