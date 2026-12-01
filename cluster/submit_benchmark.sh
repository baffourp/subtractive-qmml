#!/bin/bash
#SBATCH --job-name=qmml_bench
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --mem=400GB
#SBATCH --time=48:00:00
#SBATCH --output=bench_%j.out
#SBATCH --error=bench_%j.err
# Add the partition/account lines your site requires.

# ---------------------------------------------------------------------------
# Trajectory benchmark against full QM (Fig. 4, Tables S4-S6, S10 of the
# paper): QM regions r = 0, r = 3.5 A, and r = 3.5 A with the embedding
# charges within 2 A of the QM region dropped, on the same frames.
#
# Edit the three paths below for your site, then for example
#
#     METHOD=wB97M-V BASIS=def2-TZVPD sbatch cluster/submit_benchmark.sh
#     STRUCTURE=data/acetate_ean.xyz TRAJ=data/trajectories/md_acetate_ean.traj \
#         SOLUTE=<acetate atom indices> METHOD=wB97M-V BASIS=def2-TZVPD \
#         CONFIGS=r0 sbatch cluster/submit_benchmark.sh
# ---------------------------------------------------------------------------
set -euo pipefail

# --- site-specific: edit these ---------------------------------------------
# module load <python and MPI modules your ORCA build needs>
export ORCA_BIN="${ORCA_BIN:-/path/to/orca/orca}"     # full path, required by ORCA
QMML_VENV="${QMML_VENV:-$SLURM_SUBMIT_DIR/venv}"      # from ./bootstrap_env.sh
# ---------------------------------------------------------------------------

[ -x "$ORCA_BIN" ] || { echo "ERROR: no ORCA at $ORCA_BIN" >&2; exit 1; }
source "$QMML_VENV/bin/activate"
cd "$SLURM_SUBMIT_DIR"

NPROCS="${NPROCS:-16}"          # ORCA ranks per calculation; three run at once
MAXCORE="${MAXCORE:-6000}"      # MB per rank
NFRAMES="${NFRAMES:-25}"
STRUCTURE="${STRUCTURE:-data/ethanol_water.xyz}"
TRAJ="${TRAJ:-data/trajectories/md_sample.traj}"
SOLUTE="${SOLUTE:-}"
METHOD="${METHOD:-wB97M-V}"
BASIS="${BASIS:-def2-TZVPD}"
CONFIGS="${CONFIGS:-r0 r35 r35_ex20}"
TAG="${TAG:-$(printf '%s_%s' "$METHOD" "$BASIS" | tr '[:upper:]' '[:lower:]' | tr -cd '[:alnum:]_')}"

python scripts/preflight.py --orca "$ORCA_BIN"

if [ ! -f "$TRAJ" ]; then
    # MLIP-only Langevin dynamics: 1 ps ramp to 300 K, then 30 ps
    python scripts/prepare_md.py --structure "$STRUCTURE" \
        --temperature 300 --timestep 0.5 --heat-steps 2000 \
        --equil-steps 60000 --traj "$TRAJ" --output "${TRAJ%.traj}_final.xyz"
fi

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run_bench () {        # $1 = tag, rest = extra flags
    local tag="$1"; shift
    python scripts/benchmark_vs_fullqm.py \
        --structure "$STRUCTURE" --trajectory "$TRAJ" --nframes "$NFRAMES" \
        --qm-method "$METHOD" --qm-basis "$BASIS" ${SOLUTE:+--solute "$SOLUTE"} \
        --nprocs "$NPROCS" --maxcore "$MAXCORE" \
        --orca-dir "orca_${TAG}_${tag}" --out "benchmark_${TAG}_${tag}.csv" \
        "$@" > "bench_${TAG}_${tag}.log" 2>&1
}
for c in $CONFIGS; do
    case "$c" in
        r0)       run_bench r0       --qm-radius 0 & ;;
        r35)      run_bench r35      --qm-radius 3.5 & ;;
        r35_ex20) run_bench r35_ex20 --qm-radius 3.5 --exclude-radius 2.0 & ;;
        *) echo "unknown config $c" >&2 ;;
    esac
done
wait
tail -n 12 bench_${TAG}_*.log
