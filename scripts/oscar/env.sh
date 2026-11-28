# Sourced by the job scripts: repo root, venv, one BLAS/torch thread per process.
cd "${SLURM_SUBMIT_DIR:-$HOME/hai-multiagent}"
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is)"
