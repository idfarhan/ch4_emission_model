#!/bin/bash
#SBATCH --account=aq_model-z5xz2cq4sae-default-cpu
#SBATCH --job-name=ch4_cnn_emi
#SBATCH --output=logs/ch4_cnn_lstm_emi_%j.out
#SBATCH --error=logs/ch4_cnn_lstm_emi_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --time=36:00:00
#SBATCH --partition=compute

set -euo pipefail
mkdir -p logs

MODEL_DIR=/home/mustafa.farhan/lustre/aq_model-z5xz2cq4sae/users/mustafa.farhan/models/ch4_emission_model
cd "${MODEL_DIR}"

export CH4_TARGET=emissions
export CH4_MIN_EMISSIONS=1.0
# PyTorch CPU thread settings
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}

echo "[slurm] host=$(hostname)  cpus=${SLURM_CPUS_PER_TASK}  target=${CH4_TARGET}"
.venv/bin/python cnn_lstm_model.py
