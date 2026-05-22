#!/bin/bash
#SBATCH --account=aq_model-z5xz2cq4sae-default-cpu
#SBATCH --job-name=ch4_rf_emi
#SBATCH --output=logs/ch4_rf_emi_%j.out
#SBATCH --error=logs/ch4_rf_emi_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --qos=himem-cpu
#SBATCH --cpus-per-task=112
#SBATCH --time=36:00:00
#SBATCH --partition=himem

set -euo pipefail
mkdir -p logs

MODEL_DIR=/home/mustafa.farhan/lustre/aq_model-z5xz2cq4sae/users/mustafa.farhan/models/ch4_emission_model
cd "${MODEL_DIR}"

export CH4_TARGET=emissions
export CH4_MIN_EMISSIONS=1.0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "[slurm] host=$(hostname)  cpus=${SLURM_CPUS_PER_TASK}  target=${CH4_TARGET}"
.venv/bin/python random_forest_model.py
