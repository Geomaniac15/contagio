#!/bin/bash
# Training on hex after merge: check (job 0) and posterior (job 1) side by side.
#   sbatch hex/train.sh
# Output: hex/logs/train-0.out (check), hex/logs/train-1.out (posterior), data/sbi_posterior.csv, data/sbi_predictive.npz
#SBATCH --job-name=sbi-train
#SBATCH --partition=a2000-48h
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=hex/logs/train-%a.out

export PATH=$HOME/.local/bin:$PATH
cd ~/contagio
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
mode=$([ "$SLURM_ARRAY_TASK_ID" = 0 ] && echo check || echo posterior)
uv run --frozen python -u -m contagio.inference $mode ${NETWORKS:-5}
