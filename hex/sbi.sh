#!/bin/bash
# Simulations for the inference on hex, 10 parts with at most 5 at once (the account limit).
#   sbatch hex/sbi.sh                      # from ~/contagio, 300,000 simulations
#   sbatch --export=ALL,N=1000 hex/sbi.sh  # a smaller run
# Then: uv run python -m contagio.inference merge 10
# CPU work on the GPU nodes, since the CPU nodes are down; no GPU is requested.
#SBATCH --job-name=sbi-sims
#SBATCH --partition=a2000-6h
#SBATCH --array=0-9%5
#SBATCH --nodes=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=16G
#SBATCH --time=3:00:00
#SBATCH --output=hex/logs/sbi-%a.out

export PATH=$HOME/.local/bin:$PATH
cd ~/contagio
uv run --frozen python -u -m contagio.inference simulate ${N:-300000} $SLURM_ARRAY_TASK_ID/10
