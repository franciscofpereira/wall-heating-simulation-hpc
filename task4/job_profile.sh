#!/bin/bash
#BSUB -J kernprof_jacobi
#BSUB -q c02613
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 00:30
#BSUB -o batch_output/kernprof_%J.out
#BSUB -e batch_output/kernprof_%J.err

source /dtu/projects/02613_2025/conda/conda_init.sh
conda activate 02613_2026

cd /zhome/9d/7/223409/hpc/project

echo "=== kernprof line-by-line profiling of jacobi ==="
kernprof -l -v jacobi_profile.py
