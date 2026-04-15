#!/bin/bash
# job_template.sh — Template for parallel scaling experiments
# Usage: sed "s/WORKER_COUNT/16/g" job_template.sh | bsub

#BSUB -J parallel_scaling
#BSUB -n WORKER_COUNT
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -R "select[model==XeonGold6226R]"
#BSUB -W 05:00
#BSUB -o batch_output/parallel_W_WORKER_COUNT_%J.out
#BSUB -e batch_output/parallel_W_WORKER_COUNT_%J.err

source /dtu/projects/02613_2025/conda/conda_init.sh
conda activate 02613_2026

cd /zhome/ba/3/223482/Desktop/hpc/project/task5

python simulate_parallel.py 100 WORKER_COUNT
