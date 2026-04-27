#!/bin/bash
# dynamic_scheduling.sh — Template for dynamic scheduling scaling experiments
# Usage: sed "s/WORKER_COUNT/16/g" dynamic_scheduling.sh | bsub

#BSUB -J dynamic_scheduling_scaling
#BSUB -n WORKER_COUNT
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 02:00
#BSUB -o batch_output/dynamic_scheduling_W_WORKER_COUNT_%J.out
#BSUB -e batch_output/dynamic_scheduling_W_WORKER_COUNT_%J.err

source /dtu/projects/02613_2025/conda/conda_init.sh
conda activate 02613_2026

cd /zhome/ba/3/223482/Desktop/hpc/project/task6

python simulate_dynamic_scheduling.py 100 WORKER_COUNT
