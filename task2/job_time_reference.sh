#!/bin/bash
#BSUB -J time_reference
#BSUB -q c02613
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 00:30
#BSUB -o batch_output/time_reference_%J.out
#BSUB -e batch_output/time_reference_%J.err

source /dtu/projects/02613_2025/conda/conda_init.sh
conda activate 02613_2026

cd /zhome/ba/3/223482/Desktop/hpc/project/task2

N=10

echo "=== Timing reference simulate.py with N=$N buildings ==="
echo "Start: $(date)"

time python simulate.py $N

echo "End: $(date)"

# Estimate time for all 4571 buildings
echo ""
echo "NOTE: divide total seconds by $N and multiply by 4571 to estimate full dataset time"
