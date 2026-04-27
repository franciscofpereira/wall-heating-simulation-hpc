#!/bin/bash
#BSUB -J time_cupy_gpu
#BSUB -q c02613
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 00:30
#BSUB -o batch_output/time_cupy_gpu_%J.out
#BSUB -e batch_output/time_cupy_gpu_%J.err

mkdir -p batch_output

source /dtu/projects/02613_2025/conda/conda_init.sh
conda activate 02613_2026

cd ~/Documents/Python-and-HPC/task9

N=10
echo "=== Timing CuPy simulate.py with N=$N buildings ==="
echo "Start: $(date)"
time python simulate.py $N
echo "End: $(date)"

echo ""
echo "NOTE: divide total seconds by $N and multiply by 4571 to estimate full dataset time"
