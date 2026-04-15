#!/bin/bash
#BSUB -J time_reference_gpu
#BSUB -q gpua40
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 01:00
#BSUB -o batch_output/time_reference_gpu_%J.out
#BSUB -e batch_output/time_reference_gpu_%J.err

mkdir -p batch_output

source /dtu/projects/02613_2025/conda/conda_init.sh
conda activate 02613_2026
export CUDA_ARCH=sm_70
cd ~/Documents/Python-and-HPC/task9

N=10

echo "=== Timing GPU simulate.py with N=$N buildings ==="
echo "Start: $(date)"

time python simulate.py $N

echo "End: $(date)"

# Estimate time for all 4571 buildings
echo ""
echo "NOTE: divide total seconds by $N and multiply by 4571 to estimate full dataset time"


