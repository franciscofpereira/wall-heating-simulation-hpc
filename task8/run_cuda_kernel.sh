#!/bin/bash
#BSUB -J cuda_kernel_timing
#BSUB -q c02613
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 00:30
#BSUB -o batch_output/cuda_kernel_%J.out
#BSUB -e batch_output/cuda_kernel_%J.err

mkdir -p batch_output

source /dtu/projects/02613_2025/conda/conda_init.sh
conda activate 02613_2026

cd ~/Documents/Python-and-HPC/task8

N=10
echo "=== Timing simulate_cuda_kernel.py with N=$N ==="
echo "Start: $(date)"
time python simulate_cuda_kernel.py $N
echo "End: $(date)"
