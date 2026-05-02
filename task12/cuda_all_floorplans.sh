#!/bin/bash
#BSUB -J cuda_all_floorplans_gpuh100
#BSUB -q gpua40
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16GB]"
#BSUB -W 02:30
#BSUB -o batch_output/cuda_all_%J.out
#BSUB -e batch_output/cuda_all_%J.err

mkdir -p batch_output

source /dtu/projects/02613_2025/conda/conda_init.sh
conda activate 02613_2026

cd ~/Documents/Python-and-HPC/task12

N=4571
echo "=== Running all $N floorplans with CUDA kernel ==="
echo "Start: $(date)"

python ../task8/simulate_cuda_kernel.py $N > batch_output/results_all.csv

echo "End: $(date)"
