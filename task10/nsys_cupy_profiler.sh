#!/bin/bash
#BSUB -J nsys_cupy_profile
#BSUB -q c02613
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 00:30
#BSUB -o batch_output/nsys_cupy_%J.out
#BSUB -e batch_output/nsys_cupy_%J.err

mkdir -p batch_output

source /dtu/projects/02613_2025/conda/conda_init.sh
conda activate 02613_2026

cd ~/Documents/Python-and-HPC/task10

N=10
echo "=== Profiling CuPy simulate.py with nsys ==="
echo "Start: $(date)"

nsys profile --stats=true -o batch_output/cupy_profile python ../task9/simulate.py $N

echo "End: $(date)"
