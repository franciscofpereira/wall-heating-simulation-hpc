#!/bin/bash
#BSUB -J numba_compare
#BSUB -q hpc
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
#BSUB -W 02:00
#BSUB -o batch_output/numba_compare_%J.out
#BSUB -e batch_output/numba_compare_%J.err

source /dtu/projects/02613_2025/conda/conda_init.sh
conda activate 02613_2026

cd /zhome/ba/3/223482/Desktop/hpc/project/task7

N=20

echo "=== Task 7: Reference vs Numba timing (N=$N) ==="
echo "Start: $(date)"

python compare_numba.py $N

echo "End: $(date)"
