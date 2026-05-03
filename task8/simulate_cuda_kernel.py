"""
Task 8: Implement another solution writing a custom CUDA kernel with Numba. 
To synchronize threads between each iteration, the kernel should only perform a single iteration of the Jacobi solver. 
Skip the early stopping criteria and just run for a fixed amount of iterations. 
Write a helper function which takes the same inputs as the reference implementation (except for the atol input which is not needed)
and then calls your kernel repeatedly to perform the implementations.

- Briefly describe your new solution. How did you structure your kernel and helper function?

- Run and time the new solution for a small subset of floorplans. How does the performance compare to the reference?

- How long would it now take to process all floorplans?
"""
from os.path import join
import sys
import numpy as np
from numba import cuda
import math


def load_data(load_dir, bid):
    SIZE = 512
    u = np.zeros((SIZE + 2, SIZE + 2))
    u[1:-1, 1:-1] = np.load(join(load_dir, f"{bid}_domain.npy"))
    interior_mask = np.load(join(load_dir, f"{bid}_interior.npy"))
    return u, interior_mask


@cuda.jit
def jacobi_kernel(u, u_new, interior_mask):
    i, j = cuda.grid(2)
    i = i + 1  # offset for padding
    j = j + 1

    if i < u.shape[0] - 1 and j < u.shape[1] - 1:
        if interior_mask[i - 1, j - 1]:  # interior_mask is 512x512, no padding
            u_new[i, j] = 0.25 * (u[i-1, j] + u[i+1, j] + u[i, j-1] + u[i, j+1])
        else:
            u_new[i, j] = u[i, j]  # walls and exterior stay fixed


def jacobi(u, interior_mask, max_iter):
    u_gpu = cuda.to_device(u)
    u_new_gpu = cuda.to_device(u)
    interior_mask_gpu = cuda.to_device(interior_mask)

    threads_per_block = (16, 16)
    blocks_per_grid = (
        math.ceil(512 / threads_per_block[0]),
        math.ceil(512 / threads_per_block[1]),
    )

    for _ in range(max_iter):
        jacobi_kernel[blocks_per_grid, threads_per_block](u_gpu, u_new_gpu, interior_mask_gpu)
        u_gpu, u_new_gpu = u_new_gpu, u_gpu  # swap buffers

    return u_gpu.copy_to_host()


def summary_stats(u, interior_mask):
    u_interior = u[1:-1, 1:-1][interior_mask]
    mean_temp = u_interior.mean()
    std_temp = u_interior.std()
    pct_above_18 = np.sum(u_interior > 18) / u_interior.size * 100
    pct_below_15 = np.sum(u_interior < 15) / u_interior.size * 100
    return {
        'mean_temp': mean_temp,
        'std_temp': std_temp,
        'pct_above_18': pct_above_18,
        'pct_below_15': pct_below_15,
    }


if __name__ == '__main__':
    LOAD_DIR = '/dtu/projects/02613_2025/data/modified_swiss_dwellings/'
    with open(join(LOAD_DIR, 'building_ids.txt'), 'r') as f:
        building_ids = f.read().splitlines()

    if len(sys.argv) < 2:
        N = 1
    else:
        N = int(sys.argv[1])
    building_ids = building_ids[:N]

    # Load floor plans on CPU
    all_u0 = np.empty((N, 514, 514))
    all_interior_mask = np.empty((N, 512, 512), dtype='bool')
    for i, bid in enumerate(building_ids):
        u0, interior_mask = load_data(LOAD_DIR, bid)
        all_u0[i] = u0
        all_interior_mask[i] = interior_mask

    MAX_ITER = 20_000

    # Run jacobi for each floor plan — GPU transfer happens inside jacobi()
    all_u = np.empty_like(all_u0)
    for i, (u0, interior_mask) in enumerate(zip(all_u0, all_interior_mask)):
        all_u[i] = jacobi(u0, interior_mask, MAX_ITER)

    # Print summary statistics in CSV format
    stat_keys = ['mean_temp', 'std_temp', 'pct_above_18', 'pct_below_15']
    print('building_id, ' + ', '.join(stat_keys))
    for bid, u, interior_mask in zip(building_ids, all_u, all_interior_mask):
        stats = summary_stats(u, interior_mask)
        print(f"{bid},", ", ".join(str(stats[k]) for k in stat_keys))