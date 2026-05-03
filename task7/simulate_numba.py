"""
Task 7: Implement another solution where you rewrite the jacobi function using Numba JIT on the CPU.

- Run and time the new solution for a small subset of floorplans. 
  How does the performance compare to the reference?

- Explain your function. How did you ensure your access pattern works well with the CPU cache?

- How long would it now take to process all floorplans?
"""

import sys
import time
from os.path import join

import numpy as np
from numba import njit


LOAD_DIR = '/dtu/projects/02613_2025/data/modified_swiss_dwellings/'
MAX_ITER = 20_000
ABS_TOL = 1e-4


def load_data(load_dir, bid):
    size = 512
    u = np.zeros((size + 2, size + 2), dtype=np.float64)
    u[1:-1, 1:-1] = np.load(join(load_dir, f"{bid}_domain.npy"))
    interior_mask = np.load(join(load_dir, f"{bid}_interior.npy"))
    return u, interior_mask


@njit(cache=True)
def jacobi_numba(u0, interior_mask, max_iter, atol):
    u = u0.copy()
    u_next = u.copy()

    n_rows, n_cols = u.shape

    for _ in range(max_iter):
        delta = 0.0

        for i in range(1, n_rows - 1):
            for j in range(1, n_cols - 1):
                if interior_mask[i - 1, j - 1]:
                    new_val = 0.25 * (u[i, j - 1] + u[i, j + 1] + u[i - 1, j] + u[i + 1, j])
                    diff = abs(u[i, j] - new_val)
                    if diff > delta:
                        delta = diff
                    u_next[i, j] = new_val
                else:
                    u_next[i, j] = u[i, j]

        tmp = u
        u = u_next
        u_next = tmp

        if delta < atol:
            break

    return u


def summary_stats(u, interior_mask):
    u_interior = u[1:-1, 1:-1][interior_mask]
    return {
        'mean_temp': u_interior.mean(),
        'std_temp': u_interior.std(),
        'pct_above_18': np.sum(u_interior > 18) / u_interior.size * 100,
        'pct_below_15': np.sum(u_interior < 15) / u_interior.size * 100,
    }


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10

    with open(join(LOAD_DIR, 'building_ids.txt')) as f:
        building_ids = f.read().splitlines()[:n]

    all_inputs = []
    for bid in building_ids:
        u0, interior_mask = load_data(LOAD_DIR, bid)
        all_inputs.append((bid, u0, interior_mask))

    if all_inputs:
        # Warmup compile to avoid counting first-call JIT cost in timing.
        _, warm_u0, warm_mask = all_inputs[0]
        jacobi_numba(warm_u0, warm_mask, 5, ABS_TOL)

    t_start = time.perf_counter()
    all_results = []
    for bid, u0, interior_mask in all_inputs:
        u = jacobi_numba(u0, interior_mask, MAX_ITER, ABS_TOL)
        stats = summary_stats(u, interior_mask)
        all_results.append((bid, stats))
    t_elapsed = time.perf_counter() - t_start

    print(f"# TIMING impl=numba N={n} wall_time={t_elapsed:.2f}")

    stat_keys = ['mean_temp', 'std_temp', 'pct_above_18', 'pct_below_15']
    print('building_id, ' + ', '.join(stat_keys))
    for bid, stats in all_results:
        print(f"{bid},", ", ".join(str(stats[k]) for k in stat_keys))
