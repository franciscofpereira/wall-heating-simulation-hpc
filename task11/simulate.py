'''
Task 11: (Optional) Improve the performance of one or more of your solutions further. 
For example, parallelize your CPU JIT solution. 
Or use job arrays to parallelize a solution over multiple jobs. How fast can you get?
'''
from os.path import join
import sys
import time
import numpy as np
from numba import njit
from multiprocessing import Pool, cpu_count


LOAD_DIR = '/dtu/projects/02613_2025/data/modified_swiss_dwellings/'
MAX_ITER = 20_000
ABS_TOL = 1e-4


def load_data(load_dir, bid):
    SIZE = 512
    u = np.zeros((SIZE + 2, SIZE + 2), dtype=np.float64)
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


def process_building(args):
    bid, load_dir, max_iter, abs_tol = args
    u0, interior_mask = load_data(load_dir, bid)
    u = jacobi_numba(u0, interior_mask, max_iter, abs_tol)
    stats = summary_stats(u, interior_mask)
    return bid, stats


if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else cpu_count()

    with open(join(LOAD_DIR, 'building_ids.txt')) as f:
        building_ids = f.read().splitlines()[:N]

    # Warm-up compile in parent process
    if building_ids:
        warm_u0, warm_mask = load_data(LOAD_DIR, building_ids[0])
        jacobi_numba(warm_u0, warm_mask, 5, ABS_TOL)

    args = [(bid, LOAD_DIR, MAX_ITER, ABS_TOL) for bid in building_ids]

    t0 = time.perf_counter()
    with Pool(workers) as pool:
        results = list(pool.imap_unordered(process_building, args, chunksize=1))
    t_elapsed = time.perf_counter() - t0

    # Emit a machine-readable timing line for analyzers
    print(f"# TIMING impl=numba_parallel N={N} workers={workers} wall_time={t_elapsed:.2f}")

    # CSV output
    stat_keys = ['mean_temp', 'std_temp', 'pct_above_18', 'pct_below_15']
    print('building_id, ' + ', '.join(stat_keys))
    for bid, stats in results:
        print(f"{bid},", ", ".join(str(stats[k]) for k in stat_keys))