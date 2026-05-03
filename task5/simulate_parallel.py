"""
Task 5: Make a new Python program where you parallelize the computations over the floorplans.
 Use static scheduling such that each worker is assigned the same amount of floorplans to process. 
 You should use no more than 100 floorplans for your timing experiments. 
 Again, use a batch job to ensure consistent results.

- Measure the speed-up as more workers are added. Plot your speed-ups.

- Estimate your parallel fraction according to Amdahl's law. How much (roughly) is parallelized?

- What is your theoretical maximum speed-up according to Amdahl's law? How much of that did you achieve? 
  How many cores did that take?

- How long would you estimate it would take to process all floorplans using your fastest parallel solution?
"""
import sys
import time
import numpy as np
from os.path import join
from multiprocessing import Pool


LOAD_DIR = '/dtu/projects/02613_2025/data/modified_swiss_dwellings/'
MAX_ITER = 20_000
ABS_TOL  = 1e-4


def load_data(load_dir, bid):
    SIZE = 512
    u = np.zeros((SIZE + 2, SIZE + 2))
    u[1:-1, 1:-1] = np.load(join(load_dir, f"{bid}_domain.npy"))
    interior_mask = np.load(join(load_dir, f"{bid}_interior.npy"))
    return u, interior_mask


def jacobi(u, interior_mask, max_iter, atol=1e-6):
    u = np.copy(u)
    for i in range(max_iter):
        u_new = 0.25 * (u[1:-1, :-2] + u[1:-1, 2:] + u[:-2, 1:-1] + u[2:, 1:-1])
        u_new_interior = u_new[interior_mask]
        delta = np.abs(u[1:-1, 1:-1][interior_mask] - u_new_interior).max()
        u[1:-1, 1:-1][interior_mask] = u_new_interior
        if delta < atol:
            break
    return u


def summary_stats(u, interior_mask):
    u_interior = u[1:-1, 1:-1][interior_mask]
    return {
        'mean_temp':    u_interior.mean(),
        'std_temp':     u_interior.std(),
        'pct_above_18': np.sum(u_interior > 18) / u_interior.size * 100,
        'pct_below_15': np.sum(u_interior < 15) / u_interior.size * 100,
    }


def process_chunk(args):
    """Each worker runs this: process its pre-assigned chunk sequentially."""
    chunk_bids, load_dir, max_iter, abs_tol = args
    results = []
    for bid in chunk_bids:
        u0, interior_mask = load_data(load_dir, bid)
        u = jacobi(u0, interior_mask, max_iter, abs_tol)
        stats = summary_stats(u, interior_mask)
        results.append((bid, stats))
    return results


if __name__ == '__main__':
    N           = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    num_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 1

    with open(join(LOAD_DIR, 'building_ids.txt')) as f:
        building_ids = f.read().splitlines()[:N]

    # Static scheduling: divide into num_workers equal chunks upfront
    # Worker i gets indices i, i+num_workers, i+2*num_workers, ...
    chunks = [building_ids[i::num_workers] for i in range(num_workers)]
    chunk_args = [(chunk, LOAD_DIR, MAX_ITER, ABS_TOL) for chunk in chunks]

    t_start = time.perf_counter()
    with Pool(num_workers) as pool:
        all_results = pool.map(process_chunk, chunk_args)
    t_elapsed = time.perf_counter() - t_start

    # Machine-readable timing line for the plot script
    print(f"# TIMING workers={num_workers} N={N} wall_time={t_elapsed:.2f}")

    # CSV output
    stat_keys = ['mean_temp', 'std_temp', 'pct_above_18', 'pct_below_15']
    print('building_id, ' + ', '.join(stat_keys))
    for chunk_results in all_results:
        for bid, stats in chunk_results:
            print(f"{bid},", ", ".join(str(stats[k]) for k in stat_keys))
