"""
Task 7: Compare reference Jacobi vs Numba Jacobi on the same subset.
Usage: python compare_numba.py <N>

Outputs machine-readable timing lines:
  # TIMING impl=reference N=<N> wall_time=<seconds>
  # TIMING impl=numba N=<N> wall_time=<seconds>
  # ACCURACY max_abs_diff=<value>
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


def jacobi_reference(u, interior_mask, max_iter, atol=1e-6):
    u = np.copy(u)
    for _ in range(max_iter):
        u_new = 0.25 * (u[1:-1, :-2] + u[1:-1, 2:] + u[:-2, 1:-1] + u[2:, 1:-1])
        u_new_interior = u_new[interior_mask]
        delta = np.abs(u[1:-1, 1:-1][interior_mask] - u_new_interior).max()
        u[1:-1, 1:-1][interior_mask] = u_new_interior
        if delta < atol:
            break
    return u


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


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20

    with open(join(LOAD_DIR, 'building_ids.txt')) as f:
        building_ids = f.read().splitlines()[:n]

    data = [load_data(LOAD_DIR, bid) for bid in building_ids]

    if data:
        warm_u0, warm_mask = data[0]
        jacobi_numba(warm_u0, warm_mask, 5, ABS_TOL)

    t0 = time.perf_counter()
    ref_out = [jacobi_reference(u0, mask, MAX_ITER, ABS_TOL) for (u0, mask) in data]
    t_ref = time.perf_counter() - t0

    t0 = time.perf_counter()
    numba_out = [jacobi_numba(u0, mask, MAX_ITER, ABS_TOL) for (u0, mask) in data]
    t_numba = time.perf_counter() - t0

    max_abs_diff = 0.0
    for u_ref, u_numba in zip(ref_out, numba_out):
        diff = np.max(np.abs(u_ref - u_numba))
        if diff > max_abs_diff:
            max_abs_diff = float(diff)

    print(f"# TIMING impl=reference N={n} wall_time={t_ref:.2f}")
    print(f"# TIMING impl=numba N={n} wall_time={t_numba:.2f}")
    print(f"# ACCURACY max_abs_diff={max_abs_diff:.6e}")

    if t_numba > 0:
        print(f"# SPEEDUP numba_vs_reference={t_ref / t_numba:.3f}x")
