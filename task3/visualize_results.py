"""
Task 3: Visualize simulation results for a few floorplans.
Runs the Jacobi solver and plots the resulting temperature distribution.
"""
from os.path import join
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import sys
sys.path.insert(0, '/zhome/9d/7/223409/hpc/project')
from simulate import load_data, jacobi, summary_stats

LOAD_DIR = '/dtu/projects/02613_2025/data/modified_swiss_dwellings/'

with open(join(LOAD_DIR, 'building_ids.txt')) as f:
    building_ids = f.read().splitlines()

# Pick 3 buildings to visualize
chosen = building_ids[:3]

MAX_ITER = 20_000
ABS_TOL  = 1e-4

fig, axes = plt.subplots(2, len(chosen), figsize=(5 * len(chosen), 9))

for col, bid in enumerate(chosen):
    u0, interior_mask = load_data(LOAD_DIR, bid)
    print(f"Running Jacobi for building {bid}...")
    u = jacobi(u0, interior_mask, MAX_ITER, ABS_TOL)
    stats = summary_stats(u, interior_mask)

    # Build display array: NaN outside rooms so they show as white
    display = u[1:-1, 1:-1].copy()
    display[~interior_mask] = np.nan

    # --- Top row: input domain ---
    ax = axes[0, col]
    im0 = ax.imshow(u0[1:-1, 1:-1], cmap='RdYlBu_r', vmin=0, vmax=25, origin='upper')
    ax.set_title(f"Input — building {bid}", fontsize=9)
    ax.axis('off')
    plt.colorbar(im0, ax=ax, fraction=0.046, pad=0.04, label='°C')

    # --- Bottom row: simulation result ---
    ax = axes[1, col]
    cmap = plt.cm.RdYlBu_r.copy()
    cmap.set_bad('white')
    im1 = ax.imshow(display, cmap=cmap, vmin=5, vmax=25, origin='upper')
    ax.set_title(
        f"Result — building {bid}\n"
        f"mean={stats['mean_temp']:.1f}°C  std={stats['std_temp']:.1f}°C\n"
        f">18°C: {stats['pct_above_18']:.1f}%   <15°C: {stats['pct_below_15']:.1f}%",
        fontsize=8
    )
    ax.axis('off')
    plt.colorbar(im1, ax=ax, fraction=0.046, pad=0.04, label='°C')

fig.suptitle(
    "Wall Heating simulation results\n"
    "Top: input domain   Bottom: Jacobi solution (white = walls/outside)",
    fontsize=10
)
plt.tight_layout()
plt.savefig('simulation_results.png', dpi=120, bbox_inches='tight')
print("Saved: simulation_results.png")
