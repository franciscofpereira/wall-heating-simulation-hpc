"""
Task 1: Familiarize yourself with the data. 
Load and visualize the input data for a few floorplans using a seperate Python script, 
Jupyter notebook or your preferred tool.
"""
from os.path import join
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import random

LOAD_DIR = '/dtu/projects/02613_2025/data/modified_swiss_dwellings/'

with open(join(LOAD_DIR, 'building_ids.txt')) as f:
    building_ids = f.read().splitlines()

print(f"Total buildings: {len(building_ids)}")
print(f"First 5 IDs: {building_ids[:5]}")

# Pick a few to visualize: first 2 + 1 random
chosen = building_ids[:2] + [random.choice(building_ids)]
print(f"Visualizing buildings: {chosen}")

# --- Load and print basic stats ---
for bid in chosen:
    domain = np.load(join(LOAD_DIR, f"{bid}_domain.npy"))
    interior = np.load(join(LOAD_DIR, f"{bid}_interior.npy"))
    print(f"\nBuilding {bid}:")
    print(f"  domain shape: {domain.shape}, dtype: {domain.dtype}")
    print(f"  interior shape: {interior.shape}, dtype: {interior.dtype}")
    print(f"  domain unique values (approx): min={domain.min():.1f}, max={domain.max():.1f}")
    print(f"  interior pixels: {interior.sum()} / {interior.size} "
          f"({100*interior.mean():.1f}% of grid)")

# --- Visualization ---
fig, axes = plt.subplots(2, len(chosen), figsize=(5 * len(chosen), 9))

# Colormap for domain: 0=room interior (gray), 5=load bearing (blue), 25=inside wall (red)
cmap_domain = plt.cm.RdYlBu_r

for col, bid in enumerate(chosen):
    domain = np.load(join(LOAD_DIR, f"{bid}_domain.npy"))
    interior = np.load(join(LOAD_DIR, f"{bid}_interior.npy"))

    # Domain plot
    ax = axes[0, col]
    im = ax.imshow(domain, cmap=cmap_domain, vmin=0, vmax=25, origin='upper')
    ax.set_title(f"Domain — building {bid}", fontsize=9)
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='°C')

    # Interior mask plot
    ax = axes[1, col]
    ax.imshow(interior, cmap='gray', origin='upper')
    ax.set_title(f"Interior mask — building {bid}", fontsize=9)
    ax.axis('off')

fig.suptitle("Modified Swiss Dwellings — input grids\n"
             "Top: domain (blue=5°C load bearing, red=25°C inside wall, black=outside/room init)\n"
             "Bottom: interior mask (white=room pixels to simulate)", fontsize=9)
plt.tight_layout()
plt.savefig('explore_floorplans.png', dpi=120, bbox_inches='tight')
print("\nSaved: explore_floorplans.png")
plt.show()
