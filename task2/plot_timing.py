"""
Task 2: Visualize timing results and full dataset estimate
"""
import matplotlib.pyplot as plt
import numpy as np

# Measured and extrapolated data
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Left: measured vs extrapolated time bar
categories = ['N=10\n(measured)', 'N=4571\n(estimated)']
times = [67, 30625]
colors = ['steelblue', 'lightblue']

bars = ax1.bar(categories, times, color=colors, edgecolor='navy', linewidth=2)
ax1.set_ylabel('Wall time (seconds)', fontsize=11, fontweight='bold')
ax1.set_title('Reference Implementation Timing', fontsize=12, fontweight='bold')
ax1.set_ylim(0, 33000)
ax1.grid(True, axis='y', alpha=0.3)

# Annotate bars
for bar, t in zip(bars, times):
    if t >= 3600:
        label = f'{t/3600:.1f} hours\n({t:.0f}s)'
    else:
        label = f'{t:.0f}s'
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 500,
             label, ha='center', va='bottom', fontsize=10, fontweight='bold')

# Right: breakdown of full dataset estimate
phases = ['Full Dataset\nEstimate']
hours = [8.51]
colors_pie = ['#FF6B6B']

# Create context with breakdown
breakdown_text = f"""
Measured: N=10 buildings → 67 seconds
Buildings per sec: 10/67 = 0.149

Full dataset: 4571 buildings
Estimated time: 4571 / 0.149 = 30,625 sec

Time breakdown:
  30,625 sec = 510 minutes
             = 8.51 hours
             (or 8h 31m)
"""

ax2.text(0.5, 0.5, breakdown_text, transform=ax2.transAxes,
         fontsize=11, verticalalignment='center', horizontalalignment='center',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
         family='monospace')
ax2.axis('off')
ax2.set_title('Full Dataset Extrapolation', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('timing_estimate.png', dpi=120, bbox_inches='tight')
print("Saved: timing_estimate.png")
plt.show()
