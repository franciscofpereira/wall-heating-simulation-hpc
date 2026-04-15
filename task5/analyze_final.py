"""
Task 5: Complete scaling analysis with W=1,2,4,8,16
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# All measured timings
workers = np.array([1, 2, 4, 8, 16])
times   = np.array([1536.71, 843.38, 416.93, 380.44, 209.98])
T1      = times[0]
speedups = T1 / times

print("Task 5 — Static Parallel Scheduling: COMPLETE RESULTS")
print("=" * 65)
print(f"\nMeasured timings (N=100 buildings):")
for w, t, s in zip(workers, times, speedups):
    print(f"  W={w:2d}:  {t:8.2f} s ({t/60:5.1f} min)  →  Speedup = {s:.3f}x")

# Fit Amdahl's law with all 5 points
def amdahl(W, s):
    return 1.0 / (s + (1.0 - s) / W)

popt, _ = curve_fit(amdahl, workers, speedups, p0=[0.05], bounds=(0, 1))
s_fit = popt[0]
p_fit = 1.0 - s_fit
max_speedup = 1.0 / s_fit

print(f"\nAmdahl's Law Fit (5-point regression):")
print(f"  Serial fraction    s = {s_fit:.4f}  ({s_fit*100:.2f}%)")
print(f"  Parallel fraction  p = {p_fit:.4f}  ({p_fit*100:.2f}%)")
print(f"  Theoretical max speedup (W→∞) = {max_speedup:.2f}x")

print(f"\nAchieved Speedups vs Theory:")
for w, s in zip(workers, speedups):
    pct = s / max_speedup * 100
    print(f"  W={w:2d}: {s:.3f}x / {max_speedup:.2f}x = {pct:5.1f}% of theoretical max")

print(f"\nScaling Efficiency:")
for i in range(len(workers)-1):
    w1, w2 = workers[i], workers[i+1]
    s1, s2 = speedups[i], speedups[i+1]
    ideal_ratio = w2 / w1
    actual_ratio = s2 / s1
    efficiency = actual_ratio / ideal_ratio * 100
    print(f"  W={w1}→{w2} (2x workers): speedup {s1:.3f}→{s2:.3f} ({actual_ratio:.2f}x), {efficiency:.1f}% of ideal")

# Full dataset estimate
best_w   = workers[np.argmax(speedups)]
best_t   = times[np.argmax(speedups)]
t_per_building = best_t / 100
total_est = t_per_building * 4571

print(f"\nEstimate for all 4571 buildings:")
print(f"  Using W={best_w} (fastest measured): {best_t:.0f}s per N=100")
print(f"  → {total_est:.0f}s = {total_est/60:.1f} min = {total_est/3600:.2f} hours")

# Plot with all 5 points
W_smooth = np.linspace(1, 64, 200)
S_amdahl = amdahl(W_smooth, s_fit)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: speedup curve
ax = axes[0]
ax.scatter(workers, speedups, s=140, color='steelblue', zorder=3, label='Measured (5 points)',
           edgecolors='navy', linewidth=2)
ax.plot(W_smooth, S_amdahl, '--', color='tomato', lw=2.5,
        label=f"Amdahl fit (p={p_fit*100:.1f}%, max={max_speedup:.2f}x)")
ax.plot([1, 64], [1, 64], ':', color='gray', alpha=0.5, lw=1.5, label='Ideal (linear)')
ax.axhline(y=max_speedup, color='red', linestyle='-.', alpha=0.3, label='Amdahl limit')
ax.set_xlabel('Number of workers', fontsize=12, fontweight='bold')
ax.set_ylabel('Speedup S(W) = T(1) / T(W)', fontsize=12, fontweight='bold')
ax.set_title('Static Scheduling: Complete Scaling Analysis', fontsize=13, fontweight='bold')
ax.legend(fontsize=10, loc='upper left')
ax.grid(True, alpha=0.3)
ax.set_xlim(0.5, 64)
ax.set_ylim(0.5, 20)

# Annotate measured points
for w, s in zip(workers, speedups):
    ax.annotate(f'{s:.2f}x', xy=(w, s), xytext=(8, 8), textcoords='offset points',
                fontsize=9.5, color='navy', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3))

# Right: wall time (log scale)
ax = axes[1]
colors = ['steelblue', 'cornflowerblue', 'deepskyblue', 'lightskyblue', 'lightcyan']
bars = ax.bar([str(w) for w in workers], times, color=colors[:len(workers)],
              edgecolor='navy', linewidth=2, alpha=0.8)
ax.set_xlabel('Number of workers', fontsize=12, fontweight='bold')
ax.set_ylabel('Wall time (seconds, log scale)', fontsize=12, fontweight='bold')
ax.set_title('Wall Time for N=100 buildings', fontsize=13, fontweight='bold')
ax.set_yscale('log')
ax.grid(True, axis='y', alpha=0.3, which='both')

# Annotate bars
for bar, w, t in zip(bars, workers, times):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height * 1.3,
            f'{t:.0f}s\n({t/60:.1f}m)', ha='center', va='bottom',
            fontsize=9.5, fontweight='bold')

plt.tight_layout()
plt.savefig('speedup_final.png', dpi=120, bbox_inches='tight')
print(f"\n✓ Saved: speedup_final.png")
plt.show()
