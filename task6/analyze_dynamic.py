"""
Task 6: Analyze dynamic scheduling scaling and compare against static scheduling.
"""
from pathlib import Path
import re
import numpy as np
import matplotlib.pyplot as plt


TIMING_RE = re.compile(r"# TIMING workers=(\d+) N=(\d+) wall_time=([0-9.]+)")

# Static timings from Task 5 (N=100), measured batch results
STATIC_TIMES = {
    1: 1536.71,
    2: 843.38,
    4: 416.93,
    8: 380.44,
    16: 209.98,
}


def parse_dynamic_timings(batch_dir: Path):
    timings = {}
    n_detected = None
    for out_file in sorted(batch_dir.glob("*.out")):
        text = out_file.read_text(encoding="utf-8", errors="ignore")
        match = TIMING_RE.search(text)
        if match:
            w = int(match.group(1))
            n_detected = int(match.group(2))
            t = float(match.group(3))
            timings[w] = t
    return timings, n_detected


def make_plot(path: Path, dynamic_times):
    if not dynamic_times:
        return

    dyn_workers = np.array(sorted(dynamic_times.keys()), dtype=int)
    dyn_times = np.array([dynamic_times[w] for w in dyn_workers], dtype=float)
    dyn_speedups = dyn_times[0] / dyn_times

    stat_workers = np.array(sorted(STATIC_TIMES.keys()), dtype=int)
    stat_times = np.array([STATIC_TIMES[w] for w in stat_workers], dtype=float)
    stat_speedups = stat_times[0] / stat_times

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.plot(stat_workers, stat_speedups, "o-", lw=2, ms=8, label="Static")
    ax.plot(dyn_workers, dyn_speedups, "s-", lw=2, ms=8, label="Dynamic")
    ax.set_xlabel("Workers")
    ax.set_ylabel("Speedup")
    ax.set_title("Speedup: Static vs Dynamic")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.plot(stat_workers, stat_times, "o-", lw=2, ms=8, label="Static")
    ax.plot(dyn_workers, dyn_times, "s-", lw=2, ms=8, label="Dynamic")
    ax.set_xlabel("Workers")
    ax.set_ylabel("Wall time (s)")
    ax.set_title("Wall Time: Static vs Dynamic")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    batch_dir = here / "batch_output"

    dynamic_times, _ = parse_dynamic_timings(batch_dir)

    print("Task 6 - Dynamic Scheduling Analysis")
    print("=" * 40)
    if dynamic_times:
        for w in sorted(dynamic_times):
            print(f"W={w:2d}: {dynamic_times[w]:8.2f}s")
    else:
        print("No dynamic timing lines found in batch_output/*.out")

    make_plot(here / "dynamic_vs_static.png", dynamic_times)

    if dynamic_times:
        print("Saved: dynamic_vs_static.png")
