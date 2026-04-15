"""
Task 6: Analyze dynamic scheduling scaling and compare against static scheduling.

Reads timing lines from task6/batch_output/*.out:
    # TIMING workers=<W> N=<N> wall_time=<seconds>

Outputs:
- dynamic_vs_static.png
- ANALYSIS.txt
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


def write_analysis(path: Path, dynamic_times, n_value):
    lines = []
    lines.append("Task 6 - Dynamic Scheduling Analysis")
    lines.append("===================================")
    lines.append("")

    lines.append("STATIC BASELINE (from Task 5, N=100):")
    lines.append("=====================================")
    for w in sorted(STATIC_TIMES):
        lines.append(f"  W={w:2d}: {STATIC_TIMES[w]:8.2f} s")
    lines.append("")

    if not dynamic_times:
        lines.append("DYNAMIC RESULTS:")
        lines.append("================")
        lines.append("No dynamic batch outputs were found in batch_output/*.out.")
        lines.append("Run submit_dynamic_scheduling.sh first, then rerun analyze_dynamic.py.")
        lines.append("")
        lines.append("Questions 6a and 6b cannot be answered numerically yet.")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    workers = np.array(sorted(dynamic_times.keys()), dtype=int)
    times = np.array([dynamic_times[w] for w in workers], dtype=float)
    baseline = dynamic_times[workers.min()]
    speedups = baseline / times

    lines.append(f"DYNAMIC TIMINGS (N={n_value if n_value is not None else 'unknown'}):")
    lines.append("===================================")
    for w, t, s in zip(workers, times, speedups):
        lines.append(f"  W={w:2d}: {t:8.2f} s  -> Speedup {s:.3f}x")
    lines.append("")

    common = sorted(set(workers.tolist()) & set(STATIC_TIMES.keys()))
    lines.append("6a) DID IT GET FASTER?")
    lines.append("=====================")
    if not common:
        lines.append("No overlapping worker counts with static data; cannot compare.")
    else:
        improvements = []
        for w in common:
            t_stat = STATIC_TIMES[w]
            t_dyn = dynamic_times[w]
            pct = (t_stat - t_dyn) / t_stat * 100.0
            improvements.append(pct)
            relation = "faster" if pct > 0 else "slower"
            lines.append(
                f"  W={w:2d}: dynamic {relation} by {abs(pct):.2f}% "
                f"(static={t_stat:.2f}s, dynamic={t_dyn:.2f}s)"
            )
        avg = float(np.mean(improvements))
        lines.append(f"  Average delta across shared worker counts: {avg:+.2f}%")
    lines.append("")

    lines.append("6b) SPEED-UP IMPROVED OR WORSENED?")
    lines.append("=================================")
    if 1 not in dynamic_times:
        lines.append("Missing W=1 dynamic run; cannot compute dynamic speedups reliably.")
    elif not common:
        lines.append("No overlapping worker counts with static data; cannot compare speedups.")
    else:
        for w in common:
            s_stat = STATIC_TIMES[1] / STATIC_TIMES[w]
            s_dyn = dynamic_times[1] / dynamic_times[w]
            delta = (s_dyn - s_stat) / s_stat * 100.0
            trend = "improved" if delta > 0 else "worsened"
            lines.append(
                f"  W={w:2d}: dynamic speedup {trend} by {abs(delta):.2f}% "
                f"(static={s_stat:.3f}x, dynamic={s_dyn:.3f}x)"
            )

    best_idx = int(np.argmin(times))
    best_w = int(workers[best_idx])
    best_t = float(times[best_idx])
    if n_value and n_value > 0:
        t_per_building = best_t / n_value
        total_est = t_per_building * 4571
        lines.append("")
        lines.append("FULL DATASET ESTIMATE WITH BEST DYNAMIC CONFIG:")
        lines.append("==============================================")
        lines.append(f"  Best dynamic run: W={best_w}, T={best_t:.2f}s for N={n_value}")
        lines.append(f"  Estimated for 4571 buildings: {total_est:.0f}s")
        lines.append(f"  = {total_est/60:.1f} min = {total_est/3600:.2f} hours")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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

    dynamic_times, n_detected = parse_dynamic_timings(batch_dir)

    print("Task 6 - Dynamic Scheduling Analysis")
    print("=" * 40)
    if dynamic_times:
        for w in sorted(dynamic_times):
            print(f"W={w:2d}: {dynamic_times[w]:8.2f}s")
    else:
        print("No dynamic timing lines found in batch_output/*.out")

    make_plot(here / "dynamic_vs_static.png", dynamic_times)
    write_analysis(here / "ANALYSIS.txt", dynamic_times, n_detected)

    if dynamic_times:
        print("Saved: dynamic_vs_static.png")
    print("Saved: ANALYSIS.txt")
