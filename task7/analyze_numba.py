"""
Task 7: Analyze Numba timing results and write final answers.

Reads task7/batch_output/*.out for lines:
  # TIMING impl=reference N=<N> wall_time=<seconds>
  # TIMING impl=numba N=<N> wall_time=<seconds>
  # ACCURACY max_abs_diff=<value>

Outputs:
- numba_comparison.png
- ANALYSIS.txt
"""

from pathlib import Path
import re
import matplotlib.pyplot as plt


RE_REF = re.compile(r"# TIMING impl=reference N=(\d+) wall_time=([0-9.]+)")
RE_NUMBA = re.compile(r"# TIMING impl=numba N=(\d+) wall_time=([0-9.]+)")
RE_ACC = re.compile(r"# ACCURACY max_abs_diff=([0-9.eE+-]+)")


def parse_latest(batch_dir: Path):
    out_files = sorted(batch_dir.glob("*.out"), key=lambda p: p.stat().st_mtime, reverse=True)
    for out_file in out_files:
        text = out_file.read_text(encoding="utf-8", errors="ignore")
        m_ref = RE_REF.search(text)
        m_numba = RE_NUMBA.search(text)
        if m_ref and m_numba:
            n_ref = int(m_ref.group(1))
            t_ref = float(m_ref.group(2))
            n_numba = int(m_numba.group(1))
            t_numba = float(m_numba.group(2))
            m_acc = RE_ACC.search(text)
            acc = float(m_acc.group(1)) if m_acc else None
            return {
                'file': out_file,
                'N': min(n_ref, n_numba),
                't_ref': t_ref,
                't_numba': t_numba,
                'max_abs_diff': acc,
            }
    return None


def write_analysis(path: Path, result):
    lines = []
    lines.append("Task 7 - Numba JIT CPU Analysis")
    lines.append("===============================")
    lines.append("")

    if result is None:
        lines.append("No valid Task 7 timing output found in batch_output/*.out.")
        lines.append("Run job_numba_timing.sh first, then rerun analyze_numba.py.")
        lines.append("")
        lines.append("Required questions still pending:")
        lines.append("- 7a) Runtime comparison to reference")
        lines.append("- 7c) Full-dataset runtime estimate")
        lines.append("")
        lines.append("7b) CACHE ACCESS EXPLANATION")
        lines.append("============================")
        lines.append("The Numba kernel uses row-major friendly loops: i outer, j inner.")
        lines.append("This makes accesses u[i, j-1], u[i, j], u[i, j+1] contiguous in memory,")
        lines.append("which improves cache-line utilization and reduces memory stalls.")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    n = result['N']
    t_ref = result['t_ref']
    t_numba = result['t_numba']
    speedup = t_ref / t_numba if t_numba > 0 else float('inf')

    lines.append(f"Input size for timing: N={n}")
    lines.append(f"Reference wall time: {t_ref:.2f}s")
    lines.append(f"Numba wall time:     {t_numba:.2f}s")
    lines.append(f"Measured speedup:    {speedup:.3f}x")
    if result['max_abs_diff'] is not None:
        lines.append(f"Max abs difference (reference vs numba): {result['max_abs_diff']:.3e}")
    lines.append("")

    lines.append("7a) PERFORMANCE VS REFERENCE")
    lines.append("============================")
    if speedup >= 1.0:
        lines.append(f"Numba is faster by {speedup:.2f}x on this subset.")
    else:
        lines.append(f"Numba is slower (only {speedup:.2f}x of reference performance).")

    lines.append("")
    lines.append("7b) FUNCTION EXPLANATION + CACHE PATTERN")
    lines.append("========================================")
    lines.append("- Two-grid Jacobi: read from u, write to u_next, then swap.")
    lines.append("- Keeps numerical behavior equivalent to the reference method.")
    lines.append("- Row-major friendly traversal (i outer, j inner) improves locality.")
    lines.append("- Neighbor reads reuse nearby cache lines, lowering memory traffic.")
    lines.append("- JIT compilation removes Python loop overhead in the hot path.")

    total_est = (t_numba / n) * 4571 if n > 0 else float('nan')
    lines.append("")
    lines.append("7c) FULL DATASET ESTIMATE (4571 BUILDINGS)")
    lines.append("==========================================")
    lines.append(f"Estimated total with Numba: {total_est:.0f}s")
    lines.append(f"= {total_est/60:.1f} min = {total_est/3600:.2f} hours")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_plot(path: Path, result):
    if result is None:
        return

    labels = ["Reference", "Numba"]
    values = [result['t_ref'], result['t_numba']]
    colors = ["steelblue", "darkorange"]

    plt.figure(figsize=(6, 5))
    bars = plt.bar(labels, values, color=colors, edgecolor="black")
    plt.ylabel("Wall time (seconds)")
    plt.title(f"Task 7 Timing Comparison (N={result['N']})")
    plt.grid(True, axis="y", alpha=0.3)

    for bar, val in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.01,
            f"{val:.2f}s",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    result = parse_latest(here / "batch_output")

    write_analysis(here / "ANALYSIS.txt", result)
    make_plot(here / "numba_comparison.png", result)

    if result is None:
        print("No completed Task 7 timing outputs found.")
    else:
        print(f"Using output file: {result['file'].name}")
    print("Saved: ANALYSIS.txt")
    if result is not None:
        print("Saved: numba_comparison.png")
