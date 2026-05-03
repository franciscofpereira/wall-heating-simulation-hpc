"""
Task 7: Plot Numba timing results.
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

    make_plot(here / "numba_comparison.png", result)

    if result is None:
        print("No completed Task 7 timing outputs found.")
    else:
        print(f"Using output file: {result['file'].name}")
    if result is not None:
        print("Saved: numba_comparison.png")
