"""Render 96-head final Kimi QSFA benchmark charts from recorded CSV data.

This script only plots recorded points from ``docs/operators/kimi_qsfa_benchmark/h96_benchmark.csv``;
data collection is separate from visualization.
"""

import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCHMARK_DIR = Path(__file__).resolve().parents[1] / "docs/operators/kimi_qsfa_benchmark"
CSV_PATH = BENCHMARK_DIR / "h96_benchmark.csv"
S2_VALUES = (1024, 2048, 4096, 7168, 12288, 65536, 131072, 262144, 524288, 1048576)
S2_LABELS = ("1K", "2K", "4K", "7K", "12K", "64K", "128K", "256K", "512K", "1M")
S1_COLUMNS = (32, 36, 48, 64, 128)
ROW_SPECS = (
    (4, {32: 8, 36: 9, 48: 12, 64: 16, 128: 32}),
    (8, {32: 4, 48: 6, 64: 8, 128: 16}),
)


def load_rows() -> dict[tuple[int, int, int], dict[str, str]]:
    with CSV_PATH.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 90, f"expected 90 96-head benchmark rows, got {len(rows)}"
    lookup = {}
    for row in rows:
        assert int(row["Q_heads"]) == 96, f"unexpected Q_heads={row['Q_heads']}"
        key = (int(row["q_per_seq"]), int(row["S1"]), int(row["S2"]))
        lookup[key] = row
    return lookup


def _save_svg_clean(fig: plt.Figure, stem: str) -> None:
    png_path = BENCHMARK_DIR / f"{stem}.png"
    svg_path = BENCHMARK_DIR / f"{stem}.svg"
    fig.savefig(png_path, dpi=180)
    fig.savefig(svg_path)
    cleaned = "\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n"
    svg_path.write_text(cleaned, encoding="utf-8")


def _draw_summary_card(ax: plt.Axes, title: str, lines: list[str]) -> None:
    ax.set_facecolor("#f8fafc")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#cbd5e1")
        spine.set_linewidth(1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(
        0.07,
        0.90,
        title,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        color="#0f172a",
        va="top",
        ha="left",
    )
    ax.text(
        0.07,
        0.74,
        "\n".join(lines),
        transform=ax.transAxes,
        fontsize=8.6,
        color="#334155",
        va="top",
        ha="left",
        linespacing=1.55,
    )


def plot_latency_vs_vllm(lookup: dict[tuple[int, int, int], dict[str, str]]) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 5, figsize=(18.5, 7.6), constrained_layout=True)
    x = list(range(len(S2_VALUES)))
    all_rows = list(lookup.values())
    speedups = [float(r["speedup_vs_vllm"]) for r in all_rows]
    wins = sum(1 for r in all_rows if float(r["qsfa_us"]) < float(r["vllm_us"]))

    for row_idx, (q_per_seq, b_map) in enumerate(ROW_SPECS):
        for col_idx, s1 in enumerate(S1_COLUMNS):
            ax = axes[row_idx, col_idx]
            if s1 not in b_map:
                _draw_summary_card(
                    ax,
                    "96-Head Summary (90 cases)",
                    [
                        f"Win rate vs vLLM-Ascend: {wins}/{len(all_rows)}",
                        f"Median speedup: {statistics.median(speedups):.2f}x",
                        f"Speedup range: {min(speedups):.2f}x - {max(speedups):.2f}x",
                        "S1=36 uses q=4 (B=9) only;",
                        "36/8 is non-integer.",
                        "Metric: msopprof device duration",
                        "(4 hot calls median, Ascend950DT).",
                    ],
                )
                continue

            b = b_map[s1]
            series = [lookup[(q_per_seq, s1, s2)] for s2 in S2_VALUES]
            qsfa_vals = [float(r["qsfa_us"]) for r in series]
            vllm_vals = [float(r["vllm_us"]) for r in series]
            med_sp = statistics.median(float(r["speedup_vs_vllm"]) for r in series)

            ax.plot(x, qsfa_vals, label="QSFA (CATLASS DSL)", color="#0f766e", marker="o", linewidth=2.0, markersize=4.2)
            ax.plot(x, vllm_vals, label="vLLM-Ascend", color="#d97706", marker="s", linewidth=1.9, markersize=4.0)
            ax.fill_between(x, qsfa_vals, vllm_vals, color="#14b8a6", alpha=0.10)

            for idx_pt in (1, 5, 9):
                ax.annotate(
                    f"{qsfa_vals[idx_pt]:.1f}",
                    (idx_pt, qsfa_vals[idx_pt]),
                    xytext=(0, -12),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.6,
                    color="#0f766e",
                )
                ax.annotate(
                    f"{vllm_vals[idx_pt]:.1f}",
                    (idx_pt, vllm_vals[idx_pt]),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.6,
                    color="#b45309",
                )

            ymax = max(vllm_vals) * 1.16
            ax.set_ylim(0, ymax)
            ax.set_title(f"S1={s1} (B={b}, q={q_per_seq}) | med {med_sp:.2f}x", fontsize=9.8, fontweight="bold")
            ax.set_xticks(x, S2_LABELS, rotation=45, fontsize=8)
            ax.grid(alpha=0.22)
            if col_idx == 0:
                ax.set_ylabel(f"q={q_per_seq} tokens/seq\nDevice Latency (us)", fontsize=9.5)
            if row_idx == 1:
                ax.set_xlabel("S2 (KV length)", fontsize=9)

    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=8.8)
    fig.suptitle(
        "Kimi QSFA (Q heads = 96) vs vLLM-Ascend — Device Latency Comparison (Ascend950DT, msopprof)\n"
        "All 90 non-DCP cases across S1 in {32, 36, 48, 64, 128} and S2 in [1K, 1M]; lower is better",
        fontsize=12.5,
        fontweight="bold",
    )
    _save_svg_clean(fig, "h96_latency_vs_vllm")
    plt.close(fig)


def plot_mfu_mbu(lookup: dict[tuple[int, int, int], dict[str, str]]) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 5, figsize=(18.5, 7.6), constrained_layout=True)
    x = list(range(len(S2_VALUES)))
    all_rows = list(lookup.values())
    mfus = [float(r["qsfa_mfu_pct"]) for r in all_rows]
    mbus = [float(r["qsfa_mbu_pct"]) for r in all_rows]

    for row_idx, (q_per_seq, b_map) in enumerate(ROW_SPECS):
        for col_idx, s1 in enumerate(S1_COLUMNS):
            ax = axes[row_idx, col_idx]
            if s1 not in b_map:
                _draw_summary_card(
                    ax,
                    "96-Head Utilization (90 cases)",
                    [
                        f"Median MFU: {statistics.median(mfus):.2f}% (peak {max(mfus):.2f}%)",
                        f"Median MBU: {statistics.median(mbus):.2f}% (peak {max(mbus):.2f}%)",
                        "MFU peak basis: 432 TFLOP/s",
                        "MBU peak basis: 4000 GB/s",
                        "S1=36 uses q=4 (B=9) only.",
                        "All-stage msopprof Memory counters",
                        "(4 hot calls median, Ascend950DT).",
                    ],
                )
                continue

            b = b_map[s1]
            series = [lookup[(q_per_seq, s1, s2)] for s2 in S2_VALUES]
            mfu_vals = [float(r["qsfa_mfu_pct"]) for r in series]
            mbu_vals = [float(r["qsfa_mbu_pct"]) for r in series]
            med_mfu = statistics.median(mfu_vals)
            med_mbu = statistics.median(mbu_vals)

            ax.plot(x, mfu_vals, label="MFU (%)", color="#0f766e", marker="o", linewidth=2.0, markersize=4.2)
            ax.plot(x, mbu_vals, label="MBU (%)", color="#2563eb", marker="^", linewidth=1.9, markersize=4.2)
            ax.axhline(80.0, color="#dc2626", linestyle="--", linewidth=1.1, label="80% reference")

            for idx_pt in (1, 5, 9):
                ax.annotate(
                    f"{mfu_vals[idx_pt]:.1f}%",
                    (idx_pt, mfu_vals[idx_pt]),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color="#0f766e",
                )
                ax.annotate(
                    f"{mbu_vals[idx_pt]:.1f}%",
                    (idx_pt, mbu_vals[idx_pt]),
                    xytext=(0, -12),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color="#1d4ed8",
                )

            ax.set_ylim(0, 92)
            ax.set_title(
                f"S1={s1} (B={b}, q={q_per_seq}) | MFU {med_mfu:.1f}% / MBU {med_mbu:.1f}%",
                fontsize=9.3,
                fontweight="bold",
            )
            ax.set_xticks(x, S2_LABELS, rotation=45, fontsize=8)
            ax.grid(alpha=0.22)
            if col_idx == 0:
                ax.set_ylabel(f"q={q_per_seq} tokens/seq\nUtilization (%)", fontsize=9.5)
            if row_idx == 1:
                ax.set_xlabel("S2 (KV length)", fontsize=9)

    axes[0, 0].legend(loc="lower left", frameon=False, fontsize=8.5)
    fig.suptitle(
        "Kimi QSFA (Q heads = 96) — MFU & MBU Curves (Ascend950DT, msopprof)\n"
        "Useful FLOPs / 432 TFLOP/s (MFU) and reported GM read+write / 4000 GB/s (MBU) across S1 in {32, 36, 48, 64, 128}",
        fontsize=12.5,
        fontweight="bold",
    )
    _save_svg_clean(fig, "h96_mfu_mbu")
    plt.close(fig)


def main() -> None:
    lookup = load_rows()
    plot_latency_vs_vllm(lookup)
    plot_mfu_mbu(lookup)
    print(BENCHMARK_DIR / "h96_latency_vs_vllm.png")
    print(BENCHMARK_DIR / "h96_mfu_mbu.png")


if __name__ == "__main__":
    main()
