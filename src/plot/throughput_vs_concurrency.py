"""Generate throughput, latency percentile, and quality-vs-memory charts from summary.csv."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


@dataclass(frozen=True)
class SummaryRow:
    """Typed representation of one row from results/summary.csv."""

    config: str
    backend: str
    concurrency: int
    peak_mem_mb: float
    p50_ttft: float
    p95_ttft: float
    p50_latency: float
    p95_latency: float
    p99_latency: float
    throughput_tps: float
    ppl: float | None
    exact_match: float | None


def _opt_float(value: str | None) -> float | None:
    if value is None or value.strip() == "":
        return None
    return float(value)


def load_summary_rows(summary_path: Path) -> list[SummaryRow]:
    """Read results/summary.csv into typed SummaryRow records."""
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary CSV not found: {summary_path}")

    rows: list[SummaryRow] = []
    with summary_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            rows.append(
                SummaryRow(
                    config=raw["config"],
                    backend=raw["backend"],
                    concurrency=int(raw["concurrency"]),
                    peak_mem_mb=float(raw["peak_mem_mb"]),
                    p50_ttft=float(raw["p50_ttft"]),
                    p95_ttft=float(raw["p95_ttft"]),
                    p50_latency=float(raw["p50_latency"]),
                    p95_latency=float(raw["p95_latency"]),
                    p99_latency=float(raw["p99_latency"]),
                    throughput_tps=float(raw["throughput_tps"]),
                    ppl=_opt_float(raw.get("ppl")),
                    exact_match=_opt_float(raw.get("exact_match")),
                )
            )

    if not rows:
        raise ValueError(f"No rows found in {summary_path}")
    return rows


def find_saturation_point(
    points: list[tuple[int, float]],
    plateau_rel_gain: float = 0.05,
) -> tuple[int, float]:
    """Identify the concurrency knee where throughput drops or gains < 5%."""
    ordered = sorted(points, key=lambda p: p[0])
    if len(ordered) == 1:
        return ordered[0]

    for idx in range(1, len(ordered)):
        _, prev_tps = ordered[idx - 1]
        _, curr_tps = ordered[idx]
        if prev_tps <= 0:
            continue
        rel_gain = (curr_tps - prev_tps) / prev_tps
        if rel_gain < plateau_rel_gain:
            return ordered[idx - 1]

    return max(ordered, key=lambda p: p[1])


def plot_throughput_vs_concurrency(rows: list[SummaryRow], out_path: Path) -> Path:
    """Plot throughput (tok/s) vs concurrency per config and mark saturation points."""
    by_config: dict[str, list[SummaryRow]] = defaultdict(list)
    for row in rows:
        by_config[row.config].append(row)

    all_concurrencies = sorted({r.concurrency for r in rows})
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for config, cfg_rows in by_config.items():
        cfg_rows_sorted = sorted(cfg_rows, key=lambda r: r.concurrency)
        xs = [r.concurrency for r in cfg_rows_sorted]
        ys = [r.throughput_tps for r in cfg_rows_sorted]

        (line,) = ax.plot(xs, ys, marker="o", linewidth=2.2, markersize=6, label=config)
        sat_c, sat_tps = find_saturation_point(list(zip(xs, ys)))
        ax.scatter(
            [sat_c],
            [sat_tps],
            marker="*",
            s=190,
            color=line.get_color(),
            edgecolors="black",
            linewidths=0.9,
            zorder=5,
        )
        is_rightmost = sat_c == max(all_concurrencies)
        ax.annotate(
            f"sat @ C={sat_c}\n({sat_tps:.1f} tok/s)",
            xy=(sat_c, sat_tps),
            xytext=(-12, 8) if is_rightmost else (8, 8),
            textcoords="offset points",
            ha="right" if is_rightmost else "left",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "alpha": 0.85, "ec": "0.8"},
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks(all_concurrencies)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.margins(x=0.12, y=0.18)
    ax.set_xlabel("Concurrency (in-flight requests)")
    ax.set_ylabel("System Throughput (tokens / sec)")
    ax.set_title("Throughput vs. Concurrency (Saturation Points Marked)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _choose_latency_concurrency(rows: list[SummaryRow], requested: int | None) -> int:
    if requested is not None:
        return requested
    by_config: dict[str, set[int]] = defaultdict(set)
    for r in rows:
        by_config[r.config].add(r.concurrency)
    common = set.intersection(*by_config.values())
    if common:
        return max(common)
    return max(r.concurrency for r in rows)


def plot_latency_percentiles(
    rows: list[SummaryRow],
    out_path: Path,
    concurrency: int | None = None,
    log_scale: bool = False,
) -> Path:
    """Plot grouped p50 / p95 / p99 end-to-end latency bars per config."""
    target_c = _choose_latency_concurrency(rows, concurrency)
    filtered = [r for r in rows if r.concurrency == target_c]
    if not filtered:
        raise ValueError(f"No rows found at concurrency={target_c} for latency chart.")

    configs = [r.config for r in filtered]
    p50s = [r.p50_latency for r in filtered]
    p95s = [r.p95_latency for r in filtered]
    p99s = [r.p99_latency for r in filtered]

    x_positions = list(range(len(configs)))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    bars_50 = ax.bar([x - width for x in x_positions], p50s, width, label="p50")
    bars_95 = ax.bar(x_positions, p95s, width, label="p95")
    bars_99 = ax.bar([x + width for x in x_positions], p99s, width, label="p99")

    for group in (bars_50, bars_95, bars_99):
        for bar in group:
            h = bar.get_height()
            ax.annotate(
                f"{h:.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    if log_scale:
        ax.set_yscale("log")
        min_pos = min(v for v in (*p50s, *p95s, *p99s) if v > 0)
        ax.set_ylim(bottom=min_pos * 0.5, top=max(*p50s, *p95s, *p99s) * 1.35)
    else:
        ax.set_ylim(bottom=0, top=max(*p50s, *p95s, *p99s) * 1.15)

    ax.set_xticks(x_positions)
    ax.set_xticklabels(configs, rotation=15, ha="right")
    ax.set_ylabel("End-to-End Latency (ms)")
    ax.set_title(f"Latency Percentiles by Config (Concurrency = {target_c})")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_quality_vs_memory(
    rows: list[SummaryRow],
    out_path: Path,
    metric: str = "auto",
) -> Path | None:
    """Plot quality (exact_match or ppl) vs peak memory (MiB) per config."""
    by_config: dict[str, list[SummaryRow]] = defaultdict(list)
    for row in rows:
        by_config[row.config].append(row)

    if metric == "auto":
        has_em = any(r.exact_match is not None for r in rows)
        has_ppl = any(r.ppl is not None for r in rows)
        if has_em:
            chosen = "exact_match"
        elif has_ppl:
            chosen = "ppl"
        else:
            return None
    else:
        chosen = metric

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    plotted = 0

    for config, cfg_rows in by_config.items():
        peak_mem = max(r.peak_mem_mb for r in cfg_rows)
        qual_vals = [
            (r.exact_match if chosen == "exact_match" else r.ppl)
            for r in cfg_rows
            if (r.exact_match if chosen == "exact_match" else r.ppl) is not None
        ]
        if not qual_vals:
            continue
        qual = qual_vals[0]
        plotted += 1
        ax.scatter([peak_mem], [qual], s=110, label=config, zorder=4)
        ax.annotate(
            config,
            xy=(peak_mem, qual),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
        )

    if plotted == 0:
        plt.close(fig)
        return None

    ax.set_xlabel("Peak Memory Footprint (MiB)")
    if chosen == "exact_match":
        ax.set_ylabel("Exact Match Accuracy (higher is better)")
        ax.set_title("Quality (Exact Match) vs. Peak Memory")
    else:
        ax.set_ylabel("Perplexity (lower is better)")
        ax.set_title("Quality (Perplexity) vs. Peak Memory")

    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for generating Phase 4 benchmark charts."""
    parser = argparse.ArgumentParser(description="Plot Phase 4 benchmark charts from summary.csv.")
    parser.add_argument("--summary", type=Path, default=Path("results/summary.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--latency-concurrency",
        type=int,
        default=None,
        help="Concurrency slice for latency_percentiles.png (default: highest common).",
    )
    parser.add_argument(
        "--log-latency",
        action="store_true",
        help="Use log scale on y-axis of latency_percentiles.png.",
    )
    parser.add_argument(
        "--quality-metric",
        default="auto",
        choices=["auto", "exact_match", "ppl"],
        help="Metric for quality_vs_memory.png y-axis.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    rows = load_summary_rows(args.summary)

    p1 = plot_throughput_vs_concurrency(rows, args.out_dir / "throughput_vs_concurrency.png")
    print(f"Saved {p1}")

    p2 = plot_latency_percentiles(
        rows,
        args.out_dir / "latency_percentiles.png",
        concurrency=args.latency_concurrency,
        log_scale=args.log_latency,
    )
    print(f"Saved {p2}")

    p3 = plot_quality_vs_memory(
        rows,
        args.out_dir / "quality_vs_memory.png",
        metric=args.quality_metric,
    )
    if p3 is not None:
        print(f"Saved {p3}")
    else:
        print("Skipped quality_vs_memory.png (no ppl or exact_match values in summary.csv)")


if __name__ == "__main__":
    main()
