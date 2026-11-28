#!/usr/bin/env python3
"""Helpers for the KuaiRand-27K sequence length sweep (sweep_seq_len_27k.sh).

  seq_len_sweep.py subset      write data/KuaiRand-27K/eval_16k: the eval users
                               whose sequence fills the 16,384 window
  seq_len_sweep.py summarize   aggregate logs/kuairand/seqlen_sweep into
                               summary.json, summary.md and dense_time.png
"""

import argparse
import json
import re
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data/KuaiRand-27K/data/processed_seqs.csv"
SUBSET = REPO / "data/KuaiRand-27K/eval_16k/data/KuaiRand-27K/data/processed_seqs.csv"
TRAIN_USERS = 20464  # first 75% of the 27,285 users
# 16,384 window minus 6 contextual tokens: history plus candidates
FULL_WINDOW_ITEMS = 16378

# (key, label, source): per-run mean, in seconds
METRICS = [
    ("loadgen", "LoadGen latency", "summary"),
    ("prediction", "Model time per batch", "timing"),
    ("dense", "Dense (GPU)", "timing"),
    ("sparse", "Sparse (CPU)", "timing"),
]


def subset() -> None:
    SUBSET.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with open(DATA, "rb") as src, open(SUBSET, "wb") as dst:
        dst.write(src.readline())
        for row, line in enumerate(src):
            if row < TRAIN_USERS:
                continue
            start = line.index(b'"[')
            items = line.count(b",", start, line.index(b']"', start)) + 1
            if items >= FULL_WINDOW_ITEMS:
                dst.write(line)
                kept += 1
    print(f"{kept} users written to {SUBSET}")


def _read_run(run_dir: Path) -> dict[str, float] | None:
    results = run_dir / "results.json"
    summary = run_dir / "mlperf_log_summary.txt"
    if not results.exists() or not summary.exists():
        return None
    timing = json.loads(results.read_text())["timing_s"]
    text = summary.read_text()

    def latency(name: str) -> float:
        match = re.search(rf"{re.escape(name)} latency \(ns\)\s*:\s*(\d+)", text)
        assert match, f"{name} latency missing in {summary}"
        return int(match.group(1)) / 1e9

    run = {key: timing[key]["mean"] for key, _, src in METRICS if src == "timing"}
    run["loadgen"] = latency("Mean")
    run["loadgen_p50"] = latency("50.00 percentile")
    run["loadgen_p99"] = latency("99.00 percentile")
    run["queue"] = timing["queue"]["mean"]
    run["qps"] = float(
        re.search(r"Completed samples per second\s*:\s*([\d.]+)", text).group(1)
    )
    return run


def _plot(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, muted, grid, series = (
        "#fcfcfb",
        "#0b0b0b",
        "#52514e",
        "#e6e5e0",
        "#2a78d6",
    )
    lens = [r["seq_len"] for r in rows]
    mean = [r["dense"]["mean"] * 1e3 for r in rows]
    std = [r["dense"]["std"] * 1e3 for r in rows]

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=160, facecolor=surface)
    ax.set_facecolor(surface)
    ax.errorbar(lens, mean, yerr=std, color=series, linewidth=2, capsize=3, zorder=3)
    ax.plot(
        lens,
        mean,
        "o",
        color=series,
        markersize=8,
        markeredgecolor=surface,
        markeredgewidth=2,
        zorder=4,
    )
    for i in (0, len(rows) - 1):
        ax.annotate(
            f"{mean[i]:.1f} ms",
            (lens[i], mean[i]),
            textcoords="offset points",
            xytext=(0, 10) if i == 0 else (-8, 8),
            ha="center" if i == 0 else "right",
            color=ink,
            fontsize=10,
        )
    ax.set_xticks(lens)
    ax.set_xticklabels([f"{n:,}" for n in lens], color=muted, fontsize=9)
    ax.tick_params(axis="y", colors=muted, labelsize=9, length=0)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, max(mean) * 1.15)
    ax.set_xlim(0, max(lens) * 1.04)
    ax.grid(axis="y", color=grid, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.set_xlabel("Sequence length (tokens per user)", color=muted, fontsize=10)
    ax.set_ylabel("Dense (GPU) time per batch of 16, ms", color=muted, fontsize=10)
    runs = rows[0]["runs"]
    ax.set_title(
        "HSTU Ultra dense (GPU) time grows faster than sequence length",
        color=ink,
        fontsize=12,
        loc="left",
        pad=22,
    )
    ax.text(
        0,
        1.03,
        f"KuaiRand-27K, 12 layers, batch 16, one H100. Mean of {runs} runs, "
        "bars are one standard deviation.",
        transform=ax.transAxes,
        color=muted,
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, facecolor=surface)


def summarize(out: Path) -> None:
    rows = []
    for len_dir in sorted(out.glob("len_*"), key=lambda p: int(p.name.split("_")[1])):
        runs = [r for r in map(_read_run, sorted(len_dir.glob("run_*"))) if r]
        if not runs:
            continue
        row = {"seq_len": int(len_dir.name.split("_")[1]), "runs": len(runs)}
        for key in runs[0]:
            values = [r[key] for r in runs]
            row[key] = {
                "mean": statistics.mean(values),
                "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            }
        rows.append(row)
    (out / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")

    def cell(row: dict, key: str) -> str:
        return f"{row[key]['mean'] * 1e3:.1f} ± {row[key]['std'] * 1e3:.1f}"

    lines = [
        "| Sequence length | Runs | "
        + " | ".join(f"{label}, ms" for _, label, _ in METRICS)
        + " |",
        "|---|---|" + "---|" * len(METRICS),
    ]
    for row in rows:
        lines.append(
            f"| {row['seq_len']:,} | {row['runs']} | "
            + " | ".join(cell(row, key) for key, _, _ in METRICS)
            + " |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    _plot(rows, out / "dense_time.png")
    print(f"plot: {out / 'dense_time.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["subset", "summarize"])
    parser.add_argument("--out", type=Path, default=REPO / "logs/kuairand/seqlen_sweep")
    args = parser.parse_args()
    if args.command == "subset":
        subset()
    else:
        summarize(args.out)


if __name__ == "__main__":
    main()
