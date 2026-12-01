#!/usr/bin/env python3
"""Helpers for the KuaiRand-27K sequence length sweep (sweep_seq_len_27k.sh).

  seq_len_sweep.py subset      write data/KuaiRand-27K/eval_16k: the eval users
                               whose sequence fills the 16,384 window
  seq_len_sweep.py summarize   aggregate logs/kuairand/seqlen_sweep into
                               summary.json, summary.md and dense_time.png
  seq_len_sweep.py negatives   write data/KuaiRand-27K/eval_16k/negatives.npy:
                               1,000 popularity-sampled videos per eval_16k
                               user, none from that user's own sequence
  seq_len_sweep.py summarize-baselines
                               aggregate logs/kuairand/baselines_4k
                               (baselines_4k_27k.sh) into summary.json and
                               summary.md
"""

import argparse
import json
import math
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


def _video_ids(line: bytes):
    import numpy as np

    start = line.index(b'"[') + 2
    return np.fromstring(line[start : line.index(b']"', start)], dtype=np.int64, sep=",")


def negatives(per_user: int = 1000, seed: int = 0, uniform: bool = False) -> None:
    import numpy as np

    # popularity: interactions per video over the train-split users
    histories = []
    with open(DATA, "rb") as src:
        src.readline()
        for row, line in enumerate(src):
            if row >= TRAIN_USERS:
                break
            histories.append(_video_ids(line))
    counts = np.bincount(np.concatenate(histories))
    del histories
    if uniform:
        counts = (counts > 0).astype(np.int64)
    cdf = np.cumsum(counts)
    rng = np.random.default_rng(seed)
    rows = []
    with open(SUBSET, "rb") as src:
        src.readline()
        for line in src:
            own = _video_ids(line)
            # oversample, then drop repeats and the user's own items
            draws = np.searchsorted(cdf, rng.integers(0, cdf[-1], 2 * per_user), "right")
            _, first = np.unique(draws, return_index=True)
            draws = draws[np.sort(first)]
            draws = draws[~np.isin(draws, own)]
            assert len(draws) >= per_user, "raise the oversampling factor"
            rows.append(draws[:per_user])
    out = SUBSET.parents[3] / ("negatives_uniform.npy" if uniform else "negatives.npy")
    np.save(out, np.stack(rows))
    print(
        f"{len(rows)} users x {per_user} negatives from {int((counts > 0).sum()):,} "
        f"videos written to {out}"
    )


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


BASELINES = [
    "full_16k",
    "recent_4k",
    "recent2k_random2k",
    "recent2k_oldest2k",
    "sla_16k",
]
ACCURACY_METRICS = ["auc", "ne", "accuracy", "logloss"]
RANK_METRICS = [f"{m}@{k}" for k in (10, 50, 200) for m in ("hr", "ndcg")]


def _mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def _rank_metric(name: str, rank: float) -> float:
    kind, k = name.split("@")
    if rank > int(k):
        return 0.0
    return 1.0 if kind == "hr" else 1.0 / math.log2(rank + 1)


def summarize_baselines(out: Path) -> None:
    summary: dict = {"timing": {}, "accuracy": {}, "ranking": {}}
    lines: list[str] = []

    # timing: mean and std over runs of each run's mean
    for name in BASELINES:
        runs = [r for r in map(_read_run, sorted((out / "timing" / name).glob("run_*"))) if r]
        if runs:
            summary["timing"][name] = {
                key: _mean_std([r[key] for r in runs]) for key in runs[0]
            }
    if summary["timing"]:
        lines += [
            "Timing, ms, mean ± std over runs:",
            "",
            "| Config | Runs | " + " | ".join(label for _, label, _ in METRICS) + " |",
            "|---|---|" + "---|" * len(METRICS),
        ]
        for name, row in summary["timing"].items():
            lines.append(
                f"| {name} | {row['dense']['n']} | "
                + " | ".join(
                    f"{row[key]['mean'] * 1e3:.1f} ± {row[key]['std'] * 1e3:.1f}"
                    for key, _, _ in METRICS
                )
                + " |"
            )

    # accuracy: one file per config, or one per seed
    for name in BASELINES:
        files = sorted((out / "accuracy").glob(f"{name}.json")) + sorted(
            (out / "accuracy").glob(f"{name}_seed*.json")
        )
        results = [json.loads(f.read_text()) for f in files]
        if results:
            summary["accuracy"][name] = {
                "num_users": results[0]["num_users"],
                "mean_uih_items": results[0]["mean_uih_items"],
                "tasks": {
                    task: {
                        metric: _mean_std([r["metrics"][task][metric] for r in results])
                        for metric in results[0]["metrics"][task]
                    }
                    for task in results[0]["metrics"]
                },
            }
    if "full_16k" in summary["accuracy"]:
        full = summary["accuracy"]["full_16k"]["tasks"]["is_click"]
        lines += [
            "",
            "Accuracy, is_click, with the difference to full_16k:",
            "",
            "| Config | Seeds | " + " | ".join(ACCURACY_METRICS) + " |",
            "|---|---|" + "---|" * len(ACCURACY_METRICS),
        ]
        for name, row in summary["accuracy"].items():
            task = row["tasks"]["is_click"]
            cells = []
            for metric in ACCURACY_METRICS:
                cell = f"{task[metric]['mean']:.4f}"
                if task[metric]["n"] > 1:
                    cell += f" ± {task[metric]['std']:.4f}"
                if name != "full_16k":
                    cell += f" ({task[metric]['mean'] - full[metric]['mean']:+.4f})"
                cells.append(cell)
            lines.append(f"| {name} | {task['auc']['n']} | " + " | ".join(cells) + " |")

    # ranking: mean and standard error over users, paired difference to full_16k
    for negatives_dir in sorted((out / "ranking").glob("*")):
        results = {
            name: json.loads((negatives_dir / f"{name}.json").read_text())
            for name in BASELINES
            if (negatives_dir / f"{name}.json").exists()
        }
        if "full_16k" not in results:
            continue
        table: dict = {}
        for name, result in results.items():
            assert len(result["ranks"]) == len(results["full_16k"]["ranks"])
            table[name] = {"num_users": result["num_users"], "mean_rank": result["mean_rank"]}
            for metric in RANK_METRICS:
                values = [_rank_metric(metric, r) for r in result["ranks"]]
                base = [_rank_metric(metric, r) for r in results["full_16k"]["ranks"]]
                diffs = [v - b for v, b in zip(values, base)]
                table[name][metric] = {
                    "mean": statistics.mean(values),
                    "stderr": statistics.stdev(values) / math.sqrt(len(values)),
                    "diff": statistics.mean(diffs),
                    "diff_stderr": statistics.stdev(diffs) / math.sqrt(len(diffs)),
                }
        summary["ranking"][negatives_dir.name] = table
        users = table["full_16k"]["num_users"]
        lines += [
            "",
            f"Ranking, {negatives_dir.name}, {users} users, mean ± standard error "
            "(paired difference to full_16k ± its standard error):",
            "",
            "| Config | Mean rank | " + " | ".join(RANK_METRICS) + " |",
            "|---|---|" + "---|" * len(RANK_METRICS),
        ]
        for name, row in table.items():
            cells = []
            for metric in RANK_METRICS:
                cell = f"{row[metric]['mean']:.4f} ± {row[metric]['stderr']:.4f}"
                if name != "full_16k":
                    cell += f" ({row[metric]['diff']:+.4f} ± {row[metric]['diff_stderr']:.4f})"
                cells.append(cell)
            lines.append(f"| {name} | {row['mean_rank']:.0f} | " + " | ".join(cells) + " |")

    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["subset", "summarize", "negatives", "summarize-baselines"],
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="results directory (default: logs/kuairand/seqlen_sweep, or "
        "logs/kuairand/baselines_4k for summarize-baselines)",
    )
    parser.add_argument(
        "--uniform",
        action="store_true",
        help="negatives: sample seen videos uniformly instead of by popularity",
    )
    args = parser.parse_args()
    if args.command == "subset":
        subset()
    elif args.command == "negatives":
        negatives(uniform=args.uniform)
    elif args.command == "summarize-baselines":
        summarize_baselines(args.out or REPO / "logs/kuairand/baselines_4k")
    else:
        summarize(args.out or REPO / "logs/kuairand/seqlen_sweep")


if __name__ == "__main__":
    main()
