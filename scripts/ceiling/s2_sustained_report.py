"""Build a live or final report from the sweep's per-seed JSON files.

Run on the host storing the merged results, e.g.
python -m scripts.ceiling.s2_sustained_report --root /path/to/sweep/runs
"""

import argparse
from bisect import bisect_right
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def table(path, records):
    if not records:
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as dst:
        w = csv.DictWriter(dst, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    tmp.replace(path)


def survival(rows, steps):
    # A loss at t is already out at t. Timeouts are still in play at the cutoff.
    ends = sorted(int(row["steps"]) + (row["end"] == "timeout") for row in rows)
    return [100 * (len(ends) - bisect_right(ends, t)) / len(ends) for t in steps]


def plot(root):
    """Show survival throughout the long test. Use the same launches at every horizon."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(13.5, 7.6), facecolor="white")
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.066, right=0.98, top=0.78, bottom=0.12, hspace=0.44, wspace=0.15)
    ink = "#16334A"
    style = [
        ("raw_2m", "Raw at 2M", "#D46E26", "--"),
        ("raw", "Raw at stop", "#8066A8", "-"),
        ("swa", "Averaged at stop", "#007E75", "-"),
    ]
    times = list(range(501))
    for ax, target in zip(axes.flat, ["s2_0", "s2_1", "s2_2", "s2_3", "s2_4", "proxy"]):
        jobs = sorted(root.glob(f"{target}_s*"))
        if not jobs or any(not (j / "evaluation/results.json").exists() for j in jobs):
            raise ValueError(f"Waiting for final evaluations for {target}")
        for tag, name, color, line in style:
            episodes = []
            for job in jobs:
                with (job / "evaluation" / tag / "episodes_10000.csv").open() as file:
                    rows = list(csv.DictReader(file))
                assert [int(r["launch"]) for r in rows] == list(range(1_000_000, 1_000_100))
                episodes.extend(rows)
            pct = survival(episodes, [t * 20 for t in times])
            ax.step(times, pct, where="post", lw=2.5 if tag == "swa" else 1.7, c=color, ls=line, label=name)
        label = "Real-plant proxy" if target == "proxy" else target.upper()
        ax.set_title(label, color=ink, fontsize=13, weight="bold", loc="left", pad=10)
        ax.set_title(f"{pct[-1]:.1f}% at 500 s", color=color, fontsize=11, loc="right", pad=10)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE4EB")
        ax.tick_params(length=0, pad=5, labelcolor=ink)
        ax.set(xlim=(0, 500), ylim=(-2, 102), xticks=range(0, 501, 100), yticks=range(0, 101, 25))
        ax.yaxis.set_major_formatter(PercentFormatter(100))
    fig.text(0.066, 0.925, "How long does the puck stay in play?", fontsize=21, weight="bold", color=ink)
    fig.text(
        0.066,
        0.87,
        "Share of rallies still going at each second of the 500-second test",
        fontsize=12,
        color=ink,
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.99, 0.954),
        ncol=3,
        frameon=False,
        labelcolor=ink,
        fontsize=11,
    )
    fig.text(0.5, 0.035, "Elapsed seconds", ha="center", fontsize=12, color=ink)
    fig.savefig(root.parent / "survival.png", dpi=150)


def report(root):
    out = root.parent
    states, tests, previews = [], [], []
    for file in sorted(root.glob("*/status.json")):
        job = file.parent
        state = read(file)
        seed = state["seed"]
        selected = read(job / "selection.json")
        final = read(job / "evaluation/results.json")
        previous = read(out / "direct" / job.name / "results.json") or []
        reference = read(out / "reference/results.json") if job.name == "proxy_s0" else []
        early = read(job / "early_2m/results.json") if not final else []
        for row in (final or early or []) + previous + (reference or []):
            assert row["target"] == state["target"]
            assert row["episodes"] == {250: 1000, 10000: 100}[row["cap"]]
            tests.append(dict(seed=seed, **row))
        progress = sorted(job.glob("validation/*/results.json"), key=lambda p: int(p.parent.name))
        for path in progress:
            (row,) = read(path)
            previews.append(dict(seed=seed, **row))
        last = previews[-1] if progress else None
        states.append(
            dict(
                job=job.name,
                host=state["host"],
                gpu=state["gpu"],
                phase="evaluated" if final else state["phase"],
                step=selected["step"] if selected else state["step"],
                gate=selected["stop"] if selected else state.get("next_check", ""),
                preview_step=int(last["policy"]) if last else None,
                hits=last["hits_mean"] if last else None,
                returns=last["sent_back_mean"] if last else None,
                timeouts=last["timeouts"] if last else None,
                updated=state.get("updated", ""),
            )
        )
    table(out / "progress.csv", states)
    table(out / "validation.csv", previews)
    table(out / "metrics.csv", tests)
    n_done = sum(s["phase"] == "evaluated" for s in states)
    lines = [
        "# S2 sustained juggling oracle",
        "",
        f"Updated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}. **{n_done} of {len(states)} runs evaluated.**",
        "",
        "Each S2 policy trains on its own fixed target. The proxy uses the historical real-plant simulator. "
        "All episodes use the two-step command queue and unshaped reward. No robot data were collected.",
        "",
    ]
    links = [
        ("Recipe", "source/docs/s2-sustained-oracle.md"),
        ("Per-seed test results", "metrics.csv"),
        ("Training progress", "progress.csv"),
        ("Validation history", "validation.csv"),
    ]
    lines.extend([" · ".join(f"[{name}]({path})" for name, path in links if (out / path).exists()), ""])
    if (out / "survival.png").exists():
        lines.extend(["![Fraction of rallies still in play across the six simulators](survival.png)", ""])
    titles = {
        "sustained_5x": "All six simulators over 500 seconds, 5× speed",
        "sustained_1x": "All six simulators over 500 seconds, real time",
        "at_2M": "Two training recipes at 2M with all three history seeds",
        "targets": "Previous TD3, history at 2M, raw stop and averaged actor",
        "proxy": "Real-plant proxy and archived actor",
    }
    for movie in sorted((out / "videos").glob("*.mp4")):
        if not movie.name.endswith(".partial.mp4"):
            lines.append(f"- [{titles.get(movie.stem, movie.stem.upper())}](videos/{movie.name})")
    if tests:
        lines.extend(
            [
                "",
                "## Held-out episodes",
                "",
                "Each row pools matched launches across the listed seeds. Each seed has 1,000 short and 100 long episodes. "
                "A timeout means the puck stayed in play for 12.5 or 500 seconds. Hits count incoming impacts. "
                "Returns count crossings back over center after a hit. Means include losses.",
                "",
                "| Target | Policy | Seeds | 250 timeouts | Hits | Returns | 10k timeouts | Hits | Returns | 10k timeouts by seed |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        names = {
            "previous_2m": "Prior TD3 at 2M",
            "reference": "Archived SWA",
            "raw_2m": "History at 2M",
            "raw": "Selected raw",
            "swa": "**Selected SWA**",
        }
        for target in sorted({r["target"] for r in tests}):
            for tag, title in names.items():
                rows = [r for r in tests if r["target"] == target and r["policy"] == tag]
                if not rows:
                    continue
                short = [r for r in rows if r["cap"] == 250]
                long = [r for r in rows if r["cap"] == 10_000]
                seeds = [r["seed"] for r in short]
                assert seeds == [r["seed"] for r in long] and len(seeds) == len(set(seeds))
                cells = [target, title, ", ".join(map(str, seeds))]
                for group in (short, long):
                    k = sum(r["timeouts"] for r in group)
                    n = sum(r["episodes"] for r in group)
                    cells.extend(
                        [
                            f"{k}/{n} ({100*k/n:.1f}%)",
                            f"{mean(r['hits_mean'] for r in group):.2f}",
                            f"{mean(r['sent_back_mean'] for r in group):.2f}",
                        ]
                    )
                cells.append(", ".join(str(r["timeouts"]) for r in long))
                lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## Run status",
            "",
            "Step shows the latest training report or selected checkpoint. The last four columns use 32 separate "
            "validation starts at the indicated checkpoint. They have no role in selection.",
            "",
            "| Run | Host / GPU | Status | Step | Next check or stop | Preview step | Hits | Returns | Timeouts |",
            "|---|---|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for s in states:
        name = s["job"]
        gate = s["gate"]
        gate = f"{gate:,}" if isinstance(gate, int) else gate
        val = "— | — | — | —"
        if s["preview_step"]:
            val = f"{s['preview_step']:,} | {s['hits']:.2f} | {s['returns']:.2f} | {s['timeouts']}/32"
        lines.append(
            f"| [{name}](runs/{name}/status.json) | {s['host']} / {s['gpu']} | {s['phase']} | "
            f"{s['step']:,} | {gate} | {val} |"
        )
    tmp = out / "README.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(out / "README.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--plot", action="store_true", help="Draw the long-test curves once all seeds finish")
    args = p.parse_args()
    root = args.root.resolve()
    if args.plot:
        plot(root)
    report(root)
