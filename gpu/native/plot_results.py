"""Summarize raw timing samples and export vector and raster performance figures."""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def grouped(path, keys):
    groups = defaultdict(list)
    with path.open(newline="") as data:
        for row in csv.DictReader(data):
            groups[tuple(row[key] for key in keys)].append(row)
    return groups


def quantiles(values):
    return np.quantile(values, [0.25, 0.5, 0.75])


def measurements(root):
    output = []
    keys = ("workload", "cells", "points", "output", "method", "threads")
    for path, protocol in [(root / "benchmark_raw_6c.csv", "6c"), (root / "benchmark_raw_12t.csv", "12t")]:
        groups = grouped(path, keys)
        assert len(groups) == 45, f"Missing benchmark groups in {path}"
        for key, rows in groups.items():
            assert {int(r["rep"]) for r in rows} == set(range(7)) and len(rows) == 7
            item = dict(zip(keys, key), protocol=protocol, repetitions=len(rows))
            n = int(item["points"])
            for field in ("h2d_ms", "kernel_ms", "d2h_ms", "wall_ms"):
                samples = np.array([float(row[field]) for row in rows])
                for suffix, value in zip(("q1", "median", "q3"), quantiles(samples)):
                    item[f"{field}_{suffix}"] = value
                if field != "wall_ms" and (field != "kernel_ms" or not np.all(samples > 0)):
                    continue
                for suffix, value in zip(("q1", "median", "q3"), quantiles(n / samples / 1e3)):
                    item[f"{field}_mquery_s_{suffix}"] = value
            for field in ("wall_ms", "kernel_ms"):
                for stat in ("q1", "median", "q3"):
                    item.setdefault(f"{field}_mquery_s_{stat}", "")
            for field in ("h2d_bytes_per_point", "d2h_bytes_per_point"):
                item[field] = int(rows[0][field])
            output.append(item)
    with (root / "benchmark_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    return output


def select(data, **conditions):
    return [r for r in data if all(r[key] == val for key, val in conditions.items())]


def export(fig, path):
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)


def throughput_figure(data, path):
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.15), sharey=True, layout="constrained")
    roles = [
        ("CUDA kernel", "cuda", "0", "12t", "kernel_ms", "#0072B2", "o", "-"),
        ("CUDA end to end", "cuda", "0", "12t", "wall_ms", "#0072B2", "s", "--"),
        ("C++ 6 cores", "e1_compact", "6", "6c", "wall_ms", "#D55E00", "^", "-"),
        ("C++ 12 threads", "e1_compact", "12", "12t", "wall_ms", "#9A4D00", "v", ":"),
        ("C++ 1 thread", "e1_compact", "1", "6c", "wall_ms", "#555555", "D", "-."),
    ]
    for index, (ax, (case, name)) in enumerate(zip(axes, [
        ("dense_four", "Dense four-hole"),
        ("dense_small", "Dense small-hole"),
        ("scattered_xyz", "Scattered XYZ"),
    ])):
        for label, method, threads, protocol, field, color, marker, style in roles:
            rows = sorted(
                select(data, workload=case, output="compact", method=method,
                       threads=threads, protocol=protocol),
                key=lambda row: int(row["points"]),
            )
            x = [int(r["points"]) for r in rows]
            lo, med, hi = [np.array([r[f"{field}_mquery_s_{key}"] for r in rows])
                           for key in ("q1", "median", "q3")]
            ax.errorbar(x, med, yerr=[med-lo, hi-med], color=color, marker=marker, ls=style,
                        markersize=4.2, lw=1.2, capsize=2, label=label)
        ax.set(xscale="log", yscale="log", xticks=x, xticklabels=["4k", "263k", "1.05M", "4.20M"],
               ylim=(4.5, 450), xlabel="Queries per batch")
        ax.set_yticks([5, 10, 25, 50, 100, 250, 400], ["5", "10", "25", "50", "100", "250", "400"])
        ax.tick_params(axis="both", which="minor", bottom=False, left=False)
        ax.set_title(f"{'abc'[index]}   {name}", loc="left")
        ax.grid(which="major", alpha=0.23, axis="y")
    axes[0].set_ylabel("Throughput (million queries/s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="outside lower center", frameon=False, fontsize=8)
    export(fig, path)


def phase_figure(data, root, path):
    fig, (phases, tune) = plt.subplots(1, 2, figsize=(8.2, 3.35), layout="constrained")
    workloads = [
        ("dense_four", "compact", "Dense / compact"),
        ("dense_four", "full", "Dense / full"),
        ("dense_four", "pipelined", "Dense / full, 4 streams"),
        ("scattered_xyz", "compact", "XYZ / compact"),
    ]
    stage_names = {
        "h2d": ("H→D", "#E69F00", "D"),
        "kernel": ("Kernel", "#0072B2", "o"),
        "d2h": ("D→H", "#009E73", "s"),
        "wall": ("End to end", "#333333", "x"),
    }
    for y, (workload, output, _) in enumerate(workloads):
        if output == "pipelined":
            pipeline = grouped(root / "pipeline.csv", ("streams",))
            samples = pipeline[("4",)]
            assert len(samples) == 9
            lo, med, hi = quantiles([float(row["wall_ms"]) for row in samples])
            _, color, marker = stage_names["wall"]
            phases.errorbar(med, y, xerr=[[med-lo], [hi-med]], capsize=2, marker=marker, ls="", color=color)
            continue
        row, = select(data, protocol="12t", method="cuda", workload=workload, output=output, cells="2048")
        for j, (stage, (label, color, marker)) in enumerate(stage_names.items()):
            med = row[f"{stage}_ms_median"]
            if stage == "h2d" and not med:
                continue
            lo = row[f"{stage}_ms_q1"]
            hi = row[f"{stage}_ms_q3"]
            phases.errorbar(med, y + (j-1.5)*0.14, xerr=[[med-lo], [hi-med]], capsize=2,
                            marker=marker, ls="", color=color,
                            label=label if y == (3 if stage == "h2d" else 0) else None)
    phases.set_yticks(range(len(workloads)), [name for _, _, name in workloads])
    phases.invert_yaxis()
    phases.set(xlim=(0, None), xlabel="Time (ms)")
    phases.set_title("a   Transfer and compute time, 4.20M queries", loc="left")
    phases.grid(which="major", alpha=0.23, axis="x")
    handles, labels = phases.get_legend_handles_labels()
    legend = dict(zip(labels, handles))
    label_order = [stage[0] for stage in stage_names.values()]
    fig.legend([legend[label] for label in label_order], label_order, ncol=4,
               loc="outside lower center", frameon=False, fontsize=8)

    tables = grouped(root / "tuning.csv", ("workload", "solver", "block"))
    tuning_cases = [("dense_four", "Dense"), ("scattered_xyz", "Scattered XYZ"),
                    ("ordered_xyz", "Ordered XYZ")]
    for column, (solver, label, color, hatch) in enumerate([
        ("indexed", "Indexed", "#8EA4B4", ""), ("scalar", "Scalar pivot", "#56B4E9", "//"),
        ("specialized", "Specialized", "#0072B2", ""),
    ]):
        times = []
        for workload, _ in tuning_cases:
            rows = tables[workload, solver, "128"]
            assert len(rows) == 11
            times.append(quantiles([float(r["kernel_ms"]) for r in rows]))
        lo, med, hi = np.array(times).T
        tune.bar(np.arange(3) + (column-1)*0.24, med, width=0.23, label=label, color=color, hatch=hatch,
                 yerr=[med-lo, hi-med], error_kw={"elinewidth": .8, "capsize": 2})
    tune.set_xticks(range(3), [label for _, label in tuning_cases])
    tune.set(ylabel="Kernel time (ms)", ylim=(0, 6.4))
    tune.set_title("b   Kernel tuning, 1.05M queries", loc="left")
    tune.legend(loc="upper right", frameon=True, fontsize=8)
    tune.grid(which="major", alpha=0.23, axis="y")
    export(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    data = measurements(args.results)
    figures = args.results / "figures"
    figures.mkdir(exist_ok=True)
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "pdf.fonttype": 42,
    })
    throughput_figure(data, figures / "throughput")
    phase_figure(data, args.results, figures / "profiling")
    (figures / "manifest.json").write_text(json.dumps({
        "matplotlib": mpl.__version__, "numpy": np.__version__, "png_dpi": 300,
        "figures": {
            "throughput": {
                "width_in": 8.2, "height_in": 3.15, "source": "../benchmark_summary.csv",
                "description": "Compact output, median and interquartile range. CUDA is from the 12-thread comparison run.",
            },
            "profiling": {
                "width_in": 8.2, "height_in": 3.35,
                "source": ["../benchmark_summary.csv", "../tuning.csv", "../pipeline.csv"],
                "description": "Median and interquartile range. Dense queries need no coordinate upload. "
                               "Ordered XYZ excludes one-time host reordering.",
            },
        },
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
