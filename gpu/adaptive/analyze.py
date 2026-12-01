"""Aggregate E4 repetitions and render performance and frontier figures."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run import dump, topology

CASES = ("identity", "affine", "mild", "strong")
LABELS = {"identity": "Identity", "affine": "Clamped affine",
          "mild": "Mild Q1", "strong": "Strong Q1"}
METRICS = ("end_to_end_ms", "wall", "prepare", "scheduling", "qualify_cpu", "solve_cpu", "kernel",
           "qualify_gpu", "h2d", "d2h", "request_wall", "raster", "extract_ms",
           "queries", "h2d_bytes", "d2h_bytes", "below_one_block_per_sm_levels",
           "queries_in_small_gpu_levels", "gpu_tail_lane_fraction", "gpu_query_rate_millions")


def group_files(sources):
    groups, levels = defaultdict(list), defaultdict(list)
    for path in sources:
        protocol = json.loads((path/"protocol.json").read_text())
        reps = range(protocol["repeats"])
        with (path/"raw.csv").open(newline="") as file:
            raw = list(csv.DictReader(file))
        assert len(raw) == len(reps)*len(protocol["routes"])*len(protocol["sizes"])*len(protocol["cases"])
        for row in raw:
            key = (row["case"], int(row["cells"]), row["route"])
            groups[key].append({k: float(v) for k, v in row.items() if v and k not in ("case", "route")})
        with (path/"levels.csv").open(newline="") as file:
            for row in csv.DictReader(file):
                key = (row["case"], int(row["cells"]), row["route"], int(row["depth"]))
                levels[key].append(row)
    for key, rows in groups.items():
        assert len({r["rep"] for r in rows}) == len(rows), key
        assert len({r["queries"] for r in rows}) == 1, key
    return groups, levels


def summarize(groups):
    summaries = {}
    for key, rows in sorted(groups.items()):
        case, n, route = key
        out = dict(case=case, cells=n, route=route, repetitions=len(rows))
        for field in METRICS:
            for i, label in enumerate(("q1", "median", "q3")):
                values = [r[field] for r in rows if field in r]
                out[f"{field}_{label}"] = float(np.quantile(values, (i+1)/4)) if values else None
        summaries[key] = out
    return summaries


def compare(summaries, groups):
    rows = []
    for (case, n, route), s in summaries.items():
        if route.startswith("dense"):
            continue
        ref = "dense_cpu" if route.startswith("adaptive_cpu") else "dense_cuda"
        d = summaries[case,n,ref]
        b = sorted(groups[case,n,ref], key=lambda r: r["rep"])
        a = sorted(groups[case,n,route], key=lambda r: r["rep"])
        dense_wall = np.array([r["end_to_end_ms"] for r in b])
        adaptive_wall = np.array([r["end_to_end_ms"] for r in a])
        wall = dense_wall/adaptive_wall
        lo, center, hi = np.quantile(wall, [0.25, 0.5, 0.75])
        rows.append(dict(case=case, cells=n, route=route, reference=ref, repetitions=len(a),
                         dense_ms=d["end_to_end_ms_median"], adaptive_ms=s["end_to_end_ms_median"],
                         speedup_ratio_of_medians=d["end_to_end_ms_median"]/s["end_to_end_ms_median"],
                         native_speedup_ratio_of_medians=d["wall_median"]/s["wall_median"],
                         faster_repetitions=int((wall > 1).sum()), paired_ratio_q1=float(lo),
                         paired_ratio_median=float(center), paired_ratio_q3=float(hi),
                         all_adaptive_samples_faster=bool(adaptive_wall.max() < dense_wall.min()),
                         queries=int(s["queries_median"]), dense_queries=int(d["queries_median"]),
                         query_reduction=d["queries_median"]/s["queries_median"]))
    return rows


def csvout(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, path):
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)


def geometry(sources):
    rows = []
    for source in sources:
        for file in sorted((source/"geometry").glob("*.npz")):
            case, n = file.stem.rsplit("_",1)
            with np.load(file) as data:
                loops = np.split(data["points"],data["offsets"][1:-1])
                geo = topology(loops)
            assert geo["components"] == 1 and len(geo["hole_areas"]) == geo["holes"] == 4
            rows.append(dict(case=case,cells=int(n),components=geo["components"],holes=geo["holes"],
                             area=geo["area"],perimeter=geo["perimeter"],smallest_hole_area=geo["hole_areas"][0]))
    return rows


def crossover(rows, output):
    fig, axes = plt.subplots(2,4,sharex=True,sharey=True,figsize=(10,5.1))
    options = [
        ("adaptive_cpu_global", "CPU global", "#D55E00", "o", "--"),
        ("adaptive_cpu_local", "CPU local", "#D55E00", "s", "-"),
        ("adaptive_cuda_global", "CUDA global", "#0072B2", "o", "--"),
        ("adaptive_cuda_local", "CUDA local", "#0072B2", "s", "-"),
        ("device_enclosure_global", "Device enclosure global", "#6B4C9A", "D", "--"),
        ("device_enclosure_local", "Device enclosure local", "#6B4C9A", "^", "-"),
    ]
    size_steps = sorted({row["cells"] for row in rows})
    ymin = min(r["speedup_ratio_of_medians"] for r in rows)*.88
    ymax = max(r["speedup_ratio_of_medians"] for r in rows)*1.18
    for j, name in enumerate(CASES):
        for i, size in enumerate(("four", "small")):
            ax = axes[i,j]
            ax.set_xscale("log",base=2)
            ax.set_yscale("log",base=2)
            ax.axhline(1,color="#555555",lw=.8)
            ax.grid(axis="y",alpha=.22)
            for route, label, color, marker, ls in options:
                selected = sorted([r for r in rows if r["case"] == f"{name}_{size}_hole" and r["route"] == route],
                                  key=lambda r:r["cells"])
                if not selected:
                    continue
                ax.plot([r["cells"] for r in selected], [r["speedup_ratio_of_medians"] for r in selected],
                        label=label,color=color,marker=marker,ls=ls,lw=1.22,ms=3.6)
            if not i:
                ax.set_title(LABELS[name])
            ax.set_xticks(size_steps, [str(x) for x in size_steps])
            yticks = [2.**i for i in range(math.ceil(np.log2(ymin)), math.floor(np.log2(ymax))+1)]
            ax.set_yticks(yticks, [f"{y:g}×" for y in yticks])
            ax.set_ylim(ymin,ymax)
            ax.tick_params(which="minor", bottom=False,left=False)
    axes[0,0].set_ylabel("Standard hole\nDense / adaptive time")
    axes[1,0].set_ylabel("Small hole\nDense / adaptive time")
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.015),ncol=3,frameon=False)
    fig.supxlabel("Grid cells per axis",y=.145)
    fig.subplots_adjust(left=.106,right=.985,bottom=.235,top=.925,wspace=.12,hspace=.17)
    save(fig,output/"crossover")


def costs(groups, fronts, output):
    fig, (ax, depth_ax) = plt.subplots(1,2,figsize=(9.5,3.15),
                                      gridspec_kw={"width_ratios":[1.32,1.]})
    routes = [
        ("dense_cuda", "Dense CUDA"),
        ("adaptive_cuda_global", "Global host bound"),
        ("adaptive_cuda_local", "Local host bound"),
        ("device_enclosure_local", "Local device enclosure"),
    ]
    colors = ["#0072B2","#56B4E9","#009E73","#E69F00","#CC79A7","#909EA8","#D6DDE1"]
    labels = ["CUDA query","CUDA enclosure","Transfer and submission","Host frontier","Host enclosure",
              "Raster and contour","Setup and other"]
    route_names = [label for _,label in routes]
    for j,(route,_) in enumerate(routes):
        rows = groups["strong_four_hole",2048,route]
        data = []
        for r in rows:
            phases = [r["kernel"], r["qualify_gpu"], max(0,r["request_wall"]-r["kernel"]-r["qualify_gpu"]),
                      r["scheduling"], r["qualify_cpu"], r["raster"]+r["extract_ms"]]
            data.append([*phases, r["end_to_end_ms"]-sum(phases)])
        means = np.mean(data,axis=0)
        left = 0.
        for value, label, color in zip(means,labels,colors):
            ax.barh(j,value,left=left,color=color,height=.55,label=label if j==0 else None)
            left += value
    ax.set_yticks(range(len(routes)),route_names)
    ax.invert_yaxis()
    ax.set(xlabel="Mean end-to-end time (ms)")
    ax.set_title("a   Strong four-hole, 2048²",loc="left")
    ax.grid(axis="x",alpha=.2)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.004),ncol=4,frameon=False)

    for route, label, color, marker in [
        ("adaptive_cuda_global","Global bound","#D55E00","o"),
        ("adaptive_cuda_local","Local bound","#0072B2","s"),
    ]:
        stage = sorted(((d, float(rows[0]["queries"])) for (case,n,r,d),rows in fronts.items()
                        if case=="strong_four_hole" and n==2048 and r==route))
        d, queries = zip(*stage)
        depth_ax.plot(d,queries,label=label,marker=marker,ms=3.6,color=color)
    sms = int(groups["strong_four_hole",2048,"dense_cuda"][0]["sm_count"])
    depth_ax.axhline(128*(sms-1)+1,ls="--",color="#222222",lw=.9,label=f"{sms}-block threshold")
    depth_ax.set(yscale="log", xlabel="Refinement depth",ylabel="New queries per level",xticks=range(0,12,2))
    depth_ax.set_title("b   Adaptive CUDA batch size",loc="left")
    depth_ax.legend(loc="upper left",frameon=False)
    depth_ax.grid(axis="y",alpha=.22)
    fig.subplots_adjust(left=.186,right=.985,top=.905,bottom=.29,wspace=.35)
    save(fig,output/"gpu_costs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("inputs",type=Path,nargs="+")
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    groups, levels = group_files(args.inputs)
    summaries = summarize(groups)
    comparisons = compare(summaries,groups)
    csvout(args.output/"summary.csv",list(summaries.values()))
    csvout(args.output/"comparisons.csv",comparisons)
    selected = [r for r in comparisons if r["speedup_ratio_of_medians"] > 1.]
    validations = [row for p in args.inputs for row in json.loads((p/"validation.json").read_text())]
    controls = [row for p in args.inputs for row in json.loads((p/"controls.json").read_text())]
    assert len(validations) == len(summaries)
    geometry_rows = geometry(args.inputs)
    csvout(args.output/"geometry_summary.csv",geometry_rows)
    dump(args.output/"verdict.json",{
        "native_time_vs_dense": "Includes preparation, field evaluation, and raster assembly",
        "end_to_end_vs_dense": "Includes the common contour extraction",
        "repetition_ratios": "Sample-index comparison. Route-block runs use separate timing blocks.",
        "median_wins": selected,
        "strictly_separated_samples": [r for r in selected if r["all_adaptive_samples_faster"]],
        "cases_resolutions": len({(r["case"],r["cells"]) for r in comparisons}),
        "validation": {
            "route_case_resolution_rows": len(validations),
            "control_rows": len(controls),
            "max_vertex_coordinate_difference": max(r["max_contour_coordinate_delta"] for r in validations),
            "smallest_detected_hole_area": min(r["smallest_hole_area"] for r in geometry_rows),
            "finite_grid_sign_mismatches": sum(r["sign_mismatches"] for r in validations),
            "false_pruned_corners": sum(r["false_pruned_corner_incidents"] for r in validations),
            "archived_policy_rows_checked": sum("e0_queries" in r for r in validations),
            "archived_policy_cell_mismatches": sum(r.get("e0_mask_mismatches",0) for r in validations),
            "device_enclosure_rows_cross_checked": sum(r.get("device_enclosure_rows_cross_checked",0) for r in validations),
        },
    })
    if args.tables_only:
        return
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,"pdf.fonttype":42})
    crossover(comparisons,args.output)
    costs(groups,levels,args.output)
    dump(args.output/"figures.json",{
        "inputs":[str(p) for p in args.inputs],"matplotlib":mpl.__version__,"dpi":300,
        "crossover":"Ratio of median end-to-end runtimes. The denominator uses the same compute backend.",
        "gpu_costs":"Mean budget over repeated runs at 2048 cells and observed new-query count at each depth.",
    })


if __name__ == "__main__":
    main()
