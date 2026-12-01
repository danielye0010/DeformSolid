"""FP64 E0 scheduling on the frozen E1 and CUDA selected-grid evaluators."""

import argparse
import csv
import ctypes as C
from collections import namedtuple
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import time

import contourpy
import numpy as np
from contours import topology

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_LIBRARY = ROOT / "build/adaptive/libe4.so"
BOUNDS = json.loads((HERE / "e0_bounds.json").read_text(encoding="utf-8"))
LABELS = ("identity", "affine", "mild", "strong")
DISABLED = (1 << 64)-1
Case = namedtuple("Case", "name model radius window")
Route = namedtuple("Route", "name mode local")
ROUTES = (
    Route("dense_cpu", 0, False), Route("dense_cuda", 2, False),
    Route("adaptive_cpu_global", 1, False), Route("adaptive_cpu_local", 1, True),
    Route("adaptive_cuda_global", 3, False), Route("adaptive_cuda_local", 3, True),
)
OFFLOAD = (Route("device_enclosure_global", 4, False), Route("device_enclosure_local", 4, True))
U = C.c_ulonglong
I = C.c_int
D = C.c_double


class Config(C.Structure):
    _fields_ = [("cells", I), ("model", I), ("threads", I), ("local", I),
                ("radius", D), ("z", D), ("window", D*4), ("q", D), ("alpha", D),
                ("lipschitz", D), ("basis_norm", D), ("cell_q", D*64), ("failed_id", U)]


class Level(C.Structure):
    _fields_ = [(name, U) for name in ("tiles", "queries", "positive", "negative", "active", "unknown",
                                      "blocks", "h2d_bytes", "d2h_bytes")] + [
        (name, D) for name in ("solve_cpu", "h2d", "kernel", "d2h", "qualify_gpu",
                               "qualify_cpu", "request_wall", "scheduling")
    ]


class Result(C.Structure):
    _fields_ = [(name, U) for name in ("queries", "leaves", "unknown_leaves", "failures", "levels", "sm_count")
                ] + [("root_status", I)] + [(name, D) for name in ("prepare", "raster", "wall")]


def fields(record):
    return {name: getattr(record, name) for name, _ in record._fields_}


class Native:
    def __init__(self, library, n):
        self.lib = C.CDLL(str(library.resolve()))
        self.lib.e4_create.argtypes = [I, C.c_char_p, I]
        self.lib.e4_create.restype = C.c_void_p
        self.lib.e4_destroy.argtypes = [C.c_void_p]
        self.lib.e4_destroy.restype = None
        self.lib.e4_run.argtypes = [C.c_void_p, C.POINTER(Config), I, C.c_void_p, C.c_void_p,
                                   C.POINTER(Level), C.POINTER(Result), C.c_char_p, I]
        self.lib.e4_run.restype = I
        self.error = C.create_string_buffer(512)
        self.n = n
        self.ctx = self.lib.e4_create(n, self.error, len(self.error))
        if not self.ctx:
            raise RuntimeError(self.error.value.decode())
        self.raster = np.empty((n+1, n+1), dtype=np.float64)
        self.mask = np.empty((n, n), dtype=np.int8)
        self.levels = (Level*n.bit_length())()
        self.result = Result()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.lib.e4_destroy(self.ctx)
        self.ctx = None

    def evaluate(self, config, route, mask=False):
        config.local = route.local
        if self.lib.e4_run(self.ctx, C.byref(config), route.mode, self.raster.ctypes.data,
                           self.mask.ctypes.data if mask else None, self.levels,
                           C.byref(self.result), self.error, len(self.error)):
            raise RuntimeError(self.error.value.decode())
        summary = fields(self.result)
        return summary, [fields(level) for level in self.levels[:summary["levels"]]]


def config_for(case, n, threads, *, failed_id=DISABLED, lipschitz=None):
    bound = BOUNDS[case.model]
    return Config(n, case.model, threads, 0, case.radius, 0.52, (D*4)(*case.window),
                  bound["q"], bound["alpha"], bound["lipschitz"] if lipschitz is None else lipschitz,
                  bound["basis_norm"], (D*64)(*bound["cell_q"]), failed_id)


def coordinates(config):
    lx, ly, ux, uy = config.window
    return np.linspace(lx, ux, config.cells+1), np.linspace(ly, uy, config.cells+1)


def contour(values, axes):
    x, y = axes
    return contourpy.contour_generator(x=x, y=y, z=values, name="serial", corner_mask=False).lines(0)


def append_rows(file, keys, rows):
    writer = csv.DictWriter(file, fieldnames=keys)
    if not file.tell():
        writer.writeheader()
    writer.writerows(rows)
    file.flush()


def row_metrics(summary, levels):
    keys = ["solve_cpu", "h2d", "kernel", "d2h", "qualify_gpu", "qualify_cpu", "request_wall", "scheduling",
            "blocks", "h2d_bytes", "d2h_bytes"]
    row = dict(summary, **{name: sum(level[name] for level in levels) for name in keys})
    gpu = [level for level in levels if level["blocks"]]
    row["below_one_block_per_sm_levels"] = sum(l["blocks"] < summary["sm_count"] for l in gpu)
    row["queries_in_small_gpu_levels"] = sum(l["queries"] for l in gpu if l["blocks"] < summary["sm_count"])
    row["gpu_tail_lane_fraction"] = summary["queries"]/(128*row["blocks"]) if gpu else None
    row["gpu_query_rate_millions"] = summary["queries"] / (1000*row["kernel"]) if row["kernel"] else None
    return row


def frozen_audit(archive, case, n, route, mask, summary):
    if archive is None or route.mode not in (1, 3, 4):
        return {}
    variant = "local" if route.local else "global"
    directory = archive / case.name / f"{n}_{variant}"
    if not (directory / "finest.npz").exists():
        return {}
    with np.load(directory / "finest.npz") as archived:
        disagreement = int(np.count_nonzero(mask != archived["status"]))
    old = json.loads((directory / "summary.json").read_text())
    archive_queries = old["unique_evaluations"]
    if disagreement or summary["queries"] != archive_queries:
        raise AssertionError(f"Frozen E0 policy differs for {case.name}/{n}/{route.name}: "
                             f"{disagreement} cells, {summary['queries']} vs {archive_queries} queries")
    return {"e0_mask_mismatches": disagreement, "e0_queries": archive_queries}


def validate(native, case, config, routes, output, archive=None):
    n = config.cells
    axes = coordinates(config)
    native.evaluate(config, ROUTES[0])
    dense = native.raster.copy()
    baseline_lines = contour(dense, axes)
    baseline = topology(baseline_lines)
    assert baseline["components"] == 1 and baseline["holes"] == 4, (case.name, n, baseline)
    rows = []
    for route in routes:
        adaptive = route.mode not in (0, 2)
        summary, levels = native.evaluate(config, route, mask=adaptive)
        measured = native.raster
        assert summary["failures"] == summary["unknown_leaves"] == 0, (case, route, summary)
        signs = int(np.count_nonzero(np.signbit(dense) != np.signbit(measured)))
        lines = contour(measured, axes)
        assert len(lines) == len(baseline_lines)
        # ContourPy's fixed scan order is common to all four routes.
        assert all(a.shape == b.shape for a, b in zip(lines, baseline_lines))
        gap = max(float(np.abs(a-b).max()) for a, b in zip(lines, baseline_lines))
        observed = topology(lines)
        wrong_pruned = 0
        if adaptive:
            pruned_pos, pruned_neg = native.mask == 1, native.mask == -1
            for corners in (dense[:-1, :-1], dense[:-1, 1:], dense[1:, :-1], dense[1:, 1:]):
                wrong_pruned += int(np.count_nonzero((pruned_pos & (corners <= 0)) | (pruned_neg & (corners >= 0))))
            archival = frozen_audit(archive, case, n, route, native.mask, summary)
        else:
            archival = {}
            assert np.array_equal(dense, measured), (case, n, route)
        assert signs == wrong_pruned == 0 and gap <= 5e-10, (case, n, route, signs, wrong_pruned, gap)
        assert observed["components"] == 1 and observed["holes"] == 4
        rows.append(dict(case=case.name, cells=n, route=route.name, queries=summary["queries"],
                         sign_mismatches=signs, false_pruned_corner_incidents=wrong_pruned,
                         max_contour_coordinate_delta=gap,
                         device_enclosure_rows_cross_checked=summary["queries"] if route.mode == 4 else 0,
                         **observed, **archival))
    if output:
        np.savez_compressed(output / f"{case.name}_{n}.npz", points=np.concatenate(baseline_lines),
                            offsets=np.cumsum([0, *map(len, baseline_lines)]), window=list(case.window), z=config.z)
    return rows


def cases():
    for i, name in enumerate(LABELS):
        for label, radius in (("four", 1/64), ("small", 1/256)):
            end = 1.25 if i == 1 else 1.125
            yield Case(f"{name}_{label}_hole", i, radius, (-0.125, -0.125, end, end))


def controls(library, threads, routes):
    out = []
    with Native(library, 64) as native:
        centered = Case("identity", 0, 1/256, (1/16, 1/16, 15/16, 15/16))
        hidden = centered._replace(window=(.6, .25625, .65, .30625))
        for route in routes:
            if route.mode in (0, 2):
                continue
            cfg = config_for(centered, 64, threads, failed_id=32*65+32)
            s, _ = native.evaluate(cfg, route, mask=True)
            assert s["failures"] == 1 and s["unknown_leaves"] == 4 and np.isnan(native.raster[32, 32])
            out.append(dict(control="injected_failure", route=route.name, **s))
            cfg = config_for(hidden, 64, threads)
            s, _ = native.evaluate(cfg, route, mask=True)
            sec = topology(contour(native.raster, coordinates(cfg)))
            assert s["root_status"] == 2 and sec["holes"]+sec["components"] == 1
            out.append(dict(control="hidden_hole", route=route.name, **s, contours=1))
            cfg = config_for(centered, 64, threads)
            s, _ = native.evaluate(cfg, route, mask=True)
            assert s["root_status"] == 2 and native.raster[0, 0] == 0.
            out.append(dict(control="exact_zero", route=route.name, **s))
            cfg = config_for(centered, 64, threads, lipschitz=1e6)
            s, _ = native.evaluate(cfg, route, mask=True)
            assert s["queries"] == 65**2 and np.all(native.mask == 2)
            out.append(dict(control="loose_bound", route=route.name, **s))
    return out


def freeze():
    files = sorted(
        f for d in (HERE, ROOT/"native") for f in d.rglob("*")
        if f.is_file() and f.suffix in {".h", ".cpp", ".cu", ".inc", ".py", ".json", ".txt"}
    )
    return {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def run(args):
    selected = [c for c in cases() if not args.cases or c.name in args.cases]
    if args.cases and len(selected) != len(set(args.cases)):
        raise ValueError("Unknown case in --cases")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    data = output/"geometry"
    data.mkdir()
    routes = ROUTES + OFFLOAD if args.device else ROUTES
    snapshot = freeze()
    dump(output/"frozen_inputs.json", snapshot)
    dump(output/"protocol.json", dict(
        sizes=args.cells, cases=[c._asdict() for c in selected], routes=[r._asdict() for r in routes],
        repeats=args.repeats, warmups=args.warmups, threads=args.threads,
        order="randomized route blocks and fresh buffers" if args.isolated_routes else "shuffled routes per repeat",
        clean_timing=args.clean_timing,
        e0_archive=str(args.e0_archive) if args.e0_archive else None,
        seed=4104, platform=platform.platform(), python=platform.python_version(),
        numpy=np.__version__, contourpy=contourpy.__version__, library=str(args.library),
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        omp={key: os.environ.get(key) for key in ("OMP_PROC_BIND", "OMP_PLACES", "OMP_WAIT_POLICY")},
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(HERE.iterdir()) if p.suffix in (".h", ".cpp", ".cu", ".py")},
        scope="Native evaluation through common ContourPy zero polylines. Geometry grouping, disk and validation are untimed."
    ))
    validations = []
    rng = random.Random(4104)
    rows_to_write, levels_to_write = [], []
    with (output/"raw.csv").open("w", newline="") as raw, (output/"levels.csv").open("w", newline="") as level_file:
        for n in args.cells:
            shared = nullcontext(None) if args.isolated_routes else Native(args.library, n)
            with shared as native:
                for case in selected:
                    print(n, case.name, flush=True)
                    cfg = config_for(case, n, args.threads)
                    axes = coordinates(cfg)
                    if not args.clean_timing:
                        validation = Native(args.library, n) if args.isolated_routes else nullcontext(native)
                        with validation as check:
                            validations.extend(validate(check, case, cfg, routes, data, args.e0_archive))
                    reps = range(-args.warmups, args.repeats)
                    if args.isolated_routes:
                        order = list(routes)
                        rng.shuffle(order)
                        schedules = [[(rep, route) for rep in reps] for route in order]
                    else:
                        schedules = [[]]
                        for rep in reps:
                            order = list(routes)
                            rng.shuffle(order)
                            schedules[0].extend((rep, route) for route in order)
                    for schedule in schedules:
                        context = Native(args.library, n) if args.isolated_routes else nullcontext(native)
                        with context as timing:
                            for rep, route in schedule:
                                start = time.perf_counter()
                                summary, levels = timing.evaluate(cfg, route)
                                extract_start = time.perf_counter()
                                lines = contour(timing.raster, axes)
                                stop = time.perf_counter()
                                if rep < 0:
                                    continue
                                assert len(lines) == 5 and summary["failures"] == 0 and summary["unknown_leaves"] == 0
                                sample = dict(case=case.name, cells=n, route=route.name, rep=rep)
                                row = dict(sample, **row_metrics(summary,levels),
                                           extract_ms=(stop-extract_start)*1e3, end_to_end_ms=(stop-start)*1e3)
                                records = [dict(sample, depth=depth, **level) for depth, level in enumerate(levels)]
                                if args.clean_timing:
                                    rows_to_write.append(row)
                                    levels_to_write.extend(records)
                                else:
                                    append_rows(raw, list(row), [row])
                                    append_rows(level_file, list(records[0]), records)
                    if not args.clean_timing:
                        dump(output/"validation.json", validations)
        if args.clean_timing:
            append_rows(raw, list(rows_to_write[0]), rows_to_write)
            append_rows(level_file, list(levels_to_write[0]), levels_to_write)
    if args.clean_timing:
        for n in args.cells:
            with Native(args.library, n) as check:
                for case in selected:
                    print(n, case.name, "validation", flush=True)
                    validations.extend(validate(check, case, config_for(case, n, args.threads),
                                                routes, data, args.e0_archive))
            dump(output/"validation.json", validations)
    dump(output/"controls.json", controls(args.library, args.threads, routes))
    after = freeze()
    dump(output/"preservation.json", {"checked": len(snapshot), "all_match": snapshot == after})
    assert snapshot == after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--e0-archive", type=Path, help="Optional original E0 results directory for complete mask replay")
    parser.add_argument("--cells", type=int, nargs="+", default=[512,1024,2048])
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--device", action="store_true", help="Include the device-enclosure trial")
    parser.add_argument("--isolated-routes", action="store_true", help="Measure each route with fresh staging buffers")
    parser.add_argument("--clean-timing", action="store_true", help="Buffer logs and defer validation until after the timings")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
