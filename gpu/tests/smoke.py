"""Standalone adaptive, archived enclosure and contour checks."""
import ctypes as C
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"adaptive"))
from run import Config, Native, OFFLOAD, ROUTES, U, cases, config_for, contour, controls, coordinates, validate


def replay_nodes(library, parts):
    lib = C.CDLL(str(library.resolve()))
    lib.e4_replay.argtypes = [C.POINTER(Config), U] + [C.c_void_p]*6
    lib.e4_replay.restype = None
    with np.load(ROOT/"tests/fixtures/e0_nodes.npz") as data:
        labels = sorted({key.split("__")[0] for key in data.files})
        total = 0
        for label in labels:
            def saved(name):
                return data[f"{label}__{name}"]
            ids = np.ascontiguousarray(saved("node_ids"),dtype=np.uint64)
            xyz = np.ascontiguousarray(saved("x"),dtype=np.float64)
            ok = np.ascontiguousarray(saved("ok"),dtype=np.uint8)
            cfg = config_for(parts[label],1024,4)
            output = [np.empty(len(ids),dtype=np.float64) for _ in range(3)]
            lib.e4_replay(C.byref(cfg),len(ids),*(arr.ctypes.data for arr in (ids,xyz,ok,*output)))
            for name, value in zip(("lower","upper","error"),output):
                assert np.array_equal(value,saved(name)), (label,name)
            total += len(ids)
    return total


def check(library):
    parts = {p.name:p for p in cases()}
    routes = ROUTES + OFFLOAD
    name = "strong_small_hole"
    n = 512
    part = parts[name]
    result_dir = ROOT/"results/adaptive/final_main"
    with Native(library,n) as backend:
        cfg = config_for(part,n,4)
        rows = validate(backend,part,cfg,routes,None)
        recorded = {row["route"]:row["queries"] for row in json.loads(
            (result_dir/"validation.json").read_text(encoding="utf-8")) if row["case"]==name and row["cells"]==n}
        assert {row["route"]:row["queries"] for row in rows} == recorded
        backend.evaluate(cfg,ROUTES[1])
        lines = contour(backend.raster,coordinates(cfg))
        with np.load(result_dir/"geometry"/f"{name}_{n}.npz") as saved:
            reference = np.split(saved["points"],saved["offsets"][1:-1])
        assert len(reference)==len(lines)
        for a,b in zip(lines,reference):
            assert a.shape == b.shape and np.max(np.abs(a-b)) <= 5e-10
    checks = controls(library,4,routes)
    n_points = replay_nodes(library,parts)
    print(f"{len(rows)} route checks, {len(checks)} control checks, {n_points} archived E0 enclosure rows")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
