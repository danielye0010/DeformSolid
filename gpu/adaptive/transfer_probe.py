"""Time the frozen dense CUDA evaluation in isolation from the adaptive routes."""
import argparse
import ctypes as C
import os
from pathlib import Path
import time

from run import DEFAULT_LIBRARY, Native, ROUTES, cases, config_for, contour, coordinates, dump


def places():
    omp = C.CDLL("libgomp.so.1")
    output = []
    for place in range(omp.omp_get_num_places()):
        ids = (C.c_int*omp.omp_get_place_num_procs(place))()
        omp.omp_get_place_proc_ids(place,ids)
        output.append(list(ids))
    return output


def probe(output, library, coupling):
    part = next(c for c in cases() if c.name == "strong_four_hole")
    samples = []
    for n in ((2048,) if coupling else (1024,2048,4096)):
        with Native(library,n) as native:
            cfg = config_for(part,n,12)
            axes = coordinates(cfg)
            conditions = ("gpu_only", "after_idle", "after_contour", "after_dense_cpu", "after_adaptive_cpu",
                          "after_adaptive_cuda") if coupling else ("gpu_only",)
            for before in conditions:
                for rep in range(-3,9):
                    if before == "after_idle":
                        time.sleep(.04)
                    if before == "after_contour":
                        contour(native.raster, axes)
                    if before in ("after_dense_cpu", "after_adaptive_cpu", "after_adaptive_cuda"):
                        route = dict(after_dense_cpu=ROUTES[0], after_adaptive_cpu=ROUTES[3],
                                     after_adaptive_cuda=ROUTES[5])[before]
                        native.evaluate(cfg,route)
                        contour(native.raster, axes)
                    _, (level,) = native.evaluate(cfg,ROUTES[1])
                    if rep >= 0:
                        samples.append(dict(cells=n,rep=rep,before=before,**level))
    dump(output, {"omp_binding":os.environ.get("OMP_PROC_BIND"),
                  "omp_wait_policy":os.environ.get("OMP_WAIT_POLICY"),
                  "main_affinity":sorted(os.sched_getaffinity(0)),
                  "omp_places":places(),"samples":samples})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--library",type=Path,default=DEFAULT_LIBRARY)
    parser.add_argument("--coupling",action="store_true")
    args = parser.parse_args()
    probe(args.output,args.library,args.coupling)
