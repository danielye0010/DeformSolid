"""Export an inspectable XY section from the dense CUDA query backend."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run import DEFAULT_LIBRARY, Native, OFFLOAD, ROUTES, cases, config_for, contour, coordinates, dump, topology


def main():
    parts = {part.name:part for part in cases()}
    routes = {route.name:route for route in ROUTES + OFFLOAD}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--library",type=Path,default=DEFAULT_LIBRARY)
    parser.add_argument("--case",choices=parts,default="strong_four_hole")
    parser.add_argument("--cells",type=int,default=512)
    parser.add_argument("--threads",type=int,default=6)
    parser.add_argument("--route",choices=routes,default="dense_cuda")
    args = parser.parse_args()
    cfg = config_for(parts[args.case],args.cells,args.threads)
    with Native(args.library,args.cells) as backend:
        summary, _ = backend.evaluate(cfg,routes[args.route])
        if summary["failures"] or summary["unknown_leaves"]:
            raise SystemExit("The section has unresolved queries.")
        lines = contour(backend.raster,coordinates(cfg))
    shape = topology(lines)
    if shape["components"] != 1 or shape["holes"] != 4:
        raise SystemExit("Increase resolution to resolve all four holes.")
    args.output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.output/"section.npz",points=np.concatenate(lines),
                        offsets=np.cumsum([0,*map(len,lines)]),z=cfg.z,window=list(cfg.window))
    dump(args.output/"section.json",dict(case=args.case,route=args.route,cells=args.cells,z=cfg.z,
                                        queries=summary["queries"],**shape))
    fig,ax = plt.subplots(figsize=(5,5),layout="constrained")
    for line in lines:
        ax.plot(*line.T,color="#0072A8",lw=1.6)
    ax.set(xlabel="x",ylabel="y",aspect="equal",title="Four-hole section at z = 0.52")
    fig.savefig(args.output/"section.svg")
    plt.close(fig)
    print(f"{args.route} · {summary['queries']:,} queries · {shape['holes']} closed holes")


if __name__ == "__main__":
    main()
