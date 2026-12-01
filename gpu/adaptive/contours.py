"""Standalone topology and metrics for the E0 section polylines."""

import numpy as np
from matplotlib.path import Path as PolygonPath


def signed_area(points):
    p = np.asarray(points)
    return float(np.sum(p[:-1, 0]*p[1:, 1]-p[1:, 0]*p[:-1, 1])/2)


def topology(lines):
    clean = []
    for points in lines:
        p = np.asarray(points, float)
        if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
            raise ValueError("Invalid contour coordinates")
        if len(p) < 4 or np.linalg.norm(p[-1]-p[0]) > 1e-8:
            raise ValueError("Open or degenerate contour")
        p = p.copy()
        p[-1] = p[0]
        p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-13]]
        if not np.array_equal(p[0], p[-1]):
            p = np.vstack([p, p[0]])
        if len(p) < 4 or abs(signed_area(p)) < 1e-16:
            raise ValueError("Zero-area contour")
        clean.append(p)
    clean.sort(key=lambda p: (-abs(signed_area(p)),float(p[:,0].min()),float(p[:,1].min())))
    depths, areas, lengths = [], [], []
    for i, p in enumerate(clean):
        parents = [j for j in range(i) if PolygonPath(clean[j]).contains_point(p[0])]
        depth = depths[parents[-1]]+1 if parents else 0
        if (signed_area(p) > 0) != (depth % 2 == 0):
            p = p[::-1].copy()
        first = np.lexsort((p[:-1,1],p[:-1,0]))[0]
        p = np.roll(p[:-1],-first,axis=0)
        p = np.vstack([p,p[0]])
        depths.append(depth)
        areas.append(signed_area(p))
        lengths.append(float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()))
    hole_areas = sorted(abs(area) for area, depth in zip(areas,depths) if depth % 2)
    return {"components":len(clean)-len(hole_areas), "holes":len(hole_areas),
            "area":float(sum(areas)), "perimeter":float(sum(lengths)), "hole_areas":hole_areas}
