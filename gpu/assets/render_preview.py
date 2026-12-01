"""Render the frozen strong-deformation mesh and archived 2048² section."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.path import Path as PolygonPath
from matplotlib.patches import PathPatch, FancyBboxPatch
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def unit(vector):
    return vector/np.linalg.norm(vector,axis=-1,keepdims=True)


def mesh_panel(ax):
    with np.load(HERE/"source/deformed.npz") as data:
        vertices, faces = data["vertices"], data["faces"]
    camera = unit(np.array([0.54,-0.94,1.46]))
    right = unit(np.cross([0,0,1],camera))
    up = np.cross(camera,right)
    xyz = vertices[faces]
    normals = unit(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]))
    visible = normals@camera > 1e-9
    xyz, normals = xyz[visible], normals[visible]
    order = np.argsort(xyz.mean(axis=1)@camera)
    screen = xyz[order]@np.stack([right,up],axis=1)
    light = unit(np.array([-0.46,-0.50,0.92]))
    brightness = .28 + .72*np.maximum(0,normals[order]@light)
    light_color = np.array([.28,.68,.88])
    shadow_color = np.array([.015,.10,.19])
    colors = shadow_color+brightness[:,None]*(light_color-shadow_color)
    ax.add_collection(PolyCollection(screen,facecolors=colors,edgecolors="none",antialiaseds=False))
    ax.autoscale_view()
    ax.margins(.035)
    ax.set_aspect("equal")
    ax.set_axis_off()


def area(line):
    return np.sum(line[:-1,0]*line[1:,1]-line[1:,0]*line[:-1,1])


def section_panel(ax):
    archive = ROOT/"results/adaptive/final_main/geometry/strong_four_hole_2048.npz"
    with np.load(archive) as data:
        lines = np.split(data["points"],data["offsets"][1:-1])
    lines.sort(key=lambda line: -abs(area(line)))
    paths = []
    for i,line in enumerate(lines):
        if (area(line) > 0) != (i == 0):
            line = line[::-1]
        codes = np.full(len(line),PolygonPath.LINETO,dtype=np.uint8)
        codes[0], codes[-1] = PolygonPath.MOVETO, PolygonPath.CLOSEPOLY
        paths.append(PolygonPath(line,codes))
    path = PolygonPath.make_compound_path(*paths)
    ax.add_patch(PathPatch(path,facecolor="#cde9f4",edgecolor="#0875a0",lw=1.5,joinstyle="round"))
    data = np.concatenate(lines)
    lo, hi = data.min(axis=0), data.max(axis=0)
    pad = .07
    ax.set(xlim=(lo[0]-pad,hi[0]+pad),ylim=(lo[1]-pad,hi[1]+pad),aspect="equal")
    ax.grid(color="#bfd5e3",alpha=.55,lw=.55)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#587488",labelsize=9,length=0)
    ax.set_xticks([.25,.5,.75,1])
    ax.set_yticks([.25,.5,.75,1])
    for spine in ax.spines.values():
        spine.set_color("#d0e0eb")


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans"})
    fig = plt.figure(figsize=(10,4.75),facecolor="#eff5f9")
    fig.text(.06,.875,"DeformSolid GPU",fontsize=31,fontweight="bold",color="#102e45")
    fig.text(.062,.810,"FP64 inverse mapping and geometric queries",fontsize=13,color="#44677a")
    for box in [(.055,.085,.53,.665),(.61,.085,.335,.665)]:
        fig.add_artist(FancyBboxPatch((box[0],box[1]),box[2],box[3],transform=fig.transFigure,
                       boxstyle="round,pad=0.008,rounding_size=0.018",
                       linewidth=.75,edgecolor="#d3e4ed",facecolor="white",zorder=-1))
    fig.text(.080,.685,"Strong Q1 deformation",fontsize=13,fontweight="bold",color="#163951")
    fig.text(.633,.685,"Section at z = 0.52",fontsize=13,fontweight="bold",color="#163951")
    mesh_panel(fig.add_axes((.083,.177,.48,.473)))
    section_panel(fig.add_axes((.648,.208,.259,.425)))
    fig.text(.080,.122,"Archived four-hole solid",fontsize=10,color="#44677a")
    fig.text(.633,.122,"2048² cells · CPU/CUDA contour agreement",fontsize=9.4,color="#44677a")
    fig.savefig(HERE/"deformsolid-gpu-preview.png",dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
