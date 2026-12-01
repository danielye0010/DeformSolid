# DeformSolid

DeformSolid is a solid modeling course project for cutting and inspecting solids after nonlinear deformation. The demo starts with a four-hole component and compares cutting before deformation, cutting with a sphere fixed in space, and cutting with a tool that moves with the material.

[Interactive 3D demo](https://danielye.net/projects/deform-solid/)

![Original four-hole solid, nonlinear deformation, and spherical Boolean cut](https://danielye.net/projects/deform-solid/figures/workflow.png)

The application maps an analytic CSG solid through a piecewise trilinear (Q1) finite-element deformation. The boundary mesh follows element interfaces so it can represent changes in surface slope. Manifold computes the 3D differences. Damped Newton inversion evaluates the reference solid at deformed points and provides an independent check on the meshes and sections.

## GPU computing

The [standalone CUDA C++ project](gpu/) evaluates deformed solids in FP64. On an RTX 5070 Ti, 4.20 million dense field queries took 13.56 ms including transfers, compared with 88.32 ms on 12 CPU threads. The [technical report](gpu/docs/DeformSolid_GPU_Technical_Report.pdf) measures complete contour extraction separately: adaptive sampling is 1.79× faster than dense sampling on the CPU at 2048² cells, but on the GPU it only reaches parity with dense CUDA (45.21 vs. 46.17 ms).

[GPU results on the project website](https://danielye.net/projects/deform-solid/#gpu-computing)

## Results

| Test | Result |
| --- | --- |
| Boundary alignment, finest strong-deformation mesh | Maximum sampled surface error fell from 2.07 × 10⁻³ to 1.96 × 10⁻⁵, a 105× reduction with 3.75% more input triangles. |
| Cut first vs. cut with the transported tool | Same continuous target. The fine meshes differed by 6.56 × 10⁻⁵ in sampled surface distance. The transported-tool output had absolute volume error 7.89 × 10⁻⁷. |
| Section inspection | All 18 sections of the cut-order outputs kept four holes. In a separate small-hole case, coarse sampling found three holes and finer sampling recovered the fourth. |
| Independent Boolean classification | 12 meshes, 49,636 point–mesh comparisons. All 4,214 definite disagreements were within about 1.89 × 10⁻⁴ of the mesh surface. |
| Dense field queries, 2048² cells | Single-thread CPU medians were 0.8514 s in native C++ and 6.1203 s in Python (7.19× over five runs). |

[FE alignment data](results/exp09/fe_alignment_convergence.csv) · [CPU benchmark data](results/native/) · [Cross-section comparison](https://danielye.net/projects/deform-solid/figures/cut_order_sections.pdf)

## Run the geometry example

With Python 3.13 and an activated environment, run from the repository root:

```sh
python -m pip install -r requirements.txt
python -B examples/build_geometry.py --output output
```

Use a new output directory. The example saves OBJ and PLY meshes, ordered cross-sections, and a `results.json` summary (about 10 s on a laptop CPU). The web viewer opens the saved meshes for interactive inspection.

## Native CPU evaluator and tests

The double-precision C++ evaluator builds with CMake and any C++17 compiler:

```sh
python course_project/gpu/e1/build.py          # output: build/native/
python -m pytest                               # native-vs-Python parity tests
```

The tests are skipped until the library is built. Set `DEFORMSOLID_NATIVE_LIB` to use a library outside `build/native/`. The CUDA backend has its own [build instructions](gpu/README.md#build-and-run).

## Repository layout

- `examples/build_geometry.py` is the application entry point. It uses the mesh assembly helpers in `course_project/application_geometry.py`.
- `solid_modeling/` contains the solid, deformation, boundary meshing, and slicing code. `solid-query/` and selected modules under `experiments/` supply reused numerical routines and validation tools.
- `course_project/gpu/e1/` contains the double-precision C++ CPU evaluator and its [batch interface](course_project/gpu/e1/INTERFACE.md).
- `results/` contains archived FE-alignment and CPU measurements. The example regenerates the application meshes and sections. Re-running the full FE-alignment comparison also requires the original study configurations and saved meshes, which are not part of this release.
- `tests/` contains the native parity tests.

## License

[MIT](LICENSE) © 2026 Daniel Ye (Yifei Ye)
