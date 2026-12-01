# DeformSolid GPU

DeformSolid GPU evaluates an analytic solid after a piecewise-trilinear deformation. Given a world-space point, the CUDA backend finds its reference-space coordinates in FP64 and evaluates the signed field of a four-hole solid. The section demo uses dense CUDA by default.

![Archived strong-deformation mesh beside the 2048-cell XY section that matched between CPU and CUDA](assets/deformsolid-gpu-preview.png)

- **Numerical consistency.** CUDA matched the native C++ field values, inverse coordinates, residuals, and classifications on six validated grids totaling 11,024,390 points.
- **Hardware-aware execution.** Compact structure-of-arrays output, a specialized Newton solve, and asynchronous transfers improve different parts of the workload. At 4.20 million dense queries, the compact CUDA backend took 13.56 ms including transfers, 6.51× faster than the 12-thread C++ baseline.
- **Dense versus adaptive.** The adaptive experiment reports complete sampled contours. At 2048² cells, local refinement used 25.4× fewer queries for the strongly deformed standard-hole part, while host-scheduled adaptive CUDA took 62.04 ms versus 46.17 ms for dense CUDA. Device-side enclosures brought the adaptive route to 45.21 ms, on par with dense CUDA. On the CPU, the same refinement was 1.79× faster than dense sampling.

[Technical report](docs/DeformSolid_GPU_Technical_Report.pdf) · [Benchmarks and data](docs/BENCHMARKS.md) · [Throughput](docs/figures/throughput.pdf) · [Adaptive crossover](docs/figures/crossover.pdf)

## Build and run

The release includes the C++ reference and all data needed by the tests. The tested build uses WSL2 Ubuntu 24.04, GCC 13.3, CMake 3.28, CUDA 12.8.1, OpenMP and an RTX 5070 Ti. Set `CMAKE_CUDA_ARCHITECTURES` to your GPU's architecture. The default `120` targets the tested card.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
python -B adaptive/demo.py runs/section
~~~

Set `CUDACXX` to the path to `nvcc` if the toolkit is outside `PATH`. Configure with `-DDEFORMSOLID_ADAPTIVE=OFF` for the native backend and its tests alone. The full suite runs CUDA parity, adaptive contour and failure controls, and a replay of archived E0 enclosure samples. Geometry and plotting dependencies are required for the adaptive CTest. The demo exports `section.svg`, `section.npz`, and `section.json`.

## Source layout

| Path | Contents |
|---|---|
| `native/` | CUDA batch library, frozen C++ reference, parity and query benchmark executable |
| `adaptive/` | Host-scheduled refinement, FP64 enclosure kernel, contour demo and benchmark runner |
| `tests/` | Standalone adaptive parity and archived interval fixtures |
| `results/` | Raw timings, summaries, validation, contours and source provenance |
| `docs/` · `assets/` | Report, vector figures and a reproducible project preview |

The C++ interface is in [deform_cuda.h](native/deform_cuda.h). Link `deform_cuda`, validate the host descriptors, and pass caller-owned device buffers to `deform::launch` on a CUDA stream. The supported query types are XYZ points, selected plane-grid IDs and dense plane grids. Compact output contains the field, status and guarded sign. Full output also returns inverse coordinates and residuals. The adaptive path applies its separate interval enclosures before pruning.

The validated scope is four fixed deformation maps, the analytic four-hole part and sampled XY sections for the adaptive workflow. High-resolution dense download times varied on the measured WSL2 host. See the report for the measured regimes and their effect on the crossover.
