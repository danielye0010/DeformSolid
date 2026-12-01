# Benchmarks

The archived data was measured on an RTX 5070 Ti with driver 621.14 and CUDA 12.8.1 under WSL2 Ubuntu 24.04. WSL exposed six physical cores and 12 hardware threads on the Ryzen 7 9800X3D. The tables compare the measured 12-thread runs unless specified otherwise. [Device record](../results/query/device.txt)

## Query backend

The native benchmark starts with resident model parameters and allocated buffers. CUDA events measure upload, query kernel and download. Host wall time includes submission and synchronization. Dense grids generate coordinates on-device. Scattered XYZ sends its input. Each group has three warmups and seven measured repetitions. Layout and block-size tuning and the stream-overlap trial have their own raw sample files. Query timings end at the result buffer.

~~~bash
mkdir -p runs/query
lscpu -e=CPU,CORE
taskset -c 0,2,4,6,8,10 build/native/deform_bench --bench runs/query/benchmark_raw_6c.csv 6
taskset -c 0-11 build/native/deform_bench --bench runs/query/benchmark_raw_12t.csv 12
build/native/deform_bench --tune runs/query/tuning.csv > runs/query/warp_with_device.csv
build/native/deform_bench --pipeline runs/query/pipeline.csv
python -B native/plot_results.py runs/query
build/native/deform_bench --validate
~~~

Choose CPU IDs for your topology. `--validate` covers all six strong-deformation grids. The optional [profile driver](../native/profile.sh) uses Nsight Systems for traces and attempts Nsight Compute counters. Hardware counters were unavailable during the archived study. The retained overlap CSV was derived from the successful Systems trace.

[Query raw samples](../results/query/) · [Timing summary](../results/query/benchmark_summary.csv) · [Saved-reference validation](../results/query/saved_reference.json)

## Complete contour workflow

The final adaptive protocol randomizes route-block order and uses fresh buffers for each route. Two warmups precede seven measured repetitions. Each measurement includes preparation, field and interval work as applicable, host scheduling, transfers, raster assembly, and common ContourPy zero-line extraction. It ends at the traced polylines. Geometry grouping, validation and output writes run outside timing.

~~~bash
export OMP_PROC_BIND=spread OMP_PLACES=threads OMP_WAIT_POLICY=PASSIVE
taskset -c 0-11 python -B adaptive/run.py runs/contour_main --device --isolated-routes --clean-timing
taskset -c 0-11 python -B adaptive/run.py runs/contour_high --device --isolated-routes --clean-timing \
    --cells 4096 --cases identity_four_hole mild_four_hole strong_four_hole strong_small_hole
python -B adaptive/analyze.py runs/contour_summary runs/contour_main runs/contour_high
~~~

The runner validates every route against dense CPU at the same resolution. Supply `--e0-archive /path/to/run_20261021_complete` to also compare the original E0 pruning masks where available. The standalone smoke test verifies stored query counts and contour vertices and replays 2,560 archived E0 interval samples.

[Final main runs](../results/adaptive/final_main/) · [High-resolution runs](../results/adaptive/final_high/) · [Timing comparisons](../results/adaptive/summary/comparisons.csv) · [Validation summary](../results/adaptive/summary/verdict.json)

## High-resolution transfer check

The retained datasets include both the interleaved runs and the targeted clean timing runs. Recreate the targeted run with `--isolated-routes --clean-timing` and `--cells 2048 4096 --cases strong_four_hole strong_small_hole mild_four_hole`. For the isolated dense-transfer probe, run `python -B adaptive/transfer_probe.py runs/transfer.json`. Append `--coupling` to check the effect of preceding individual operations. Treat CUDA event intervals as measured phase timings on this host and preserve the protocol with any new comparison.

[Interleaved raw samples](../results/adaptive/interleaved/raw.csv) · [Targeted comparisons](../results/adaptive/targeted/comparisons.csv) · [Isolated transfer probe](../results/adaptive/transfer_bound.json)

## Rebuild archived figures

~~~bash
mkdir -p runs/archived_query
cp results/query/benchmark_raw_*.csv results/query/tuning.csv results/query/pipeline.csv runs/archived_query/
python -B native/plot_results.py runs/archived_query
python -B adaptive/analyze.py runs/archived_contour results/adaptive/final_main results/adaptive/final_high
python -B assets/render_preview.py
~~~

The archived figures and report use the recorded data. The project preview renders the existing 3D mesh beside an archived section. [Source provenance](../results/provenance.json)

Rebuild the report with a LaTeX installation from the docs directory.

~~~bash
pdflatex -halt-on-error -jobname=DeformSolid_GPU_Technical_Report technical_report.tex
~~~
