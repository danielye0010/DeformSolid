#!/usr/bin/env bash
set -euo pipefail
if [ "$#" != 2 ]; then
    echo "Usage: bash profile.sh PATH_TO_DEFORM_BENCH OUTPUT_DIRECTORY" >&2
    exit 2
fi
bench=$1
output=$2
mkdir -p "$output"

for solver in indexed specialized; do
    for workload in dense xyz; do
        label="$solver-$workload"
        if "${NCU:-ncu}" --csv --page raw --log-file "$output/$label-counters.csv" \
            --section SpeedOfLight --section LaunchStats --section Occupancy \
            --section WarpStateStats --section MemoryWorkloadAnalysis --section SourceCounters \
            --launch-skip 1 --launch-count 1 \
            "$bench" --profile "$solver" "$workload" 128 > "$output/$label-ncu.log" 2>&1; then
            echo "Nsight Compute completed $label"
        else
            echo "Nsight Compute failed for $label. See $output/$label-ncu.log" >&2
        fi
    done
done

capture() {
    local label=$1
    shift
    "${NSYS:-nsys}" profile --trace=cuda --sample=none --cpuctxsw=none --cuda-event-trace=false \
        --output="$output/$label" --force-overwrite=true "$bench" "$@" \
        2>&1 | tee "$output/$label-nsys.log"
    "${NSYS:-nsys}" stats --force-export=true \
        --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum \
        --format csv "$output/$label.nsys-rep" > "$output/$label-timeline.csv"
}
capture specialized-xyz --profile specialized xyz 128
capture pipeline --pipeline "$output/pipeline-profiled-wall.csv"
python3 "$(dirname "$0")/summarize_trace.py" "$output/pipeline.sqlite" "$output/pipeline-overlap.csv"
