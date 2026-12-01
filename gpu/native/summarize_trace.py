"""Extract compute/download overlap for each staged batch from the Nsight export."""

import argparse
import csv
from pathlib import Path
import sqlite3


def duration(ranges):
    """Size of the union of time intervals."""
    total = 0
    stop = 0
    for start, end in sorted(ranges):
        total += max(0, end - max(stop, start))
        stop = max(stop, end)
    return total


def rows(db):
    streams = [row[0] for row in db.execute(
        "SELECT streamId FROM CUPTI_ACTIVITY_KIND_KERNEL GROUP BY streamId ORDER BY min(start)"
    )]
    assert len(streams) == 15
    for width in (1, 2, 4, 8):
        group, streams = streams[:width], streams[width:]
        kernels = [db.execute(
            "SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE streamId=? ORDER BY start",
            (stream,),
        ).fetchall() for stream in group]
        copies = [db.execute(
            "SELECT start, end, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE streamId=? AND copyKind=2 ORDER BY start",
            (stream,),
        ).fetchall() for stream in group]
        assert all(len(events) == 12 for events in kernels)
        assert all(len(events) == 36 for events in copies)
        for rep in range(3, 12):
            compute = [events[rep] for events in kernels]
            downloads = [event for events in copies for event in events[3*rep:3*(rep+1)]]
            assert sum(event[2] for event in downloads) == 4_198_401 * 116
            transfers = [(start, end) for start, end, _ in downloads]
            busy = compute + transfers
            overlap = duration(compute) + duration(transfers) - duration(busy)
            span = max(end for _, end in busy) - min(start for start, _ in busy)
            yield width, rep - 3, span / 1e6, duration(compute) / 1e6, duration(transfers) / 1e6, overlap / 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as db:
        data = list(rows(db))
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["streams", "rep", "device_span_ms", "compute_union_ms",
                         "download_union_ms", "compute_download_overlap_ms"])
        writer.writerows(data)


if __name__ == "__main__":
    main()
