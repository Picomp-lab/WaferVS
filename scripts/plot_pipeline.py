import argparse
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import matplotlib.pyplot as plt

Event = Tuple[int, str]
Segment = Tuple[int, int]


STAGE_PATTERNS: Dict[str, Dict[str, re.Pattern]] = {
    # Starts: "ivf_select start: ..."
    # Finish: "GLOBAL TOPK ready at root ..."
    "ivf_selector": {
        "start": re.compile(r"@(\d+)\s+ivf_select start"),
        "finish": re.compile(r"@(\d+)\s+GLOBAL TOPK ready at root"),
    },
    # Starts: "lut start"
    # Finish: "finish its lut"
    "lut": {
        "start": re.compile(r"@(\d+)\s+lut start"),
        "finish": re.compile(r"@(\d+).*finish its lut"),
    },
    # Starts: "pq_scan_start"
    # Finish: "PQ-Scan global TopK ready at root"
    "pq_scan": {
        "start": re.compile(r"@(\d+).*pq_scan_start"),
        "finish": re.compile(r"@(\d+).*PQ-Scan global TopK ready at root"),
    },
}


def parse_log(path: Path) -> Dict[str, List[Event]]:
    events: Dict[str, List[Event]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            for stage, patterns in STAGE_PATTERNS.items():
                for kind, pat in patterns.items():
                    m = pat.search(line)
                    if m:
                        ts = int(m.group(1))
                        events[stage].append((ts, kind))
    return events


def build_segments(events: Dict[str, List[Event]]) -> Dict[str, List[Segment]]:
    segments: Dict[str, List[Segment]] = defaultdict(list)
    # Stages where many worker starts map to a single global finish (e.g., per-query).
    batch_stages = {"ivf_selector", "pq_scan"}
    for stage, evts in events.items():
        sorted_evts = sorted(evts, key=lambda x: x[0])
        if stage in batch_stages:
            current_start = None
            for ts, kind in sorted_evts:
                if kind == "start" and current_start is None:
                    current_start = ts
                elif kind == "finish" and current_start is not None:
                    segments[stage].append((current_start, ts))
                    current_start = None
        else:
            starts: Deque[int] = deque()
            for ts, kind in sorted_evts:
                if kind == "start":
                    starts.append(ts)
                elif kind == "finish" and starts:
                    start_ts = starts.popleft()
                    segments[stage].append((start_ts, ts))
        # Unmatched starts are ignored; add handling if needed.
    return segments


def plot_pipeline(segments: Dict[str, List[Segment]], output: Path) -> None:
    stages = ["ivf_selector", "lut", "pq_scan"]
    colors = {"ivf_selector": "#1f77b4", "lut": "#2ca02c", "pq_scan": "#d62728"}
    fig, ax = plt.subplots(figsize=(10, 4))

    for idx, stage in enumerate(stages):
        segs = segments.get(stage, [])
        for start, end in segs:
            ax.hlines(idx, start, end, colors.get(stage, "gray"), linewidth=2,
                      label=stage if stage not in ax.get_legend_handles_labels()[1] else None)
        if not segs:
            ax.scatter([], [], color=colors.get(stage, "gray"), label=stage if stage not in ax.get_legend_handles_labels()[1] else None)

    ax.set_yticks(range(len(stages)))
    ax.set_yticklabels(stages)
    ax.set_xlabel("Timestamp")
    ax.set_title("Pipeline timeline")
    ax.legend(loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.4)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse sim.log and plot IVF/LUT/PQ pipeline timeline.")
    parser.add_argument("--log", default="sim.log", help="Path to sim.log.")
    parser.add_argument("--output", default="out/pipeline.png", help="Path to save the pipeline plot.")
    args = parser.parse_args()

    log_path = Path(args.log)
    if not log_path.exists():
        raise FileNotFoundError(f"Log file not found: {log_path}")

    events = parse_log(log_path)
    if not any(events.values()):
        raise RuntimeError("No matching events found in log; check the patterns or log content.")

    segments = build_segments(events)
    for stage, segs in segments.items():
        print(f"[{stage}] {len(segs)} segment(s):")
        for start, end in segs:
            print(f"  {start} -> {end} (duration {end - start})")

    plot_pipeline(segments, Path(args.output))
    print(f"Pipeline plot saved to {args.output}")


if __name__ == "__main__":
    main()
