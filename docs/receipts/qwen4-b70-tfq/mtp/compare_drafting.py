"""Run matched greedy ABBA arms against an MTP-enabled native server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
import bench_concurrent as bench


def compare(base, model, output):
    rows = []
    for item in bench.PROMPTS:
        for slots in (1, 4):
            hashes = set()
            for draft in (False, True, True, False):
                gate = threading.Barrier(slots)
                with ThreadPoolExecutor(slots) as pool:
                    tasks = [
                        pool.submit(bench.stream, base, model, item, 256, 0, None, draft, gate)
                        for _ in range(slots)
                    ]
                    runs = [task.result() for task in tasks]
                agg = bench.aggregates(runs)
                fields = ("token_sha256", "tokens", "ttft_s", "decode_tps", "speculative",
                          "complete", "cached_tokens", "error")
                rows.append({
                    "prompt": item["name"], "slots": slots, "draft": draft,
                    "aggregate_tps": agg["aggregate_tps"], "steady_tps": agg.get("steady_tps"),
                    "steady_overlap_s": agg.get("steady_overlap_s"),
                    "requests": [{k: run.get(k) for k in fields} for run in runs],
                })
                output.write_text(json.dumps(rows, indent=2) + "\n")
                if slots > 1 and not (agg.get("steady_overlap_s") or 0) > 0:
                    raise ValueError("four requests did not overlap")
                for run in runs:
                    if not run["complete"] or run.get("error") or run["tokens"] != 256:
                        raise ValueError("incomplete benchmark request")
                    hashes.add(run["token_sha256"])
                    drafted = bench.draft_count(run, "drafted")
                    accepted = bench.draft_count(run, "accepted")
                    if drafted is None or accepted is None or (draft and accepted == 0) or (not draft and drafted):
                        raise ValueError("request did not take its expected decode arm")
            if len(hashes) != 1:
                raise ValueError("greedy token mismatch across arms or slots")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("model")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    compare(args.base, args.model, args.output)
