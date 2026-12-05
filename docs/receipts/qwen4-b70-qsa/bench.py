"""Measure cold Qwen4 prefill on a running server with its prefix cache disabled."""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import bench_concurrent as bench


def prompt_at(length, stream=0):
    ids = [(j * 7919 + length * 17 + 13 + 37 * stream) % 200000 for j in range(length)]
    return {"kind": "completion", "name": f"distinct-{stream}", "prompt": ids}


def check(reply, length, count):
    if (
        not reply["complete"] or reply["cached_tokens"] != 0
        or reply["prompt_tokens"] != length or reply["tokens"] != count
    ):
        raise RuntimeError(f"Incomplete or cached cold run at {length}: {reply['error']}")
    return reply


def measure(url, model, length, count):
    reply = bench.stream(url, model, prompt_at(length), count, 0, 1234)
    return check(reply, length, count)


def shared(url, model, reps, reference):
    length = 16384
    prompts = [prompt_at(length, i) for i in range(4)]
    hashes = {row["prompt"]: row["token_sha256"] for row in reference}
    for prompt in prompts:
        row = check(bench.stream(url, model, prompt, 64, 0, 1234, draft=False), length, 64)
        if row["token_sha256"] != hashes[prompt["name"]]:
            raise ValueError(f"Plain output differs for {prompt['name']}")
    for rep in range(reps):
        order = rep % len(prompts)
        batch = [(p, 1234) for p in prompts[order:] + prompts[:order]]
        replies = bench.together(url, model, batch, 64, 0)
        if len(replies) != 4 or {r["prompt"] for r in replies} != hashes.keys():
            raise ValueError("Missing or unexpected streams in the shared batch")
        for row in replies:
            check(row, length, 64)
            if row["token_sha256"] != hashes[row["prompt"]]:
                raise ValueError(f"Shared output differs for {row['prompt']}")
        last_first = max(r["first"] for r in replies) - min(r["sent"] for r in replies)
        print(f"Group {rep + 1} received all four first tokens by {last_first:.3f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--model", default="qwen4-b70")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--shared", action="store_true", help="measure four distinct cold 16K prompts together")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    samples = json.loads(Path(__file__).with_name("samples.json").read_text())
    if args.shared:
        shared(args.url, args.model, args.reps, samples["cold_shared_16k"]["parent"]["plain"])
        return
    reference = samples["plain_output_sha256"]
    measure(args.url, args.model, 512, 16)
    seconds = {int(length): [] for length in reference}
    for _ in range(args.reps):
        for length, times in seconds.items():
            row = measure(args.url, args.model, length, 256)
            if row["token_sha256"] != reference[str(length)]:
                raise ValueError(f"Output differs from the reference at {length}")
            times.append(row["ttft_s"])
    for length, times in seconds.items():
        median = statistics.median(times)
        print(f"{length:>6} tokens  {median:.3f} s  {length/median:.0f} prompt tok/s  {times}")


if __name__ == "__main__":
    main()
