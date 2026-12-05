import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Barrier
import time
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("binary", type=Path)
parser.add_argument("pack", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--drafter", type=Path)
parser.add_argument("--tp", type=int, default=1)
options = parser.parse_args()

sys.path.insert(0, str(Path.cwd() / "tools"))
import bench_concurrent as bench

def prompt(n, variant):
    return {
        "name": f"synthetic-{n}-{variant}",
        "kind": "completion",
        "prompt": [(j * 7919 + n * 17 + 13 + 97 * variant) % 200000 for j in range(n)],
    }

def safe(run):
    assert run["complete"] and run["tokens"] == 96 and run["token_sha256"], run.get("error")
    return {key: run.get(key) for key in (
        "prompt_tokens", "cached_tokens", "tokens", "ttft_s", "decode_tps",
        "token_sha256", "speculative", "itl_p50_ms", "itl_p95_ms",
    )}

def wait_ready(process, url):
    for _ in range(280):
        if process.poll() is not None:
            raise RuntimeError(f"server exited {process.returncode}")
        try:
            with urllib.request.urlopen(url + "/v1/models", timeout=0.8) as response:
                response.read()
                return
        except OSError:
            time.sleep(0.25)
    raise TimeoutError("server startup")

def compare(url):
    short_prompts = [prompt(512, i) for i in range(4)]
    cold = [bench.stream(url, "b70-verify", p, 96, 0, 1234, False)
            for p in short_prompts]
    assert all(bench.draft_count(row, "drafted") in (None, 0) for row in cold)
    assert all(row["cached_tokens"] == 0 for row in cold)
    shared = []
    for _ in range(2):
        started_ns = time.monotonic_ns()
        gate = Barrier(4)
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks = [
                pool.submit(bench.stream, url, "b70-verify", p, 96, 0, 1234, True, gate)
                for p in short_prompts
            ]
            runs = [task.result() for task in tasks]
        finished_ns = time.monotonic_ns()
        metrics = bench.aggregates(runs)
        assert metrics["timing_valid"] and metrics["steady_overlap_s"] > 0
        assert all(row["cached_tokens"] == 511 for row in runs)
        assert any((bench.draft_count(row, "accepted") or 0) > 0 for row in runs)
        assert [row["token_sha256"] for row in runs] == [row["token_sha256"] for row in cold]
        shared.append({"start_ns": started_ns, "end_ns": finished_ns,
                       "metrics": metrics, "runs": [safe(row) for row in runs]})
    return {"cold_serial": [safe(row) for row in cold], "warm_shared": shared}

with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
url = f"http://127.0.0.1:{port}"
env = dict(os.environ, XPU_MTP="0" if options.drafter else "1", XPU_MTP_DEPTH="2",
           XPU_FLASHNEXT_WARM="0", XPU_CHUNK="64", XPU_CHUNK_SOLO="256")
env.pop("XPU_TP", None)
args = [options.binary, "serve", options.pack, "--name", "b70-verify", "--tp", str(options.tp),
        "--context", "2304", "--parallel", "4", "--prompt-cache-gib", "3",
        "--host", "127.0.0.1", "--port", str(port)]
if options.drafter:
    args.extend(("--drafter", options.drafter))
with options.output.with_suffix(".log").open("w") as log:
    server = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_ready(server, url)
        report = compare(url)
        options.output.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        server.terminate()
        try:
            server.wait(timeout=25)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
