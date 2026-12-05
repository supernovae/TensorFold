"""Record greedy token IDs emitted by the diagnostic Qwen4 Vulkan engine."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen


def run_prompt(base, model, case):
    options = {"model": model, "temperature": 0, "max_tokens": len(case["output_ids"])}
    endpoint = "completions"
    if case["kind"] == "chat":
        endpoint = "chat/completions"
        options.update(messages=[{"role": "user", "content": case["prompt"]}],
                       chat_template_kwargs={"enable_thinking": False})
    else:
        options["prompt"] = case["prompt"]
    request = Request(f"{base.rstrip('/')}/v1/{endpoint}", data=json.dumps(options).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=600) as response:
        if not json.load(response).get("choices"):
            raise ValueError(f"empty response for {case['name']}")


def captured(cases, log):
    inputs = list(re.finditer(r"^reference_inputs\s*\{([^}]*)\}$", log, re.M))
    if len(inputs) != len(cases):
        raise ValueError(f"expected {len(cases)} prompts, recorded {len(inputs)}")
    for index, (case, marker) in enumerate(zip(cases, inputs)):
        input_ids = [int(piece.strip()) for piece in marker[1].split(",")]
        digest = hashlib.sha256(",".join(map(str, input_ids)).encode("ascii")).hexdigest()
        if digest != case["input_sha256"] or len(input_ids) != case["input_tokens"]:
            raise ValueError(f"input token mismatch for {case['name']}")
        end = inputs[index + 1].start() if index + 1 < len(inputs) else len(log)
        output = [int(piece) for piece in re.findall(r"^reference_token (\d+)$", log[marker.end():end], re.M)]
        if len(output) != len(case["output_ids"]):
            raise ValueError(f"generation length mismatch for {case['name']}")
        case["output_ids"] = output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True, help="original Ultra fixture specifying the six inputs")
    parser.add_argument("--log", type=Path, required=True, help="diagnostic Vulkan server stderr")
    parser.add_argument("--base", help="issue the fixture prompts to a running server before reading its log")
    parser.add_argument("--model", help="model alias for use with --base")
    parser.add_argument("--checkpoint", required=True, help="publisher/model@immutable-revision")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.base) != bool(args.model):
        parser.error("--base and --model must be supplied together")
    if not re.fullmatch(r"[^@\s]+/[^@\s]+@[a-f0-9]{40}", args.checkpoint):
        parser.error("checkpoint must identify a repository and a 40-character revision")
    fixture = json.loads(args.fixture.read_text())
    with args.log.open("rb") as log:
        if args.base:
            log.seek(0, 2)
            for case in fixture["cases"]:
                run_prompt(args.base, args.model, case)
        captured(fixture["cases"], log.read().decode())
    fixture["checkpoint"] = args.checkpoint
    fixture["reference"].update(
        backend="TensorFold Vulkan with the additional published TFQ rate constants; independent CPU projection gate",
        revision="f39284611b1caa954f9347232f998732ba648241",
        release_base="2a55485618e29affeeaf411d9f32f88f303d31fd",
    )
    args.output.write_text(json.dumps(fixture, indent=2) + "\n")


if __name__ == "__main__":
    main()
