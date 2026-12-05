# Qwen4 FP8 completion logprobs on B70

The previous FP8 reader returned HTTP 400 on the standard streaming challenge with `logprobs=true` and `top_logprobs=1`. The new path uses the same target logits and normalizer as the XPU Qwen27 backend. It stores the chosen token's prompt distribution before another stream binds its sequence. Shared decode reads the verification logits once per sub-batch that requests probabilities.

The live test uses four distinct prompts, greedy and seeded draws, one unlogged request and top lists of zero or five. Each stream returned the same chosen-token hash and text with logging on or off. All 72 logged rows per rank configuration matched their serial controls exactly, including their alternatives and logprobs. Resumed shared requests reused 27–30 prompt tokens. Four responses overlapped for 0.618 s on TP=2 and 0.584 s on TP=4. Both configurations produced the same four completion hashes.

Build the experimental FP8 reader and start the native server with the official FP8 checkpoint, four lanes and a positive prompt-cache budget. Run the check against each TP setting:

```sh
python3 docs/receipts/qwen4-b70-logprobs/check.py http://127.0.0.1:8080 qwen4-b70 /tmp/rows.json
```

[TP=2 results](rows-tp2.json) · [TP=4 results](rows-tp4.json)

The exact native source for these runs is `6ad021e9e26b69fcb48cde05662d3e43a639aeab`. The submitted binary built 57/57 steps. Local Linux `zig build -Dfixed-cpu test test-golden test-flashnext-xpu-host` completed 1,061/1,061 steps on the final source. One earlier full run had a localhost proxy timing-test failure. It passed on rerun.
