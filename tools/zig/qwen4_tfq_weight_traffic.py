"""Estimate native single-token weight reads from a pinned Qwen4 TFQ pack's headers."""
import argparse
import json
from pathlib import Path
import re
from struct import Struct

HEADER = Struct("<4I6Q")
TENSOR = Struct("<56s9If4Q")


def selected_dense(directory):
    groups = {"gdn": 0, "qsa_query": 0, "hypermix": 0, "vocabulary": 0}
    for shard in directory.glob("*.safetensors"):
        with shard.open("rb") as handle:
            tensors = json.loads(handle.read(int.from_bytes(handle.read(8), "little")))
        for name, tensor in tensors.items():
            group = None
            if name == "lm_head.weight":
                group = "vocabulary"
            elif name.startswith("model.language_model.layers."):
                if ".linear_attn." in name and name.endswith(("in_proj_qkv.weight", "in_proj_z.weight", "out_proj.weight")):
                    group = "gdn"
                elif name.endswith(".self_attn.q_proj.weight"):
                    group = "qsa_query"
                elif "_hyper_connection.input_mix_weight_" in name and name.endswith(".weight"):
                    group = "hypermix"
            if group:
                assert tensor["dtype"] == "BF16"
                start, end = tensor["data_offsets"]
                groups[group] += end - start
    assert all(groups.values())
    return groups


def experts(directory):
    routed = [0] * 256
    shared = 0
    for layer in range(40):
        with (directory / f"moe_L{layer:02d}.tffp6").open("rb") as handle:
            magic, version, count, _, offset, *_ = HEADER.unpack(handle.read(HEADER.size))
            assert (magic, version, count) == (int.from_bytes(b"TFP6", "little"), 6, 771)
            handle.seek(offset)
            names = set()
            for meta in TENSOR.iter_unpack(handle.read(TENSOR.size * count)):
                name = meta[0].split(b"\0")[0].decode()
                names.add(name)
                expert, role = name.split(".")
                assert role in ("gate", "up", "down") and meta[6] & 15 == 11
                rows, cols = meta[1:3]
                size = meta[12] * 4 + 2 * ((rows // 128) * (cols // 128) + rows + cols)
                if expert == "shared":
                    shared += size
                else:
                    assert re.fullmatch(r"e\d{3}", expert)
                    routed[int(expert[1:])] += size
            assert len(names) == count
    return routed, shared


def estimate(directory):
    dense = selected_dense(directory)
    routed, shared = experts(directory)
    result = {}
    for tp in (1, 2, 4):
        width = 256 // tp
        average_routed = [sum(routed[start:start+width]) * (8 / 256) for start in range(0, 256, width)]
        dense_rank = sum(dense.values()) - dense["vocabulary"] + dense["vocabulary"] / tp
        busiest = dense_rank + shared + max(average_routed)
        result[tp] = {"selected_dense_per_rank": dense_rank, "expected_routed_by_rank": average_routed,
                      "shared_per_rank": shared, "busiest_rank_bytes": busiest,
                      "busiest_ms_at_600GBs": busiest / 600e6}
    return {"checkpoint": (directory / "REVISION").read_text().strip(), "dense_bytes": dense, "tp": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({path.name: estimate(path) for path in args.packs}, indent=2))
