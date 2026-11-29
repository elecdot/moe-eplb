"""Prepare the ten fixed batches from hash-verified, request-level decode routes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "inputs/routing/source.json"
CONFIG = ROOT / "configs/study-v1.json"


def prepare(cache, output, write_curl=None):
    source = json.loads(SOURCE.read_text())
    config = json.loads(CONFIG.read_text())["routes"]
    if config["revision"] != source["revision"]:
        raise ValueError("Protocol and source revisions disagree")
    requests = sorted(source["requests"], key=lambda r: r["id"])
    if len(requests) != 100 or len({r["sample"] for r in requests}) != 100:
        raise ValueError("Expected 100 distinct source samples")
    if write_curl:
        cache.mkdir(parents=True, exist_ok=True)
        base = f"https://huggingface.co/datasets/{source['dataset']}/resolve/{source['revision']}/"
        with write_curl.open("w") as stream:
            for item in requests:
                path = cache.resolve() / Path(item["path"]).name
                if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]:
                    continue
                stream.write(f'url = "{base}{item["path"]}"\noutput = "{path}"\n')
        return
    size = config["batch"]
    layers = config["layers"]
    order = np.random.default_rng(config["group_seed"]).permutation(len(requests))
    counts = np.zeros((len(order) // size, len(layers), config["steps"], config["E"]), dtype=np.uint8)
    for member, i in enumerate(order):
        item = requests[i]
        path = cache / Path(item["path"]).name
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Routing input checksum mismatch for {item['id']}")
        route = np.load(path, allow_pickle=False)
        if route.shape != (512, 43, 6) or route.dtype != np.uint8:
            raise ValueError(f"Invalid route array for {item['id']}")
        selected = route[:, layers, :].transpose(1, 0, 2)
        if (np.diff(np.sort(selected, axis=-1), axis=-1) == 0).any():
            raise ValueError(f"Repeated expert for one token/layer in {item['id']}")
        np.add.at(counts[member // size], (np.arange(len(layers))[:, None, None],
                  np.arange(config["steps"])[None, :, None], selected), 1)
    if not (counts.sum(axis=-1) == size * 6).all() or counts.max() > size:
        raise ValueError("Batched counts inconsistent with distinct top-6 assignments")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, counts=counts, order=order, layers=np.array(layers))
    print(f"Archived {len(order)} verified requests in {len(counts)} disjoint batches to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "artifacts/routing/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "inputs/routing/counts.npz")
    parser.add_argument("--write-curl", type=Path, help="Write a curl config to fetch missing or corrupt source files")
    args = parser.parse_args()
    prepare(args.cache, args.output, args.write_curl)

