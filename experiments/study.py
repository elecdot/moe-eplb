"""Run the frozen placement study and archive inputs, decisions and forward scores."""
import argparse
import contextlib
import gzip
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import torch

from experiments.core import ROOT, decide, evaluate, generate, load_policies, replay


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


@contextlib.contextmanager
def archive(path):
    with path.open("xb") as data:
        with gzip.GzipFile(filename="", fileobj=data, mode="wb", compresslevel=5, mtime=0) as packed:
            def append(record):
                payload = json.dumps(record, separators=(",", ":"), allow_nan=False)
                packed.write(payload.encode() + b"\n")
            yield append


def read_records(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def forward(modules, append, timing, scenario, unit, x, H, R, G, P, strategies, **metadata):
    row = dict(scenario=scenario, unit=int(unit), H=H, R=R, G=G, P=P,
               E=x.shape[1], **metadata)
    times = dict(row, seconds={})
    row.update(trace=x.tolist(), policies={})
    for strategy in strategies:
        result = replay(modules, strategy, x, H, R, G, P)
        policy = {"updates": [], "loads": [], "B": []}
        times["seconds"][strategy] = []
        for u in result["updates"]:
            policy["updates"].append([u["t"], u["history_start"], u["apply_end_exclusive"],
                                      u["C"], u["plan"]["phy2log"][0]])
            times["seconds"][strategy].append(u["decision_seconds_including_adapter"])
        for step in result["steps"]:
            policy["loads"].append(step["loads"])
            policy["B"].append(step["B"])
        row["policies"][strategy] = policy
    append(row)
    timing(times)


def synthetic(out, modules, c, ext, timing):
    with archive(out / "core.jsonl.gz") as core, archive(out / "sensitivity.jsonl.gz") as sensitivity:
        for scenario in c["scenarios"]:
            for seed in c["formal_seeds"]:
                base, _ = generate(c, scenario, seed)
                args = dict(modules=modules, timing=timing, scenario=scenario, unit=seed,
                            R=c["R"], G=c["G"], strategies=c["strategies"])
                forward(append=core, x=base, H=c["H"], P=c["P"], suite="core", **args)
                if scenario not in ext["budget_scenarios"]:
                    continue
                for P in ext["additional_budgets"]:
                    forward(append=sensitivity, x=base, H=c["H"], P=P, suite="budget", **args)
                extra = max(ext["additional_histories"]) - c["H"]
                prefix, _ = generate(dict(c, H=extra, evaluation_steps=0), "fixed",
                                     seed + ext["prefix_seed_offset"])
                extended = torch.cat([prefix, base])
                for H in ext["additional_histories"]:
                    x = extended[-(H + c["evaluation_steps"]):]
                    forward(append=sensitivity, x=x, H=H, P=c["P"], suite="history", **args)
            print(f"Completed {scenario} core and applicable sensitivity runs", flush=True)


def compare_futures(modules, append, history, futures, G, P, **metadata):
    row = dict(**metadata, G=G, P=P, history=history.tolist(),
               futures={k:v.tolist() for k,v in futures.items()}, policies={})
    for s in ("S2", "S3"):
        plan = decide(modules, s, history, G, P)
        scored = {}
        for name, future in futures.items():
            loads, imbalance = evaluate(future, plan)
            scored[name] = dict(loads=loads.tolist(), B=imbalance.tolist())
        row["policies"][s] = dict(slots=plan.phy2log[0].tolist(), scored=scored)
    append(row)


def partition_block(groups, order, high, low):
    E = sum(map(len, groups))
    block = torch.full((len(order), E), low, dtype=torch.int64)
    for t, group in enumerate(order):
        block[t, groups[group]] = high
    return block


def mechanisms(out, modules, config):
    matchings = [[[0,1],[2,3]], [[0,2],[1,3]], [[0,3],[1,2]]]
    block = lambda groups, order: partition_block(groups, order, config["exact_high"], config["exact_low"])
    with archive(out / "pairing.jsonl.gz") as append:
        for index, match in enumerate(matchings):
            past = block(match, [0, 1] * (config["exact_history"] // 2))
            futures = {str(j):block(m, [1, 0] * (config["exact_future"] // 2))
                       for j, m in enumerate(matchings)}
            compare_futures(modules, append, past, futures, 2, 4, suite="exact",
                            unit=index, past_partition=match, future_partitions=matchings)
        E, width = config["E"], config["group_size"]
        n = E // width
        first, last = config["seeds"]
        for seed in range(first, last + 1):
            rng = np.random.default_rng(seed)
            old, new = [rng.permutation(E).reshape(n, width).tolist() for _ in range(2)]
            def draw(groups, blocks):
                order = np.concatenate([rng.permutation(n) for _ in range(blocks)])
                return partition_block(groups, order, config["high"], config["low"])
            past = draw(old, config["H"] // n)
            futures = {"retained":draw(old, config["R"] // n), "redrawn":draw(new, config["R"] // n)}
            for P in config["budgets"]:
                compare_futures(modules, append, past, futures, config["G"], P, suite="groups",
                                unit=seed, past_partition=old, redrawn_partition=new)


def routing(out, modules, c, strategies, timing):
    with np.load(ROOT / "inputs/routing/counts.npz", allow_pickle=False) as archive_input:
        counts = archive_input["counts"]
        if archive_input["layers"].tolist() != c["layers"]:
            raise ValueError("Unexpected recorded layers")
    if counts.shape != (10, 3, c["steps"], c["E"]) or not (counts.sum(-1) == c["batch"] * 6).all():
        raise ValueError("Unexpected recorded counts")
    with archive(out / "routes.jsonl.gz") as append:
        for size in (c["batch"], c["paired_batch_size"]):
            factor = size // c["batch"]
            groups = counts.reshape(-1, factor, *counts.shape[1:]).sum(axis=1, dtype=np.int64)
            for group, data in enumerate(groups):
                for i, layer in enumerate(c["layers"]):
                    if factor > 1 and layer != c["paired_batch_layer"]:
                        continue
                    x = torch.from_numpy(data[i])
                    forward(modules, append, timing, "decode", group, x, c["H"], c["R"],
                            c["G"], c["P"], strategies, suite="routes", batch=size, layer=layer)
            print(f"Completed recorded routing, batch {size}", flush=True)


def microbench(modules, c):
    trace, _ = generate(c, "fixed", c["formal_seeds"][0])
    h = trace[:c["H"]].float()
    G, P = c["G"], c["P"]
    aggregate = h.mean(0, keepdim=True)
    repeated = aggregate.repeat(len(h), 1).unsqueeze(1)
    full = h.unsqueeze(1)
    d = modules["deepinfer"].rebalance_experts_global
    calls = {"S1":lambda:modules["eplb"].rebalance_experts(aggregate, P, 1, 1, G),
             "S2":lambda:d(full, P, P // G), "S3":lambda:d(repeated, P, P // G)}
    samples = {}
    for s, raw_call in calls.items():
        samples[s] = {}
        for name, call in (("upstream", raw_call), ("checked", lambda:decide(modules, s, h, G, P))):
            for _ in range(c["timing_warmups"]):
                call()
            times = []
            for _ in range(c["timing_repeats"]):
                start = perf_counter()
                call()
                times.append(perf_counter() - start)
            samples[s][name] = times
    return {"scenario":"fixed", "seed":c["formal_seeds"][0], "history_start":0,
            "H":len(h), "warmups":c["timing_warmups"], "seconds":samples}


def environment():
    cpu = next((s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")), platform.machine())
    return {"python":platform.python_version(), "numpy":np.__version__, "torch":torch.__version__,
            "platform":platform.platform(), "cpu":cpu, "threads":torch.get_num_threads(),
            "interop_threads":torch.get_num_interop_threads(), "deterministic":torch.are_deterministic_algorithms_enabled(),
            "git_head":subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()}


def run(out):
    base_file = ROOT / "configs/core-v1.json"
    c = json.loads(base_file.read_text())
    ext = json.loads((ROOT / "configs/study-v1.json").read_text())
    if digest(base_file) != ext["core_sha256"]:
        raise ValueError("Frozen core configuration has changed")
    for name, sha in c["decision_and_evaluator_sha256"].items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Frozen study source has changed: {name}")
    torch.set_num_threads(c["threads"])
    torch.set_num_interop_threads(c["threads"])
    torch.use_deterministic_algorithms(True)
    modules, _ = load_policies()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "environment.json", environment())
    paths = [base_file, ROOT/"configs/study-v1.json", ROOT/"experiments/study.py",
             ROOT/"experiments/core.py", ROOT/"experiments/prepare_routes.py", ROOT/"uv.lock",
             ROOT/"inputs/routing/source.json", ROOT/"inputs/routing/counts.npz", ROOT/"third_party/sources.json"]
    write_json(out / "inputs.json", {str(p.relative_to(ROOT)):digest(p) for p in paths})
    with torch.inference_mode(), archive(out/"decision-times.jsonl.gz") as timing:
        write_json(out/"microbench.json", microbench(modules, c))
        mechanisms(out, modules, ext["pairing"])
        synthetic(out, modules, c, ext, timing)
        routing(out, modules, ext["routes"], c["strategies"], timing)
    write_json(out / "manifest.json", {p.name:digest(p) for p in sorted(out.iterdir())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)

