"""Cross the two DeepInfer stage inputs on the archived partner-change experiment."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from experiments.analyze import ROOT, grouped, interval, records, write_csv
from experiments.core import load_policies
from experiments.factorial import variants


def summarize(cells):
    output = []
    for (budget, condition), trials in grouped(cells, ("P", "condition")).items():
        effects = {
            name: [] for name in ("allocation", "packing", "interaction", "joint")
        }
        for trials_for_history in grouped(trials, ("seed",)).values():
            b = {row["cell"]: row["mean_B"] for row in trials_for_history}
            effects["allocation"].append(b["FM"] - b["MM"])
            effects["packing"].append(b["MF"] - b["MM"])
            effects["interaction"].append(b["FF"] - b["FM"] - b["MF"] + b["MM"])
            effects["joint"].append(b["FF"] - b["MM"])
        for name, values in effects.items():
            output.append({"P": budget, "condition": condition, "effect": name, **interval(values)})
    return output


def study(output):
    config = json.loads((ROOT / "configs/study-v1.json").read_text())["pairing"]
    E, G = config["E"], config["G"]
    low, high = config["low"], config["high"]
    width = config["group_size"]
    subsets = np.array(list(combinations(range(E), width)))
    assignments = E * low + width * (high - low)
    with (ROOT / "results/tables/redraw-exact-histories.csv").open() as stream:
        archived = {(int(r["P"]), int(r["unit"])): r for r in csv.DictReader(stream)}
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    upstream = load_policies()[0]["deepinfer"]

    output.mkdir(parents=True, exist_ok=False)
    cells, layouts = [], []
    with torch.inference_mode():
        for record in records(ROOT / "results/reference/pairing.jsonl.gz"):
            if record["suite"] != "groups":
                continue
            P, seed = record["P"], record["unit"]
            history = torch.tensor(record["history"])
            future = np.array(record["futures"]["retained"])
            for key, slots, counts in variants(upstream, history, G, P):
                shares = counts / counts.sum(axis=0)
                mean_exposure = shares.sum(axis=1)
                mean_input_peak = float(G * mean_exposure.max() / E)
                retained = (future @ shares.T).max(axis=1) * G / assignments
                loads = low * mean_exposure + (high - low) * shares.T[subsets].sum(axis=1)
                np.testing.assert_allclose(loads.sum(axis=1), assignments, rtol=1e-12)
                redraw = float(loads.max(axis=1).mean() * G / assignments)
                if key in ("MM", "FF"):
                    s = "S2" if key == "FF" else "S3"
                    ref = record["policies"][s]
                    if slots != ref["slots"]:
                        raise ValueError("Native slots were not reproduced")
                    np.testing.assert_allclose(retained, ref["scored"]["retained"]["B"])
                    np.testing.assert_allclose(redraw, float(archived[P, seed][s]), rtol=1e-12)
                layouts.append(dict(P=P, seed=seed, cell=key, slots=slots,
                                    copies=counts.sum(axis=0).tolist(),
                                    rank_share_sums=mean_exposure.tolist()))
                for condition, value in (("retained", float(retained.mean())), ("redrawn", redraw)):
                    if value < mean_input_peak - 1e-12:
                        raise ValueError("Violation of convexity for an equal-mean workload")
                    cells.append(dict(P=P, seed=seed, cell=key, condition=condition, mean_B=value,
                                      peak_at_mean=mean_input_peak, excess=value-mean_input_peak))
    first, last = config["seeds"]
    expected = {(p, s, c) for p in config["budgets"] for s in range(first,last+1)
                for c in ("MM", "MF", "FM", "FF")}
    if {(r["P"],r["seed"],r["cell"]) for r in layouts} != expected or len(layouts) != len(expected):
        raise ValueError("Incomplete discovery matrix")
    for _, rows in grouped([r for r in cells if r["P"] == E], ("seed","condition")).items():
        b = {r["cell"]: r["mean_B"] for r in rows}
        np.testing.assert_allclose([b["FM"],b["FF"]], [b["MM"],b["MF"]], atol=1e-12)
    (output/"layouts.json").write_text(json.dumps(layouts, separators=(",", ":"))+"\n")
    write_csv(output/"cells.csv",cells)
    write_csv(output/"effects.csv",summarize(cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    study(parser.parse_args().output)
