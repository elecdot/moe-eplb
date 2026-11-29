"""Summarize archived placement decisions by paired trace, never by individual step."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORE = json.loads((ROOT / "configs/core-v1.json").read_text())
BOOT = CORE["analysis"]["paired_bootstrap"]
FACTORS = ("suite", "scenario", "H", "P", "batch", "layer")
METRICS = ("mean_B", "p95_B", "mean_C", "mean_C_over_P", "total_C", "zero_steps")
CONTRASTS = [tuple(s.split("-")) for s in CORE["analysis"]["paired_differences"]]


def records(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def grouped(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    return groups


def interval(values):
    values = np.array(values, dtype=float)
    rng = np.random.default_rng(BOOT["rng_seed"])
    indices = rng.integers(0, len(values), size=(BOOT["resamples"], len(values)))
    lo, hi = np.quantile(values[indices].mean(axis=1), [.025, .975])
    return dict(n=len(values), estimate=float(values.mean()), lo=float(lo), hi=float(hi))


def read_forward(raw):
    rows, timeline = [], defaultdict(list)
    for suite in ("core", "sensitivity", "routes"):
        for r in records(raw / f"{suite}.jsonl.gz"):
            factors = {k:r.get(k, 0) for k in FACTORS}
            for s, policy in r["policies"].items():
                b = np.array(policy["B"], dtype=float)
                c = np.array([u[3] for u in policy["updates"][1:]], dtype=float)
                rows.append(dict(**factors, unit=r["unit"], strategy=s,
                    mean_B=float(np.nanmean(b)), p95_B=float(np.nanquantile(b,.95)),
                    mean_C=float(c.mean()), mean_C_over_P=float(c.mean()/r["P"]),
                    total_C=float(c.sum()), zero_steps=int(np.isnan(b).sum())))
                if suite == "core":
                    for start in range(0, len(b), r["R"]):
                        timeline[r["scenario"],s,start].append(float(b[start:start+r["R"]].mean()))
    aggregate_routes = [r for r in rows if r["suite"]=="routes" and r["batch"]==10]
    for _, group in grouped(aggregate_routes, ("unit","strategy")).items():
        if len(group) != 3:
            raise ValueError("Expected three paired layers per batch")
        result = dict(group[0], suite="routes-layer-mean", layer=0)
        result.update({k:float(np.mean([r[k] for r in group])) for k in METRICS})
        rows.append(result)
    timeline_rows = [dict(scenario=x, strategy=s, relative_step=t, mean_B=float(np.mean(v)))
                     for (x,s,t), v in timeline.items()]
    return rows, timeline_rows


def summarize(rows):
    means, observations, contrasts = [], [], []
    for keys, group in grouped(rows, FACTORS).items():
        factors = dict(zip(FACTORS, keys))
        by_policy = grouped(group, ("strategy",))
        for (s,), values in by_policy.items():
            metrics = {k:float(np.mean([r[k] for r in values])) for k in METRICS}
            means.append(dict(**factors, strategy=s, n=len(values), **metrics))
        paired = grouped(group, ("unit",))
        for a,b in CONTRASTS:
            diffs = []
            for (unit,), values in sorted(paired.items()):
                scores = {r["strategy"]:r["mean_B"] for r in values}
                diff = scores[a] - scores[b]
                diffs.append(diff)
                observations.append(dict(**factors, contrast=f"{a}-{b}", unit=unit, delta=diff))
            contrasts.append(dict(**factors, contrast=f"{a}-{b}", **interval(diffs)))
    return means, observations, contrasts


def summarize_pairs(raw, out):
    exact, draws = [], []
    for record in records(raw / "pairing.jsonl.gz"):
        for label in record["futures"]:
            values = {s:float(np.mean(v["scored"][label]["B"])) for s,v in record["policies"].items()}
            row = dict(P=record["P"], unit=record["unit"], future=label, **values,
                       delta=values["S2"]-values["S3"])
            if record["suite"] == "exact":
                exact.append(row)
            else:
                draws.append(row)
    summary = []
    for (p,f), group in grouped(draws, ("P","future")).items():
        means = {s:np.mean([r[s] for r in group]) for s in ("S2", "S3")}
        summary.append(dict(P=p, future=f, **means, **interval([r["delta"] for r in group])))
    write_csv(out/"exact.csv", exact)
    write_csv(out/"group-draws.csv", draws)
    write_csv(out/"group-contrasts.csv", summary)


def main(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    rows, timeline = read_forward(raw)
    means, observations, contrasts = summarize(rows)
    for name,data in (("trajectories",rows),("timeline",timeline),("means",means),
                      ("paired-observations",observations),("contrasts",contrasts)):
        write_csv(out/f"{name}.csv",data)
    summarize_pairs(raw, out)
    micro = json.loads((raw/"microbench.json").read_text())
    samples = [dict(strategy=s, measurement=kind, n=len(times), median_ms=1000*np.median(times),
                    p95_ms=1000*np.quantile(times,.95))
               for s,items in micro["seconds"].items() for kind,times in items.items()]
    write_csv(out/"timing.csv", samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("tables", type=Path)
    args = parser.parse_args()
    main(args.raw, args.tables)
