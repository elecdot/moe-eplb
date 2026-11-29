"""Supplementary dispatcher and rank-label checks on the archived recorded-route plans."""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np

from experiments.analyze import CONTRASTS, grouped, interval, records, write_csv


def integer_replay(record, s, offsets):
    x = np.array(record["trace"], dtype=np.int64)
    E, G, P = record["E"], record["G"], record["P"]
    prior = np.cumsum(x, axis=0) - x
    total_b = np.zeros(len(offsets))
    changes, matched = [], []
    assignments = np.array(list(permutations(range(G))))
    prev = None
    for t, _, end, change, slots in record["policies"][s]["updates"]:
        slots = np.asarray(slots)
        reps = np.bincount(slots, minlength=E)
        counts = reps[slots]
        sort_idx = np.argsort(slots, kind="stable")
        ordinal = np.empty(P, dtype=int)
        ordinal[sort_idx] = np.arange(P) - np.repeat(np.cumsum(reps) - reps, reps)
        cursor = (prior[t:end, slots][None,:,:] + offsets[:,None,slots]) % counts
        target = x[t:end, slots]
        share = (target // counts) + (((ordinal - cursor) % counts) < (target % counts))
        device = share.reshape(len(offsets), end-t, G, P//G).sum(axis=-1)
        totals = x[t:end].sum(axis=1)
        if not (device.sum(axis=-1) == totals).all():
            raise ValueError("Integer dispatch lost assignments")
        total_b += (G * device.max(axis=-1) / totals).sum(axis=1)
        m = np.stack([np.bincount(chunk, minlength=E) for chunk in np.split(slots, G)])
        if prev is not None:
            overlap = np.minimum(prev[:,None,:], m[None,:,:]).sum(axis=-1)
            fixed = P - np.trace(overlap)
            lower = P - overlap[np.arange(G), assignments].sum(axis=-1).max()
            if fixed != change or not 0 <= lower <= fixed:
                raise ValueError("Inconsistent slot movement")
            changes.append(fixed/P)
            matched.append(lower/P)
        prev = m
    return total_b / (len(x)-record["H"]), np.mean(changes), np.mean(matched)


def main(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    offsets = np.array([np.random.default_rng(seed).integers(0, 2**31, size=256) for seed in range(8100,8108)])
    phases, moves = [], []
    for r in records(raw/"routes.jsonl.gz"):
        for s in r["policies"]:
            b, fixed, lower = integer_replay(r,s,offsets)
            key = dict(batch=r["batch"], layer=r["layer"], unit=r["unit"], strategy=s)
            phases.extend(dict(**key, phase=i, mean_B=float(v)) for i,v in enumerate(b))
            moves.append(dict(**key, fixed=fixed, permuted_lower=lower))
    write_csv(out/"integer-runs.csv",phases)
    write_csv(out/"rank-movement.csv",moves)
    # Within each batch average its layers and phases before forming intervals.
    summaries = []
    for (batch,), batchrows in grouped(phases, ("batch",)).items():
        for a,b in CONTRASTS:
            unit_deltas, by_phase = [], {}
            for (unit,), unitrows in grouped(batchrows, ("unit",)).items():
                phase_deltas = []
                for (phase,), rows in grouped(unitrows, ("phase",)).items():
                    d = np.mean([r["mean_B"] for r in rows if r["strategy"]==a]) - np.mean([r["mean_B"] for r in rows if r["strategy"]==b])
                    phase_deltas.append(d)
                    by_phase.setdefault(phase, []).append(d)
                unit_deltas.append(np.mean(phase_deltas))
            values = [np.mean(v) for v in by_phase.values()]
            summaries.append(dict(batch=batch, contrast=f"{a}-{b}", **interval(unit_deltas),
                                  offset_min=min(values), offset_max=max(values)))
    write_csv(out/"integer-contrasts.csv",summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("tables", type=Path)
    args = parser.parse_args()
    main(args.raw,args.tables)
