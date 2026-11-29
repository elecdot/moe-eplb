"""Audit historical trades, native replanning, slot-wise scores and batch-level summaries."""
import argparse
import csv
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from experiments.analyze import records
from experiments.core import load_policies
from phase2.check_forward import slot_peak
from phase2.forward import FILES, trade


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def coactivities(window):
    gram = np.zeros((256, 256), dtype=np.int64)
    for row in window:
        ids = np.flatnonzero(row)
        gram[np.ix_(ids, ids)] += 1
    return gram[np.triu_indices(256, 1)]


def rank_rows(slots):
    return np.stack([np.bincount(s, minlength=256) for s in np.reshape(slots, (4, 80))])


def audit_dataset(dataset, raw, tables, anchors, upstream):
    with np.load(FILES[dataset], allow_pickle=False) as f:
        x = f["counts"]
        layers = f["layers"].tolist()
    expected = {(b, l, t) for b in range(len(x)) for l in layers for t in range(128, x.shape[2]-63, 64)}
    anchor = {(r["batch"], r["layer"], r["t"]): r for r in records(anchors / f"{dataset}.jsonl.gz")}
    if expected != set(anchor):
        raise ValueError("Archived reference coverage")
    decision_table = {(int(r["batch"]), int(r["layer"]), int(r["t"])): r
                      for r in read_csv(tables / "history-decisions.csv") if r["dataset"] == dataset}
    if expected != set(decision_table):
        raise ValueError("Decision table coverage")
    by_batch = [[] for _ in range(len(x))]
    nchanged = 0
    for rec in records(raw / f"history-{dataset}.jsonl.gz"):
        b, l, t = key = rec["batch"], rec["layer"], rec["t"]
        if key not in expected or rec["dataset"] != dataset:
            raise ValueError("Missing, extra or duplicate decision")
        expected.remove(key)
        h = x[b, layers.index(l), t-32:t].astype(np.int64)
        y = x[b, layers.index(l), t:t+64].astype(np.int64)
        repeated = torch.tensor(np.broadcast_to(h.mean(0), h.shape).copy(), dtype=torch.float32).unsqueeze(1)
        ordered, _, count = upstream.rebalance_experts_global(repeated, 320, 1)
        np.testing.assert_array_equal(ordered.numpy()[0], rec["ordered"])
        fit, future = {}, {}
        for arm, old_name in (("original","MF"), ("mean","MM")):
            slots = rec[arm]["slots"]
            np.testing.assert_array_equal(slots, anchor[key]["slots"][old_name])
            np.testing.assert_array_equal(np.bincount(slots, minlength=256), count.numpy()[0])
            fit[arm] = slot_peak(h, slots).mean()
            future[arm] = slot_peak(y, slots)
            close(fit[arm], rec[arm]["fit_B"])
            close(future[arm], rec[arm]["future_B"])
            close(future[arm], anchor[key]["future"]["64"][old_name])

        before = rank_rows(rec["original"]["slots"])
        original_pairs = coactivities(h)
        trials = []
        if [d["draw"] for d in rec["trades"]] != [0, 1, 2, 3]:
            raise ValueError("Trade coverage")
        for d in rec["trades"]:
            bits = np.frombuffer(bytes.fromhex(d["flips"]), dtype=np.uint8)
            mask = np.unpackbits(bits, bitorder="little").reshape(h.shape).astype(bool)
            if (h[mask] > 1).any():
                raise ValueError("A high-count cell moved")
            altered = h.copy()
            altered[mask] = 1 - h[mask]
            np.testing.assert_array_equal(np.sort(altered, axis=0), np.sort(h, axis=0))
            np.testing.assert_array_equal(np.sort(altered, axis=1), np.sort(h, axis=1))
            corpus = 0 if dataset == "deepseek" else 1
            rng = np.random.default_rng(np.random.SeedSequence([20261129,22401,corpus,b,l,t,d["draw"]]))
            np.testing.assert_array_equal(altered, trade(h, rng))
            indices = upstream._batch_greedy_indices(torch.from_numpy(altered).float().unsqueeze(1),
                                                     ordered, count, 80)
            np.testing.assert_array_equal(ordered.gather(-1, indices).numpy()[0], d["slots"])
            after = rank_rows(d["slots"])
            np.testing.assert_array_equal(after.sum(axis=0), count.numpy()[0])
            k = min(int(np.abs(before - after[list(p)]).sum())//2 for p in permutations(range(4)))
            if k != d["unmatched_slots"]:
                raise ValueError("Best rank matching differs")
            nchanged += int(k > 0)
            shifted_pairs = coactivities(altered)
            moved = mask.sum() / (2*h.sum())
            pair_change = np.abs(shifted_pairs-original_pairs).sum() / (2*original_pairs.sum())
            close([moved,pair_change], [d["moved"],d["pair_change"]])
            fitted = slot_peak(h,d["slots"]).mean()
            result = slot_peak(y,d["slots"])
            close(fitted,d["fit_B"])
            close(result,d["future_B"])
            trials.append((result.mean(), fitted, moved, pair_change, k>0, k/320))
        traded, trade_fit, moved, pairs, changed, slots_frac = np.mean(trials, axis=0)
        o, m = future["original"].mean(), future["mean"].mean()
        values = dict(original_B=o,traded_B=traded,mean_B=m,traded_minus_original=traded-o,
                      original_minus_mean=o-m,traded_minus_mean=traded-m,
                      original_history_fit_gap=trade_fit-fit["original"],moved_fraction=moved,
                      pair_change=pairs,layout_changed=changed,unmatched_fraction=slots_frac)
        for metric,value in values.items():
            close(value,float(decision_table[key][metric]))
        by_batch[b].append(values)
    if expected:
        raise ValueError("Incomplete decision archive")

    batches = {int(r["batch"]): r for r in read_csv(tables / "history-batches.csv") if r["dataset"]==dataset}
    summary = {r["metric"]: r for r in read_csv(tables / "history-summary.csv") if r["dataset"]==dataset}
    if set(batches) != set(range(len(x))) or set(summary) != set(by_batch[0][0]):
        raise ValueError("Batch or summary coverage")
    for metric,r in summary.items():
        values = np.asarray([np.mean([v[metric] for v in group]) for group in by_batch])
        close(values, [float(batches[b][metric]) for b in range(len(values))])
        rng = np.random.default_rng(20261129)
        samples = rng.choice(values,size=(10000,len(values)),replace=True).mean(axis=1)
        if int(r["n"]) != len(values):
            raise ValueError("Incorrect interval unit")
        close([values.mean(), *np.percentile(samples,[2.5,97.5])],
              [float(r[c]) for c in ("estimate","lo","hi")])
    return len(anchor), 4*len(anchor), nchanged


def main(raw, tables, anchors):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    upstream = load_policies()[0]["deepinfer"]
    with torch.inference_mode():
        for ds in ("deepseek","sage"):
            n, draws, changed = audit_dataset(ds,raw,tables,anchors,upstream)
            print(f"{ds}: checked {n} decisions, {draws} history refits, {changed} distinct from original",
                  flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records",type=Path)
    parser.add_argument("tables",type=Path)
    parser.add_argument("--anchors", type=Path, help="Original Phase II records (defaults to the records directory)")
    args=parser.parse_args()
    main(args.records,args.tables,args.anchors or args.records)
