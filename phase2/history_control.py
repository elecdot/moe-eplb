"""Repack traded past windows with the original ordered replicas and score one natural future."""
import argparse
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.analyze import records, write_csv
from experiments.audit import placement
from experiments.core import load_policies
from experiments.study import archive
from phase2.analysis import interval
from phase2.forward import FILES, peak, trade

HERE = Path(__file__).resolve().parent
CORPORA = {"deepseek": (0, 32, (3, 22, 42), 512),
           "sage": (1, 7, (0, 19, 39), 256)}
RANKS, EXPERTS, SLOTS = 4, 256, 320
HISTORY, FUTURE, DRAWS = 32, 64, 4
RANK_ORDERS = np.array(list(permutations(range(RANKS))))
PAIR = np.triu_indices(EXPERTS, k=1)


def pair_counts(history):
    active = (history > 0).astype(np.float64)
    return (active.T @ active)[PAIR]


def unmatched_slots(original, other):
    overlap = np.minimum(original[:, None, :], other[None, :, :]).sum(axis=2)
    matched = overlap[np.arange(RANKS), RANK_ORDERS].sum(axis=1)
    return SLOTS - int(matched.max())


def pack(upstream, values, ordered, copies):
    indices = upstream._batch_greedy_indices(values, ordered, copies, SLOTS // RANKS)
    slots = ordered.gather(-1, indices)[0].tolist()
    counts = placement(slots, RANKS, EXPERTS, SLOTS)
    np.testing.assert_array_equal(counts.sum(axis=0), copies[0].numpy())
    return slots, counts


def fit_layouts(upstream, history, seed_prefix):
    original = torch.from_numpy(history).float().unsqueeze(1)
    mean = original.mean(dim=0, keepdim=True).repeat(HISTORY, 1, 1)
    ordered, _, copies = upstream.rebalance_experts_global(mean, SLOTS, 1)
    np.testing.assert_array_equal(np.bincount(ordered[0].numpy(), minlength=EXPERTS), copies[0].numpy())
    anchors = {name: pack(upstream, values, ordered, copies)
               for name, values in (("original", original), ("mean", mean))}
    pairs = pair_counts(history)
    draws = []
    for draw in range(DRAWS):
        rng = np.random.default_rng(np.random.SeedSequence([*seed_prefix, draw]))
        altered = trade(history, rng)
        np.testing.assert_array_equal(np.sort(altered, axis=1), np.sort(history, axis=1))
        changed = altered != history
        np.testing.assert_array_equal(altered[changed], 1 - history[changed])
        altered_pairs = pair_counts(altered)
        if altered_pairs.sum() != pairs.sum():
            raise ValueError("Number of simultaneous active expert pairs changed")
        slots, counts = pack(upstream, torch.from_numpy(altered).float().unsqueeze(1), ordered, copies)
        metadata = dict(draw=draw, flips=np.packbits(changed, axis=1, bitorder="little").tobytes().hex(),
                        moved=float(np.abs(altered - history).sum() / (2 * history.sum())),
                        pair_change=float(np.abs(altered_pairs - pairs).sum() / (2 * pairs.sum())),
                        unmatched_slots=unmatched_slots(anchors["original"][1], counts))
        draws.append((slots, counts, metadata))
    return ordered[0].tolist(), anchors, draws


def score(slots, counts, past, future):
    shares = counts / counts.sum(axis=0)
    return dict(slots=slots, fit_B=float(peak(past, shares).mean()), future_B=peak(future, shares).tolist())


def run(dataset, anchors_dir, output):
    corpus_id, batches, layers, length = CORPORA[dataset]
    times = range(128, length - FUTURE + 1, FUTURE)
    expected = {(b, l, t) for b in range(batches) for l in layers for t in times}
    with np.load(FILES[dataset], allow_pickle=False) as source:
        traces = source["counts"]
        if source["layers"].tolist() != list(layers) or traces.shape != (batches, len(layers), length, EXPERTS):
            raise ValueError("Unexpected cohort dimensions or layers")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    upstream = load_policies()[0]["deepinfer"]
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as temp:
        pending = Path(temp) / output.name
        with torch.inference_mode(), archive(pending) as append:
            for reference in records(anchors_dir / f"{dataset}.jsonl.gz"):
                b, layer, t = key = (reference["batch"], reference["layer"], reference["t"])
                if key not in expected or reference["dataset"] != dataset:
                    raise ValueError("Unexpected or duplicate reference decision")
                expected.remove(key)
                trace = traces[b, layers.index(layer)]
                past = trace[t - HISTORY:t].astype(np.int64)
                prefix = [20261129, 22401, corpus_id, b, layer, t]
                ordered, anchors, draws = fit_layouts(upstream, past, prefix)

                future = trace[t:t + FUTURE].astype(np.int64)
                row = dict(dataset=dataset, batch=b, layer=layer, t=t, ordered=ordered)
                for name, label in (("original", "MF"), ("mean", "MM")):
                    arm = score(*anchors[name], past, future)
                    if arm["slots"] != reference["slots"][label]:
                        raise ValueError(f"Archived {label} slot order differs at {key}")
                    np.testing.assert_allclose(arm["future_B"], reference["future"]["64"][label],
                                               atol=1e-12, rtol=0)
                    row[name] = arm
                row["trades"] = [dict(**meta, **score(slots, counts, past, future))
                                 for slots, counts, meta in draws]
                append(row)
        if expected:
            raise ValueError(f"Missing {len(expected)} reference decisions")
        output.hardlink_to(pending)
    print(f"{dataset}: {batches} batches, {len(layers) * len(times) * batches} decisions", flush=True)


def decision_metrics(row):
    draws = row["trades"]
    if [d["draw"] for d in draws] != list(range(DRAWS)):
        raise ValueError("Missing or repeated historical trade")
    orig, mean = row["original"], row["mean"]
    original_score = float(np.mean(orig["future_B"]))
    mean_score = float(np.mean(mean["future_B"]))
    traded_score = float(np.mean([np.mean(d["future_B"]) for d in draws]))
    return dict(original_B=original_score, traded_B=traded_score, mean_B=mean_score,
                traded_minus_original=traded_score - original_score,
                original_minus_mean=original_score - mean_score, traded_minus_mean=traded_score - mean_score,
                original_history_fit_gap=float(np.mean([d["fit_B"] for d in draws]) - orig["fit_B"]),
                moved_fraction=float(np.mean([d["moved"] for d in draws])),
                pair_change=float(np.mean([d["pair_change"] for d in draws])),
                layout_changed=float(np.mean([d["unmatched_slots"] > 0 for d in draws])),
                unmatched_fraction=float(np.mean([d["unmatched_slots"] for d in draws]) / SLOTS))


def summarize(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    decisions, units, summary = [], [], []
    for ds, (_, batch_count, layers, length) in CORPORA.items():
        times = range(128, length - FUTURE + 1, FUTURE)
        by_batch = [[] for _ in range(batch_count)]
        expected = {(b, l, t) for b in range(batch_count) for l in layers for t in times}
        for row in records(raw / f"history-{ds}.jsonl.gz"):
            b, layer, t = row["batch"], row["layer"], row["t"]
            if row["dataset"] != ds or (b, layer, t) not in expected:
                raise ValueError("Unexpected decision in historical archive")
            expected.remove((b, layer, t))
            values = decision_metrics(row)
            by_batch[b].append(values)
            decisions.append(dict(dataset=ds, batch=b, layer=layer, t=t, **values))
        if expected:
            raise ValueError("Incomplete historical archive")
        batch_values = []
        for b, cases in enumerate(by_batch):
            means = {k:float(np.mean([v[k] for v in cases])) for k in cases[0]}
            batch_values.append(means)
            units.append(dict(dataset=ds, batch=b, decisions=len(cases), **means))
        for metric in batch_values[0]:
            summary.append(dict(dataset=ds, metric=metric, **interval([v[metric] for v in batch_values])))
    write_csv(out / "history-decisions.csv", decisions)
    write_csv(out / "history-batches.csv", units)
    write_csv(out / "history-summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("dataset", choices=CORPORA)
    r.add_argument("output", type=Path)
    r.add_argument("--anchors", type=Path, default=HERE / "records")
    s = sub.add_parser("summarize")
    s.add_argument("records", type=Path)
    s.add_argument("tables", type=Path)
    args = p.parse_args()
    if args.command == "run":
        run(args.dataset, args.anchors, args.output)
    else:
        summarize(args.records, args.tables)
