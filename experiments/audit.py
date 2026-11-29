"""Independently reconstruct device loads, placement changes and experiment coverage."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.analyze import CORE, ROOT, records

EXT = json.loads((ROOT/"configs/study-v1.json").read_text())
POLICIES = set(CORE["strategies"])
DATA_FILES = {"core.jsonl.gz", "sensitivity.jsonl.gz", "routes.jsonl.gz", "pairing.jsonl.gz"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def placement(slots, G, E, P):
    slots = np.array(slots, dtype=int)
    require(len(slots)==P and np.all((0 <= slots) & (slots < E)), "Invalid physical slots")
    m = np.zeros((G,E), dtype=np.int64)
    np.add.at(m, (np.repeat(np.arange(G), P//G), slots), 1)
    require((m.sum(0)>0).all() and (m.sum(1)==P//G).all(), "Invalid coverage or capacity")
    return m


def check_block(x, m, loads, imbalance):
    # Reconstruct from integer multiplicities using a distinct evaluator (NumPy).
    expected = (x / m.sum(axis=0)) @ m.T
    np.testing.assert_allclose(loads,expected,rtol=1e-12,atol=1e-10)
    totals = x.sum(axis=1)
    np.testing.assert_allclose(expected.sum(axis=1),totals,rtol=1e-12,atol=1e-10)
    np.testing.assert_allclose(imbalance, m.shape[0]*expected.max(axis=1)/totals,rtol=1e-12,atol=1e-10)


def coverage():
    target = set()
    for scenario in CORE["scenarios"]:
        for seed in CORE["formal_seeds"]:
            target.add(("core",scenario,seed,32,40,0,0))
            if scenario in EXT["budget_scenarios"]:
                target.update(("budget",scenario,seed,32,p,0,0) for p in EXT["additional_budgets"])
                target.update(("history",scenario,seed,h,40,0,0) for h in EXT["additional_histories"])
    r = EXT["routes"]
    for b, layers in [(r["batch"],r["layers"]), (r["paired_batch_size"],[r["paired_batch_layer"]])]:
        target.update(("routes","decode",i,r["H"],r["P"],b,l) for i in range(100//b) for l in layers)
    return target


def audit_forward(path):
    seen, steps, frozen, originals = set(), Counter(),{},{}
    with np.load(ROOT/"inputs/routing/counts.npz", allow_pickle=False) as pinned:
        routing = pinned["counts"]
        layers = pinned["layers"].tolist()
        require(sorted(pinned["order"].tolist())==list(range(100)), "Invalid route groups")
    for name in ("core","sensitivity","routes"):
        for r in records(path/f"{name}.jsonl.gz"):
            H,R,P,G,E = (r[k] for k in ("H","R","P","G","E"))
            suite,scene,unit = r["suite"],r["scenario"],r["unit"]
            key = (suite, scene, unit, H,P,r.get("batch",0),r.get("layer",0))
            require(key not in seen, "Duplicate formal unit")
            seen.add(key)
            x = np.array(r["trace"], dtype=int)
            require(x.shape[1]==E and (x>=0).all() and R==8 and G==4, "Invalid model settings")
            if name=="routes":
                factor = r["batch"] // 10
                expected = routing[unit*factor:(unit+1)*factor,layers.index(r["layer"])].sum(0)
                np.testing.assert_array_equal(x, expected)
                require(len(x)==512 and (x.sum(1)==6*r["batch"]).all() and E==256, "Incorrect routing batch")
            else:
                require(len(x)==H+256 and (x.sum(1)==2048).all() and E==32, "Core trace inconsistent")
                if suite=="core":
                    originals[(scene,unit)] = x
                else:
                    base = originals[(scene,unit)]
                    common = min(H,32)
                    np.testing.assert_array_equal(x[H-common:],base[32-common:])
            require(set(r["policies"])==POLICIES, "Missing policy")
            require(r["policies"]["S0"]["updates"][0][4] == r["policies"]["S1"]["updates"][0][4], "Warmup mismatch")
            for s, policy in r["policies"].items():
                starts=list(range(H,len(x),R))
                require(len(policy["updates"])==len(starts) and len(policy["B"])==len(policy["loads"])==len(x)-H,
                        "Missing observation windows")
                prev = None
                for t,u in zip(starts,policy["updates"]):
                    start,hist,end,change,slots=u
                    require(start==t and hist==t-H and end==min(t+R,len(x)), "Window alignment")
                    m = placement(slots,G,E,P)
                    require(change==(None if prev is None else np.abs(m-prev).sum()/2), "C mismatch")
                    if s=="S0" and prev is not None:
                        require(np.array_equal(prev,m), "Frozen plan changed")
                    prev = m
                    check_block(x[t:end],m,policy["loads"][t-H:end-H],policy["B"][t-H:end-H])
                steps[suite] += len(policy["B"])
            frozen[key]=len(starts)
    require(seen==coverage(), "Missing/excess suite, seed, layer or configuration")
    timed=set()
    for row in records(path/"decision-times.jsonl.gz"):
        key=tuple(row.get(k,0) for k in ("suite","scenario","unit","H","P","batch","layer"))
        require(key in frozen and key not in timed and set(row["seconds"])==POLICIES, "Missing or duplicated timed run")
        require(all(len(ts)==frozen[key] and all(t>=0 for t in ts) for ts in row["seconds"].values()), "Timing samples")
        timed.add(key)
    require(timed==seen, "Missing timed units")
    return dict(forward_cases=len(seen), strategy_runs=len(seen)*4, scored_policy_steps=dict(steps))


def audit_mechanism(path):
    exact, groups, observed = [],set(),{}
    for r in records(path/"pairing.jsonl.gz"):
        hist = np.array(r["history"])
        require(set(r["policies"])=={"S2","S3"}, "Missing mechanism planner")
        for f,trace in r["futures"].items():
            x = np.array(trace)
            require((x.sum(1) == hist[0].sum()).all(), "Unmatched step totals")
            for e in range(x.shape[1]):
                np.testing.assert_array_equal(np.repeat(np.sort(x[:,e]),len(hist)//len(x)), np.sort(hist[:,e]))
            vals = []
            for p in r["policies"].values():
                m = placement(p["slots"],r["G"],len(x[0]),r["P"])
                score=p["scored"][f]
                check_block(x,m,score["loads"],score["B"])
            for s in ("S2", "S3"):
                vals.append(np.mean(r["policies"][s]["scored"][f]["B"]))
            if r["suite"]=="exact":
                exact.append((int(f)==r["unit"], vals[0]-vals[1]))
                observed[r["unit"],int(f)] = vals
            else:
                key=(r["unit"],r["P"],f)
                require(key not in groups, "Duplicate mechanism trial")
                groups.add(key)
    require(set(observed)=={(h,f) for h in range(3) for f in range(3)} and len(exact)==9, "Incomplete enumeration")
    for q in (0,1/3,.5,1):
        expect=sum(d*(q/3 if same else (1-q)/6) for same,d in exact)
        np.testing.assert_allclose(expect,(1-3*q)/6,atol=1e-14)
    a,b=EXT["pairing"]["seeds"]
    require(groups=={(s,p,f) for s in range(a,b+1) for p in (32,40) for f in ("retained","redrawn")},
            "Incomplete partition experiment")
    return dict(exact_transitions=len(exact), group_seed_budget_futures=len(groups))


def main(path, compare):
    files=json.loads((path/"manifest.json").read_text())
    require(set(files) == {p.name for p in path.iterdir() if p.name!="manifest.json"}, "Manifest membership")
    for name,sha in files.items():
        require(digest(path/name)==sha, f"Archive damaged: {name}")
    for name,sha in json.loads((path/"inputs.json").read_text()).items():
        require(digest(ROOT/name)==sha, f"Frozen input differs: {name}")
    output=dict(**audit_forward(path), **audit_mechanism(path))
    if compare:
        for name in DATA_FILES:
            require(digest(path/name)==digest(compare/name), f"Reproduction differs: {name}")
        output["repeated_deterministic_archives"]=sorted(DATA_FILES)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("--compare",type=Path)
    args=parser.parse_args()
    main(args.raw,args.compare)
