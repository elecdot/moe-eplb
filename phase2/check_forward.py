"""Audit the saved confirmation evidence using physical-slot sums and independent aggregation."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    with gzip.open(path,"rt") as stream:
        for line in stream:
            yield json.loads(line)


def slot_peak(x,slots):
    slots=np.array(slots,dtype=int)
    counts=np.bincount(slots,minlength=256)
    if slots.shape!=(320,) or (counts<1).any():
        raise ValueError("Expert coverage or slot count failed")
    loads=(x[...,slots]/counts[slots]).reshape(*x.shape[:-1],4,80).sum(axis=-1)
    np.testing.assert_allclose(loads.sum(axis=-1),x.sum(axis=-1),atol=1e-10,rtol=1e-12)
    return 4*loads.max(axis=-1)/x.sum(axis=-1)


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-11,rtol=1e-11)


def check(ds,base):
    if ds=="development":
        src=ROOT/"inputs/routing/counts.npz"
    else:
        src=ROOT/f"phase2/inputs/{ds}.npz"
    with np.load(src,allow_pickle=False) as f:
        data=f["counts"]
        layers=f["layers"].tolist()
    keys=set()
    for r in read(base/f"{ds}.jsonl.gz"):
        b,l,t=r["batch"],r["layer"],r["t"]
        x=data[b,layers.index(l)].astype(int)
        key=(b,l,t)
        if key in keys or r["dataset"]!=ds:
            raise ValueError("Duplicate decision or incorrect dataset")
        keys.add(key)
        mm,mf=[r["slots"][k] for k in ("MM","MF")]
        if sorted(mm)!=sorted(mf):
            raise ValueError("Allocation differed between arms")
        for h in (8,64):
            future=r["future"][str(h)]
            for label,slots in (("MM",mm),("MF",mf)):
                close(slot_peak(x[t:t+h],slots),future[label])
        for k,v in {"fit":x[t-32:t],"previous":x[t-64:t-32],"mean":x[t-32:t].mean(0),"flat":np.ones(256)}.items():
            close((slot_peak(v,mf)-slot_peak(v,mm)).mean(),r["features"][k])
        close(np.mean(r["fit_permutations"]),r["features"]["redraw"])
        if l==layers[0] and t==128:
            for h,kind,target in ((32,1,r["fit_permutations"]),(64,164,r["future"]["64"]["redraw"])):
                X=x[t-32:t] if kind==1 else x[t:t+h]
                seed=[20261129,("development","deepseek","sage").index(ds),b,l,t,kind]
                rng=np.random.default_rng(np.random.SeedSequence(seed))
                for expected in target:
                    shuffled=X[:,rng.permutation(256)]
                    close((slot_peak(shuffled,mf)-slot_peak(shuffled,mm)).mean(),expected)
    expected={(b,l,t) for b in range(len(data)) for l in layers for t in range(128,data.shape[2]-63,64)}
    if keys!=expected:
        raise ValueError("Incomplete decision coverage")
    return len(keys)


def audit_tables(base,tables):
    rows=list(csv.DictReader((tables/"decision-predictions.csv").open()))
    summary=list(csv.DictReader((tables/"confirmation.csv").open()))
    fit=json.loads((ROOT/"phase2/parameters.json").read_text())
    for ds in ("deepseek","sage"):
        raw={(r["batch"],r["layer"],r["t"]):r for r in read(base/f"{ds}.jsonl.gz")}
        for h in (8,64):
            groups={}
            for v in rows:
                if v["dataset"]!=ds or int(v["h"])!=h:
                    continue
                b=int(v["batch"])
                r=raw[(b,int(v["layer"]),int(v["t"]))]
                y=np.mean(np.array(r["future"][str(h)]["MF"])-np.array(r["future"][str(h)]["MM"]))
                close(y,float(v["natural"]))
                errors={}
                for k in ("base","aug"):
                    p=fit[str(h)][k]
                    pred=p["intercept"]+sum((r["features"][name]-mu)/scale*coef for name,mu,scale,coef in
                        zip(p["features"],p["center"],p["scale"],p["beta"]))
                    close(pred,float(v[k+"_pred"]))
                    errors[k]=(pred-y)**2
                groups.setdefault(b,[]).append(errors["aug"]-errors["base"])
            values=np.array([np.mean(groups[b]) for b in sorted(groups)])
            target=next(v for v in summary if v["dataset"]==ds and int(v["h"])==h and v["metric"]=="mse_change")
            rng=np.random.default_rng(20261129)
            draws=rng.choice(values,size=(10000,len(values)),replace=True).mean(axis=1)
            close([values.mean(),*np.quantile(draws,[.025,.975])],
                  [float(target[k]) for k in ("estimate","lo","hi")])


def main(base,tables):
    pool=json.loads((ROOT/"phase2/inputs/requests.json").read_text())
    original=json.loads((ROOT/"inputs/routing/source.json").read_text())["requests"]
    ids={r["parent"] for r in pool}
    if len(pool)!=len(ids) or len(ids)!=320 or ids & {r["sample"] for r in original}:
        raise ValueError("Novel confirmation parents failed")
    counts={ds:check(ds,base) for ds in ("development","deepseek","sage")}
    audit_tables(base,tables)
    print("Verified slot-based scores, cohort isolation, decision counts and primary paired intervals:",counts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("records",type=Path)
    p.add_argument("tables",type=Path)
    a=p.parse_args()
    main(a.records,a.tables)
