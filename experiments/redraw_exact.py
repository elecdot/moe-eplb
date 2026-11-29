"""Integrate over a redrawn four-expert hot group for each archived 32-expert plan."""
import argparse
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

from experiments.analyze import grouped, interval, records, write_csv
from experiments.audit import placement


def main(raw, out):
    # A uniformly chosen step in an independent partition has a uniform four-subset.
    subsets=np.array(list(combinations(range(32),4)))
    assert len(subsets)==comb(32,4)
    rows=[]
    for r in records(raw/"pairing.jsonl.gz"):
        if r["suite"]!="groups":
            continue
        cell={}
        for s,v in r["policies"].items():
            m=placement(v["slots"],4,32,r["P"])
            weights=m/m.sum(axis=0)
            base=32*weights.sum(axis=1)
            loads=base+256*weights.T[subsets].sum(axis=1)
            np.testing.assert_allclose(loads.sum(axis=1),2048.,atol=1e-9)
            cell[s]=float((4*loads.max(axis=1)/2048).mean())
        rows.append(dict(P=r["P"],unit=r["unit"],subsets=len(subsets),**cell,delta=cell["S2"]-cell["S3"]))
    for row in rows:
        if row["P"]==32:
            for key in ("S2","S3"):
                np.testing.assert_allclose(row[key],2743/1798,atol=1e-13)
    write_csv(out/"redraw-exact-histories.csv",rows)
    result=[dict(P=k[0],**interval([r["delta"] for r in group])) for k,group in grouped(rows,("P",)).items()]
    write_csv(out/"redraw-exact-means.csv",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("tables",type=Path)
    a=p.parse_args()
    main(a.raw,a.tables)
