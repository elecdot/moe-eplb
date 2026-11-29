"""Check two batch assignments crossed with two synthetic decode clocks after review."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.analyze import grouped, interval, records, write_csv
from experiments.audit import placement, check_block
from experiments.core import ROOT, load_policies
from experiments.study import archive, forward


def prepare(cache,path):
    source=json.loads((ROOT/"inputs/routing/source.json").read_text())
    requests=sorted(source["requests"],key=lambda r:r["id"])
    routes=[]
    for item in requests:
        file=cache/Path(item["path"]).name
        if hashlib.sha256(file.read_bytes()).hexdigest()!=item["sha256"]:
            raise ValueError(f"Invalid source for {item['id']}")
        routes.append(np.load(file,allow_pickle=False)[:,22,:])
    x=np.stack(routes)
    orders=[np.random.default_rng(seed).permutation(100) for seed in (20261129,20261130)]
    offsets=np.random.default_rng(90011).integers(0,33,size=100)
    counts=np.zeros((2,2,10,480,256),dtype=np.uint8)
    for o,order in enumerate(orders):
        for clock in (0,1):
            for i,member in enumerate(order):
                start=clock*offsets[member]
                selected=x[member,start:start+480]
                np.add.at(counts[o,clock,i//10],(np.arange(480)[:,None],selected),1)
    with np.load(ROOT/"inputs/routing/counts.npz",allow_pickle=False) as original:
        np.testing.assert_array_equal(counts[0,0],original["counts"][:,1,:480])
    if not (counts.sum(-1)==60).all():
        raise ValueError("Invalid assignment count")
    np.savez_compressed(path,counts=counts,orders=np.array(orders),offsets=offsets)


def run(path,output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    modules,_=load_policies()
    with np.load(path,allow_pickle=False) as stored:
        all_counts=stored["counts"]
    with torch.inference_mode(),archive(output) as append:
        for o,groups in enumerate(all_counts):
            for clock,data in enumerate(groups):
                for unit,trace in enumerate(data):
                    forward(modules,append,lambda _:None,"decode",unit,torch.from_numpy(trace),
                            32,8,4,320,("S2","S3"),suite="schedule",order=o,offsets=clock,layer=22,batch=10)


def summarize(path,out):
    values=[]
    for r in records(path):
        x=np.array(r["trace"],dtype=int)
        row={k:r[k] for k in ("order","offsets","unit")}
        for s,v in r["policies"].items():
            for t,_,end,_,slots in v["updates"]:
                m=placement(slots,4,256,320)
                check_block(x[t:end],m,v["loads"][t-32:end-32],v["B"][t-32:end-32])
            row[s]=np.mean(v["B"])
        values.append(dict(**row,delta=row["S2"]-row["S3"]))
    write_csv(out/"schedule-batches.csv",values)
    summaries=[dict(order=o,offsets=c,**interval([v["delta"] for v in group]))
               for (o,c),group in grouped(values,("order","offsets")).items()]
    write_csv(out/"schedule-means.csv",summaries)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="stage",required=True)
    cfg=sub.add_parser("prepare")
    cfg.add_argument("cache",type=Path)
    cfg.add_argument("counts",type=Path)
    cfg=sub.add_parser("run")
    cfg.add_argument("counts",type=Path)
    cfg.add_argument("archive",type=Path)
    cfg=sub.add_parser("summarize")
    cfg.add_argument("archive",type=Path)
    cfg.add_argument("tables",type=Path)
    a=p.parse_args()
    if a.stage=="prepare": prepare(a.cache,a.counts)
    elif a.stage=="run": run(a.counts,a.archive)
    else: summarize(a.archive,a.tables)
