"""Select confirmation requests by metadata and reconstruct the held-out count matrices."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "phase2/inputs/requests.json"
BASE = "https://huggingface.co/datasets/"
EC = "pachi33/ExpertCacheBenchmark/resolve/e57d183b4bf9f0b6bc083c7cf804843b4a7d60a0/"
PREFIX = "cascade_balanced_4k/router_results_uint8/"
SAGE = "carlosfelipe/moe-anywhere-routing-traces/resolve/323f524347d1239825a03e267a2bcb1e026aa5d9/e1-sage-a1.5.parquet"
SAGE_SHA = "8c324acacbb2863bd89f57d5e21b0b870042dd21071ea32a51fb79c134c8ba27"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def order(prefix, value):
    return sha256(f"replica-transfer/{prefix}/{value}".encode()).digest()


def select(manifest, sums, output):
    if digest(manifest) != "e48de1bd14f3e07bbd23649d57bf1ffb2f2610d3a377d2a4bdfaf472e0e96d44":
        raise ValueError("Unexpected complete-dataset manifest")
    if digest(sums) != "5566fa36a44bef27f2ec43cfb2121f082391973b352cfa360489ba6c90c480ec":
        raise ValueError("Unexpected producer checksum list")
    hashes = {p: s for s,p in (line.split(maxsplit=1) for line in sums.read_text().splitlines() if line.strip())}
    original = json.loads((ROOT/"inputs/routing/source.json").read_text())
    excluded = {r["sample"] for r in original["requests"]}
    families = defaultdict(dict)
    for r in sorted(json.loads(manifest.read_text())["requests"],key=lambda x:x["request_id"]):
        parent, family = r["metadata"]["sample_id"], r["metadata"]["task_type"]
        if parent not in excluded:
            families[family].setdefault(parent,r)
    chosen = []
    for family in ("agent","chat","coding_swe","math"):
        for parent in sorted(families[family], key=lambda x:order("select",x))[:80]:
            row = families[family][parent]
            p = PREFIX+row["route_file"]
            chosen.append(dict(parent=parent,id=row["request_id"],family=family,path=p,sha256=hashes[p]))
    chosen.sort(key=lambda x:order("batch",x["parent"]))
    if len({r["parent"] for r in chosen}) != 320 or excluded.intersection(r["parent"] for r in chosen):
        raise ValueError("Incomplete or overlapping confirmation cohort")
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(chosen,indent=2)+"\n")


def fetch_list(cache,output):
    cache.mkdir(parents=True,exist_ok=True)
    requests=json.loads(INDEX.read_text())
    items=[(BASE+EC+r["path"],cache/Path(r["path"]).name,r["sha256"]) for r in requests]
    items.append((BASE+SAGE,cache/"sage.parquet",SAGE_SHA))
    with output.open("w") as f:
        for url,path,checksum in items:
            if path.exists() and digest(path)==checksum:
                continue
            f.write(f'url = "{url}"\noutput = "{path.resolve()}"\n')


def counts(routes, layers, positions, k):
    groups = len(routes)//10
    tensor = np.zeros((groups,len(layers),positions,256),dtype=np.uint8)
    for i, route in enumerate(routes):
        if route.shape != (positions,len(layers),k) or route.min()<0 or route.max()>255:
            raise ValueError("Inconsistent route dimensions or expert ID range")
        if (np.diff(np.sort(route,axis=2),axis=2)==0).any():
            raise ValueError("Repeated expert within token")
        np.add.at(tensor[i//10],(np.arange(len(layers))[:,None,None],np.arange(positions)[None,:,None],
                                 route.transpose(1,0,2)),1)
    if not (tensor.sum(-1)==10*k).all() or tensor.max()>10:
        raise ValueError("Assignment conservation or capacity failed")
    return tensor


def aggregate(cache, output):
    import pyarrow.parquet as pq
    output.mkdir(parents=True,exist_ok=True)
    requests=json.loads(INDEX.read_text())
    layers=[3,22,42]
    routes=[]
    for r in requests:
        path=cache/Path(r["path"]).name
        if digest(path)!=r["sha256"]:
            raise ValueError(f"Corrupt input for {r['id']}")
        x=np.load(path,allow_pickle=False)
        if x.shape!=(512,43,6) or x.dtype!=np.uint8:
            raise ValueError("Unexpected DeepSeek array")
        routes.append(x[:,layers,:])
    np.savez_compressed(output/"deepseek.npz",counts=counts(routes,layers,512,6),layers=layers)
    file=cache/"sage.parquet"
    if digest(file)!=SAGE_SHA:
        raise ValueError("Corrupt Sage recording")
    layers=[0,19,39]
    table=pq.read_table(file,columns=["prompt_id","token_pos","layer","experts"],
                        filters=[("layer","in",layers)])
    pids=table.column("prompt_id").to_numpy()
    pos=table.column("token_pos").to_numpy()
    ls=table.column("layer").to_numpy()
    experts=np.asarray(table.column("experts").to_pylist(),dtype=int)
    by_prompt={}
    excluded=[]
    for pid in sorted(set(pids.tolist()),key=lambda j:order("sage",int(j))):
        mask=pids==pid
        observed=[np.sort(pos[mask & (ls==l)]) for l in layers]
        shared=set.intersection(*(set(v.tolist()) for v in observed))
        start=min(shared)+1 if shared else 0
        wanted=np.arange(start,start+256)
        if not all(v.size==len(np.unique(v)) and np.isin(wanted,v).all() for v in observed):
            excluded.append(int(pid))
            continue
        columns=[]
        for l in layers:
            rows=np.flatnonzero(mask & (ls==l))
            rows=rows[np.argsort(pos[rows])]
            columns.append(experts[rows[np.searchsorted(pos[rows],wanted)]])
        by_prompt[int(pid)]=np.stack(columns,axis=1)
    ids=list(by_prompt)[:len(by_prompt)//10*10]
    if len(ids)<10:
        raise ValueError("Insufficient complete Sage prompts")
    tensor=counts([by_prompt[i] for i in ids],layers,256,8)
    np.savez_compressed(output/"sage.npz",counts=tensor,layers=layers,prompt_ids=ids)
    print("DeepSeek",dict(Counter(r["family"] for r in requests)),"Sage eligible",len(by_prompt),
          "used",len(ids),"ineligible",excluded)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="command",required=True)
    p=subs.add_parser("select")
    p.add_argument("manifest",type=Path)
    p.add_argument("sums",type=Path)
    p.add_argument("output",type=Path)
    for name in ("fetch-list","aggregate"):
        p=subs.add_parser(name)
        p.add_argument("cache",type=Path)
        p.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.command=="select":
        select(args.manifest,args.sums,args.output)
    elif args.command=="fetch-list":
        fetch_list(args.cache,args.output)
    else:
        aggregate(args.cache,args.output)
