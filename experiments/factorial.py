"""Cross the replication and packing inputs of the released DeepInfer policy."""
import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.analyze import grouped, interval, records, write_csv
from experiments.audit import check_block, placement, require
from experiments.core import load_policies
from experiments.study import archive


def variants(upstream, history, G, P):
    H,E = history.shape
    full = history.float().unsqueeze(1)
    mean = full.mean(0, keepdim=True).repeat(H,1,1)
    inputs = {"F":full, "M":mean}
    for allocator, counts_input in inputs.items():
        # Local capacity one selects the original release's allocation-only branch.
        ordered, _, counts = upstream.rebalance_experts_global(counts_input, P, 1)
        for packer, vectors in inputs.items():
            ids = upstream._batch_greedy_indices(vectors, ordered, counts, P//G)
            slots = ordered.gather(-1,ids)[0].tolist()
            m = placement(slots,G,E,P)
            np.testing.assert_array_equal(m.sum(0),counts[0].numpy())
            yield allocator+packer,slots,m


def generate(raw, output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    upstream = load_policies()[0]["deepinfer"]
    with torch.inference_mode(), archive(output) as append:
        for suite in ("core","routes"):
            for r in records(raw/f"{suite}.jsonl.gz"):
                if suite=="core" and r["scenario"]!="alternating":
                    continue
                if suite=="routes" and r["batch"]!=10:
                    continue
                H, G, P = r["H"], r["G"], r["P"]
                x=np.array(r["trace"],dtype=np.int64)
                outputs={k:{"slots":[],"B":[]} for k in ("FF","FM","MF","MM")}
                for i,t in enumerate(range(H,len(x),r["R"])):
                    end=min(t+r["R"],len(x))
                    history=torch.from_numpy(x[t-H:t])
                    for key,slots,m in variants(upstream, history, G, P):
                        loads=(x[t:end]/m.sum(0))@m.T
                        B=G*loads.max(1)/x[t:end].sum(1)
                        if key in ("FF","MM"):
                            ref=r["policies"]["S2" if key=="FF" else "S3"]
                            require(slots==ref["updates"][i][4], "Native map reproduction failed")
                            check_block(x[t:end],m,ref["loads"][t-H:end-H],ref["B"][t-H:end-H])
                        outputs[key]["slots"].append(slots)
                        outputs[key]["B"].extend(B.tolist())
                append(dict(suite=suite, unit=r["unit"], layer=r.get("layer",0), cells=outputs))
            print(f"Crossed allocations and packing for {suite}",flush=True)


def summarize(path,out):
    trials=[]
    for r in records(path):
        vals={k:np.mean(v["B"]) for k,v in r["cells"].items()}
        trials.append(dict(suite=r["suite"],unit=r["unit"],layer=r["layer"],**vals))
    write_csv(out/"factorial-cells.csv",trials)
    summaries=[]
    for (suite,),suite_rows in grouped(trials,("suite",)).items():
        units=[]
        for _,rows in grouped(suite_rows,("unit",)).items():
            v={k:np.mean([r[k] for r in rows]) for k in ("FF","FM","MF","MM")}
            units.append(dict(replication=v["FM"]-v["MM"], packing=v["MF"]-v["MM"],
                              interaction=v["FF"]-v["FM"]-v["MF"]+v["MM"], total=v["FF"]-v["MM"]))
        for effect in units[0]:
            summaries.append(dict(suite=suite,effect=effect,**interval([u[effect] for u in units])))
    write_csv(out/"factorial-effects.csv",summaries)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("tables",type=Path)
    p.add_argument("--summarize-only",action="store_true")
    args=p.parse_args()
    if not args.summarize_only:
        generate(args.raw,args.output)
    summarize(args.output,args.tables)
