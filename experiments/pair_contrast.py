"""Refit the four-expert example as cold-expert traffic increases (review follow-up)."""
import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.analyze import write_csv
from experiments.core import decide, evaluate, load_policies
from experiments.study import partition_block


def main(path):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    policies,_=load_policies()
    matches=[[[0,1],[2,3]],[[0,2],[1,3]],[[0,3],[1,2]]]
    rows=[]
    with torch.inference_mode():
        for low in (0,1,2,3,4,5,6,7):
            vals=[]
            collisions=[]
            for h,groups in enumerate(matches):
                hist=partition_block(groups,[0,1]*16,8,low)
                plans=[decide(policies,s,hist,2,4) for s in ("S2","S3")]
                hot_layout=set(plans[0].phy2log[0,:2].tolist())
                collisions.append(any(hot_layout==set(pair) for pair in groups))
                for f,test in enumerate(matches):
                    future=partition_block(test,[1,0]*4,8,low)
                    b=[float(evaluate(future,p)[1].mean()) for p in plans]
                    vals.append((f==h,b[0]-b[1]))
                    rows.append(dict(high=8,low=low,past=h,future=f,full_B=b[0],mean_B=b[1],
                                     full_slots=" ".join(map(str,plans[0].phy2log[0].tolist())),
                                     mean_slots=" ".join(map(str,plans[1].phy2log[0].tolist()))))
            a=np.mean(collisions)
            for q in (0,1/3,.5,1):
                observed=sum(d*(q/3 if same else (1-q)/6) for same,d in vals)
                prediction=(8-low)/(8+low)*(1-3*a)*(1-3*q)/6
                np.testing.assert_allclose(observed,prediction,atol=1e-14)
    write_csv(path,rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    main(p.parse_args().csv)
