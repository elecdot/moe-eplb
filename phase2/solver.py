"""Enumerate feasible fixed allocations and all historical minimizers before scoring futures."""
import argparse
from collections import Counter
from itertools import combinations, product
from pathlib import Path

import numpy as np
import torch

from experiments.analyze import write_csv
from experiments.core import load_policies

COUNTS = (2, 2, 2, 1, 1, 1)
G = 3
E = len(COUNTS)
C = sum(COUNTS)//G
PAIRS = tuple(combinations(range(E), 2))


def canonical(matrix):
    return tuple(sorted(tuple(int(x) for x in row) for row in matrix))


def layouts():
    def columns(r):
        return [(a,b,r-a-b) for a in range(r+1) for b in range(r-a+1)]
    candidates=set()
    for cols in product(*(columns(r) for r in COUNTS)):
        rows=tuple(zip(*cols))
        if all(sum(row)==C for row in rows):
            candidates.add(canonical(rows))
    return sorted(candidates)


def pack(upstream, x):
    ordered=torch.tensor([[0,1,2,3,4,5,0,1,2]],dtype=torch.int32)
    counts=torch.tensor([COUNTS],dtype=torch.int32)
    indices=upstream._batch_greedy_indices(torch.tensor(x,dtype=torch.float32).unsqueeze(1),
                                           ordered,counts,C)
    slots=ordered.gather(-1,indices)[0].numpy().reshape(G,C)
    return canonical([np.bincount(row,minlength=E) for row in slots])


def main(out):
    matrices=layouts()
    ids={key:i for i,key in enumerate(matrices)}
    shares2=np.asarray(matrices)*(2//np.array(COUNTS))
    partitions=[p for p in combinations(range(len(PAIRS)),3)
                if len(set(e for idx in p for e in PAIRS[idx]))==E]
    if len(partitions)!=15:
        raise ValueError("Incomplete historical matchings")
    torch.set_num_threads(1)
    upstream=load_policies()[0]["deepinfer"]
    rows=[]
    with torch.inference_mode():
        for low in (0,4):
            high=8
            x=np.full((len(PAIRS),E),low,dtype=int)
            for i,pair in enumerate(PAIRS):
                x[i,list(pair)]=high
            # Multiply all loads by two so ties and optima use only integer comparisons.
            peaks=(shares2@x.T).max(axis=1)
            norm=G/(2*(2*high+4*low))
            redraw=norm*peaks.mean(axis=1)
            for group, partition in enumerate(partitions):
                past=x[list(partition)]
                retained=norm*peaks[:,list(partition)].mean(axis=1)
                for rep in ("M","F"):
                    data=past if rep=="F" else np.repeat(past.mean(axis=0,keepdims=True),3,axis=0)
                    scores=(peaks[:,list(partition)].sum(axis=1) if rep=="F" else
                            (high+2*low)*shares2.sum(axis=2).max(axis=1))
                    optimal=np.flatnonzero(scores==scores.min())
                    greedy=ids[pack(upstream,data)]
                    for solver,index in (("greedy",greedy),("exact",int(optimal[0]))):
                        rows.append(dict(cold=low,partition=group,hot_pairs=" ".join(
                            f"{PAIRS[j][0]}{PAIRS[j][1]}" for j in partition),
                            input=rep,solver=solver,layout=index,total_layouts=len(matrices),
                            historical_optima=len(optimal),train_B=norm*scores[index]/3,
                            training_gap=norm*(scores[index]-scores.min())/3,
                            retained_B=retained[index],redraw_B=redraw[index],
                            best_retained=retained.min(),best_redraw=redraw.min(),
                            tied_retained_min=retained[optimal].min(),tied_retained_max=retained[optimal].max(),
                            tied_redraw_min=redraw[optimal].min(),tied_redraw_max=redraw[optimal].max()))
    write_csv(out,rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    main(p.parse_args().csv)
