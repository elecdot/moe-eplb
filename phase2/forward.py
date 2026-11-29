"""Collect strictly past predictors and future outcomes for the frozen layout comparison."""
import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.core import ROOT, load_policies
from experiments.factorial import variants
from experiments.study import archive

FILES = {"development": ROOT/"inputs/routing/counts.npz",
         "deepseek": ROOT/"phase2/inputs/deepseek.npz",
         "sage": ROOT/"phase2/inputs/sage.npz"}


def peak(x, shares):
    loads=x@shares.T
    return shares.shape[0]*loads.max(axis=-1)/x.sum(axis=-1)


def permutation_gaps(x, full, mean, rng):
    orders=np.stack([rng.permutation(x.shape[1]) for _ in range(32)])
    relabeled=x[:,orders].transpose(1,0,2)
    return (peak(relabeled,full)-peak(relabeled,mean)).mean(axis=1)


def trade(x,rng):
    modified=x.copy()
    for _ in range(2*len(x)):
        i,j=rng.choice(len(x),size=2,replace=False)
        a,b=modified[i],modified[j]
        left=np.flatnonzero((a==1)&(b==0))
        right=np.flatnonzero((b==1)&(a==0))
        n=(min(len(left),len(right))+1)//2
        if n:
            lidx=rng.choice(left,size=n,replace=False)
            ridx=rng.choice(right,size=n,replace=False)
            a[lidx],b[lidx]=0,1
            a[ridx],b[ridx]=1,0
    np.testing.assert_array_equal(x.sum(axis=1),modified.sum(axis=1))
    np.testing.assert_array_equal(np.sort(x,axis=0),np.sort(modified,axis=0))
    np.testing.assert_array_equal(x[x>1],modified[x>1])
    return modified


def observe(upstream, ds, batch, layer, t, x):
    past=x[t-32:t]
    previous=x[t-64:t-32]
    cells={}
    for key,slots,m in variants(upstream,torch.from_numpy(past),4,320):
        if key in ("MF","MM"):
            cells[key]=(slots,m)
    np.testing.assert_array_equal(cells["MF"][1].sum(axis=0),cells["MM"][1].sum(axis=0))
    full,mean=[cells[key][1]/cells[key][1].sum(axis=0) for key in ("MF","MM")]
    def gap(data):
        return np.mean(peak(data,full)-peak(data,mean))
    def rng(kind):
        return np.random.default_rng(np.random.SeedSequence([20261129,list(FILES).index(ds),batch,layer,t,kind]))
    fit_perms=permutation_gaps(past,full,mean,rng(1))
    features=dict(fit=gap(past), previous=gap(previous), mean=gap(past.mean(axis=0)),
                  flat=gap(np.ones(past.shape[1])), redraw=float(fit_perms.mean()))
    record=dict(dataset=ds,batch=batch,layer=layer,t=t,features=features,
                fit_permutations=fit_perms.tolist(),slots={key:value[0] for key,value in cells.items()},
                future={})
    for h in (8,64):
        y=x[t:t+h]
        if len(y)!=h:
            raise ValueError("Incomplete future window")
        record["future"][str(h)]=dict(MF=peak(y,full).tolist(),MM=peak(y,mean).tolist(),
            redraw=permutation_gaps(y,full,mean,rng(100+h)).tolist())
    y=x[t:t+64]
    perturb=[]
    for repeat in range(4):
        alt=trade(y,rng(1000+repeat))
        perturb.append(dict(delta=gap(alt),moved=float(np.abs(alt-y).sum()/(2*y.sum()))))
    record["trades"]=perturb
    return record


def main(ds,output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    upstream=load_policies()[0]["deepinfer"]
    with np.load(FILES[ds],allow_pickle=False) as f:
        counts,layers=f["counts"],f["layers"]
    if counts.shape[1:]!=(3,256 if ds=="sage" else 512,256):
        raise ValueError("Unexpected shape")
    if not (counts.sum(axis=-1)==(80 if ds=="sage" else 60)).all():
        raise ValueError("Invalid per-step assignment count")
    output.parent.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode(),archive(output) as append:
        for b,group in enumerate(counts):
            for i,layer in enumerate(layers.tolist()):
                x=group[i].astype(np.int64)
                for t in range(128,len(x)-63,64):
                    append(observe(upstream,ds,b,layer,t,x))
    print(ds,counts.shape,"complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",choices=list(FILES))
    p.add_argument("output",type=Path)
    a=p.parse_args()
    main(a.dataset,a.output)
