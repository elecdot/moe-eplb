"""Higher-precision permutation estimates and the paired two-future ambiguity bound."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.analyze import records, write_csv
from experiments.study import archive
from phase2.analysis import FEATURES, interval, natural, predict, train
from phase2.forward import FILES


def weights(slots):
    slots=np.array(slots)
    copies=np.bincount(slots,minlength=256)
    return np.stack([np.bincount(g,minlength=256)/copies for g in np.split(slots,4)])


def gap_samples(x,full,mean,rng,n):
    maps=np.vstack((full,mean)).T
    # Permute the weights rather than gathering all tokens for each permutation.
    order=np.stack([np.argsort(rng.permutation(256)) for _ in range(n)])
    columns=np.ascontiguousarray(maps[order].transpose(1,0,2).reshape(256,-1))
    peaks=(x@columns).reshape(len(x),n,2,4).max(-1)
    return (4*(peaks[:,:,0]-peaks[:,:,1])/x.sum(axis=-1)[:,None]).mean(0)


def main(raw,output,tables):
    data={}
    with archive(output) as append:
        for di,(ds,path) in enumerate(FILES.items()):
            all_rows=list(records(raw/f"{ds}.jsonl.gz"))
            data[ds]=all_rows
            with np.load(path,allow_pickle=False) as stored:
                x=stored["counts"]
                layers=stored["layers"].tolist()
            for i,row in enumerate(all_rows):
                b,l,t=row["batch"],row["layer"],row["t"]
                source=x[b,layers.index(l)].astype(float)
                f,m=[weights(row["slots"][k]) for k in ("MF","MM")]
                def rng(k):
                    return np.random.default_rng(np.random.SeedSequence([20261129,di,b,l,t,k]))
                if i==0:
                    np.testing.assert_allclose(gap_samples(source[t-32:t],f,m,rng(1),32),
                                               row["fit_permutations"],atol=1e-12,rtol=0)
                p=gap_samples(source[t-32:t],f,m,rng(2512),512)
                y=gap_samples(source[t:t+64],f,m,rng(3512),512)
                append(dict(dataset=ds,batch=b,layer=l,t=t,prior=p.tolist(),future=y.tolist()))
                row["prior32"]=row["features"]["redraw"]
                row["features"]["redraw"]=p.mean()
                row["redraw512"]=y.mean()
                row["se512"]=p.std(ddof=1)/np.sqrt(512)
    base=train(data["development"],FEATURES[:-1],64)
    aug=train(data["development"],FEATURES,64)
    results=[]
    for ds in FILES:
        features=np.array([r["features"]["redraw"] for r in data[ds]])
        errors=np.array([r["se512"] for r in data[ds]])
        print(ds,"512 feature SD / RMS MCSE",np.std(features,ddof=1),np.sqrt(np.mean(errors**2)))
        if ds=="development":
            continue
        cohort=defaultdict(list)
        for r in data[ds]:
            f=r["features"]
            y=natural(r,64)
            ysym=r["redraw512"]
            b0,b1=predict(base,f),predict(aug,f)
            altered=np.array([v["delta"] for v in r["trades"]])
            diffs=altered-y
            flip=((y>1e-12)&(altered< -1e-12))|((y< -1e-12)&(altered>1e-12))
            primary_sym=float(np.mean(r["future"]["64"]["redraw"]))
            cohort[r["batch"]].append(dict(mse_change=(y-b1)**2-(y-b0)**2,
                stress_mae=abs(f["redraw"]-ysym),stress_minus_flat_mae=abs(f["redraw"]-ysym)-abs(f["flat"]-ysym),
                stress_zero_mae=abs(ysym),stress_minus_zero_mae=abs(f["redraw"]-ysym)-abs(ysym),
                stress_zero_mae32=abs(primary_sym),
                stress_minus_zero_mae32=abs(r["prior32"]-primary_sym)-abs(primary_sym),
                natural_constant_mse=(y-base["intercept"])**2,
                chose_MF=float(b1<=0),natural_ambiguity_mae=np.abs(diffs).mean()/2,
                natural_ambiguity_mse=(diffs**2).mean()/4,
                paired_flip=flip.mean(),paired_minimum_regret=np.mean(flip*np.minimum(abs(y),np.abs(altered)))/2,
                feature_mc_variance=r["se512"]**2))
        for name in next(iter(cohort.values()))[0]:
            values=[np.mean([v[name] for v in samples]) for samples in cohort.values()]
            results.append(dict(dataset=ds,metric=name,**interval(values)))
    write_csv(tables/"sensitivity.csv",results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("records",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("tables",type=Path)
    a=p.parse_args()
    main(a.records,a.output,a.tables)
