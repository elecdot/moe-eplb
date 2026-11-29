"""Freeze development regressions and report cohort-paired errors on held-out data."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.analyze import grouped, records, write_csv

FEATURES=["fit","previous","mean","flat","redraw"]
BASE=FEATURES[:-1]


def natural(row,h):
    ref=row["future"][str(h)]
    return float(np.mean(ref["MF"])-np.mean(ref["MM"]))


def train(rows,features,h):
    x=np.array([[r["features"][k] for k in features] for r in rows])
    y=np.array([natural(r,h) for r in rows])
    center=x.mean(0)
    scale=x.std(0)
    scale[scale<1e-12]=1.
    z=(x-center)/scale
    beta=np.linalg.solve(z.T@z/len(z)+.1*np.eye(z.shape[1]), z.T@(y-y.mean())/len(z))
    return dict(features=features,center=center.tolist(),scale=scale.tolist(),beta=beta.tolist(),
                intercept=float(y.mean()))


def fit(source,output):
    rows=list(records(source))
    if len(rows)!=180 or {r["dataset"] for r in rows}!={"development"}:
        raise ValueError("Fit must use only the 100 development requests")
    result={str(h):{"base":train(rows,BASE,h),"aug":train(rows,FEATURES,h)} for h in (8,64)}
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


def predict(model,features):
    z=(np.array([features[k] for k in model["features"]])-model["center"])/model["scale"]
    return float(model["intercept"]+z@model["beta"])


def interval(values):
    values=np.array(values,dtype=float)
    rng=np.random.default_rng(20261129)
    draws=rng.integers(len(values),size=(10000,len(values)))
    lo,hi=np.quantile(values[draws].mean(axis=1),[.025,.975])
    return dict(n=len(values),estimate=float(values.mean()),lo=float(lo),hi=float(hi))


def score(row,model,h):
    feat=row["features"]
    y=natural(row,h)
    future=row["future"][str(h)]
    ysym=float(np.mean(future["redraw"]))
    f0,f1=(predict(model[k],feat) for k in ("base","aug"))
    def regret(forecast):
        return (y if forecast<=0 else 0.)-min(y,0.)
    values=dict(natural=y,MF=float(np.mean(future["MF"])),MM=float(np.mean(future["MM"])),
                redraw=ysym,fit=feat["fit"],past_redraw=feat["redraw"],
                mse_base=(f0-y)**2,mse_aug=(f1-y)**2,
                mse_change=(f1-y)**2-(f0-y)**2,mae_base=abs(f0-y),mae_aug=abs(f1-y),
                regret_base=regret(f0),regret_aug=regret(f1),regret_always_MF=regret(-1),
                regret_always_MM=regret(1),sym_mae=abs(feat["redraw"]-ysym),
                flat_sym_mae=abs(feat["flat"]-ysym),fit_sym_mae=abs(feat["fit"]-ysym))
    values["sym_minus_flat_mae"]=values["sym_mae"]-values["flat_sym_mae"]
    values["sym_minus_fit_mae"]=values["sym_mae"]-values["fit_sym_mae"]
    if h==64:
        values["traded"]=float(np.mean([v["delta"] for v in row["trades"]]))
        values["trade_shift"]=values["traded"]-y
        values["moved_fraction"]=float(np.mean([v["moved"] for v in row["trades"]]))
    outcome=None if abs(y)<1e-12 else int(y<0)
    return values, (f0,f1,outcome)


def summarize(paths,parameters,out):
    out.mkdir(parents=True,exist_ok=True)
    fits=json.loads(parameters.read_text())
    units,details,summary=[],[],[]
    for path in paths:
        data=list(records(path))
        ds=data[0]["dataset"]
        if ds not in ("deepseek","sage"):
            raise ValueError("Unexpected confirmation corpus")
        groups=grouped(data,("batch",))
        if ds=="deepseek" and len(groups)!=32:
            raise ValueError("Missing DeepSeek groups")
        for h in (8,64):
            batch_values=[]
            for (b,),group in sorted(groups.items()):
                expected_layers=(0,19,39) if ds=="sage" else (3,22,42)
                expected_times=(128,192) if ds=="sage" else range(128,449,64)
                keys={(r["layer"],r["t"]) for r in group}
                if keys!={(l,t) for l in expected_layers for t in expected_times} or len(keys)!=len(group):
                    raise ValueError("Missing or duplicate decisions")
                observations=[]
                correctness={"base":[],"aug":[],"always_MF":[]}
                for r in group:
                    values,(f0,f1,outcome)=score(r,fits[str(h)],h)
                    observations.append(values)
                    details.append(dict(dataset=ds,batch=b,layer=r["layer"],t=r["t"],h=h,
                                        natural=values["natural"],redraw=values["redraw"],
                                        base_pred=f0,aug_pred=f1,features_redraw=r["features"]["redraw"]))
                    if outcome is not None:
                        correctness["base"].append(outcome==int(f0<=0))
                        correctness["aug"].append(outcome==int(f1<=0))
                        correctness["always_MF"].append(outcome==1)
                vals={k:float(np.mean([o[k] for o in observations])) for k in observations[0]}
                for name,v in correctness.items():
                    vals["accuracy_"+name]=float(np.mean(v)) if v else float("nan")
                batch_values.append(vals)
                for k,v in vals.items():
                    units.append(dict(dataset=ds,h=h,batch=b,metric=k,value=v))
            for k in batch_values[0]:
                values=[v[k] for v in batch_values if np.isfinite(v[k])]
                if values:
                    summary.append(dict(dataset=ds,h=h,metric=k,**interval(values)))
    write_csv(out/"decision-predictions.csv",details)
    write_csv(out/"batch-estimates.csv",units)
    write_csv(out/"confirmation.csv",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("fit")
    a.add_argument("development",type=Path)
    a.add_argument("parameters",type=Path)
    a=sub.add_parser("score")
    a.add_argument("parameters",type=Path)
    a.add_argument("output",type=Path)
    a.add_argument("records",type=Path,nargs="+")
    args=p.parse_args()
    if args.command=="fit":
        fit(args.development,args.parameters)
    else:
        summarize(args.records,args.parameters,args.output)
