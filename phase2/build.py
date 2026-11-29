"""Build independent workshop tables, vector figures and manuscript from Phase II estimates."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from paper.exhibits import PLOT_END, PLOT_PREAMBLE, plot

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def one(records, **where):
    matches=[r for r in records if all(r[k]==str(v) for k,v in where.items())]
    if len(matches)!=1:
        raise ValueError(f"Expected single result for {where}")
    return matches[0]


def fmt(x,places=4):
    x=round(float(x),places)
    return f"{x if x else 0.0:.{places}f}"


def interval(row,scale=1.,places=4):
    v=[fmt(scale*float(row[k]),places) for k in ("estimate","lo","hi")]
    return rf"\({v[0]}\;[{v[1]},\,{v[2]}]\)"


def results_table(file, lines):
    file.write_text((" \\\\\n").join(" & ".join(r) for r in lines)+"\n")


def tables(tdir,discovery,work):
    summary=rows(tdir/"confirmation.csv")
    history=rows(tdir/"history-summary.csv")
    cross=rows(discovery/"effects.csv")
    lines=[]
    for cond in ("retained","redrawn"):
        for b in (32,40):
            vals=[float(one(cross,P=b,condition=cond,effect=e)["estimate"]) for e in ("allocation","packing","interaction","joint")]
            lines.append([str(b),cond.capitalize(),*[rf"\({fmt(x,5)}\)" for x in vals]])
    results_table(work/"cross.tex",lines)
    labels={"deepseek":"DeepSeek","sage":"Sage"}
    primary=[]; prediction=[]; stress=[]
    for ds,name in labels.items():
        def get(metric,h=64):
            return one(summary,dataset=ds,h=h,metric=metric)
        est=lambda m,h=64:fmt(get(m,h)["estimate"])
        for h in (64,8):
            prediction.append([name,str(h),fmt(1e4*float(get("mse_base",h)["estimate"]),3),
                               fmt(1e4*float(get("mse_aug",h)["estimate"]),3),
                               interval(get("mse_change",h),1e4,3),
                               *[fmt(100*float(get(k,h)["estimate"]),1) for k in
                                 ("accuracy_base","accuracy_aug","accuracy_always_MF")]])
        traded=one(history,dataset=ds,metric="traded_B")
        history_effect=one(history,dataset=ds,metric="traded_minus_original")
        primary.append([name,str(get("natural")["n"]),est("MM"),est("MF"),fmt(traded["estimate"]),
                        interval(history_effect),interval(get("trade_shift"))])
        stress.append([name,est("past_redraw"),est("redraw"),est("sym_mae"),est("flat_sym_mae"),est("fit_sym_mae")])
    results_table(work/"natural.tex",primary)
    results_table(work/"forecast.tex",prediction)
    results_table(work/"stress.tex",stress)


def figures(tdir,work):
    units=rows(tdir/"batch-estimates.csv")
    for ds,name in (("deepseek","DeepSeek"),("sage","Sage")):
        selected=[r for r in units if r["dataset"]==ds and r["h"]=="64"]
        by_key={(int(r["batch"]),r["metric"]):float(r["value"]) for r in selected}
        groups=sorted(set(k[0] for k in by_key))
        a=r"""\begin{axis}[width=7.3cm,height=4.8cm,xmin=.7,xmax=3.3,xtick={1,2,3},ymin=-.045,ymax=.009,ytick={-.04,-.03,-.02,-.01,0},
xticklabels={Natural,Traded,Relabeled},ymajorgrids,
ylabel={Stepwise minus mean packing $\Delta B$},title={MODEL},title style={font=\small\bfseries}]""".replace("MODEL",name)
        a+=plot("slate,densely dashed",[(.75,0),(3.25,0)])
        metrics=("natural","traded","redraw")
        for b in groups:
            a+=plot("pale,mark=*,mark size=.7pt,line width=.4pt",[(j+1,by_key[b,m]) for j,m in enumerate(metrics)])
        a+=plot("blue,mark=*,line width=1.5pt,mark size=2pt",[(j+1,sum(by_key[b,m] for b in groups)/len(groups)) for j,m in enumerate(metrics)])
        document=PLOT_PREAMBLE+a+r"\end{axis}"+PLOT_END
        stem=f"transfer-{ds}"
        (work/(stem+".tex")).write_text(document)
        compile_tex(work,["pdflatex","-interaction=nonstopmode","-halt-on-error",stem+".tex"])


def compile_tex(work,cmd):
    result=subprocess.run(cmd,cwd=work,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if result.returncode:
        print(result.stdout[-5000:])
        raise SystemExit(result.returncode)


def build(tdir,discovery,output,figdir,work=None):
    os.environ.update(SOURCE_DATE_EPOCH="1795910400",FORCE_SOURCE_DATE="1")
    with tempfile.TemporaryDirectory() as temp:
        work=work or Path(temp)
        work.mkdir(parents=True,exist_ok=True)
        for s in ("mlsys2026.sty","mlsys2026.bst","fancyhdr.sty"):
            shutil.copyfile(ROOT/"paper/mlsys"/s,work/s)
        shutil.copyfile(HERE/"manuscript.tex",work/"manuscript.tex")
        (work/"references.bib").write_text((ROOT/"paper/references.bib").read_text()+"\n"+(HERE/"references.bib").read_text())
        tables(tdir,discovery,work)
        figures(tdir,work)
        compile_tex(work,["latexmk","-pdf","-interaction=nonstopmode","-halt-on-error","manuscript.tex"])
        log=(work/"manuscript.log").read_text(errors="replace")
        defects=[s for s in log.splitlines() if "Overfull \\hbox" in s or "Overfull \\vbox" in s or
                 "undefined references" in s or "undefined citations" in s or "Missing character:" in s]
        if defects:
            raise ValueError("\n".join(defects))
        output.parent.mkdir(parents=True,exist_ok=True)
        figdir.mkdir(parents=True,exist_ok=True)
        for name in ("transfer-deepseek","transfer-sage"):
            shutil.copyfile(work/(name+".pdf"),figdir/(name+".pdf"))
        shutil.copyfile(work/"manuscript.pdf",output)
        print(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables",type=Path,default=HERE/"tables")
    p.add_argument("--discovery",type=Path,default=HERE/"discovery")
    p.add_argument("--output",type=Path,default=HERE/"manuscript.pdf")
    p.add_argument("--figures",type=Path,default=HERE/"figures")
    p.add_argument("--work",type=Path)
    a=p.parse_args()
    build(a.tables,a.discovery,a.output,a.figures,a.work)
