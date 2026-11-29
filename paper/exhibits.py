"""Build paper tables and stand-alone vector plots directly from the analysis CSVs."""
import csv
from pathlib import Path
import subprocess


NAMES = {"uniform":"Uniform", "fixed":"Fixed", "alternating":"Alternating", "burst":"Burst", "migration":"Migration"}
PLOT_PREAMBLE = r"""
\documentclass[tikz,border=2pt]{standalone}
\pdftrailerid{}
\usepackage{times,amsmath,pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.17}
\definecolor{blue}{HTML}{216388}
\definecolor{orange}{HTML}{A75818}
\definecolor{green}{HTML}{16786B}
\definecolor{slate}{HTML}{58636D}
\definecolor{pale}{HTML}{A6B6C0}
\pgfplotsset{every axis/.append style={width=8.3cm,height=5.15cm,
  axis line style={black!48},tick style={black!45},axis lines=left,
  tick align=outside,tick label style={font=\small},label style={font=\small},
  title style={font=\normalsize},scaled ticks=false,grid style={black!10},
  legend style={draw=none,fill=none,font=\scriptsize,cells={anchor=west}},
  ticklabel style={/pgf/number format/fixed,/pgf/number format/fixed zerofill=false}}}
\begin{document}
\begin{tikzpicture}
"""
PLOT_END = "\\end{tikzpicture}\n\\end{document}\n"
BR = r" \\"
def load_tables(path):
    return {p.stem:list(csv.DictReader(p.open())) for p in path.glob("*.csv")}


def select(rows, **fields):
    return [r for r in rows if all(r[k] == str(v) for k,v in fields.items())]


def one(rows, **fields):
    chosen = select(rows, **fields)
    if len(chosen) != 1:
        raise ValueError(f"Expected one row for {fields}, found {len(chosen)}")
    return chosen[0]


def val(row, field, digits=3, signed=False):
    number = round(float(row[field]),digits)
    number = 0.0 if number == 0 else number
    return f"{number:+.{digits}f}" if signed else f"{number:.{digits}f}"


def ci(row, digits=4):
    return rf"\({val(row,'estimate',digits)}\;[{val(row,'lo',digits)},\,{val(row,'hi',digits)}]\)"


def tabulars(tables, out):
    means, con = tables["means"], tables["contrasts"]
    def body(name, rows):
        (out/(name+".tex")).write_text((BR+"\n").join(" & ".join(row) for row in rows)+"\n")
    core=[]
    for s,label in NAMES.items():
        query = dict(suite="core",scenario=s)
        vs = [val(one(means,**query,strategy=k),"mean_B",4) for k in ("S0","S1","S2","S3")]
        diffs = [r"\("+val(one(con,**query,contrast=k),"estimate",4)+r"\)" for k in ("S1-S0","S2-S1")]
        core.append([label,*vs,*diffs,ci(one(con,**query,contrast="S2-S3"))])
    body("core-table",core)
    sensitivity=[]
    for suite,H,P in [("budget",32,32),("core",32,40),("budget",32,48),("history",8,40),("history",128,40)]:
        cells=[val(one(means,suite=suite,scenario=s,H=H,P=P,strategy=k),"mean_B",4)
               for s in ("fixed","migration") for k in ("S2","S3")]
        sensitivity.append([str(P),str(H),*cells])
    body("sensitivity-table",sensitivity)
    routes=[]
    for suite,b,l in [("routes",10,3),("routes",10,22),("routes",10,42),("routes-layer-mean",10,0),("routes",20,22)]:
        query=dict(suite=suite,batch=b,layer=l)
        values=[val(one(means,**query,strategy=k),"mean_B",4) for k in ("S0","S1","S2","S3")]
        moves=[val(one(means,**query,strategy=k),"mean_C_over_P",3) for k in ("S2","S3")]
        routes.append([str(b), str(l) if l else "Layer mean", *values,ci(one(con,**query,contrast="S2-S3")),*moves])
    body("routes-table",routes)
    if "factorial-effects" in tables:
        fact=[]
        for key,eff,name in [("MM",None,"Neither (mean/mean)"),("FM","replication","Allocation only"),
                             ("MF","packing","Packing only"),("FF","total","Both inputs"),(None,"interaction","Interaction")]:
            cells=[name]
            for suite in ("core","routes"):
                rows=select(tables["factorial-cells"],suite=suite)
                absolute=f"{sum(float(r[key]) for r in rows)/len(rows):.4f}" if key else r"\textemdash"
                delta=ci(one(tables["factorial-effects"],suite=suite,effect=eff),4) if eff else r"\textemdash"
                cells.extend([absolute,delta])
            fact.append(cells)
        body("factorial-table",fact)


def points(coords):
    return " ".join(f"({float(x):.8f},{float(y):.8f})" for x,y in coords)


def plot(options, coords):
    return "\\addplot["+options+"] coordinates {"+points(coords)+"};\n"


def h_interval(row, y, color="blue"):
    lo,m,hi = (float(row[k]) for k in ("lo","estimate","hi"))
    return (plot(f"{color},line width=1.3pt,mark=none",[(lo,y),(hi,y)])+
            plot(f"only marks,{color},mark=*,mark size=2.1pt",[(m,y)]))


def plots(t, out):
    def build(name, content):
        (out/(name+".tex")).write_text(PLOT_PREAMBLE+content+PLOT_END)
        subprocess.run(["pdflatex","-interaction=nonstopmode","-halt-on-error",name+".tex"],
                       cwd=out,stdout=subprocess.DEVNULL,check=True)
    a=r"""\begin{axis}[xmin=0,xmax=1,ymin=-0.37,ymax=0.20,xtick={0,0.333333,0.666667,1},
xticklabels={0,{1/3},{2/3},1},ytick={-0.333333,-0.166667,0,0.166667},yticklabels={{$-1/3$},{$-1/6$},0,{$1/6$}},
xlabel={Probability of retaining the hot pairing, $q$},ylabel={Full minus mean $\Delta B$},ymajorgrids]"""
    exact=t["exact"]
    same=[float(r["delta"]) for r in exact if r["future"]==r["unit"]]
    switch=[float(r["delta"]) for r in exact if r["future"]!=r["unit"]]
    endpoint=sum(switch)/len(switch),sum(same)/len(same)
    a+=plot("slate,densely dashed,mark=none",[(0,0),(1,0)])
    a+=plot("blue,line width=1.5pt,mark=*,mark size=2pt",[(0,endpoint[0]),(1/3,(2*endpoint[0]+endpoint[1])/3),(1,endpoint[1])])
    a+=r"\end{axis}"
    build("recurrence",a)
    g=r"""\begin{axis}[xmin=-0.58,xmax=0.13,ymin=-0.6,ymax=3.65,xtick={-0.5,-0.3,-0.1,0,0.1},ytick={0,1,2,3},
yticklabels={Redrawn 40,Redrawn 32,Retained 40,Retained 32},xlabel={Full minus mean $\Delta B$},xmajorgrids]"""
    g+=plot("slate,densely dashed,mark=none",[(0,-.6),(0,3.65)])
    for y,(f,p) in enumerate([("redrawn",40),("redrawn",32),("retained",40),("retained",32)]):
        g+=h_interval(one(t["group-contrasts"],P=p,future=f),y,"orange" if f=="redrawn" else "blue")
        if f=="redrawn":
            exact=one(t["redraw-exact-means"],P=p)
            g+=plot("only marks,slate,mark=diamond*,mark options={fill=white},mark size=3pt",[(exact["estimate"],y-.23)])
    build("partitions",g+r"\end{axis}")
    f=r"""\begin{axis}[xmin=-0.225,xmax=0.034,ymin=-.6,ymax=4.6,xtick={-0.20,-0.15,-0.10,-0.05,0},ytick={0,1,2,3,4},
yticklabels={Migration,Burst,Alternating,Fixed,Uniform},xlabel={Full minus mean $\Delta B$},xmajorgrids]"""
    f+=plot("slate,densely dashed,mark=none",[(0,-.6),(0,4.6)])
    for y,s in enumerate(reversed(NAMES)):
        query=dict(suite="core",scenario=s,contrast="S2-S3")
        draws=select(t["paired-observations"],**query)
        f+=plot("only marks,pale,mark=*,mark size=1.25pt",[(v["delta"],y+(i-4.5)*.050) for i,v in enumerate(draws)])
        f+=h_interval(one(t["contrasts"],**query),y)
    build("core-effects",f+r"\end{axis}")
    a=r"""\begin{axis}[xmin=-24,xmax=80,ymin=1,ymax=1.68,xtick={-16,0,16,32,48,64,80},ytick={1,1.2,1.4,1.6},
xlabel={Steps relative to hotspot switch},ylabel={Mean peak/mean load $B$},ymajorgrids,
legend style={draw=none,at={(.5,1.02)},anchor=south,font=\scriptsize},legend columns=4]"""
    a+=plot("slate,densely dotted,forget plot",[(0,1),(0,1.66)])
    for s,style,label in [("S0","slate,densely dashed","Frozen"),("S1","green,dashdotted","EPLB"),("S2","blue,solid","Full"),("S3","orange,dashed","Mean")]:
        items=select(t["timeline"],scenario="migration",strategy=s)
        coords=[(int(v["relative_step"])-32,float(v["mean_B"])) for v in items if -24<=int(v["relative_step"])-32<=80]
        a+=plot(f"const plot,{style},line width=1.05pt,mark=none",coords)
        a+="\\addlegendentry{"+label+"}\n"
    build("migration",a+r"\end{axis}")
    z=r"""\begin{axis}[xmin=0.87,xmax=3.13,xtick={1,2,3},xticklabels={3,22,42},
xlabel={Routed layer},ylabel={Full minus mean $\Delta B$},ymajorgrids]"""
    z+=plot("slate,densely dashed",[(.9,0),(3.1,0)])
    for unit in range(10):
        coords=[(i+1,one(t["paired-observations"],suite="routes",batch=10,layer=l,unit=unit,contrast="S2-S3")["delta"]) for i,l in enumerate((3,22,42))]
        z+=plot("pale,mark=*,mark size=.9pt,line width=.5pt",coords)
    z+=plot("blue,line width=1.65pt,mark=*,mark size=2pt",[(i+1,one(t["contrasts"],suite="routes",batch=10,layer=l,contrast="S2-S3")["estimate"]) for i,l in enumerate((3,22,42))])
    build("recorded-batches",z+r"\end{axis}")
