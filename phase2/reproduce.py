"""Repeat Phase II from tracked counts and compare all numerical artifacts."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def execute(*args):
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    subprocess.run([sys.executable,"-m",*map(str,args)],cwd=ROOT,env=env,check=True)


def same(a,b):
    if sha256(a.read_bytes()).digest()!=sha256(b.read_bytes()).digest():
        raise ValueError(f"Different output: {a} and {b}")


def directory_equal(a,b):
    files={p.name for p in a.iterdir() if p.is_file()}
    if files!={p.name for p in b.iterdir() if p.is_file()}:
        raise ValueError(f"File lists differ: {a} and {b}")
    for name in files:
        same(a/name,b/name)


def rebuild(out):
    out.mkdir(parents=True,exist_ok=False)
    raw,tables,discovery=out/"records",out/"tables",out/"discovery"
    raw.mkdir()
    tables.mkdir()
    execute("phase2.discovery",discovery)
    execute("phase2.two_hot",discovery/"two-hot.csv")
    execute("phase2.verify_discovery",discovery)
    directory_equal(discovery,HERE/"discovery")
    execute("phase2.solver",tables/"solver.csv")
    execute("phase2.forward","development",raw/"development.jsonl.gz")
    params=out/"parameters.json"
    execute("phase2.analysis","fit",raw/"development.jsonl.gz",params)
    same(params,HERE/"parameters.json")
    for ds in ("deepseek","sage"):
        execute("phase2.forward",ds,raw/(ds+".jsonl.gz"))
        execute("phase2.history_control","run",ds,raw/("history-"+ds+".jsonl.gz"),"--anchors",raw)
    execute("phase2.analysis","score",params,tables,raw/"deepseek.jsonl.gz",raw/"sage.jsonl.gz")
    execute("phase2.precision",raw,raw/"precision.jsonl.gz",tables)
    execute("phase2.check_forward",raw,tables)
    execute("phase2.history_control","summarize",raw,tables)
    execute("phase2.check_history_control",raw,tables)
    directory_equal(raw,HERE/"records")
    directory_equal(tables,HERE/"tables")
    execute("phase2.build","--tables",tables,"--discovery",discovery,"--output",out/"manuscript.pdf",
            "--figures",out/"figures")
    directory_equal(out/"figures",HERE/"figures")
    same(out/"manuscript.pdf",HERE/"manuscript.pdf")
    print("Rebuilt Phase II counts-to-paper evidence and verified all reference bytes.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path,help="New output directory")
    rebuild(p.parse_args().output.resolve())
