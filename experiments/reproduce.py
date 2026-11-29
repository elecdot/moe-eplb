"""Rebuild the paper and detailed estimates, optionally repeating all planner calls."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results/reference"


def execute(*args):
    subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)


def same(left,right):
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if digest(left) != digest(right):
        raise ValueError(f"Reproduction differs: {left} and {right}")


def rebuild(out,rerun):
    out.mkdir(parents=True,exist_ok=False)
    tables=out/"tables"
    tables.mkdir()
    raw=REFERENCE
    factorial=ROOT/"results/factorial.jsonl.gz"
    schedule=ROOT/"results/schedules.jsonl.gz"
    if rerun:
        raw=out/"raw"
        execute("-m","experiments.study",raw)
        execute("-m","experiments.audit",raw,"--compare",REFERENCE)
        factorial=out/factorial.name
        execute("-m","experiments.factorial",raw,factorial,tables)
        same(factorial,ROOT/"results"/factorial.name)
        schedule=out/schedule.name
        execute("-m","experiments.schedule_check","run",ROOT/"inputs/routing/schedule-counts.npz",schedule)
        same(schedule,ROOT/"results"/schedule.name)
    else:
        execute("-m","experiments.audit",raw)
        execute("-m","experiments.factorial",raw,factorial,tables,"--summarize-only")
    execute("-m","experiments.analyze",raw,tables)
    execute("-m","experiments.dispatch_checks",raw,tables)
    execute("-m","experiments.pair_contrast",tables/"pair-contrast.csv")
    execute("-m","experiments.redraw_exact",raw,tables)
    execute("-m","experiments.schedule_check","summarize",schedule,tables)
    table_names={p.name for p in (ROOT/"results/tables").glob("*.csv")}
    if {p.name for p in tables.glob("*.csv")} != table_names:
        raise ValueError("Rebuilt table list differs from published table list")
    for name in table_names:
        if not (rerun and name=="timing.csv"):
            same(tables/name,ROOT/"results/tables"/name)
    execute(ROOT/"paper/build.py","--tables",tables,"--figures",out/"figures","--output",out/"moe-placement.pdf")
    print("All published scientific estimates matched. Rebuilt manuscript:",out/"moe-placement.pdf")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path,help="A new output directory")
    parser.add_argument("--rerun",action="store_true",help="Repeat the formal experiments and the exploratory policy runs")
    args=parser.parse_args()
    rebuild(args.output.resolve(),args.rerun)
