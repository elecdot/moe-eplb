"""Typeset the MLSys-format paper and emit its stand-alone vector figures."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from exhibits import load_tables, plots, tabulars

PAPER = Path(__file__).resolve().parent
FIGURES = ("recurrence","partitions","core-effects","migration","recorded-batches")


def main(tables, output, figures, work=None):
    # Stable PDF dates and trailer IDs allow checking a clean rebuild byte for byte.
    os.environ["SOURCE_DATE_EPOCH"] = "1795910400"
    os.environ["FORCE_SOURCE_DATE"] = "1"
    with tempfile.TemporaryDirectory() as temp:
        dest = work if work else Path(temp)
        dest.mkdir(parents=True,exist_ok=True)
        for name in ("manuscript.tex","references.bib"):
            shutil.copyfile(PAPER/name,dest/name)
        for name in ("mlsys2026.sty","mlsys2026.bst","fancyhdr.sty"):
            shutil.copyfile(PAPER/"mlsys"/name,dest/name)
        data=load_tables(tables)
        tabulars(data,dest)
        plots(data,dest)
        run=subprocess.run(["latexmk","-pdf","-interaction=nonstopmode","-halt-on-error","manuscript.tex"],
                           cwd=dest,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        if run.returncode:
            print(run.stdout[-8000:])
            raise SystemExit(run.returncode)
        log=(dest/"manuscript.log").read_text(errors="replace")
        bad=[line for line in log.splitlines() if "undefined references" in line or "undefined citations" in line
             or "Overfull \\hbox" in line or "Overfull \\vbox" in line or "Missing character:" in line]
        if bad:
            raise RuntimeError("Typesetting requires attention:\n"+"\n".join(bad))
        figures.mkdir(parents=True,exist_ok=True)
        for name in FIGURES:
            shutil.copyfile(dest/(name+".pdf"),figures/(name+".pdf"))
        output.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(dest/"manuscript.pdf",output)
        print(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables",type=Path,default=PAPER.parent/"results/tables")
    p.add_argument("--output",type=Path,default=PAPER/"moe-placement.pdf")
    p.add_argument("--figures",type=Path,default=PAPER.parent/"results/figures")
    p.add_argument("--work",type=Path,help="Retain TeX intermediates and logs in this directory")
    args=p.parse_args()
    main(args.tables,args.output,args.figures,args.work)
