"""Verify the crossed discovery scores using integer-valued rank loads and subset counts."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import gzip
import json
from math import comb, isclose, lcm
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "phase2/discovery"


def exact_scores(slots, groups, high, low):
    n = sum(map(len, groups))
    ranks = 4
    capacity = len(slots) // ranks
    copies = Counter(slots)
    common = lcm(*copies.values())
    shares = [[0] * ranks for _ in range(n)]
    for slot, expert in enumerate(slots):
        shares[expert][slot // capacity] += common // copies[expert]
    base = tuple(low * sum(column[g] for column in shares) for g in range(ranks))
    hot_count = len(groups[0])
    total = common * (n*low + hot_count*(high-low))

    def peak(added):
        return max(b + (high-low)*v for b,v in zip(base,added))

    # Compress equal subset sums. Each distinct subset of experts still counts once.
    histograms = [Counter() for _ in range(hot_count + 1)]
    histograms[0][(0,) * ranks] = 1
    for column in shares:
        for k in range(hot_count, 0, -1):
            for previous, frequency in histograms[k-1].items():
                new = tuple(x+y for x,y in zip(previous,column))
                histograms[k][new] += frequency
    draws = comb(n,hot_count)
    if sum(histograms[-1].values()) != draws:
        raise ValueError("Invalid number of equally weighted hot subsets")
    all_peaks = sum(peak(state)*freq for state,freq in histograms[-1].items())
    retained_peaks = sum(peak(tuple(map(sum,zip(*(shares[e] for e in group))))) for group in groups)
    return (Fraction(ranks*retained_peaks, total*len(groups)),
            Fraction(ranks*all_peaks, total*draws))


def main(data=DATA):
    config = json.loads((ROOT/"configs/study-v1.json").read_text())["pairing"]
    with gzip.open(ROOT/"results/reference/pairing.jsonl.gz", "rt") as stream:
        groups = {(r["P"],r["unit"]):r["past_partition"]
                  for r in map(json.loads,stream) if r["suite"]=="groups"}
    with (data/"cells.csv").open() as stream:
        cells = {(int(r["P"]),int(r["seed"]),r["cell"],r["condition"]):float(r["mean_B"])
                 for r in csv.DictReader(stream)}
    layouts = json.loads((data/"layouts.json").read_text())
    verified = set()
    for r in layouts:
        key = (r["P"],r["seed"])
        scores = exact_scores(r["slots"],groups[key],config["high"],config["low"])
        for condition, fraction in zip(("retained","redrawn"),scores):
            index = (*key,r["cell"],condition)
            if not isclose(cells[index],float(fraction),abs_tol=1e-12,rel_tol=0):
                raise ValueError(f"Independent score differs for {index}")
            verified.add(index)
    if len(layouts)!=256 or len(verified)!=512 or verified!=set(cells):
        raise ValueError("Incomplete independent verification")
    print("Verified 256 layouts and 512 scores with exact integer subset aggregation.")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path,nargs="?",default=DATA)
    main(p.parse_args().directory)
