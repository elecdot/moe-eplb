"""Exhaust four-expert, two-copy layouts and score every two-hot demand exactly."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

from experiments.analyze import write_csv

DEVICES = range(4)
EXPERTS = range(4)
PAIRS = tuple(combinations(EXPERTS, 2))


def dispatch_by_enumeration(edge_a, edge_b):
    """Six equal tasks per active expert realize equal halves and optimal thirds."""
    peaks = []
    equal_peak = None
    for x, y in product(range(7), repeat=2):
        loads = [0] * 4
        for (left, right), share in ((edge_a, x), (edge_b, y)):
            loads[left] += share
            loads[right] += 6 - share
        peak = Fraction(max(loads), 3)  # 12 tasks spread across four devices.
        if x == y == 3:
            equal_peak = peak
        peaks.append(peak)
    return equal_peak, min(peaks)


def study(path):
    edges = tuple(combinations(DEVICES, 2))
    scores = {}
    for a, b in product(edges, repeat=2):
        overlap = len(set(a).intersection(b))
        equal, flexible = dispatch_by_enumeration(a, b)
        if (equal, flexible) != (1 + int(overlap > 0), Fraction(4, 4-overlap)):
            raise ValueError("Exhaustive dispatch disagrees with the overlap law")
        scores[a,b] = equal, flexible

    classes = defaultdict(list)
    for layout in product(edges, repeat=4):
        slots = Counter(rank for edge in layout for rank in edge)
        if any(slots[g] != 2 for g in DEVICES):
            continue
        overlaps = Counter(len(set(layout[a]).intersection(layout[b])) for a,b in PAIRS)
        equal, flexible = zip(*(scores[layout[a],layout[b]] for a,b in PAIRS))
        key = (overlaps[0], overlaps[1], overlaps[2], sum(equal)/6, sum(flexible)/6)
        classes[key].append(layout)
    rows = []
    for (none, one, both, equal, flexible), layouts in sorted(classes.items()):
        rows.append(dict(labeled_layouts=len(layouts), no_shared_rank=none, one_shared_rank=one,
                         two_shared_ranks=both, equal_B=str(equal), flexible_B=str(flexible),
                         representative=" ".join(f"{a}{b}" for a,b in layouts[0])))
    write_csv(path,rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    study(p.parse_args().csv)
