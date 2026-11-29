# Which stage buys balance on the old partners and pays for it on new ones?

## Crossed inputs on the Phase I discovery sample

The two letters in a cell specify the history passed to the allocator and the packer, in that order. F supplies the step vectors. M repeats their per-expert means. The frozen allocator returns an ordered list of replicas. Changing only the packer input therefore holds every expert's replica count and the list order fixed. All 128 native maps across the two budgets exactly matched the Phase I archive. The two crossed cells were new. The planning comparison was recorded in commit `28bee79` before computing them. [Plans](discovery/layouts.json) · [Paired effects and intervals](discovery/effects.csv)

The entries below are changes in future peak-to-mean rank load, relative to MM, at 40 slots. Lower is better. Each row averages 32 historical partitions. The redraw scores integrate over every four-expert hot set for each fitted layout.

| Future partners | Allocation only (FM) | Packing only (MF) | Interaction | Both (FF) |
| --- | ---: | ---: | ---: | ---: |
| Retained | −0.03056 | −0.39465 | +0.02620 | −0.39901 |
| Independently redrawn | +0.01664 | +0.02876 | −0.01934 | +0.02605 |

The packing-only contrast goes from −0.39465 to +0.02876 with the **same ordered replicas**. Its descriptive paired 95% intervals are [−0.42590, −0.36401] and [+0.02498, +0.03280]. Under independent redraw, giving both stages the step vectors offsets part of the two single-stage penalties. At 32 slots, the allocation-only and interaction contrasts are exactly zero. The packing-only contrast is −0.47266 for retained groups and exactly zero in expectation under redraw. These are interventions on one released planner and one previously examined workload family.

For a layout let \(w_{ge}=m_{ge}/r_e\). Under the symmetric redraw, the mean demand for each expert is the same. Its mean-input peak is \(G\max_g\sum_e w_{ge}/E\). Averaging stepwise maxima adds a nonnegative term by convexity. At 40 slots, MM has mean-input peak 1 for all 32 histories. In **12 histories** MF also has mean-input peak 1, so both candidates balance flat work exactly. MF still incurs a larger exact-redraw peak in every one of these histories, by 0.03059 on average. Equal flat-load exposure is insufficient to explain this difference. One observable clue is that MM spreads all copies of each duplicated expert across distinct ranks in every history. MF puts at least two copies of an expert on one rank in 29 of the 32 histories. This observation motivates controlled alternatives and does not, by itself, identify their causal contribution. [Cell scores](discovery/cells.csv) · [Native and crossed slots](discovery/layouts.json)

## A small exact boundary case for a layout explanation

Take four devices and four experts. Each expert has two replicas on distinct devices and each device holds two slots. Two different experts receive equal positive demand, the others zero. Choose the hot pair uniformly among six possibilities. All feasible placements have the same per-expert copy counts, capacities and rank loads under flat demand. No two replicas of one expert share a rank.

More generally, let each of the two active experts have \(r\) distinct resident devices in a system of \(G\) ranks. Let \(o\) be the number of devices they share. Each active expert receives one divisible unit of work. Under equal splitting, the peak-to-mean ratio is
\[
B_{\mathrm{equal}}=\frac{G}{2r}\big(1+\mathbf 1\{o>0\}\big).
\]
Each occupied rank sees either one contribution of \(1/r\) or two. If the dispatcher can instead allocate each expert's work anywhere among its own replicas after seeing demand,
\[
B_{\mathrm{optimal}}=\frac{G}{2r-o}.
\]
The union of resident ranks bounds the minimum peak by \(2/(2r-o)\) in units of work. Assign that amount to each exclusive rank and half that amount from each expert to each shared rank. This reaches the bound and conserves both experts' demands.

| Four-expert layout | Shared ranks for the six hot pairs | Mean B, equal split | Mean B, best split |
| --- | --- | ---: | ---: |
| Two groups with identical replica locations within each group | 0, 0, 0, 0, 2, 2 | 4/3 | 4/3 |
| Four experts on the edges of a four-rank cycle | 0, 0, 1, 1, 1, 1 | 5/3 | 11/9 |

Concentrating overlap on fewer expert pairs favors the grouped layout with equal splitting. Flexible splitting can make use of three distinct ranks when adjacent cycle edges become hot, reversing the ranking. All 90 feasible labeled layouts and all six hot pairs were checked. The independent scoring uses six unit assignments per active expert, enough to realize the optimal halves and thirds exactly. This is an assumption check for the direction of future claims. The Phase I mixed-replication, four-hot case and a natural decode window require their own evidence. Replica-set overlap and clustered versus cyclic placements have a substantial literature. [Exact enumeration](discovery/two-hot.csv) · [Primary-source positioning](prior-art.md)

## Rebuild

From the repository root, with the Phase I locked environment, use an unused output directory.

```bash
.venv/bin/python -m phase2.discovery artifacts/phase2-check
.venv/bin/python -m phase2.two_hot artifacts/phase2-check/two-hot.csv
python3 -m phase2.verify_discovery
```

The independent verifier reconstructs rational rank loads from the physical slots. A dynamic program counts four-subsets with the same integer rank contributions. It verifies all 512 scores across 256 layouts against the stored cells.
