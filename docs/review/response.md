# Internal review and author responses

Codex performed the study and authored the manuscript. A separate AI reviewer audited the methods, data and calculations. A second AI reviewer read the PDF without the code, manuscript source or authors’ notes. Reviews, numerical checks and revision decisions are preserved here. Course submission is the user's action.

| Issue raised | Revision or evidence |
| --- | --- |
| Changing cold-expert counts may change the greedy plan. An unconditional three-way crossover claim would be false. | Section 3 now derives the identity for the realized historical collision fraction. It reports the explicit 8/4 counterexample, the tie at the third placement decision, and actual layouts and device loads in the 8/0 example. Refit all three matchings for eight contrasts and checked the identity numerically. |
| A 32-slot independent redraw has an exact symmetry. The noisy single-redraw estimate alone obscures it. | Integrated over all 35,960 possible active four-subsets on each archived plan. The no-replication difference is exactly zero. At 40 slots the integrated full-minus-mean effect is +0.02605 across histories. Figure 1 distinguishes single-redraw estimates from the integrated estimates. |
| The contribution and title were broader than the evidence. | Named DeepInfer in the title, credited direct prior work on stepwise and correlation-aware placement, and elevated the within-release allocation/packing comparison. The text limits the crossover to the specified transition law and labels the hybrid analysis exploratory. |
| Synchronously aligning requests might create the useful correlations. | Added a second request permutation crossed with per-request position offsets at fixed occupancy. The four layer-22 effects range from −0.0125 to −0.0080. The paper describes shared requests, cropping and conditioning on the constructed batches. |
| A small balance change and large resident-slot turnover need units. | The paper gives the recorded change as approximately 0.147 assignment-equivalents on the busiest rank per step, alongside about 195 of 320 slots changed per update by either dynamic policy. It also reports integer-dispatch effects, offset variation and an optimal rank-relabeling bound. |
| Timing method, seed/batch units, rounding and navigation needed attention. | Identified the 32-expert CPU benchmark and the frozen strategy’s initial/cached path. Reported percentiles and bootstrap units explicitly, corrected rounded effects and included four-decimal intervals in the enlarged factorial table. Added running page numbers, repository identifiers and a rebuild command. Moved the migration legend and plotted the integrated redraw estimates. |

The technical reviewer accepted the scoped claims. The editor verified the final abstract, figure caption, bibliography and pagination and judged the released PDF ready for course submission.

[Initial technical review](technical-initial.md) · [Initial editorial review](editor-initial.md) · [Technical re-review](technical-final.md) · [Editorial re-review](editor-final.md) · [Reproduction checks](verification.md)
