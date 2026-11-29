# Historical-input control for the workshop revision

Locked before computing the traded-history layouts. This is a review-requested follow-up on the previously analyzed cohorts. The original study and its historical results are available at `9d51e9d`. The revision question was recorded at `3b991ed`.

## Question and estimand

At fixed per-expert copy counts, ordered replica list and packing implementation, does fitting the original joint arrangement of a 32-step history yield lower modeled peak-to-mean device load on the next 64 natural steps than fitting a partially rearranged version of that history?

Use the stored DeepSeek counts (320 requests, 32 disjoint batches, layers 3/22/42, six decision times starting at 128 every 64 steps) and Sage counts (70 prompts, seven batches, layers 0/19/39, decision times 128 and 192). Keep 256 experts, four ranks, 320 slots, the original request/position alignment and equal fractional splitting. The natural future is the recorded, unmodified window within the constructed batch.

For each decision at t:

1. Compute the original historical mean from [t−32,t). Pass the repeated mean once to the released mean-input allocation path. Reuse the returned ordered physical replicas and logical counts in every call to the released greedy packer.
2. Pack the original history (O), its repeated means (M), and four independently traded copies of the same original history (T). Use the existing singleton trade. Each copy draws 64 row pairs and exchanges equally many (1,0) and (0,1) columns, taking half the smaller set rounded up. Fix the PCG64 SeedSequence to [20261129, 22401, corpus, batch, layer, t, draw], with corpus 0 for DeepSeek and 1 for Sage and draw in 0–3.
3. Score each layout on the same [t,t+64) without passing future counts into planning. Check O and M against the previously archived physical slot maps and natural step scores. Store the common ordered list, the two anchors, each traded layout and the change mask that reconstructs its fitting input. Check capacity, copy counts, exact per-expert count histograms, per-step count multisets and the locations of counts greater than one.

The primary contrast is mean future B for the four T plans minus future B for O. Positive values favor retaining the original historical arrangement. Report all three arm means, this contrast and a descriptive marginal 95% percentile interval. Also report T−M, O−M and T−O when both layouts are scored on the original fitting window. The latter is an in-sample diagnostic. First average the four trades within decision, then average decisions and layers within each disjoint batch. Resample batches 10,000 times with PCG64 seed 20261129, separately for each corpus, using the existing Phase II interval routine. These intervals condition on the sampled trades and the study's grouping.

## Manipulation checks and stopping rule

Report moved historical assignment mass as half L1 divided by total assignments. Also record the relative change in pair co-activity counts: across unordered expert pairs count the number of historical rows where both were positive. Divide half the L1 difference of the two pair-count tables by the original total pair co-activities. This total is conserved by the row multiset constraint.

Compare each T layout with O after optimally relabeling the four ranks. Match logical expert multiplicities, ignoring within-rank slot order. Report the fraction with any remaining difference and the minimum fraction of slots that would differ under the best label matching. These compare counterfactual plans at a single time.

Interpret the sign and uncertainty of the same primary contrast on both corpora. A weak input change, equivalent layouts, and changed layouts with inconclusive natural scores correspond to different findings. The intervention alters a particular part of historical dependence and keeps all cells above one fixed. Comparisons concern this planner at this strength. Report the primary readout once, including a reversed or inconclusive result, and integrate it into the revised manuscript.
