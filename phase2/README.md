# When does a placement learned from old expert loads survive a change of partners?

## Scope agreed on 29 November 2026

This is an independent research project on branch `research/replica-layout-transfer`, based on `90f6308`. The seven-page Phase I PDF is a course reference for the user's own later work on the course version, including its byline. December 6 is the course deadline. Phase II has its own question, evidence and manuscript. Scientific direction and routine execution are delegated to Codex.

The intended contribution is an explanation a reader can use to judge a new layout or a change of workload. The open question is which features of a fixed-budget replica placement convert step-level load history into a benefit on future steps, and which features create a penalty when previously co-busy experts separate. DeepInfer supplies one way to generate two different plans. The claim should name its dispatch assumptions, withstand an independently constructed layout or planner, and make a falsifiable statement about data held out from its design.

## First diagnostic on previously observed data

Recorded before opening the new crossed cells. The known discovery sample is the 32 Phase I grouped histories with 32 experts, four ranks and budgets of 32 or 40 slots. We already know the native Full-minus-Mean contrasts under exact independent regrouping are zero and +0.02605. Reusing these histories is exploratory.

1. Cross mean and stepwise inputs to replica allocation and packing. Require both native diagonals to reproduce every archived slot ID and the retained and exact-redraw endpoint scores. The no-extra-copy case is a control for the allocation intervention.
2. Evaluate the same plans on every retained hot group and integrate over all 35,960 four-expert future hot subsets. Always report both single-stage changes relative to mean/mean and their interaction. Histories are the sampling units.
3. Under exchangeable future loads, measure each plan's maximum expected rank load and the increment from taking the maximum separately on each step. Their sum reconstructs the expected peak. These components may move in opposite directions. They diagnose a layout's exposure to average demand and to fluctuating demand.

## Criteria for a second manuscript

- State a proposition about placement or attainable load with its domain, proof and a counterexample to extending it. Compile or solve small cases independently and compare a released greedy plan with a controlled alternative. Distinguish information discarded by an input representation from information the planning algorithm fails to exploit.
- Use the first diagnostic to choose a mechanism, then freeze the comparison, predictor or bound, failure criterion, data partition and unit of analysis before accessing the confirmation outcomes. Test a genuinely new workload condition and disjoint recorded requests grouped by original sample identity. A claim across models requires a separate model. Re-groupings of the original 100 requests remain discovery data.
- Report the sign, magnitude and limits of the mechanism, including conditions where it vanishes or changes direction. If the effect is explained by a specific tie convention, or disappears on new data, narrow the claim accordingly. An online selector is a separate research decision if a signal computed strictly before placement has demonstrated predictive value.
- Deliver a separate workshop-style manuscript, reproducible configurations and evidence, and independent review with recorded revisions. Existing CPU resources and public data support the initial work. A paid or restricted resource, external submission and final authorship can be decided if the research reaches that point.

The source evidence for the starting question is in the [Phase I redraw results](../results/tables/redraw-exact-histories.csv) and [study protocol](../docs/04-study-protocol.md).
