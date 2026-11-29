# Final editorial re-review

Internal AI review of the seven-page PDF titled *Stepwise Load History for MoE Expert Placement in DeepInfer*. I read the revised manuscript and inspected all seven rendered pages. The reviewed PDF has SHA-256 prefix `675517ed0097`.

**Verdict — ready for course submission with minor copyedits.** The revision resolves the issues that led to my initial major-revision judgment. It shows how a placement changed, how much that mattered on later routing decisions, and how much of the observed difference the packer recovered with replica counts held fixed. The title identifies the implementation. The revised first page gives the recorded packing-only and joint effects side by side.

## Evidence and interpretation

- **Pages 2–3.** A reader can now reconstruct the four-expert example. The mean-input planner colocates experts 0 and 2. The full-history planner separates them. When both are busy, the devices receive 16 and 0 assignments under the first layout, and 8 and 8 under the second. Switching the busy pair to 0 and 1 reverses the outcomes. The explanation of the (8, 4) control also checks out. Both candidate devices give a summed partial peak of 24, and the greedy tie determines where expert 2 lands. The recurrence threshold and the implementation’s ability to exploit it are now distinguishable.
- **Pages 4–6.** The recorded improvement is expressible in physical counts under the assumed dispatch model. Multiplying 0.0098 by 60/4 gives about 0.147 assignment-equivalents per busiest device per step. Both policies change about 195 slots per replan. A second grouping and position offsets retain the sign at layer 22, with differences from −0.0125 to −0.0080. The paper specifies that these arms reuse the same requests and hold batch occupancy fixed. The conditional interpretation is appropriate. A claim about service latency would still require execution and movement measurements.
- **Pages 6–7.** Table 4 gives all four stage combinations and enough precision to check the decomposition. On recorded routes, the −0.0006 allocation change, −0.0081 packing change and −0.0011 interaction sum to −0.0098. The text identifies the stage experiment as a follow-up to the main comparison. The package name, revision identifiers and build entry point on p. 7 give a reader with the companion materials a route to the implementation.

## Figures, tables and copy

- **Page 4.** The open diamonds in Figure 1 are visible beneath the redraw estimates. One lies on zero, and the 40-slot diamond lies to its right. The figure now agrees with the enumeration on p. 3. One small caption edit would help. Say “filled circles” when describing the sampled estimates and their intervals, and identify the 40-slot integrated estimate’s uncertainty as variation over fitted histories.
- **Pages 5 and 7.** Figure 2’s migration legend sits above the curves. Figure 3 retains legible axes and the individual batch trajectories. Table 3 and its discussion now both report −0.0077 at batch size twenty. Table 4 uses the full page width, and its interval bounds are easy to read. The running page numbers help locate all of these results.
- **Page 1.** The abstract’s “by retaining …, by scoring …” construction is awkward. “We fit DeepInfer to observed per-step counts or repeated per-expert means, then score both placements on identical future assignments under equal sharing” would also put the modeling assumption in the abstract.

The remaining edits concern phrasing and caption precision. The evidence supports the manuscript’s claim about future modeled device work in these workloads.

## Final PDF spot-check

I checked the text and rendered pages of the final file. On p. 1 the abstract now names the two planner inputs and says both layouts are scored by modeled busiest-device load on the same future steps. On p. 4 the Figure 1 caption identifies the filled circles, assigns the bootstrap intervals to the 32 sampled draws, and explains that the open diamonds average over every possible future hot set for the same layouts. Both edits read clearly at page size. The manuscript is ready for course submission.

Verified final PDF SHA-256 `f18223f74ea448e9834ca4520275ea7e503f43eb4135f6f6f2f76c50b065d37d`.

## Delivered PDF pagination check

The delivered PDF has seven pages. I inspected the rendered seventh page and verified that the final entry, Zhao et al.’s CRAFT paper, includes the complete proceedings citation and URL above the bottom margin. The embedded link contains the full proceedings URL. The shortened reproducibility paragraph still gives the protocol and runner revisions, build command and replay option. This seven-page file is ready for course submission.

Verified delivered PDF SHA-256 `dfdebcb841f1d295f6e0f78eeea6994ee6b26c573a02972781a324a98f1166c3`.
