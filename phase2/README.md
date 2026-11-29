# When does a placement learned from old expert loads survive a change of partners?

**[Workshop 修订稿（PDF）](manuscript.pdf)** · [历史侧对照结果](history-control-results.md) · [可复现源码](reproduce.py) · [评审与核验](verification.md)

**第二阶段目标**　在固定每个专家副本数的前提下，解释为什么具有相同专家负载边际和每步负载分布的两个未来，仍会偏好不同的设备放置。用有适用条件的理论命题、精确求解和未见请求上的独立检验区分信息缺失、求解误差与真实可预测性，形成可复现的 Workshop 手稿。第一阶段七页 PDF 供用户另行处理课程版本。第二阶段的正式署名和外部投稿另行决定。

在新的 DeepSeek 与 Sage 路由中，保留每个专家负载直方图、每个时间步的负载多重集，只重排部分同时发生的任务，分别使 768/2,304 和 46/168 个自然窗口与扰动窗口的配对改变了两套布局的优劣顺序。这是人为干预下的结果。冻结的历史指标在主要数据集上未改善自然窗口预测。研究稿分别给出这两项结论的证据及适用范围。

评审后追加的对照把交换移至规划之前。固定原始均值分配器给出的同一有序副本列表，在同一自然未来上，重排历史相对原始历史使平均峰均比增加了 0.00436（DeepSeek）和 0.00838（Sage）。该分析复用上述已查看的语料。补充协议在生成这些新布局前以提交 `0c261c2` 固定。[三臂汇总](tables/history-summary.csv) · [历史侧协议](history-control-protocol.md)

## Scope agreed on 29 November 2026

The initial independent research draft is archived at `9d51e9d` on branch `research/replica-layout-transfer`. The post-review revision is on `research/history-side-control`. The seven-page Phase I PDF at `90f6308` is a course reference for the user's own later work on the course version, including its byline. December 6 is the course deadline. Phase II has its own question, evidence and manuscript. Scientific direction and routine execution are delegated to Codex.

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

## Read the evidence

| Location | Evidence |
| --- | --- |
| [Discovery results and proof](early-findings.md) · [Prior art](prior-art.md) | Frozen allocation--packing crossing, exact regrouping risks, two hot experts under two dispatchers, and earlier replicated-storage and MoE work. |
| [Exact fixed-allocation solver](tables/solver.csv) | All 70 feasible layouts up to rank labels, 15 possible matchings, historical optimization gaps, future headroom and tied optima. |
| [Confirmation design](confirmation.md) · [Request IDs](inputs/requests.json) · [Frozen fits](parameters.json) | Published protocols and selected disjoint parents. Numeric traces and request membership are sufficient to repeat the forward experiment. |
| [Primary results](tables/confirmation.csv) · [Per-batch results](tables/batch-estimates.csv) | Fixed-allocation packing effects, forecast errors, regret, marginal-preserving trades and label-shuffle controls. |
| [Sensitivity design](precision-check.md) · [Sensitivity results](tables/sensitivity.csv) | 512-draw refits, reviewer-requested zero baseline, real window-pair reversals and the artificial two-branch decision bound. |
| [Historical intervention](history-control-results.md) · [Decision-level checks](tables/history-decisions.csv) | Repacked original, traded and repeated-mean histories on identical natural futures, with trade masks, paired batch effects and rank-label matching. |
| [Raw decision records](records) · [Vector figures](figures) | Exact maps, past features and permutation draws, both candidates' forward step scores, and randomized-control differences. |

## Reproduce the study

From the repository root, use the Phase I locked Python 3.12 environment. The PDF uses the bundled MLSys conference style and a neutral draft byline. It builds with TeX Live, latexmk, BibTeX and PGFPlots.

```bash
uv sync --frozen
.venv/bin/python -m phase2.reproduce artifacts/phase2-run-001
```

Use an unused output directory. The command repeats planning on the development and held-out inputs, refits the frozen models, recomputes exact and simulation-based controls, independently verifies slots and intervals, and compares the regenerated evidence, figures and PDF to the reference bytes. Exact bytes are checked on the locked reference platform. To typeset the existing results alone, use `python3 -m phase2.build`. From a clean checkout, the main repeat uses the tracked inputs and runs offline after dependencies are installed.

The release file lists can be checked at the repository root with `sha256sum --quiet -c results/SHA256SUMS` and `sha256sum --quiet -c phase2/SHA256SUMS`.

### Optional upstream input reconstruction

The recorded-route input archives were reconstructed from 320 individually hashed DeepSeek request arrays and one SHA-256-verified Sage recording. Rebuilding these aggregates from source also needs PyArrow 23.0.1 to read the Sage Parquet. The fetch list contains only missing or corrupt source files.

```bash
.venv/bin/python -m phase2.inputs fetch-list artifacts/phase2/raw artifacts/phase2/download.cfg
test ! -s artifacts/phase2/download.cfg || curl --fail --location --silent --show-error --retry 3 --parallel --parallel-max 12 --config artifacts/phase2/download.cfg
uv run --with pyarrow==23.0.1 python -m phase2.inputs aggregate artifacts/phase2/raw artifacts/phase2-input-rebuild
cmp artifacts/phase2-input-rebuild/deepseek.npz phase2/inputs/deepseek.npz
cmp artifacts/phase2-input-rebuild/sage.npz phase2/inputs/sage.npz
```

The original selection can be recreated with `python -m phase2.inputs select MANIFEST SHA256SUMS OUTPUT`. Use the producer's `cascade_balanced_4k/router_results_uint8/benchmark.json` and root `SHA256SUMS` at the fixed [DeepSeek data revision](https://huggingface.co/datasets/pachi33/ExpertCacheBenchmark/tree/e57d183b4bf9f0b6bc083c7cf804843b4a7d60a0). The external replication uses the [Sage E1 recording](https://huggingface.co/datasets/carlosfelipe/moe-anywhere-routing-traces/tree/323f524347d1239825a03e267a2bcb1e026aa5d9).
