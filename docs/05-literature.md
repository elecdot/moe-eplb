# Prior evidence on transferring expert-load history to a future placement

Reviewed 29 November 2026. The closest precedent is 3D-MoE. It already compares step-resolved and coarse historical loads on later traces using the same form of max-to-mean imbalance. The contribution available here is narrower. Under a fixed replica budget, how much does retaining the historical rows change the *same released planner's* future load, when does the effect change sign, and how much of the placement changes? [3D-MoE, §§III-C, IV-B and V-B](https://arxiv.org/html/2610.26991v1) · [Frozen protocol](../configs/core-v1.json)

## Closest comparisons

| Work | Evidence and relationship to this study |
| --- | --- |
| Huang et al., NeurIPS 2024 | Their mean-load greedy placement and Pearson anti-correlation placement use the same number of experts per GPU. The first half of the activation data supplies the plan and the second half supplies the evaluation. They report maximum and average per-batch maximum device share. Anti-correlation helped on the machine-translation decoder, where the mean-based policy was weaker. This establishes both a correlation-aware placement baseline and a forward evaluation precedent. [§§6–7 and Fig. 14](https://proceedings.neurips.cc/paper_files/paper/2024/file/98bf3b8505c611ac21055dd9d355c66e-Paper-Conference.pdf) |
| Pan et al., 3D-MoE, arXiv 2026 | An offline optimization groups experts using per-step decode counts. Its first objective sums the difference between the most and least loaded groups at each step. The paper compares the resulting plan with a coarse-history baseline on later windows, held-out datasets and an abrupt code-to-math switch. Its hardware design adds local collaboration and cost-aware remapping. Thus both stepwise complementarity and its transfer across workload changes have direct prior evidence. [Eqs. 1–4 and Figs. 6, 9](https://arxiv.org/html/2610.26991v1) |
| Yu et al., ISCA 2026 | Their GPU case study uses each expert's prefill frequency to remap or duplicate experts for decode. The duplication experiment grants one extra slot per GPU, splits tokens evenly across copies, and measures expert computation time on eight H100s. Their released files preserve each request's token order. Any batching across requests in a replay requires its own schedule. [§VI and Algorithm 2](https://arxiv.org/html/2510.05497v5#S6) · [Authors' trace schema](https://huggingface.co/datasets/core12345/MoE_expert_selection_trace) |
| Li et al., Relief, arXiv 2026 | Relief chooses a split among existing replicas using the current decode step's counts. A separate control grants periodic re-placement and a frozen split access to the upcoming window. Its loss of benefit over short windows gives direct evidence on staleness. Its spatial utilization equals the reciprocal of our per-step ratio for identical device loads. Its effective utilization also charges solver latency. [§II-B–C, Eq. 1 and Fig. 3](https://arxiv.org/html/2611.11402v1#S2) |
| Xu et al., arXiv 2026 | Task-Aware Coactivation Grouping uses task-conditioned pairs of experts selected by the *same token* to save communication. Counts aggregated over one step can show two experts peaking together even when different tokens selected them. The two observables support different placement objectives. [Method and shift experiments](https://arxiv.org/abs/2606.01007) |

## What the comparison holds fixed

DeepSeek-V3 describes periodic replication of experts from online load statistics. EPLB accepts a load estimate and packs replicas. DeepInfer exposes a distinct greedy allocator and packer whose placement objective sums the busiest rank's load over historical steps. A public Learn DeepInfer lesson already illustrates a history/future split, equal sharing, future max-to-mean load and a hotspot shift. CRAFT allocates a memory budget across layers according to replication benefit. EasyBalance schedules work across layers while keeping the expert mapping fixed. [DeepSeek-V3 §3.4](https://arxiv.org/html/2412.19437v2#S3.SS4) · [EPLB code](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py) · [DeepInfer code](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/eplb/policy.py) · [Lesson S12](https://learn-deepinfer.github.io/en/s12/) · [CRAFT](https://proceedings.mlsys.org/paper_files/paper/2026/hash/3a7f9e485845dac27423375c934cb4db-Abstract-Conference.html) · [EasyBalance](https://proceedings.mlr.press/v306/wu26o.html)

At each update the within-DeepInfer contrast replaces every history row with the same per-expert mean. It fixes the planner, history shape, total physical copies, per-device capacity, update times and future assignments. Replica counts *per expert* and their placement may both change. The contrast removes dispersion and joint peaks together. The historical objective is invariant to a common row permutation in exact arithmetic. A matched-marginal hand example demonstrates the role of coincident peaks. [Pinned source review](02-g0-source-review.md) · [G0 mechanism checks](03-g0-preexperiment.md) · [Core protocol](../configs/core-v1.json)

The primary effect is the paired trajectory difference in future mean per-step peak-to-mean device load under equal splitting. The secondary measures are the trajectory's 95th percentile and the fraction of physical slots added to devices at a replan, ignoring slot order within a device. They quantify imbalance and placement changes. GPU timing, communication and migration cost require independent measurements. The novelty claim rests on conditional effects for this planner and these workloads. [System model and metric definitions](01-research-charter.md) · [Frozen analysis](../configs/core-v1.json)

## Citation records

```bibtex
@inproceedings{huang2024efficient,
  author={Haiyang Huang and Newsha Ardalani and Anna Sun and Liu Ke and Hsien-Hsin S. Lee and Shruti Bhosale and Carole-Jean Wu and Benjamin Lee},
  title={Toward Efficient Inference for Mixture of Experts},
  booktitle={Advances in Neural Information Processing Systems}, volume={37}, pages={84033--84059}, year={2024},
  doi={10.52202/079017-2670}, url={https://doi.org/10.52202/079017-2670}}
@misc{pan2026complementarity,
  author={Yudong Pan and Lian Liu and Shixin Zhao and Yintao He and Kaiyan Chang and Tianhua Han and Chenyang Ai and Haonan Zhu and Mengdi Wang and Yinhe Han and Ying Wang},
  title={{3D-MoE}: Complementarity-Guided Hardware-Software Co-Design for {MoE} Decode on {3D}-Stacked {NMP}},
  year={2026}, archivePrefix={arXiv}, eprint={2610.26991}, url={https://arxiv.org/abs/2610.26991}}
@inproceedings{yu2026patterns,
  author={Zhongkai Yu and Yue Guan and Zihao Yu and Chenyang Zhou and Zhengding Hu and Shuyi Pei and Yangwook Kang and Yufei Ding and Po-An Tsai},
  title={Patterns behind Chaos: Forecasting Data Movement for Efficient Large-Scale {MoE} {LLM} Inference},
  booktitle={2026 ACM/IEEE 53rd Annual International Symposium on Computer Architecture (ISCA)}, pages={68--84}, year={2026},
  doi={10.1109/ISCA66397.2026.00021}, archivePrefix={arXiv}, eprint={2510.05497}, url={https://doi.org/10.1109/ISCA66397.2026.00021}}
@misc{li2026relief,
  author={Jingyuan Li and Maolin Wang and Hayden So}, title={A Per-Step Load-Balancing Engine for Expert-Parallel {MoE} Serving},
  year={2026}, archivePrefix={arXiv}, eprint={2611.11402}, url={https://arxiv.org/abs/2611.11402}}
@misc{xu2026taskaware,
  author={Zhiyao Xu and Aoxue Liu and Zhanjie Ding and Dan Zhao and Yong Jiang and Qing Li},
  title={Beyond Task-Agnostic: Task-Aware Grouping for Communication-Efficient Multi-Task {MoE} Inference},
  year={2026}, archivePrefix={arXiv}, eprint={2606.01007}, url={https://arxiv.org/abs/2606.01007}}
@misc{deepseek2024v3,
  author={{DeepSeek-AI}}, title={{DeepSeek-V3} Technical Report}, year={2024},
  archivePrefix={arXiv}, eprint={2412.19437}, note={Version 2, February 2025}, url={https://arxiv.org/abs/2412.19437v2}}
@misc{deepseek2025eplb,
  author={{DeepSeek-AI}}, title={Expert Parallelism Load Balancer ({EPLB})}, year={2025},
  note={Software, commit d52c72d5b2f2fb4c41afbf8eb21366820239913d}, url={https://github.com/deepseek-ai/EPLB/tree/d52c72d5b2f2fb4c41afbf8eb21366820239913d}}
@misc{deepseek2026deepinfer,
  author={{DeepSeek-AI}}, title={{DeepInfer}}, year={2026},
  note={Software, commit a679bb86ce36e883a98a97733492b686e5b9a08e}, url={https://github.com/deepseek-ai/DeepInfer/tree/a679bb86ce36e883a98a97733492b686e5b9a08e}}
@misc{learndeepinfer2026s12,
  author={{Learn DeepInfer}}, title={Balance the Hot Experts}, year={2026},
  note={Lesson S12}, url={https://learn-deepinfer.github.io/en/s12/}}
@inproceedings{zhao2026craft,
  author={Adrian Zhao and Zhenkun Cai and Zhenyu Song and Lingfan Yu and Haozheng Fan and Jun Wu and Yida Wang and Nandita Vijaykumar},
  title={{CRAFT}: Fine-Grained Cost-Aware Expert Replication For Efficient Mixture-of-Experts Serving},
  booktitle={Proceedings of Machine Learning and Systems}, volume={8}, pages={689--700}, year={2026},
  archivePrefix={arXiv}, eprint={2603.28768}, url={https://proceedings.mlsys.org/paper_files/paper/2026/hash/3a7f9e485845dac27423375c934cb4db-Abstract-Conference.html}}
@inproceedings{wu2026easybalance,
  author={Yize Wu and Ke Gao and Ling Li and Yanjun Wu}, title={{EasyBalance}: Cross-Layer Load Balancing in Distributed {MoE} Inference},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning}, series={Proceedings of Machine Learning Research},
  volume={306}, pages={135860--135873}, year={2026}, archivePrefix={arXiv}, eprint={2608.07964}, url={https://proceedings.mlr.press/v306/wu26o.html}}
```
