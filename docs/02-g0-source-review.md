# G0 固定源码核验

核验日期：2026-11-08。本文记录固定原始来源的静态分析，运行结果、固定输入和耗时见 G0 预实验报告及其原始产物。未读取完整推理框架的执行结果，不能据此声称完成框架部署。

## 1 来源与许可

| 项目 | 固定来源 | Git blob SHA | 适用许可 |
| - | - | - | - |
| EPLB | [eplb.py，commit d52c72d5b2f2fb4c41afbf8eb21366820239913d](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py) | `26c3987ff019db83a46fd65d186c7ebc4e82913d` | [同版本 LICENSE：MIT，Copyright (c) 2025 DeepSeek](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/LICENSE) |
| DeepInfer | [policy.py，commit a679bb86ce36e883a98a97733492b686e5b9a08e](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/eplb/policy.py) | `25e7877054e4604f1e3635f23a3e47bfd3246ecd` | [同版本 LICENSE：Apache 2.0](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/LICENSE) |

本地文件为 `third_party/eplb/eplb.py` 和 `third_party/deepinfer/policy.py`；核验时按 Git 的 `blob <字节数>\0<原始字节>` 规则重新计算 SHA-1，与表中 blob 一致。SHA 标识内容，不代替仓库 commit。许可应随源码保留；本项目适配与评价代码另存，不覆盖上游文件。

DeepInfer 固定版本的完整递归 Git tree 返回 `truncated=false`，其中只有根目录 `LICENSE`，没有 `NOTICE` 文件。因此未找到需另行复制的上游 NOTICE；这不意味着删去源码已有声明。[固定版本完整 tree API](https://api.github.com/repos/deepseek-ai/DeepInfer/git/trees/a679bb86ce36e883a98a97733492b686e5b9a08e?recursive=1)

## 2 入口、输入和输出

| 项目 | EPLB | DeepInfer |
| - | - | - |
| 核心入口 | `rebalance_experts(weight, P, num_groups, num_nodes, G)` | `rebalance_experts_global(tokens_per_expert, P, K)` |
| 单层输入 | `[1,E]`，最近 H 步计数的逐专家平均 | `[H,1,E]`，保留每个历史步的计数；均值消融则重复该平均向量 H 次 |
| 同构全局问题 | `num_groups=1, num_nodes=1, num_gpus=G` | `num_local_physical_experts=K=P/G` |
| 输出 1 | `phy2log`，`[1,P]` | `physical_to_logical_map`，`[1,P]` |
| 输出 2 | `log2phy`，`[1,E,max(logcnt)]`，无效位为 -1 | `logical_to_physical_map`，`[1,E,P-E+1]`，无效位为 -1 |
| 输出 3 | `logcnt`，`[1,E]` | `logical_count`，`[1,E]` |

以上形状与分支来自各自入口及构造映射的代码。EPLB 的 `groups=nodes=1` 实际经过名为 hierarchical 的函数，但只形成一个全局域，没有增加跨专家组或节点限制；应记录实参，不把分支名称误当成额外拓扑差异。[EPLB 入口和映射](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py#L131-L162)；[DeepInfer 全局入口和映射](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/eplb/policy.py#L73-L143)

每连续 K 个物理槽位对应一个设备。同设备槽位顺序不属于设备放置差异；两个实现的逆映射尾轴长度可以不同，比较时应检查有效物理索引和专家副本数，不能要求整个逆映射张量形状相同。EPLB 的内部 hierarchical 函数第二个返回值是副本序号 `phyrank`，并非公开入口返回的逆映射，适配应调用公开入口。[EPLB hierarchical 返回值与公开入口](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py#L74-L162)；[DeepInfer 槽位和逆映射重排](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/eplb/policy.py#L12-L143)

## 3 独立加载与约束

EPLB 文件只导入标准库 `typing` 和 `torch`；DeepInfer 文件只导入 `torch`。两者顶层为导入、函数定义，以及 EPLB 的 `__all__`，没有分布式初始化调用。可用 `importlib.util.spec_from_file_location` 直接加载文件，避免触发 `deepinfer` 包入口。这是静态可行性判断；实际 CPU 调用与未初始化分布式状态须由预实验记录证明。[EPLB 完整文件](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py)；[DeepInfer 完整文件](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/eplb/policy.py)

两个实现都先给每个逻辑专家一份副本，然后只增加副本，因而对合法输入保持专家覆盖。EPLB 的 packing 固定每设备槽位数；DeepInfer 的 occupancy 限制每个设备的槽位数。都没有检查或禁止同一个专家的多份副本放在同设备，本项目不另加反亲和约束。[EPLB 复制与 packing](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py#L5-L71)；[DeepInfer 复制与 packing](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/eplb/policy.py#L12-L143)

适配层需明确验证 `H>0, E>0, G>0, P>=E, P%G=0, K=P/G`、非负有限输入，以及输出的专家覆盖、总副本数、设备容量、正反映射一致。上游断言不能替代完整实验输入校验：例如 DeepInfer 根据 `P-E+1` 分配逆映射，没有为全部非法参数提供统一错误入口。非负有限输入、全零历史的处理属于本实验协议，不能误写为上游已经完整保证。[EPLB 容量断言](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py#L74-L95)；[DeepInfer 容量与映射构造](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/eplb/policy.py#L73-L127)

## 4 数值尺度、同分和历史行置乱

EPLB 公开入口把负载转为 CPU float32；复制时选择当前每副本负载最大的专家，放置时按负载降序贪心分配。其排序没有指定 stable，同分下不应把精确槽位排列视为跨 PyTorch 版本保证。[EPLB 排序、复制及输入转换](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py#L5-L71)；[入口 float32 转换](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py#L149)

DeepInfer 复制评分给专家 e 的计数加 `e*1e-4`，再计算逐步最大每副本负载与跨步总分。放置先按历史每副本总负载稳定降序排列，再逐个选择使“历史各步设备峰值之和”最小的可用设备；放置同分时 `argmin` 选最小设备编号。前述扰动是绝对数值而非相对比例，因此原始计数转换成概率可能改变决策；适配不得为方便归一化输入。float32 下扰动也不保证所有数值永远不同，负载量级和副本数均可能影响是否能分辨扰动。[DeepInfer 复制评分](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/eplb/policy.py#L105-L123)；[DeepInfer 放置评分及同分规则](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/eplb/policy.py#L27-L70)

对固定映射，DeepInfer 的未归一化放置目标为：

```math
J(m,X)=\sum_t\max_g\sum_e m_{ge}x_{te}/r_e.
```

共同置乱 X 的历史行，在实数运算下不改变该目标。其复制评分也是逐步计算后求和，放置的专家排序来自跨步总和；没有使用行索引表达新旧或时间间隔。因此该实现利用逐步样本结构，但不据此学习时间顺序或预测迁移。浮点求和的非结合性可能影响近同分选择，所以置乱诊断应同时记录输出映射、各自重算目标，以及固定映射在置乱前后的目标；不应仅要求映射逐位相等。目标不变不能证明全局最优，贪心结果也不必在所有近同分情形完全相同。[DeepInfer 逐步向量和目标](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/eplb/policy.py#L27-L70)；[逐步复制后求和](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/eplb/policy.py#L109-L117)

S2 与 S3 使用同一函数和相同 H、预算及计数单位，比较的是保留全部逐步样本相对重复均值的整体作用。均值消融同时去掉波动、峰值和同时繁忙结构，不能单独归因于协方差。跨 EPLB 与 DeepInfer 还改变复制和放置规则，不能只解释成“有无历史信息”。这是对上述源码的实验设计推论，需由共同输入与独立评价器保障。

## 5 官方示例的适用边界

EPLB 固定 README 给出两层、每层 E=12、P=16、G=8、4 个专家组、2 个节点的输入，以及预期 `phy2log`。它适合检查固定文件的官方行为，属于层次化示例；不直接作为 S0–S3 的全局公平比较输入。官方示例和全局共同小例应分别归档。[固定 README 的 Interface and Example](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/README.md#interface-and-example)

DeepInfer 文件未附与 EPLB README 相同形式的官方输入输出示例；本项目应明确标注自己构造的最小输入，保留其完整矩阵、三个返回张量、环境及日志，不把自构输入称为官方复现。[固定 policy.py](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/eplb/policy.py)
