# Stepwise Load History for MoE Expert Placement in DeepInfer

**[阅读论文 PDF](paper/moe-placement.pdf)** · [LaTeX 源稿](paper/manuscript.tex) · [主实验数表](results/tables/means.csv) · [独立评审与修改记录](docs/review/response.md)

这项研究比较同一个 DeepInfer 规划器读取逐步负载或重复均值时，随后窗口中最忙设备的工作量如何变化。预先冻结的五类负载、四专家精确枚举、32 专家机制实验和 100 个实测请求的路由回放共同支撑论文。交替热点的完整历史与均值输入分别得到 1.0347 和 1.1711 的平均峰均比。在十请求解码批次上，两者分别为 1.2051 和 1.2149。交叉替换复制与放置两个阶段的输入后，给定均值规划的副本数量，仅改变放置输入就保留了这两个场景中大部分改善。

## 复现

需要 Python 3.12、uv 和 TeX Live。参考运行使用 PyTorch 2.6.0 CPU、NumPy 2.2.6、TeX Live 2023、pdfTeX、BibTeX、latexmk 和 PGFPlots。TeX 环境须包含 standalone、xurl、microtype、algorithm、algorithmic、forloop 及 Times 字体。MLSys 样式已随库保留。[依赖锁](uv.lock) · [运行环境](results/reference/environment.json) · [模板来源](paper/mlsys/README.md)

在仓库根目录执行以下命令。输出目录使用新名字即可保留多次重跑的记录。

```bash
uv sync --frozen
.venv/bin/python -m experiments.reproduce artifacts/rebuild-001
```

这条入口从原始记录独立重算设备负载和周转量，重新计算配对区间、整数分流、精确枚举与补充分析，然后生成全部科学数表、五张独立矢量图和论文 PDF。输出位于 `artifacts/rebuild-001/`。参考时间样本记录的是原机器上实际发生的调用。

如需重新执行冻结算法的全部调用，包括补充的阶段交叉和组批实验，可使用下面的命令。程序将重跑的确定性原始归档逐字节与参考运行核对。决策耗时随运行环境变化。

```bash
.venv/bin/python -m experiments.reproduce artifacts/fresh-001 --rerun
```

只重新排版现有数表可以运行 `python3 paper/build.py`。要核对发布材料的文件指纹，可以运行 `sha256sum -c results/SHA256SUMS`。

## 证据入口

| 路径 | 内容 |
| --- | --- |
| [预登记的正式协议](configs/core-v1.json) · [新增对照协议](docs/04-study-protocol.md) | 历史和未来窗口、种子、配对统计、预算和窗口敏感性、匹配边际分布及实测路由。新增协议在正式运行前以本地提交 `bc9fede` 固定。 |
| [固定实现](third_party/README.md) · [评价器](experiments/core.py) | 上游许可和指纹，薄适配器，负载守恒、专家覆盖和设备容量约束。 |
| [文献定位](docs/05-literature.md) · [跟进分析](docs/06-implementation-checks.md) | 主要既有工作、证据边界及正式结果或评审引出的分析。 |
| [原始结果](results/reference) | 660 条策略轨迹及机制实验。按策略保留物理槽位映射、每步设备负载、峰均比、放置变化和单独的计时样本。 |
| [阶段交叉](results/factorial.jsonl.gz) · [组批跟进](results/schedules.jsonl.gz) | 两阶段的原生与混合布局，以及请求分组和位置偏移对照。 |
| [统计表](results/tables) · [矢量图](results/figures) | 逐种子和逐批次原值、配对差、bootstrap 区间、迁移时间线及预算、历史窗口、调度和周转量分析。 |
| [复现核验记录](docs/review/verification.md) | 重跑、独立计量、PDF 检查及本次复现环境。 |

原始实验记录使用 gzip 压缩的 JSON Lines，每行是一条共同输入及其对照。窗口更新记录依次给出决策时刻、历史起点、应用终点、相对上一方案的变化量和按设备分段的物理槽位列表。第一次更新的变化量为空。保留物理槽位列表可以重建每个专家的副本数和设备归属。完整字段见[运行器](experiments/study.py)和[独立数值核验器](experiments/audit.py)。

## 从原始路由重建输入

论文使用 ExpertCacheBenchmark 已发布的 sample100。生产者记录了逐请求、逐生成位置、逐层的专家选择。主实验的十个批次与位置对齐方式由本研究指定。两个已校验的压缩计数文件随仓库提供，重跑全部实验时可直接读取。[数据卡](https://huggingface.co/datasets/pachi33/ExpertCacheBenchmark) · [固定修订及 100 个原文件哈希](inputs/routing/source.json)

本机原始请求数组在 `artifacts/routing/raw/`。在新机器上，可以按以下步骤从发布者取得相同字节，核对两种聚合输入。已有全部文件时，下载清单为空。

```bash
.venv/bin/python -m experiments.prepare_routes --write-curl artifacts/routing-downloads.cfg
test ! -s artifacts/routing-downloads.cfg || curl --fail --location --retry 3 --silent --show-error --parallel --parallel-max 8 --config artifacts/routing-downloads.cfg
.venv/bin/python -m experiments.prepare_routes --output artifacts/routing-primary.npz
.venv/bin/python -m experiments.schedule_check prepare artifacts/routing/raw artifacts/routing-schedules.npz
cmp artifacts/routing-primary.npz inputs/routing/counts.npz
cmp artifacts/routing-schedules.npz inputs/routing/schedule-counts.npz
```

## 预实验证据

[G0 预实验](docs/03-g0-preexperiment.md)使用开发种子 0 验证固定源码、容量约束、计数单位、手算、因果切分和浮点同分。早期[研究章程](docs/01-research-charter.md)保留了当时的决策与闸门状态。

```bash
.venv/bin/python -m experiments.g0 --output artifacts/g0/reproduction-001
.venv/bin/python -m experiments.verify artifacts/g0/reproduction-001
```
