# MoE 专家复制与放置：CPU 预实验

本项目研究固定副本预算下，历史专家负载如何影响未来窗口的设备负载均衡。
研究范围见 [Charter](docs/01-research-charter.md)。

G0 已通过，核心协议已冻结为 [core-v1](configs/core-v1.json)。正式种子 100–109 尚未运行。
结果、限制和课程要求见 [G0 预实验记录](docs/03-g0-preexperiment.md)；
固定入口、许可和数值细节见 [源码核验](docs/02-g0-source-review.md)。

## 重跑 G0

需要 Python 3.12 和 uv。首次安装会下载 CPU PyTorch；不需要 GPU 或完整推理框架。

```bash
uv sync --frozen --cache-dir /tmp/moe-eplb-uv-cache
.venv/bin/python -m experiments.g0 --output artifacts/g0/reproduction-001
.venv/bin/python -m experiments.verify artifacts/g0/reproduction-001
```

输出目录必须尚不存在，以保留此前运行。程序只使用开发种子 0，执行固定小例、
五类负载的可行性回放及耗时采样，不启动正式实验。相同机器和固定环境下，
确定性结果应一致；CPU 计时不要求相等。跨 PyTorch 或 CPU 实现的近同分映射
不保证逐位一致，应结合固定来源、环境和目标值诊断。

原始运行保存在本地的 `artifacts/` 中。要比较两次运行的确定性结果，可换一个输出目录重跑：

```bash
.venv/bin/python -m experiments.g0 --output artifacts/g0/reproduction-002
python3 -m experiments.verify artifacts/g0/reproduction-002 --compare artifacts/g0/reproduction-001
```

## 文件入口

| 路径 | 内容 |
| - | - |
| `third_party/` | 原样固定源码、许可、官方 EPLB 示例及内容哈希 |
| `inputs/g0-cases.json` | 官方输入、共同小例、手算评价器与边际匹配机制样例 |
| `configs/g0.json` | G0 开发配置 |
| `configs/core-v1.json` | 冻结的核心配置、正式种子、相位规则与统计口径 |
| `experiments/core.py` | 独立加载、薄适配、共用评价器、生成器与向前回放 |
| `experiments/diagnostics.py` | 观察上游局部变量的同分与浮点诊断，不修改算法 |
| `experiments/g0.py` | G0 检查、原始输出、环境、逐步指标、耗时与产物清单 |
| `experiments/verify.py` | 原始产物哈希核验与跨运行确定性比较 |
| `artifacts/g0/<运行目录>/` | 本地生成的 G0 记录，含运行时源码与依赖锁快照 |

设备负载采用理想副本均分模型。报告中的 B 和 CPU 决策耗时不能换算成
GPU 吞吐、服务延迟、迁移时延或成本改善。
