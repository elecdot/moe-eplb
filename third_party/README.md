# 固定上游源码

`sources.json` 记录每个文件的仓库 commit、原始路径、Git blob SHA-1 和 SHA-256。
两个算法文件及许可按原始字节保存，运行前强制校验；本项目没有修改上游算法。

| 本地目录 | 上游固定 commit | 许可 |
| - | - | - |
| `eplb/` | [deepseek-ai/EPLB d52c72d5b2f2fb4c41afbf8eb21366820239913d](https://github.com/deepseek-ai/EPLB/tree/d52c72d5b2f2fb4c41afbf8eb21366820239913d) | [MIT，Copyright (c) 2025 DeepSeek](eplb/LICENSE) |
| `deepinfer/` | [deepseek-ai/DeepInfer a679bb86ce36e883a98a97733492b686e5b9a08e](https://github.com/deepseek-ai/DeepInfer/tree/a679bb86ce36e883a98a97733492b686e5b9a08e) | [Apache 2.0](deepinfer/LICENSE) |

EPLB 的 `README.upstream.md` 保留官方示例。DeepInfer 的 `policy.py` 对应原路径
`deepinfer/model_executor/eplb/policy.py`；固定版本没有上游 NOTICE，核验依据见
[源码核验](../docs/02-g0-source-review.md)。适配、评价和诊断位于 `experiments/`。
