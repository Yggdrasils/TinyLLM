# TinyLLM：从数据准备到小型语言模型训练

面向单台笔记本的语言模型学习项目：使用 TinyStories，从自定义 Tokenizer 和随机初始化 Transformer 开始，逐步实现预训练、监督微调、偏好优化、评估和本地推理。

**当前状态：已实现第一阶段 Data Preparation。** 支持本地分隔符文本的流式读取、最小文本清洗、SHA-256 精确去重、Train/Dev/Test 隔离、确定性训练抽样、统计、PNG 绘图及可追溯 JSONL 输出。Tokenizer、模型、训练与推理模块仍为后续阶段占位。

请先阅读根目录的 [ARCHITECTURE.md](ARCHITECTURE.md)，其中包含模块职责、阶段依赖、数据约定、硬件预算和逐步实现顺序。

| 项目 | 设计基线 |
| --- | --- |
| 首轮数据 | [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) 的 V2-GPT4 本地文本，英文短故事 |
| 硬件 | i9-14900HX、RTX 4070 Laptop 8GB 专用显存、32GB 内存 |
| 模型 | 随机初始化的 Decoder-only Transformer，约 1750 万参数 |
| 首轮预算 | 50M 有效预训练目标 Token，最大上下文 512 |
| 优先路线 | 数据 → Tokenizer → 预训练 → SFT → DPO → 评估与导出 |
| 后续实验 | 奖励模型＋PPO；可验证奖励与专项训练 |

模型规模、批量和训练预算将在实现后通过本机短时基准调整。本项目的目标是理解完整训练过程，并观察英文短故事生成行为。

本机已验证环境为 Python 3.12.14，依赖版本已记录在 `requirements.txt`。原 `.venv` 指向的 Python 已不可用，本次使用独立的 `.venv-phase01`。在仓库根目录执行：

```powershell
.\.venv-phase01\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-phase01\Scripts\python.exe -m pytest tests/ -v --basetemp=.pytest_cache/test-temp
.\.venv-phase01\Scripts\python.exe -m scripts.prepare_data
```

数据参数集中在 [configs/data.yaml](configs/data.yaml)。相对数据路径以项目根目录解析；入口读取本地 `data/raw/TinyStories/TinyStoriesV2-GPT4-train.txt` 和 `TinyStoriesV2-GPT4-valid.txt`，原始文件只读。默认官方 validation 优先去重后作为 Test，官方 train 去重后按内容哈希划分约 99% Train、1% Dev。抽样只影响 Train。

默认结果写入 `data/processed/TinyStories-V2-GPT4/`，包含 `train.jsonl`、`dev.jsonl`、`test.jsonl`、`statistics.json`、三张 Train 统计图和最终成功标记 `manifest.json`。已有非空结果目录不会覆盖；再次实验请修改输出目录。Manifest 保存来源文件 SHA-256、配置、规则、计数、输出校验和与数据指纹；上游 revision 未核实时记录为 `null`。

2026-12-07 已完成全量本地处理及 98 项测试。实际输出如下，三个分区内容哈希两两不相交，原始文件 SHA-256 在运行前后一致：

| 分区 | 文档数 |
| --- | ---: |
| Train | 2,690,350 |
| Dev | 27,144 |
| Test | 27,630 |

结果与完整校验信息见 [manifest.json](data/processed/TinyStories-V2-GPT4/manifest.json)，统计见 [statistics.json](data/processed/TinyStories-V2-GPT4/statistics.json)。这些本地产物被 Git 忽略。数据指纹为 `873e96ba33961381546312cbd35e98013aee8e9008c405b63e2e6ccfc1c4e427`。如使用其他 Python 环境，可用该环境的 `python` 替换以上解释器路径；可选 `--config` 指定另一份 YAML，配置和数据中的相对路径仍以项目根目录解析。

通用 `RawDocument` / `Document` 接口使流水线独立于 TinyStories。下一阶段可通过 `llm.data.storage.read_documents()` 读取 `Document.text`；Tokenizer 只从 Train 学习。详见 [第一阶段方案](docs/TinyLLM_Phase01_Data_Preparation_v1.0.md)、[数据说明](data/README.md) 与 [测试说明](tests/README.md)。

原始数据、生成数据、模型权重和日志由 `.gitignore` 排除；仓库保留代码、配置和文档。当前只做标准化文本的精确去重；语义近重复不在第一阶段范围内。
