# TinyLLM：从数据准备到小型语言模型训练

面向单台笔记本的语言模型学习项目：使用 TinyStories，从自定义 Tokenizer 和随机初始化 Transformer 开始，逐步实现预训练、监督微调、偏好优化、评估和本地推理。

**当前状态：第一阶段数据准备已完成；第二阶段 Tokenizer 训练与评价已实现。** 数据准备支持流式读取、清洗、精确去重、确定性划分/抽样、统计和可追溯 JSONL。第二阶段提供纯 Python 教学 BPE、真实 Byte-level BPE、冻结编解码、评价与词表对照实验。全量 Token 分片、模型、训练与推理仍为后续阶段占位。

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

通用 `RawDocument` / `Document` 接口使流水线独立于 TinyStories。Tokenizer 通过 `llm.data.storage.read_documents()` 读取 `Document.text`，只从 Train 学习。详见 [第一阶段方案](docs/TinyLLM_Phase01_Data_Preparation_v1.0.md)、[数据说明](data/README.md) 与 [测试说明](tests/README.md)。

## 第二阶段：Tokenizer

同一 Python 3.12.14 环境新增已安装的 `tokenizers==0.23.3`。教学 BPE 可独立运行，打印六轮完整频率与 Rank、词表及编码示例；实际语料使用 Hugging Face `tokenizers` 的 Rust Byte-level BPE，不调用教学实现。

```powershell
.\.venv-phase01\Scripts\python.exe -m scripts.demo_bpe
.\.venv-phase01\Scripts\python.exe -m scripts.train_tokenizer
.\.venv-phase01\Scripts\python.exe -m scripts.inspect_tokenizer --tokenizer artifacts/tokenizer/TinyStories-V2-GPT4/sweep-r010-seed42/vocab_8192/tokenizer.json --text "Once upon a time."
```

训练入口默认读取 [configs/tokenizer.yaml](configs/tokenizer.yaml)，可用 `--config` 指定独立实验配置。默认 sweep 使用相同的 10% 确定性 Train 子集，比较 1024、2048、4096、8192、16384 五个目标总词表，完整 Dev 仅作冻结评价，Test 文件本阶段不打开。smoke 可配置 `train_ratio: 0.001`、`vocab_sizes: [1024]` 与独立输出目录；full 全量复训需另行选择并配置。已有非空实验目录拒绝覆盖。

固定特殊项为 `<pad>`、`<bos>`、`<eos>`、`<user>`、`<assistant>`，训练后核对其实际 ID 0–4；256 基础字节覆盖合法 Unicode。正文 `encode()` 不自动添加 BOS/EOS/PAD，不截断、不填充、不清洗。正文含任一保留字面字符串时明确报错，训练/评价记录来源；结构控制由显式 ID 拼接。无保留串的合法 Unicode 正文可无损往返；任意模型生成的字节 ID 序列按库行为解码，不承诺都构成有效 UTF-8。

候选目录保存权威 `tokenizer.json`、可观察的 vocab/merges、特殊项映射、Train/Dev 指标与频率 CSV、示例、PNG 及最后写入的成功 Manifest。全局保存 `comparison.csv/json`、六张对照图与成功 Manifest；实际词表大小和文件 SHA-256 是下游依据，目标大小可能因频率阈值未达到。压缩效率、低频比例与计算成本估算不等于模型质量。

**2026-12-08 已完成 smoke、默认五组 sweep 和全部 214 项测试。** smoke 实际抽取 2,681 篇 Train；sweep 五组共用同一有序子集 268,813 篇、216,243,063 正文字节，完整 Dev 为 27,144 篇。所有目标词表均达到实际大小，Train/Dev 逐篇回环率均为 100%，各组训练/评价语料指纹一致，第一阶段输入保持不变，Test 文件未打开。

| 实际总词表 | Dev 字节/正文 Token | 含 EOS 的 512 覆盖率 | 估算每字节计算成本 / 8192 |
| ---: | ---: | ---: | ---: |
| 1024 | 3.1700 | 95.50% | 1.0895 |
| 2048 | 3.6773 | 97.45% | 0.9642 |
| 4096 | 3.9757 | 98.20% | 0.9380 |
| 8192 | 4.0967 | 98.44% | 1.0000 |
| 16384 | 4.1157 | 98.47% | 1.1739 |

本机使用 `RAYON_NUM_THREADS=8`，smoke 耗时约 56 秒，sweep 约 465 秒；sweep 进程生命周期峰值工作集约 327.25 MiB。速度基准为固定 Dev 前 2000 篇，预热后以 batch 256 编码三次，保存中位数；仅作本机对照。详见本地 [comparison.csv](artifacts/tokenizer/TinyStories-V2-GPT4/sweep-r010-seed42/comparison.csv)、[comparison.json](artifacts/tokenizer/TinyStories-V2-GPT4/sweep-r010-seed42/comparison.json)、[成功清单](artifacts/tokenizer/TinyStories-V2-GPT4/sweep-r010-seed42/manifest.json) 与 `figures/`。这些制品仍由 Git 忽略，重复运行应使用新输出目录。

4096 可作为下一次全量复训的优先候选：按方案的固定主体近似公式，其每字节计算成本比 8192 低约 6.2%；普通词表中计数低于 100 的比例为 13.20%，8192 为 23.74%。这只是同规模子集的编码与成本对照，不代表 Transformer 质量最优，最终选择仍未锁定。全量复训尚未执行。Phase 03 才实现全量离线 Token 化、分片和样本组织。详见 [第二阶段方案](docs/TinyLLM_Phase02_Tokenizer_v1.0.md)。

原始数据、生成数据、模型权重和日志由 `.gitignore` 排除；仓库保留代码、配置和文档。当前只做标准化文本的精确去重；语义近重复不在第一阶段范围内。
