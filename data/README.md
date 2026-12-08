# 数据目录约定

第一阶段读取已经放置在本地的 TinyStories V2-GPT4 文本，不执行下载。`raw/` 始终只读，处理结果写入独立目录。

| 目录 | 内容与状态 |
| --- | --- |
| `raw/TinyStories/` | 已有 `TinyStoriesV2-GPT4-train.txt`、`TinyStoriesV2-GPT4-valid.txt` |
| `processed/TinyStories-V2-GPT4/` | 第一阶段默认输出：标准化 JSONL、统计、图与 Manifest |
| `tokens/` | 后续：冻结 Tokenizer 生成的 Token 分片、边界索引与指纹 |
| `sft/` | 后续：故事续写指令和目标回答 |
| `preferences/` | 后续：带标注来源的 chosen/rejected 偏好对及 DPO 参考概率缓存 |
| `prompts/` | 后续：RL 在线采样提示、开发提示和隔离的最终评估提示 |

运行 `python -m scripts.prepare_data`，使用 `configs/data.yaml`。原始文件以 `<|endoftext|>` 分隔独立文档；读取保留多行与段落，清洗仅统一换行、移除首尾空白、过滤空文档。标点、大小写、内部空格和空行保留。

先清洗并去重官方 validation，作为内部 Test；再过滤官方 train 中与 Test 相同的标准化文本，去除训练候选内部重复。剩余候选按内容 SHA-256 确定 Train/Dev，默认 Dev 期望比例为 1%。独立的带种子哈希控制 Train 抽样，默认全量保留，不改变 Dev/Test。保留各原始分区中首次出现的记录。

每条 JSONL 记录包含 `source_id`、`text`、`source_split`、`split`、`content_hash`。文本是 Unicode 字符串，内容哈希针对清洗后的 UTF-8 字节；文件使用 UTF-8、LF 换行。使用方式：

```python
from llm.data.storage import read_documents

for document in read_documents("data/processed/TinyStories-V2-GPT4/train.jsonl"):
    text = document.text
```

`statistics.json` 记录互斥的过滤计数、抽样前后数量，以及 Train 详细统计、Dev 基础统计、Test 必要数量与完整性信息。长度单位为 Unicode 码点，不是 Token；字符对按文档独立计数。默认 `figures/` 中的长度分布、经验 CDF、字符频率图仅基于最终保留的 Train。

`manifest.json` 最后写入，表示数量守恒、输出文件记录数、内容哈希和分区隔离检查成功。Manifest 包含完整配置、原始文件路径/大小/SHA-256、处理规则、环境/程序版本、输出文件指纹及数据指纹。未完成目录不得供后续阶段使用。已有非空输出目录不会覆盖；新实验应设置新的 `output.directory`。

本地来源文件尚未确认 Hugging Face revision，配置和 Manifest 中保持 `null`，以文件 SHA-256 标识真实输入。数据指纹包含规范化规则与三个 JSONL 的哈希，排除输出路径和时间戳；文件指纹仍对记录顺序敏感。

2026-12-07 全量处理结果：

| 原始角色 | 读取器产出 | 空文档 | 内部重复 | 跨集合重复过滤 | 最终分区 |
| --- | ---: | ---: | ---: | ---: | --- |
| Train 候选 | 2,717,700 | 205 | 1 | 0 | Train 2,690,350；Dev 27,144 |
| Validation → Test | 27,631 | 1 | 0 | 不适用 | Test 27,630 |

训练抽样比例为 1.0，未抽样过滤数量为 0。数量守恒、输出内容哈希与三分区隔离检查均通过。Train 字符长度中位数为 722，P95 为 1,461，P99 为 2,238；这些长度尚不是 Token 长度。详见本地 [统计报告](processed/TinyStories-V2-GPT4/statistics.json) 和 [成功清单](processed/TinyStories-V2-GPT4/manifest.json)。原始文件运行前后 SHA-256 一致，且分别为：

```text
train: 6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443
valid: 6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d
```

本地未核实上游许可正文，Manifest 中 `license` 为 `null`，`license_status` 为 `not_verified_locally`；不把来源链接当作已核实的许可声明。

先按原始故事划分集合，再生成衍生样本；同一故事及其派生样本不得跨训练和评估分区。Tokenizer 只使用训练分区学习。

## 第二阶段输入与输出

Tokenizer 实验读取现有成功 Manifest、`train.jsonl` 和 `dev.jsonl`，核对大小、SHA-256、分区与预期数量；不读取原始 TXT，也不重新清洗文本。`test.jsonl` 本阶段不打开。默认 sweep 对每个候选使用相同的 10% Train 确定性抽样及文档顺序，Dev 完整评价；抽样由内容哈希和 seed 42 决定，另存有序样本指纹。核心训练器接收文本迭代器，独立于 JSONL 与 TinyStories。

运行 `python -m scripts.demo_bpe` 查看独立教学例；运行 `python -m scripts.train_tokenizer` 使用 `configs/tokenizer.yaml` 训练和评价，`--config` 可指定其他实验。默认输出在 `artifacts/tokenizer/TinyStories-V2-GPT4/sweep-r010-seed42/`，每个候选含冻结 `tokenizer.json`、vocab/merges、特殊项、指标、频率 CSV、示例和图；全局含 comparison CSV/JSON、六张图与最终 Manifest。已有非空输出拒绝覆盖，第一阶段产物保持只读。

2026-12-08 已完成真实 smoke（抽取 2,681 篇）和五组 sweep（共用抽取 268,813 篇、216,243,063 UTF-8 字节；完整 Dev 27,144 篇）。五组抽样比例 0.1、seed 42，有序样本指纹均为 `2f8d48703e9f6f195c9a133b1e788d6e68c36a200c200bc448251d5bf88ec134`；smoke 使用比例 0.001。所有候选及全局成功 Manifest 已写入，训练/评价回环率均为 100%，Train/Dev 与第一阶段 Manifest 的文件哈希保持不变，Test 未打开。全量复训和最终候选选择尚未进行，详细对照见根目录 README。

正文编解码不追加 BOS/EOS/PAD，不截断或填充。保留字面串 `<pad>`、`<bos>`、`<eos>`、`<user>`、`<assistant>` 出现在普通正文时会报错并定位来源，不能通过替换或删除正文绕过。长度评价虚拟追加一个 EOS；正文频率、BPT/CPT 和熵不混入该 EOS。Phase 03 才将选定冻结 Tokenizer 用于全量 Token 分片，`data/tokens/` 当前没有本阶段生成的分片。

数据来源：[TinyStories 官方数据页](https://huggingface.co/datasets/roneneldan/TinyStories)，上游许可与来源声明见 Manifest 和官方数据页；代码仓库的许可选择不替代数据本身的许可。精确去重不能消除语义近重复或局部重叠。流式读取也不意味着恒定内存：去重哈希集合、长度数组与频率表会占用额外内存。

数据字段、来源追踪和去重规则见 [整体架构](../ARCHITECTURE.md)。
