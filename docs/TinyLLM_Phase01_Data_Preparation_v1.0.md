# TinyLLM 第一阶段工程实施方案 v1.0

> 阶段名称：Data Preparation（原始数据准备与标准化）  
> 项目仓库：[TinyLLM](https://github.com/Yggdrasils/TinyLLM)  
> 设计日期：2026-12-07  
> 状态：待实施；本方案不包含已完成的代码修改或真实语料运行结果。

## 一、本阶段的目标与实施范围

### 1.1 项目背景

TinyLLM 项目旨在通过自主构建语言模型训练框架，逐步学习数据准备、Tokenizer、Transformer、损失函数、优化器、预训练、后训练与推理的数学原理和工程实践。TinyStories 只是首轮实验语料，而不是框架的专用数据集。

本方案以 GitHub main 分支（核查时提交 `e196369d0729f8116ae14ee3988869138464f460`）的目录与架构设计为基础。相关 Python 和 YAML 文件仍为占位状态，不需要兼容历史接口。原始数据已由用户移动至：

```text
data/raw/TinyStories/
├── TinyStoriesV2-GPT4-train.txt
└── TinyStoriesV2-GPT4-valid.txt
```

原始数据始终只读，不再下载、不移动、不删除。现有 `.gitignore` 已排除数据目录中的实际语料和生成文件。

### 1.2 功能目标

| 功能 | 实现要求 |
| --- | --- |
| 数据读取 | 支持流式读取本地文本数据 |
| 数据标准化 | 将不同来源转换为统一文档对象 |
| 数据清洗 | 基础字符与空白处理，保留有效语言信息 |
| 数据去重 | SHA-256 精确内容去重 |
| 数据划分 | 可复现的 Train、Dev、Test 划分 |
| 数据抽样 | 确定性抽取训练子集 |
| 数据统计 | 文档长度、字符频率、字符对频率等 |
| 数据可视化 | 绘制长度分布、CDF 和字符频率图 |
| 数据存储 | 统一 JSONL 格式 |
| 数据追溯 | 原始文件、配置、处理规则及数据指纹 |
| 单元测试 | 各组件的数学正确性、独立性和集成正确性 |

### 1.3 本阶段不实现的功能

- Tokenizer 训练、文本编码及 Token ID 生成。
- PyTorch Dataset、DataLoader、Batch 和标签构造。
- Transformer、Embedding、Attention、模型训练。
- 语义去重、MinHash、文本质量评分模型。
- Hugging Face 自动下载、分布式或多进程处理。
- SFT、DPO、RLHF 数据构造。

本阶段只解决如何将不同格式的原始文本转换成适合后续训练的标准化文本数据集。

---

## 二、总体架构设计

### 2.1 核心设计原则

**数据集差异只存在于数据源读取层。** 一旦原始文本转换为统一文档对象，后续清洗、去重、划分、抽样、统计、存储均不应知道当前使用的是 TinyStories 还是其他数据集。

遵循 KISS 和 YAGNI 原则：普通无状态操作使用函数；只有确实需要持续维护状态的功能使用类。不引入复杂抽象基类、插件注册器、工厂模式或配置继承系统。不提前实现未使用的数据格式。

### 2.2 数据处理流水线

```mermaid
flowchart TD
    A[Delimited TXT] --> S[sources.py 数据源适配]
    B[未来 JSONL / Parquet / HF] -.-> S
    S --> R[RawDocument]
    R --> C[cleaning.py 清洗]
    C --> D[deduplication.py 哈希与去重]
    D --> P[splitting.py 分区与抽样]
    P --> DOC[Document]
    DOC --> ST[storage.py JSONL 存储]
    DOC --> STAT[statistics.py 统计]
    STAT --> V[visualization.py 可视化]
    ST --> T[train / dev / test.jsonl]
    T --> NEXT[后续 Tokenizer 与模型训练]
    STAT --> M[statistics.json]
    ST --> F[manifest.json]
```

图表示单条文档的逻辑流程。实际执行时必须先处理 Test 数据并建立哈希索引，再处理 Train 候选，以避免跨集合数据泄漏。

### 2.3 模块接口原则

例如：

```python
cleaned_text = normalize_text(raw_text)
content_hash = compute_content_hash(cleaned_text)
split = assign_split(content_hash, dev_ratio=0.01)
```

这三个函数不需要知道文本来自哪个数据集、原始文件格式、后续 Tokenizer 或模型架构。由流水线协调这些组件，而不是让组件彼此调用。

---

## 三、目录结构调整

```text
TinyLLM/
├── configs/
│   └── data.yaml
├── data/
│   ├── README.md
│   ├── raw/
│   │   └── TinyStories/
│   │       ├── TinyStoriesV2-GPT4-train.txt
│   │       └── TinyStoriesV2-GPT4-valid.txt
│   ├── processed/
│   └── tokens/
├── llm/
│   ├── config.py
│   └── data/
│       ├── __init__.py
│       ├── records.py           # 新增：统一数据结构
│       ├── sources.py           # 实现：原始数据读取
│       ├── cleaning.py          # 新增：文本清洗
│       ├── deduplication.py     # 新增：哈希与去重
│       ├── splitting.py         # 新增：划分与抽样
│       ├── statistics.py        # 新增：统计分析
│       ├── visualization.py     # 新增：统计可视化
│       ├── storage.py           # 新增：数据存储与读取
│       ├── prepare.py           # 实现：数据处理流水线
│       ├── tokenize.py          # 保留，暂不实现
│       ├── datasets.py          # 保留，暂不实现
│       ├── collators.py         # 保留，暂不实现
│       └── post_training.py     # 保留，暂不实现
├── scripts/
│   └── prepare_data.py
├── tests/
│   ├── test_sources.py
│   ├── test_cleaning.py
│   ├── test_deduplication.py
│   ├── test_splitting.py
│   ├── test_statistics.py
│   ├── test_storage.py
│   └── test_prepare.py
├── requirements.txt
├── README.md
└── ARCHITECTURE.md
```

### 3.1 各模块职责

| 模块 | 职责 | 是否依赖具体数据集 |
| --- | --- | --- |
| `records.py` | 通用数据对象定义 | 否 |
| `sources.py` | 原始文件读取与格式解析 | 仅适配层 |
| `cleaning.py` | 文本规范化与过滤 | 否 |
| `deduplication.py` | 内容哈希、重复检测 | 否 |
| `splitting.py` | 数据划分、确定性抽样 | 否 |
| `statistics.py` | 文档统计与频率分析 | 否 |
| `visualization.py` | 将统计结果绘制成图 | 否 |
| `storage.py` | JSONL 读写、文件指纹 | 否 |
| `prepare.py` | 组织各处理组件 | 否 |
| `config.py` | YAML 配置读取 | 否 |

上述为本阶段相关目录，未列出的原有模型、训练及推理文件均保持不变。

---

## 四、统一数据接口设计

### 4.1 `records.py`

避免以 `Story` 为通用数据对象名称，因为未来数据可能是论文、新闻、书籍、代码或其他文本。统一使用 `Document` 表示独立文本样本。

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class RawDocument:
    source_id: str
    text: str
    source_split: str


@dataclass(frozen=True)
class Document:
    source_id: str
    text: str
    source_split: str
    split: str
    content_hash: str
```

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `source_id` | str | 原始文档唯一标识 |
| `text` | str | 文本正文 |
| `source_split` | str | 数据源原有分区名称 |
| `split` | str | 内部分区 `train`、`dev` 或 `test` |
| `content_hash` | str | 标准化文本的 SHA-256 哈希 |

`RawDocument` 只包含前三个字段；`Document` 包含全部五个字段。使用两个数据类可避免尚未划分或计算哈希的文档被误当成最终训练数据。无需为每个中间处理步骤创建新类。

TinyStories 样本示例：

```python
RawDocument(
    source_id="TinyStories-V2-GPT4:train:00000001",
    text="Once upon a time, there was a little cat.",
    source_split="train",
)
```

其他数据源示例：

```python
RawDocument(
    source_id="arxiv:00000001",
    text="Quantum entanglement is...",
    source_split="train",
)
```

后续处理组件使用相同的数据接口。

---

## 五、数据源读取组件

### 5.1 `sources.py`

负责打开原始文件、解析文档边界、生成稳定的 `source_id`，并通过生成器逐条返回 `RawDocument`。不负责清洗、去重、划分或统计。

### 5.2 通用分隔符文本读取器

TinyStories 本质上是由特殊字符串分隔的文本文件，因此没有必要实现 TinyStories 专用 Dataset 类。

```python
from pathlib import Path
from typing import Iterator


def read_delimited_text(
    path: Path,
    *,
    separator: str,
    source_name: str,
    source_split: str,
    encoding: str = "utf-8",
) -> Iterator[RawDocument]:
    ...
```

当前分隔符为 `<|endoftext|>`。其他数据如果使用 `===DOCUMENT_END===`，只需修改配置。`source_id` 由数据源标识、原始分区、原始文档序号生成；同一文件和解析规则下应保持稳定。未来同一分区包含多文件时，需将文件标识纳入 ID 以保证唯一性。

### 5.3 未来数据源扩展

| 格式 | 读取函数 | 本次是否实现 |
| --- | --- | --- |
| Delimited TXT | `read_delimited_text()` | 是 |
| JSONL | `read_jsonl()`（原始数据源） | 否 |
| Parquet | `read_parquet()` | 否 |
| Hugging Face | `read_hf_dataset()` | 否 |

未来读取器均返回 `Iterator[RawDocument]`。新增格式时只需实现对应读取器并在 `create_source()` 中分派，不改变通用处理流水线。注意原始 JSONL 读取器与 `storage.py` 中已经标准化的 JSONL 读取器职责不同。

### 5.4 流式读取与边界处理

不采用以下一次性载入方式：

```python
text = path.read_text()
documents = text.split(separator)
```

而是逐行读取，累积当前文档的文本片段，检测到分隔符时输出文档并清空相应缓冲区。

```python
for document in read_delimited_text(...):
    process(document)
```

必须支持：

- 多行、多段落文档。
- 同一行中出现多个分隔符。
- 连续分隔符产生的空文档，由后续清洗阶段计数。
- 文件末尾无分隔符时仍保留最后一篇非空文档。
- 末尾分隔符后的纯空白不产生额外文档。
- Windows CRLF 和 Unix LF 换行格式。
- 严格解码；编码异常直接报错。

第一版约定分隔符为非空且不包含换行符的字符串。

设原始语料总字符数为 $M$，最长文档字符数为 $L_{\max}$，最长输入行长度为 $R_{\max}$。在避免反复拼接整个缓冲区的正常实现下，读取的时间复杂度为 $O(M)$（固定分隔符），读取器自身的空间复杂度约为 $O(L_{\max}+R_{\max})$。对于 TinyStories 常规短行输入，可近似记为 $O(L_{\max})$。去重和统计另有内存开销。

---

## 六、文本清洗组件

### 6.1 `cleaning.py`

```python
def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    return text.strip()


def is_valid_text(text: str) -> bool:
    return bool(text.strip())
```

UTF-8 编码检查由读取器完成，不能静默忽略非法字节。

### 6.2 清洗规则

| 操作 | 默认行为 |
| --- | --- |
| 统一换行符 | 执行 |
| 移除首尾空白 | 执行 |
| 过滤空文档 | 执行 |
| 删除文档分隔符 | 由读取器完成 |
| 删除标点 | 不执行 |
| 大小写转换 | 不执行 |
| 删除停用词 | 不执行 |
| 合并内部连续空格 | 不执行 |
| 删除内部空行 | 不执行 |
| Unicode 兼容性归一化 | 暂不执行 |
| 文本长度过滤 | 暂不执行 |

示例：

```python
raw = "  Once upon a time.\r\n\r\nThere was a cat.  "
cleaned = "Once upon a time.\n\nThere was a cat."
```

保留段落结构、内部空格和换行。当前首尾 `strip()` 策略适合自然语言语料，但未来接入代码等对边界空白敏感的数据时，应替换清洗函数或增加明确策略，而不是改动其他模块。

### 6.3 数学意义

清洗过程是确定性映射：

$$
f_{\mathrm{clean}}:\mathcal S\rightarrow\mathcal S,\qquad
s_i'=f_{\mathrm{clean}}(s_i).
$$

应满足幂等性（Idempotence）：

$$
\boxed{f_{\mathrm{clean}}\circ f_{\mathrm{clean}}=f_{\mathrm{clean}}}
$$

重复清洗不应不断改变内容，此性质需通过单元测试验证。

---

## 七、内容哈希与数据去重组件

### 7.1 `deduplication.py`

```python
import hashlib


def compute_content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class DeduplicationIndex:
    def __init__(self):
        self._hashes: set[str] = set()

    def contains(self, content_hash: str) -> bool:
        return content_hash in self._hashes

    def add(self, content_hash: str) -> None:
        self._hashes.add(content_hash)

    def __len__(self) -> int:
        return len(self._hashes)
```

该组件只管理哈希，不负责决定文档所属分区或保留优先级。

### 7.2 数学原理与复杂度

$$
h(s)=\operatorname{SHA256}(\operatorname{UTF8}(s)).
$$

必须在清洗后计算哈希。相同标准化文本必定获得相同哈希；不同文本理论上可能碰撞，但在当前数据规模下可忽略随机碰撞风险。

设有 $N$ 篇文档，逐对比较需要：

$$
C_{\mathrm{pairwise}}=\frac{N(N-1)}2.
$$

当 $N=2\times10^6$ 时约为 $2\times10^{12}$ 次比较。哈希表查找平均为常数时间，处理全部文档的查找操作约为 $N$ 次。若总字符数为 $M$，完整平均时间复杂度为 $O(M+N)$，索引空间复杂度为 $O(N)$。

### 7.3 跨集合去重策略

必须保证处理后的三个分区内容哈希两两不相交：

$$
\mathcal H_{\mathrm{train}}\cap\mathcal H_{\mathrm{dev}}=\varnothing,
\quad
\mathcal H_{\mathrm{train}}\cap\mathcal H_{\mathrm{test}}=\varnothing,
\quad
\mathcal H_{\mathrm{dev}}\cap\mathcal H_{\mathrm{test}}=\varnothing.
$$

采用 Test 优先保留策略。例如：

| 分区 | 原始文档 | 去重后 |
| --- | --- | --- |
| Train 候选 | A, B, B, C, D | A, B, D |
| Validation → Test | C, E, E | C, E |

C 跨集合重复，优先保留在 Test。处理顺序固定为：

1. 读取并清洗 Test 原始数据，删除空文档和内部重复，建立 `test_index`。
2. 读取并清洗 Train 原始数据，过滤空文档。
3. 删除与 `test_index` 重复的训练候选。
4. 使用独立 `train_index` 去除剩余候选的内部重复。
5. 对剩余文档进行 Train/Dev 划分。

索引应记录所有通过去重的训练候选（包括 Dev 和之后未抽样保留的 Train），避免抽样影响重复统计。默认保留同一来源分区中首次出现的记录。

该方法只排除标准化后的精确重复，不能保证排除语义近重复、改写或局部重叠。

---

## 八、数据划分与抽样组件

### 8.1 `splitting.py`

```python
def assign_split(content_hash: str, dev_ratio: float) -> str:
    ...


def should_sample(
    content_hash: str,
    sample_ratio: float,
    seed: int,
) -> bool:
    ...
```

划分决定文档属于哪个集合；抽样决定已划入 Train 的文档是否保留。这是两种独立的操作。

### 8.2 数据分区规则

| 官方数据 | 内部分区 | 默认比例 |
| --- | --- | --- |
| 官方 train | Train | 99% |
| 官方 train | Dev | 1% |
| 官方 validation | Test | 100%（清洗及去重后） |

比例是去重后的期望比例，不保证文档数量严格符合指定百分比。Train 用于 Tokenizer 学习与模型参数更新；Dev 用于验证、调参和选模；Test 用于最终评估，不参与训练或调参。

### 8.3 确定性内容哈希划分

将 SHA-256 转为整数 $H(s)\in\{0,\ldots,2^{256}-1\}$，定义：

$$
\operatorname{split}(s)=
\begin{cases}
\mathrm{dev}, & H(s)<\rho_{\mathrm{dev}}2^{256},\\
\mathrm{train}, & \text{otherwise}.
\end{cases}
$$

```python
def assign_split(content_hash: str, dev_ratio: float) -> str:
    value = int(content_hash, 16)
    threshold = int(dev_ratio * (1 << 256))
    return "dev" if value < threshold else "train"
```

默认 `dev_ratio = 0.01`。相同内容具有相同划分，不依赖原始文档排列顺序，不需要随机打乱全部语料，也不会因新增其他文档而改变已有文档的归属。

### 8.4 训练子集抽样

默认保留所有训练文档：

```yaml
sampling:
  train_ratio: 1.0
  seed: 42
```

如果设置 `train_ratio: 0.1`，则保留约 10% 的 Train 文档。使用独立哈希避免抽样与划分阈值相关：

$$
H_{\mathrm{sample}}(s)=\operatorname{SHA256}(\operatorname{encode}(\text{seed},h(s)))
$$

$$
\operatorname{sample}(s)=\mathbf1\left[H_{\mathrm{sample}}(s)<\rho_{\mathrm{sample}}2^{256}\right].
$$

参考实现：

```python
import hashlib


def should_sample(content_hash: str, sample_ratio: float, seed: int) -> bool:
    if sample_ratio == 1.0:
        return True
    key = f"{seed}:{content_hash}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(key).digest(), "big")
    return value < int(sample_ratio * (1 << 256))
```

抽样只作用于 Train，不改变 Dev/Test。设完成去重后的 Train 候选有 $N$ 篇，则：

$$
\mathbb E[N_{\mathrm{dev}}]=N\rho_{\mathrm{dev}},\qquad
\mathbb E[N_{\mathrm{train,selected}}]=N(1-\rho_{\mathrm{dev}})\rho_{\mathrm{sample}}.
$$

例如假设去重后有 200 万文档，Dev 比例 1%，Train 抽样比例 10%，预期 Dev 约 20,000 篇，最终 Train 约 198,000 篇。不含独立 Test。这只是示例，并非实际 TinyStories 统计。

本阶段按文档抽样。未来预训练的 50M 有效目标 Token 预算由预训练模块单独控制，不能用文档数量替代。

---

## 九、数据统计组件

### 9.1 `statistics.py`

统计组件需要维护累加状态，适合使用简单类：

```python
class CorpusStatistics:
    def __init__(
        self,
        *,
        count_characters: bool = True,
        count_character_pairs: bool = True,
    ):
        ...

    def update(self, text: str) -> None:
        ...

    def finalize(self, top_k: int = 50) -> dict:
        ...
```

使用示例：

```python
stats = CorpusStatistics()
for document in documents:
    stats.update(document.text)
result = stats.finalize()
```

该组件不读取原始文件、不依赖数据源、清洗或划分模块。不同分区可使用不同的统计对象。详细字符频率和长度图默认只基于最终保留的 Train；Dev 记录基础统计；Test 只记录必要完整性与数量信息，避免使用 Test 特征指导 Tokenizer 或模型设计。

### 9.2 统计指标

| 类别 | 指标 |
| --- | --- |
| 数据规模 | 文档数、总字符数、总 UTF-8 字节数 |
| 单词规模 | 按空白粗略切分的单词数 |
| 文档长度 | 最小、最大、均值、总体标准差 |
| 长度分位数 | P25、P50、P75、P90、P95、P99 |
| 字符统计 | 字符种类、字符频率、字符信息熵 |
| 字符对统计 | 相邻字符对频率 |
| 清洗记录 | 空文档数、保留文档数 |
| 去重记录 | 内部重复数、跨集合重复数 |
| 数据划分 | Train、Dev、Test 文档数 |
| 数据抽样 | 抽样前后的训练文档数 |

文本本身的统计由 `CorpusStatistics` 完成，流程计数由 `prepare.py` 维护，最终统一写入 `statistics.json`。

### 9.3 数学原理：文档长度统计

定义 $L_i=|s_i|$，字符长度指 Python 字符串的 Unicode 码点数，不是字节数或 Token 数。

$$
\mu_L=\frac1N\sum_{i=1}^N L_i,
\qquad
\sigma_L^2=\frac1N\sum_{i=1}^N(L_i-\mu_L)^2.
$$

第一版保存每篇文档的字符长度，使用 NumPy 统一计算精确分位数、均值和总体方差（`ddof=0`）。长度数组同时提供给绘图组件，不必将所有原始长度写入 JSON 汇总报告。空分区的未定义统计量应以 `null` 表示；正式训练数据非空是验收要求。

流式均值、方差也可使用 Welford 算法：

$$
\delta_n=L_n-\mu_{n-1},\qquad
\mu_n=\mu_{n-1}+\frac{\delta_n}{n},
$$

$$
M_{2,n}=M_{2,n-1}+\delta_n(L_n-\mu_n),\qquad
\sigma_L^2=\frac{M_{2,N}}N.
$$

本阶段暂不实现 Welford，仅作为数学学习内容。待数据规模进一步增大时再考虑流式方差、近似分位数等升级。

### 9.4 字符经验概率与信息熵

$$
n(c)=\sum_{i=1}^N\sum_{j=1}^{L_i}\mathbf1[c_{i,j}=c],
\qquad
p(c)=\frac{n(c)}{\sum_{c'}n(c')}.
$$

$$
\boxed{H(C)=-\sum_c p(c)\log_2p(c)}
$$

这是字符边缘分布的熵（bits），不是完整语言序列的熵率。信息熵应使用全部字符的频率计算，而非截取后的 Top K。

### 9.5 相邻字符对统计

$$
n(a,b)=\sum_{i=1}^N\sum_{j=1}^{L_i-1}
\mathbf1[c_{i,j}=a,\ c_{i,j+1}=b].
$$

以 `banana` 为例，`ba` 出现 1 次、`an` 出现 2 次、`na` 出现 2 次。

```python
from collections import Counter

character_counts = Counter(text)
pair_counts = Counter(zip(text, text[1:]))
```

按文档独立统计，不跨文档边界计算相邻字符对。这里的字符对频率仅用于了解语料；后续 Byte-level BPE 处理字节或经过预分词的符号对，不直接复用此结果作为 BPE 训练统计。

---

## 十、数据可视化组件

### 10.1 `visualization.py`

绘图独立于统计与原始数据处理，只接收计算好的长度序列或频率数据：

```python
def plot_length_distribution(lengths, output_path: Path) -> None:
    ...


def plot_length_cdf(lengths, output_path: Path) -> None:
    ...


def plot_character_frequency(frequencies, output_path: Path) -> None:
    ...
```

采用 Matplotlib 保存 PNG，不需要交互式显示。空格、换行、制表符等字符使用明确的可读标签。绘图默认基于最终 Train 数据，配置可关闭。

### 10.2 输出图像

| 文件 | 横轴 | 纵轴 |
| --- | --- | --- |
| `document_length_distribution.png` | 文档字符长度区间 | 文档数 |
| `document_length_cdf.png` | 文档字符长度 | 累积比例 |
| `character_frequency.png` | 高频字符 | 相对频率 |

经验累积分布函数（CDF）：

$$
F_L(l)=P(L\leq l),\qquad
\boxed{\hat F_L(l)=\frac1N\sum_{i=1}^N\mathbf1[L_i\leq l]}.
$$

例如 P95 表示约 95% 的文档字符长度不超过该分位数。这为后续分析上下文长度提供初步依据，但最终仍需根据 Tokenizer 编码后的 Token 长度重新统计。

本方案不附带虚构的真实数据统计图，实际图像由本地语料处理后生成。

---

## 十一、数据存储组件

### 11.1 `storage.py`

```python
def read_documents(path: Path) -> Iterator[Document]:
    ...


def write_document(file, document: Document) -> None:
    ...


def write_json(path: Path, data: dict) -> None:
    ...


def compute_file_hash(path: Path) -> str:
    ...
```

JSONL 采用 UTF-8 编码，每条记录一行。文件由流水线统一打开、管理和关闭。文件哈希按二进制分块计算，不一次性读取整个文件。

```python
import json
from dataclasses import asdict


def write_document(file, document: Document) -> None:
    line = json.dumps(asdict(document), ensure_ascii=False)
    file.write(line + "\n")
```

输出 JSONL 使用 LF 换行，保证相同内容和序列化规则下的文件指纹可复现。

### 11.2 标准化记录示例

```json
{"source_id":"TinyStories-V2-GPT4:train:00000001","text":"Once upon a time, there was a little cat.","source_split":"train","split":"train","content_hash":"..."}
```

哈希值为示例占位符，实际实现必须保存完整的 64 位十六进制 SHA-256 字符串。

未来 Tokenizer 可直接读取 `Document.text`，不依赖原始格式。

### 11.3 输出目录设计

```text
data/processed/
└── TinyStories-V2-GPT4/
    ├── train.jsonl
    ├── dev.jsonl
    ├── test.jsonl
    ├── manifest.json
    ├── statistics.json
    └── figures/
        ├── document_length_distribution.png
        ├── document_length_cdf.png
        └── character_frequency.png
```

按数据集名称与版本隔离。已有非空输出目录默认不覆盖；新的处理实验可以配置新的输出目录。原始数据始终只读。`manifest.json` 最后写入，表示该次处理成功完成；未完成的输出不得供下游使用。

### 11.4 `manifest.json` 数据清单

示例结构（空数组、空对象和省略号为待填充的示意）：

```json
{
  "schema_version": 1,
  "dataset": {
    "name": "TinyStories",
    "version": "V2-GPT4",
    "source": "roneneldan/TinyStories",
    "revision": null
  },
  "source_files": [],
  "processing": {
    "normalization": "basic_v1",
    "hash_algorithm": "sha256",
    "deduplication": "exact",
    "test_priority": true
  },
  "splitting": {
    "method": "content_hash",
    "dev_ratio": 0.01
  },
  "sampling": {
    "train_ratio": 1.0,
    "seed": 42
  },
  "counts": {},
  "output_files": {},
  "data_fingerprint": "..."
}
```

实际运行需填充原始文件路径、大小和 SHA-256，处理阶段计数，输出文件大小和 SHA-256，完整处理配置，程序版本或可获取的 Git commit，以及数据指纹。记录上游许可与来源信息。

目前本地下载文件的 Hugging Face revision 尚未确认，不编造 revision；先记录为 `null` 并以本地文件 SHA-256 标识实际使用的数据。能够核实 revision 时再补充。

### 11.5 数据指纹

$$
F_{\mathcal D}=\operatorname{SHA256}\left(
\operatorname{serialize}[\mathcal C,H_{\mathrm{train}},H_{\mathrm{dev}},H_{\mathrm{test}}]
\right).
$$

其中 $\mathcal C$ 为规范化序列化后的数据处理规则，$H_{\mathrm{train}}$、$H_{\mathrm{dev}}$、$H_{\mathrm{test}}$ 为三个 JSONL 输出文件的 SHA-256。

序列化时固定字段顺序，不把时间戳、输出目录绝对路径等非语义、易变化信息纳入指纹。只要数据内容、输出顺序和处理规则相同，数据指纹就应相同；数据分区归属可以顺序无关，但 JSONL 文件指纹本身对记录顺序敏感。

---
## 十二、数据处理流水线

### 12.1 `prepare.py`

核心接口：

```python
from typing import Iterable


def prepare_documents(
    train_documents: Iterable[RawDocument],
    test_documents: Iterable[RawDocument],
    config: dict,
) -> dict:
    ...
```

接口接收通用文档迭代器，而不是 TinyStories 文件路径。可以传入 TXT/JSONL/Parquet/HF 数据读取器、内存测试数据或其他程序生成的文档。流水线不需要依赖数据源适配层的具体实现。

### 12.2 完整执行流程

```mermaid
flowchart TD
    I[初始化配置 / 输出文件 / 统计对象] --> T1[逐条读取 Test 原始文档]
    T1 --> T2[清洗、空文档过滤、计算哈希]
    T2 --> T3[Test 内部去重、构建 test_index]
    T3 --> T4[写入 test.jsonl]
    T4 --> R1[逐条读取 Train 原始文档]
    R1 --> R2[清洗、空文档过滤、计算哈希]
    R2 --> R3[排除与 Test 重复的文档]
    R3 --> R4[Train 候选内部去重]
    R4 --> P{内容哈希划分}
    P -->|Train| S[确定性抽样]
    P -->|Dev| D[更新基础统计]
    S --> ST[更新详细统计]
    ST --> W1[train.jsonl]
    D --> W2[dev.jsonl]
    W1 --> F[汇总统计、验证分区、计算文件哈希]
    W2 --> F
    F --> G[statistics.json 与 figures]
    G --> M[最后写入 manifest.json]
```

处理 Test 时只进行必要的完整性统计，完成其去重并建立索引后才允许处理 Train 候选。

### 12.3 核心流程伪代码

以下为实现结构，省略资源管理、计数、统计、配置检查和输出文件打开等细节，不是独立可运行程序。

```python
def prepare_documents(train_documents, test_documents, config):
    test_index = DeduplicationIndex()
    train_index = DeduplicationIndex()

    # 第一轮：处理 Test
    for raw in test_documents:
        text = normalize_text(raw.text)
        if not is_valid_text(text):
            continue

        content_hash = compute_content_hash(text)
        if test_index.contains(content_hash):
            continue

        test_index.add(content_hash)
        save_document(raw, text, content_hash, "test")

    # 第二轮：处理 Train 候选
    for raw in train_documents:
        text = normalize_text(raw.text)
        if not is_valid_text(text):
            continue

        content_hash = compute_content_hash(text)

        # Test 优先保留，避免测试数据泄漏
        if test_index.contains(content_hash):
            continue

        # 候选内部去重（抽样之前）
        if train_index.contains(content_hash):
            continue
        train_index.add(content_hash)

        split = assign_split(
            content_hash,
            config["splitting"]["dev_ratio"],
        )

        # 仅对 Train 抽样
        if split == "train":
            if not should_sample(
                content_hash,
                config["sampling"]["train_ratio"],
                config["sampling"]["seed"],
            ):
                continue

        save_document(raw, text, content_hash, split)
```

`save_document()` 表示流水线内部的文档构建、统计更新、写入等操作，无须新增公共组件。实际实现记录每个 `continue` 对应的过滤原因与数量，计数互斥。

### 12.4 数据数量守恒检查

定义：

- $N_{\mathrm{raw}}$：原始 Train 候选文档数（读取器实际产出的记录数）。
- $N_{\mathrm{empty}}$：空文档数量。
- $N_{\mathrm{cross}}$：与 Test 重复而过滤的数量。
- $N_{\mathrm{duplicate}}$：剩余 Train 候选内部重复数量。
- $N_{\mathrm{unsampled}}$：划为 Train 但未被抽样保留的数量。
- $N_{\mathrm{train}}$、$N_{\mathrm{dev}}$：最终两个分区的数量。

必须满足：

$$
\boxed{\begin{aligned}
N_{\mathrm{raw}}={}&N_{\mathrm{empty}}+N_{\mathrm{cross}}+N_{\mathrm{duplicate}}\\
&+N_{\mathrm{unsampled}}+N_{\mathrm{train}}+N_{\mathrm{dev}}.
\end{aligned}}
$$

Test 同样满足：

$$
N_{\mathrm{raw,test}}=N_{\mathrm{empty,test}}+N_{\mathrm{duplicate,test}}+N_{\mathrm{test}}.
$$

处理结束后自动验证数量守恒、三个输出分区非空（正式语料运行）、分区哈希隔离和输出文件完整性。统计计数与文件实际记录数一致。

---

## 十三、集中配置文件设计

### 13.1 `configs/data.yaml`

```yaml
dataset:
  name: TinyStories
  version: V2-GPT4
  source: roneneldan/TinyStories
  revision: null

source:
  format: delimited_text
  encoding: utf-8
  separator: "<|endoftext|>"

  files:
    train:
      path: data/raw/TinyStories/TinyStoriesV2-GPT4-train.txt
      source_split: train

    test:
      path: data/raw/TinyStories/TinyStoriesV2-GPT4-valid.txt
      source_split: validation

splitting:
  dev_ratio: 0.01

sampling:
  train_ratio: 1.0
  seed: 42

statistics:
  top_k: 50
  count_characters: true
  count_character_pairs: true
  plot_figures: true

output:
  directory: data/processed/TinyStories-V2-GPT4
```

配置中的 `source.files.train` 和 `source.files.test` 是原始数据角色；`source_split` 记录上游原始分区，不等同于内部 `split`。

配置不包含 Tokenizer、模型或训练参数。基础清洗、空文档过滤、精确去重和 Test 优先隔离是第一版固定规则；未来有明确对照实验需求时再引入相应策略配置。

### 13.2 `llm/config.py`

项目级配置模块第一版只实现：

```python
def load_config(path: Path) -> dict:
    ...


def resolve_path(path: str | Path) -> Path:
    ...
```

相对路径统一相对于项目根目录解析，而非依赖偶然的工作目录。通用配置模块只负责 YAML 加载和路径解析，数据准备相关校验由阶段入口或流水线完成。

必要校验：

- 数据源格式受支持、文件存在、分隔符非空且不包含换行符。
- `0 < dev_ratio < 1`；`0 < train_ratio <= 1`；`seed` 为整数。
- `top_k` 为正整数，统计开关组合合理；若关闭字符频率，则跳过对应图。
- 输出目录不覆盖已有非空结果，也不指向原始数据目录。

不引入复杂的配置继承、注册器或配置合并机制。相应阶段有需求时再扩展。

---

## 十四、程序运行入口

### 14.1 `scripts/prepare_data.py`

保持入口简洁，仅负责读取配置、构建数据源和调用流水线。

```python
from pathlib import Path

from llm.config import load_config
from llm.data.sources import create_source
from llm.data.prepare import prepare_documents

CONFIG_PATH = Path("configs/data.yaml")


def main():
    config = load_config(CONFIG_PATH)

    train_documents = create_source(config, role="train")
    test_documents = create_source(config, role="test")

    prepare_documents(
        train_documents=train_documents,
        test_documents=test_documents,
        config=config,
    )


if __name__ == "__main__":
    main()
```

`create_source()` 在 `sources.py` 中作为简单格式分派函数：

```python
def create_source(config, role):
    source = config["source"]

    if source["format"] == "delimited_text":
        ...  # 读取角色对应路径及配置，返回 RawDocument 迭代器
    else:
        raise ValueError(f"Unsupported format: {source['format']}")
```

未来新增格式只需要增加对应读取函数和分派分支，不修改 `prepare_documents()` 的内部逻辑。创建生成器不应提前加载全部文件。

### 14.2 运行方式

实现完成后，从仓库根目录执行：

```powershell
python -m pip install -r requirements.txt
python -m pytest tests/ -v
python -m scripts.prepare_data
```

实验参数集中修改 `configs/data.yaml`，不要求每次输入大量命令行参数。

### 14.3 运行进度输出

使用 `tqdm` 显示已处理文档数量、处理速度与耗时。因为流式读取开始时不一定知道总文档数，不为显示百分比而额外预扫描全部文件。

模拟输出（所有数字仅为说明格式，不是真实统计）：

```text
[Data Preparation]
Dataset: TinyStories-V2-GPT4
Output: data/processed/TinyStories-V2-GPT4

[1/5] Processing test documents
[2/5] Processing train documents
[3/5] Computing statistics
[4/5] Generating figures
[5/5] Validating dataset and saving manifest

Data preparation completed.
Train documents:       1,975,050
Dev documents:            19,950
Test documents:           24,990
Cross-split duplicates after processing: 0
```

同时在统计报告中单独记录原始数据跨集合重复过滤数量，不能将其与处理完成后的跨分区重复数量混淆。

---

## 十五、组件依赖关系

```mermaid
flowchart TD
    SCRIPT[scripts/prepare_data.py] --> CONFIG[llm/config.py]
    SCRIPT --> SOURCE[sources.py]
    SCRIPT --> PREP[prepare.py]
    SOURCE --> RECORD[records.py]
    PREP --> RECORD
    PREP --> CLEAN[cleaning.py]
    PREP --> DEDUP[deduplication.py]
    PREP --> SPLIT[splitting.py]
    PREP --> STATS[statistics.py]
    PREP --> VIZ[visualization.py]
    PREP --> STORAGE[storage.py]
    STORAGE --> RECORD
```

箭头表示调用或代码依赖方向。`prepare.py` 是唯一的数据处理流程协调者，独立组件原则上不直接互相调用：

- `cleaning.py` 不调用 `deduplication.py`。
- `deduplication.py` 不调用 `splitting.py`。
- `statistics.py` 不调用 `sources.py`。
- `visualization.py` 不读取原始数据集，也不重新计算清洗结果。
- `storage.py` 不执行清洗、去重或数据划分。
- `llm/` 不反向依赖 `scripts/`。

`records.py` 只提供基础数据结构，无业务依赖。替换单一处理算法时，由 `prepare.py` 负责重新组合，不修改其他组件。未来若确实需要在一次运行中比较不同策略，再引入函数注入等简单可插拔机制。

---

## 十六、测试方案

### 16.1 单元测试

| 测试文件 | 测试内容 |
| --- | --- |
| `test_sources.py` | 多行、同一行多个分隔符、连续分隔符、末尾无分隔符、CRLF、严格解码及 ID 稳定性 |
| `test_cleaning.py` | 空白处理、换行统一、内部内容保留及幂等性 |
| `test_deduplication.py` | 相同文本哈希一致、不同文本区分、重复检测 |
| `test_splitting.py` | 划分可复现、顺序无关、抽样边界与种子复现 |
| `test_statistics.py` | 字符、字符对、均值、方差、分位数及信息熵 |
| `test_storage.py` | JSONL 读写一致、Unicode 和内部换行、文件指纹 |
| `test_prepare.py` | 完整流水线、Test 优先、三集合隔离、数量守恒、输出复现 |

使用 `pytest` 的临时目录和小型模拟语料，不依赖本地完整 TinyStories 文件，不写入真实实验数据目录。

### 16.2 可手算的统计测试样本

```python
documents = ["banana", "apple", "banana", "", "cat"]
```

初始文档数为 5，空文档数为 1，重复文档数为 1，去重后得到 `['banana', 'apple', 'cat']`。

文档长度 $L=[6,5,3]$，总字符数 14，均值与总体方差：

$$
\mu_L=\frac{14}{3}\approx4.6667,
\qquad
\sigma_L^2=\frac{14}{9}\approx1.5556.
$$

| 字符 | 次数 |
| --- | ---: |
| a | 5 |
| n | 2 |
| p | 2 |
| b | 1 |
| l | 1 |
| e | 1 |
| c | 1 |
| t | 1 |
| **合计** | **14** |

全部相邻字符对数为 $(6-1)+(5-1)+(3-1)=11$。测试可直接比较这些手算结果与程序输出；该算例用于测试清洗去重及统计组件，不要求三个内部分区均非空。

### 16.3 验证数据集无关性

除模拟 TinyStories 格式外，构造其他主题及分隔符的语料：

```text
Quantum mechanics describes physical systems.
===END===
A qubit is a two-level quantum system.
===END===
Entanglement is a quantum resource.
```

将读取器参数设为 `separator="===END==="`，使用完全相同的处理组件。另直接构造 `RawDocument` 列表及独立测试源，调用 `prepare_documents()`，证明流水线不依赖文件读取器。集成测试应选用能够覆盖 Train/Dev/Test 各分区的固定样本。

### 16.4 其他集成验证

- 输入同样的文件与配置，在不同空输出目录重新运行，三个 JSONL 和数据指纹一致。
- 测试原始 validation 中的重复内容优先保留，训练候选中的对应文本被删除。
- 修改抽样比例不影响 Dev/Test 的文档集合。
- 清洗、去重、未抽样和保留数量满足守恒等式。
- 不覆盖已有非空输出目录；异常退出不能留下表示成功的 manifest。

### 16.5 执行测试

```powershell
python -m pytest tests/ -v
```

---

## 十七、Python 依赖

当前阶段不需要 GPU、PyTorch、Transformers 或 Hugging Face datasets。

`requirements.txt` 中当前实际需要的第三方依赖：

```text
numpy
matplotlib
PyYAML
tqdm
pytest
```

| 库 | 用途 |
| --- | --- |
| NumPy | 数值统计、分位数 |
| Matplotlib | 统计图绘制 |
| PyYAML | YAML 配置读取 |
| tqdm | 流式处理进度 |
| pytest | 单元测试、集成测试 |

文件读取、路径、JSON、SHA-256、数据类、计数器和类型标注采用 Python 标准库。实现后根据本机实际验证情况记录依赖版本，不提前锁定未经测试的版本。

---

## 十八、工程实施顺序

| 步骤 | 文件 | 完成内容 |
| --- | --- | --- |
| 1. 基础接口与数据读取 | `config.py`、`records.py`、`sources.py` | 逐条读取文档，检查格式、边界和 source_id |
| 2. 基础处理组件 | `cleaning.py`、`deduplication.py`、`splitting.py` | 手算样本验证清洗、哈希、去重、划分 |
| 3. 统计与可视化 | `statistics.py`、`visualization.py` | 验证统计数学结果和输出图 |
| 4. 存储组件 | `storage.py` | JSONL 往返读取与文件哈希 |
| 5. 流水线集成 | `prepare.py`、`scripts/prepare_data.py` | 跨分区去重、抽样、进度、统计清单和指纹 |
| 6. 完整测试与实验 | `tests/`、`README.md`、`ARCHITECTURE.md`、`data/README.md`、`tests/README.md` | 微型测试、全量本地语料实验、文档同步 |

实施过程中根据各组件的测试结果逐步推进。文档同步应将数据集版本明确为 V2-GPT4，并更新通用文档接口、配置、输出目录及当前功能状态。不修改无关的模型和训练模块。

---

## 十九、第一阶段验收标准

- [ ] **数据接口**：定义统一 `RawDocument` 与 `Document`。
- [ ] **数据读取**：支持分隔符文本的流式读取，正确保留多行文档。
- [ ] **文本清洗**：正确规范化文本，满足幂等性。
- [ ] **数据去重**：删除内部重复和跨集合精确重复。
- [ ] **数据划分**：生成相互隔离的 Train、Dev、Test。
- [ ] **数据抽样**：支持独立、确定性的训练文档抽样。
- [ ] **数据统计**：正确生成长度、字符及字符对统计。
- [ ] **可视化**：默认生成三张统计图。
- [ ] **数据存储**：JSONL 可保存并重新读取，记录内容哈希。
- [ ] **可复现性**：相同输入及配置得到相同数据指纹。
- [ ] **通用性**：通过非 TinyStories 数据源及内存数据源测试。
- [ ] **数学正确性**：通过手算样本与数量守恒检查。
- [ ] **集成测试**：所有本阶段测试通过。
- [ ] **真实数据**：完成本地 TinyStories 全量数据处理并检查结果。
- [ ] **项目文档**：同步 README、ARCHITECTURE、数据和测试说明。

本方案为待实施工程指导，不能将以上未运行的测试标记为已通过。

---

## 二十、与下一阶段 Tokenizer 的接口

本阶段完成后，Tokenizer 只需要读取标准化训练数据：

```python
from llm.data.storage import read_documents


def training_text_iterator(train_path):
    for document in read_documents(train_path):
        yield document.text
```

未来调用示意：

```python
tokenizer.train_from_iterator(
    training_text_iterator(train_path),
    trainer=trainer,
)
```

Tokenizer 只能从 Train 学习。Dev 和 Test 在 Tokenizer 冻结后可以用相同 Tokenizer 编码，以供后续验证与评估。

```mermaid
flowchart TD
    A[阶段 1：原始数据准备] --> B[阶段 2：Tokenizer 训练]
    B --> C[阶段 3：语料 Token 化]
    C --> D[训练样本构造：Input / Target]
    D --> E[Transformer 前向传播]
    E --> F[Loss / Gradient / Update]
```

后续任何模型、Tokenizer 或训练组件不应直接依赖 TinyStories 原始文件。下一阶段重点研究 Byte-level BPE 的符号对频率、迭代合并、词表构建、编码与解码及信息压缩。

---

## 二十一、最终设计总结

整个数据准备过程可以表示为相互解耦的映射：

$$
\begin{aligned}
\text{Raw File}
&\xrightarrow{f_{\mathrm{source}}}\text{RawDocument}\\
&\xrightarrow{f_{\mathrm{clean}}}\text{Cleaned Text}\\
&\xrightarrow{f_{\mathrm{hash}}}\text{Content Hash}\\
&\xrightarrow{f_{\mathrm{dedup}}}\text{Unique Documents}\\
&\xrightarrow{f_{\mathrm{split}}}\text{Partitioned Documents}\\
&\xrightarrow{f_{\mathrm{sample}}}\text{Selected Documents}\\
&\xrightarrow{f_{\mathrm{storage}}}\text{Standard Corpus}.
\end{aligned}
$$

上述为概念流程，各阶段仍保留必要的原文和来源元数据；不是用哈希值取代正文。统计组件作为旁路观察者，不改变数据本身。每个处理组件具备明确的输入、输出与数学意义，可以独立测试及替换。

| 设计事项 | 最终选择 |
| --- | --- |
| 数据源抽象 | 通用分隔符文本读取器 |
| 数据对象 | RawDocument / Document |
| 组件封装 | 普通函数为主，有状态组件使用类 |
| 读取方式 | 流式生成器 |
| 文本清洗 | 最小必要规范化 |
| 去重 | SHA-256 精确去重 |
| 数据隔离 | Test 优先保留 |
| Train/Dev 划分 | 确定性内容哈希 |
| 默认比例 | 99% / 1% |
| 训练抽样 | 独立哈希及种子 |
| 输出格式 | UTF-8 JSONL |
| 输出组织 | 按数据集及版本隔离 |
| 实验复现 | Manifest 与数据指纹 |
| 运行环境 | CPU |
| 软件设计 | KISS、YAGNI、低耦合 |

### 实施边界与已知局限

- 本方案新增七个数据处理模块，并复用现有的 `sources.py`、`prepare.py` 和脚本入口。未实际修改 GitHub 仓库、未运行本地语料。
- 默认比例、抽样策略、JSONL 格式及输出组织是本方案的工程设计选择，并非经实验确定的最优配置。
- 本地语料真实统计量、文件哈希和上游 revision 尚未确认，需要实施阶段获取。官方数据来源：[roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)。
- 只进行精确去重，不能保证排除语义近重复或局部重叠。
- 默认清洗适合自然语言语料；对代码等保留边界空白的需求应单独调整清洗策略。
- 流式读取不意味着整个流水线内存恒定：哈希集合、长度数组与字符对计数仍会随数据规模或字符种类增长。
- 本 Markdown 版保留上一版方案的设计、接口、公式与验收内容，将交互式图表替换为 Mermaid、表格、静态公式或文字说明，并补充少量实现边界说明；不改变核心工程决策。
