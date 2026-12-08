# TinyLLM 第二阶段工程实施方案 v1.0

**阶段：Tokenizer Training & Evaluation（分词器训练与评价）**  
**日期：2026-12-08**  
**仓库：** [Yggdrasils/TinyLLM](https://github.com/Yggdrasils/TinyLLM) · `main`  
**方案基线：** `889ef70e06f597b3d4aa6eecb4425c517b3f5c4d`

> 本文为 Codex 工程实施指导，不代表程序已实现或实验已完成。目标是在不改变第一阶段数据产物的前提下，实现通用 Byte-level BPE Tokenizer、教学版 BPE 和词表规模对照实验，为后续语料 Token 化及 Transformer 训练提供冻结的分词器。

## 1. 当前状态与阶段边界

### 1.1 已有基础

已检查当前仓库的 `ARCHITECTURE.md`、`README.md`、`configs/tokenizer.yaml`、`llm/config.py`、`llm/data/storage.py`、`llm/data/splitting.py`、`llm/data/prepare.py`、Tokenizer/编码入口、测试说明及 `.gitignore`。

第一阶段的实际运行结果（仓库记录）：

| 分区 | 文档数量 | 本阶段用途 |
|---|---:|---|
| Train | 2,690,350 | 学习词表、训练样本频率分析 |
| Dev | 27,144 | 冻结分词器的评价与词表选择 |
| Test | 27,630 | 本阶段不读取、不评价，保留最终测试 |

默认数据目录：`data/processed/TinyStories-V2-GPT4/`。训练正文约 2,164,078,259 UTF-8 字节；实际运行应从本地文件和 Manifest 核实，不将上述数值写死在代码中。第一阶段记录的指纹为 `873e96ba33961381546312cbd35e98013aee8e9008c405b63e2e6ccfc1c4e427`，测试为 98 项通过。当前环境记录为 Windows、Python 3.12.14、32 GB 内存；Tokenizer 阶段以 CPU 为主。

现有 `llm/tokenization/tokenizer.py`、`scripts/train_tokenizer.py`、`configs/tokenizer.yaml` 尚为占位。`llm/data/tokenize.py`、`scripts/tokenize_data.py` 和 `llm/tokenization/chat_template.py` 也是占位。

### 1.2 本次范围

- 教学版 BPE：使用纯 Python 重现六轮手算、展示频率和 Rank，独立测试，不处理完整语料。
- 实际分词器：使用 Hugging Face `tokenizers`（不是 `transformers`）训练 Byte-level BPE，冻结后提供统一编解码、批量编码、词表查询和保存加载接口。
- 实验：比较 1024、2048、4096、8192、16384 五种目标总词表大小；所有候选共享相同训练子集与 Dev 评价语料。
- 统计：压缩效率、Token 频率与熵、长度分布、上下文覆盖、编解码一致性、速度与近似计算成本；生成可阅读的 CSV、JSON、PNG。
- 选择：保留各候选产物，通过实测推荐下一阶段候选，但不将压缩效率最优等同于模型质量最优。

本阶段不实现全量语料 Token 分片、mmap、滑动窗口、标签移位、DataLoader、Transformer、SFT 模板、WordPiece/Unigram、词素分词、定制 Trie/FST/堆编码器等。总体架构原先将 Tokenizer 与离线编码归在同一实施顺序内，本方案进一步拆为两个独立子阶段：Phase 02 训练与评价，Phase 03 离线 Token 化及后续样本组织。保留上述占位文件，不提前实现。

## 2. 核心设计原则与数据流

1. 数据源无关：真实训练器接收文本迭代器，不知道 TinyStories、JSONL 或数据路径。
2. 训练、编解码、评估、绘图独立：使用成熟库实现实际 BPE，自己实现教学算法与数学指标。
3. 只在 Train 学习词表；Dev 只调用冻结编码器；Test 本阶段不打开。
4. 不重新清洗文本，不删除空格、换行、标点或大小写；正文编码不自动添加 EOS/BOS/PAD，不自动截断。
5. 默认不覆盖已有实验结果，不修改原始数据、第一阶段结果或历史 Tokenizer。
6. 使用简单函数和必要的一个分词器类，不建立抽象基类、注册框架、复杂插件机制或自制缓存。

```mermaid
flowchart TD
    A["Phase 01: Train JSONL + Manifest"] --> B["通用 Document 读取与确定性抽样"]
    B --> C["Iterable of text / batches"]
    C --> D["Byte-level BPE trainer"]
    D --> E["冻结 Tokenizer: vocab + merges + pipeline"]
    F["Dev JSONL"] --> G["冻结编码器评价"]
    B --> G
    E --> G
    G --> H["频率 / 熵 / 长度 / BPT / 性能"]
    H --> I["各候选报告与对照 CSV、PNG"]
    E --> J["Phase 03: 选定 Tokenizer + 离线编码"]
    K["微型内存语料"] --> L["纯 Python 教学 BPE"]
    L --> M["逐轮合并与手算校验"]
```

教学版不作为实际语料分词器的后端，两条路线没有相互调用关系。实际编码性能交给 Rust 后端及批量接口；项目本身不重复实现其内部优化。

## 3. 文件结构及修改范围

```text
TinyLLM/
├── configs/
│   └── tokenizer.yaml                 # 实现：集中实验配置
├── llm/
│   ├── config.py                     # 复用，不改
│   ├── data/
│   │   ├── storage.py                # 复用 read_documents / write_json / compute_file_hash
│   │   ├── splitting.py              # 复用 should_sample
│   │   └── tokenize.py               # 保留占位，Phase 03
│   └── tokenization/
│       ├── __init__.py
│       ├── bpe_demo.py               # 新增：教学版 BPE 数学过程
│       ├── tokenizer.py              # 实现：真实 BPE 训练、保存、加载、编解码
│       ├── evaluation.py             # 新增：通用指标与冻结编码器评价
│       ├── visualization.py          # 新增：只依赖指标数据的绘图
│       ├── experiment.py             # 新增：数据适配、实验调度、报告与指纹
│       └── chat_template.py          # 保留占位，后训练阶段
├── scripts/
│   ├── demo_bpe.py                   # 新增：重现手算过程
│   ├── train_tokenizer.py            # 实现：训练候选并评价、汇总
│   ├── inspect_tokenizer.py          # 新增：加载既有分词器，观察编码/解码
│   └── tokenize_data.py              # 保留占位，Phase 03
├── tests/
│   ├── test_bpe_demo.py
│   ├── test_tokenizer.py
│   ├── test_tokenizer_evaluation.py
│   ├── test_tokenizer_visualization.py
│   └── test_tokenizer_experiment.py
├── artifacts/tokenizer/              # 本地产物，不提交 Git
├── docs/TinyLLM_Phase02_Tokenizer_v1.0.md
├── README.md
├── ARCHITECTURE.md
├── data/README.md
├── tests/README.md
└── requirements.txt
```

| 组件 | 输入 → 输出 | 允许依赖 |
|---|---|---|
| `bpe_demo.py` | 加权基础符号片段 → 合并历史、教学词表 | 标准库 |
| `tokenizer.py` | 文本流/Token IDs → 冻结模型/Token IDs/文本 | `tokenizers`、标准库 |
| `evaluation.py` | 文本流 + 冻结编码器 → 指标、频率、长度 | `tokenizer.py`、NumPy、标准库 |
| `visualization.py` | 指标与计数 → PNG | NumPy、Matplotlib |
| `experiment.py` | YAML 配置、标准文档与 Manifest → 独立实验产物 | 上述组件及已有 `llm.data`/`llm.config` |
| `scripts/` | 命令行参数 → 调用对应模块 | `llm/` |

通用训练器和评价器不导入 `llm.data.sources` 或 `llm.data.prepare`。未来采用数据库或 Parquet，只需提供等价的文本迭代器，或在实验层转换为现有 Document 接口。

## 4. 教学版 BPE（独立的可验证数学基线）

### 4.1 接口

采用普通函数，具体内部结构由实现者保持简洁：

```python
def train_demo_bpe(
    pieces: dict[tuple[str, ...], int],
    initial_vocab: list[str],
    target_vocab_size: int,
    min_frequency: int = 1,
) -> dict: ...

def encode_demo_piece(piece: str, vocab: dict, merges: list) -> list[int]: ...

def decode_demo(ids: list[int], vocab: dict) -> str: ...
```

`pieces` 为基础字符序列及其出现权重；教学入口按照之前约定的保留前导空格方式构造片段。训练函数不负责通用正则预分词；`encode_demo_piece` 只接受一个片段，入口再拼接不同片段的输出。不要用字符串 `␣` 代替真实空格存入词表，它仅是显示记号。

### 4.2 算法与验收结果

设片段权重为 $f_i$，第 $k$ 轮的符号序列为 $u_i^{(k)}$：

$$
n_k(a,b)=\sum_i f_i\sum_{j=1}^{|u_i^{(k)}|-1}
\mathbf 1[(u_{i,j}^{(k)},u_{i,j+1}^{(k)})=(a,b)].
$$

选择最大频率，若并列则选择 Token ID 二元组字典序最小者。每轮对各片段从左向右执行非重叠合并，重新统计，不跨片段边界。停止条件为达到目标大小、没有候选或最大频率低于阈值。每轮记录完整候选频率、选择规则、实际合并次数、更新序列与词表。重叠例 `aaaa` 的 `(a,a)` 频数为 3，但实际合并为 2；必须测试。

固定课堂语料：

```text
low low low
low lower lower
low lowest
```

片段及权重：`low` ×3、`␣low` ×2、`␣lower` ×2、`␣lowest` ×1。初始词表 ID 0–7 依次为 `␣, e, l, o, r, s, t, w`，目标 14，初始符号总数 36。

| Rank | 合并 | 新 ID | 实际合并数 | 总符号数 |
|---:|---|---:|---:|---:|
| 0 | 初始 | — | — | 36 |
| 1 | l + o → lo | 8 | 8 | 28 |
| 2 | lo + w → low | 9 | 8 | 20 |
| 3 | ␣ + low → ␣low | 10 | 5 | 15 |
| 4 | ␣low + e → ␣lowe | 11 | 3 | 12 |
| 5 | ␣lowe + r → ␣lower | 12 | 2 | 10 |
| 6 | s + t → st | 13 | 1 | 9 |

编码 `low lowest lower` 必须得到 `[9,11,13,12]`；编码 `low west` 必须得到 `[9,0,7,1,13]`；解码逐字恢复。`lowest` 无前导空格时为 `[9,1,13]`。初始字符不存在时明确报错，不实现 UNK。教学编码只查询当前相邻对的有效 Rank，选择最小者，直到没有可用规则；不实现堆或 FST。测试 `bc` Rank 1、`ab` Rank 2 时 `abc` 编码为 `[a,bc]`，证明不是最长匹配。

运行 `python -m scripts.demo_bpe`，在控制台打印每轮完整结果、最后词表/merge 表、长度缩减 75% 与编码解码演示。教学版 ID、并列策略和预分词不要求与 Rust 库完全相同，不把它用于实际模型训练。

## 5. 实际 Byte-level BPE 分词器

### 5.1 固定的基础流水线

使用 `tokenizers.Tokenizer(models.BPE(...))`、`pre_tokenizers.ByteLevel`、`decoders.ByteLevel` 和 `trainers.BpeTrainer`。本阶段只引入 `tokenizers` 这一项新的运行依赖，不引入 PyTorch、Transformers、datasets。

| 设置 | 本方案选择 | 理由 |
|---|---|---|
| Normalizer | 无 | 第一阶段已清洗；不引入不可逆转换 |
| Pre-tokenizer | ByteLevel，`add_prefix_space=False`，`use_regex=True` | 保留原始空格；使用 GPT-2 风格边界 |
| 基础字节 | `ByteLevel.alphabet()` 全部 256 项 | 不依赖英语或见过的字符 |
| BPE | `unk_token=None`，无 dropout | 完整字节覆盖；确定性编码 |
| Trainer | `BpeTrainer(vocab_size=..., min_frequency=2, ...)` | 词表预算含特殊项，避免单次出现的低频合并 |
| Decoder | ByteLevel | 先恢复字节流，再解码文本 |
| Post-processor | 不添加 | 正文与结构控制分离 |
| Padding/truncation | 禁用 | 保留全文，留待后续样本构造 |

`ByteLevel.alphabet()` 返回内部字节到可显示 Unicode 符号映射所用字母表，库分配的实际 Token ID 不要求等于原始字节值。词表中 `Ġ` 等内部表示并非额外插入的普通文本字符。不要逐 Token UTF-8 解码后再拼接，因为 Token 可能只是一个多字节字符的一部分。

参考用法（示意，实际以安装版本测试为准）：

```python
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

tokenizer = Tokenizer(models.BPE(unk_token=None, dropout=None))
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
    add_prefix_space=False, use_regex=True
)
tokenizer.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=target_vocab_size,
    min_frequency=min_frequency,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    special_tokens=special_tokens,
    show_progress=True,
)
tokenizer.train_from_iterator(text_batches, trainer=trainer)
```

`text_batches` 为 `Iterable[list[str]]`（或逐条文本迭代器）；每个字符串是独立文档，不把不同文档拼成一个训练字符串。批量大小只用于减少 Python 调用与控制内存，不改变语料范围。训练结束立即冻结，不再调用 `train`、`add_tokens` 或 `add_special_tokens` 修改它。

### 5.2 特殊 Token 与正文边界

沿用仓库架构的 5 个角色/结构控制项，固定以下字符串及顺序：

| 名称 | 文本表示 | 期望 ID | 本阶段 |
|---|---|---:|---|
| PAD | `<pad>` | 0 | 预留，不自动填充 |
| BOS | `<bos>` | 1 | 预留，不自动添加 |
| EOS | `<eos>` | 2 | 预留，Phase 03 每篇故事追加一次 |
| USER | `<user>` | 3 | 预留，后训练使用 |
| ASSISTANT | `<assistant>` | 4 | 预留，后训练使用 |

训练后从实际词表读取 `token_to_id()` 并核对，而不是仅凭表中数字假定正确；保存映射。无必要增加 `<unk>`：256 基础字节覆盖所有合法 Unicode 文本的 UTF-8 表示。

**控制符冲突规则（首版）**：普通正文中若含上述保留字面字符串，明确报错并给出文档 `source_id`（或输入位置），不静默将其当作控制 ID 或删除；不得通过替换原文绕过。普通文本往返保证限定于合法 Unicode、无保留字面字符串的输入。训练输入、评价输入及公开正文编码 API 都要遵守该规则。未来需要支持包含保留字面串的代码/语料时，再增加字面文本与结构控制独立编码路径；此限制必须写入 README。角色符号作为结构控制由显式 ID 拼接，不靠普通文本编码隐式插入。

`encode(text)` 默认 `add_special_tokens=False`。`decode(ids, skip_special_tokens=False)` 默认保留特殊项；正文往返使用这一明确口径。若调用者要求隐藏控制符，显式 `skip_special_tokens=True`。任意模型生成的 IDs 可能形成非法 UTF-8 字节串；采用库的解码行为并记录，不对任意生成序列承诺无损。禁止把 Tokenizer 阶段的控制 ID 当作正文统计位置。

### 5.3 统一接口

```python
class BPETokenizer:
    @classmethod
    def train(cls, texts, *, vocab_size: int, min_frequency: int,
              special_tokens: list[str], show_progress: bool = True): ...

    @classmethod
    def load(cls, path): ...
    def save(self, path) -> None: ...
    def encode(self, text: str) -> list[int]: ...
    def encode_batch(self, texts: list[str]) -> list[list[int]]: ...
    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str: ...
    def token_to_id(self, token: str) -> int | None: ...
    def id_to_token(self, token_id: int) -> str | None: ...
    def get_vocab(self) -> dict[str, int]: ...
    @property
    def vocab_size(self) -> int: ...
```

可增加一个轻量 `pre_tokenize(text)` 观察接口用于 inspect，返回库生成的片段，不参与模型训练流程的协调。这里不要求创建可替换后端的 ABC；未来需要其他算法时再按实际接口扩展。模型训练只能使用 `vocab_size` 的实际值，不使用目标大小代替实际值。若因频率门槛导致未达到目标，保存实际值、实际 merge 数和停止事实，不填充伪 Token。

### 5.4 为什么目标大小不等于固定 merge 数

在每次有效合并增加一个新词表项时：

$$M_{\mathrm{target}}=V_{\mathrm{target}}-256-5.$$

| 目标总词表 | 目标有效扩词次数 |
|---:|---:|
| 1024 | 763 |
| 2048 | 1787 |
| 4096 | 3835 |
| 8192 | 7931 |
| 16384 | 16123 |

`min_frequency` 和语料本身可能限制实际扩词；以序列化模型中的 merge 表与实际词表为准。不同词表大小分别调用相同训练器，不要求通过裁剪一个大词表生成小词表；这避免对库内部规则作不必要假设。训练器的并列处理以安装版本为准，不声称与教学版一致。

## 6. 数据接入、抽样与实验控制

### 6.1 输入检查

`experiment.py` 使用已有 `load_config`、`resolve_path`、`read_documents`、`should_sample`、`compute_file_hash`、`write_json`。启动时读取 Phase 01 的 `manifest.json`（schema_version 1），确认 `data_fingerprint`、`output_files["train.jsonl"]`、`output_files["dev.jsonl"]` 与 `validation` 存在，核对 train/dev 文件大小和 SHA-256；预期记录数使用 `validation.document_counts`。不打开 `test.jsonl`。每次实际迭代检查 `document.split` 与预期一致，统计读取/抽取数量；不能把 Dev 传给 `train()`。不直接读取原始 TinyStories TXT，不重新切分或清洗。

### 6.2 确定性训练子集

复用第一阶段 `should_sample(content_hash, ratio, seed)`：

$$h_s=\operatorname{SHA256}(\operatorname{UTF8}(\text{seed}:h_i)),\qquad
\operatorname{keep}(i)=\mathbf1[\operatorname{int}(h_s)<\rho\,2^{256}].$$

对五个词表使用相同 seed、比例和文档顺序，保证语料一致。使用独立可重建的生成器工厂，每个候选重新创建迭代器，不能重复消费已耗尽的生成器。抽样仅影响 Train，Dev 默认完整评价；无需重新生成第一阶段数据。记录抽样数量、正文字符数、字节数、顺序相关样本指纹（对选中 `content_hash` 按固定 LF 分隔依次更新 SHA-256），验证每个候选一致。

### 6.3 实验梯度

| 实验 | train_ratio | 目标词表 | 目的 |
|---|---:|---|---|
| smoke | 0.001 | 1024 | 验证真实数据接口与产物，约 2690 篇训练故事 |
| sweep（默认） | 0.1 | 1024/2048/4096/8192/16384 | 五组公平比较，约 26.9 万篇训练故事 |
| full | 1.0 | 用户选择的候选（如 8192） | 使用全部训练集训练最终候选并重新评价 |

抽样文档数仅为期望值。0.1 是考虑当前 32 GB 内存与五次重复训练所作的起始工程选择，不是经验最优比例。若内存与时间允许，也可用 1.0 重新做全部五组对照。子集比较不能替代全量比较，若全量复训改变词表或效果，应使用全量结果进行下一阶段决策，记录差异。

流式读取不等于训练常数内存：BPE trainer 仍需存储不同预分词片段及符号对统计。禁止把整个 JSONL 加载为 list；逐批文本输入，每次训练/评价完一个候选再进行下一个，观察本机内存。无需并行运行五次训练，不承诺 32 GB 一定可处理全量。失败保留既有完整候选，不覆盖旧结果，使用更小比例、新目录重新实验。

## 7. Tokenizer 评价组件及数学指标

### 7.1 接口与评价集合

```python
def evaluate_tokenizer(tokenizer: BPETokenizer, texts, *, batch_size: int,
                       context_lengths: list[int], rare_thresholds: list[int],
                       verify_roundtrip: bool = True) -> dict: ...
```

`texts` 为字符串迭代器；评价器不关心分区或数据集。实验层分别在同一训练子集、完整 Dev 上调用；统计字段明确区分 `train_sample` 与 `dev`，不混合。训练子集频率用于低频 Token 分析，Dev 用于编码效率和泛化比较。所有评价默认逐批 encode_batch，独立维护每篇文档长度，统计正文并虚拟计入 EOS 长度；不保存完整 Token 流。只保存各文档长度（或等价的直方计数）、长度分布、`V` 维频率计数器和少量展示样例。

### 7.2 编码效率

对 $N$ 篇文档，定义 $B$ 为正文 UTF-8 总字节数，$C$ 为 Unicode 字符数，$T$ 为普通 Token 总数：

$$\mathrm{BPT}=B/T,\qquad \mathrm{CPT}=C/T,\qquad
r_{\mathrm{reduce}}=1-T/B.$$

最后一个指标相对于逐字节编码的长度缩减率，不是磁盘压缩率。使用全体分母汇总，不平均各文档的 BPT。虚拟 EOS 后总数 $T_{\mathrm{EOS}}=T+N$，单独报告；BPT/CPT 的默认分母不包含 EOS。另报告相对 8192 基线的 Token 数差异（同一评价集）。

### 7.3 Token 频率、熵和有效词表

令 $n_i$ 为正文中 Token ID $i$ 的出现次数，$\sum_i n_i=T$：

$$p_i=n_i/T,\qquad H=-\sum_{n_i>0}p_i\log_2 p_i,\qquad V_{\mathrm{eff}}=2^H.$$

普通词表大小 $V_o=V_{\mathrm{actual}}-5$。词表利用率、低频比例：

$$U=\frac{\#\{i\in\mathcal V_o:n_i>0\}}{V_o},\qquad
R(m)=\frac{\#\{i\in\mathcal V_o:n_i<m\}}{V_o}.$$

默认 $m=10,100,1000$，包含零频项，且另列零频数量，避免因特殊 Token 预留导致指标失真。报告基础字节项、合并项分别的零频/利用率（按实际模型词表分类）。低频比例依赖样本规模，不将训练子集与全量结果直接当作等规模对照。保存完整 Token ID、内部 token 表示、计数和概率；包括零频项，特殊项标记并排除上述普通词表指标。

一元 Token 模型的训练样本最优 NLL 为 $H\ln2$；按字节归一化的边缘熵估计：

$$H_{\mathrm{byte}}^{(1)}=\frac{H}{\mathrm{BPT}}.$$

这不是实际 Transformer BPB，也不等于完整文本熵率。可额外报告归一化熵 $H/\log_2 V_o$；Token 熵越大或越小本身都不代表分词器更优。暂不实现 N-gram 模型训练。

### 7.4 长度分布与上下文覆盖

对第 $i$ 篇文档的正文长度 $t_i$，另定义带一个 EOS 的长度 $l_i=t_i+1$。保存正文和 EOS 两种口径的 min/max、mean、总体 std、P25/P50/P75/P90/P95/P99。上下文覆盖统一采用 $l_i$：

$$F(L)=\frac1N\sum_i\mathbf1[l_i\le L].$$

默认评价 128、256、512、1024 四种长度，并记录超过阈值的文档数。覆盖率表示完整文档（含 EOS）能否容纳于对应长度的 Token 窗口，不是未来 $T+1$ 训练样本的有效目标数量，也不意味着必须截断或丢弃超长故事。禁止在本阶段丢失长文档。

### 7.5 编解码一致性

$$A_{\mathrm{roundtrip}}=\frac1N\sum_i\mathbf1[\operatorname{Decode}(\operatorname{Encode}(s_i))=s_i].$$

对评价集合逐篇验证；默认要求 100%，失败报告 `source_id` 或序号并停止该候选的成功标记。校验 IDs 范围、普通正文无特殊 ID、每篇文本完整恢复、训练/评价前后模型指纹未改变。训练后保存并重新加载，用重载对象评价；抽取固定样例核对保存前后编码完全一致。不要把解码后再编码相同 IDs 当作任意 Token 序列都必须满足的性质。

### 7.6 编码速度

固定同一批量大小和确定性的 Dev 子集（默认最多 2000 篇，按原文件顺序取前 N 篇，仅用于速度测试），在计时前加载到小型列表；先预热，再执行 3 次相同批量编码，用 `time.perf_counter()` 测量并记录中位数、每次时间、文本字节/s、Token/s。只计编码，不计 JSONL 读取、模型加载、解码和统计，记录线程环境、CPU/库版本、样本数量、batch size、热缓存条件。速度测量仅作本机比较，不宣称一般性能结论。报告训练本身的耗时（包括文本读取）和评价耗时；不增加性能监控依赖。

### 7.7 与下一阶段模型成本的联系

依据现有架构（8 层、$d=384$、位置长度 $L=512$、权重共享）：

$$N(V)=Vd+Ld+n(12d^2+13d)+2d.$$

当 $V=8192$，设计估算为 17,538,816 参数。主体为 14,393,088 参数。对同一原始字节量，使用 Dev BPT 计算粗略 FLOPs/byte：

$$C_{\mathrm{byte}}(V)\approx\frac{6N(V)}{\mathrm{BPT}_{\mathrm{dev}}(V)}.$$

使用实际词表大小。此式只是固定主体、稠密模型的近似，不精确计入 Attention、硬件利用率等。报告中同时提供 Embedding 参数数 $Vd$、模型估计参数、每字节估计 FLOPs、相对于 8192 的比例。允许根据最低近似成本、编码收益递减、低频比例和覆盖率提出候选；禁止自动宣布模型效果最优。若小样本未达到目标大小，以实际值计算且标注。

未来模型完成后，才使用相同 Dev 原始文本、相同预测范围/边界处理、固定 FLOPs 或实测时间预算比较：

$$\mathrm{BPB}=\frac{-\sum_t\ln p_\theta(x_t\mid x_{<t})}{B\ln2}.$$

这是规范 Token 编码路径上的归一化 NLL；当前阶段不产生真实模型 Loss、PPL 或 BPB。不同词表的 per-token loss/PPL 不直接横向比较。

## 8. 集中配置与运行模式

实现 `configs/tokenizer.yaml`。以下为默认 sweep 配置；保持参数简单，不另设配置继承或多层实验计划。

```yaml
data:
  directory: data/processed/TinyStories-V2-GPT4
  train_ratio: 0.1
  seed: 42

bpe:
  vocab_sizes: [1024, 2048, 4096, 8192, 16384]
  min_frequency: 2
  special_tokens: ["<pad>", "<bos>", "<eos>", "<user>", "<assistant>"]
  training_batch_size: 1000

evaluation:
  batch_size: 256
  context_lengths: [128, 256, 512, 1024]
  rare_thresholds: [10, 100, 1000]
  verify_roundtrip: true
  speed_documents: 2000
  speed_repeats: 3
  plot_figures: true

output:
  directory: artifacts/tokenizer/TinyStories-V2-GPT4/sweep-r010-seed42
```

配置规则：目标大小为不重复的整数列表，每项至少 261；抽样比例在 (0,1]；批量大小、频率门槛、上下文长度、低频阈值和速度测试次数为正整数；seed 为整数；特殊项顺序固定；输出目录不存在或为空；相对路径以项目根目录解析。默认固定 ByteLevel 配置，不把尚无研究需求的细节全部暴露为参数。每次不同抽样比例或不同候选集合使用独立输出目录。评价集不足 speed_documents 时使用实际数量；空训练子集、空 Dev、正文无有效 Token、无法回环等均明确报错。统计中的不可用值用 JSON `null`，不用 NaN。

### 8.1 运行入口

`scripts/train_tokenizer.py` 与第一阶段保持一致，支持 `--config`，默认 `configs/tokenizer.yaml`。入口只读取配置并调用 `run_tokenizer_experiment(config)`；不要在脚本内实现 BPE、统计或数据读取。输出每一候选的训练进度、实际词表大小、耗时、评价进度和核心指标。

```powershell
# 从 TinyLLM 根目录，继续使用已验证的本地 Python 环境
.\.venv-phase01\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-phase01\Scripts\python.exe -m pip check
.\.venv-phase01\Scripts\python.exe -m scripts.demo_bpe
.\.venv-phase01\Scripts\python.exe -m pytest tests/ -v --basetemp=.pytest_cache/test-temp

# 小规模试跑：复制默认配置为 configs/tokenizer_smoke.yaml，修改下述三项
.\.venv-phase01\Scripts\python.exe -m scripts.train_tokenizer --config configs/tokenizer_smoke.yaml

# 五组词表实验（默认配置）
.\.venv-phase01\Scripts\python.exe -m scripts.train_tokenizer

# 选定候选后全量复训（复制配置为 configs/tokenizer_full.yaml）
.\.venv-phase01\Scripts\python.exe -m scripts.train_tokenizer --config configs/tokenizer_full.yaml
```

smoke 修改 `data.train_ratio: 0.001`、`bpe.vocab_sizes: [1024]`、`output.directory: artifacts/tokenizer/TinyStories-V2-GPT4/smoke-r0001-seed42`；full 修改 `data.train_ratio: 1.0`、`bpe.vocab_sizes: [8192]`（或实际选定大小）、`output.directory: artifacts/tokenizer/TinyStories-V2-GPT4/full-v8192-seed42`（名称随选择修改）。这些是建议用户复制生成的实验配置，不要求额外提交两份冗余配置。smoke、sweep 与 full 不自动串联，用户可检查结果后决定下一次运行。

### 8.2 独立观察程序

`scripts/inspect_tokenizer.py` 接收 `--tokenizer`（指向 tokenizer.json）、`--text`（原始字符串）；提供 `--file` 读取 UTF-8 文本的可选替代方式，两者互斥。打印原文、预分词片段、实际 Token 内部表示、Token IDs、正文 Token 数、BPT/CPT、解码文本和往返结果。输入为空时 BPT/CPT 显示不可用。需要查看完整词表及合并规则时读取制品文件，不默认在终端输出数千行。

```powershell
python -m scripts.inspect_tokenizer --tokenizer artifacts/tokenizer/TinyStories-V2-GPT4/sweep-r010-seed42/vocab_8192/tokenizer.json --text "Once upon a time, there was a little cat."
```

## 9. 产物组织、可复现性及可视化

每组实验以独立目录保存，候选子目录用目标大小命名，实际大小记录于元数据。示意：

```text
artifacts/tokenizer/TinyStories-V2-GPT4/sweep-r010-seed42/
├── config_snapshot.yaml
├── comparison.csv
├── comparison.json
├── figures/
│   ├── vocab_vs_encoding_efficiency.png
│   ├── vocab_vs_token_entropy.png
│   ├── vocab_vs_rare_ratio.png
│   ├── vocab_vs_estimated_compute.png
│   ├── dev_token_length_cdf.png
│   └── vocab_vs_context_coverage.png
├── vocab_1024/
├── vocab_2048/
├── vocab_4096/
├── vocab_8192/
│   ├── tokenizer.json
│   ├── vocab.json
│   ├── merges.txt
│   ├── special_tokens.json
│   ├── metrics.json
│   ├── token_frequencies_train.csv
│   ├── token_frequencies_dev.csv
│   ├── examples.json
│   ├── figures/
│   │   ├── token_length_distribution.png
│   │   └── token_frequency_rank.png
│   └── manifest.json
├── vocab_16384/
└── manifest.json
```

### 9.1 分词器制品

- `tokenizer.json`：唯一权威的可加载序列化模型，包含完整词表、merge 顺序、ByteLevel 流水线及特殊项。
- `vocab.json`、`merges.txt`：通过库 BPE model 的保存功能导出，供人工观察，不能仅凭这两个文件重建完整流水线；保留库内部表示及原始 merge 顺序。
- `special_tokens.json`：名称、字面字符串、实际 ID；不得手工修改。
- `examples.json`：固定英文、数字、标点、Unicode、前后空格及多行文本的编码/解码示例（不从 Test 抽取）；记录实际输入、片段、IDs、重建文本。

### 9.2 指标与对照

`metrics.json` 保存 `train_sample`、`dev` 两套结构，至少含 `document_count`、`total_characters`、`total_utf8_bytes`、`total_tokens`、`total_tokens_with_eos`、`bytes_per_token`、`characters_per_token`、`byte_sequence_reduction`、`entropy_bits`、`effective_vocab_size`、`unigram_bits_per_byte`、`vocab_utilization`、`zero_frequency_count`、`rare_ratios`、`length`、`length_with_eos`、`context_coverage`、`roundtrip_accuracy`，以及独立的训练/编码计时与估算模型成本。频率 CSV 列 `token_id,token,category,count,probability`，category 为 `special/base_byte/merged`；所有 IDs 按升序输出。采用标准库 csv，正确转义换行及逗号，UTF-8。

`comparison.csv` 每个目标词表一行，至少包括：`target_vocab_size,actual_vocab_size,merge_count,train_sample_documents,train_sample_bytes,train_sample_tokens,dev_documents,dev_bytes,dev_tokens,dev_bpt,dev_cpt,dev_entropy_bits,dev_effective_vocab_size,dev_unigram_bits_per_byte,train_vocab_utilization,train_rare_lt_10,train_rare_lt_100,train_rare_lt_1000,dev_p50_with_eos,dev_p95_with_eos,dev_p99_with_eos,dev_coverage_512,dev_roundtrip_accuracy,embedding_parameters,estimated_model_parameters,estimated_flops_per_byte,train_seconds,encode_bytes_per_second,encode_tokens_per_second`。覆盖率、频率比例均保存为 [0,1] 小数。`comparison.json` 保留同一行指标及完整报告路径。若非完整候选集合或没有 8192，基线相对指标使用 null，不虚构比较项。

绘图组件接收统计对象或 CSV，不重新读 JSONL，不训练或编码。词表横轴按实际/目标大小明确标注，多个候选实际大小相同时仍标注目标。CDF 由完整长度计数或排序后的实际长度生成，不用几个分位点虚构曲线。低频比例及频率排名图明确标记统计分区、是否含特殊项，零频项不放在对数 y 轴上。对照图基于 Dev 指标（低频图用同一训练子集）。

### 9.3 Manifest 与指纹

候选 `manifest.json` 最后原子写入，至少包含：

```json
{
  "schema_version": 1,
  "algorithm": "byte_level_bpe",
  "target_vocab_size": 8192,
  "actual_vocab_size": 8192,
  "merge_count": 7931,
  "data_fingerprint": "<phase01 fingerprint>",
  "train_file_sha256": "<sha256>",
  "dev_file_sha256": "<sha256>",
  "training_sample": {"ratio": 0.1, "seed": 42, "count": null, "fingerprint": "<sha256>"},
  "tokenizer_fingerprint": "<sha256>",
  "special_tokens": {},
  "config": {},
  "versions": {},
  "output_files": {},
  "validation": {}
}
```

以上数值是目标示例，不代表实测。`tokenizer_fingerprint` 定义为权威 `tokenizer.json` 文件的 SHA-256，供 Phase 03 和模型权重绑定；训练来源/抽样配置另行记录。两份实际序列化文件即使编码等价也可能有不同文件指纹，不承诺不同库版本、线程环境或训练次数下字节级重现。记录 Python、tokenizers、NumPy 等版本、Git commit（如可取得）、线程配置、运行时间；文件指纹不纳入运行时间。`output_files` 记录候选产物路径、大小、SHA-256（不包括 manifest 本身）。最后写全局 manifest，核对候选均通过校验、抽样指纹及评价语料一致、汇总行数正确。未完成实验不生成全局成功标记；已成功候选可独立使用，新实验用独立目录，暂不实现断点续训。

## 10. 实施流程与测试

### 10.1 实施顺序

1. 教学 BPE：实现计数、贪心合并、确定性编码及 demo；首先通过手算测试。
2. 实际 Tokenizer：实现 ByteLevel BPE 训练/保存/加载/编码/解码，微型语料验证 256 字节覆盖与特殊 ID。
3. 评价与绘图：用可手算固定 Token 序列验证数学指标，确保统计不混入 EOS/特殊项。
4. 实验调度：接入第一阶段 Manifest、抽样、批处理、运行目录、制品指纹和汇总；用临时小数据验证隔离及错误行为。
5. 运行全部旧测试和新测试，再在本地执行 smoke；检查结果后进行默认 sweep。可选择 full 实验，不将未执行的结果写为完成。
6. 更新文档及依赖版本，保留第一阶段数据和结果。

### 10.2 单元测试及集成测试

| 文件 | 必须覆盖 |
|---|---|
| `test_bpe_demo.py` | 六轮合并及 ID、每轮计数、并列策略、重叠 aa、停止条件、未登录基础符号、Rank 冲突、往返 |
| `test_tokenizer.py` | 256 基础字节、5 个固定特殊 ID、实际词表大小、保存重载编码一致、普通文本不插入控制符、Unicode/空字符串/空格/换行、批量与逐条一致、保留字面串拒绝 |
| `test_tokenizer_evaluation.py` | 手算计数/熵/长度/BPT/CPT/低频/上下文覆盖、EOS 口径、速度计时不混入解码、往返失败及空集合 |
| `test_tokenizer_visualization.py` | 临时目录生成预期 PNG，实际分布、候选少于两个时正常输出 |
| `test_tokenizer_experiment.py` | 临时 JSONL/Manifest、只在 Train 学习、Dev 评价、Test 不打开、抽样与样本指纹一致、数据文件哈希校验、非空目录拒绝、候选失败无成功标记、不同语料无需修改核心训练器 |

数学评价测试例：两条文本 `ab`、`a`，固定假编码器返回 `[5,6]`、`[5]`（正文，5/6 非特殊项）。取普通词表含这两个 ID 与未使用 ID 7：

- 文档数 2，字节数/字符数均为 3，正文 Token 3，虚拟 EOS 后 5；BPT=CPT=1。
- 正文长度 [2,1]，均值 1.5，总体标准差 0.5；含 EOS 长度 [3,2]，阈值 2 的覆盖率 1/2。
- 频率 [2,1,0]，$H=-\frac23\log_2\frac23-\frac13\log_2\frac13\approx0.918295834$ bits；利用率 2/3；`rare_lt_2` 为 2/3（包含零频项）。
- 使用完整已知解码映射时往返率为 1。这个测试应使用简单的假编码器或独立统计函数，不要求真实 BPE 产生这些 ID。

真实 Tokenizer 测试文本包括 `Hello, world!`、`  leading and trailing  `、`a\n\nb\t`、`量子计算`、`é`、`e\u0301`、`😀`、空串和纯空白；测试大小写、组合字符和未见字节均不被规范化丢失。特殊字面串测试应明确触发异常，不能当成回环通过。Test 文件可在集成测试中故意不存在，以证明本阶段完全不需要读取它。

真实 BPE 的微型训练语料可能达不到目标词表大小，应测试记录 actual、停止条件和保存重载，不要求强行生成目标数量。固定词表后禁止动态加词。不要将教学版 merge ID 与库训练结果逐项强制相同。

## 11. 依赖、性能与代码要求

保留 `requirements.txt` 中第一阶段已验证依赖及版本；新增 `tokenizers`，先在现有 Python 3.12 环境安装并运行测试，再记录实际验证通过的版本，不预设未验证版本号。若需要替换虚拟环境，应记录原因并同步 `.gitignore`，不升级无关依赖。无需 GPU。

- 使用 `train_from_iterator` 流式供给、`encode_batch` 批处理；不手写全量 Python BPE，也不在每次编码时扫描全部 merge 表。
- 不手工实现 Rust 后端已有的缓存或优先队列；不承诺具体缓存实现和速度倍数。必要时仅通过本机基准选择批量大小。
- 真实训练过程不保存每轮完整语料及所有频率；教学版才保存逐轮 trace。实际训练仅记录库进度、最终合并表及指标。
- 允许按候选重读磁盘；不用复杂预分词中间缓存文件。低频统计使用长度为实际词表大小的计数数组或 Counter，累积长度使用 NumPy 或列表，避免保存全量 ID。
- 除必要错误提示外不捕获广泛异常；禁止静默吞掉异常、对坏记录自动跳过或删除已有实验结果。
- 所有新公共函数保留类型注解和必要数学注释；不为了支持未来多算法而提前建立继承体系。

## 12. 完成标准与下一阶段接口

- [ ] 课堂三条文本的六轮 BPE 数学结果全部通过，并可直接运行 demo。
- [ ] 真实 Byte-level BPE 完整覆盖 256 基础字节，固定 5 个特殊 ID，普通输入无损往返（保留字面串按约定拒绝）。
- [ ] 冻结分词器保存/重载一致，提供统一 `encode` / `encode_batch` / `decode` 接口。
- [ ] 训练仅读取 Train，Dev 仅评价，Test 完全隔离，第一阶段文件不变。
- [ ] 五组候选训练子集一致、Dev 一致，产出全部指标、频率表、图与独立成功 Manifest；若未达到目标词表如实记录。
- [ ] smoke 与默认 sweep 在本机完成，真实结果与运行资源记录；若硬件受限或尚未运行，明确标注未完成。全量复训由用户选择后单独执行。
- [ ] 全部第一阶段 98 项既有测试继续通过，新测试通过（实际数量由运行报告确定）。
- [ ] `README.md`、`ARCHITECTURE.md`、`data/README.md`、`tests/README.md` 更新到实际状态，不虚构运行结果。
- [ ] 本地生成数据及制品仍由现有 `.gitignore` 排除，不上传语料或实验产物。

### 12.1 供下一阶段使用的接口

```python
from llm.tokenization.tokenizer import BPETokenizer
from llm.data.storage import read_documents

# 仅示意 Phase 03 的使用方式，本阶段不实现全量分片
bpe = BPETokenizer.load(tokenizer_path)
eos_id = bpe.token_to_id("<eos>")
for document in read_documents(train_path):
    token_ids = bpe.encode(document.text) + [eos_id]
    # Phase 03: 写入磁盘分片并记录故事边界
```

后续应使用本次选定的完整 `tokenizer.json`、实际 `vocab_size`、特殊 ID、Tokenizer 指纹和数据指纹。每个文档默认追加一个 EOS，后续阶段再确定分片 dtype、offsets、mmap、上下文窗口、标签和 mask 的具体实现。不再重新训练 Tokenizer，也不替换同样大小但不同 ID 映射的词表。EOS 不等于 Attention Mask。

## 13. 本次确定的设计与待验证事项

| 决策 | 本阶段选择 |
|---|---|
| 学习与真实实现 | 教学版纯 Python，实际版 Hugging Face tokenizers |
| 词表候选 | 1024、2048、4096、8192、16384 |
| 基础符号 | 全部 256 字节 |
| 初始频率阈值 | 2（可配置；不是已验证最优） |
| 正文预分词 | ByteLevel GPT-2 风格正则，禁止自动前缀空格 |
| 特殊符号 | PAD/BOS/EOS/USER/ASSISTANT 五项 |
| 抽样 | 0.1 默认 sweep，seed 42，0.001 smoke，1.0 可选全量 |
| 最终词表选择 | 用户依据 Dev 指标、成本及后续模型实验决定，不自动选模 |
| 产物 | 独立实验目录 + 权威 tokenizer.json + manifest + CSV/JSON/PNG |
| 本次范围 | 学习、训练与评估 Tokenizer，离线 Token 分片另阶段 |

上述词表规模、抽样比例、频率阈值、特殊项字面拼写与正文冲突策略是本方案的工程选择。尚未在用户本机执行 Tokenizer 训练；库版本、内存开销、实际 BPT、实际词表大小和最合适配置必须实测。本方案不修改 GitHub 代码、不删除任何既有研究成果。

## 14. 参考资料

- [TinyLLM 仓库架构](https://github.com/Yggdrasils/TinyLLM/blob/889ef70e06f597b3d4aa6eecb4425c517b3f5c4d/ARCHITECTURE.md)
- [Hugging Face Tokenizers：逐组件构建 Tokenizer](https://huggingface.co/docs/course/main/en/chapter6/8)
- [Hugging Face Tokenizers：API 参考（Trainer、ByteLevel、编码接口）](https://huggingface.co/docs/tokenizers/python/latest/api/reference.html)
- [Hugging Face Tokenizers：Quicktour](https://huggingface.co/docs/tokenizers/python/latest/quicktour.html)
- [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/)

API 示例应以本机实际安装并通过测试的 tokenizers 版本为准。上述资料用于核对库的设计与接口，而非将未经测试的库行为包装成 TinyLLM 的实际实验结果。
