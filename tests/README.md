# 测试与阶段验证

第一阶段测试使用临时目录、微型语料与直接构造的 `RawDocument`，不依赖本机完整 TinyStories 文件，不写入真实实验数据目录。从仓库根目录执行：

```powershell
.\.venv-phase01\Scripts\python.exe -m pytest tests/ -v --basetemp=.pytest_cache/test-temp
```

| 测试文件 | 第一阶段验证内容 |
| --- | --- |
| `test_config.py` | YAML 加载与相对项目根目录的路径解析 |
| `test_sources.py` | 多行文档、同一行/连续分隔符、文件尾、CRLF、严格解码、稳定 ID |
| `test_cleaning.py` | 最小清洗、内部内容保留、幂等性 |
| `test_deduplication.py` | SHA-256 与去重索引 |
| `test_splitting.py` | 内容划分、独立抽样、边界和种子复现 |
| `test_statistics.py` | 手算长度、总体方差、分位数、全部字符熵、文档内字符对 |
| `test_visualization.py` | PNG 输出、空数据与可读字符标签 |
| `test_storage.py` | Unicode/换行 JSONL 往返、错误位置、稳定 JSON、分块文件指纹 |
| `test_prepare.py` | Test 优先、三分区隔离、守恒、抽样独立、可复现性、保护输出与失败结果 |

统计测试基准包括 `banana`、`apple`、`cat`：长度 `[6,5,3]`，总字符 14，均值 `14/3`，总体方差 `14/9`，文档内相邻字符对共 11。流水线同时用其他主题/分隔符与内存数据源验证数据集无关性。

2026-12-07 本机验证：Python 3.12.14，98 项测试全部通过，`pip check` 通过。显式 `--basetemp` 将临时文件放在项目内，避免本机系统临时目录权限问题。普通可用环境也可使用 `python -m pytest`。流水线测试还覆盖未知读取适配层元数据及异常配置的提前拒绝。

真实 TinyStories 全量处理已通过数据入口单独执行：Train 2,690,350、Dev 27,144、Test 27,630。成功 Manifest 记录数量守恒、输出实际记录数、内容哈希、三集合隔离；原始文件处理前后 SHA-256 相同，三张统计图已检查。成功 Manifest 与输出校验结果构成该次实验的证据。以上 98 项为第一阶段历史验证记录。

## 第二阶段测试

沿用 Python 3.12.14 的 `.venv-phase01`，新增 `tokenizers==0.23.3`，继续运行全部旧测试及新测试。

| 测试文件 | 第二阶段验证内容 |
| --- | --- |
| `test_bpe_demo.py` | 六轮 ID/频率/实际合并数、重叠 aa、ID 并列策略、停止、未知基础符号、Rank 编码与往返 |
| `test_tokenizer.py` | 256 字节、特殊 ID 0–4、Unicode/空串/空白/多行往返、冻结保存重载、批量一致、保留字面串拒绝 |
| `test_tokenizer_evaluation.py` | 手算 BPT/CPT/熵/频率/零频和低频比例、虚拟 EOS、覆盖率、空集合与独立编码计时 |
| `test_tokenizer_visualization.py` | 八类 PNG、完整经验 CDF、特殊/零频排除、实际词表重复与不足两组候选 |
| `test_tokenizer_experiment.py` | Manifest/文件哈希、只从 Train 学习、Dev 评价、Test 不打开、抽样指纹一致、失败与非空目录保护 |
| `test_inspect_tokenizer.py` | 文本/文件互斥参数、空文本空率、CRLF 与 Unicode 保真、严格 UTF-8、保留字面串拒绝 |

教学入口 `python -m scripts.demo_bpe` 已用微型课堂语料验证 36→9 个加权符号、六轮合并和 75% 缩减。真实 BPE 测试使用微型内存语料，不强制达到目标词表；实际大小和 merge 数必须如实记录。评价手算基准为 `ab`、`a` 的假编码 `[5,6]`、`[5]`，正文 Token 共 3，含虚拟 EOS 共 5，熵约 0.918295834 bits。普通正文无自动结构项，保留字面串按规定触发异常。

2026-12-08 最终验证：全部 **214 项测试通过**，其中第一阶段既有 98 项均继续通过，`pip check` 通过。加载测试还覆盖不兼容 BPE 前后缀/回退/跳过合并等设置的提前拒绝，避免进入不支持的原生库路径。

真实 smoke 和默认五组 sweep 均完成：分别抽取 2,681 和 268,813 篇 Train；每组完整评价 27,144 篇 Dev。所有目标词表达到实际大小，Train/Dev 逐篇回环率为 100%，候选有序样本指纹一致，成功 Manifest、制品哈希与比较报告通过验证，统计图已目视检查。第一阶段文件未修改，Test 未打开。完整指标与本机运行资源见根目录 README。全量复训未执行；Phase 03 全量 Token 化、模型训练及其验证仍待实现。

以下为后续阶段验证约定：

| 阶段 | 关键验证 |
| --- | --- |
| 后续衍生数据 | 派生样本继承来源文档分区 |
| 批处理 | 自回归只移位一次；padding 与 prompt 不进入回答损失；EOS 保留 |
| 模型 | 形状与参数量；未来 Token 不影响过去位置；权重共享；小样本过拟合 |
| 训练设施 | 梯度累积与有效 Token 加权；保存恢复后短程结果一致；CPU/CUDA 基本路径 |
| SFT | 改动被屏蔽的 prompt 标签不改变回答损失；截断后无回答的样本被拒绝 |
| DPO | 策略等于参考时单对损失为 ln(2)；参考模型无梯度；缓存与在线参考概率一致 |
| 奖励模型 | 交换 chosen/rejected 后差值符号正确；padding 不改变末端奖励读取 |
| PPO | ratio、clip、GAE 与终止/截断处理；回答 mask；旧策略记录固定；冻结模型无更新 |
| RLVR | 验证器正反例、可钻空子样本与奖励版本可追溯 |
| 评估与导出 | 按有效 Token 汇总 NLL；确定性设置下导出前后 logits 和生成结果一致 |

后续阶段仍为占位实现，以上验证不代表这些算法已经通过测试。
