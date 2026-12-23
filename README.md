# StepRead：并行择证读取（最小实现）

StepRead 是检索增强问答的一种**读取**方法：不把检索到的段落拼成一个长上下文，而是每段证据单独一条生成分支；
每写一句话，各分支先在共同的已写前缀之后各自试写一小段，再由“这段证据让这一句多出多少把握”最大的那条分支
把整句写完，写下的句子追加到所有分支的前缀里。每一句都带出处段落。

StepRead **只做推理，不训练**；推理通过 HuggingFace 风格的接口完成，后端可替换。

仓库里另有一项独立的实验：`agentrl/` 是智能体强化学习的训练预实验（四卡），有自己的环境、数据和指南，
见 [AGENTRL_GUIDE_FACTORY.md](AGENTRL_GUIDE_FACTORY.md)。它与 StepRead 互不依赖，下面各节除单独说明外都只讲 StepRead。

## 方法（规则 S1–S8，冻结）

```
输入：问题 q
S1 草稿：P0 = BM25 前 3(q)；d = Single(q, P0)（提示、解码与对照臂的 Single 相同）
         布尔题按冻结路由交给闭卷答案（与两遍流程对照臂相同；不算本方法的贡献）
S2 池子：C = P0 ∪ BM25 前 K(d)（草稿不带问题；去重，保留名次，P0 在前）；N = |C|，N ≤ K + 3
         K 由 V0 定：在 {10, 20, 30} 里取“Llama 与 Qwen3 两个骨干的池子覆盖都比两遍流程基线的上下文
         覆盖高至少 8.0 个百分点”的最小值；三个值都做不到就停止
S3 分支：b_0 = [示例, 问题]；b_i = [示例, c_i, 问题]，i = 1..N；示例与两遍流程对照臂重写所用的相同
S4 试写：每句开始时，每条分支在共同的已写前缀之后贪心写至多 L = 12 个 token（写到句末就提前停）
S5 择证：a_i = Σ_t [log P(t | b_i, 前缀) − log P(t | b_0, 前缀)]，t 取分支 i 自己的试写
         i* = argmax a_i；平局取池中名次靠前者；若 max a_i ≤ 0，由 b_0 落笔
S6 落笔：分支 i* 接着自己的试写贪心写到句末（句号、换行或答案标记）；
         整句追加到所有分支的已写前缀；记下（这一句，段落 i*）
S7 终止：写出答案行（“So the answer is …”），或答案部分达到 192 个 token（与对照臂相同，另留 20 个 token 收尾）；
         答案抽取用对照臂的三种口径（strict、strict_line、包含式）
S8 不训练；K 只按检索覆盖来定（不看 F1）；L、断句、平局、闭卷回退全部在此写死，不在任何测试题上调
```

“两遍流程”指：带 P0 先写一份草稿，用草稿（不带问题）检索前 5 段，与 P0 合并后拼接、从头重写。

## 实现细则（同样写死）

| 项目 | 规定 | 位置 |
|---|---|---|
| 草稿查询 | 草稿里答案标记之前的文字，去掉结尾的 So / Thus / Therefore，按句末标点切句，丢掉不足 12 个字符的句子，至多前 4 句，以空格连接；为空时不检索，C = P0 | `steprag/text.py` |
| 布尔题路由 | 首词是助动词，或全句没有疑问词 | `steprag/text.py` |
| 去重 | 先按段落 id，再按正文；空正文丢弃 | `steprag/retrieval.py` |
| 提示 | 不套聊天模板。闭卷：示例 + `\nQuestion:` + 问题 + `\nAnswer:`；带证据：示例 + `\nContext:\n[1] 段落\n` + `Answer in the same format as before.\n` + `\nQuestion:` + 问题 + `\nAnswer:`；逐段编码，BOS 只在第一段 | `steprag/prompts.py` |
| 贪心与对数概率 | 原始 logits 的 argmax 与 log-softmax（不加温度、不加重复惩罚） | `steprag/lm.py` |
| 句末 | 句号：去掉结尾空白后以 `.` 结尾（可跟引号或右括号），句号前的词不是常见缩写或单个字母，且下一个 token 以空白开头（或是 EOS）；换行：token 含换行；答案标记：`the answer is` 首次完整出现 | `steprag/text.py` |
| 与对照臂相同的停止 | 遇 EOS 结束；出现 `\nQuestion:` 时在其前截断并结束 | `steprag/stepread.py` |
| 收尾 | 结束时仍无答案标记：接上 ` So the answer is`，按 S4–S6 再写至多 20 个 token，遇换行或 `Question:` 截断 | `steprag/stepread.py` |
| 答案抽取与计分 | 抽取三口径：strict（先在 `Question:` 等处截断，取答案标记之后的全部文字）、strict_line（同 strict，只取到该行行末）、legacy（不截断的旧抽取器）；每种口径都计 EM、F1 与包含式（规范化后的金标作为完整词序列出现在预测里即记 1） | `steprag/text.py` |

## 目录

```
steprag/            方法实现（只推理）
  config.py         冻结常量与环境变量
  text.py           规范化与计分、答案抽取三口径、草稿查询、路由、覆盖、断句
  retrieval.py      检索接口（与 Elasticsearch 兼容的 BM25 HTTP 客户端，只用标准库）与池子构造
  prompts.py        提示与逐段编码
  lm.py             模型后端接口；无缓存参考实现；HuggingFace 实现（KV 缓存、各分支成批并行）
  stepread.py       S1–S7 主循环
  io_utils.py       题集读取、逐题追加写入、断点续跑
scripts/
  check_env.py      环境检查
  v0_coverage.py    V0 池子覆盖模拟（零 GPU、只读检索、只用标准库、单文件）
  smoke.py          冒烟（单卡）：成本与试写流程检查
  run_steprag.py    主实验（单卡）；--drafts-only 只生成草稿
  bka_probe.py      D-1 第 0 步：绑定仿冒探针（EXPERIMENT_GUIDE_FACTORY.md 第 10.2 节）
  k1_t0.py          K1 第 0 阶段 T0：读已有 0a 池子，链规则的可得率与上界（零 GPU，第 11.3 节）
  tax_probe.py      K1 第 0 阶段 J1：税探针（ids / prep / run / stats，第 11.4 节）
  bm25_shim.py      BM25 的 ES 兼容接口（pyserini 的 Lucene 索引，第 4 节）
  n2_probe.py       N2 的 D0 / D1 / D2：失分复诊、检索层检验、四卡读取与判定（diag / cover / run / stats，第 12 节）
  e5_dense.py       E5（e5-base-v2）精确内积索引与检索服务（selftest / build / merge / verify / serve，第 12.3 节）
  c1_corpus.py      C1：用各数据集自带的段落建语料，并核对 BM25 接口接的是哪个库（build / check-index，第 13 节）
  cpu_batch.py      CPU 批：甲的可达性分解、T0-①′、T0-②（check / run，零 GPU，第 16 节）
k1probe/            K1 第 0 阶段的检验代码（只推理，不改 steprag/ 的冻结规则）
  chains.py         页面、锚点、连边、链枚举、先验与选链
  batchgen.py       成批生成（每行与 generate_plain 的停止与收尾规则相同）与按行种子的温度采样
  voting.py         出处门与加权计票
  bm25local.py      小集合上的 BM25 名次
  stats.py          税、收回比例、分层配对自助法与判据
  data.py           题号清单的构造与哈希、金标段落
n2probe/            N2（BM25 换成 E5）的检验代码（只推理，不改 steprag/ 的冻结规则）
  corpus.py         wiki-18 语料的逐行读取（行号、字节位置、段号与正文）
  cover.py          金标页判定、覆盖、有钥与 D0 的失分分类、D0 的门槛
  stats.py          按题聚类、按数据集分层的自助法；D1、D2 的判据
  arms.py           D1、D2 的上下文（P0、C8、C）与臂（RS 的种子、Oracle 段落）
  dense.py          E5 配方、分片、fp16 向量文件、精确内积检索（纯 Python 参考与 torch 实现）、接口格式、建索引主循环
  c1.py             C1 的建库规则（段落读法、去重、段号与格式、建库记录与核对）与 D0 的 C1 检查
cpubatch/           CPU 批的规则与门槛（零 GPU，只做诊断，不改 steprag/ 的冻结规则）
  mentions.py       C1 库的扫描、标题词典的最长匹配、页面之间的提及
  jia.py            甲：缺页的正向与反向可达
  chainreach.py     T0-①′：已知金标桥值时的链级可达率
  recur.py          T0-②：跨题复现率与神谕上界
agentrl/            智能体强化学习预实验（独立；训练代码与收入的第三方代码都在这里，来源见 agentrl/third_party/SOURCES.md）
tests/              单元测试（只用 CPU；只用标准库，装了 torch、faiss 时另跑几项对照；test_agentrl_*.py 属于 agentrl）
EXPERIMENT_GUIDE.md 实验步骤指南
AGENTRL_GUIDE_FACTORY.md 智能体强化学习预实验的执行指南
```

## 运行

- 单元测试（CPU，不需要 GPU 与任何第三方包）：`python -m unittest discover -s tests -p "test_*.py"`
- 其余步骤（环境检查 → 单元测试 → V0 → 冒烟 → 主实验）见 [EXPERIMENT_GUIDE.md](EXPERIMENT_GUIDE.md)。
- 模型、数据与检索服务一律通过环境变量指定，默认值为空，缺失时报错退出：
  `STEPRAG_MODEL_DIR`（本地模型目录）、`STEPRAG_DATA_DIR`（题集与示例文件目录）、`STEPRAG_INDEX_URL`（检索服务的索引地址）。
  N2（指南第 12 节）另用 `STEPRAG_CORPUS_DIR`（语料目录）、`STEPRAG_E5_DIR`（E5 模型目录）、`STEPRAG_E5_INDEX`（E5 向量目录）、
  `STEPRAG_E5_URL`（E5 检索服务的索引地址）。
  C1（指南第 13 节）另用 `STEPRAG_C1_DIR`（C1 的工作目录：官方发布包、各数据集的语料与 BM25 索引）。

## 现状

- 这是最小实现：只含 StepRead 与 Single（草稿）；其余对照臂尚未加入。
- GPU 部分（`steprag/lm.py` 的 HuggingFace 实现、`scripts/smoke.py`、`scripts/run_steprag.py`）尚未在 GPU 上运行过，
  冒烟脚本里的抽查用来核对缓存路径与完整重算是否一致。
- `agentrl/` 的单元测试已在 CPU 上用假模型和假环境跑通；真实的 vLLM、FSDP、Ray 与 ALFWorld 部分尚未运行过，由指南里的自检和分级冒烟核对。
- 本仓库不包含任何数据、模型权重、检索索引、运行记录或结果。

## 许可证

代码以 MIT 许可证发布，见 `LICENSE`。

`steprag/examples/fewshot_examples.json` 中的示例取自 DRAGIN（Apache-2.0，<https://github.com/CathyMuo/DRAGIN-EXP>）。该文件保留来源信息，并遵守 Apache-2.0 的署名要求。

`agentrl/third_party/` 收入了 verl-agent（Apache-2.0，<https://github.com/langfengQ/verl-agent>）的一部分，并用到 SMRC-SD（Apache-2.0，<https://github.com/liujunzhuo/SMRC-SD>）的一处改动；
`agentrl/alf_text.py` 改写自 verl-agent。这些文件仍按 Apache-2.0 发布，许可证全文、版权声明和逐文件改动见 `agentrl/third_party/` 下的 `LICENSE`、`Notice.txt` 和 `SOURCES.md`。
