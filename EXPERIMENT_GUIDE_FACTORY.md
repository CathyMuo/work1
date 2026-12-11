# StepRead 实验指导（执行环境版，v2）

本文件替代 `EXPERIMENT_GUIDE.md` 中的占位部分，供执行环境的 agent 按步执行。
约束：只做推理，不做训练；每次只使用一张 GPU；不得修改 `steprag/` 中的冻结规则。

## 0. 已确定的决定（不得修改）

| 项 | 决定 | 依据 |
|---|---|---|
| 规则骨干（决定 K） | Llama-3.1-8B-Instruct、Qwen3-8B | 冻结规则 |
| 冒烟骨干 | Qwen3-8B、Mistral-7B-Instruct-v0.3 | 冒烟不决定 K |
| 检索 | BM25，k1 = 1.2，b = 0.75，分析器不词干，单字段（title 不拆分） | ES 默认参数，与历史索引一致 |
| 深度 K | 20 | V0 覆盖模拟结果（已完成，不在执行环境重跑） |
| 示例 | 2Wiki 8 条、HotpotQA 6 条（DRAGIN，Apache-2.0）；MuSiQue 8 条（CC BY 4.0）；示例文本按现有文件使用，不随 FlashRAG 版本替换 | `steprag/examples/` |
| 题集来源 | 统一采用 FlashRAG 数据集（RUC-NLPIR/FlashRAG_datasets）的 dev 文件，id 以该版本为准 | 执行环境已有该版本 |
| 题集划分 | 2Wiki、HotpotQA：eval1000 = dev 文件顺序前 1000 题；MuSiQue：eval1000 = 前 1000 题，eval50 与 eval150 = 均匀抽样（规则见第 2 节） | GMST 的 run_kgd_sweep.py 同一规则 |
| 提示格式 | 与 DRAGIN 原实现一致（“Question:”与问题之间不加额外空格） | 不改冻结规格 |

## 1. 环境

- Python 3.10，PyTorch 2.6.0，transformers 4.51.3（与 `requirements.txt` 一致）。建议独立环境。
- 单卡：只让进程看见一张 GPU，例如 `CUDA_VISIBLE_DEVICES=0`。
- 环境变量（都必须设置，缺失则报错退出）：
  - `STEPRAG_MODEL_DIR`：**具体模型的目录**（直接包含 config.json 与权重），每次运行指向对应模型，例如 `…/Qwen3-8B`；
  - `STEPRAG_DATA_DIR`：数据根目录（见第 2 节）；
  - `STEPRAG_INDEX_URL`：检索接口，例如 `http://localhost:9200/wiki`。

## 2. 数据

按以下布局放置（每个数据集一个子目录，文件名固定）：

```
$STEPRAG_DATA_DIR/
  2wikimultihopqa/questions.jsonl   # 字段：id, question, golden_answers
  hotpotqa/questions.jsonl
  musique/questions.jsonl           # dev 全集，2417 题
  qids/eval1000.json                # 各数据集的题号清单（见下）
```

- 题集直接使用 FlashRAG 版本的 dev 文件（字段 id、question、golden_answers 已对齐）。**题号以 FlashRAG 的 id 为准**，不要用其他版本的 id。
- 题号清单（在 FlashRAG dev 文件上生成）：
  - 2Wiki、HotpotQA、MuSiQue 的 eval1000 = dev 文件顺序前 1000 题；
  - MuSiQue 的 eval50、eval150 用以下规则（与 GMST 的 run_kgd_sweep.py 相同）：

```python
def spread_sample(qids, n):
    if n >= len(qids): return list(qids)
    if n == 1: return [qids[0]]
    sel, last, tot = [], -1, len(qids)
    for i in range(n):
        if i == n - 1:
            idx = tot - 1
        else:
            raw = round(i * (tot - 1) / (n - 1))
            idx = min(max(raw, last + 1), tot - (n - i))
        sel.append(qids[idx]); last = idx
    return sel
```
  - 生成时对 FlashRAG 的 musique dev 的 id 列表（文件顺序）调用 `spread_sample(ids, 50)` 与 `spread_sample(ids, 150)`，结果写成 `qids/musique_eval50.json`、`qids/musique_eval150.json`。
  - `data/musique_qid_splits.json` 中的 id 是原始 MuSiQue 版本的，**不适用于 FlashRAG，不要使用**。
- 运行前用 `scripts/check_env.py` 核对环境与模型目录（该脚本不检查题号文件；题号清单须人工核对数量与格式）。

## 3. 模型

- `$STEPRAG_MODEL_DIR/Qwen3-8B`、`$STEPRAG_MODEL_DIR/Llama-3.1-8B-Instruct`、`$STEPRAG_MODEL_DIR/Mistral-7B-Instruct-v0.3`。
- 每次运行前把 `STEPRAG_MODEL_DIR` 设为对应模型目录。
- 模型来源：部分模型只在 ModelScope 协议的缓存中可用（例如 Llama-3.1-8B-Instruct 在执行环境的 ModelScope 缓存中）。下载与加载方式以执行环境的说明为准；本指南只要求目录结构与第 0 节的决定一致。
- 加载验证：先单独加载一次，做一次闭卷生成，确认能正常结束（输出包含 “So the answer is”）。

## 4. 检索索引（BM25）

**(a) 语料**：wiki-18（21,015,324 段，字段 `id`、`contents`，标题在 `contents` 首行的双引号中）。

**(b) 建索引**（pyserini 的 Lucene 索引，不词干）：

```bash
python -m pyserini.index.lucene \
  --collection JsonCollection --input "$STEPRAG_CORPUS_DIR" --index "$STEPRAG_BM25_INDEX" \
  --generator DefaultLuceneDocumentGenerator --threads 16 --storePositions --storeDocvectors --storeRaw \
  --stemmer none
```

- 预期：全量约 15 分钟，索引约 3 GB。
- 若 `--stemmer` 参数在所装版本中不存在，停止并报告，不得改用其他分析器。

**(b′) 索引位置（必须）**：索引目录放在执行环境的**本地盘**，不放共享存储。实测：同一份 20 GB 索引，共享存储冷读 0.6–2 秒/条，本地盘 75 毫秒/条。若必须放共享存储，启动前先顺序读一遍索引以预热页缓存。

**(c) 启动 ES 兼容接口**：

```bash
STEPRAG_BM25_INDEX="$STEPRAG_BM25_INDEX" python scripts/bm25_shim.py --port 9200
```

接口只实现 `POST /<index>/_search`，返回 `hits.hits[]._id`、`_source.txt`、`_source.title`。`title` 为空（单字段）。

**(d) 核对（必做，通过才能继续）**：
- 接口一致性：对 50 道 dev 题，接口返回的 top-3 段落 ID 与直接调用 pyserini（同一分析器）的结果逐条相同；不相同即停止。
- 记录：对同 50 题，报告 top-5 中含金标答案的题比例，作为描述性信息（不作为通过标准）。
- 说明：本项核对不与历史 ES 结果比较（所有对照臂都在执行环境内重跑）。

## 5. 步骤

### 第 1 步：环境检查

```bash
python scripts/check_env.py
```
预期：全部检查项为 OK。任何失败即停止。

### 第 2 步：单元测试（CPU）

```bash
python -m unittest discover -s tests -p "test_*.py"
```
预期：全部通过（当前 109 项）。

### 第 3 步：V0（已完成，不重跑）

K = 20 已由 V0 决定，结果记录在主仓库的说明中。执行环境不需要重跑 V0。

### 第 4 步：冒烟（单卡，约 0.3 GPUh）

Qwen3-8B 与 Mistral-7B-Instruct-v0.3 各运行一次：

```bash
python scripts/smoke.py --dataset musique --deep-k 20 --n 20 --out runs/smoke.<骨干>.jsonl
```

- 检查内容：各分支已落笔前缀同步；每句的结束原因与文字相符；试写不超过 12 个 token；落笔以胜者自己的试写开头；每句记下出处；成本比值与抽查。
- 通过标准：`result` 为“通过”，`cost_ratio_draft_plus_deep_over_single` ≤ 8，`n_structural_errors` 为 0。
- 不通过：停止，报告 `failed_parts`，不进入第 5 步。
- 显存不足：把 `--score-chunk` 从 8 调小；仍不足则停止报告。

### 第 5 步：主实验（只在冒烟通过之后）

```bash
python scripts/run_steprag.py --dataset <数据集> --k 20 --limit 1000 --out runs/<数据集>.<骨干>.k20.jsonl --stop-file runs/STOP

# 按题号清单运行（例如 MuSiQue 的 eval150；eval50 同理）：--ids 接 JSON 文件（字符串数组，或 {"qids": [...]} 对象），
# 按清单顺序运行，题号按题集的 id 字段匹配；题号缺失、清单为空、有重复，或与 --limit 同时给出，都会报错退出
python scripts/run_steprag.py --dataset musique --k 20 --ids "$STEPRAG_DATA_DIR/qids/musique_eval150.json" --out runs/musique.<骨干>.k20.eval150.jsonl --stop-file runs/STOP
```

- 每个骨干、每个数据集各运行一次（eval1000）。
- 停止条件：`runs/STOP` 存在时立即停止；任何报错即停止。

## 6. 回传

- 第 1–4 步的标准输出（JSON 行）与日志，连同运行环境版本（Python、torch、transformers、pyserini 版本），放入一个回传目录。
- 回传目录中不要包含模型权重、题集原文或检索语料。
- 每一步都写明：通过 / 不通过、耗时、显存峰值、遇到的问题。

## 7. 已知限制

- BM25 的 title 为单字段，与历史 ES 的 multi_match（txt + title）可能不同。所有对照臂在执行环境内重跑，不与历史 ES 结果直接比较。
- `bm25_shim.py` 的查询解析已按厂内反馈修复（StandardAnalyzer），但尚未在完整语料上由执行环境复核；第 4 节 (d) 为首次使用的必做检查。

## 7. 本轮决定与主实验执行清单（执行 agent 直接照此执行）

本节是对执行环境反馈 #9 的答复，优先于本文件其它部分中的"默认"或"占位"说明。

### 7.1 已确定的决定

| 项 | 决定 |
|---|---|
| 主实验骨干 | 三个：Qwen3-8B、Mistral-7B-Instruct-v0.3、Llama-3.1-8B-Instruct |
| 主实验数据集 | 2wikimultihopqa、hotpotqa、musique，各 eval1000（`--limit 1000`） |
| MuSiQue 子集 | eval50、eval150，用 `--ids` 指定题号清单（清单文件见 7.3） |
| 深度 K | 20，只跑深池，不跑浅池（`--k 5` 不跑） |
| 每卡进程数 | 2（4 张卡 = 8 个并行进程） |
| 分片脚本 | 不入库；用执行环境内的临时脚本即可 |
| 回传粒度 | 每个（数据集 × 骨干）一份汇总 JSON，附一句 StepRead 与 Single 的关键差异 |

### 7.2 开工前检查

1. `git pull` 到最新 `main`（至少包含提交 `e9e6a92` 与 `051600c`）。
2. `python -m unittest discover -s tests -p "test_*.py"` 全部通过（当前 109 项）。
3. `requirements.txt` 中 `sentencepiece`、`protobuf` 已安装。
4. 三个模型目录都能通过加载验证（第 3 节）。
5. 检索接口 `localhost:9200` 正常返回结果（单条查询，约 75 毫秒）。

以上任一项失败，停止并报告，不开始主实验。

### 7.3 题号清单

- 题号清单放在 `$STEPRAG_DATA_DIR/qids/`，名称为 `<数据集>_<子集>.json`。
- MuSiQue 的 eval50、eval150 清单按第 2 节的 `spread_sample` 规则，在 FlashRAG 的 musique dev 文件上生成。
- 2Wiki、HotpotQA、MuSiQue 的 eval1000 按 dev 文件顺序取前 1000 题（`--limit 1000`，不需要清单文件）。

### 7.4 执行顺序

对每个骨干（Qwen3-8B、Mistral-7B-Instruct-v0.3、Llama-3.1-8B-Instruct）：

```bash
# 2Wiki、HotpotQA、MuSiQue 各一次 eval1000
python scripts/run_steprag.py --dataset 2wikimultihopqa --k 20 --limit 1000 --out runs/2wikimultihopqa.<骨干>.k20.eval1000.jsonl --stop-file runs/STOP
python scripts/run_steprag.py --dataset hotpotqa         --k 20 --limit 1000 --out runs/hotpotqa.<骨干>.k20.eval1000.jsonl --stop-file runs/STOP
python scripts/run_steprag.py --dataset musique          --k 20 --limit 1000 --out runs/musique.<骨干>.k20.eval1000.jsonl --stop-file runs/STOP

# MuSiQue 子集（按题号清单）
python scripts/run_steprag.py --dataset musique --k 20 --ids "$STEPRAG_DATA_DIR/qids/musique_eval50.json"  --out runs/musique.<骨干>.k20.eval50.jsonl  --stop-file runs/STOP
python scripts/run_steprag.py --dataset musique --k 20 --ids "$STEPRAG_DATA_DIR/qids/musique_eval150.json" --out runs/musique.<骨干>.k20.eval150.jsonl --stop-file runs/STOP
```

- 每个骨干设置 `STEPRAG_MODEL_DIR` 指向对应模型目录。
- 每张卡运行 2 个进程：用 `CUDA_VISIBLE_DEVICES` 只露一张卡，同卡两个进程各自负责不同的数据集或骨干，互不写同一个输出文件。
- 任何一个运行报错，记录错误并继续其它运行；全部结束后统一汇报。
- `runs/STOP` 存在时，所有进程在下一题前停止。

### 7.5 回传内容

- 每个（数据集 × 骨干）一份汇总 JSON，文件名与运行输出对应（如 `summary.<数据集>.<骨干>.json`）。
- 每份汇总附一句话：StepRead 与 Single 的关键差异（数值与方向）。
- 同时回传：每个运行的标准错误日志的最后 50 行、运行环境版本（Python、torch、transformers、pyserini 版本）、GPU 型号与显存峰值。
- 不回传模型权重、题集原文或检索语料。
- 另外回传 `bm25_check.py`（指南第 4 节 (d) 使用的核对脚本），以便入库。

### 7.6 注意

- 本轮只跑主实验，不跑新的消融或对照；需要时另行答复。
- 所有运行只推理，不训练；所有运行使用冻结的推理、计分、提示与路由规则（第 0 节）。

## 8. 第一轮主实验后的诊断（执行 agent 照此执行）

### 8.1 第一轮结果的性质

第一轮主实验（第 7 节）的 15 个运行全部完成、0 失败。结果是**探索性的**：题集与方法的设计阶段都接触过同一批 dev 题，因此任何结论都不能直接作为论文主张。诊断步骤的目的是判断结果的原因，不是挽救结果。

### 8.2 每卡进程数（修正第 7.1 节）

- 实测：同样 60 题，每卡 2 个进程 63.4 题/分，3 个进程 78.2 题/分（四卡合计），4 个进程 75.6 题/分（无提升）。
- 采用：**每卡 3 个进程，共 12 个**，若显存不足则退回每卡 2 个。
- 注意：每卡 3 个进程时单卡显存总占用约 75 GB（上限 81.6 GB），须逐卡监控。

### 8.3 诊断 A（需要 GPU）：浅池对照

对 2wikimultihopqa 与 hotpotqa 的 eval1000，各骨干各跑一次浅池（K=5）：

```bash
python scripts/run_steprag.py --dataset 2wikimultihopqa --k 5 --limit 1000 --out runs/2wikimultihopqa.<骨干>.k5.eval1000.jsonl --stop-file runs/STOP
python scripts/run_steprag.py --dataset hotpotqa        --k 5 --limit 1000 --out runs/hotpotqa.<骨干>.k5.eval1000.jsonl --stop-file runs/STOP
```

目的：若浅池（K=5）的掉点明显小于深池（K=20），则掉点来自"池子太深"的干扰。

### 8.4 诊断 B（零 GPU）：按首段是否命中切分

对 2wikimultihopqa 与 hotpotqa 的 eval1000 运行结果，按题切分：
- 第一组："P0 的 3 段中已经含金标答案"的题（用 `answer_in_passages` 判断）；
- 第二组：其余题。

分别计算 StepRead 与 Single 的 EM 差。若掉点集中在第一组，即支持"第一遍已经命中时，额外的段落造成干扰"的解释。把两组的题数与差值一并回传。

### 8.5 回传

- 诊断 A、B 的汇总（同第 7.5 节的格式）。
- 每卡进程数的实测记录（如与 8.2 不同，写明实测值）。
- 不改任何冻结规则（推理、计分、提示、路由、K=20 的定义）；K=5 只作为对照运行。

## 9. 更正：MuSiQue 第一轮结果作废，需要重跑（执行 agent 必读）

### 9.1 问题

MuSiQue 示例（`steprag/examples/musique_examples.json`）的推理过程末尾含有"So the answer is …"，而提示模板会再追加一次答案行。这导致 Single 的抽取结果格式异常：精确匹配（EM）几乎为 0，但包含式（答案是否出现在输出中）并不低。2Wiki 与 HotpotQA 的示例不含该标记，不受影响。

该示例已修正（推理过程末尾的答案句已删除）。第 7 节的 MuSiQue 结果（所有骨干、eval1000、eval50、eval150）**全部作废**，不得用于任何比较或结论。2Wiki、HotpotQA 的第一轮结果不受影响。

### 9.2 需要执行的重跑

在拉取最新版本（提交 `3e27eeb` 或更新）后，对 MuSiQue 的三个子集（eval1000、eval50、eval150）与三个骨干，**同时重跑 Single 与 StepRead 两个臂**。两个臂都使用修正后的示例，保证可比。

- Single 的运行方式与 StepRead 相同，只是切换到对应的 Single 脚本或参数（如执行环境中已有的对照入口）。若没有现成入口，停止并报告，不要自行实现新的对照。
- 重跑完成后，计分时同时报告 EM、F1 与包含式三项。

### 9.3 回传

- 重跑的 MuSiQue 结果（两个臂、三个子集、三个骨干）。
- 在回传中注明：本次结果使用修正后的示例，第一轮结果已作废。
- 不回传第一轮的 MuSiQue 结果作为结论；若需要保留，只作为"已作废的运行记录"附上文件名。
