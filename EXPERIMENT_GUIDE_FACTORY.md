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

**(a) 语料**：wiki-18（21,015,324 段，字段 `id`、`contents`，标题取 `contents` 的首行：首行以一对外层双引号包住时取引号内文字，否则取整行；见第 10.2 节 (d) 0b 第 1 条的改动登记）。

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
预期：全部通过（当前 318 项）。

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
2. `python -m unittest discover -s tests -p "test_*.py"` 全部通过（当前 318 项）。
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

### 9.2 需要执行的重跑（四卡）

对 MuSiQue 的三个子集（eval1000、eval50、eval150）与三个骨干（Qwen3-8B、Mistral-7B-Instruct-v0.3、Llama-3.1-8B-Instruct），**同时重跑 Single 与 StepRead 两个臂**。两个臂都使用修正后的示例，保证可比。

**两个臂在同一次运行中产生。** `run_steprag.py` 的每一行同时记录两个臂：StepRead 的输出在 `prediction`（计分在 `scores`），Single 的输出在 `draft`（计分在 `single_scores`；布尔题路由到闭卷时，两个臂都取 `prediction`）。所以每个（骨干 × 子集）只运行一次，不需要另外的 Single 入口。

#### (a) 开工前检查（任一项不通过即停止并报告）

1. `git pull` 到最新 `main`，至少包含提交 `6bdb56b`（修正 MuSiQue 示例）与新增第 10 节的提交。（本节旧版写的 `3e27eeb` 早于示例修正，不够新。）
2. `python -m unittest discover -s tests -p "test_*.py"` 全部通过（当前 318 项）。
3. **重新生成 MuSiQue 的示例文件。** 运行时读的是 `$STEPRAG_DATA_DIR/demos/musique.json`，不是仓库里的 `steprag/examples/musique_examples.json`；第一轮用的那份是旧示例。先备份旧文件，再由仓库中修正后的示例重新生成，最后核对：

```bash
cp "$STEPRAG_DATA_DIR/demos/musique.json" "$STEPRAG_DATA_DIR/demos/musique.round1.json"
python - <<'EOF'
import json, os
src = json.load(open("steprag/examples/musique_examples.json", encoding="utf-8"))
dst = os.path.join(os.environ["STEPRAG_DATA_DIR"], "demos", "musique.json")
with open(dst, "w", encoding="utf-8") as f:
    json.dump({"cases": src["examples"]}, f, ensure_ascii=False, indent=1)
EOF
python -c "import os; from steprag.prompts import load_demo; print(load_demo(os.path.join(os.environ['STEPRAG_DATA_DIR'], 'demos', 'musique.json')).count('the answer is'))"
```

   最后一条命令必须输出 `8`（8 条示例各有一个答案标记）；输出 `16` 说明仍是旧示例，停止。2Wiki 与 HotpotQA 的示例文件不动。
4. 生成 eval1000 的四个分片清单（把 eval1000 分给 4 个进程；四片合起来正好是 dev 文件顺序的前 1000 题，与第一轮 `--limit 1000` 是同一批题）：

```bash
python - <<'EOF'
import json, os
d = os.environ["STEPRAG_DATA_DIR"]
ids = [json.loads(l)["id"] for l in open(os.path.join(d, "musique", "questions.jsonl"), encoding="utf-8") if l.strip()][:1000]
assert len(ids) == 1000 and len(set(ids)) == 1000
for j, (a, b) in enumerate([(0, 300), (300, 600), (600, 900), (900, 1000)], 1):
    with open(os.path.join(d, "qids", "musique_eval1000_part%d.json" % j), "w", encoding="utf-8") as f:
        json.dump(ids[a:b], f)
EOF
```

5. 输出目录用新目录 `runs/musique_r2/`。不得写到第一轮的结果文件上，也不得对第一轮的结果文件用 `--resume`（`--resume` 会跳过已有的题，等于沿用旧示例的结果）。

#### (b) 运行清单：9 个运行，拆成 12 个进程槽位

| 槽位 | 骨干 | 任务（同一槽位内依次执行） | 题数 |
|---|---|---|---|
| 1、2、3 | Qwen3-8B | eval1000 的 part1、part2、part3，各占一个槽位 | 各 300 |
| 4 | Qwen3-8B | eval1000 part4 → eval150 → eval50 | 100 + 150 + 50 |
| 5、6、7 / 8 | Mistral-7B-Instruct-v0.3 | 同上 | 同上 |
| 9、10、11 / 12 | Llama-3.1-8B-Instruct | 同上 | 同上 |

- 共 3 × 1,200 = 3,600 题，每个槽位 300 题，负载均衡。
- 每卡 3 个进程（第 8.2 节）：卡 0 跑槽位 1–3，卡 1 跑槽位 5–7，卡 2 跑槽位 9–11，卡 3 跑槽位 4、8、12。某卡显存超标（单卡总占用接近 81.6 GB 或出现 OOM）时，该卡降为 2 个进程，多出的任务排到最先空出的槽位；不要留卡空闲。
- 预计墙钟约 1 小时（按第 8.2 节的实测吞吐推算，未实测）。

命令（先执行前三行；再对每个骨干各执行一次后面一段，Qwen3-8B 用 `G=0`，Mistral-7B-Instruct-v0.3 用 `G=1`，Llama-3.1-8B-Instruct 用 `G=2`；三个骨干都启动后 `wait`。也可以用执行环境自己的排队脚本，只要槽位、文件名与参数一致）：

```bash
mkdir -p runs/musique_r2
Q=$STEPRAG_DATA_DIR/qids
R="python scripts/run_steprag.py --dataset musique --k 20 --stop-file runs/STOP"

B=Qwen3-8B; G=0
export STEPRAG_MODEL_DIR=<该骨干的模型目录>
O=runs/musique_r2/musique.$B.k20
for j in 1 2 3; do            # 槽位 1–3：卡 G 上 3 个进程
  CUDA_VISIBLE_DEVICES=$G $R --ids "$Q/musique_eval1000_part$j.json" --out $O.eval1000.part$j.jsonl > $O.eval1000.part$j.summary.json 2> $O.eval1000.part$j.stderr.log &
done
(                             # 槽位 4：卡 3 上 1 个进程，三个任务依次执行
  CUDA_VISIBLE_DEVICES=3 $R --ids "$Q/musique_eval1000_part4.json" --out $O.eval1000.part4.jsonl > $O.eval1000.part4.summary.json 2> $O.eval1000.part4.stderr.log
  CUDA_VISIBLE_DEVICES=3 $R --ids "$Q/musique_eval150.json" --out $O.eval150.jsonl > $O.eval150.summary.json 2> $O.eval150.stderr.log
  CUDA_VISIBLE_DEVICES=3 $R --ids "$Q/musique_eval50.json" --out $O.eval50.jsonl > $O.eval50.summary.json 2> $O.eval50.stderr.log
) &
```

- 停止条件：`runs/STOP` 存在时，所有进程在下一题前停止；任何一个运行报错，记录错误并继续其它运行，全部结束后统一汇报（同第 7.4 节）。中断后只能对 `runs/musique_r2/` 里的同名文件加 `--resume` 续跑。
- 运行期间按第 10.3 节记录各卡显存。

#### (c) 计分

全部结束后，用第 10.1 节的脚本汇总重跑结果（两个臂、三个子集、三个骨干；strict、strict_line、legacy 三种口径下的 EM、F1、包含式都在其中；eval1000 的四个分片自动合并）：

```bash
python scripts/recompute_musique.py --runs-dir runs/musique_r2 > runs/musique_r2/summary.musique_r2.json
```

- 核对：每个骨干 eval1000 的 `expected.n_missing` 应为 0；`markers.single` 中答案标记出现 2 次以上的比例应接近 0（修正后的示例不再诱导重复标记），超过 5% 时在回传中注明。
- 每个分片的 `*.summary.json` 只覆盖该分片，以 `summary.musique_r2.json` 为准。

### 9.3 回传

- 重跑的 MuSiQue 结果（两个臂、三个子集、三个骨干）。
- 在回传中注明：本次结果使用修正后的示例，第一轮结果已作废。
- 不回传第一轮的 MuSiQue 结果作为结论；若需要保留，只作为"已作废的运行记录"附上文件名。

## 10. D-1 的第 −1 步与第 0 步（执行 agent 照此执行）

本节新增两步：第 −1 步（零 GPU）用第一轮 MuSiQue 的逐题输出重新计分；第 0 步（GPU，四卡）检验 D-1（绑定仿冒准入）的前提。两步的判据都在本节预先写死，结果出来后不得修改。

- StepRead 暂不作为方法候选，等第 −1 步的结果再定。
- 顺序：第 −1 步只用 CPU，可与第 9.2 节的重跑同时开始。第 0 步需要修正后的 MuSiQue 示例（第 9.2 节 (a) 第 3 条），在第 9.2 节重跑结束、且第 0 步的入口脚本入库之后开始（见 10.2 (g)）。
- 资源：所有 GPU 任务都用四卡，每卡进程数按第 8.2 节（先 3 个，显存超标降为 2 个），不要留卡空闲。
- 不改冻结规则（推理、计分、提示、路由、K = 20）。

### 10.1 第 −1 步（零 GPU）：MuSiQue 第一轮结果的重新计分

**目的。** 检验第一轮“StepRead 在 MuSiQue 上 EM 领先约 12–18 分”是不是 Single 一侧的格式假差（第 9.1 节：Single 模仿旧示例写出两遍答案标记，而抽取取第一个标记之后的全部文字）。

**输入。**
- 第一轮 MuSiQue 的逐题输出（`run_steprag.py` 的结果文件，三个骨干 × eval1000、eval150、eval50）。所在目录由执行环境指定，用环境变量 `STEPRAG_RUNS_DIR` 表示。脚本只读该目录本层，不进子目录；该层不要放第 9.2 节重跑的文件（若第一轮文件在 `runs/` 本层，重跑写入的 `runs/musique_r2/` 是子目录，不会被读到）。
- 文件名须形如 `musique.<骨干>.k20.<子集>[.<任意后缀>].jsonl`（与第 7.4 节一致；同一运行的分片，如 `….eval1000.part1.jsonl`，自动合并）。文件名不合此式时，写一个清单文件，用 `--manifest` 指定（格式见脚本文首）。
- 金标答案：`$STEPRAG_DATA_DIR/musique/questions.jsonl`。题号清单 `$STEPRAG_DATA_DIR/qids/musique_eval50.json`、`musique_eval150.json` 只用来核对题是否齐全。

**命令。**

```bash
export STEPRAG_RUNS_DIR=<第一轮 MuSiQue 逐题输出所在目录>
python scripts/recompute_musique.py > recompute_musique.round1.json
```

退出码 0 为成功；2 为输入有误（标准输出为 `{"status": "error", ...}`，原因写在标准错误），停止并报告。

**脚本做什么**（`scripts/recompute_musique.py`；只读，不用 GPU，不依赖 torch）：
1. 每行同时取两个臂：StepRead = `prediction`，Single = `draft`（布尔题路由到闭卷时两个臂都取 `prediction`，与 `run_steprag.py` 相同）。任一臂缺字段的行，两个臂一起剔除，保证两个臂按题对齐。同一题号出现多次且输出不同时报错退出（多半是混入了不同轮次的文件）。
2. 计分只用 `steprag/text.py` 的 `score_all` 与 `contains_answer`，不另写计分：
   - 原口径：strict、strict_line、legacy 三种抽取口径下的 EM、F1、包含式、是否答对；
   - 截断口径（诊断用）：原文中答案标记 `the answer is` 出现两次及以上时，从第二个标记处截断，并去掉紧挨在它前面的 `So `，再用 `score_all` 计分。只改送进计分的文字，不改冻结的抽取与计分规则；
   - 全文包含：整段输出中是否出现金标（`contains_answer`），只作描述。
3. 两个臂的差值（StepRead − Single，百分点）；按题配对的不一致题数与精确符号检验的 p 值。
4. EM 与包含式之差的分解（`gap`，见下表）。
5. 核对：重算的原口径分数与结果文件里原有的 `scores` / `single_scores` 是否一致（`stored_check`）；题是否齐全（`expected`）。

**判定（预先写死）。** 只用合并三个骨干的 eval1000（K = 20）；eval150、eval50 题数太少，只报告，不判定。每条判定都要求 strict 与 strict_line 两种口径的方向一致，不一致记为 `inconsistent`，不下结论。
1. 包含式：StepRead − Single ≤ 0 时，记录“StepRead 在 MuSiQue 上不领先”（`verdict.contain = "not_leading"`）；> 0 时记 `leading`。
2. EM：看截断口径下的 EM 差。≤ 0 时记 `verdict.em_after_cut = "not_leading"`（若原口径下 EM 领先，记录“截断重复的答案标记后 EM 领先消失”，即格式假差）。> 0 时记录“EM 差仍在”（`leading`），连同原口径与截断口径的 EM 差、`gap` 中 EM 与包含式之差的分解一起回传。
3. 每个骨干的 eval1000 也给出同样两项（`verdict.per_backbone_eval1000`），只报告。
4. `stored_check` 的 `mismatch` 不为 0，或 eval1000 的 `expected.n_missing` 不为 0 时，在回传中注明原因（不改变判定）。

**产出。** `recompute_musique.round1.json`（纯 ASCII 的 JSON）。主要字段：

| 字段 | 含义 |
|---|---|
| `status` | `ok` 或 `error` |
| `verdict.contain`、`verdict.em_after_cut` | 判定：`not_leading` / `leading` / `inconsistent` / `no_data` |
| `verdict.em_original` | 原口径下 EM 的方向（取值同上），用于对照 |
| `verdict.statements` | 两句中文结论（含数值），原样写进回传 |
| `verdict.per_backbone_eval1000` | 每个骨干 eval1000 的两项判定 |
| `runs[]`、`pooled[]` | 每个（骨干, K, 子集）一组；`pooled` 按（K, 子集）合并全部骨干，`backbone` 记为 `ALL` |
| `n_paired` | 两个臂都能计分的题数 |
| `counts` | `rows` 读到的行；`bad_lines` 解析失败的行；`no_qid`；`other_dataset`；`missing_fields` 缺字段（两个臂一起剔除）；`no_gold` 题集里没有该题或金标为空；`duplicate_rows` 内容相同的重复行（只算一次） |
| `expected` | `n_expected`、`n_missing`、`n_extra`（eval1000 为题集文件前 1000 题；eval150、eval50 为题号清单；没有清单时为 null） |
| `markers` | 每个臂的输出中答案标记出现 0、1、2 次以上的题数，及 2 次以上的比例 |
| `scores.<口径>` | 口径：`strict`、`strict_line`、`legacy`（原口径），`strict.cut`、`strict_line.cut`、`legacy.cut`（截断口径）。每个口径下：`stepread`、`single` 的 `em`、`f1`、`contain`、`correct`（百分数）；`diff`（StepRead − Single，百分点）；`discordant`（`stepread_only`、`single_only` 题数与 `p_exact`） |
| `gap.<口径>.<臂>` | EM 与包含式之差的分解（原口径）：`n_contain_not_em` 包含但不精确匹配的题数，分为 `repeated_marker`（抽出的答案里仍含答案标记）与 `other`；`repeated_marker_fixed_by_cut` 截断后精确匹配的题数；`n_em_not_contain`；百分点形式满足 `contain_minus_em_pp = repeated_marker_pp + other_pp − em_not_contain_pp`；`em_up_by_cut`、`em_down_by_cut` 截断后 EM 变化的题数 |
| `gap.<口径>.diff_pp` | 上述百分点各项的两臂之差（StepRead − Single） |
| `contain_anywhere` | 全文包含（描述） |
| `stored_check` | 每个臂的 `checked`、`absent`、`mismatch` |

### 10.2 第 0 步（GPU，四卡）：D-1 的前提检验

#### (a) 目的

D-1（绑定仿冒准入）要从深池里挑出“确实在讲问题链上实体”的段落，并在不用标注的情况下控制误收比例。它成立的前提是：读取器用一段证据，是因为这段讲的是问题链上的实体，而不只是因为里面有可以照抄的片段；并且这种差别能用一个成对统计量 W 读出来。做法：把段落的主语换成一个无关的替身名（仿冒段落），比较读取器在原段落与仿冒段落上的表现。本步只检验前提，不做端到端比较，不计算任何答题分数。

#### (b) 题集（新题，与 eval1000、eval150、eval50 互不重叠）

- 2wikimultihopqa、hotpotqa：dev 文件顺序第 2,001 题起的全部题，用第 2 节的 `spread_sample` 均匀取 300 题（第 1,001–2,000 题本步不用，留给后续步骤）。
- musique：dev 文件去掉 eval1000（前 1,000 题）、eval50、eval150 之后剩下的 1,302 题，用 `spread_sample` 均匀取 300 题。本步用掉 300 题后剩 1,002 题；若进行后续的第 1 步，MuSiQue 的新题只能从这 1,002 题里取，不得包含本步的 300 题（本步的结果用于决定是否继续，这些题不再算新题）。
- 生成命令（规则同上，`spread_sample` 与第 2 节相同；写成 `$STEPRAG_DATA_DIR/qids/<数据集>_probe300.json`）：

```bash
python scripts/bka_probe.py ids              # 三个数据集；加 --dry-run 只核对、不写
```

  - 2Wiki、HotpotQA 从第 2,001 题起不足 300 题，或 MuSiQue 剩下的不是正好 1,302 题（例如题集文件不是 dev 全集），脚本以退出码 2 报错：停止并报告。
  - 清单文件已存在时只核对，与上述构造不同即报错，不覆盖。0a、0b、0c 运行前都再核对一次清单与构造完全相同。
  - 布尔题留在清单里，按冻结路由判定后不进入统计（只记数）。

#### (c) 骨干与数据量

- 骨干：Llama-3.1-8B-Instruct、Qwen3-8B（第 0 节的规则骨干）。
- 数据量：3 个数据集 × 300 题 × 2 个骨干 = 1,800 个（题, 骨干）；池子平均约 21 段，约 3.8 万个（题, 段, 骨干），每个在两个探针位置各算一次。

#### (d) 流程

**0a 草稿与池子（GPU）。** 对每题、每个骨干：P0 = BM25 前 3（以问题为查询）；草稿 d = Single(q, P0)（与 `run_steprag.py` 相同的提示与贪心生成）；池子 C = P0 ∪ 草稿查询的 BM25 前 20（`build_pool`，K = 20，与 StepRead 相同）。布尔题按冻结路由判定，记 `routed = true`，不进入后续步骤。

**0b 构造仿冒段落（CPU；两个骨干的 0a 都完成后再做）。** 对池中每段 c：
1. 标题 t：段落正文的第一行，去掉首尾空白。这一行以一对外层双引号包住（以双引号开头、以双引号结尾）时，t 取引号内的文字；不带外层双引号时（包括引号不成对，例如标题本身以引号开头、不以引号结尾），t 取整行。第一行为空或只有空白时，记为 `unparsed`，不进入统计。三个数据集用同一条规则。
   - 改动登记（2026-12-14，第 0 步冒烟之后、完整运行之前）：本条原写“去掉首尾空白与外层的一对双引号（wiki-18 的格式）。第一行不是带双引号的标题时，记为 `unparsed`”。改动原因：执行环境反馈 #12 的冒烟中，hotpotqa 的 0b `unparsed` 占 7.84%，超过 (f) 的 5% 门槛，0b 停止；执行环境抽样 wiki-18 段落，89.87% 的第一行带双引号，10.13% 不带，不带引号的段落第一行同样是标题，原规则把这些段落都记成了 `unparsed`。改动内容：带外层双引号时取引号内的文字（与原规则相同），不带时取整行；标题这一层只在第一行为空或只有空白时记 `unparsed`，第 2 条（e 少于 2 个字符记为 `unparsed`）不变。这条改动是看过冒烟结果之后作出的，不是预先登记的规则；完整运行尚未开始，(f) 的“第 0 步只完整运行一次”照旧适用。门槛不变：任一（数据集, 骨干）中 `unparsed` 超过 5%，或含金标段落的题不到 20%，仍然停止；第 2–8 条、0c、0d 与 (h) 的判据也都不变。适用范围：三个数据集统一适用，不只是 hotpotqa。0b 汇总的 `per_backbone` 另记 `n_title_unquoted`（该骨干非布尔题池子里第一行不带外层双引号、按整行取标题的段数，分母与 `unparsed` 相同），只报告，不参与判定，回传时一并写明。冒烟按 (f) 重做，换新的 `--out-dir`（例如 `runs/bka_smoke2`），旧目录保留，作为这次停止的记录。
2. 主语实体 e：t 去掉结尾的括号消歧义部分（如 “Mercury (planet)” → “Mercury”）。e 少于 2 个字符时，记为 `unparsed`。
3. 类别：在段落正文（第一行之后）中按下表数每类关键词的出现次数（不区分大小写，整词匹配），取次数最多的一类；全为 0 或最多的不止一类时记为 `other`。

| 类别 | 关键词 |
|---|---|
| person | he, she, his, her, him, born, died, married, wife, husband, son, daughter, actor, actress, singer, player, politician, writer |
| work | film, album, song, novel, book, series, episode, released, directed, starring, recorded, published, single, game |
| place | city, town, village, county, river, located, population, district, province, capital, region, municipality, island, mountain |
| org | company, university, college, school, founded, team, club, band, party, organization, organisation, corporation, headquartered, members |

4. 替身名 z：候选为同一数据集、两个骨干全部池子里其他段落的主语实体，要求与 e 同类别、词数相同、不等于 e、不含数字，并且不出现在本题的问题、两个骨干的草稿、两个骨干池子的任何一段里（不区分大小写的子串匹配）。候选去重后按字符串排序，取下标 `int(hashlib.sha256(f"{dataset}\t{qid}\t{pid}".encode("utf-8")).hexdigest(), 16) % len(候选)`。没有候选时，把词数放宽到相差 1 以内再找一次；仍没有，记为 `no_standin`，不进入统计。同一（题, 段）在两个骨干下用同一个替身名。
5. 仿冒段落 c̃：在段落全文（含第一行标题）中，把 e 的每一次出现（区分大小写；整词，即前后都不是字母或数字）换成 z。person 类且 e 至少两个词时，另把 e 的最后一个词（姓，至少 3 个字母）的整词出现换成 z 的最后一个词。记下第一行以外的替换次数 `n_replaced`。关系、日期、宾语一字不动。
6. 金标：t 经 `normalize_answer` 后等于某个金标支撑标题（同样规范化）的段落为金标段落。金标支撑标题取 FlashRAG dev 文件的 `metadata`：2Wiki、HotpotQA 取 `supporting_facts` 里的标题；MuSiQue 按子问题顺序遍历 `metadata.question_decomposition[*].support_paragraph`，取 `is_supporting` 为真的段落的 `title`（同一标题只算一次；`metadata` 里另有 `paragraphs` 也不读）。字段名以执行环境的文件为准；读不到时停止并报告，不要猜。
   - MuSiQue 读不到的情形（以退出码 2 停止，报错写明题号与字段，不跳过、不补造）：缺 `question_decomposition`，或它不是列表、是空列表；某个子问题不是对象或缺 `support_paragraph`；`support_paragraph` 不是对象，或缺 `title`、`is_supporting`；`title` 不是非空字符串；`is_supporting` 不是布尔值（也接受 0、1）。结构完整、只是没有 `is_supporting` 为真的段落时，该题没有金标标题，不报错，计入 0a 的 `n_list_without_gold_titles` 与 0b 的 `n_questions_without_gold_titles`。
   - 改动（反馈 #11 之后）：本条原写“MuSiQue 取 `paragraphs` 里 `is_supporting` 为真的段落的标题”。执行环境的 FlashRAG 版 MuSiQue 没有 `metadata.paragraphs`，支撑段落在各子问题的 `support_paragraph` 里，0a 的 dry-run 因此在 `dev_1000` 以退出码 2 停止（反馈 #11 第五节）。现只改 MuSiQue 的读取路径；金标的判定（标题规范化后相等）与 2Wiki、HotpotQA 的读取都不变。上述字段结构依据反馈 #11 的描述，执行环境先用 `0a --dry-run` 确认 MuSiQue 通过，并在回传中写明 `n_list_without_gold_titles`（预期为 0），再做冒烟。
7. 重叠：e 的规范化词（`normalize_answer` 后按空格切分，去掉 of、in、on、at、to、for、by、and、or、from、with、de、la、le、les、el、del、da、di、du、der、die、das、von、van、y）与问题、各金标支撑标题（去掉括号部分）、各金标答案的规范化词有交集时，记 `overlap = true`。非金标段落分两组：`overlap = false` 为无关段落（零假设的检验对象），`overlap = true` 为易混淆段落。
8. 实现细则（以 `scripts/bka_probe.py` 为准）：0b 对两个骨干池子的并集逐个（题, 段）做一次，同一段在两个骨干下的记录相同。替身名的候选取本数据集、两个骨干全部池子里能解析出主语实体的段落的实体；候选的类别取它作为主语的那一段的类别（同一实体可以出现在几类里）。“不等于 e、不含数字、不在本题文字里”三条对每个候选逐个检查。替换在全文中一次扫描完成，不会把刚换进去的文字再换一遍。词数放宽后才选中的，记 `standin_relaxed = true`。

**0c 探针与打分（GPU）。** 对每题、每个骨干、两个探针位置 h：
- h1：空前缀（读取器写第一句之前）。h2：草稿正文的第一句（`draft_body_sentences(d)[0]`），按 `suffix_ids(" " + 第一句)` 编码，接在 “Answer:” 之后。草稿没有正文句时只做 h1，记 `h2_missing`。
- 分支：b0 为闭卷提示；对池中每段 c_i（已排除 `unparsed`、`no_standin`），b_i 与 b̃_i 分别为只带 c_i、只带 c̃_i 的提示（与 StepRead 的分支提示相同：`context_pieces(demo, [x], question)`），然后都接上前缀 h。
- 试写 t(x)：每条分支在前缀之后贪心写至多 12 个 token，写到句末提前停（与 StepRead 的 S4 相同：`TRIAL_TOKENS`、`SentenceCutter`），同时记下自己每个 token 的对数概率。
- 交叉打分：A(x, y) = log P(t(x) | x, h) − log P(t(x) | y, h)，后一项在 y 的分支上对 t(x) 强制解码（`BranchSession.score`）。W_i(h) = A(c_i, c̃_i) − A(c̃_i, c_i)：交换原段落与仿冒段落，W 正好变号。
- 原始影响力：a_i(h) = log P(t(c_i) | c_i, h) − log P(t(c_i) | b0, h)（即 StepRead 的支持度）。
- 主统计量：W_i = W_i(h1) + W_i(h2)（h2 缺失时只取 h1）。对照：a_i = a_i(h1) + a_i(h2)；BM25 名次 r_i（在池中的位置，P0 在前，从 1 起）。
- 实现：闭卷、各原段落、各仿冒段落三类分支放在同一个会话里一起试写，直接调用 StepRead 的 S4 与支持度（`stepread._round`，预算取 L = 12，所以不进入 S6 落笔），a_i(h) 就是其中的支持度；A 的后一项逐行调用 `BranchSession.score(y 的行, [t(x)])`。h2 的前缀对所有分支一起落笔（`BranchSession.commit`）。另记仿冒段落自己的支持度 `a_knock`（描述用）。`--pair-chunk m` 时每个会话至多放 m 对（另加闭卷分支），只省显存，不改计算规则。

**0d 统计（CPU）。** 对每个（数据集, 骨干）分别计算（布尔题、`unparsed`、`no_standin` 不计）：
- AUROC(W)：金标段落对全部非金标段落，同一（数据集, 骨干）的全部（题, 段）放在一起算（Mann–Whitney，平局记 0.5）。
- AUROC(a)、AUROC(−r)，以及 ΔAUROC = AUROC(W) − max(AUROC(a), AUROC(−r))。
- P(W > 0)：分别在无关段落、易混淆段落、金标段落中计算；另报 P(W = 0)（`p_zero` 按该格全部计入统计的段落算，`p_zero_by_group` 按三组各算一次）。W 或 a 不是有限数的段落不进入统计，计入 `n_nonfinite`。
- 描述性：两个探针位置各自的 AUROC(W(h))；按题平均的 AUROC（只算同时有金标与非金标段落的题）；knockoff+ 阈值下的准入段数、准入段中非金标的比例、金标召回率。阈值 T = min{t > 0 : (1 + #{W ≤ −t}) / max(1, #{W ≥ t}) ≤ α}，α = 0.2，t 取各非零 |W| 的值，同一（数据集, 骨干）的全部 W 一起定。

#### (e) 输出文件与字段

文件都在 `--out-dir`（默认 `runs/bka`）；`<骨干>` 为 `--backbone` 的值；按 `--shard k/n` 分片时，文件名在 `.jsonl` 前加 `.s<k>of<n>`，0b、0c、0d 读取时自动合并各片。

- `0a.<数据集>.<骨干>.jsonl`，每题一行：`dataset`、`backbone`、`model`（模型目录名）、`qid`、`routed`、`draft`、`draft_query`、`p0_ids`、`pool_ids`、`pool_texts`（池中段落正文，0b、0c 要用；只留在执行环境，不回传）、`seconds`。
- `0b.<数据集>.jsonl`，每个（题, 段）一行（两个骨干池子的并集）：`qid`、`pid`、`status`（`ok` / `unparsed` / `no_standin`）、`title`、`entity`、`class`、`standin`、`standin_relaxed`、`n_replaced`、`gold`、`overlap`、`knock_text`（仿冒段落正文，只留在执行环境）。`0b.<数据集>.summary.json`：计数、每个骨干的停止检查（`per_backbone`）、`sanity`（`n_identical_knockoffs`、`n_standin_leaks`）、`stop`、`stop_reasons`。
- `0c.<数据集>.<骨干>.jsonl`，每题一行：`qid`、`routed`、`h2_missing`、`h2_prefix`、`n_pool`、`n_ok`、`n_rows`、`seconds`（该题 0c 的 GPU 秒）、`gpu_peak_gib`（该题的显存峰值）、`stats`，以及逐段记录的数组 `passages`。逐段记录：`dataset`、`backbone`、`qid`、`pid`、`rank`、`in_p0`、`status`、`title`、`entity`、`class`、`standin`、`n_replaced`、`gold`、`overlap`、`W_h1`、`W_h2`、`W`、`a_h1`、`a_h2`、`a`、`a_knock_h1`、`a_knock_h2`、`A_orig_h1`、`A_knock_h1`、`A_orig_h2`、`A_knock_h2`、`trial_orig_h1`、`trial_knock_h1`、`trial_orig_h2`、`trial_knock_h2`（试写记文字；h2 缺失、或该段不是 `ok` 时为 null）。
- `0d.summary.json`（纯 ASCII 的 JSON，同时打印到标准输出）：`cells` 为每个（数据集, 骨干）一项，含 `n_questions`、`n_missing`、`n_routed`、`n_h2_missing`、`n_passages`、`n_unparsed`、`n_no_standin`、`n_ok`、`n_nonfinite`、`n_gold`、`n_unrelated`、`n_confusable`、`n_questions_with_gold`、`auroc_W`、`auroc_a`、`auroc_rank`、`delta_auroc`、`p_pos_unrelated`、`p_pos_confusable`、`p_pos_gold`、`p_zero`、`p_zero_by_group`、`auroc_W_h1`、`auroc_W_h2`、`auroc_W_per_question`、`knockoff_plus`（`threshold`、`n_admitted`、`false_admission_rate`、`gold_recall`）、`checks`（`valid`、`S1`、`S2`、`S3`）、`cell_pass`、`notes`（只报告，见 (h)）、`seconds_per_question_0c`、`gpu_peak_gib_max`；顶层为 `per_backbone`（每个骨干通过的数据集数与名单）、`premise`（`pass` / `fail`；不是完整运行时为 `not_evaluated`）、`sanity` 与 `sanity_ok`。
- `0d.<数据集>.<骨干>.numeric.jsonl`：每段一行，只有题号、段号、`rank`、`in_p0`、`status`、`class`、`gold`、`overlap`、`n_replaced` 与各数值字段，不含正文、标题、替身名或试写。回传逐段记录时只传这个文件。
- 完整运行指：不带 `--first`，三个数据集、两个骨干都齐，且 0c 没有缺题。0c 有缺题时 0d 报错退出；运行中途想看部分结果，加 `--allow-incomplete`（此时 `premise` 为 `not_evaluated`）。

#### (f) 停止条件

- `runs/STOP` 存在时，所有进程做完当前题即停。
- 任何报错：停止该进程，保留已写的结果，记录错误。
- 0a 完成后，若任一（数据集, 骨干）中 `unparsed` 段落超过 5%，或至少含一个金标段落的题不到 20%，停止并报告（多半是标题格式或金标字段对不上），不进入 0c。
- 先做冒烟：Qwen3-8B，每个数据集 5 题，单卡，跑完 0a–0d。检查：每个仿冒段落都与原段落不同；替身名不出现在本题的问题、草稿与池子里；W、a 没有 NaN 或无穷大；记下每题 GPU 秒与显存峰值。不通过即停止并报告。
- 第 0 步只完整运行一次。不得根据结果修改仿冒规则、题集或判据后重跑；发现实现错误时，修正后全量重跑，并在回传中写明原因与两次的结果。
- 实现：停止文件用 `--stop-file runs/STOP` 传给 0a、0c。报错时该进程以退出码 1 停止，已写的结果保留，报错写入 `<结果文件>.failed.json`；查明原因后加 `--resume` 续跑（只跳过本片结果文件里已有的题）。0a 之后的停止检查由 0b 做（按骨干分别算：unparsed 的分母是该骨干非布尔题池子里的全部段落；含金标段落的题的比例，分母是该骨干的非布尔题）；不通过时 0b 以退出码 3 结束，结果与 `0b.<数据集>.summary.json` 照写，供检查，0c 拒绝运行。
- 冒烟命令（单卡，单独的目录；`STEPRAG_MODEL_DIR` 指向 Qwen3-8B）：

```bash
O="--out-dir runs/bka_smoke --first 5"
python scripts/bka_probe.py ids
for D in 2wikimultihopqa hotpotqa musique; do
  CUDA_VISIBLE_DEVICES=0 python scripts/bka_probe.py 0a --dataset $D --backbone Qwen3-8B $O --stop-file runs/STOP
  python scripts/bka_probe.py 0b --dataset $D --backbones Qwen3-8B $O
  CUDA_VISIBLE_DEVICES=0 python scripts/bka_probe.py 0c --dataset $D --backbone Qwen3-8B $O --stop-file runs/STOP
done
python scripts/bka_probe.py 0d --backbones Qwen3-8B $O > runs/bka_smoke/0d.stdout.json
```

  冒烟的检查项对应 0d 输出的 `sanity`：`n_identical_knockoffs = 0`（每个仿冒段落都与原段落不同）、`n_standin_leaks = 0`（替身名不出现在本题的问题、草稿与池子里）、`n_nonfinite = 0`（W、a 没有 NaN 或无穷大），`sanity_ok` 为 true 才算通过；每题 GPU 秒与显存峰值看 `seconds_per_question_0c`、`gpu_peak_gib_max`（逐题值在 0c 记录的 `seconds`、`gpu_peak_gib`；显存峰值是 PyTorch 分配器的峰值，另按第 10.3 节用 nvidia-smi 采样）。冒烟只跑了部分题，`premise` 为 `not_evaluated`。冒烟时 0b 若因题太少触发停止检查，照实报告。

#### (g) 入口脚本与资源

- 入口脚本 `scripts/bka_probe.py`，五个子命令：`ids`（CPU）、`0a`（GPU）、`0b`（CPU）、`0c`（GPU）、`0d`（CPU），说明见脚本文首。执行 agent 不要自行修改或另写。单元测试 `tests/test_bka_probe.py` 在 CPU 上用假模型与假检索覆盖本脚本；全套单元测试当前 318 项。
- 参数错误、缺失输入（环境变量、题集、清单与其构造、示例文件、上游阶段的结果）时，脚本在加载模型之前以退出码 2 报错。0a 运行前（含 `--dry-run`）逐题读一遍金标支撑标题（(d) 0b 第 6 条），有题读不到即报错（读完整个清单再报，写明读不到的题数、前 5 个题号与第一题缺的字段），不必等 0a 占卡之后才在 0b 发现。`--dry-run` 不加载模型、不检索、不写文件，只检查并打印摘要，正式运行前每一步都可以先 dry-run。0a、0c 检查示例文件每条示例恰好一个答案标记（MuSiQue 若仍是旧示例，即 16 个标记，报错，先做第 9.2 节 (a) 第 3 条）。0c 要求 `STEPRAG_MODEL_DIR` 的目录名与该骨干 0a 记录的 `model` 相同。已有的结果文件不覆盖（续跑加 `--resume`）。
- 顺序：`ids` →（每个数据集、每个骨干）0a →（每个数据集，两个骨干的 0a 都完成后）0b →（每个数据集、每个骨干）0c → 0d。完整运行的命令：

```bash
mkdir -p runs/bka
python scripts/bka_probe.py ids
# 0a、0c：每个（数据集, 骨干）可用 --shard k/n 切给 n 个进程（第 k 片取清单中下标 mod n = k − 1 的题）；
# 每个骨干把 STEPRAG_MODEL_DIR 设为该骨干的模型目录；<骨干> 为 Llama-3.1-8B-Instruct 或 Qwen3-8B
CUDA_VISIBLE_DEVICES=<卡号> python scripts/bka_probe.py 0a --dataset <数据集> --backbone <骨干> --shard <k>/<n> --stop-file runs/STOP > runs/bka/0a.<数据集>.<骨干>.s<k>of<n>.stdout.json 2> runs/bka/0a.<数据集>.<骨干>.s<k>of<n>.stderr.log
python scripts/bka_probe.py 0b --dataset <数据集> > runs/bka/0b.<数据集>.stdout.json     # 退出码 3：停止检查不通过，停止并报告
CUDA_VISIBLE_DEVICES=<卡号> python scripts/bka_probe.py 0c --dataset <数据集> --backbone <骨干> --shard <k>/<n> --stop-file runs/STOP > runs/bka/0c.<数据集>.<骨干>.s<k>of<n>.stdout.json 2> runs/bka/0c.<数据集>.<骨干>.s<k>of<n>.stderr.log
python scripts/bka_probe.py 0d > runs/bka/0d.stdout.json                               # 同时写 runs/bka/0d.summary.json
```

- 四卡；0a、0c 的每卡进程数按第 8.2 节（先 3 个）。0c 每题要开 2N + 1 条分支（N 为池中段数，约 21），约为 StepRead 的两倍；显存超标时先把每卡降为 2 个进程，再加 `--pair-chunk 8`（每个会话至多 8 对，另加闭卷分支），最后再调小 `--score-chunk`。按（数据集 × 骨干）把题切片分给各进程，不要留卡空闲。
- 预算（推算，未实测）：0a 约 1,800 × 1.3 GPU 秒 ≈ 0.7 GPUh；0c 的交叉打分逐行进行（每题每个位置约 2N 次单行前向），约 1,800 × 2 个位置 × 1.5–2 GPU 秒 ≈ 1.5–2 GPUh；合计约 2.2–2.7 GPUh，从严 4 GPUh，四卡墙钟约 1 小时以内。

#### (h) 判据（预先写死，不得事后修改）

按（数据集, 骨干）共 6 格，每格用主统计量 W 判定：

| 编号 | 条件 | 不满足时 |
|---|---|---|
| 有效 | 金标段落 ≥ 50，且无关段落 ≥ 200 | 该格记为数据不足，按不通过处理 |
| S1 | AUROC(W) ≥ 0.70 | 不通过 |
| S2 | AUROC(W) − max(AUROC(a), AUROC(−r)) ≥ 0.03 | 不通过 |
| S3 | P(W > 0 \| 无关段落) ≤ 0.65 | 不通过 |

- 一格通过 = 有效，且 S1、S2、S3 都满足。
- **前提成立 = 两个骨干各自在至少 2 个数据集上通过**；否则前提不成立，第 0 步的结论即为终点，不进入后续步骤。
- 只报告、不参与判定：P(W > 0 | 无关段落) 预期在 [0.40, 0.60]，低于 0.40 时在回传中注明（说明换名本身改变了模型行为；`notes.p_pos_unrelated_below_0_40`）；易混淆段落的 P(W > 0)（预期高于 0.6）；knockoff+ 准入段中非金标的比例（预期 ≤ 0.30）；两个探针位置各自的 AUROC；AUROC(W) 是否达到探索报告第 5.1 节 P1 的预测值 0.75（`notes.p1_auroc_W_ge_0_75`）。
- 脚本比较门槛时只留 1e-9 的浮点容差（只消除浮点误差，例如 0.71 − 0.68 算作 0.03），门槛本身不变。

### 10.3 回传

- 第 −1 步：`recompute_musique.round1.json`，并把 `verdict.statements` 的两句原样写进回传正文。
- 第 9.2 节重跑：`summary.musique_r2.json`（第 9.3 节的要求不变）。
- 第 0 步：0d 的汇总 JSON（含每格的 S1–S3 与 `premise`）与冒烟的检查结果。逐段记录留在执行环境，需要时再回传（只要数值字段，不含段落正文）。
- 每个运行的标准错误日志末 50 行（`tail -n 50 <日志文件>`）。
- 环境版本：Python、torch、transformers、pyserini；GPU 型号。
- 显存峰值：运行期间用 `nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 10 > gpu_mem.<步骤>.csv` 采样，回传每张卡的最大值与实际的每卡进程数。
- 每一步写明：通过 / 不通过、耗时、遇到的问题。不回传模型权重、题集原文或检索语料。

## 11. K1 第 0 阶段：T0 与 J1 税探针（W1-1215-03；判据运行前写死，执行 agent 照此执行）

本节检验一个新候选方法 K1（链保持的上下文重采样与出处计票）的前提，只推理、不训练。GMST、出处闸门、StepRead 与 D-1 的结论在这里只作负结果参照，不作前提。顺序：11.1 环境检查 → 11.2 题号清单 → 11.3 T0（CPU，几分钟）→ 11.4 J1（prep 用 CPU；冒烟单卡；正式运行四卡）→ 11.7 回传。本节的判据与规则写死在代码里（`k1probe/`、`scripts/k1_t0.py`、`scripts/tax_probe.py`），不得事后修改；第 0 阶段只完整运行一次，结果文件已存在时脚本拒绝覆盖。

### 11.1 环境检查、数据与模型清单

- 环境变量：第 1 节的 `STEPRAG_DATA_DIR`、`STEPRAG_MODEL_DIR`（每次指向一个骨干的目录）、`STEPRAG_INDEX_URL`，第 4 节的 `STEPRAG_BM25_INDEX`（shim 用），以及本节新用到的 `STEPRAG_CORPUS_DIR`（wiki-18 的 JsonCollection 目录，与第 4 节建索引的输入相同，共 21,015,324 段）。
- 数据（新增的只有 train 划分）：
  - `$STEPRAG_DATA_DIR/<数据集>/train.jsonl`：FlashRAG 的 train 划分（字段 `id`、`question`、`golden_answers`、`metadata`），三个数据集都要。**没有时 `ids` 以退出码 2 停下，回报 A，不要自己找替代文件。**
  - `$STEPRAG_DATA_DIR/<数据集>/questions.jsonl`（dev，确认集用）、`qids/<数据集>_probe300.json`（第 10.2 节的清单，核对用）、`qids/musique_eval50.json`、`qids/musique_eval150.json`、`demos/<数据集>.json`（第 2 节）。
  - `runs/bka/0a.*.jsonl`（第 10.2 节 0a 的 12 个分片文件）：T0 要读，**不得删除或改动**。
- 模型：Llama-3.1-8B-Instruct、Qwen3-8B（与第 10.2 节相同的目录）。
- FAISS、E5、vLLM：已装，**本节不用**。原因：J1 的九个臂必须用同一个生成后端，而且其停止与收尾规则要能在 CPU 单测里与冻结的 `generate_plain` 逐行对上（`tests/test_k1_batchgen.py`）；vLLM 的采样与停止实现不同，离线无法同样核对。E5 与 FAISS 留给之后的稠密检索条件（N2），第 0 阶段不建索引。只在回传里记一下版本：`python -c "import faiss, vllm; print(faiss.__version__, vllm.__version__)"`。
- 检查命令（任何一步失败即停）：

```bash
python scripts/check_env.py
python -m unittest discover -s tests -p "test_*.py"     # 预期：全部通过（当前 318 项）
```

- J1 正式运行前，暂停保活训练，或确认每卡空闲显存 ≥ 70 GiB（每卡 2 个进程）。

### 11.2 题号清单（`tax_probe.py ids`，CPU）

规则（`k1probe/data.py`）：记 hkey(盐, 数据集, 题号) = SHA-256("盐\t数据集\t题号") 作整数。

| 清单 | 来源 | 规则 |
|---|---|---|
| `k1probe300` | train | 合格题按 hkey("W1-1215-03-train") 升序取前 300。合格 = 冻结路由不判为布尔题、有金标答案、MuSiQue 的 `answerable` 不为假、金标段落 2–4 段且都读得到正文 |
| `k1tune100` | train | 其余有答案的题（含路由题），同一顺序取前 100（第 1 阶段调参用） |
| `k1screen500` | train | 再往后取 500（第 1 阶段筛选用） |
| `k1confirm` | dev | 2Wiki、HotpotQA：扣除前 1,000 题、第 10.2 节的 probe300（与 eval50 / eval150 / eval1000 清单，若有）后，按 hkey("W1-1215-03-confirm") 升序取前 1,000；MuSiQue：扣除 eval1000、eval50、eval150 与 probe300 后剩下的全部，必须正好 1,002 题 |

金标段落：2Wiki、HotpotQA 取 `metadata.supporting_facts` 的标题，在 `metadata.context` 里找同名段落（列式对象，或 [标题, 句子] 列表，句子以空格连接）；MuSiQue 取 `metadata.question_decomposition[*].support_paragraph` 中 `is_supporting` 为真的段落（`paragraph_text`；没有时到 `metadata.paragraphs` 按 `idx` 找）。字段结构读不到的题超过 1% 时报错并列出字段名，不猜。

```bash
python scripts/tax_probe.py ids --dry-run     # 只核对与打印
python scripts/tax_probe.py ids               # 写出前三份清单；k1confirm 只算哈希，不写文件
```

- 预期：标准输出列出每个数据集四份清单的题数与 SHA-256，`k1confirm` 的 `action` 为 `not_written_stage2_only`。**A 把 12 个 SHA-256 记入 DECISION_LOG**；确认集到第 2 阶段才用 `--write-confirm` 写出，写出的文件哈希必须与记录相同。
- 停止条件（退出码 2）：train 缺失；四份清单之间有重叠，或 train 清单的题号出现在 dev 里；清单已存在且与规则不符（不覆盖）；MuSiQue 确认集不是 1,002 题；第 10.2 节的 probe300 与其构造不符。

### 11.3 T0（零 GPU：`scripts/k1_t0.py`）

**(a) 输入**：`runs/bka/0a.*.jsonl`（1,800 个（题, 骨干），池 = P0 ∪ 草稿查询 BM25 前 20），dev 题集的金标答案与金标支撑标题（与 bka_probe 同一读法），第 10.2 节的 probe300 清单（逐题核对构造）。

**(b) 链规则**（`k1probe/chains.py`，T0 与 J1 的 K1 臂共用）：
1. 页面：段落第一行按第 10.2 节 (d) 0b 第 1 条取标题，同一标题的段合成一页，页面名次取各段最小值；实体 = 标题去结尾括号。实体规范化后不足 2 字符、是虚词、或不含字母（如年份页）的页不能做锚点或连边终点。
2. 锚点：问题中与某页实体规范化后逐词相同的连续词串，串中至少一个词在原问题中首字母大写且不是问题第一个词；被更长锚点盖住的出现不算。起始页 = 同名页 ∪ 正文提及该实体原样串的页。
3. 连边 u → v：v 的实体原样串（区分大小写、整词）出现在 u 的正文里，且两页实体不同。另有同名页时精确度 0.5，除非 v 的完整标题（含括号）原样出现，则为 1。
4. 链：从起始页出发的简单路径，至多 H 页（2Wiki、HotpotQA 为 2，MuSiQue 为 4），只留极大路径；两个以上锚点时另有并联链（每对锚点各取 2 页以内先验最高的 4 条，两两并起来）。按页集合去重。
5. 先验 π(c) = [Π 1/(60 + 名次)]^(1/页数) × Π 链接精确度；按 π 降序取前 M = 12 条。
6. 一次枚举超过 200,000 条路径时该题记为 overflow：T0 按“无链”计（保守），J1 的 K1 臂退回 ②。

**(c) 每个（题, 骨干）的量**：`answer_kind`（yesno / entity / in_question）；`avail`（成链可得：entity 题，文法内有一条链的某页含规范化金标答案，整词；in_question 与 yesno 题，有一条链含全部金标标题的页面）；`chain_ok`（有一条链含全部金标页，entity 题还要含答案；只报告）；`*_topM`（只看前 12 条链；只报告）；`exact_joinable`（T0-K2：全部金标页在池中，且能从与锚点同名的金标页只经精确度 1 的边走遍金标页）；`draft_wrong`（0a 草稿 strict_line EM = 0；包含式另报）。U = P(draft_wrong ∧ avail)，分母为全部（题, 骨干），路由题计入分母、不计入分子。

**(d) 判据（合并口径，只在完整运行时给出）**：

| 编号 | 条件 | 不满足时 |
|---|---|---|
| T0-K1 | U ≥ 8.0 个百分点，且 P(avail \| 非路由 ∧ 池中至少一个金标页) ≥ 0.50 | K1 出局 |
| T0-K2 | P(exact_joinable \| 非路由) ≥ 0.30 | K2 关闭（不做 J1b） |

只报告：U 的包含式、chain_ok 与前 12 条链的版本、P(chain_ok \| 全部金标页在池)、锚点发现率、按题型（2Wiki、HotpotQA 的 `metadata.type`，MuSiQue 的跳数）分列的 avail 与 exact_joinable、overflow 题数。

**(e) 命令与输出**：

```bash
python scripts/k1_t0.py --dry-run          # 照常计算并打印，不写文件
python scripts/k1_t0.py                    # 默认读 runs/bka，写 runs/k1t0
```

`runs/k1t0/t0.summary.json`（纯 ASCII，含 `verdict.T0_K1`、`verdict.T0_K2`）与 `t0.<数据集>.<骨干>.numeric.jsonl`（每题一行，只有题号、题型与数值标记）。0a 不全时退出码 2（看部分结果加 `--allow-incomplete`，判定记 `not_evaluated`）。

### 11.4 J1 税探针（`scripts/tax_probe.py`）

**(a) 题**：每个数据集 `k1probe300`（train），两个骨干，共 1,800 个（题, 骨干）。

**(b) 上下文**（prep，三个数据集一次做完）：
- ① c1：只有金标段（格式 `"标题"\n正文`，按支撑顺序）。
- ② c2：金标 + 17 段难负例。难负例 = 问题的 BM25 前 100 中按名次依次过滤：去掉标题与金标同名的、正文与金标相同的、含金标答案别名的（entity 题）、正文重复的，取前 17。金标的位置按题级种子随机（各段相对顺序不变），负例按 BM25 名次填入其余位置。
- ③ c3：金标 + 17 段随机段（金标位置与 ② 相同）。随机段 = 按数据集种子从 wiki-18 的 21,015,324 段中无放回抽，每题 40 段，同样过滤后取前 17。扫描语料时核对总段数，不符即停。
- ④ c4：同 ② 的段落，但金标置前。
- 负例不足 17 段的题跳过；任一数据集跳过超过 5% 时 prep 以退出码 3 结束，run 拒绝运行。

**(c) 名次**：在 ② 的段落之间用局部 BM25（k1 1.2、b 0.75，查询 = 问题）算名次，供 rbm25 臂、K1 的先验与各计票权重使用。

**(d) 九个臂**（同一提示 `context_pieces`、同一示例、同一生成规则）：c1、c2、c3、c4；rbm25（② 按局部名次重排后拼接）；k1（在 ② 上按 11.3 (b) 建链，每条链单读，m = 链数 ≤ 12）；rs（随机子集：与 k1 每条链段数相同，种子固定）；iso（② 的每段单读，REPLUG 式）；sc（② 全文以温度 0.7 读 m 次，每行一个种子，同调用数自洽）。每个（题, 骨干）约 5 + 3m + 20 次读取。本轮不跑逐页抽取臂（K2-mini），它延后为条件触发的 J1b（11.6）。

**(e) 生成**：`k1probe/batchgen.py` 成批生成，每行的停止与收尾规则与 `generate_plain` 相同（192 token、EOS、停止串、无答案标记时接 " So the answer is" 再写至多 20 token）；CPU 单测核对逐行一致。GPU 上成批与单行解码只有浮点误差；所有臂用同一后端，彼此可比。

**(f) 计票**（k1、rs、iso、sc 共用）：每行答案 = strict_line 抽取后规范化；有效票 = 非空，且答案作为整词序列出现在该行上下文里（yes / no 要求该行上下文覆盖至少 2 个锚点）。权重：k1 用 π，rs 用所选段名次的几何平均先验，iso 用 1/(60 + 名次)，sc 等权。唯一最高票胜出（τ_vote = 0、δ = 0）；并列或没有有效票时退回 ② 的读取结果。τ_vote ∈ {0.25, 0.5, 0.75} 只报告。

**(g) 统计与判据**（`k1probe/stats.py`；合并口径，主口径 strict_line EM，副口径 strict_line 包含式）：τ = acc(①) − acc(②)；ρ(X) = (acc(X) − acc(②)) / τ；随机税占比 = (acc(①) − acc(③)) / τ。ρ(K1) 的 95% 区间：按数据集分层、两个骨干按题配对的自助法，B = 2000，种子固定，取 2.5% 分位为下界（重抽 τ ≤ 0 时记 −∞）。

| 编号 | 条件 | 不满足时 |
|---|---|---|
| T1-1 问题存在 | τ ≥ 5.0 个百分点，且包含式 τ > 0 | H1 不成立 |
| T1-2 不是位置 | ρ(④) < 0.70（两种口径都要） | H1 不成立 |
| T1-3 不是长度 | 随机税占比 < 0.70（两种口径都要） | H1 不成立 |
| T1-4 K1 收回 | ρ(K1) ≥ 0.50，下界 ≥ 0.30，包含式 ρ(K1) > 0 | K1 出局 |
| T1-5 结构起作用 | ρ(K1) − ρ(X) ≥ 0.20（包含式 > 0），X 分别为 rs、sc、rbm25 | K1 出局 |

实现检查（不通过即停，判定记 `implementation_check_failed`）：τ 在 strict_line EM、包含式、strict EM、legacy EM 四种口径下不得一正一负；run 的每题读取必须与 prep 的计划逐行相同；探针题与调参、筛选、确认集不得重叠。只报告：acc(①)（读取上限）、ρ(iso)、各计票臂的退回率、锚点发现率、选中链含全部金标段的比例、平均链数、答案标记出现 ≥ 2 次的行的比例（超过 5% 时注明）、按数据集与骨干分列的结果。只在完整运行（三个数据集、两个骨干、全部题、未用 `--first`）时给出判定，否则为 `not_evaluated`。

**(h) 命令**：

```bash
# 1. 准备（CPU；要 shim 在跑；BM25 约 900 次查询，语料扫描一遍，预计十余分钟）
python scripts/tax_probe.py prep --dry-run
python scripts/tax_probe.py prep                                   # 写 runs/j1/prep.<数据集>.jsonl 与 .summary.json

# 2. 冒烟（单卡，Qwen3-8B，每个数据集 5 题，独立目录）
python scripts/tax_probe.py prep --first 5 --out-dir runs/j1smoke
for ds in 2wikimultihopqa hotpotqa musique; do
  CUDA_VISIBLE_DEVICES=0 STEPRAG_MODEL_DIR="$M_QWEN" python scripts/tax_probe.py run --dataset $ds --backbone Qwen3-8B \
    --first 5 --out-dir runs/j1smoke > runs/j1smoke/run.$ds.out.json 2> runs/j1smoke/run.$ds.stderr.log
done
python scripts/tax_probe.py stats --first 5 --backbones Qwen3-8B --out-dir runs/j1smoke

# 3. 正式运行（四卡、每卡 2 个进程共 8 个槽位；6 格 × 4 片 = 24 个作业，每个槽位依次做 3 个）
M_LLAMA=<Llama-3.1-8B-Instruct 的目录>; M_QWEN=<Qwen3-8B 的目录>
JOBS=(); for ds in 2wikimultihopqa hotpotqa musique; do for bb in Llama-3.1-8B-Instruct Qwen3-8B; do
  for k in 1 2 3 4; do JOBS+=("$ds $bb $k"); done; done; done
for s in 0 1 2 3 4 5 6 7; do (
  for j in $(seq $s 8 23); do
    set -- ${JOBS[$j]}; if [ "$2" = Qwen3-8B ]; then md="$M_QWEN"; else md="$M_LLAMA"; fi
    CUDA_VISIBLE_DEVICES=$((s / 2)) STEPRAG_MODEL_DIR="$md" python scripts/tax_probe.py run --dataset $1 --backbone $2 \
      --shard $3/4 --stop-file runs/STOP > runs/j1/run.$1.$2.s$3of4.out.json 2> runs/j1/run.$1.$2.s$3of4.stderr.log || break
  done ) &
done; wait

# 4. 统计与判定（CPU）
python scripts/tax_probe.py stats                                  # 写 runs/j1/j1.summary.json 与 j1.<数据集>.<骨干>.numeric.jsonl
```

- 冒烟通过 = 所有命令退出码 0，三个数据集的 prep 摘要 `n_with_chain` > 0。由冒烟估算：每题秒数（run 记录的 `seconds` 平均）× 1,800 ÷ 3,600 （只报告，不设停止线；批准的总预算约 20 GPUh 仅作参考）。单进程显存峰值（`gpu_peak_gib`）超过 35 GiB 时，正式运行加 `--row-chunk 16`（只影响分批，不影响规则）；仍超就降为每卡 1 个进程。
- 中断后续跑：同一命令加 `--resume`（跳过本片已写的题）。出错的进程写 `*.failed.json` 并停下（退出码 1），该槽位后面的作业不再启动，其余槽位继续；先回报，不要改代码重跑。
- 预算（推算，未实测）：每（题, 骨干）约 60 行读取，成批 24 行，约 15–25 GPU 秒；合计约 8–14 GPUh，四卡 8 进程墙钟约 2–4 小时。

### 11.5 相对决策报告草图的改动登记（运行前写定）

1. K2-mini 不在本轮跑，改为条件触发的 J1b（11.6），以免在 H1 未定时多花卡时。
2. 随机税占比从“只报告”改为 H1 的否决条件（T1-3）：决策报告 §1.4、§3.1 写“随机负例造成的税不小于难负例的 70% 则 H1 不成立”，§6 却列为只报告，两处矛盾；按 H1 的定义（税主要来自语义干扰而非长度）取更严的一处。
3. 链先验由乘积改为几何平均：乘积形式下单页链总排在两页链前面，M = 12 时多跳链读不到。
4. “链尾含金标答案”的落实：对 entity 题取“链中某页含答案”（文法包含全部前缀路径时两者等价）；in_question 与 yesno 题这一条恒真或恒假，改用“有链含全部金标页”。
5. 锚点要求专名大写、同名页之间不连边、不含字母的实体不连边，用来去掉虚连接。
6. 有效票要求答案是链文本中的整词序列（草图为子串，更严）；τ_vote = δ = 0。
7. 确认集由执行环境按规则算出、第 2 阶段才写文件，A 现在记哈希（草图为“由 A 生成”）。
8. T0 与 J1 的规则都不随结果调整；不得为通过而放宽任何一条。

### 11.6 结论分支与停止规则

- 先跑 T0。T0-K1 不通过且 T0-K2 为 `closed`：K1、K2 都已出局，**不跑 J1**，回传 T0，由 A 与用户决定转 N2（稠密检索）或 N1（失分复诊）。其余情况跑 J1。
- J1 判定 `h1_fail`：K1、K2 同时出局，停止在本设定（BM25、8B 读取器、这三个数据集）下找推理期方法。
- `k1_fail`：K1 出局；T0-K2 为 `j1b_eligible` 时，K2 需另开任务做 J1b（在同一批上下文上加逐页抽取臂，判据与 T1-4、T1-5 相同），否则 K2 关闭。
- `k1_pass` 且 T0-K1 通过：K1 可进入第 1 阶段（需新任务与用户批准；调参、筛选用 `k1tune100`、`k1screen500`）。`k1_pass` 但 T0-K1 不通过：K1 仍出局（空间不够）。
- `implementation_check_failed` 或 `not_evaluated`：停下回报，不改规则重跑。
- 任何时候出现 `runs/STOP`、退出码 1 或 3：停下回报。

### 11.7 回传

- `ids` 的标准输出（12 个 SHA-256 与题数）；`t0.summary.json` 与 6 个 `t0.*.numeric.jsonl`。
- 冒烟与正式运行的 `prep.<数据集>.summary.json`、`j1.summary.json`、6 个 `j1.*.numeric.jsonl`、每个 run 的 `*.out.json` 与标准错误日志末 50 行。
- `nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 10 > gpu_mem.j1.csv` 的每卡最大值、实际每卡进程数与墙钟；faiss、vllm 的版本号。
- **不回传** `prep.*.jsonl` 与 `run.*.jsonl`（含段落正文与生成文字），也不回传题集原文、语料或模型权重。

## 12. N2：BM25 换成 E5 稠密检索（D0、D1、D2；W1-1216-02；判据运行前写死，执行 agent 照此执行）

### 12.0 与前面各节的关系、顺序与授权

- 本节检验 N2：语料（wiki-18）与读取器（8B，冻结的提示与贪心解码）都不变，只把检索器从 BM25 换成 E5，看能不能打开新的可择页空间。只推理，不训练。第 11.1 节说“E5 与 FAISS 留给 N2”，本节就是 N2；第 11.6 节里的 N1（失分复诊）即本节的 D0。
- 沿用：第 4 节的语料与标题规则；第 10.2 节的 probe300 清单与 0a 记录（`runs/bka/0a.*.jsonl`，**不得删除或改动**）；第 11.3 节 T0 的输出（`runs/k1t0/`）。
- 顺序：12.1 环境与数据 → 12.2 D0（CPU）→ 12.3 E5 索引与检索服务（四卡）→ 12.4 D1（CPU，要两个检索服务）→ 12.5 D2（四卡）→ 12.7 回传。上一步不通过就停在那里（12.6）。
- **授权**：12.1 与 12.2 只用 CPU，现在就可以运行。12.3、12.4、12.5 的代码已就绪（`--dry-run` 现在就能用来核对输入），但**正式运行要等 A 下令、四卡可用时才启动**。
- 代码里另有门控（不带 `--dry-run` 时生效，`--first` 冒烟也一样）：`e5_dense.py build` 要求 `runs/n2/d0.summary.json` 判定 D0 通过；`e5_dense.py serve` 要求 verify 通过；`n2_probe.py cover` 要求 D0 通过；`n2_probe.py run` 要求 `runs/n2/d1.summary.json` 判定 D1 通过。不通过时以退出码 2 停下。
- 本节的判据与规则写死在代码里（`n2probe/`、`scripts/n2_probe.py`、`scripts/e5_dense.py`），不得事后修改。每一步只完整运行一次；结果文件已存在时脚本拒绝覆盖（退出码 2），不得看了结果再改判据、题集或规则后重跑。
- 退出码（各脚本相同）：0 正常（判定为 fail 也是 0；遇到停止文件后停下也是 0）；1 运行中出错（已写的结果保留，报错写入 `*.failed.json`）；2 参数或输入有误（在加载模型之前退出，标准输出为 `{"status": "error", ...}`）；3 实现检查或核对不通过（汇总照写，判定记 `implementation_check_failed`；不算否定，停下回报）。
- 汇总都是纯 ASCII 的 JSON，同时打印到标准输出；`*.numeric.jsonl` 每个题次一行，只有题号、类别与数值，不含正文、标题或答案。每一步的汇总都记下 probe300 三份清单的 SHA-256（`probe300_sha256`；A 记入 DECISION_LOG）。

### 12.1 环境、数据与模型

- 环境变量：沿用 `STEPRAG_DATA_DIR`、`STEPRAG_MODEL_DIR`（每次指向一个骨干的目录）、`STEPRAG_INDEX_URL`（第 4 节的 BM25 接口，取第 10.2 节 0a 所用的值）、`STEPRAG_CORPUS_DIR`（wiki-18 的 JsonCollection 目录，21,015,324 段）、`STEPRAG_BM25_INDEX`（shim 用）。本节新增：
  - `STEPRAG_E5_DIR`：e5-base-v2 的模型目录（直接含 `config.json`、分词器与权重）。**型号固定为 e5-base-v2**（与厂内 Search-R1 检索服务一致）；目录名不含 `e5-base-v2` 时脚本以退出码 2 停下，回报 A，**不要自行换型号**。模型若在 HuggingFace 缓存的 `snapshots/<哈希>` 目录里，建一个名为 `e5-base-v2` 的符号链接指向该目录，再把 `STEPRAG_E5_DIR` 设为这个链接。
  - `STEPRAG_E5_INDEX`：E5 向量目录。放在**本地盘**，空闲至少 40 GB（向量 21,015,324 × 768 × 2 字节 ≈ 32.3 GB，另有位置表与段号表约 0.4 GB）。
  - `STEPRAG_E5_URL`：E5 检索服务的索引地址（12.3 (e) 启动后设置），形式与 `STEPRAG_INDEX_URL` 相同。
- 数据：`$STEPRAG_DATA_DIR/<数据集>/questions.jsonl`（dev）、`qids/<数据集>_probe300.json`（第 10.2 节）、`qids/musique_eval50.json`、`qids/musique_eval150.json`、`demos/<数据集>.json`；`runs/bka/0a.*.jsonl`；`runs/k1t0/t0.summary.json` 与 6 个 `t0.*.numeric.jsonl`（D0 逐格对数用）。
- 题集写死：D0、D1、D2 都用第 10.2 节 (b) 的 probe300（dev），三个数据集各 300 题、两个骨干，共 1,800 个题次，其中非路由 1,678 个，与 0a、T0 逐题相同；不新划分。k1probe300、k1tune100、k1screen500、k1confirm 本节都不用（k1confirm 确认之前不得用于任何运行）。
- train 不复制，只做一件事（CPU，几分钟）：对三份 train.jsonl 各跑一次 SHA-256、字节数、行数（下面的命令从标准输入读，会跟随符号链接，输出里没有路径）。回传数据集名与三个数值，**不回传路径**；A 记入 DECISION_LOG。

```bash
for ds in 2wikimultihopqa hotpotqa musique; do
  f="$STEPRAG_DATA_DIR/$ds/train.jsonl"
  echo "$ds $(sha256sum < "$f" | cut -d' ' -f1) $(wc -c < "$f") $(wc -l < "$f")"
done
```

- 检查命令（任何一步失败即停）：

```bash
python scripts/check_env.py
python -m unittest discover -s tests -p "test_*.py"     # 预期：全部通过（当前 318 项；没有 torch 时跳过 2 项，没有 faiss 时跳过 1 项）
```

- 模型：读取器 Llama-3.1-8B-Instruct、Qwen3-8B（与第 10.2 节相同的目录；D2 要求目录名与 0a 记录的 `model` 相同）；E5 只用 e5-base-v2。
- FAISS：**不用 FAISS 进程**。faiss 装在 retriever 环境里，steprag 环境没有；本节用 torch 在四卡上分片做精确内积（12.3），并在 12.3 (b) 用 faiss 的 IndexFlatIP 做一次小规模对照。

### 12.2 D0：零 GPU 的失分复诊（`n2_probe.py diag`，CPU）

**(a) 输入**：0a 的 12 个分片（每个题次有问题、草稿、草稿查询、P0 与池 C = P0 ∪ BM25(草稿查询) 前 20 的段号与正文、草稿的 GPU 秒数）；dev 题集的金标答案与金标支撑标题（与 bka_probe、T0 同一读法）；probe300 清单（逐题核对构造）；`$STEPRAG_CORPUS_DIR`（扫描一遍，只取每段第一行的标题）；T0 的汇总。

**(b) 规则**（`n2probe/cover.py`）：
1. 金标页：段落第一行按第 10.2 节 (d) 0b 第 1 条取标题，规范化后与某个金标支撑标题（同样规范化，去重）相同；同一标题的各段算同一页。与 T0 同一判定。
2. 金标页在不在语料里：语料中有没有第一行标题规范化后与它相同的段。
3. 有钥：金标页的实体（标题去掉结尾的括号部分；不足 2 个字符时视为无钥）规范化后，作为整词序列出现在规范化后的问题里（问题有钥），或不在问题里、只出现在 0a 的草稿查询里（草稿有钥）。
4. 草稿对错：0a 草稿的 strict_line EM；包含式另报。

**(c) 类别**（只分草稿答错的非路由题次，按顺序取第一个符合的）：

| 类别 | 条件 |
|---|---|
| L0 语料缺页 | 至少一个金标页不在语料里 |
| L2 在场读错 | 金标页全在 P0 |
| L1_pool 已在池 | 金标页全在语料，不全在 P0，但全在池 |
| L1_key 池外有钥 | 金标页不全在池，池外的金标页都有钥 |
| L1_nokey 池外无钥 | 池外至少有一个金标页无钥 |

另记：routed（路由题）、correct（草稿答对）、no_gold（草稿答错但没有金标标题）。

**(d) 判据（写死）**：M = (L1_key + L1_nokey 的题次数) ÷ 全部题次（路由题计入分母，与 T0 的 U 同一口径）。**M ≥ 10.0 个百分点：D0 通过**（含 10.0），可以建 E5 索引、进入 D1；否则 N2 被否定（12.6）。只在完整运行（三个数据集、两个骨干、每格 300 题、未用 `--first`）时给出判定，否则记 `not_evaluated`。

**(e) 实现检查**（不通过即以退出码 3 停下，不算否定）：
- 语料总段数必须是 21,015,324（`corpus.n_lines`）。
- 池中的金标页必须都在语料里（`n_pool_gold_not_in_corpus` = 0；金标页判定与语料扫描同一规则的自检）。
- 与 T0 逐格对数：非路由题次、池中至少一个金标页、金标页全在池、草稿答错这四个计数，每格都要与 `t0.summary.json` 完全相同（`t0_crosscheck.status` = `match`）。T0 的汇总不在时记 `absent`，照常判定，回传时注明；T0 有 overflow 题次或用了不同的 `--first` 时记 `not_comparable`（照常判定，注明）。逐题对数（T0 的 numeric 文件在时）只报告。
- 0a 必须齐全、probe300 清单必须与构造一致：不满足时以退出码 2 停下。

**(f) 只报告**：各类别占草稿答错题次的比例（按数据集、骨干分列）；金标标题在语料中的比例（按标题、按题各一次，`corpus_share_only_report`）；有钥的分布（问题有钥、只有草稿有钥）；实体题的答案在 P0、池中的比例；0a 草稿的 GPU 秒（按骨干的均值与中位数，用来校准 D2 的卡时）。

**(g) 命令**：

```bash
python scripts/n2_probe.py diag --dry-run      # 只核对输入并打印摘要：不扫语料、不写文件
python scripts/n2_probe.py diag > runs/n2.d0.out.json 2> runs/n2.d0.stderr.log   # 默认读 runs/bka 与 runs/k1t0，写 runs/n2
```

- 输出：`runs/n2/d0.summary.json`（`verdict.D0` 为 `pass` / `fail`，`verdict.M_pp` 为 M），6 个 `runs/n2/d0.<数据集>.<骨干>.numeric.jsonl`。只用 CPU，语料扫描约 5–10 分钟。
- 预期：退出码 0；`implementation_checks` 三项都是 `true`；`corpus.n_lines` = 21015324；`merged` 里 `n` = 1800、`n_routed` = 122、`n_nonrouted` = 1678、`n_pool_gold` = 1097、`n_all_gold` = 460（与 #14 的 T0 读数相同）。
- 停止条件：退出码 2（输入有误、0a 不全、清单被改、结果已存在）或 3（实现检查不通过）：停下回报，不改代码重跑。

### 12.3 E5 索引与检索服务（`scripts/e5_dense.py`；建索引与核对用四卡，A 下令后）

**(a) 配方（写死，`n2probe/dense.py` 的 `RECIPE`）**：模型 e5-base-v2；段落输入 `passage: ` + contents（含第一行标题）；查询输入 `query: ` + 查询；最长 512 个 token，超长截断；最后一层隐状态按注意力掩码取均值，再做 L2 归一化；fp16 计算并存储。检索为精确内积：每张卡存四分之一的行（按语料扫描顺序的连续行区间，每卡约 8.1 GB），每块（2^18 行）转 fp32 与查询相乘，取前 k + 16 个候选，再按（内积降序, 行号升序）合并。返回的段号就是语料的 `id` 字段，与 BM25 索引相同，并带正文。

**(b) 自检（CPU，现在就可以跑）**：

```bash
python scripts/e5_dense.py selftest > runs/n2.e5.selftest.json      # steprag 环境；约 1 分钟；"pass": true 才继续
# 在装有 faiss 的 retriever 环境里（只用标准库与 faiss、numpy；几秒）：
python -m unittest tests.test_n2_dense -v 2>&1 | grep -E "faiss|Ran|OK|FAIL"   # test_faiss_index_flat_ip 应为 ok，不是 skipped
```

- selftest 用随机小索引（含重复向量，多片、多种块大小）把 torch 实现（四卡检索 `TorchIndex`、CPU 单遍参考 `cpu_reference_topk`、fp16 文件读写）与纯 Python 的全量精确检索逐条对照，并核对建索引主循环中途停下再续跑的结果与一次跑完逐字节相同。纯 Python 的全量精确检索即 IndexFlatIP 的语义；faiss 那一项直接与 IndexFlatIP 对照。任一项不通过：停下回报。

**(c) 建索引**（每卡 1 个进程；每卡空闲显存 ≥ 16 GB 即可；推算每卡 15–30 分钟，从严 1 小时）：

```bash
mkdir -p runs/n2
python scripts/e5_dense.py build --shard 1/4 --dry-run          # 核对模型目录名、语料与 D0 门控
for k in 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=$((k - 1)) python scripts/e5_dense.py build --shard $k/4 --stop-file runs/STOP \
    > runs/n2/e5.build.s${k}of4.out.json 2> runs/n2/e5.build.s${k}of4.stderr.log &
done; wait
python scripts/e5_dense.py merge --shards 4 > runs/n2/e5.merge.out.json     # CPU：核对四片连续、配方相同，写元数据
```

- 每片写 `e5.s<k>of4.vec`（fp16 向量）、`.pos`（每行在语料里的位置）、`.ids`（每行的段号），每块写完更新 `.progress.json`，完成后写 `.done.json`（含三个文件的 SHA-256）。中断后续跑：同一命令加 `--resume`（截到进度记录处接着做）。出错写 `e5.s<k>of4.failed.json` 并以退出码 1 停下；语料行数与 21,015,324 不符时以退出码 2 停下。
- merge 写 `e5.meta.json`（格式、配方、模型目录名、行数、语料文件名与字节数、各片与两张表的 SHA-256）、`e5.pos.i64`、`e5.ids.txt`。

**(d) 核对**（四卡；几分钟；不过以退出码 3 停下）：

```bash
python scripts/e5_dense.py verify > runs/n2/e5.verify.out.json 2> runs/n2/e5.verify.stderr.log   # 同时写 $STEPRAG_E5_INDEX/e5.verify.json
```

1. 随机抽 1,000 行重新编码，与存储向量的余弦都 ≥ 0.99，且按位置表读到的段号与段号表相同（`reencode`）；
2. 随机抽 200 行用存储向量自查，第 1 名须是它自己，或与它向量相同、正文相同的重复段，或内积与它自己相差不超过 1e-3 的近重复段（fp16 存储下的“内积相同”；`self_retrieval`）；
3. 随机抽 20 行作查询，四卡分片检索与 CPU 单遍参考的前 100 等价（内积差 ≤ 1e-4，集合差别只在与第 100 名并列的段上；`sharded_vs_cpu_reference`）。

三项都通过（`"pass": true`）才能启动检索服务（serve 启动时核对 `e5.verify.json`，没有通过即以退出码 2 停下）。

**(e) 检索服务**（接口与 `scripts/bm25_shim.py` 相同：`POST /<index>/_search?size=k`，请求体 `{"query": {"multi_match": {"query": ...}}}`，返回 `hits.hits[]._id`、`_score`、`_source.txt`、`_source.title`（为空）；另有 `GET /<index>/_n2meta` 返回元数据）。标准库 HTTP 服务，单线程，只绑本机。向量放在四张卡上（每卡约 8 GB 加约 1 GB 临时），查询在第 0 卡上编码：

```bash
nohup python scripts/e5_dense.py serve --port 9201 > runs/n2/e5.serve.log 2>&1 &
export STEPRAG_E5_URL=http://localhost:9201/wiki18_e5
curl -s --noproxy localhost "$STEPRAG_E5_URL/_n2meta"   # 预期：format 为 n2-e5-flat-v1，model 为 e5-base-v2，n_rows 为 21015324
```

- 启动时核对模型目录名与建索引时相同、语料文件的名字与字节数没变、verify 已通过，不符即以退出码 2 停下。D1、D2 运行前也会取一次元数据核对模型名、配方、行数与 verify（也防止 `STEPRAG_E5_URL` 指到 BM25 接口）。
- 显存不够时可加 `--devices cpu --query-device cpu`，向量留在 CPU（需约 32 GB 内存，D1 会慢到 1–2 小时）；D2 期间不要这样做。D2 做完后停掉服务进程。

### 12.4 D1：检索层检验（`n2_probe.py cover`，CPU；要 BM25 与 E5 两个检索服务）

**(a) 设计**：与 D0 相同的 1,800 个题次。同一份 0a 草稿，只换检索器，所以差别只来自检索器。每种检索器 r ∈ {bm25, e5} 各取：
- 问题检索前 100（k = 3、5、10、20、50、100 的取全率与“至少一个金标页”比例）；
- P0：问题检索前 3；
- C8：P0 ∪ 0a 草稿查询检索前 5，去重，至多 8 段（两遍流程基线的上下文，`baseline_context`）；
- C：P0 ∪ 0a 草稿查询检索前 20，去重，至多 23 段（标准池，`build_pool`，K = 20）。
路由题不检索、不进分母。

**(b) 判据 D1（写死）**：Δ_C = P(C_E5 取全) − P(C_BM25 取全)，分母为非路由题次。**D1 通过 ⇔ Δ_C ≥ +5.0 个百分点，自助法 95% 区间下界 > 0，且至少 2 个数据集的 Δ_C > 0。** 自助法：按题聚类（同一题的两个骨干一起抽），按数据集分层，B = 2,000，种子 20261216，百分位取排序后第 ⌈0.025B⌉ 与 ⌈0.975B⌉ 个值（与第 11.4 节同一写法）。只在完整运行时给出判定。

**(c) 实现检查**（不通过以退出码 3 停下，不算否定）：BM25 重查的 P0 或池与 0a 记录不符的题次 ≤ 1%（`bm25_replay_ok`）；E5 问题检索前 100 里至少一个金标页的比例 ≥ BM25 的一半（`e5_floor_ok`，否则多半是编码出错）。

**(d) 只报告**：三种上下文 × 两种检索器的取全率、至少一个金标页的比例、平均金标页数与上下文长度；两种检索器取并集后的覆盖；实体题的答案出现在上下文中的比例；按 D0 类别分列的 E5 新取全（`e5_gain`）与丢失（`e5_loss`）。

**(e) 命令**：

```bash
export STEPRAG_E5_URL=http://localhost:9201/wiki18_e5     # 12.3 (e) 的服务；STEPRAG_INDEX_URL 沿用 0a 所用的 BM25 接口
python scripts/n2_probe.py cover --dry-run
python scripts/n2_probe.py cover > runs/n2/d1.out.json 2> runs/n2/d1.stderr.log
```

- 输出：`runs/n2/d1.summary.json`（`verdict.D1`、`delta_c_pp`、`bootstrap.delta_c_pp`、`delta_c_pp_by_dataset`、`checks`、`implementation_checks`），6 个 `d1.<数据集>.<骨干>.numeric.jsonl`，6 个 `d1.<数据集>.<骨干>.ids.jsonl`（只有段号，留在执行环境）。约 3,500 次 BM25 查询与同样多的 E5 查询，约 10–60 分钟。
- 预期：退出码 0；`merged.n_nonrouted` = 1678；`merged.counts.bm25_c_all` 应与 D0 的 `merged.n_all_gold`（460）相同（重查与 0a 一致时）。

### 12.5 D2：四卡读取（`n2_probe.py run` 与 `stats`；A 下令后）

**(a) 题次与骨干**：与 D1 相同；骨干 Llama-3.1-8B-Instruct、Qwen3-8B；提示、示例与贪心解码都用冻结的 `context_pieces` 与 `generate_plain`，与 0a 相同。路由题不生成，不进入任何差值。

**(b) 每种检索器 r ∈ {bm25, e5} 的流程**：P0_r → 草稿 d_r = Single(q, P0_r) → d_r 的草稿查询检索前 20 → C8_r、C_r（规则同 12.4 (a)）。

| 臂 | 读什么 |
|---|---|
| Single_r | P0_r（即草稿 d_r） |
| Iter1_r | C8_r（两遍流程基线） |
| Pool_r | 整个 C_r |
| PG_r | C_r 里金标页的各段，按池中顺序；池中至少一个金标页时才跑 |
| RS_r | 从 C_r 无放回随机取与 PG_r 同样多的段，按池中顺序；与 PG_r 同时跑；种子 hkey("W1-1216-01-rs", 数据集, 题号 + "\|" + 骨干 + "\|" + 检索器) mod 2^32（hkey 与第 11.2 节相同） |
| Oracle | 题集自带的金标段落（格式 `"标题"\n正文`，按支撑顺序；与第 11.4 节 ① 同一读法），与检索器无关，每个题次一次；读不到金标段落的题不跑（计数报告） |

**(c) 记号**（主口径 strict_line EM；N 为非路由题次）：
- B_r：Single_r、Iter1_r、Pool_r 中合并 EM 最高的一个，并列时按 Iter1、Pool、Single 的顺序取；在合并样本上选定后，自助法、分数据集、分格与包含式都沿用同一个臂。
- Sel_r = (1/N) Σ 1[C_r 取全] × (EM(PG_r) − EM(B_r))；SelNet_r 同上，把 B_r 换成 RS_r；ΔSel = Sel_E5 − Sel_BM25。

**(d) 判据 D2（写死；全部满足才算 H-N2 成立）**：

| 编号 | 条件 | 不满足时 |
|---|---|---|
| D2-1 证据变了 | Δ_C（E5 − BM25，各用自己的草稿）≥ +5.0 个百分点，且自助法下界 > 0 | H-N2 否定 |
| D2-2 空间存在 | Sel_E5 ≥ +5.0 个百分点 | H-N2 否定 |
| D2-3 空间是 E5 打开的 | ΔSel ≥ +2.0 个百分点，自助法下界 > 0，且至少 2 个数据集的 ΔSel > 0 | H-N2 否定 |
| D2-4 不是长度效应 | SelNet_E5 ≥ 0.5 × Sel_E5 | H-N2 否定 |
| 同向 | 包含式下 Sel_E5 > 0 且 ΔSel > 0 | H-N2 否定 |

自助法同 12.4 (b)。只在完整运行时给出判定（`verdict.D2`、`verdict.H_N2`）。

**(e) 只报告**：各臂的准确率（EM、包含式、F1）与 E5 − BM25 的端到端差；B_r 答错的题次按 无金标标题 / 语料缺页 / 检索未取全 / 择页可救 / 读取受限（Oracle 也答错）/ 其他 分解；Oracle 在 D0 的 L0 题次上的准确率；按数据集与骨干分列的结果；每个臂的 GPU 秒；BM25 下重新生成的草稿与 0a 草稿的一致率。

**(f) 命令**（检索服务在跑：BM25 shim 与 12.3 (e)；正式运行前暂停保活训练，或确认每卡空闲显存 ≥ 60 GB：检索服务约 9 GB，加两个读取进程）：

```bash
M_LLAMA=<Llama-3.1-8B-Instruct 的目录>; M_QWEN=<Qwen3-8B 的目录>
# 1. 冒烟（单卡，Qwen3-8B，HotpotQA 5 题，独立目录）
mkdir -p runs/n2smoke
python scripts/n2_probe.py run --dataset hotpotqa --backbone Qwen3-8B --first 5 --out-dir runs/n2smoke --d1-dir runs/n2 --dry-run
CUDA_VISIBLE_DEVICES=0 STEPRAG_MODEL_DIR="$M_QWEN" python scripts/n2_probe.py run --dataset hotpotqa --backbone Qwen3-8B \
  --first 5 --out-dir runs/n2smoke --d1-dir runs/n2 > runs/n2smoke/run.out.json 2> runs/n2smoke/run.stderr.log
python scripts/n2_probe.py stats --first 5 --datasets hotpotqa --backbones Qwen3-8B --out-dir runs/n2smoke --d0-dir runs/n2

# 2. 正式运行（四卡、每卡 2 个进程共 8 个槽位；6 格 × 4 片 = 24 个作业，每个槽位依次做 3 个）
JOBS=(); for ds in 2wikimultihopqa hotpotqa musique; do for bb in Llama-3.1-8B-Instruct Qwen3-8B; do
  for k in 1 2 3 4; do JOBS+=("$ds $bb $k"); done; done; done
for s in 0 1 2 3 4 5 6 7; do (
  for j in $(seq $s 8 23); do
    set -- ${JOBS[$j]}; if [ "$2" = Qwen3-8B ]; then md="$M_QWEN"; else md="$M_LLAMA"; fi
    CUDA_VISIBLE_DEVICES=$((s / 2)) STEPRAG_MODEL_DIR="$md" python scripts/n2_probe.py run --dataset $1 --backbone $2 \
      --shard $3/4 --stop-file runs/STOP > runs/n2/run.$1.$2.s$3of4.out.json 2> runs/n2/run.$1.$2.s$3of4.stderr.log || break
  done ) &
done; wait

# 3. 统计与判定（CPU）
python scripts/n2_probe.py stats > runs/n2/d2.out.json 2> runs/n2/d2.stderr.log
```

- 冒烟通过 = 所有命令退出码 0，`run.out.json` 的 `status` 为 `ok`。由冒烟估算：stats 汇总里 `only_report.gpu_seconds` 各项 `sum` 之和 ÷ 冒烟的非路由题次 × 1,678 ÷ 3,600 （只报告，不设停止线）。记录里单进程显存峰值（`gpu_peak_gib`）超过 30 GiB 时改为每卡 1 个进程。
- 输出：每片 `runs/n2/d2.<数据集>.<骨干>.s<k>of4.jsonl`（含生成文字，只留在执行环境）；`runs/n2/d2.summary.json` 与 6 个 `d2.<数据集>.<骨干>.numeric.jsonl`。推算 9–11 GPU 小时（从严 16），四卡墙钟约 1.5–2.6 小时。
- 中断后续跑：同一命令加 `--resume`（跳过本片已写的题）。出错的进程写 `*.failed.json` 并停下（退出码 1），该槽位后面的作业不再启动，其余槽位继续；先回报，不要改代码重跑。`stats` 要求 24 片齐全（看部分结果加 `--allow-incomplete`，判定记 `not_evaluated`）。

### 12.6 结论分支与停止规则（写死）

| 情形 | 结论 | 下一步 |
|---|---|---|
| D0 不通过（M < 10.0） | N2 被否定：检索器能改动的失分太少 | 不建 E5 索引；回传，由 A 与用户定 |
| D1 不通过 | N2 被否定：同一草稿下，E5 没有带来足够的金标页 | 不做 D2；回传 |
| D2 任一条不通过 | N2 被否定：E5 没有打开新的可择页空间 | 回传 |
| 任何一步的实现检查或核对不通过（退出码 3），或 `not_evaluated` | 不下结论 | 停下回报，查明原因、修正实现后全量重跑该步，判据不变 |
| D0、D1、D2 全部通过 | H-N2 成立 | 回传；另开任务做方法设计（需用户批准）：以“E5 池里择页”为目标，重新预注册；调参用 k1tune100、筛选用 k1screen500、确认用 k1confirm，全部在 E5 下（e5-base-v2 的微调数据若含 HotpotQA 或 2Wiki 的 train，筛选集改为从 dev 重新抽，见决策报告第 7 节） |

- 否定时的措辞写死：“在 wiki-18 + 8B 读取器下，把 BM25 换成 E5 没有打开新的可择页空间”。不写成“稠密检索无用”，也不推广到别的语料、读取器或检索器。
- 否定之后，停止在 wiki-18 + 8B 读取器上（无论 BM25 还是 E5）找推理期方法，不递补已否定方向的变体。
- 任何时候出现 `runs/STOP`、退出码 1 或 3：停下回报。

### 12.7 回传

- 12.1：三份 train.jsonl 的数据集名、SHA-256、字节数、行数（不含路径）；单元测试的项数与跳过数。
- D0：`d0.summary.json`、6 个 `d0.*.numeric.jsonl`、`runs/n2.d0.stderr.log` 末 50 行。
- E5（运行了才回传）：`runs/n2.e5.selftest.json`、retriever 环境里 faiss 那一项的输出、4 个 `e5.build.s*of4.out.json`、`e5.merge.out.json`、`e5.verify.json`、各片墙钟；e5-base-v2 的目录名与权重文件的 SHA-256。
- D1：`d1.summary.json`、6 个 `d1.*.numeric.jsonl`。
- D2：冒烟的 `run.out.json` 与 stats 输出；正式运行的 `d2.summary.json`、6 个 `d2.*.numeric.jsonl`、每个 run 的 `*.out.json` 与标准错误日志末 50 行；`nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 10 > gpu_mem.n2.csv` 的每卡最大值、实际每卡进程数与墙钟。
- **不回传**：`d2.*.s*of4.jsonl`（含生成文字）、`d1.*.ids.jsonl`、E5 向量与各表、0a 记录、题集原文、语料或模型权重。

### 12.8 相对决策报告（W1-1216-01）的改动登记（运行前写定）

1. 任务单 W1-1216-02 的决定：E5 型号固定 e5-base-v2；不用 FAISS 进程，用 torch 分片精确内积，并做 IndexFlatIP 的小规模对照（12.3 (b)）；题集沿用 probe300；train 不复制，只回传 SHA-256、字节数、行数；T0-K1 不按数据集分列判定；判据的数字照报告写死。
2. “草稿有钥”落实为：实体出现在 0a 的**草稿查询**里（即 0a 实际用来检索的文字，答案标记之前的正文句）。只影响只报告项（有钥分布），L1_key 与 L1_nokey 之和（即 M）不受影响。
3. 新增 D0 实现检查：池中的金标页必须都在语料里。T0 有 overflow 题次时不逐格对数（overflow 把池中金标页记为 0；#14 报 0 题），记 `not_comparable`。
4. E5 核对增加第 3 项：四卡分片检索与 CPU 单遍参考的前 100 等价（12.3 (d) 3）；自查的“内积相同”按 1e-3 的容差判断（12.3 (d) 2）；并列名次按（内积降序, 行号升序）。fp16 存储使内积几乎相同的段名次可能互换，对覆盖率的影响可以忽略。
5. 检索服务用标准库实现（单线程，只绑本机），不依赖 fastapi；新增元数据接口 `GET /<index>/_n2meta`，D1、D2 运行前核对模型名、配方与行数。
6. 代码级门控（12.0）：建索引与 D1 要求 D0 通过，检索服务要求 verify 通过，D2 要求 D1 通过；`--dry-run` 只报告门控状态。
7. B_r 在合并样本上选定，自助法、分格、分数据集与包含式都沿用同一个臂（报告未写明，取最保守的固定做法）。
8. D2 的计时全部放在每条记录顶层的 `seconds` 里（续跑合并重复记录时忽略计时）。
9. 本节的规则与门槛都不随结果调整；不得为通过而放宽任何一条。

## 13. C1：在 N1-语料下复测 T0、复诊 D0（W1-1217-01；判据运行前写死，执行 agent 照此执行）

### 13.0 与前面各节的关系、顺序、授权与预算

- 本节检验 H-cov（决策报告 W1-1216-03 第 5 节；用户 2026-12-16 批准 C1）：K1、K2 的 T0 在 wiki-18 下不过，主要是因为池里的证据不全。做法是**只换语料**：每个数据集用自己 train 与 dev 每题自带的全部段落（含干扰段）去重后建库（N1-语料），一个数据集一个库、一个 BM25 索引。题集（第 10.2 节 (b) 的 probe300）、读取器（Llama-3.1-8B-Instruct、Qwen3-8B）、BM25 参数（k1 = 1.2，b = 0.75，不词干）、0a 的提示与流程、T0 与 D0 的代码和判据都不变。只推理，不训练。
- 代码：`bka_probe.py 0a` 与 `k1_t0.py` 原样使用，不改代码，只给 C1 自己的目录（`--out-dir` / `--in-dir`）与按数据集设置的 `STEPRAG_INDEX_URL`；D0（第 12.2 节）加 `--corpus-by-dataset` 与 `--probe300-ref` 两个参数（13.4）。新增 `scripts/c1_corpus.py`（建库与接口核对）与 `n2probe/c1.py`（建库规则与 D0 的 C1 检查）。
- 旧设定的结果（`runs/bka/`、`runs/k1t0/`、`runs/n2/`）**不读、不删、不改**（只有 13.4 的 `--probe300-ref` 读旧汇总里的清单哈希）。C1 的结果都写在 `runs/c1/` 下。
- 不做：0b–0d、D1、D2、E5、J1；不重跑 N2 的任何一步；不扩大题集。
- 顺序：13.1 环境与数据 → 13.2 建库、建索引、核对接口、冒烟、0a → 13.3 T0 → 13.4 D0 → 13.6 回传。任何一步按 13.5 停下，就停在那里。
- 授权：W1-1217-01 已批准本节全部步骤。CPU 步骤（建库、建索引、核对）可以先做；0a 冒烟用单卡，正式运行用四卡（按第 10.2 节 (g) 分片）。
- 预算（推算，未实测）：0a 约 1,800 × 1.3 GPU 秒 ≈ 0.7 GPUh（第 10.2 节 (g) 的估计；新库比 wiki-18 小得多，检索更快），冒烟 15 题；从严合计不超过 2 GPUh，四卡墙钟约 15–25 分钟。CPU：三个库合计约百万段量级，建库合计约 10–30 分钟，每个索引几分钟，T0、D0 各几分钟。
- 退出码与第 12.0 节相同（`c1_corpus.py` 也一样）：0 正常（判定为 fail 也是 0）；1 运行中出错；2 参数或输入有误（标准输出为 `{"status": "error", ...}`，在加载模型之前退出）；3 核对或实现检查不通过（不算否定，停下回报）。

### 13.1 环境与数据准备

**(a) 环境变量**：

- `STEPRAG_DATA_DIR`、`STEPRAG_MODEL_DIR`：不变（第 1 节）。
- `STEPRAG_C1_DIR`（新增）：C1 的工作目录，放在**本地盘**（第 4 节 (b′)），空闲至少 20 GB。布局如下；`corpus/<数据集>/` 里只能有 `corpus.jsonl` 一个文件（pyserini 会读目录里的全部文件）：

```
$STEPRAG_C1_DIR/
  src/2wikimultihopqa/train.json、dev.json                                  # 官方发布包（(c)）
  src/musique/musique_ans_v1.0_train.jsonl、musique_ans_v1.0_dev.jsonl      # 官方发布包（(c)）
  corpus/<数据集>/corpus.jsonl                                               # 13.2 (b) 写出
  corpus/<数据集>.build.json                                                 # 建库记录（13.2 (b) 写出）
  bm25/<数据集>/                                                             # Lucene 索引（13.2 (c)）
```

- `STEPRAG_INDEX_URL`：C1 里**按数据集**设置，指向该数据集的接口（13.2 (c)）：2wikimultihopqa 为 `http://localhost:9211/c1_2wikimultihopqa`，hotpotqa 为 `http://localhost:9212/c1_hotpotqa`，musique 为 `http://localhost:9213/c1_musique`。每个 0a 进程只设本数据集的值。端口被占用时换别的空闲端口，回传时写明。
- `STEPRAG_BM25_INDEX`：每个接口进程设为本数据集的索引目录 `$STEPRAG_C1_DIR/bm25/<数据集>`。
- `STEPRAG_CORPUS_DIR`、`STEPRAG_E5_*`：本节不用，保持原值，不要改成 C1 的目录。

**(b) 数据**：每个数据集 train、dev 两个源文件。题数写死在 `n2probe/c1.py` 的 `EXPECTED_ROWS`，建库时核对。

| 数据集 | 源 | train（题数） | dev（题数） | 读的字段 | 取得 |
|---|---|---|---|---|---|
| hotpotqa | FlashRAG（执行环境已有） | `$STEPRAG_DATA_DIR/hotpotqa/train.jsonl`（90,447） | `$STEPRAG_DATA_DIR/hotpotqa/questions.jsonl`（7,405） | `metadata.context` | 不用下载（#14：train 的 metadata 有 context） |
| 2wikimultihopqa | 2WikiMultihopQA 官方发布包 | `src/2wikimultihopqa/train.json`（167,454） | `src/2wikimultihopqa/dev.json`（12,576） | 顶层 `context`（[标题, 句子列表] 的列表；文件是一个 JSON 数组） | 要下载：FlashRAG 的 train 只有 15,000 题（#14） |
| musique | MuSiQue-Ans v1.0 官方发布包 | `src/musique/musique_ans_v1.0_train.jsonl`（19,938） | `src/musique/musique_ans_v1.0_dev.jsonl`（2,417） | 顶层 `paragraphs`（每段 `title`、`paragraph_text`） | 要下载：FlashRAG 版只有 `question_decomposition` 里的支撑段，没有干扰段（第 10.2 节 (d) 6） |

- 题集与金标标题始终取 FlashRAG 的 dev（`questions.jsonl`）与 probe300 清单，0a、T0、D0 都用它，与旧设定逐题相同；官方发布包只用来取段落。
- 题数与上表不符时，建库以退出码 3 停下（`rows_ok` 为 false）：回报 A，**不要自己改代码里的数**。2Wiki 与 MuSiQue 的题数按官方发布包写定，A 在下载时核对。

**(c) 取得**：2Wiki 与 MuSiQue 的官方发布包由 A 安排下载，并核实来源、版本与许可（凭记忆：HotpotQA 为 CC BY-SA 4.0，2WikiMultihopQA 为 Apache-2.0，MuSiQue 为 CC BY 4.0；以 A 的核实为准）。执行环境**不要自己找替代文件**（例如 FlashRAG 的 15,000 题 2Wiki train、只含支撑段的 MuSiQue、其他整理版本）。放到 (a) 的位置后先做 (d)、(e)；取不到时停下回报。派生的语料与索引只留在执行环境，不回传，也不放进公开仓库。

**(d) 记录源文件的 SHA-256**（CPU，几分钟；从标准输入读，会跟随符号链接，输出里只有文件名，没有路径）：

```bash
mkdir -p runs/c1
c1sum() { echo "$1 $2 $(basename "$3") $(sha256sum < "$3" | cut -d' ' -f1) $(wc -c < "$3") $(wc -l < "$3")"; }
{
  c1sum hotpotqa train "$STEPRAG_DATA_DIR/hotpotqa/train.jsonl"
  c1sum hotpotqa dev "$STEPRAG_DATA_DIR/hotpotqa/questions.jsonl"
  c1sum 2wikimultihopqa train "$STEPRAG_C1_DIR/src/2wikimultihopqa/train.json"
  c1sum 2wikimultihopqa dev "$STEPRAG_C1_DIR/src/2wikimultihopqa/dev.json"
  c1sum musique train "$STEPRAG_C1_DIR/src/musique/musique_ans_v1.0_train.jsonl"
  c1sum musique dev "$STEPRAG_C1_DIR/src/musique/musique_ans_v1.0_dev.jsonl"
} > runs/c1/src.sha256.txt
```

每行：数据集、划分、文件名、SHA-256、字节数、行数（2Wiki 的文件是 JSON 数组，行数不等于题数，照记即可）。建库记录里另有同样的 SHA-256 与字节数（13.2 (b)），两处必须相同。

**(e) 先 `--dry-run` 列出字段，回传字段名**（CPU；读完整个源文件，照常计数与核对，不写任何文件）：

```bash
python scripts/c1_corpus.py build --dataset hotpotqa --dry-run > runs/c1/build.hotpotqa.dryrun.json
python scripts/c1_corpus.py build --dataset 2wikimultihopqa --train "$STEPRAG_C1_DIR/src/2wikimultihopqa/train.json" --dev "$STEPRAG_C1_DIR/src/2wikimultihopqa/dev.json" --dry-run > runs/c1/build.2wikimultihopqa.dryrun.json
python scripts/c1_corpus.py build --dataset musique --train "$STEPRAG_C1_DIR/src/musique/musique_ans_v1.0_train.jsonl" --dev "$STEPRAG_C1_DIR/src/musique/musique_ans_v1.0_dev.jsonl" --dry-run > runs/c1/build.musique.dryrun.json
```

- HotpotQA 不用下载，现在就可以做。
- 输出（纯 ASCII 的 JSON）：`sources.<划分>.fields` 是前 1,000 题的字段结构，只有键名、类型与计数，不含任何值（`top` 为顶层的键，`metadata` 为 metadata 下的键；`context`、`paragraphs`、`question_decomposition`、`supporting_facts` 展开两层）；`fields_used`（段落读自哪个字段、多少题）；`paragraphs_per_question`（每题自带段数的分布）；`counts`；`corpus`（将写出的语料的 SHA-256、字节数、行数）；`probe300`；`checks`（13.2 (b)）。
- 退出码 0 且 `checks` 全为 true：进 13.2。退出码 3：看哪一项为 false，停下回传这个文件。退出码 2 且输出带 `sources`：字段读不到（例如误用了 FlashRAG 版 MuSiQue），回传字段名，**不要猜**。

**(f) 检查命令**（任何一步失败即停）：

```bash
STEPRAG_INDEX_URL=http://localhost:9212/c1_hotpotqa python scripts/check_env.py --no-index-check   # 接口在 13.2 (d) 再测
python -m unittest discover -s tests -p "test_*.py"
```

- 单元测试预期全部通过：**当前 338 项**（W1-1217-01 新增 `tests/test_c1.py` 20 项；前面各节写的“当前 318 项”是 W1-1216-02 时的数目，以本节为准）；没有 torch 时跳过 2 项，没有 faiss 时跳过 1 项。
- 其余：pyserini 与 Java（第 4 节的环境）；读取器 Llama-3.1-8B-Instruct、Qwen3-8B（与第 10.2 节相同的目录）；`$STEPRAG_DATA_DIR/demos/<数据集>.json`；`qids/<数据集>_probe300.json`（13.2 (a)）。0a 正式运行前暂停保活训练，或确认每卡空闲显存够 3 个 0a 进程（第 8.2 节；不够就每卡 2 个，作业依次做）。
- 内存：2Wiki 的 train.json 是一个 JSON 数组，要整份读入；建库时留出至少 16 GB 空闲内存（推算）。

### 13.2 重新生成 0a 记录（需要：0a 的池子取决于语料）

**(a) 哪些要重新生成**：池 C = P0 ∪ 草稿查询的 BM25 前 20；P0 是问题在库里的 BM25 前 3，草稿 d = Single(q, P0) 又取决于 P0。所以换了语料，0a 必须整个重跑；旧的 `runs/bka/0a.*.jsonl` 是 wiki-18 的池子，C1 不用。

| 输入 | C1 里 | 怎么做 |
|---|---|---|
| probe300 清单（3 份） | 原样沿用，不重新划分 | 文件在：各步运行前自动核对构造。丢了：`python scripts/bka_probe.py ids` 按第 10.2 节 (b) 的确定性规则重写（先 `--dry-run`）；是否与旧设定逐题相同，由 13.4 的 `--probe300-ref` 核对 |
| 示例文件 `demos/` | 不变 | 第 2 节；缺了按原节补 |
| 三个库与建库记录 | 新建 | (b) |
| 三个 BM25 索引与接口 | 新建 | (c)、(d) |
| 0a 记录 | 在新库上重跑，写 `runs/c1/bka/` | (e)、(f) |
| T0 | 在 C1 的 0a 上重算，写 `runs/c1/k1t0/` | 13.3 |
| D0 | 在 C1 的 0a、T0 与新库上重算，写 `runs/c1/n2/` | 13.4 |
| 0b–0d、D1、D2、J1 | 不做 | — |

**(b) 建库**（CPU；每个库几分钟到二十分钟）：

```bash
python scripts/c1_corpus.py build --dataset hotpotqa > runs/c1/build.hotpotqa.json 2> runs/c1/build.hotpotqa.stderr.log
python scripts/c1_corpus.py build --dataset 2wikimultihopqa --train "$STEPRAG_C1_DIR/src/2wikimultihopqa/train.json" --dev "$STEPRAG_C1_DIR/src/2wikimultihopqa/dev.json" > runs/c1/build.2wikimultihopqa.json 2> runs/c1/build.2wikimultihopqa.stderr.log
python scripts/c1_corpus.py build --dataset musique --train "$STEPRAG_C1_DIR/src/musique/musique_ans_v1.0_train.jsonl" --dev "$STEPRAG_C1_DIR/src/musique/musique_ans_v1.0_dev.jsonl" > runs/c1/build.musique.json 2> runs/c1/build.musique.stderr.log
```

规则（写死在 `n2probe/c1.py`，运行前写定，不得事后修改）：

1. 每个数据集一个库：train 与 dev 每题自带的全部段落（含干扰段）。
2. 读法：2Wiki、HotpotQA 读 `context`（先 `metadata.context`，没有再读顶层 `context`；形状与第 11.2 节读金标段落相同（`k1probe/data.py` 的 `context_paragraphs`）：列式对象、[标题, 句子] 列表或对象列表，句子以单个空格连接）；MuSiQue 读 `paragraphs`（先 `metadata.paragraphs`，没有再读顶层；每段要有 `title` 与 `paragraph_text`）。读不到时以退出码 2 停下，输出字段结构。
3. 标题与正文各自把连续空白并成一个空格、去掉首尾空白；任一为空的段落跳过（`n_empty_title`、`n_empty_text`）。
4. 按（标题, 正文）逐字去重：先 train 后 dev，各按文件顺序与题内段落顺序，第一次出现的保留（`n_duplicates`）。同标题、不同正文的段各自保留，按第 11.3 节 (b) 1 合成一页。
5. 段号 `c1-<数据集>-<7 位序号>`，序号从 0 起、按保留顺序；与 wiki-18 的纯数字段号不会相同。
6. 每行 `{"id": 段号, "contents": "\"标题\"\n正文"}`，ASCII 编码的 JSON Lines，与 wiki-18 同格式（首行是带双引号的标题），第 10.2 节 (d) 0b 第 1 条的标题规则原样适用。
7. 先写 `corpus.jsonl.tmp`，核对全部通过后才改名为 `corpus.jsonl`，再写建库记录 `corpus/<数据集>.build.json`（源文件名、SHA-256、字节数、题数，字段结构，各项计数，语料的 SHA-256、字节数、行数，probe300 的核对；不含正文与路径）。

核对（`checks`；任一为 false 就不写语料，以退出码 3 停下回报）：

| 项 | 内容 |
|---|---|
| `rows_ok` | train、dev 的题数与 13.1 (b) 的表相同 |
| `single_field_ok` | 同一源文件里，每题的段落都读自同一个字段 |
| `distractors_ok` | 两个源文件里，每题自带段数的中位数都 ≥ 5（金标只有 2–4 段；源文件只有支撑段时停下） |
| `probe300_gold_titles_ok` | probe300 每题的金标支撑标题（FlashRAG dev，读法与规范化同 D0）都在库里，即 L0 = 0 |
| `title_roundtrip_ok` | 每段的首行按标题规则解析回来就是它的标题（标题里带引号的也对） |
| `written_sha256_ok` | 正式建库时：写出的文件的 SHA-256 与边写边算的相同 |

- 只报告：`gold_text_only_report`（FlashRAG dev 里 probe300 的金标段落，正文在库里逐字找到的个数；不同来源的空白与版本可能有差别，不作门槛）、`counts.n_titles_multi_passage`。
- 不覆盖：建库记录或语料已存在，或语料目录里已有别的 *.json / *.jsonl 时，以退出码 2 停下。需要重建时换 `--root`（旧的保留），回传时写明原因。
- 预期：退出码 0；`status` 为 `ok`；`checks` 全为 true；`corpus.lines` = `counts.n_passages`；`corpus.sha256` 与 13.1 (e) 的 dry-run 相同；`sources.<划分>.sha256` 与 13.1 (d) 相同。

**(c) 建 BM25 索引、启动接口**（参数与第 4 节 (b) 完全相同，只换输入与输出目录）：

```bash
for D in 2wikimultihopqa hotpotqa musique; do
  ls "$STEPRAG_C1_DIR/corpus/$D"                     # 只能有 corpus.jsonl 一个文件
  test ! -e "$STEPRAG_C1_DIR/bm25/$D" || { echo "索引目录已存在：$D，停下"; break; }
  python -m pyserini.index.lucene \
    --collection JsonCollection --input "$STEPRAG_C1_DIR/corpus/$D" --index "$STEPRAG_C1_DIR/bm25/$D" \
    --generator DefaultLuceneDocumentGenerator --threads 16 --storePositions --storeDocvectors --storeRaw \
    --stemmer none > runs/c1/index.$D.log 2>&1
done
STEPRAG_BM25_INDEX="$STEPRAG_C1_DIR/bm25/2wikimultihopqa" python scripts/bm25_shim.py --port 9211 > runs/c1/shim.2wikimultihopqa.log 2>&1 &
STEPRAG_BM25_INDEX="$STEPRAG_C1_DIR/bm25/hotpotqa" python scripts/bm25_shim.py --port 9212 > runs/c1/shim.hotpotqa.log 2>&1 &
STEPRAG_BM25_INDEX="$STEPRAG_C1_DIR/bm25/musique" python scripts/bm25_shim.py --port 9213 > runs/c1/shim.musique.log 2>&1 &
```

- `--stemmer` 不存在时停止并报告，不得改用其他分析器（同第 4 节）。索引日志里的文档数必须等于该库建库记录的 `corpus.lines`。
- 每个接口进程只开一个索引；URL 里的索引名只是标签，哪个端口接的是哪个库由 (d) 核对。0a 全部完成后可以关掉三个接口（T0、D0 不检索）。

**(d) 核对接口**（必做；三个数据集都通过才能进冒烟与 0a）：

```bash
# 1. 接口与直接调用 pyserini 的 top-3 逐条相同（第 4 节 (d) 的同一脚本，只看本数据集）
STEPRAG_INDEX_URL=http://localhost:9211/c1_2wikimultihopqa STEPRAG_BM25_INDEX="$STEPRAG_C1_DIR/bm25/2wikimultihopqa" python scripts/bm25_check.py --datasets 2wikimultihopqa > runs/c1/bm25_check.2wikimultihopqa.txt
# 2. 接口接的就是本数据集的 C1 库：probe300 前 20 个非路由题各取前 20 段，段号都在本库里、正文与库里逐字相同
STEPRAG_INDEX_URL=http://localhost:9211/c1_2wikimultihopqa python scripts/c1_corpus.py check-index --dataset 2wikimultihopqa > runs/c1/check_index.2wikimultihopqa.json
# 3. 环境检查（发一条测试查询）
STEPRAG_INDEX_URL=http://localhost:9211/c1_2wikimultihopqa python scripts/check_env.py
# hotpotqa（9212）、musique（9213）同样各做一遍
```

- 通过：`bm25_check` 的 `n_mismatch` = 0；`check-index` 退出码 0，`checks` 全为 true（`corpus_sha256_ok`、`corpus_lines_ok`、`hits_ok`、`ids_in_corpus_ok`、`texts_match_ok`）；`check_env` 为“通过”。
- `check-index` 退出码 3：这个 URL 接的不是本数据集的 C1 库（或语料被改过），停下，不进 0a。

**(e) 冒烟**（单卡，Qwen3-8B，每个数据集 5 题，独立目录；`STEPRAG_MODEL_DIR` 指向 Qwen3-8B）：

```bash
python scripts/bka_probe.py ids --dry-run          # probe300 清单与构造相同（只核对，不写）
mkdir -p runs/c1/bka_smoke
O="--backbone Qwen3-8B --out-dir runs/c1/bka_smoke --first 5 --stop-file runs/STOP"
CUDA_VISIBLE_DEVICES=0 STEPRAG_INDEX_URL=http://localhost:9211/c1_2wikimultihopqa python scripts/bka_probe.py 0a --dataset 2wikimultihopqa $O > runs/c1/bka_smoke/0a.2wikimultihopqa.Qwen3-8B.stdout.json
CUDA_VISIBLE_DEVICES=0 STEPRAG_INDEX_URL=http://localhost:9212/c1_hotpotqa python scripts/bka_probe.py 0a --dataset hotpotqa $O > runs/c1/bka_smoke/0a.hotpotqa.Qwen3-8B.stdout.json
CUDA_VISIBLE_DEVICES=0 STEPRAG_INDEX_URL=http://localhost:9213/c1_musique python scripts/bka_probe.py 0a --dataset musique $O > runs/c1/bka_smoke/0a.musique.Qwen3-8B.stdout.json
python scripts/k1_t0.py --in-dir runs/c1/bka_smoke --out-dir runs/c1/k1t0_smoke --backbones Qwen3-8B --first 5 > runs/c1/k1t0_smoke.out.json
python scripts/n2_probe.py diag --in-dir runs/c1/bka_smoke --out-dir runs/c1/n2_smoke --t0-summary runs/c1/k1t0_smoke/t0.summary.json --corpus-by-dataset "$STEPRAG_C1_DIR/corpus" --backbones Qwen3-8B --first 5 > runs/c1/n2_smoke.out.json
```

- 通过：所有命令退出码 0；`n2_smoke.out.json` 的 `implementation_checks` 全为 true（其中 `pool_ids_in_corpus_ok` 为 true，说明 0a 用的是 C1 的库），`t0_crosscheck.status` 为 `match`；判定都是 `not_evaluated`（只跑了部分题）。记下每题草稿的 GPU 秒（`draft_seconds_by_backbone`）。不通过即停止并报告。

**(f) 0a 正式运行**（四卡；6 格 × 2 片 = 12 个作业，每卡 3 个进程，各做 1 个）：

```bash
mkdir -p runs/c1/bka
# 每个作业：<接口> 为该数据集的 STEPRAG_INDEX_URL（13.1 (a)）；STEPRAG_MODEL_DIR 设为该骨干的目录；<k> 为 1 或 2
CUDA_VISIBLE_DEVICES=<卡号> STEPRAG_INDEX_URL=<接口> python scripts/bka_probe.py 0a --dataset <数据集> --backbone <骨干> --out-dir runs/c1/bka --shard <k>/2 --stop-file runs/STOP > runs/c1/bka/0a.<数据集>.<骨干>.s<k>of2.stdout.json 2> runs/c1/bka/0a.<数据集>.<骨干>.s<k>of2.stderr.log
```

- 每个（数据集, 骨干）先加 `--dry-run` 跑一次（不加载模型、不检索、不写文件）。
- 报错：该进程以退出码 1 停下，报错写入 `<结果文件>.failed.json`；查明原因后加 `--resume` 续跑（第 10.2 节 (f)）。`runs/STOP` 存在时做完当前题即停。
- 预期：`runs/c1/bka/` 下 12 个分片文件 `0a.<数据集>.<骨干>.s<k>of2.jsonl`，每个（数据集, 骨干）合并后 300 题。路由只看问题文字，所以路由题与旧设定相同：合计 1,800 个题次，路由 122，非路由 1,678（13.4 的 `merged` 核对）。每条记录 `pool_ids` 里的段号都以 `c1-<数据集>-` 开头。`pool_texts` 含段落正文，只留在执行环境，不回传。
- 显存：运行期间用 `nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 10 > gpu_mem.c1.csv` 采样，回传每卡最大值与实际每卡进程数。

### 13.3 T0（C1 版；零 GPU，`scripts/k1_t0.py`，代码不改）

```bash
python scripts/k1_t0.py --in-dir runs/c1/bka --out-dir runs/c1/k1t0 --dry-run      # 照常计算并打印，不写文件
python scripts/k1_t0.py --in-dir runs/c1/bka --out-dir runs/c1/k1t0 > runs/c1/k1t0.out.json 2> runs/c1/k1t0.stderr.log
```

- 不给 `--in-dir`、`--out-dir` 时，脚本读写旧设定的 `runs/bka`、`runs/k1t0`：C1 里**必须**照上面写。`runs/c1/k1t0/t0.summary.json` 已存在时拒绝覆盖（只完整运行一次）。
- 输出：`runs/c1/k1t0/t0.summary.json`（纯 ASCII；`guide` 字段仍是 `11.3`，因为代码没改，C1 由目录区分）与 6 个 `t0.<数据集>.<骨干>.numeric.jsonl`。0a 不全时退出码 2。
- **判据（与第 11.3 节 (d) 一字不改，写死在 `scripts/k1_t0.py` 的 `U_MIN_PP`、`AVAIL_MIN`、`K2_JOIN_MIN`）**：

| 编号 | 条件 | 不满足时 |
|---|---|---|
| T0-K1 | U ≥ 8.0 个百分点，且 P(avail \| 非路由 ∧ 池中至少一个金标页) ≥ 0.50 | K1 出局 |
| T0-K2 | P(exact_joinable \| 非路由) ≥ 0.30 | K2 关闭（不做 J1b） |

  只在完整运行（三个数据集、两个骨干、每格 300 题、未用 `--first`）时给出判定：读 `verdict.T0_K1`、`verdict.T0_K1_U`、`verdict.T0_K1_avail`、`verdict.T0_K2` 与 `merged_rates`；否则记 `not_evaluated`。门槛比较只留 1e-9 的浮点容差。
- **T0 的判定以 13.4 的实现检查全部通过为前提**：D0 查出 0a 的池子与新库对不上（例如接错了索引）时，这次 T0 作废（13.5）。
- **K2 的 exact_joinable 在新语料下怎样变化**（解读用，不改判据）：exact_joinable 要求全部金标页都在池 C 里（`k1probe/chains.py` 的 `exact_joinable`，L403–404 是这一条），再从与锚点同名的金标页只经精确度 1 的边走遍金标页。所以 P(exact_joinable | 非路由) ≤ P(池 C 取全 | 非路由)。wiki-18 下（#14）取全只有 460/1678 = 0.274，门槛 0.30 在结构上达不到；取全的 460 个题次里 exact_joinable 为 281，即 281/460 = 0.611（由 #14 的两个计数相除）。换成新语料，这个上界变成 C1 的取全率（13.4 的 P1 读数）。若取全题次里的比例仍是 0.611，T0-K2 需要取全率 ≥ 0.30 / 0.611 ≈ 0.49，与 P1 的 0.50 相当；但新取全的题多半更难，这个比例可能下降。K1 也受取全率牵动：wiki-18 下取全的 460 个题次里 avail 不低于 0.602（chain_ok 277/460），只有部分金标页的 637 个题次里不超过 0.210；U 可能因为草稿变好而下降，所以不作预测。

### 13.4 D0 复诊（C1 版；CPU，`scripts/n2_probe.py diag --corpus-by-dataset`）

```bash
python scripts/n2_probe.py diag --in-dir runs/c1/bka --out-dir runs/c1/n2 --t0-summary runs/c1/k1t0/t0.summary.json --corpus-by-dataset "$STEPRAG_C1_DIR/corpus" --probe300-ref runs/n2/d1.summary.json --dry-run
python scripts/n2_probe.py diag --in-dir runs/c1/bka --out-dir runs/c1/n2 --t0-summary runs/c1/k1t0/t0.summary.json --corpus-by-dataset "$STEPRAG_C1_DIR/corpus" --probe300-ref runs/n2/d1.summary.json > runs/c1/n2.d0.out.json 2> runs/c1/n2.d0.stderr.log
```

- `--probe300-ref`：旧设定 D1 的汇总（决策报告第 5 节指定用它的 `probe300_sha256`），只读。它不在时改用 `runs/n2/d0.summary.json`（同一字段）；两个都不在时去掉这个参数，`probe300_ref.status` 记 `absent`，照常运行，回传时注明，由 A 与 DECISION_LOG 比对。
- 给了 `--corpus-by-dataset` 时：不读 wiki-18 与 `STEPRAG_CORPUS_DIR`，每个数据集扫自己的库。`--in-dir`、`--out-dir`、`--t0-summary` 落在第 12 节的默认目录（`runs/bka`、`runs/n2`、`runs/k1t0/t0.summary.json`），或同时给了 `--corpus`，或 T0 的汇总不存在时，以退出码 2 停下。
- 规则、类别与 M：与第 12.2 节 (b)–(d) 相同（`n2probe/cover.py` 未改）；只是“金标页在不在语料里”改为在本数据集的库里查。
- **实现检查**（`implementation_checks`；任一为 false 即以退出码 3 停下，`verdict.D0` 记 `implementation_check_failed`，不算否定）：

| 项 | 内容 |
|---|---|
| `corpus_lines_ok` | 每个库的行数与建库记录相同（代替第 12.2 节 (e) 的 21,015,324） |
| `corpus_sha256_ok` | 每个库的 SHA-256 与建库记录相同 |
| `pool_gold_in_corpus_ok` | 池中的金标页都在库里（同第 12.2 节 (e)） |
| `t0_crosscheck_ok` | 与 C1 的 T0 逐格对数（`t0_crosscheck.status` 为 `match`；同第 12.2 节 (e)） |
| `all_gold_titles_in_corpus_ok` | probe300 的金标标题全在各自的库里，即 L0 = 0 |
| `pool_ids_in_corpus_ok` | 0a 池中的段号都在本数据集的库里，且正文与库里逐字相同（防止 0a 接错索引） |
| `probe300_sha256_ok` | probe300 三份清单的 SHA-256 与 `--probe300-ref` 相同（`probe300_ref.status` 为 `match`；`absent` 时记 true，回传注明） |

  0a 不全、probe300 清单与构造不符时以退出码 2 停下（同第 12.2 节 (e)）。
- 预期：退出码 0；7 项实现检查都是 true；`setting` 为 `C1`，`guide` 为 `13.4`；`merged` 里 `n` = 1800、`n_routed` = 122、`n_nonrouted` = 1678，`merged.categories.L0` = 0；`corpus.by_dataset.<数据集>.n_lines` = `expected`，`n_pool_ids_not_in_corpus` = 0。只用 CPU，几分钟。
- **判据与在 C1 里的作用**：
  - C1 的结论只看 T0（13.3），并以本节 7 项实现检查全部通过为前提。
  - `verdict.D0`（M ≥ 10.0 个百分点，代码与门槛不变）照算，但在 C1 里**只报告**（`verdict.role` 为 `only_report_in_C1`）：C1 不建 E5，不做 D1、D2。各类别的分布用来和 wiki-18 的 D0 逐题配对解读。
  - `c1_predictions_only_report`：H-cov 的预测（决策报告第 5 节；只用于解读，不作门槛）。P1：`merged_rates.all_gold_in_pool_given_nonrouted` ≥ 0.50（wiki-18 为 0.274），读 `P1_holds`；P2：T0-K2 保留（`P2_T0_K2_retained`）；P3：T0-K1 的 avail 一项通过（`P3_T0_K1_avail`）。P2、P3 从 C1 的 T0 汇总读（完整运行时）。U 不作预测。

### 13.5 停止条件、结论分支与改动登记

**(a) 停止条件**（停下回报，不改代码重跑）：

- 任何一步退出码 1、2、3，或出现 `runs/STOP`。
- 13.1：官方发布包取不到、题数不符或字段读不到。不得用替代文件。
- 13.2：建库核对不通过；`--stemmer` 不存在；`bm25_check` 的 `n_mismatch` ≠ 0；`check-index` 退出码 3；冒烟不通过。
- 13.4：实现检查不通过时，这次的 T0 判定作废。查明原因、修正实现后，从受影响的那一步起全量重跑（判据不变），回传写明原因与两次的结果（同第 10.2 节 (f)）。
- 每一步只完整运行一次；结果文件已存在时脚本拒绝覆盖；不得看了结果再改判据、题集、建库规则或参数后重跑。

**(b) 结论分支（写死，照决策报告第 5 节）**：

| 情形 | 结论 | 下一步 |
|---|---|---|
| T0-K1 不通过，且 T0-K2 关闭 | K1、K2 在一般意义上出局；工作一的方法线整体收尾，不再改设定。P1 成立：证据齐了机制也不行，H-cov 被否定；P1 不成立：换了语料证据仍进不了池，瓶颈在查询与草稿（G1）。两种情况结论相同 | 回传，由 A 与用户定 |
| 任一项通过 | 只说明该机制的前提在 S1 下成立 | 下一步是 S1 下的 J1 税探针（推算约 20 GPU 小时）：另开任务，先核完 12 篇查新，再报用户批准；本任务不做 |
| 13.4 的实现检查不通过（退出码 3），或判定为 `not_evaluated` | 不下结论 | 停下回报，按 (a) 处理 |

- 不推翻已有结论：C1 通过时，K1、K2 在 wiki-18 下的否定仍然成立，只是原因解释为覆盖不足；GMST、D-1、StepRead、出处闸门、查询创新不重测，也不递补。

**(c) 改动登记**（相对决策报告第 5 节的预注册与第 10–12 节；运行前写定）：

1. 源文件（W1-1217-01 的决定）：HotpotQA 用 FlashRAG 的 train 与 dev（`metadata.context`，不用下载）；2Wiki 用官方发布包的 train.json 与 dev.json（FlashRAG 的 train 只有 15,000 题（#14），用它就不是“全部段落”；dev 也取同一发布包，来源一致）；MuSiQue 用官方 MuSiQue-Ans v1.0 的 train 与 dev（FlashRAG 版没有干扰段，第 10.2 节 (d) 6）。决策报告说的“可能零下载”只对 HotpotQA 成立。题集与金标标题仍取 FlashRAG 的 dev，不变。
2. 建库细则（报告没有写到的，在此写定）：空白规范化、空段跳过、规范化后逐字去重（先 train 后 dev，第一次出现的保留）、段号格式 `c1-<数据集>-<7 位序号>`、ASCII 编码。HotpotQA 用自带段落的并集，不用 2017 年的摘要全库（报告第 5 节已登记）。
3. 新增建库核对（13.2 (b)）：题数、单一字段、每题段数中位数 ≥ 5、probe300 金标标题全在库里、标题往返。报告把 L0 = 0 列为 D0 的实现检查，这里在建库时先查一遍，D0 里照样再查。
4. 新增接口核对 `c1_corpus.py check-index`（13.2 (d)）：0a 之前查 0a 要用的接口是否接到本数据集的库。
5. 0a 的入口：报告写“只加语料与索引名参数”。实际上 `bka_probe.py 0a` 已经按进程读 `STEPRAG_INDEX_URL`，也有 `--out-dir`，所以不改代码；换语料就是按数据集设接口地址。
6. D0：报告写“只把语料行数的检查换成新库的行数”。落实为 `--corpus-by-dataset`：每个数据集扫自己的库，行数与建库记录比；另加 SHA-256、L0 = 0（报告已列）、池中段号与正文的一致性（新增，防接错索引）、`--probe300-ref` 的清单哈希比对（报告已列“probe300 的 SHA-256 一致”）。`verdict.D0` 在 C1 里只报告，并输出 P1–P3 的读数。不给 `--corpus-by-dataset` 时，D0 与第 12.2 节完全相同（原有单测不变、全部通过）。
7. 13.1 (b) 的题数是运行前写定的常数：HotpotQA 与 MuSiQue 的 train 与 #14 报的 FlashRAG 题数相同；2Wiki 按官方发布包写定，由 A 下载时核对。不符即停，不悄悄改数。
8. 不变：`steprag/`、`k1probe/`、`bka_probe.py`、`k1_t0.py`、`bm25_shim.py`、`bm25_check.py`、`n2probe/cover.py`、`n2probe/corpus.py`；probe300；读取器；BM25 参数；提示；T0 判据；D0 的规则与 M 门槛。本节的规则与门槛不随结果调整，不得为通过而放宽任何一条。

### 13.6 回传清单

只回传不含文字的文件。“不含文字”指不含段落正文、问题、草稿或答案；题号、段号、文件名与数值可以有。

| 文件 | 格式 | 含文字吗 | 回传 |
|---|---|---|---|
| `runs/c1/src.sha256.txt`（13.1 (d)） | 文本，每行 6 列 | 不含（文件名与数值） | 回传 |
| `runs/c1/build.<数据集>.dryrun.json` ×3（13.1 (e)） | ASCII JSON | 不含（键名、类型与计数；题号至多 5 个） | 回传 |
| `$STEPRAG_C1_DIR/corpus/<数据集>.build.json` ×3（与 `runs/c1/build.<数据集>.json` 内容相同） | ASCII JSON | 不含 | 回传 |
| `runs/c1/build.<数据集>.stderr.log` ×3 | 文本 | 不含（进度与计数） | 末 50 行 |
| `runs/c1/index.<数据集>.log` ×3 | 文本 | 不含正文，可能含路径 | 只抄索引文档数与耗时 |
| `runs/c1/bm25_check.<数据集>.txt` ×3 | 文本与 JSON | `n_mismatch` = 0 时不含；不为 0 时 `mismatch_samples` 含问题文字 | 只回传 `n`、`n_mismatch`、`gold_in_top5_rate` 与延迟 |
| `runs/c1/check_index.<数据集>.json` ×3 | ASCII JSON | 不含（计数与段号） | 回传 |
| `runs/c1/bka_smoke/0a.*.stdout.json` ×3、`runs/c1/k1t0_smoke.out.json`、`runs/c1/n2_smoke.out.json` | ASCII JSON | 不含 | 回传 |
| `runs/c1/bka/0a.*.stdout.json` ×12 | ASCII JSON | 不含（计数与耗时） | 回传 |
| `runs/c1/bka/0a.*.stderr.log` ×12 | 文本 | 不含正文（进度；报错时有报错信息） | 末 50 行 |
| `runs/c1/k1t0/t0.summary.json`、6 个 `t0.*.numeric.jsonl` | ASCII JSON、JSON Lines | 不含（题号、题型与数值标记） | 回传 |
| `runs/c1/n2/d0.summary.json`、6 个 `d0.*.numeric.jsonl` | ASCII JSON、JSON Lines | 不含（题号、类别与数值） | 回传 |
| `runs/c1/k1t0.stderr.log`、`runs/c1/n2.d0.stderr.log` | 文本 | 不含 | 末 50 行 |
| `gpu_mem.c1.csv` | CSV | 不含 | 每卡最大值与实际每卡进程数 |
| 旧设定的 `runs/n2/d0.summary.json`、`runs/n2/d1.summary.json`、`runs/k1t0/t0.summary.json`（还在才传；只读，不重跑） | ASCII JSON | 不含 | 回传：供逐题配对，也补上 #15 的原件 |
| `*.failed.json`（若有） | JSON | 有报错与调用栈，可能含路径 | 只抄报错一行，删去路径 |
| `corpus.jsonl`、官方源文件、BM25 索引、`runs/c1/bka/0a.*.jsonl`、`runs/c1/bka_smoke/0a.*.jsonl` | — | 含正文、草稿 | **不回传** |

另在回传正文里写明：单元测试的项数与跳过数；Python、torch、transformers、pyserini、Java 的版本与 GPU 型号；用了哪三个端口；各步的耗时（每个库的建库与建索引、冒烟、0a 的墙钟与 GPU 小时、T0、D0）；每一步通过或不通过、遇到的问题。

## 14. J1a：S1 下只测 H1（W1-1217-02；判据运行前写死；占卡的 14.3、14.4 要用户批准后才做）

### 14.0 来由、范围、授权与预算

- 来由：C1（#21）的结果是 T0-K1 不通过（U = 20.44 个百分点过线，但 P(avail | 非路由 ∧ 池中至少一个金标页) = 0.428 < 0.50），T0-K2 为 `j1b_eligible`（0.309 ≥ 0.30）。按 13.5 (b) 第 2 行（任一项通过），下一步是 S1 下的 J1。
- 本节只做 J1 中检验 H1 的部分，称 J1a。理由有两条。其一，K1 在 wiki-18（#14）与 C1（#21）下 T0-K1 都不通过，按第 11.6 节第 2–4 条，T0-K1 不通过时 J1 不论判为哪一种，K1 都出局，所以 K1 的 k1、rs、iso、sc 四个臂不跑。其二，K2 的逐页抽取臂（J1b）在第 11 节里没有写规格，要等 J1a 判为 `h1_pass`、K2 的查新也通过之后另开任务（14.6）。
- 做法：沿用第 11.4 节的 `tax_probe.py`（prep / run / stats）与 k1probe300（#14 已写出），只改两处：② 的难负例取自本数据集 C1 库（13.2）的 BM25 前 100，③ 的随机段从同一个库里抽。只读 c1、c2、c3、c4、rbm25 五个臂。判据为第 11.4 节 (g) 的 T1-1 至 T1-3，一字不改。
- 不做：K1 的四个臂、K2 的任何臂、J1b、确认集、任何训练；不重建 C1 的库与索引；不读、不改 `runs/c1/` 下 C1 已有的结果（0a、T0、D0）。
- 授权：14.1、14.2 只用 CPU，A 下令后可以先做。**14.3 冒烟与 14.4 正式运行要占卡（要暂停保活训练），必须等用户批准**；批准前只做到 14.2。（W1-1217-03：14.3 (a) 冒烟的 prep 只用 CPU，与 14.2 同样 A 下令后可做；占卡的是 14.3 (b)。）
- 顺序：14.1 → 14.2 prep（正式与冒烟两份，CPU）→ 关闭接口 → 暂停保活训练 → 14.3 冒烟（单卡）→ 14.4 正式（四卡）→ 恢复保活训练 → 14.5 统计（CPU）→ 14.8 回传。任何一步按 14.6 停下，就停在那里。**W1-1217-03 改**：冒烟的 prep 不在 14.2 做，改为 14.2 正式 prep → 关闭接口 → 14.3 (a)（CPU：重开接口、核对、冒烟 prep、与正式 prep 比对、关闭接口）→ 暂停保活训练 → 14.3 (b) 冒烟读取（单卡）→ 14.4 正式（四卡），其后不变。
- 预算（推算，未实测）：每个（题, 骨干）读 5 行：1 行只有金标段，4 行各约 20 段，一批读完，约 2–5 GPU 秒。1,800 个（题, 骨干）合计约 1–2.5 GPU 小时，从严不超过 3 GPU 小时；冒烟估算只报告，不设停止线（14.3）。四卡 8 个进程的墙钟约 20–40 分钟（含加载模型）；占卡窗口（冒烟加正式）约 1 小时。prep 每个数据集约 300 次 BM25 查询（取前 100），再扫一遍本数据集的库，推算每个数据集几分钟（未实测）。
- 退出码同第 11.4 节，另加一种：C1 的语料或接口核对不通过时，prep 以退出码 3 停下，不写任何文件，标准输出为 `{"status": "check_failed", ...}`（带核对结果）。

### 14.1 环境与输入

- 环境变量：`STEPRAG_DATA_DIR`、`STEPRAG_MODEL_DIR`（每个进程指向一个骨干的目录）、`STEPRAG_C1_DIR`（13.1 (a)）；`STEPRAG_INDEX_URL` 按数据集设（13.1 (a) 的三个接口，只有 prep 用）。`STEPRAG_CORPUS_DIR` 本节不用，C1 下 ③ 不读 wiki-18。
- 输入（都已在执行环境，不用下载）：
  - `$STEPRAG_DATA_DIR/<数据集>/train.jsonl`（FlashRAG 的 train，第 11.1 节的符号链接）；`qids/<数据集>_k1probe300.json`、`_k1tune100.json`、`_k1screen500.json`（第 11.2 节，#14 写出）；`demos/<数据集>.json`；两个读取器（与第 10.2 节相同的目录）。
  - `$STEPRAG_C1_DIR/corpus/<数据集>/corpus.jsonl` 与 `$STEPRAG_C1_DIR/corpus/<数据集>.build.json`（13.2 (b)）、`$STEPRAG_C1_DIR/bm25/<数据集>/`（13.2 (c)）。**不重建，不改动**；prep 会核对库的行数与 SHA-256 是否与建库记录相同。
- 检查（任何一步失败即停）：

```bash
python -m unittest discover -s tests -p "test_*.py"   # 预期：全部通过，当前 353 项（W1-1217-02 新增 tests/test_j1a.py 15 项）；无 torch 跳过 2 项，无 faiss 跳过 1 项
python scripts/tax_probe.py ids --dry-run > runs/c1/j1a.ids.dryrun.json   # 9 个已写清单都应为 exists_identical，k1confirm 为 not_written_stage2_only
```

  - `ids --dry-run` 打印的 9 个清单 SHA-256 随 14.8 回传，由 A 与 #14 回传的值逐个核对。有清单不是 `exists_identical`：停下回报，不要重写。
- 重开 C1 的三个 BM25 接口（W1-1217-02 决定 C1 做完后先关闭；索引不变，命令与 13.2 (c) 末三行相同，只换日志名），再逐个核对（与 13.2 (d) 同样三步，输出换新文件名，不覆盖 C1 的核对文件）：

```bash
STEPRAG_BM25_INDEX="$STEPRAG_C1_DIR/bm25/2wikimultihopqa" python scripts/bm25_shim.py --port 9211 > runs/c1/j1a.shim.2wikimultihopqa.log 2>&1 &
STEPRAG_BM25_INDEX="$STEPRAG_C1_DIR/bm25/hotpotqa" python scripts/bm25_shim.py --port 9212 > runs/c1/j1a.shim.hotpotqa.log 2>&1 &
STEPRAG_BM25_INDEX="$STEPRAG_C1_DIR/bm25/musique" python scripts/bm25_shim.py --port 9213 > runs/c1/j1a.shim.musique.log 2>&1 &
STEPRAG_INDEX_URL=http://localhost:9211/c1_2wikimultihopqa STEPRAG_BM25_INDEX="$STEPRAG_C1_DIR/bm25/2wikimultihopqa" python scripts/bm25_check.py --datasets 2wikimultihopqa > runs/c1/j1a.bm25_check.2wikimultihopqa.txt
STEPRAG_INDEX_URL=http://localhost:9211/c1_2wikimultihopqa python scripts/c1_corpus.py check-index --dataset 2wikimultihopqa > runs/c1/j1a.check_index.2wikimultihopqa.json
STEPRAG_INDEX_URL=http://localhost:9211/c1_2wikimultihopqa python scripts/check_env.py
# hotpotqa（9212，c1_hotpotqa）、musique（9213，c1_musique）同样各做一遍
```

  - 通过：`n_mismatch` = 0；`check-index` 退出码 0、`checks` 全为 true；`check_env` 为“通过”。三个数据集都通过才进 14.2。端口被占用时换别的空闲端口，回传时写明。

### 14.2 prep（CPU；每个数据集一次，接口按数据集设）

```bash
mkdir -p runs/c1/j1a
STEPRAG_INDEX_URL=http://localhost:9211/c1_2wikimultihopqa python scripts/tax_probe.py prep --datasets 2wikimultihopqa --corpus-by-dataset "$STEPRAG_C1_DIR/corpus" --arm-set h1 --out-dir runs/c1/j1a --dry-run
STEPRAG_INDEX_URL=http://localhost:9211/c1_2wikimultihopqa python scripts/tax_probe.py prep --datasets 2wikimultihopqa --corpus-by-dataset "$STEPRAG_C1_DIR/corpus" --arm-set h1 --out-dir runs/c1/j1a > runs/c1/j1a.prep.2wikimultihopqa.out.json 2> runs/c1/j1a.prep.2wikimultihopqa.stderr.log
STEPRAG_INDEX_URL=http://localhost:9212/c1_hotpotqa python scripts/tax_probe.py prep --datasets hotpotqa --corpus-by-dataset "$STEPRAG_C1_DIR/corpus" --arm-set h1 --out-dir runs/c1/j1a --dry-run
STEPRAG_INDEX_URL=http://localhost:9212/c1_hotpotqa python scripts/tax_probe.py prep --datasets hotpotqa --corpus-by-dataset "$STEPRAG_C1_DIR/corpus" --arm-set h1 --out-dir runs/c1/j1a > runs/c1/j1a.prep.hotpotqa.out.json 2> runs/c1/j1a.prep.hotpotqa.stderr.log
STEPRAG_INDEX_URL=http://localhost:9213/c1_musique python scripts/tax_probe.py prep --datasets musique --corpus-by-dataset "$STEPRAG_C1_DIR/corpus" --arm-set h1 --out-dir runs/c1/j1a --dry-run
STEPRAG_INDEX_URL=http://localhost:9213/c1_musique python scripts/tax_probe.py prep --datasets musique --corpus-by-dataset "$STEPRAG_C1_DIR/corpus" --arm-set h1 --out-dir runs/c1/j1a > runs/c1/j1a.prep.musique.out.json 2> runs/c1/j1a.prep.musique.stderr.log
```

- `--dry-run` 只读建库记录、核对清单与金标段落、打印 `rows_per_question`（应为 5）与库的预期行数，不检索、不扫库、不写文件。
- 与第 11.4 节 (b)(c) 的差别只有两处，其余（①、④、rbm25 的构造，金标位置与种子，局部 BM25 名次，过滤规则，每题 17 段负例，负例不足的题跳过，任一数据集跳过超过 5% 时以退出码 3 结束）都相同：
  1. ② 的难负例：问题在**本数据集 C1 库**上的 BM25 前 100，按第 11.4 节 (b) 的顺序过滤后取前 17。
  2. ③ 的随机段：从**本数据集 C1 库**的全部段落中抽（总段数取建库记录的 `corpus.lines`），每题 40 段，同样过滤后取前 17；种子规则不变，只是总体换成 C1 库。
- K1 的链照常建好写进 prep（只用于只报告的计数，run 不读）。
- 核对（实现检查；任一为 false 就不写文件，以退出码 3 停下回报）：

| 项 | 内容 |
|---|---|
| `corpus_check.lines_ok` | 本数据集的库的段数与建库记录相同 |
| `corpus_check.sha256_ok` | 本数据集的库的 SHA-256 与建库记录相同 |
| `index_check.ok` | BM25 返回的每个段号都在本数据集的库里，且正文与库里逐字相同（防止接错接口；与 13.4 的 `pool_ids_in_corpus_ok` 同一用意） |

- 预期：退出码 0；`runs/c1/j1a/prep.<数据集>.summary.json` 里 `setting` 为 `C1`、`arm_set` 为 `h1`、`guide` 为 `14.2`，`stop` 为 false，上表三项为 true，`index_check.n_hits` 约为 300 × 100，`n_ok` 接近 300。只报告：`neg_words_mean_only_report`（②、③ 负例段的平均词数，看两者长度是否相当）、`n_with_anchor` 等链的计数。
- 不覆盖：prep 的结果已存在时以退出码 2 停下（换 `--out-dir`，回传写明原因）。
- ~~冒烟用的 prep（14.3）也在这时做：上面三条正式命令各加 `--first 5`，`--out-dir` 换成 `runs/c1/j1a_smoke`，标准输出写到 `runs/c1/j1a_smoke.prep.<数据集>.out.json`。~~ **W1-1217-03 起作废**：冒烟的 prep 改按 14.3 (a) 做（每个数据集前 40 题，目录 `runs/c1/j1a_smoke40/`）；按原文做出的 `runs/c1/j1a_smoke/`（#22，musique 以退出码 3 停下）保留不动、不再使用。
- 正式与冒烟的 prep 都做完后，可以关掉三个接口（run 与 stats 不检索）。

### 14.3 冒烟（单卡，Qwen3-8B，每个数据集前 40 题，独立目录；W1-1217-03 改，登记见 (c)）

W1-1217-03 起，本节代替原 14.3 与 14.2 末条“冒烟用的 prep”。冒烟从每个数据集 k1probe300 的前 5 题改为前 40 题，目录改为 `runs/c1/j1a_smoke40/`。`scripts/tax_probe.py` 不改；判据、5% 停止规则、题集、读取器与 C1 的库都不改；14.4 正式运行不变。(a) 只用 CPU，A 下令后即可做；(b) 占卡，要用户批准并暂停保活训练。

#### (a) 冒烟的 prep（CPU；要三个接口；在暂停保活训练之前做）

```bash
# 0. 拉取含本节的提交后先跑单测（预期 360 项全部通过：W1-1217-03 新增 tests/test_j1a_smoke.py 7 项；有 torch 时只跳过 faiss 一项）
python -m unittest discover -s tests -p "test_*.py"
# 1. 重开三个接口（命令同 14.1，只换日志名）
STEPRAG_BM25_INDEX="$STEPRAG_C1_DIR/bm25/2wikimultihopqa" python scripts/bm25_shim.py --port 9211 > runs/c1/j1a_smoke40.shim.2wikimultihopqa.log 2>&1 &
STEPRAG_BM25_INDEX="$STEPRAG_C1_DIR/bm25/hotpotqa" python scripts/bm25_shim.py --port 9212 > runs/c1/j1a_smoke40.shim.hotpotqa.log 2>&1 &
STEPRAG_BM25_INDEX="$STEPRAG_C1_DIR/bm25/musique" python scripts/bm25_shim.py --port 9213 > runs/c1/j1a_smoke40.shim.musique.log 2>&1 &
# 2. 逐个核对（同 14.1 的三步；输出换新文件名，不覆盖 14.1 的文件）
STEPRAG_INDEX_URL=http://localhost:9211/c1_2wikimultihopqa STEPRAG_BM25_INDEX="$STEPRAG_C1_DIR/bm25/2wikimultihopqa" python scripts/bm25_check.py --datasets 2wikimultihopqa > runs/c1/j1a_smoke40.bm25_check.2wikimultihopqa.txt
STEPRAG_INDEX_URL=http://localhost:9211/c1_2wikimultihopqa python scripts/c1_corpus.py check-index --dataset 2wikimultihopqa > runs/c1/j1a_smoke40.check_index.2wikimultihopqa.json
STEPRAG_INDEX_URL=http://localhost:9211/c1_2wikimultihopqa python scripts/check_env.py
# hotpotqa（9212，c1_hotpotqa）、musique（9213，c1_musique）同样各做一遍
# 3. 冒烟的 prep：每个数据集 k1probe300 的前 40 题，新目录（旧目录 runs/c1/j1a_smoke/ 保留不动、不再使用）
mkdir -p runs/c1/j1a_smoke40
STEPRAG_INDEX_URL=http://localhost:9211/c1_2wikimultihopqa python scripts/tax_probe.py prep --datasets 2wikimultihopqa --corpus-by-dataset "$STEPRAG_C1_DIR/corpus" --arm-set h1 --first 40 --out-dir runs/c1/j1a_smoke40 > runs/c1/j1a_smoke40.prep.2wikimultihopqa.out.json 2> runs/c1/j1a_smoke40.prep.2wikimultihopqa.stderr.log
STEPRAG_INDEX_URL=http://localhost:9212/c1_hotpotqa python scripts/tax_probe.py prep --datasets hotpotqa --corpus-by-dataset "$STEPRAG_C1_DIR/corpus" --arm-set h1 --first 40 --out-dir runs/c1/j1a_smoke40 > runs/c1/j1a_smoke40.prep.hotpotqa.out.json 2> runs/c1/j1a_smoke40.prep.hotpotqa.stderr.log
STEPRAG_INDEX_URL=http://localhost:9213/c1_musique python scripts/tax_probe.py prep --datasets musique --corpus-by-dataset "$STEPRAG_C1_DIR/corpus" --arm-set h1 --first 40 --out-dir runs/c1/j1a_smoke40 > runs/c1/j1a_smoke40.prep.musique.out.json 2> runs/c1/j1a_smoke40.prep.musique.stderr.log
# 4. 与正式 prep 逐行比对（只读两份 prep；只打印数据集、冒烟的题数与 True/False，不打印正文）
python -c "L=lambda p: [l for l in open(p, encoding='utf-8') if l.strip()]; [print(d, len(s), len(s) > 0 and s == L('runs/c1/j1a/prep.%s.jsonl' % d)[:len(s)]) for d in ('2wikimultihopqa', 'hotpotqa', 'musique') for s in [L('runs/c1/j1a_smoke40/prep.%s.jsonl' % d)]]"
# 5. 关掉三个接口（(b)、14.4、14.5 都不检索）
```

- 通过（全部满足才进 (b)）：
  - 单测全部通过（360 项）。
  - 三个数据集：`n_mismatch` = 0；`check-index` 退出码 0、`checks` 全为 true；`check_env` 为“通过”。端口被占用时换别的空闲端口，回传时写明。
  - 第 3 步三条命令退出码都为 0；三个 `runs/c1/j1a_smoke40/prep.<数据集>.summary.json` 的 `first` 为 40、`n_list` 为 40、`stop` 为 false，`setting` 为 `C1`、`arm_set` 为 `h1`，`corpus_check.lines_ok`、`corpus_check.sha256_ok`、`index_check.ok` 都为 true，`index_check.n_hits` 约为 40 × 100。
- 预期（由 #22 回传的正式 prep 推出，见 (c) 第 2 条）：2wikimultihopqa 的 `n_ok` 为 40；hotpotqa 为 40 或 39（正式 prep 跳过的那 1 题在前 40 题里时为 39）；musique 为 39，`skipped` 为 `{"hard_short": 1}`（即 train_14800），`skip_share` 为 0.025。第 4 步打印三行，每行第二列等于该数据集的 `n_ok`，第三列为 `True`。
- 不通过：
  - 任一命令退出码不为 0（prep 为 3 是停止检查或 C1 核对不通过，为 2 是输入有误，例如目录里已有结果）：停下回报，不要换参数或目录重跑。这时还没有暂停保活训练，也没有占卡。
  - 第 4 步出现 `False`，或 `n_ok` 与上面的预期不同（退出码仍为 0、`stop` 仍为 false）：照常进 (b)，回传时写明是哪个数据集。只报告：正式运行只读 `runs/c1/j1a/` 的正式 prep，不受影响。

#### (b) 冒烟的读取与统计（单卡，Qwen3-8B；用户批准并暂停保活训练后）

```bash
M_QWEN=<Qwen3-8B 的目录>
for ds in 2wikimultihopqa hotpotqa musique; do
  CUDA_VISIBLE_DEVICES=0 STEPRAG_MODEL_DIR="$M_QWEN" python scripts/tax_probe.py run --dataset $ds --backbone Qwen3-8B \
    --first 40 --out-dir runs/c1/j1a_smoke40 > runs/c1/j1a_smoke40/run.$ds.out.json 2> runs/c1/j1a_smoke40/run.$ds.stderr.log
done
python scripts/tax_probe.py stats --first 40 --backbones Qwen3-8B --out-dir runs/c1/j1a_smoke40 > runs/c1/j1a_smoke40.stats.out.json
python -c "import json,glob; r=[json.loads(l) for f in glob.glob('runs/c1/j1a_smoke40/run.*.jsonl') for l in open(f) if l.strip()]; s=[x['seconds'] for x in r]; print(len(s), round(sum(s)/len(s),2), round(sum(s)/len(s)*1800/3600,2), max(x['gpu_peak_gib'] or 0 for x in r))"
```

- 最后一行只打印四个数：题数（三个数据集冒烟 prep 的 `n_ok` 之和，预期 118 或 119）、每题平均秒数、按 1,800 个（题, 骨干）推算的 GPU 小时、单进程显存峰值（GiB）。
- 通过：所有命令退出码 0；三个 `run.*.out.json` 的 `status` 为 `ok`、`arm_set` 为 `h1`、`rows_per_question_mean` 为 5、`n_done_this_run` 等于该数据集冒烟 prep 的 `n_ok`；stats 的 `guide` 为 `14.5`，判定为 `not_evaluated`（只跑了部分题），`incomplete` 为空列表。不通过即停止并报告。
- 墙钟与 GPU 小时不设停止线：推算值只报告，超过不停（用户指示，2026-12-17）。单进程显存峰值超过 35 GiB：14.4 改为每卡 1 个进程（只用 4 个槽位，作业顺序不变，墙钟约加倍）。这两条与原 14.3 相同。
- 冒烟的准确率等数字只用来确认流程跑通，不据此做任何决定，也不据此改任何东西（14.6）。

#### (c) 改动登记（W1-1217-03；在冒烟读取之前写定）

1. 原规格与新规格：

| 项 | 原规格（原 14.3 与 14.2 末条） | 新规格（本节） |
|---|---|---|
| 冒烟的题 | 每个数据集 k1probe300 的前 5 题（`--first 5`） | 前 40 题（`--first 40`） |
| 目录 | `runs/c1/j1a_smoke/` | `runs/c1/j1a_smoke40/`；旧目录保留不动，不再使用 |
| 冒烟 prep 的时点 | 14.2，与正式 prep 一起 | (a)：重开接口、按 14.1 核对之后；暂停保活训练之前 |
| 冒烟读取 | 单卡 Qwen3-8B，约 15 题 | 单卡 Qwen3-8B，118 或 119 题 |
| 通过与停止条件 | 原 14.3 | 原 14.3 全部保留；另加 (a) 的核对与逐行比对（比对只报告） |
| 代码 | — | 不改：`scripts/tax_probe.py` 与 W1-1217-02 的提交相同（md5 `02fa98f8…`）；只新增 `tests/test_j1a_smoke.py`（7 项） |

2. 理由：
   - 5% 停止规则（第 11.4 节 (b)、14.2；`tax_probe.py` 的 `MAX_SKIP_SHARE`）是按每个数据集 300 题定的。5 题时一题就是 20%：前 5 题里只要有一题负例不足，冒烟就停，与负例构造是否正常无关。#22 正是这样：musique 前 5 题中的 train_14800（清单下标 2）难负例不足 17 段；正式 300 题里也只跳过它一题（1/300），`stop` 为 false。
   - 冒烟的 prep 是正式 prep 的前缀：随机段按整份清单的长度与题在清单里的位置抽，难负例只取决于问题与本数据集的库，都与 `--first` 无关。所以冒烟跳过哪些题，正式 prep 已经定了。按 #22 回传的正式 prep，前 40 题里 2Wiki 跳过 0 题、HotpotQA 至多 1 题、MuSiQue 1 题，跳过比例至多 2.5%，是门槛的一半。`tests/test_j1a_smoke.py` 在合成数据上证明了前缀关系，(a) 第 4 步在执行环境再核一遍。
   - 为什么是 40：要让一题跳过也不触发规则，至少要 20 题；20 题时 1/20 恰为 5%（规则是“超过 5%”才停，能过，但没有余量）。40 题时每个数据集跳过 2 题也不停，也是厂内的建议。118–119 题比 15 题更能估准每题秒数与显存峰值，而 (b) 的两条决定（超过 4 GPU 小时即停、超过 35 GiB 改每卡 1 个进程）正依赖这两个数。
   - 不改代码：不加“冒烟时忽略停止规则”的开关，停止规则在冒烟与正式运行里原样生效；正式运行用的 `tax_probe.py` 就是做出正式 prep 的那一份。
3. 不采用的方案：
   - 冒烟专用的开关（#22 的 A1 后半）：要在正式运行之前改 `tax_probe.py`，多出一条绕过停止规则的路径；改冒烟题数已能解决，不需要。
   - 用 `--ids` 指定 5 题（#22 的 A2）：`tax_probe.py` 没有 `--ids`，要改代码；而且是看到哪一题被跳过之后再挑题。
   - 不做冒烟、直接正式运行（#22 的 A3）：违反 14.0 的顺序。
   - `--first 20`：恰在门槛上，见第 2 条。
4. 改动时点：2026-12-16，W1-1217-03。正式 prep（14.2）已做完并通过；按原规格做的冒烟 prep 在 musique 上以退出码 3 停下（#22）。此时还没有任何读取，没有占卡，没有暂停保活训练，没有看到任何模型输出。
5. 对正式运行的影响：没有。正式 prep（`runs/c1/j1a/`）不重做；14.4 的命令不变；14.5 只读 `runs/c1/j1a/`；判据 T1-1 至 T1-3、5% 停止规则、题集、读取器、C1 的库与索引、代码都不变。冒烟只决定两件运行上的事（是否超过 4 GPU 小时、每卡几个进程），判定为 `not_evaluated`，不进入判定。
6. 预算（推算，未实测）：冒烟读取 118–119 个（题, 骨干），每个约 2–5 GPU 秒，加 3 次加载模型，单卡墙钟约 5–13 分钟（原规格约 2–4 分钟）；占卡窗口（冒烟加正式）仍约 1 小时。(a) 只用 CPU：重开接口与核对几分钟；三次 prep 各检索 40 题、扫一遍本数据集的库，推算各一两分钟。
7. 文件：`runs/c1/j1a_smoke40/` 的 prep 与 run 文件（含段落正文与生成文字）同 14.6 末条，留在执行环境，不要删除，不回传。旧目录 `runs/c1/j1a_smoke/`（只有 prep，#22）也保留不动。
8. 指南的改动：本节整节改写；14.0 的“授权”“顺序”两条、14.2 末条“冒烟用的 prep”、14.8 的冒烟两处只加指向本节的说明；其余各节一字不改。原 14.3 的原文见提交 e30bbe6（W1-1217-02）。

### 14.4 正式运行（四卡；用户批准并暂停保活训练后）

```bash
M_LLAMA=<Llama-3.1-8B-Instruct 的目录>; M_QWEN=<Qwen3-8B 的目录>
JOBS=(); for ds in 2wikimultihopqa hotpotqa musique; do for bb in Llama-3.1-8B-Instruct Qwen3-8B; do
  for k in 1 2 3 4; do JOBS+=("$ds $bb $k"); done; done; done
for s in 0 1 2 3 4 5 6 7; do (
  for j in $(seq $s 8 23); do
    set -- ${JOBS[$j]}; if [ "$2" = Qwen3-8B ]; then md="$M_QWEN"; else md="$M_LLAMA"; fi
    CUDA_VISIBLE_DEVICES=$((s / 2)) STEPRAG_MODEL_DIR="$md" python scripts/tax_probe.py run --dataset $1 --backbone $2 \
      --shard $3/4 --out-dir runs/c1/j1a --stop-file runs/STOP > runs/c1/j1a/run.$1.$2.s$3of4.out.json 2> runs/c1/j1a/run.$1.$2.s$3of4.stderr.log || break
  done ) &
done; wait
```

- 四卡分配（与第 11.4 节 (h) 相同）：8 个槽位，每卡 2 个进程，槽位 s 用第 s ÷ 2 号卡（取整）；6 格 × 4 片 = 24 个作业，每个作业 75 题，槽位 s 依次做第 s、s + 8、s + 16 个作业。按上面的作业顺序，0、1 号卡跑 Llama-3.1-8B-Instruct，2、3 号卡跑 Qwen3-8B，每个槽位依次做 2Wiki、HotpotQA、MuSiQue 各一片。
- 运行期间采样显存：`nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 10 > gpu_mem.j1a.csv`。
- 中断后续跑：同一命令加 `--resume`。出错的进程写 `*.failed.json` 并以退出码 1 停下，该槽位后面的作业不再启动，其余槽位继续；先回报，不要改代码重跑。`runs/STOP` 存在时做完当前题即停。
- 全部作业结束（或停下）后，告知用户恢复保活训练。

### 14.5 统计与判定（CPU）

```bash
python scripts/tax_probe.py stats --out-dir runs/c1/j1a --dry-run      # 照常计算并打印，不写文件
python scripts/tax_probe.py stats --out-dir runs/c1/j1a > runs/c1/j1a.stats.out.json 2> runs/c1/j1a.stats.stderr.log
```

- 输出：`runs/c1/j1a/j1.summary.json`（纯 ASCII；`guide` 为 `14.5`，`setting` 为 `C1`，`arm_set` 为 `h1`）与 6 个 `j1.<数据集>.<骨干>.numeric.jsonl`（每题一行，只有题号与数值）。已存在时拒绝覆盖（只完整运行一次）。臂的集合从 prep 的摘要读；三个数据集的 prep 登记的 `arm_set` 或 `setting` 不一致时以退出码 2 停下。
- 记号（合并口径：三个数据集、两个骨干的全部（题, 骨干）放在一起；主口径 strict_line EM，副口径 strict_line 包含式）：τ = acc(①) − acc(②)；ρ(④) = (acc(④) − acc(②)) / τ；随机税占比 = (acc(①) − acc(③)) / τ。
- **判据（与第 11.4 节 (g) 的 T1-1 至 T1-3 一字不改；写死在 `k1probe/stats.py` 的 `h1_checks` 与常量 `TAX_MIN_PP`、`POS_MAX_RECOVERY`、`LEN_MAX_SHARE`）**：

| 编号 | 条件 | 不满足时 |
|---|---|---|
| T1-1 问题存在 | τ ≥ 5.0 个百分点，且包含式 τ > 0 | H1 不成立 |
| T1-2 不是位置 | ρ(④) < 0.70（两种口径都要） | H1 不成立 |
| T1-3 不是长度 | 随机税占比 < 0.70（两种口径都要） | H1 不成立 |

- 判定：三条都满足为 `h1_pass`，任一条不满足为 `h1_fail`。只在完整运行（三个数据集、两个骨干、全部题、未用 `--first`、prep 未停）时给出，否则为 `not_evaluated`。门槛比较只留 1e-9 的浮点容差。
- 实现检查（与第 11.4 节 (g) 相同）：τ 在 strict_line EM、包含式、strict EM、legacy EM 四种口径下不得一正一负，否则判定记 `implementation_check_failed`；run 的每题读取必须与 prep 的计划逐行相同（每题 5 行），否则以退出码 2 停下。
- 只报告：各臂准确率（acc(①) 是读取上限）、ρ(rbm25)；τ、ρ(④)、随机税占比、ρ(rbm25) 的 95% 自助区间（按数据集分层、两个骨干按题配对，B = 2000，种子固定；判定与第 11.4 节一样只看点估计）；按数据集与骨干分列的结果；各数据集各臂的平均提示长度（`report_only.prompt_tokens_mean_by_dataset`，看 ② ③ 是否等长）；答案标记出现 ≥ 2 次的行的比例（超过 5% 时注明）；锚点与链的计数。

### 14.6 结论分支与停止规则（写死）

| 判定 | 结论 | 下一步 |
|---|---|---|
| `h1_fail` | H1 在 S1 下不成立：税不到 5 个百分点，或主要来自位置或长度。K1、K2 共享 H1，一同出局（第 11.6 节）。工作一的方法线整体收尾，不再改设定 | 回传；落点由 A 与用户定 |
| `h1_pass` | 只说明 H1 在 S1 下成立。K1 仍出局（T0-K1，第 11.6 节第 4 条）。K2 的两个前提（T0-K2 与 H1）都成立，但 K2 本身还没测 | J1b：A 先完成 K2 的查新（14.7 第 2 条）；没有致命重合，再另开任务写 K2-mini 的规格（逐页抽取臂、对照臂、判据、预算），报用户批准。J1b 用本节 prep 的同一批上下文与 ①–④、rbm25 的读取结果，不重跑这五个臂 |
| `implementation_check_failed` 或 `not_evaluated` | 不下结论 | 停下回报，不改规则重跑 |

- 任何时候出现 `runs/STOP`、退出码 1 或 3：停下回报。
- 每一步只完整运行一次；结果文件已存在时脚本拒绝覆盖；不得看了结果再改判据、题集、负例规则或参数后重跑。
- 不推翻已有结论：K1、K2 在 wiki-18 下的否定，K1 在 C1 下的否定，GMST、D-1、StepRead、出处闸门、查询创新与 N2 的否定都不变。
- `runs/c1/j1a/` 与 `runs/c1/j1a_smoke/` 的 prep 与 run 文件（含段落正文与生成文字）留在执行环境，J1b 要用，不要删除。

### 14.7 改动登记（相对第 11.4–11.6 节与 13.5 (b)；运行前写定）

1. **J1 拆成 J1a 与 J1b。** 13.5 (b) 第 2 行写“下一步是 S1 下的 J1 税探针（推算约 20 GPU 小时）”。K1 在 wiki-18 与 C1 下 T0-K1 都不通过，按第 11.6 节第 2–4 条已经出局，所以 K1 的四个臂（iso 每段一行，k1、rs、sc 各若干行）不跑。H1 是 K1、K2 的共同前提，W1-1215-02 报告的 R3 要求先测前提；J1a 只测 H1，约 1–3 GPU 小时。K2 的逐页抽取臂在第 11.4 节里只登记为条件触发的 J1b，没有写规格，要先查新、再写规格，所以放到 J1b。
2. **查新。** 13.5 (b) 写“先核完 12 篇查新”。那 12 篇是 K1 的近邻（W1-1215-03 回执第 8 条），K1 出局后不再需要。改为查 K2 的近邻，在 J1b 之前完成：W1-1215-02 报告附录 B 第 32–38 条（Neural Databases 两篇、Evaporate、LOTUS、Binder、Decomposed Prompting、StructRAG、Self-Ask），加上该报告第 3.2 节提到的 Self-RAG 与 RobustRAG，以及 A 检索到的 2025–2026 年新工作。J1a 不依赖查新：它只测读取器的税从哪里来，不主张任何方法。
3. **② 的难负例**改从本数据集 C1 库的 BM25 前 100 取（第 11.4 节为 wiki-18 的 BM25 前 100）。过滤规则与条数不变。
4. **③ 的随机段**改从本数据集的 C1 库抽（第 11.4 节为 wiki-18 的 21,015,324 段）。种子规则与条数不变。理由：② ③ 出自同一个库，段落体裁与长度分布才可比。若 ③ 仍取 wiki-18 的 100 词切块，而 ② 取数据集自带段落，两者体裁不同，③ 的段落可能一看就无关，税偏小，T1-3 偏松。代价：C1 库题材集中（例如 2Wiki 多为电影与人物），随机段可能带一点同类干扰，随机税占比偏大，T1-3 偏严。偏严可以接受。两臂的平均词数与平均提示长度只报告（14.2、14.5）。
5. C1 下 prep 每次只做一个数据集（接口按数据集分开）；新增两项核对（库的行数与 SHA-256；BM25 返回的段号与正文都在本库里），不通过即停、不写文件。都是核对，不是判据。
6. 只读五个单读臂；自助区间改为 τ、ρ(④)、随机税占比、ρ(rbm25)，只报告，判定与第 11.4 节一样只看点估计。判定只有 `h1_pass` 与 `h1_fail` 两种：第 11.4 节的 `k1_fail`、`k1_pass` 要用 K1 的臂，本节不跑这些臂。
7. 新增只报告量：run 每行记提示的 token 数（`n_prompt`）；stats 报各臂的平均提示长度；prep 报 ②、③ 负例的平均词数。不给 `--corpus-by-dataset` 与 `--arm-set` 时，`tax_probe.py` 的行为与第 11.4 节相同（摘要另记 `setting` 为 `wiki18`、`arm_set` 为 `all`）；原有单测不变、全部通过。
8. 不变：k1probe300 及其 SHA-256（#14）；金标段落的读法（FlashRAG train 的 metadata）；N_NEG = 17、BM25 前 100、每题预抽 40 段、过滤规则、金标位置与种子；局部 BM25 名次；提示 `context_pieces`、示例、成批生成规则（192 token、停止与收尾）；计分（主口径 strict_line EM，副口径包含式）；T1-1 至 T1-3 的门槛；合并口径；只完整运行一次。不为通过而放宽任何一条。
9. 数据：HotpotQA 的 C1 库由 FlashRAG train 的 context 与官方 distractor 包 dev 的 context 建成（决策记录草稿 DL-1217-01；13.1 (b) 表中 hotpotqa 的 dev 行与 13.5 (c) 第 1 条按该条更正，第 13 节原文不改）。本节直接用 C1 建好的库，不重建。
10. C1 的三个 BM25 接口：W1-1217-02 决定 C1 做完后先关闭，库与索引保留在本地盘；本节 14.1 重开并重新核对，14.2 做完后再关。

### 14.8 回传清单

只回传不含文字的文件（“不含文字”的含义同 13.6）。

| 文件 | 格式 | 含文字吗 | 回传 |
|---|---|---|---|
| 单元测试的项数与跳过数；`runs/c1/j1a.ids.dryrun.json` | 文本、ASCII JSON | 不含（题数与哈希） | 回传 |
| `runs/c1/j1a.bm25_check.<数据集>.txt` ×3 | 文本与 JSON | `n_mismatch` = 0 时不含 | 只回传 `n`、`n_mismatch`、`gold_in_top5_rate` 与延迟 |
| `runs/c1/j1a.check_index.<数据集>.json` ×3 | ASCII JSON | 不含 | 回传 |
| `runs/c1/j1a/prep.<数据集>.summary.json` ×3、`runs/c1/j1a.prep.*.out.json` ×3、`.stderr.log` 末 50 行 | ASCII JSON、文本 | 不含 | 回传 |
| 冒烟（W1-1217-03 改，见 14.3）：单测项数与跳过数；`runs/c1/j1a_smoke40.bm25_check.<数据集>.txt` ×3（只回传 `n`、`n_mismatch`、`gold_in_top5_rate` 与延迟）、`runs/c1/j1a_smoke40.check_index.<数据集>.json` ×3；`runs/c1/j1a_smoke40/prep.*.summary.json` ×3、`runs/c1/j1a_smoke40.prep.*.out.json` ×3 与 `.stderr.log` 末 50 行；14.3 (a) 第 4 步的三行输出；`runs/c1/j1a_smoke40/run.*.out.json` ×3、`runs/c1/j1a_smoke40.stats.out.json`、14.3 (b) 最后一行的输出 | ASCII JSON、文本 | 不含 | 回传 |
| 正式：`runs/c1/j1a/run.*.out.json` ×24、`.stderr.log` 末 50 行 | ASCII JSON、文本 | 不含 | 回传 |
| `runs/c1/j1a/j1.summary.json`、6 个 `j1.*.numeric.jsonl`、`runs/c1/j1a.stats.stderr.log` 末 50 行 | ASCII JSON、JSON Lines、文本 | 不含（题号与数值） | 回传 |
| `gpu_mem.j1a.csv` | CSV | 不含 | 每卡最大值与实际每卡进程数 |
| `*.failed.json`（若有） | JSON | 有报错与调用栈，可能含路径 | 只抄报错一行，删去路径 |
| `prep.*.jsonl`、`run.*.jsonl`（`runs/c1/j1a/`、`runs/c1/j1a_smoke40/` 与 `runs/c1/j1a_smoke/`） | — | 含段落正文与生成文字 | **不回传**，留在执行环境（J1b 要用） |

另在回传正文里写明：用了哪三个端口；各步的墙钟（接口核对、prep、冒烟、正式、stats）与 GPU 小时；实际每卡进程数；保活训练暂停与恢复的时间；每一步通过或不通过、遇到的问题。

## 15. J1b：S1 下检验 K2-mini（逐页隔离抽取 + 精确连接）能否收回税（W1-1217-04 规格，W1-1217-05 定稿并实现；判据运行前写死；格式试跑、冒烟与正式运行都用四卡；显卡由厂内 agent 自行安排，保活训练可随时暂停，不需用户逐次批准）

### 15.0 来由、状态、前置条件、授权与预算

- 来由：J1a 判为 `h1_pass`（#23：τ = 9.58 个百分点，ρ(④) = 0.291，随机税占比 0.488）；T0-K2 为 `j1b_eligible`（#21：P(exact_joinable | 非路由) = 519 / 1678 = 0.309）。按 14.6 第 2 行，下一步是 J1b。K2 的查新（W1-1217-04，报告 `reports/J1B_K2_NOVELTY_SPEC_W1-1217-04.md`）没有发现致命重合：DocSage（2603.11798）机理重合，但设定不同；SAG（2606.15971）设定几乎相同，但机理只部分重合。
- **状态（W1-1217-05）。** 15.10 的六项已经定下：用户授权 B 决定，理由写在 15.10。15.1–15.6 的代码与单测已经写完，等 A 提交：
  - `scripts/k2_probe.py`：子命令 check、fmt、fmtstats、run、sck、stats（W1-1217-06 另加只报告的 fmtsets）；
  - `scripts/k2_t0_sens.py`：15.1；
  - `k1probe/k2.py`：计划文法、抽取行、跨度核验、连接、算子、提示模板与示例的读法；
  - `k1probe/k2stats.py`：margin、自助法、T2 判据与判定、sc 的 k；
  - `k1probe/batchgen.py`：加可选的停止串参数，不给时与原来逐位相同；
  - `demos/k2_plan.json`、`demos/k2_extract.json` 与登记文件 `demos/k2_demos.sha256.json`；
  - 单测 `tests/test_k2_rules.py`（30 项）与 `tests/test_k2_probe.py`（15 项）。全套 405 项，跳过 3 项（本机没有 torch 与 faiss，是原有的跳过），Python 3.10 与 3.13 都通过，含卫生测试。
- **状态（W1-1217-06）。** 格式试跑第 1 轮判 `revise`（#24）。按 15.4 (c) 只依据第 1 轮的格式计数改了一次：计划指令 `PLAN_HEAD` 与计划示例（2Wiki、HotpotQA 各加 1 条），抽取侧不改；新的 SHA-256 与改动理由登记在 15.4 (d)。另加只报告的子命令 `fmtsets`（15.4 (e)，CPU）与 1 项单测：全套 406 项，跳过 3 项。等 A 提交。
- **状态（W1-1217-07）。** #25 的 `fmtsets` 显示第 1 轮的题集与计划文法冲突：2Wiki 30 / 30、HotpotQA 21 / 30 是路由题（布尔题），k1tune100 里 2Wiki 没有合格题。用户授权 B 决定：第 2 轮先更正题集，改为 k1tune100 中合格的前 30 题，不足时从三份 train 清单之外的合格题按 hkey 顺序补足（2Wiki 全部来自后者）。登记、理由与偏差分析见 15.4 (f)。改了 `scripts/k2_probe.py` 的题集选取（另加 `fmtsets --round`）与 `tests/test_k2_probe.py`（新增 5 项）：全套 411 项，跳过 3 项（本机）。判据与门槛、示例与模板都不改。等 A 提交。
- 实现以本节为准。执行中发现本节与代码不一致，停下回报；不得在执行环境里改代码、示例或规则。
- 前置条件（SR-RAG 核验已由用户于 2026-12-17 豁免，见 15.11；其余条件仍适用）：
  1. SR-RAG（ACL Findings 2026）：A 补下全文，B 核对没有致命重合。**未核验**：W1-1217-05 时只有 ACL Anthology 的页面与 PDF 链接，没有全文。若有致命重合，J1b 不做，方法线收尾。另一篇 “Query Symbolically or Retrieve Semantically?”（arXiv 2605.27164，EMNLP Findings 2026）已在 W1-1217-05 核对：不致命，只在 (c)“用外部结构做跨页连接”上部分重合，写作时要引用并说明区别（15.10 第 3 条）。
  2. A 提交 W1-1217-05 的改动；执行环境拉取后，单测全部通过（项数与跳过数照实回传）。
  3. 15.1 已做完并回传。它只报告，不决定做不做 J1b（15.10 第 4 条）。
  4. 厂内 agent 按 15.7 的预算自行安排显卡；占卡期间暂停保活训练（可随时暂停，见 CLAUDE.md 第 6 条）。
- 做法：五个新臂 k2、k2cat、k2free、sc、iso，都在 J1a 正式 prep（`runs/c1/j1a/prep.<数据集>.jsonl`）的 ② 上下文上运行；两个骨干，共 1,796 个（题, 骨干）。①–④ 与 rbm25 的读取取自 J1a 的 run 文件，不重跑；τ 与 ρ 的分母沿用 J1a。
- 不做：不重跑 J1a 的五个臂；不改 `runs/c1/` 下已有的任何文件（C1 的 0a、T0、D0 与 J1a）。15.1 只读 T0 的汇总与 numeric 文件，15.2 只读 J1a 的 prep、run、numeric 与汇总。不重建 C1 的库与索引；不检索（J1b 不要 BM25 接口）；不训练；不用 k1screen500 与确认集。
- 授权：15.1、15.5 (a) 的 check 与各步的统计只用 CPU，A 提交后下令即可做。15.4 (c) 格式试跑、15.5 (b) 冒烟与 15.5 (c) 正式运行要占卡，由厂内 agent 自行安排（不需用户批准），但须满足上面的前置条件。**这三步都用四卡**（同 14.4：8 个槽位，每卡 2 个进程，两个骨干同时跑），不得改用单卡；单进程显存峰值超过 35 GiB 时改为每卡 1 个进程（15.5 (b)），仍用四卡。
- 顺序：
  1. A 提交 → 执行环境跑单测 → 15.1（CPU）→ 回传。
  2. 满足前置条件后，厂内暂停保活训练 → 15.4 (c) 格式试跑第 1 轮（四卡）→ fmtstats。
  3. 第 1 轮结论为 `freeze` 时，在同一个占卡窗口里接着做：15.5 (a) check（CPU）→ 15.5 (b) 冒烟（四卡）→ 冒烟的 stats 与 sck（CPU）→ 15.5 (c) 正式运行（四卡）→ 恢复保活训练 → 15.6 统计（CPU）→ 15.11 回传。
  4. 第 1 轮结论为 `revise` 时：恢复保活训练，回传第 1 轮摘要；B 另开任务改示例（W1-1217-06 已改，见 15.4 (d)）。A 提交后，执行环境先跑单测与 15.4 (e) 的 `fmtsets`（CPU，只报告）并回传；第 2 轮等 A 的指示再开占卡窗口（A 据 15.4 (e) 的结果定第 2 轮的题集是否照旧；W1-1217-07 已定为更正，见 15.4 (f)：A 提交后，执行环境先跑单测与 15.4 (f) 的 CPU 核对并回传，核对通过后由厂内自行安排第 2 轮）。第 2 轮结论为 `freeze_round2` 时，在同一窗口接着做第 3 步；为 `freeze_round1` 时，恢复保活训练，等 A 把示例退回第 1 轮的版本并提交，再做第 3 步；为 `stop` 时停下回报。
  5. 任何一步按 15.8 停下，就停在那里。
- 预算见 15.7（按四卡重估）：格式试跑每轮推算 0.1–0.3 GPU 小时，墙钟 5–10 分钟；冒烟约 1.2 GPU 小时，墙钟 10–25 分钟；正式运行 7–13 GPU 小时，点估计约 9，墙钟约 1–1.5 小时。冒烟外推只报告，不设停止线（15.11）。

### 15.1 零 GPU 的敏感性计数：按原来源重算 T0-K2 的合并值（CPU；占卡之前做）

**(a) 为什么要做。** T0-K2 的合并值为 519 / 1678 = 0.309。门槛 0.30 对应 0.30 × 1678 = 503.4 个题次，现有 519 个，只高约 15.6 个：再少 16 个，就不到 0.30。C1 的 HotpotQA 库按 DL-1217-01 改用官方 distractor 包 dev 的 `context`。原来源是 FlashRAG dev 的 `metadata.context`，即 `$STEPRAG_DATA_DIR/hotpotqa/questions.jsonl`；按原来源，probe300 有 47 题缺金标标题（改前在库 547 / 598，改后 598 / 598）。exact_joinable 要求全部金标页都在池中（`k1probe/chains.py` 的 `exact_joinable`），所以按原来源，这 47 题不可能 exact_joinable。只要这 47 题在两个骨干下约 94 个题次里有 16 个及以上 exact_joinable，按原来源算的合并值就低于 0.30。可能的范围：X 在 0 与 Y（Y ≤ 94）之间，所以 S_a 在 (519 − 94) / 1678 = 0.253 与 519 / 1678 = 0.309 之间。按 HotpotQA 两格的 exact_joinable 率（0.451、0.462）粗算，约有 40 个，S_a 约为 0.285。这些都是推算，未实测：本地没有 T0 的逐题文件。

**(b) 题集 Q47。** 用建库的同一段代码求：`n2probe/c1.py` 的 `build_corpus`，`sink = None`，不写文件。源文件取 FlashRAG 的 `hotpotqa/train.jsonl` 与原来源 `hotpotqa/questions.jsonl`，`wanted` 取 probe300 的金标标题，读法与规范化同 `c1_corpus.py build`。Q47 = probe300 中至少有一个金标标题不在 `found` 里的题。
- 实现检查：两个源文件的题数与 C1 建库时相同（train 90,447、dev 7,405）；`n_gold_titles_found` 为 547；|Q47| 为 47（#18、DL-1217-01）。不符即停（退出码 3），回传这几个数，不往下算。
- 只报告：改用 T0 的规范化（对源文件里的原始标题直接 `normalize_answer`，不先合并空白，也不跳过正文为空的段）时，Q47 是否不变；有差别时两种都报，S_a、S_b 也各算一遍。

**(c) 计数。** 只读 `runs/c1/k1t0/t0.summary.json` 与 6 个 `t0.<数据集>.<骨干>.numeric.jsonl`。先核对：6 个文件中非路由题次之和为 1,678，exact_joinable 之和为 519，逐格与 `t0.summary.json` 相同，不符即停（退出码 3）。再算：

| 量 | 定义 |
|---|---|
| Y | Q47 在两个骨干下的非路由题次数 |
| X | 这 Y 个题次里，C1 T0 中 exact_joinable 为 true 的个数（按骨干分列） |
| S_a（主） | (519 − X) / 1678：按原来源，Q47 不可能 exact_joinable，其余题次不变 |
| S_b（副） | (519 − X) / (1678 − Y)：把 Q47 排除在外 |
| 逐骨干 | 两个骨干各自的 S_a 与 S_b（分子、分母取该骨干三个数据集之和） |
| 另报 | X 至少要多大，S_a 才低于 0.30 |

输出只有计数与比例（ASCII JSON），不含题目文字与题号。

**(d) 局限。** 这是一阶近似。按原来源，HotpotQA 库中 dev 部分的段落也不同：P0（BM25 前 3）会变；0a 的草稿 d = Single(q, P0) 要 GPU 重写；池子也会跟着变（第 10.2 节）。所以 Q47 以外的题次也可能变化，本计数不重算它们。要精确重算，就得在原来源上重建库并重跑 0a，要占卡，本节不做。

**(e) 用法（写死；W1-1217-05 定）。**
- 只报告，不改 T0-K2 已登记的判定 `j1b_eligible`。理由有二：DL-1217-01 依据 #18 的证据，在 C1 建库之前就已获批（#21 第一节第 1 条），不是看到 T0 之后做的改动；原来源缺金标页，与 K2 本身无关。
- S_a 不论高低，J1b 都照做；S_a 与 S_b 写进报告与论文。S_a < 0.30 时，如实写明“T0-K2 的通过依赖 DL-1217-01 的来源改动”。理由见 15.10 第 4 条。

**(f) 命令。**

```bash
python scripts/k2_t0_sens.py --t0-dir runs/c1/k1t0 --train "$STEPRAG_DATA_DIR/hotpotqa/train.jsonl" \
  --dev-orig "$STEPRAG_DATA_DIR/hotpotqa/questions.jsonl" --dry-run
python scripts/k2_t0_sens.py --t0-dir runs/c1/k1t0 --train "$STEPRAG_DATA_DIR/hotpotqa/train.jsonl" \
  --dev-orig "$STEPRAG_DATA_DIR/hotpotqa/questions.jsonl" --out runs/c1/j1b/k2_t0_sens.json > runs/c1/j1b.k2_t0_sens.out.json
```

- 推算 CPU 几分钟：HotpotQA 的 train 与 dev 各读一遍，与 13.2 (b) 建库相当，但不写库。结果已存在时拒绝覆盖。
- 退出码：0 正常；2 输入有误或结果已存在；3 实现检查或 T0 的核对不通过，停下回报。

### 15.2 输入与复用

- J1a 的正式 prep：`runs/c1/j1a/prep.<数据集>.jsonl`，n_ok 为 300 / 299 / 299。每题用到的字段：
  - `question`、`qid`、`dataset`、`golden_answers`；
  - `c1`（用来取金标标题）；
  - `c2`（金标 + 17 段难负例，格式 `"标题"\n正文`）与 `c2_gold`；
  - `ranks`（局部 BM25 名次）、`iso_w`、`anchor_masks`。
- J1a 的正式 run：`runs/c1/j1a/run.<数据集>.<骨干>.s<k>of4.jsonl` ×24，内容是 ①–④、rbm25 五行的生成文字。stats 读它们算 ①–④ 与 rbm25 的准确率；k2、k2cat、k2free 不输出时，取其中 ② 的结果。另读 6 个 `j1.<数据集>.<骨干>.numeric.jsonl` 与 `j1.summary.json`，用来核对重算的结果。
- 冒烟用 J1a 正式 prep 与 run 的前 40 条记录（`--first 40`），三个数据集、两个骨干，共 240 个（题, 骨干）。不再用 `runs/c1/j1a_smoke40/`：那里只有 Qwen3-8B，而冒烟改用与正式运行相同的四卡布局，两个骨干都要量。
- 骨干与示例：两个读取器与 J1a 相同。读取器臂（k2free、sc、iso）用 J1a 的 `demos/<数据集>.json` 与 `context_pieces`；k2 的计划与抽取用 15.4 的新示例。
- 只读核对（实现检查）：check 不加 `--dry-run` 时，把 J1a 的 37 个文件（6 个 prep 文件、24 个 run 分片、6 个 numeric 文件与 `j1.summary.json`）的 SHA-256 写进 `<输出目录>/j1a_sha256.json`；run 开始前核对本数据集的两个 prep 文件；stats 再算一遍，必须与之相同。J1b 的题集必须与 J1a 的 1,796 个（题, 骨干）逐个相同。
- 输出目录：`runs/c1/j1b/`（正式）、`runs/c1/j1b_smoke/`（冒烟）、`runs/c1/j1b_fmt/`（格式试跑）。已有结果时拒绝覆盖。

### 15.3 臂：输入、读取方式与输出

五个新臂都用 J1a 的 ② 上下文。记 n = ② 的段数 = 金标段数 + 17，为 19–21。

| 臂 | 读取方式 | 每个（题, 骨干）的行数 | 输出 | 不输出时 |
|---|---|---|---|---|
| k2（方法） | 计划 1 行，只看问题；计划有效时逐页抽取 n 行，每行只读 ② 的一段与计划里的关系，彼此隔离 | 计划有效时 1 + n，无效时 1 | 按 (b)–(f) 的规则给出答案，或不输出 | 取 ② 的读取结果（J1a） |
| k2cat（隔离消融） | 用 k2 的计划；计划有效时抽取 1 行，读拼接后的整个 ②（顺序同 ②，段前标 [i]） | 计划有效时 1，无效时 0 | 用同一套核验、连接与算子给出答案，或不输出 | 取 ② 的结果 |
| k2free（连接消融） | 用 k2 的计划与 k2 核验过的行；读取器读 1 行，上下文只有这些行 | 0 或 1 | 读取器的答案 | 计划无效或核验后没有行时，取 ② 的结果 |
| sc（算力对照） | ② 全文以温度 0.7 读 k 行，每行一个种子 | k（冒烟 5；正式取 sck 定的 k，5–20，见 15.5 (b)） | 计票结果 | 并列或没有有效票时，取 ② 的结果 |
| iso（只隔离、不连接） | ② 的每段单读（REPLUG / RobustRAG 式） | n | 计票结果 | 同上 |

行数澄清（W1-1217-05）：计划无效时，k2 不抽取，k2cat 与 k2free 都不读。所以 k2 的行数是 1 + n 或 1，k2cat 是 1 或 0。W1-1217-04 草稿的表里写的 1 + n 与 1，是计划有效时的行数。stats 按这一规则逐题核对（15.6）。

**(a) 计划 Parse(q)。** k2 读这一行，k2cat 与 k2free 共用它的结果。提示为计划示例（每个数据集 7 条）之后接 `Question: <问题>\nPlan:\n`，不给任何段落。输出文法：

```
#1 = <问题中的实体> | <关系>
#2 = #1 | <关系>
...
Return: #k
Return: earlier #i #j      （later、more、less 同理；两个步号之间用空格，不加逗号）
```

- 每一步的主语，要么是问题里原样出现的实体串（不区分大小写，整词），要么是前面的某一步 `#j`。步号从 1 起连续。关系为 1–6 个词，规范化后不能为空（例如只写一个冠词），也不得含 `|`、`#`、`;`。至多 6 步，每条链至多 4 步（MuSiQue 至多 4 跳）。空行忽略。
- `Return: #k` 输出第 k 步的值。`earlier`、`later` 比较两步的值（日期），`more`、`less` 比较两步的值（数），输出胜出一侧链头的问题实体，写法按问题原文。i 与 j 必须是两条不同链的末步（不被其他步引用），两条链的链头实体规范化后也不同。`Return` 必须是最后一行。
- 只求 `Return` 用到的步及其祖先，其余的步不求值。
- k1probe300 不含布尔题（第 11.2 节的合格条件），所以不设 yes / no 算子。文法以外的输出一律算计划无效，原因按 `k1probe/k2.py` 的 `PLAN_REASONS` 记录，只报告。
- 计划无效时，k2、k2cat 不输出，k2free 不读，三者都取 ② 的结果。

**(b) 逐页抽取 Extract(p, R)。** k2 的 n 行，彼此隔离。R 为计划中各步关系的集合：规范化后相同的算一种，按首次出现的顺序排列，写法取第一次出现的。每行的输入只有三样：抽取示例；一段 p，即原样取自 ② 的 `"标题"\n正文`；R。不给问题，不给草稿，不给其他段。提示为抽取示例之后接 `Passage:\n<p>\nRelations: <r1>; <r2>; ...\nRows:\n`。输出为每行一条 `主语 | 关系 | 值`，或者只写 `NONE`。主语写本段标题，或本段正文里原样出现的另一个实体。恰好三栏且每栏非空的行算合乎格式，其余只计数。

**(c) 跨度核验。** 由程序做，不用模型。一条抽取行按下列顺序检查，第一条不满足的就是它的丢弃原因（`DROP_REASONS`，按原因分列报告）：
1. relation：关系与 R 中的某一项规范化后相同；
2. value：值规范化后非空，原文至多 12 个词；
3. value_span：值规范化后作为整词序列出现在本段的规范化全文里（`chains.contains_norm`，与 T0 同一判定）；
4. subject：主语规范化后等于本段的完整标题或实体（`chains.title_of`、`entity_of`），或作为整词序列出现在本段全文里；
5. duplicate：与本段已经留下的某一行规范化后完全相同（W1-1217-05 细化：重复行不占名额）；
6. cap：一段至多留 2 × |R| 行，超出的按输出顺序截掉。

**(d) 连接。** 按计划逐步求值。第 s 步的主语记为 S，关系记为 r。S 是问题实体时取其原文；S 为 `#j` 时取第 j 步的值。
- 候选行：所有核验过、关系为 r、主语与 S 匹配的行，来自哪一段都可以。“匹配”指两边规范化后相同，或者两边都去掉结尾的括号消歧（`chains.entity_of`）后再规范化，结果相同。
- 候选行的值规范化后恰好只有一种时，这一步的值就是它，写法取 ② 中最靠前那一段的原文。没有候选行记 `no_row`，值有两种以上记 `ambiguous`，两种情况都不输出。
- 同名多页不另设规则：各页给出的值只要不同，就落入 `ambiguous`。这与 T0 中精确度 1 的连边同一用意。

**(e) 确定性算子。**
- 日期：从值中取（年，月，日）。识别的写法依次为 `4 March 1945`、`March 4, 1945`（日后可带 st、nd、rd、th）、`March 1945`、`1945`（3–4 位年份）；月份可写全称或缩写；取第一种能匹配的写法的第一处。含 BC 或 BCE 的值不识别。先比年；年相同时，两边都有月才比月，日同理。比不出（含两边相同）时不输出，记 `undecidable`。
- 数：取值中的第一个数，允许千分位逗号、小数点与正负号，紧跟 thousand、million、billion 时乘上去。任一边取不到数，或两边相等时，不输出，记 `undecidable`。

**(f) 输出与退回。** 每一步都有核验过的跨度，并且最后一步（或算子）的结果唯一时，k2 才输出答案，否则不输出。输出的答案写成 `So the answer is <答案>.`，与读取器臂走同一个 `score_all`；单测在三个数据集上核对，这样计分与直接比较答案的 EM 相同。不输出的题取 ② 的结果。覆盖率 = 输出答案的（题, 骨干）数 ÷ 全部（题, 骨干）数。

**(g) k2cat。** 用 k2 的同一个计划。抽取改为一行：提示为拼接版抽取示例之后接 `Passages:\n[1] <段 1>\n[2] <段 2>\n...Relations: <R>\nRows:\n`，② 的顺序与写法同 `context_pieces`，即 `[i] "标题"\n正文`。输出每行一条 `[i] 主语 | 关系 | 值`；`NONE` 行可以不写 [i]。[i] 越界的行丢弃（`index`）。核验时以第 i 段为“本段”，每段各自封顶，规则同 (c)；连接、算子、输出与退回同 (d)–(f)。**至多 1,344 个新 token**（= 64 × 21，与 k2 一题逐页抽取的总上限相同；W1-1217-05 由草稿的 192 改来，理由见 15.9 第 4 条），撞上限的比例只报告。它与 k2 只差隔离还是拼接：模式、核验、连接与算子都相同。

**(h) k2free。** 用读取器的同一提示 `context_pieces(demo, 段, 问题)` 与同一示例。这里的“段”由 k2 核验过的行组成：按来源页在 ② 中的顺序，每页一段，写成 `"标题"\n主语 | 关系 | 值`，每条一行。生成规则同 J1a：192 token，停止串与收尾不变。只在计划有效、且至少有一条核验过的行时才读；不读时也写一条记录（行为空，写明原因），以便逐题核对。它与 k2 只差程序连接还是读取器自由组合：抽取与核验完全相同。

**(i) sc。** 与第 11.4 节 (d) 的 sc 相同：读 ② 全文，温度 `SC_TEMPERATURE` = 0.7，第 j 行的种子 = `seed_of("sc", 数据集, 题号) + j`；只是行数由 m 改为 k。计票同第 11.4 节 (f)：等权；有效票要求答案作为整词序列出现在 ② 里；唯一最高票胜出；并列或没有有效票时退回 ②。

**(j) iso。** 与第 11.4 节 (d)(f) 的 iso 一字不改：② 的每段单读，权重取 prep 的 `iso_w` = 1 / (60 + 名次)，计票规则同上。yes / no 票要求该段覆盖至少 2 个锚点。

**(k) 生成设置。**
- 计划、逐页抽取与 k2cat 用 `batch_generate`，关掉收尾（`final_tokens = 0`）。新 token 上限：计划 96，逐页抽取 64，k2cat 1,344。停止串：计划为空行与 `\nQuestion:`；逐页抽取为空行、`\nPassage:` 与 `\nQuestion:`；k2cat 为空行、`\nPassages:` 与 `\nQuestion:`。
- `batch_generate` 新加可选参数 `stop_strings`：给出时在最早出现的停止串处截断；不给时与原来逐位相同。单测在参考会话上核对：给 `("\nQuestion:",)` 与不给结果相同，所以 J1a 的五个臂与第 11.4 节的九个臂不受影响；给空串报错。
- 读取器臂（k2free、sc、iso）的生成规则与 J1a 完全相同。
- 成批：按块（`--block`，默认 24 题）逐臂成批，可以跨题。短行（计划、逐页抽取、iso、k2free）一批至多 24 行（`--row-chunk`），长行（sc、k2cat）一批至多 8 行（`--long-chunk`）。每条记录写该臂按行数分摊的 GPU 秒与单进程显存峰值，只报告，另用来定 sc 的 k（15.5 (b)）。
- 中断后续跑：加 `--resume`，按臂、按题跳过已写的题；中断时写了一半的最后一行先补上换行（这一行算坏行，该题重做）。`--stop-file` 指定的文件存在时，做完当前块的当前臂即停，状态为 `stopped`。出错时写 `<结果文件>.failed.json`，退出码 1。

### 15.4 示例、提示与格式试跑（运行前写定）

**(a) 示例（W1-1217-05 已写定）。**
- `demos/k2_plan.json`：链式与比较式都有。第 1 轮每个数据集 7 个计划；第 2 轮（W1-1217-06）2Wiki 与 HotpotQA 各加 1 个，为 8、8、7 个，见 (d)。
- `demos/k2_extract.json`：逐页抽取 6 段，含 `NONE` 的例子；另有拼接版 3 组，供 k2cat 用。
- 示例由 B 手写，用虚构的实体，不取自任何数据集，也不调用任何模型。原因有二：B 离线看不到 train；k1confirm 取自 dev。
- 读入时逐条核对：计划必须合乎 15.3 (a) 的文法，抽取行必须通过 15.3 (c) 的核验，不合就报错，不运行。
- 两个示例文件与提示模板的 SHA-256 登记在 `demos/k2_demos.sha256.json`。模板的哈希由 `k2.template_sha256()` 算，涵盖三段指令、提示各段的写法、停止串与 token 上限。登记值：
  - 第 2 轮（W1-1217-06，现行；改动见 (d)）：
    - `k2_plan.json`：`89ae726d1daf56f7e40f5ad6d3124eae82990ad95339ef0d677f3ef40b8acc81`
    - `k2_extract.json`：`b09673051d0aba62ab1cbd99544fa7f8fc5e964cfaa7c6b375b381405185fa71`（未改）
    - 模板：`761e2961a05e25f3aebdc52d2d6e9d6197e9a16fda1b2789c8bfe582ecd789e5`
  - 第 1 轮（W1-1217-05；登记文件里留在 `round1_W1-1217-05` 下，退回时用）：
    - `k2_plan.json`：`315764fa4cf6c794bbcdac1483cee54d91d35e78785e29067aa4a86ba391fef3`
    - `k2_extract.json`：`b09673051d0aba62ab1cbd99544fa7f8fc5e964cfaa7c6b375b381405185fa71`
    - 模板：`1ef0f4e46484fa9f1449fdfc4e3d7dd762d35b98b25d372dde6ebb2dd33a1165`
- 哈希写进 fmt、run 的每条记录与 stats 的摘要。不符时：check 判不通过，fmt 与 run 拒绝运行，stats 判 `implementation_check_failed`。

**(b) 提示模板与单测。** 计划、抽取、拼接抽取三种提示模板写在 `k1probe/k2.py`（`PLAN_HEAD`、`EXTRACT_HEAD`、`CAT_HEAD` 及各段写法）。单测用合成数据，覆盖：计划文法的每一种无效原因；抽取行（编号与不编号、`NONE`、截断的行）；跨度核验的每一种丢弃原因与 2 × |R| 封顶；连接（链式、`no_row`、同名多页落入 `ambiguous`、括号消歧、取最靠前那段的写法）；四个算子与 `undecidable`；日期与数的各种写法；答案计分；示例与登记；k2stats 的判据与判定；停止串；以及用假模型走通 check、fmt、fmtstats、run、sck、stats 与 15.1 的全流程；fmtsets（W1-1217-06）的合格分类、交叉计数、只读与输出不含题号和文字；第 2 轮的题集（W1-1217-07，(f)）：取法与定义逐个相同、不碰 k1probe300 与 k1screen500、MuSiQue 与第 1 轮相同、fmtstats 核对 `fmt_set`、`fmtsets --round 2`。

**(c) 格式试跑（W1-1217-05 定：做；四卡，两个骨干；厂内自行安排显卡）。**
- 题：k1tune100（train；第 11.2 节定为第 1 阶段调参用，与 k1probe300 不相交），每个数据集前 30 题，两个骨干，共 180 个（题, 骨干）。这是第 1 轮的题集；第 2 轮起改为 (f) 的题集（W1-1217-07），题数与骨干不变。
- 段落只取 train，不碰 k1probe300 与 C1 的库：2Wiki、HotpotQA 用本题 `metadata.context` 的全部段落（源文件顺序，至多 21 段）；MuSiQue（FlashRAG 版 train 只有支撑段）用本题的金标段，再按清单顺序取后面各题的金标段（标题不重复）补到 10 段，按种子打乱。写法同 ②。第 2 轮的“清单”见 (f)。
- 只跑计划、逐页抽取与 k2cat 三个臂，不跑读取器，不计分。
- 格式量（每个骨干合并三个数据集）：
  - 计划有效率 = 计划有效的题数 ÷ 题数；
  - 逐页抽取的格式合规率 = （`NONE` 行 + 合乎格式的三元组行）÷（非空行 + 空输出）；k2cat 同样算，只报告；
  - 只报告：计划无效的原因分布、核验后留下的比例、撞上限的比例。
- 本轮结论（写死，`fmt_decision`）：
  - 第 1 轮：两个骨干的计划有效率都 ≥ 0.80，并且逐页抽取的格式合规率都 ≥ 0.90，为 `freeze`（冻结示例，进冒烟）；否则为 `revise`。
  - `revise` 时，B 只依据第 1 轮摘要里的格式计数（计划无效的原因、格式不合的计数），改一次示例或指令措辞；登记新的 SHA-256 与改动理由，A 提交后做第 2 轮。不看准确率与覆盖率，也不看段落与生成文字。（第 1 轮判 `revise`，W1-1217-06 已改，登记见 (d)；第 2 轮之前先做 (e)。）
  - 第 2 轮：两个骨干中较低的计划有效率 < 0.50 时为 `stop`，停下回报，不进冒烟；否则冻结两轮中“较低的计划有效率”更高的那一轮的示例（相同时取第 2 轮），记为 `freeze_round1` 或 `freeze_round2`。（两轮的题集不同，这条规则的读法见 (f)；规则本身不改。）
  - 至多两轮。准确率与覆盖率不算，也不看。
- 命令（四卡；第 2 轮把 `R=1` 改成 `R=2`，并先做 (f) 的 CPU 核对）：

```bash
M_LLAMA=<Llama-3.1-8B-Instruct 的目录>; M_QWEN=<Qwen3-8B 的目录>; R=1
mkdir -p runs/c1/j1b_fmt
JOBS=(); for ds in 2wikimultihopqa hotpotqa musique; do for bb in Llama-3.1-8B-Instruct Qwen3-8B; do
  for k in 1 2 3 4; do JOBS+=("$ds $bb $k"); done; done; done
for s in 0 1 2 3 4 5 6 7; do (
  for j in $(seq $s 8 23); do
    set -- ${JOBS[$j]}; if [ "$2" = Qwen3-8B ]; then md="$M_QWEN"; else md="$M_LLAMA"; fi
    CUDA_VISIBLE_DEVICES=$((s / 2)) STEPRAG_MODEL_DIR="$md" python scripts/k2_probe.py fmt --round $R --dataset $1 --backbone $2 \
      --shard $3/4 --out-dir runs/c1/j1b_fmt --stop-file runs/STOP \
      > runs/c1/j1b_fmt/fmt.r$R.$1.$2.s$3of4.out.json 2> runs/c1/j1b_fmt/fmt.r$R.$1.$2.s$3of4.stderr.log || break
  done ) &
done; wait
python scripts/k2_probe.py fmtstats --round $R --out-dir runs/c1/j1b_fmt > runs/c1/j1b_fmt.r$R.out.json
```

- 分卡同 14.4：槽位 s 用第 s ÷ 2 号卡，0、1 号卡跑 Llama-3.1-8B-Instruct，2、3 号卡跑 Qwen3-8B；每个作业 7–8 题。
- 通过条件：24 个作业的退出码都是 0，`status` 为 `ok`；fmtstats 写出 `runs/c1/j1b_fmt/fmt.r<轮>.summary.json`，按其中 `decision` 走 15.0 的顺序。
- 推算每轮 0.1–0.3 GPU 小时，墙钟 5–10 分钟（含加载模型）。

**(d) 第 1 轮判 `revise` 后的改动登记（W1-1217-06；只依据第 1 轮摘要的格式计数）。**
- 依据：#24 回传的第 1 轮摘要（24 个作业退出码都是 0，结论 `revise`）。只用了下表的格式计数。没有看准确率与覆盖率（本来就不算），没有看段落、题目文字与生成文字，也没有用正式数据或结果挑示例。

| 数据集 | 骨干 | 计划有效（/30） | 计划无效的原因 | 逐页抽取合规率 |
|---|---|---|---|---|
| 2wikimultihopqa | Llama | 6 | bad_line 24 | 0.974 |
| 2wikimultihopqa | Qwen3 | 0 | bad_line 30 | —（没有有效计划，未抽取） |
| hotpotqa | Llama | 12 | bad_line 14、relation_words 2、step_number 1、relation_chars 1 | 0.962 |
| hotpotqa | Qwen3 | 9 | bad_line 18、chain_too_long 1、subject_not_in_question 1、relation_words 1 | 0.987 |
| musique | Llama | 27 | chain_too_long 2、subject_not_in_question 1 | 0.973 |
| musique | Qwen3 | 23 | relation_chars 4、subject_not_in_question 2、chain_too_long 1 | 0.994 |

  合并：计划有效率 0.500（Llama）、0.356（Qwen3），门槛 0.80，都不过；逐页抽取合规率 0.971、0.992，门槛 0.90，都过；k2cat 合规率 0.985、0.990（只报告）。
- 读法：
  1. 抽取侧各格都 ≥ 0.96，所以抽取示例、`EXTRACT_HEAD` 与 `CAT_HEAD` 都不改。
  2. `bad_line` 是主因，只出在示例与题型含比较式的 2Wiki、HotpotQA；MuSiQue 的示例与题目都是链式，两个骨干都是 0。可见 `#k = 主语 | 关系` 与 `Return: #k` 这两种行，两个 8B 模型都写得出。`bad_line` 记的是 `Return` 之前、既不合步骤行也不合两种 `Return` 行的行，例如：解释性文字；比较词不在 earlier、later、more、less 之内（例如照抄问题里的 older、first、younger），或首字母大写；两个步号之间加逗号；行尾加句号；把比较写成没有 `|` 的步骤行。第 1 轮的指令没有要求“只写计划行”，也没有写明比较词只能是这四个小写词，以及问题里的说法怎样对应。
  3. 其余原因每格 1–4 个，第 1 轮的指令都没有写到：`relation_chars`（关系里有 `|`、`#` 或 `;`，例如一行写了三栏，或几步写在一行）；`relation_words`；`chain_too_long`（每条链至多 4 步）；`subject_not_in_question`（主语须照抄问题）；`step_number`（步号须连续）。
  4. 另见 (e)：第 1 轮的题集里可能有不少布尔题，而计划文法按设计写不出布尔题的计划。本次改动不针对布尔题，(e) 的结果也不用来再改示例。
- 改动（只此一次）：
  1. `k1probe/k2.py` 的 `PLAN_HEAD` 改写，全文见代码。新增的要求：只写计划行，不写解释、注记与答案；每步一行，步号 #1、#2、#3 依次连续，只有一个 `|`；主语照抄问题中的实体，或前面的某一步 `#j`；关系为 1–6 个词的短语，不含 `|`、`#`、`;`；至多 6 步，每条链至多 4 步；比较词只能是 earlier、later、more、less 四个小写词之一，日期用 earlier 与 later（first、older 对 earlier；last、younger、more recent 对 later），数用 more 与 less（larger、longer、higher 对 more；fewer、smaller、shorter 对 less）；两个步号以空格分隔，其后不写别的。计划文法与解析（`parse_plan`）一字不改。
  2. `demos/k2_plan.json`：2Wiki 加 1 条，“Who is younger, Sela Marrow or Ivo Penhallow?”，两步各取 date of birth，`Return: later #1 #2`；HotpotQA 加 1 条，“Which album was released more recently, Salt Atlas or The Hum of Wires?”，两步各取 release date，`Return: later #1 #2`。两条都放在倒数第二条的位置。理由：第 1 轮这两个数据集的单步比较示例共 5 条，用 earlier 的 4 条、用 more 的 1 条；later 只出现在 2Wiki 一条 4 步的桥接比较里。新加的两条示范：问题里的比较说法与算子词不同时（younger、more recently），也只写 later。仍是虚构实体，B 手写，没有调用模型。其余示例与 MuSiQue 的 7 条都不变；三个数据集现为 8、8、7 条。
  3. 不改的部分：抽取示例、`EXTRACT_HEAD`、`CAT_HEAD`、提示各段的写法、停止串与 token 上限；计划文法、核验、连接与算子；判据与门槛（0.80、0.90、0.50）及至多两轮的规则；题集（k1tune100 每个数据集前 30 题；第 2 轮的题集后由 W1-1217-07 更正，见 (f)）；第 1 轮的结果文件。
- 厂内在 #24 里的建议（只依据计数，仅作参考）：“更严格的只写 `#k = 主语 | 关系`、不写解释的指令”已采纳；“单步计划与 `Return: earlier/later` 的示例”，第 1 轮已有用 earlier 的 4 条，本次补了用 later 的 2 条；“只输出一行的最小示例”不合文法（计划至少要有一步和一行 `Return`），没有采纳，改用“只写计划行”的指令。
- 登记值见 (a)。哈希写进第 2 轮的每条记录；fmtstats 要求同一轮只有一种哈希。
- 第 2 轮判 `freeze_round1` 时的退回（按 (f) 的读法，第 1 轮较低的计划有效率 0.356 < 0.50，第 2 轮不会判 `freeze_round1`；本条留作记录）：恢复提交 6701b98 中的 `demos/k2_plan.json` 与 `demos/k2_demos.sha256.json`，以及 `k1probe/k2.py` 的 `PLAN_HEAD`（该文件若在 W1-1217-06 之后没有别的改动，可以整份取回 6701b98 的版本）。退回后 `k2.demo_hashes()` 须与 (a) 的第 1 轮登记值逐项相同，单测 `test_demos_load_and_registered` 会核对。

**(e) 格式试跑题集的核对（只报告；W1-1217-06 加；CPU）。**
- 来由（推算，未实测）：k1tune100 是“k1probe300 之外、有答案的题（含路由题），按同一顺序取前 100”（第 11.2 节；`k1probe/data.py` 的 `train_sets`）。k1probe300 按 hkey 顺序取走了前 300 个合格题，所以 k1tune100 的开头，正是排在第 300 个合格题之前、有答案但不合格的那些题，主要是冻结路由判为布尔题的题。这类题约有 300 × r ÷ (1 − r) 个，r 为有答案的题中不合格的比例。按 #12 中 probe300（dev，均匀抽样，未按合格条件筛）的路由题数 35、25、1（每个数据集 300 题），推算 k1tune100 开头约有 40、27、1 个这样的题。照此，2Wiki 的前 30 题可能全是这类题，HotpotQA 的前 30 题大半是。train 与 dev 的比例未必相同，这只是推算。
- 影响：计划文法按设计不设 yes / no 算子（15.3 (a)），J1b 的题集 k1probe300 也不含路由题。布尔题写不出合乎文法的计划，是设计如此，与示例好坏无关。若推算属实：第 1 轮 2Wiki、HotpotQA 的 `bad_line` 多半出自这些题，与“MuSiQue 为 0”的分布相合；第 2 轮的计划有效率也会受它限制，可能因此判 `stop`，而这并不反映 k2 在 k1probe300 上能否写出计划。
- 命令（CPU；A 提交后、第 2 轮之前；推算几分钟，要把三个 train 各读一遍）：

```bash
python scripts/k2_probe.py fmtsets --out-dir runs/c1/j1b_fmt > runs/c1/j1b_fmt.sets.out.json
python scripts/k2_probe.py fmtsets --out-dir runs/c1/j1b_fmt --first 100 > runs/c1/j1b_fmt.sets100.out.json
```

- 输出：每个数据集，格式试跑所用的前 30 题（第二条为 k1tune100 全部 100 题）按第 11.2 节合格条件（与建 k1probe300 同一判定 `probe_eligibility`）的原因计数（`ok`、`routed` 等）；`runs/c1/j1b_fmt` 里已有的各轮、各骨干，另给“合格原因 × 计划无效原因”的交叉计数（第二条里第 31–100 题记为 `absent`；W1-1217-07 起只看 `--round` 指定的那一轮，默认第 1 轮，因为第 2 轮的题集不同）。只有计数，不含题号与文字；只读，不写文件。第二条只用来看 k1tune100 里合格的题够不够 30 个。W1-1217-07 起另打印题集的来源、SHA-256 与段数，见 (f)。
- 用法：只报告，不改判据、门槛与任何结果文件，也不用来再改示例。第 2 轮照原题集做，还是先更正题集（例如改为“k1tune100 中合格的前 30 题”），由 A 定，需要时 A 转用户定。更正题集要改代码与本节，算新的改动登记，由 B 另开任务实现。**W1-1217-07 已定：更正，见 (f)。** `fmtsets` 另加 `--round`：默认 1，即本节的用法与输出；`--round 2` 见 (f)。

**(f) 第 2 轮的题集更正（W1-1217-07 登记；2026-12-18，第 2 轮运行之前；用户授权 B 决定）。**
- **依据（#25，只有计数）。** (e) 的两条 `fmtsets`：第 1 轮的 30 题按第 11.2 节合格条件，2Wiki 为 routed 30，HotpotQA 为 routed 21、ok 9，MuSiQue 为 ok 30；k1tune100 全部 100 题，2Wiki 为 routed 100、ok 0，HotpotQA 为 routed 27、ok 73，MuSiQue 为 ok 100。交叉计数：2Wiki 的 `bad_line`（Llama 24、Qwen3 30）与 HotpotQA 的 `bad_line`（14、18）全部落在 routed 题上。#25 回报时第 2 轮尚未运行。
- **原规格（W1-1217-05，(c)）：** 两轮都用 k1tune100 每个数据集的前 30 题。
- **新规格（第 2 轮起；规则名 `eligible_first`）：** 每个数据集按下列顺序取前 30 题。
  1. k1tune100 中合格的题（第 11.2 节的合格条件，与建 k1probe300 同一判定 `probe_eligibility`），按清单顺序；
  2. 不足 30 题时，再取 train 中不在 k1probe300、k1tune100、k1screen500 里的合格题，按 hkey("W1-1215-03-train") 升序补足。
  - 按 #25 的计数：2Wiki 的 30 题全部来自第 2 步；HotpotQA 为 k1tune100 中合格的前 30 题，含第 1 轮的 9 个合格题；MuSiQue 就是第 1 轮的 30 题。
  - 段落的取法不变（(c)）。MuSiQue 补段用的“清单”：第 1 步够 30 题时为第 1 步的全部题，否则为补足后的 30 题。MuSiQue 的 100 题都合格，所以它的题、段落与打乱的种子都与第 1 轮相同。
- **为什么不照原题集做。** 冻结路由把路由题判为布尔题，交给闭卷答案，所以 J1b 的题集 k1probe300 不含它们（第 11.2 节）；计划文法也按设计不设 yes / no 算子（15.3 (a)）。原题集每个骨干 90 题，其中 51 题是路由题（2Wiki 30、HotpotQA 21）。它们多数写不出合乎文法的计划；写出了，也多半是把是非题写成比较或链式，例如把“X 是否早于 Y”写成 `Return: earlier #1 #2`，输出的是实体而不是 yes / no。合格题只有 39 题，占 0.433：即使合格题全部写出有效计划，计划有效率要到 0.50，还得在路由题上写出至少 6 个合乎文法的计划；第 1 轮 Qwen3 在路由题上只写出 2 个。所以照原题集，第 2 轮的 `stop` 线主要衡量题集的构成，而不是 k2 能否为 J1b 的题写出计划。
- **2Wiki 的来源，以及为什么不引入新的偏差。**
  1. 挑题只依据三项：冻结的 hkey 顺序（盐 `W1-1215-03-train`，2026-12-15 随提交 767a87f 写入代码，早于任何 K2 运行，与题目内容无关）；第 11.2 节的合格条件（冻结路由与金标段落是否齐全，与建 k1probe300 用同一个函数）；不与三份 train 清单重叠。不用准确率、覆盖率、段落内容、题目文字（路由规则之外）与生成文字，也不看第 1 轮的结果。规则是确定的，不经人工挑选；B 离线看不到 train。
  2. 与 k1probe300 是同一个总体：k1probe300 是 hkey 顺序上的前 300 个合格题，新来源是同一顺序上 k1screen500 之后的合格题。hkey 是伪随机排列，两者都是同一合格总体的可交换样本。原题集的开头反而不是：那是第 300 个合格题之前剩下的不合格题（(e)）。
  3. 不重叠、未用过：不碰 k1probe300（J1b 的题集）、k1screen500（第 1 阶段筛选用；15.0 写明 J1b 不用）与 k1tune100；k1confirm、第 10.2 节的 probe300 与各 eval 清单都在 dev，与 train 不相交。按第 11–15 节的记录，这些题此前没有作为题目用于任何运行：第 0 阶段的 T0 与 J1a 只用了 k1probe300，格式试跑第 1 轮只用了 k1tune100。
  4. 规则的主体在看到计数之前就已写下：W1-1217-06（提交 59944f9）的 (e) 已把“k1tune100 中合格的前 30 题”列为更正的候选。本次只加第 2 步，因为 2Wiki 在 k1tune100 里没有合格题；第 2 步同样只按 hkey 顺序取，不看内容。
  5. 第 2 轮是最后一轮，只判 `stop` 或冻结；第 2 轮的输出不再用来改示例或指令（(c)：至多两轮），所以这些题不会把信息带回示例。
- **为什么不用 k1screen500（#25 提到的选项之一）。** 15.0 写明 J1b 不用 k1screen500；它留给第 1 阶段筛选，在格式试跑里先用掉一部分，会污染之后的筛选集。从它之后取，分布相同，又不碰它。
- **两轮怎样比较。** 两轮的题集不同，两轮的计划有效率不能直接比。但第 1 轮较低的计划有效率为 0.356，低于 0.50：第 2 轮不判 `stop` 时，较低的计划有效率至少为 0.50，必然高于 0.356，只能判 `freeze_round2`；低于 0.50 时判 `stop`。所以不论题集是否更正，`freeze_round1` 都不会出现；比较规则（`fmt_decision`）一字不改，也不在新题集上重测第 1 轮的示例。fmtstats 的第 2 轮摘要另记两轮各自的题集规则与第 2 轮各数据集的题集哈希（`sets`）。
- **不改的部分：** 判据与门槛（0.80、0.90、0.50）及至多两轮；示例与模板（第 2 轮用 (a) 登记的 W1-1217-06 版本）；计划文法、核验、连接与算子；段落的取法；第 1 轮的结果文件与摘要；k1probe300 与 J1a；第 2 轮的四卡命令（同 (c)，`R=2`）。
- **实现（`scripts/k2_probe.py`）：**
  - `fmt --round 2` 按新规格取题；`fmt --round 1` 不变。train 只读一遍：三份清单之外的题先算 hkey，用有界堆只留 hkey 最小的 30 个合格题（结果与“全部判合格、排序后取前 30 个”相同，单测按后者核对）。合格题不足 30 个，或有题建不出问题与段落时，报错停下（退出码 2），不跳过。
  - fmt 的每条记录加 `fmt_set`：规则名、本数据集题集的 SHA-256（对按顺序排列的题号清单，写法同第 11.2 节的清单文件）与题数。fmtstats 第 2 轮核对：每条记录都带 `fmt_set`，规则为 `eligible_first`，同一数据集的三个臂与两个骨干只有一种，题数与记录相同；不符即报错（退出码 2）。W1-1217-07 之前的代码不写 `fmt_set`，用它跑的第 2 轮会在这里停下。
  - `fmtsets --round 2` 打印第 2 轮的题集：合格分类、来源（`k1tune100` 与 `outside_lists` 各几题）、k1tune100 全部 100 题的合格分类、与第 1 轮重合的题数、SHA-256、段数，以及与 k1probe300 题面相同的题数（只报告，不用来挑题）；交叉计数只看该轮的结果。只读，不写文件，不含题号与文字。
  - 单测 5 项（`tests/test_k2_probe.py`）：取法与定义逐个相同（有界堆满与不满两种情形）、不碰 k1probe300 与 k1screen500、合格题不足时报错、第 1 轮不变；k1tune100 没有合格题时全部取自清单之外；MuSiQue 的题与段落与第 1 轮相同；fmtstats 的 `fmt_set` 核对；`fmtsets --round 2`。在临时副本里故意改错 7 处（第 2 轮照旧取 k1tune100 的前 30 题、不排除 k1screen500、不判合格、hkey 取降序、fmtstats 不核对、有界堆的比较写反、MuSiQue 的补段清单截短），都能抓到。全套 411 项。
- **CPU 核对（A 提交后、第 2 轮之前；厂内照做并回传）：**

```bash
python -m unittest discover -s tests -p "test_*.py"     # 预期 411 项通过；跳过数照实回传（#25 的执行环境为 1 项）
python scripts/k2_probe.py fmtsets --round 2 --out-dir runs/c1/j1b_fmt > runs/c1/j1b_fmt.sets_r2.out.json
```

  - 预期（不符即停下回传，不开第 2 轮）：每个数据集 `n` 为 30，`eligibility` 为 {"ok": 30}，`n_items` 为 30，`skipped` 为 {}；`set.source`：2Wiki 为 k1tune100 0、outside_lists 30，HotpotQA 与 MuSiQue 为 k1tune100 30、outside_lists 0；`set.k1tune100_eligibility` 与 #25 的 `--first 100` 相同（2Wiki routed 100；HotpotQA routed 27、ok 73；MuSiQue ok 100）；`set.n_overlap_round1`：2Wiki 0、HotpotQA 9、MuSiQue 30；MuSiQue 的 `passages_per_question` 与第 1 轮 MuSiQue 各作业 `.out.json` 里的相同（题与段落都与第 1 轮相同）；`rounds` 为 {}。
  - 记下三个 `set.sha256`：第 2 轮每个作业的 `.out.json`（`set.sha256`）与 `fmt.r2.summary.json`（`sets.round2`）里的哈希必须与它们相同。`n_question_text_in_k1probe300_report_only` 只报告。
  - 推算几分钟：每个 train 读一遍。
- **第 2 轮（四卡）：** 命令同 (c)，`R=2`；通过条件同 (c)，另要求 fmtstats 不因 `fmt_set` 报错。按 `decision` 走 15.0 的顺序：`freeze_round2` 时接着做 15.0 第 3 步，`stop` 时停下回报。

### 15.5 运行（check 只用 CPU；冒烟与正式运行占卡，显卡由厂内安排）

**(a) check（CPU）。**

```bash
python scripts/k2_probe.py check --prep-dir runs/c1/j1a --j1a-run-dir runs/c1/j1a --out-dir runs/c1/j1b --dry-run > runs/c1/j1b.check.dry.out.json
python scripts/k2_probe.py check --prep-dir runs/c1/j1a --j1a-run-dir runs/c1/j1a --out-dir runs/c1/j1b > runs/c1/j1b.check.out.json
python scripts/k2_probe.py check --prep-dir runs/c1/j1a --j1a-run-dir runs/c1/j1a --first 40 --out-dir runs/c1/j1b_smoke > runs/c1/j1b_smoke.check.out.json
```

第一条只打印，不写文件；后两条另把 J1a 文件的 SHA-256 写进正式与冒烟目录的 `j1a_sha256.json`（已存在时拒绝覆盖；run 要求它存在）。打印的内容：
- 每个数据集的题数，应为 300 / 299 / 299（冒烟为 40 / 40 / 40）；
- 每题的 n，报均值与范围，应在 19–21 之间；
- 每题行数的上界：1 + n + 1 + 1 + k + n；
- J1a 文件的 SHA-256；K2 示例与模板的 SHA-256 及登记值；
- J1a 的 run 是否齐全（完整时为 1,796 个（题, 骨干），每题 5 行）；
- 由 J1a 的 run 重算的 ①–④、rbm25：逐题与 J1a 的 numeric 文件相同；完整时合并准确率另与 `runs/c1/j1a/j1.summary.json` 相同（实现检查）；
- ② 上的 exact_joinable 比例（只报告，见 15.6）。

`checks` 中任一项为 false 时退出码为 3，不写 `j1a_sha256.json`，停下回报。

**(b) 冒烟（四卡，两个骨干，J1a 正式 prep 的前 40 条记录，共 240 个（题, 骨干）；满足前置条件后，暂停保活训练）。**

```bash
M_LLAMA=<Llama-3.1-8B-Instruct 的目录>; M_QWEN=<Qwen3-8B 的目录>
JOBS=(); for ds in 2wikimultihopqa hotpotqa musique; do for bb in Llama-3.1-8B-Instruct Qwen3-8B; do
  for k in 1 2 3 4; do JOBS+=("$ds $bb $k"); done; done; done
for s in 0 1 2 3 4 5 6 7; do (
  for j in $(seq $s 8 23); do
    set -- ${JOBS[$j]}; if [ "$2" = Qwen3-8B ]; then md="$M_QWEN"; else md="$M_LLAMA"; fi
    CUDA_VISIBLE_DEVICES=$((s / 2)) STEPRAG_MODEL_DIR="$md" python scripts/k2_probe.py run --dataset $1 --backbone $2 \
      --shard $3/4 --prep-dir runs/c1/j1a --first 40 --sc-k 5 --out-dir runs/c1/j1b_smoke --stop-file runs/STOP \
      > runs/c1/j1b_smoke/run.$1.$2.s$3of4.out.json 2> runs/c1/j1b_smoke/run.$1.$2.s$3of4.stderr.log || break
  done ) &
done; wait
python scripts/k2_probe.py stats --first 40 --prep-dir runs/c1/j1a --j1a-run-dir runs/c1/j1a --out-dir runs/c1/j1b_smoke \
  > runs/c1/j1b_smoke.stats.out.json 2> runs/c1/j1b_smoke.stats.stderr.log
python scripts/k2_probe.py sck --out-dir runs/c1/j1b_smoke > runs/c1/j1b_smoke.sck.out.json
```

- 分卡同 14.4 与 15.4 (c)；每个作业 10 题。运行期间另开终端采样显存：`nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 10 > gpu_mem.j1b_smoke.csv`，作业全部结束后停掉。
- 通过条件：所有命令的退出码为 0；24 个 run 的 `status` 为 `ok`；题数合计 240；stats 判为 `not_evaluated`，实现检查全部为 true（冒烟时“重算的 ①–④ 与 rbm25”逐题对照 J1a 正式的 numeric 文件）；sck 的 `status` 为 `ok`。
- sck 打印并写入 `runs/c1/j1b_smoke/sc_k.json` 的五个数：题数；每个（题, 骨干）的秒数（六个臂之和）；外推 GPU 小时 = 每个（题, 骨干）的平均秒数 × 1,796 ÷ 3,600，k > 5 时另加多出的 sc 行；单进程显存峰值；各臂每个（题, 骨干）的平均秒数。
- **不设墙钟或 GPU 小时停止线**（用户指示，2026-12-17）：sck 只报告外推值，`stop` 恒为 false，run 不因此拒绝运行。
- **单进程显存峰值超过 35 GiB**（`one_process_per_gpu` 为 true）时，正式运行改为每卡 1 个进程（(c) 的第二种写法），仍用四卡。
- **sc 的 k（W1-1217-05 定）。** 记 T_k2、T_sc 为冒烟中 k2 的计划与逐页抽取两部分、sc 的 5 行，每个（题, 骨干）的平均 GPU 秒；C_k2、C_sc 为对应的平均 token 数（提示 + 生成）。按耗时 k_t：T_k2 ≤ T_sc 时为 5，否则为 min(20, ⌈5 × T_k2 / T_sc⌉)；按 token 数 k_c 同理。k = max(k_t, k_c, 5)。这样 sc 的算力按两种量法都不少于 k2；冒烟的准确率不进入这一步。k 写进 `sc_k.json`，正式运行用 `--sc-k-file` 读它。
- 冒烟的准确率、覆盖率等数字只用来确认流程跑通，不据此做任何决定，也不据此改任何东西。

**(c) 正式运行（四卡；冒烟通过后在同一个占卡窗口里接着做）。**

```bash
M_LLAMA=<Llama-3.1-8B-Instruct 的目录>; M_QWEN=<Qwen3-8B 的目录>
JOBS=(); for ds in 2wikimultihopqa hotpotqa musique; do for bb in Llama-3.1-8B-Instruct Qwen3-8B; do
  for k in 1 2 3 4; do JOBS+=("$ds $bb $k"); done; done; done
for s in 0 1 2 3 4 5 6 7; do (
  for j in $(seq $s 8 23); do
    set -- ${JOBS[$j]}; if [ "$2" = Qwen3-8B ]; then md="$M_QWEN"; else md="$M_LLAMA"; fi
    CUDA_VISIBLE_DEVICES=$((s / 2)) STEPRAG_MODEL_DIR="$md" python scripts/k2_probe.py run --dataset $1 --backbone $2 \
      --shard $3/4 --prep-dir runs/c1/j1a --sc-k-file runs/c1/j1b_smoke/sc_k.json --out-dir runs/c1/j1b --stop-file runs/STOP \
      > runs/c1/j1b/run.$1.$2.s$3of4.out.json 2> runs/c1/j1b/run.$1.$2.s$3of4.stderr.log || break
  done ) &
done; wait
```

- 分卡同 14.4：8 个槽位，每卡 2 个进程，槽位 s 用第 s ÷ 2 号卡；6 格 × 4 片 = 24 个作业，每个作业约 75 题，槽位 s 依次做第 s、s + 8、s + 16 个作业；0、1 号卡跑 Llama-3.1-8B-Instruct，2、3 号卡跑 Qwen3-8B。
- 冒烟的 `one_process_per_gpu` 为 true 时，改用每卡 1 个进程（4 个槽位，槽位 s 用第 s 号卡，依次做第 s、s + 4、…、s + 20 个作业），其余不变，墙钟约增加到 1.5–2 倍：把上面的 `for s in 0 1 2 3 4 5 6 7`、`seq $s 8 23`、`CUDA_VISIBLE_DEVICES=$((s / 2))` 换成 `for s in 0 1 2 3`、`seq $s 4 23`、`CUDA_VISIBLE_DEVICES=$s`。
- 运行期间采样显存：`nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 10 > gpu_mem.j1b.csv`。
- 通过条件：24 个作业的退出码都是 0，`status` 为 `ok`；题数合计 1,796。
- 中断后续跑：同一命令加 `--resume`。出错的进程写 `*.failed.json` 并以退出码 1 停下，该槽位后面的作业不再启动，其余槽位继续；先回报，不要改代码重跑。`runs/STOP` 存在时，做完当前块的当前臂即停。
- 全部作业结束（或停下）后，告知用户恢复保活训练。

### 15.6 统计与判据（CPU；写死）

```bash
python scripts/k2_probe.py stats --prep-dir runs/c1/j1a --j1a-run-dir runs/c1/j1a --out-dir runs/c1/j1b --dry-run > runs/c1/j1b.stats.dry.out.json
python scripts/k2_probe.py stats --prep-dir runs/c1/j1a --j1a-run-dir runs/c1/j1a --out-dir runs/c1/j1b > runs/c1/j1b.stats.out.json 2> runs/c1/j1b.stats.stderr.log
```

- 输出：`runs/c1/j1b/j1b.summary.json`（纯 ASCII，`guide` 为 `15.6`）与 6 个 `j1b.<数据集>.<骨干>.numeric.jsonl`（每题一行，只有题号、数值与固定的类别名）。已存在时拒绝覆盖。缺题时报错；运行中想看部分结果，加 `--allow-incomplete --dry-run`，判定记 `not_evaluated`。
- 记号同 `k1probe/stats.py`：合并口径，主口径 strict_line EM，副口径 strict_line 包含式；τ = acc(①) − acc(②)，ρ(X) = (acc(X) − acc(②)) / τ。① 与 ② 的读取取自 J1a，所以 τ 与 J1a 相同（EM 9.58，包含式 10.24），本节不重判 T1-1 至 T1-3。
- 自助法同第 11.4 节 (g)：按数据集分层，同一题的两个骨干一起抽，B = 2000，种子 20261215，下界取 2.5% 分位；某次重抽 τ ≤ 0 时，ρ 记为 −∞。`k2stats.bootstrap` 与 J1a 用同一抽法、同一种子，共有的统计量（τ、随机税占比、ρ(④)、ρ(rbm25)）与 J1a 的写法逐位相同（单测核对）。
- **判据（写死；门槛只留 1e-9 的浮点容差）**：

| 编号 | 条件 | 来源 | 不满足时 |
|---|---|---|---|
| T2-1 K2 收回 | ρ(k2) ≥ 0.50，下界 ≥ 0.30，包含式 ρ(k2) > 0 | T1-4，K1 换成 k2，门槛不改 | `k2_fail` |
| T2-2 不是算力、顺序或单纯隔离 | ρ(k2) − ρ(X) ≥ 0.20，且包含式的差 > 0；X 分别为 sc、rbm25、iso | T1-5：rs 换成 iso，sc 改为算力对齐（见 15.9） | `k2_fail` |
| T2-3 隔离起作用 | ρ(k2) − ρ(k2cat) ≥ 0.20，且包含式的差 > 0 | W1-1215-02 §3.2 的否定实验 (1) | `k2_not_isolation` |
| T2-4 符号连接起作用 | ρ(k2) − ρ(k2free) ≥ 0.20，且包含式的差 > 0 | 同上，否定实验 (2) | `k2_join_not_needed` |
| T2-5 覆盖面（标记） | k2 的覆盖率 ≥ 0.30 | 同上，否定实验 (3)；门槛与 T0-K2 相同 | 记 `narrow`，不改判定 |

- 判定：
  - 实现检查有一条不通过：`implementation_check_failed`，先于其余各条。
  - 不是完整运行（三个数据集、两个骨干、全部题、未用 `--first`）：`not_evaluated`。
  - T2-1 或 T2-2 有一条不满足：`k2_fail`。
  - T2-1、T2-2 都满足，T2-3 不满足：`k2_not_isolation`。
  - T2-1 至 T2-3 都满足，T2-4 不满足：`k2_join_not_needed`。
  - T2-1 至 T2-4 都满足：`k2_pass`。
  - T2-5 只作标记。
- **与 H1 的关系。** H1（J1a 的 `h1_pass`）保证分母 τ = 9.58 ≥ 5，ρ 才有意义；T2 各条用的就是这个 τ。J1b 不改 J1a 的任何结论。参照值：ρ(④) = 0.291，ρ(rbm25) = 0.035（#23）。T2-1 要求 k2 在合并口径上比 ② 至少高 0.5 × 9.58 = 4.79 个百分点。
- **与 T0-K2 的关系。** T0-K2 决定能不能做 J1b（第 11.6 节、13.5 (b)），J1b 里不重判。两者的题与池子都不同：
  - T0-K2 在 dev probe300 的开放检索池上，测 exact_joinable 这一代理量；金标页不一定在池中。
  - J1b 在 train k1probe300 的受控上下文 ② 上，测 k2 实际输出了多少、对了多少；金标页都在。
  - T2-5 的门槛 0.30 与 T0-K2 相同，可以直接对照。15.1 的敏感性计数只报告，不进入 T2 各条。
- 实现检查（`implementation_checks`；任一条不通过，判 `implementation_check_failed`）：
  - `j1a_recompute_ok`：由 J1a 的 run 重算的 ①–④、rbm25（四种口径）逐题与 J1a 的 numeric 文件相同；完整运行时合并准确率另与 `runs/c1/j1a/j1.summary.json` 相同（容差 1e-9）；
  - `j1a_hash_unchanged`：J1a 的 37 个文件的 SHA-256 与 check 记下的相同；
  - `question_set_same`：J1b 各臂的题与 prep 相同，完整运行时共 1,796 个（题, 骨干）；
  - `rows_match_plan`：每题的行数与 15.3 一致（计划 1 行；逐页抽取在计划有效时为 n 行，无效时为 0 行；k2cat 1 或 0 行；sc k 行；iso n 行；k2free 0 或 1 行，读与不读与 15.3 (h) 的条件一致）；
  - `reverify_ok`：stats 独立重做计划解析、核验、连接与算子，结果与 run 记下的相同；凡进入连接或答案的值，都能在核验后留下的行里找到，并且对其来源段再做一遍 15.3 (c) 也通过；k2free 的上下文与重做的结果相同；
  - `demos_registered`：示例与模板的 SHA-256 与登记相同，各条记录里的也相同；
  - `reader_demo_uniform`：每个数据集只用了一种读取器示例；
  - `sc_k_uniform`：全部题的 sc 用同一个 k；
  - `direction_consistent`：τ 在四种口径下不得一正一负（同第 11.4 节；只在完整运行时判）。
- 只报告：
  - 各臂的准确率与 ρ；ρ(k2) 与各个差的自助区间；按数据集、按骨干分列的结果。
  - k2 的过程量：计划有效率与无效原因；计划的步数与算子分布；每段留下的行数；格式不合的比例；跨度核验各原因的丢弃率；覆盖率；不输出的原因分布（计划无效、`no_row`、`ambiguous`、`undecidable`）；覆盖到的题上 k2 与 ② 的配对准确率。k2cat 同样报这些，另报撞上 1,344 个 token 上限的比例。
  - 抽取在金标段与难负例段上的非 NONE 率与核验后留下的比例，按 `c2_gold` 区分。entity 题另报：金标段上是否抽出了等于金标答案的值。这两项近似 W1-1215-02 的预测（0.85 / 0.10），不作判据。
  - ② 上的 exact_joinable：用 `chains.build_chains` 与 `exact_joinable`，与 T0 同一函数；金标标题取自 `c1`，金标位掩码按页标题算，同 `k1_t0.py`。再报它与“k2 是否输出”的 2×2 表。
  - 各臂每个（题, 骨干）的 GPU 秒与 token 数，k2 与 sc 的算力比（两种量法）；sc、iso 退回 ② 的比例；k > 5 时，另报只用前 5 行计票的 sc 结果。
  - 读取器臂中，答案标记出现 2 次及以上的行的比例。

### 15.7 预算（四卡重估；推算，未实测）

依据是 J1a 的实测（#23）：
- 正式运行四卡、8 个槽位、每卡 2 个进程：每个（题, 骨干）读 5 行整段，用 4.89 秒，合计 2.44 GPU 小时，墙钟约 13 分钟。“GPU 小时”按 #23 的记法，即各进程每题秒数之和，下同；实际占卡（墙钟 × 卡数）约 0.87 卡时，约为这一记法的 1/3–1/2。
- 读一行整段记为“一份”，约 0.98 秒（四卡、每卡 2 个进程）。
- 显存：nvidia-smi 的每卡峰值为 56.6 / 53.7 / 57.9 / 56.1 GB（上限 81.6），单进程峰值 22.6 GiB。
- 草稿用的单卡冒烟数（每题 2.55 秒，一份约 0.51 秒，外推再乘 1.9）不再使用：冒烟改为与正式相同的四卡布局。

| 臂 | 行数 | 每行的提示长度；新 token 上限 | 折合份数（预计） | 上界（按解码步数折算） |
|---|---|---|---|---|
| k2 计划 | 1 | 示例加问题，约 1 千 token 以内；96 | 0.2–0.5（跨题成批） | 1 |
| k2 抽取 | 计划有效时 n ≈ 20 | 示例加一段，约 0.4 千；64 | 20 × (0.1–0.35) = 2–7 | 20 |
| k2cat | 计划有效时 1 | 与 ② 同长；1,344 | 1–3 | 7（1,344 ÷ 192） |
| k2free | 0 或 1 | 示例加若干行；192 | 0.5–1 | 1 |
| sc | 5（可调大） | 与 ② 同长；192 | 5 | 5 |
| iso | n ≈ 20 | 示例加一段；192 | 20 × (0.25–0.5) = 5–10 | 20 |
| 合计 | 约 48 | — | 约 14–27 份 | 54 份 |

- 正式运行（1,796 个（题, 骨干），四卡 8 个槽位）：
  - 预计 14–27 份 × 0.98 秒 × 1,796 ÷ 3,600 ≈ 7–13 GPU 小时，点估计约 9（约 18 份）。上界 54 份约 26 GPU 小时。墙钟与 GPU 小时不设停止线（同 15.8）。
  - 墙钟：按 J1a 的比例（2.44 GPU 小时对 13 分钟）换算，再加每个槽位 3 次加载模型，预计约 1–1.5 小时。改为每卡 1 个进程时，约增加到 1.5–2 倍。
- 冒烟（240 个（题, 骨干），四卡）：预计 0.9–1.8 GPU 小时，点估计约 1.2；墙钟约 10–25 分钟（含加载模型）。上界约 3.5 GPU 小时，墙钟约 35 分钟。
- 格式试跑（每轮 180 个（题, 骨干），四卡，只跑计划、逐页抽取与 k2cat，每题 10–21 段）：每轮预计 0.1–0.3 GPU 小时，墙钟约 5–10 分钟；上界约 0.9 GPU 小时。
- 15.1、15.5 (a) 与各步的统计只用 CPU。
- 占卡窗口：格式试跑第 1 轮、冒烟与正式运行在同一个窗口时，预计约 1.5–2.5 小时，上界约 3 小时，期间暂停保活训练。要做第 2 轮格式试跑时，另加一个约 10–15 分钟的窗口。
- 依据与不确定性：
  - 抽取行短：提示约为 ② 的 1/7，新 token 上限是读取器的 1/3。成批生成的耗时主要看解码步数，所以每行按 0.1–0.35 份估。这个系数没有实测，冒烟会量出来。
  - k2cat 的输出多数在几行后遇空行停下，按 1–3 份估；全部撞上 1,344 个新 token 时约 7 份。撞上限的比例 stats 只报告。
  - sc 若按 15.5 (b) 调大 k，每多 1 行，约多 0.49 GPU 小时（0.98 × 1,796 ÷ 3,600）。
  - 显存：长行一批至多 8 行。按 J1a 每条长行约 1.8 GiB、Qwen3-8B 权重约 15.3 GiB 推算，单进程约 30 GiB；k2cat 多出的 1,344 个新 token 每行约多 0.2 GiB。每卡 2 个进程约 60–65 GB，低于 81.6 GB。超过 35 GiB 的处理见 15.5 (b)。
  - 第 11.4 节 (h) 批准的 J1 总预算约 20 GPU 小时，J1a 已用 2.44，余约 17.5。J1b 预计约 9 + 1.2 + 0.3 ≈ 10.5；按点估计与上界均只报告，不设停止线。

### 15.8 结论分支与停止规则（写死）

| 判定 | 结论 | 下一步 |
|---|---|---|
| `k2_pass` | K2 在 S1 的受控上下文上收回了至少一半的税，并且胜过算力、顺序与单纯隔离三个对照；隔离与符号连接都起作用。另有 `narrow` 标记时，K2 只适用于覆盖到的那部分题 | 只说明 K2 过了探针。进入第 1 阶段要新任务与用户批准；第 1 阶段包括 k1tune100 调参、k1screen500 筛选、开放检索设定，以及 DocSage 式与 SAG 式基线 |
| `k2_fail` | K2 出局。K1 已经出局，工作一的方法线收尾，不再改设定 | 回传；落点由 A 与用户定 |
| `k2_not_isolation` | 拼接抽取与隔离抽取相当，隔离不是机理。K2 的主张不成立；它相对 DocSage、SAG 的新颖性正靠这一条，所以按 `k2_fail` 处理 | 同上 |
| `k2_join_not_needed` | 读取器在核验过的行上自由组合，与程序连接相当。按定义 K2 不成立，k2free 的结果只记录 | 是否改把 k2free 当作新方法，要新的预登记与新的题集，不得用本次结果挑方法；由用户定 |
| `implementation_check_failed` 或 `not_evaluated` | 不下结论 | 停下回报，不改规则重跑 |

- 任何时候出现 `runs/STOP`、退出码 1 或 3，都停下回报。退出码 3 包括：15.1 的实现检查或 T0 核对不通过；check 不通过。
- 格式试跑第 2 轮的结论为 `stop` 时，停下回报，不进冒烟。
- 每一步只完整运行一次；结果文件已存在时拒绝覆盖。不得看了结果再改判据、计划文法、示例、核验与连接规则或参数后重跑。格式试跑 15.4 (c) 是唯一允许改示例的地方，并且只能在冒烟之前。
- 不推翻已有结论：K1、K2 在 wiki-18 下的否定，K1 在 C1 下的否定，H1 在 S1 下成立（J1a），以及 GMST、D-1、StepRead、出处闸门、查询创新与 N2 的否定，都不变。
- `runs/c1/j1b*/` 下的结果文件含段落正文、计划、抽取行与生成文字，留在执行环境，不要删除，不回传。

### 15.9 改动登记（相对第 11.4 节 (d)(f)(g)、11.6 与 14.6；运行前写定）

1. **判据沿用 T1-4、T1-5，只改对照臂。** 第 11.6 节写的是 J1b 的“判据与 T1-4、T1-5 相同”。
   - T2-1 与 T1-4 的门槛逐字相同。
   - T2-2 与 T1-5 的门槛相同（0.20，包含式 > 0），对照臂改了两处：
     - **rs 换成 iso。** rs 是“与 K1 每条链段数相同的随机子集”，按 K1 的链定义。K2 不选段，没有对应的子集大小，所以 rs 对 K2 无定义。iso 只隔离、不连接，属于 RobustRAG、REPLUG 一类做法，是 K2 最直接的竞争者。它在第 11.4 节中只报告，这里改为判据。
     - **sc 由“同调用数”改为“算力不少于 k2”。** K1 的一次调用是读一条链（几段），k2 的一次调用是读一段做短抽取，两者的调用数不可比。若按调用数，sc 要读约 21 次整段，算力约为 k2 的 3–10 倍。现改为从 k = 5 起，按冒烟实测的耗时与 token 数两条规则中较大的一个调大（15.5 (b)；W1-1217-05 加了 token 数一条），只看算力，不看准确率。
   - rbm25 不变，复用 J1a 的读取。
2. **新增 T2-3、T2-4、T2-5。** 这三条落实 W1-1215-02 §3.2 写下的三个否定实验。门槛都不另定：T2-3、T2-4 取 T1-5 的 0.20，T2-5 取 T0-K2 的 0.30。理由：查新显示，DocSage 已有逐块抽取加 SQL 连接，SAG 已在同一设定下做逐块抽取加实体连接。K2 余下的新颖性，主要靠“隔离是起作用的成分”这一受控证据。
3. **W1-1215-02 的数值预测只报告。** 这些预测是：金标段上的抽取精确率 ≥ 0.85，难负例上的错抽率 ≤ 0.10，可解析子集上 +3 EM，全体 +1.5 EM。三个数据集的逐跳标注不统一，前两项只能近似（见 15.6 的只报告项）。全体 +1.5 EM 已被 T2-1 的 4.79 个百分点覆盖，T2-1 更严。原报告的基线 DQC-k5 不在本设定里，这里换成 ②。
4. **K2 的规则细化。** 第 3.2 节的五步不变，只把实现细节写死：
   - 计划文法不设 yes / no 算子，因为 k1probe300 不含布尔题；`Return` 的两个步号之间不加逗号；关系规范化后不能为空，不得含 `|`、`#`、`;`；
   - 值至多 12 个词，一段至多留 2 × |R| 行；完全相同的行只留一行，不占名额（W1-1217-05）；
   - 同名多页不另设规则，由“值唯一”来判；
   - 日期与数的写法见 15.3 (e)；
   - 主语可以是段内原样出现的实体，即第 3.2 节第 2 步说的“段内显式主语”；
   - **k2cat 的新 token 上限由草稿的 192 改为 1,344 = 64 × 21（W1-1217-05）。** 192 个 token 只够写十来行；② 里与 R 相关的段多时，k2cat 的输出会被截断，而 k2 每段各有 64 个 token。截断会让 k2cat 吃亏，T2-3 就偏向 k2。改后两者的抽取总上限相同，撞上限的比例只报告。
5. **复用 J1a。** 14.6 写明“J1b 用本节 prep 的同一批上下文与 ①–④、rbm25 的读取结果，不重跑这五个臂”。本节照此执行，并加三项实现检查：重算的结果与 J1a 相同；J1a 文件前后的哈希不变；题集相同。check 不加 `--dry-run` 时记下 J1a 文件的哈希，run 要求它存在，stats 用它核对（W1-1217-05）。
6. **新增零 GPU 的敏感性计数（15.1）。** 来由是 #23 之后 A 指出的两点：T0-K2 只比门槛高约 16 个题次；它又依赖 DL-1217-01 的来源改动。这一项只报告，不改 T0-K2 的登记判定；W1-1217-05 定为不决定做不做 J1b（15.10 第 4 条）。
7. **生成后端。** `batch_generate` 加可选的停止串；计划、逐页抽取与 k2cat 不收尾；读取器臂的规则一字不改（15.3 (k)）。
8. **四卡（W1-1217-05，用户要求）。** 格式试跑、冒烟与正式运行都用四卡 8 个槽位、两个骨干。
   - 冒烟由“单卡、Qwen3-8B、J1a 冒烟的 119 个（题, 骨干）”改为“四卡、两个骨干、J1a 正式 prep 的前 40 条记录，240 个（题, 骨干）”。
   - 冒烟的停止线由“单卡外推 8 GPU 小时”改为“四卡同布局外推 15 GPU 小时”。两者对应同一个正式预算（8 × 1.9 ≈ 15），不放宽。
   - 格式试跑由“可选、单卡、Qwen3-8B”改为“做、四卡、两个骨干”，门槛与轮次写死（15.4 (c)）。
9. **行数澄清。** 计划无效时，k2 只有计划 1 行，k2cat 为 0 行（15.3 表下）。
10. **不变的部分**：
    - k1probe300 与 J1a 的 prep（② 的难负例、金标位置、种子、局部名次）；
    - 两个读取器，J1a 的读取器示例与 `context_pieces`；
    - 计分（主口径 strict_line EM，副口径包含式）与合并口径；
    - 自助法与种子，τ 的来源；
    - T2-1 至 T2-5 的门槛（0.50、0.30、0.20、0.30）；
    - 只完整运行一次；不为通过而放宽任何一条。
11. **指南的改动**：只改本节，第 14 节及以前一字不改。
12. **格式试跑第 1 轮判 `revise` 后的改动（W1-1217-06）。** 按 15.4 (c) 改一次计划指令与计划示例，登记与理由见 15.4 (d)；抽取侧、文法、核验、连接、算子、判据与门槛都不变。另加只报告的 `fmtsets`（15.4 (e)），不改任何判据。
13. **格式试跑第 2 轮的题集更正（W1-1217-07；第 2 轮运行之前）。** 原为“两轮都用 k1tune100 每个数据集的前 30 题”，第 2 轮起改为 15.4 (f) 的题集：k1tune100 中合格的前 30 题，不足时从三份 train 清单之外的合格题按 hkey 顺序补足（按 #25 的计数，2Wiki 全部来自后者，MuSiQue 与第 1 轮相同）。理由：原题集里 51 / 90 是路由题，它们不在 J1b 的题集里，计划文法也不为它们设 yes / no 算子，第 2 轮的 `stop` 线会主要衡量题集而不是 k2。挑题只依据 hkey 顺序与第 11.2 节的合格条件；偏差分析、两轮比较的读法与 CPU 核对见 15.4 (f)。判据与门槛、示例与模板、文法、核验、连接、算子与段落的取法都不变。

### 15.10 已决定（W1-1217-05；用户授权 B 决定，理由如下）

W1-1217-04 列出的六项，用户授权 B 决定。决定与理由如下；报告见 `reports/J1B_DECIDE_AND_IMPLEMENT_W1-1217-05.md`。

1. **占卡与预算：按四卡重估（15.7）。** 格式试跑、冒烟与正式运行都用四卡 8 个槽位、两个骨干。正式运行推算 7–13 GPU 小时，点估计约 9，墙钟约 1–1.5 小时；冒烟约 1.2 GPU 小时，墙钟 10–25 分钟；格式试跑每轮 0.1–0.3 GPU 小时，墙钟 5–10 分钟。冒烟外推只报告，不设停止线（15.11）。
   - 理由：用户要求冒烟与正式运行都用四卡，不得用单卡省时间。冒烟与正式用同一个布局后，外推不再依赖“单卡到四卡”的换算系数（J1a 只有一个实测值 1.9），停止线更可靠；两个骨干都在冒烟里量到，Llama 的耗时与显存不再靠推算。
   - **占卡不需用户批准**（用户 2026-12-17 指示：显卡由厂内安排，保活训练可随时暂停）。
2. **判据改动：采用，另加两处细化。** T2-1 至 T2-5 照 15.6 执行。原定义与新定义对照：

   | 项 | 第 11.6 节原定义（T1-4、T1-5） | 本节新定义 |
   |---|---|---|
   | 收回门槛 | ρ(K1) ≥ 0.50，下界 ≥ 0.30，包含式 > 0 | T2-1：门槛不变，K1 换成 k2 |
   | 算力对照 sc | 与 K1 同调用数 | 算力不少于 k2：k = max(按耗时, 按 token 数, 5)，至多 20（细化一：加 token 数一条） |
   | 随机子集 rs | 与 K1 每条链段数相同的随机子集 | 对 K2 无定义，换成 iso（只隔离、不连接） |
   | 顺序对照 rbm25 | — | 不变 |
   | 新增 | — | T2-3：ρ(k2) − ρ(k2cat) ≥ 0.20；T2-4：ρ(k2) − ρ(k2free) ≥ 0.20；T2-5：覆盖率 ≥ 0.30（标记） |
   | k2cat 的新 token 上限 | 草稿为 192 | 1,344 = 64 × 21（细化二） |

   - 理由：(1) rs 对 K2 无定义，不换就测不了；iso 是 K2 最直接的竞争者，改为判据只会更严。(2) 按调用数，sc 的算力约为 k2 的 3–10 倍，对照不公平；退回原定义要多约 8 GPU 小时，测到的也不是“同算力”。两条规则取较大的一个，对照臂只会更强，T2-2 更难过。(3) T2-3、T2-4 是 W1-1215-02 §3.2 写下的否定实验，也是 K2 相对 DocSage、SAG 余下的新颖性所在；去掉它们，J1b 通过也说明不了 K2 的机理。(4) 192 个 token 会截断拼接抽取，让 T2-3 偏向 k2；改后两者的抽取总上限相同。所有门槛都不改。
3. **前置条件：一篇已核，一篇未核。**
   - 2605.27164（“Query Symbolically or Retrieve Semantically?”，DualGraph / SpecsQA）已核对，不致命。设定是 Samsung 英国网店的 2,162 个网页与 117 道人工题；结构侧由规格表按手工本体规则转成三元组，离线建库，由 LLM 写 SPARQL；文本侧的 UnWeaver 只抽实体做检索索引，不抽关系，抽出的内容也不进答案的上下文；七种编排变体都用 GPT-OSS-120B；HotpotQA、MuSiQue、2Wiki 只在相关工作里出现；没有隔离对拼接、程序连接对读取器自由组合的消融。它只在 (c) 上部分重合，(a)(b) 都没有；写作时要引用并说明区别。
   - SR-RAG（ACL Findings 2026）**未核验**：只有 ACL 页面与 PDF 链接，没有全文。它仍是占卡的前置条件：A 补全文，B 核对；若有致命重合，J1b 不做。
   - 理由：“致命”指机理重合并且设定相同（W1-1217-04 第二节），没读全文无法判断，所以不能把 SR-RAG 当作已经排除。
4. **敏感性：J1b 照做，与 S_a 无关；S_a 只报告，并写进报告与论文。** 15.1 在 CPU 阶段先跑并回传。本地推算 S_a 在 0.253 与 0.309 之间，粗算约 0.285（未实测）。
   - 理由：(1) DL-1217-01 在 C1 建库之前就已获批，依据是 #18 的证据，不是看了 T0 之后的改动；(2) T0-K2 只决定“值不值得测”，J1b 用自己的 T2 判据在 ② 上直接测 k2 的产出，不依赖 T0-K2 的代理量；(3) 若定为“S_a < 0.30 就不做”，等于事后用一阶近似推翻已登记的判定，违反“看了结果不改判据”。代价：S_a < 0.30 时，论文要如实写明 T0-K2 的通过依赖来源改动。
5. **格式试跑：做；四卡，两个骨干。** k1tune100 每个数据集前 30 题，只跑计划、逐页抽取与 k2cat；门槛与至多两轮的规则见 15.4 (c)；不看准确率。
   - 理由：不做的风险是 8B 模型写不出合乎文法的计划，k2 大面积不输出，J1b 测不出东西；而冒烟之后不准再改示例。格式试跑用 train 的 k1tune100，不碰 k1probe300，只看格式，不会把结果信息带进示例。代价每轮约 0.1–0.3 GPU 小时。
   - 后记（W1-1217-07）：k1tune100 的开头多为路由题，与计划文法冲突（#25）；第 2 轮的题集已更正，见 15.4 (f)。
6. **实现：在 W1-1217-05 内完成。** 文件与单测见 15.0。A 提交后，执行环境才能运行。

**占卡不再需要用户逐次批准**（用户 2026-12-17 指示）。唯一的前置条件是：A 补下 SR-RAG 全文，B 核对没有致命重合；满足后厂内自行安排四卡。

### 15.11 回传清单

只回传不含文字的文件（“不含文字”的含义同 13.6）。

| 文件 | 回传 |
|---|---|
| 单测的项数与跳过数 | 回传 |
| `runs/c1/j1b/k2_t0_sens.json`、`runs/c1/j1b.k2_t0_sens.out.json`（15.1） | 回传；只有计数与比例 |
| `runs/c1/j1b.check.dry.out.json`、`runs/c1/j1b.check.out.json`、`runs/c1/j1b_smoke.check.out.json`（15.5 (a)） | 回传 |
| 格式试跑（每一轮）：`runs/c1/j1b_fmt/fmt.r<轮>.summary.json`、`runs/c1/j1b_fmt.r<轮>.out.json`、`runs/c1/j1b_fmt/fmt.r<轮>.*.out.json` ×24 与各自 `.stderr.log` 的末 50 行 | 回传；只有计数、比例与哈希 |
| `runs/c1/j1b_fmt.sets.out.json`、`runs/c1/j1b_fmt.sets100.out.json`（15.4 (e)，W1-1217-06） | 回传；只有计数 |
| `runs/c1/j1b_fmt.sets_r2.out.json`（15.4 (f)，W1-1217-07；第 2 轮之前的 CPU 核对） | 回传；只有计数与哈希 |
| 冒烟：`runs/c1/j1b_smoke/run.*.out.json` ×24 与各自 `.stderr.log` 的末 50 行；`runs/c1/j1b_smoke.stats.out.json`；`runs/c1/j1b_smoke/sc_k.json` 与 `runs/c1/j1b_smoke.sck.out.json` | 回传 |
| 正式：`runs/c1/j1b/run.*.out.json` ×24 与各自 `.stderr.log` 的末 50 行；`j1a_sha256.json`；`j1b.summary.json`；6 个 `j1b.*.numeric.jsonl`；`runs/c1/j1b.stats.out.json` 与 `runs/c1/j1b.stats.stderr.log` 末 50 行 | 回传 |
| `gpu_mem.j1b_smoke.csv`、`gpu_mem.j1b.csv` | 回传每卡最大值与实际每卡进程数 |
| `*.failed.json`（若有） | 只抄报错的那一行，删去路径 |
| `runs/c1/j1b*/` 下其余的 `*.jsonl`（含段落正文、计划、抽取行与生成文字） | **不回传**，留在执行环境 |

回传正文里另写明：各步的墙钟与 GPU 小时；实际每卡进程数；保活训练暂停与恢复的时间；每一步是否通过，以及遇到的问题。

### 15.11 登记：取消墙钟与 GPU 小时停止线（用户指示，2026-12-17）

- 用户指示：实验若因估计的墙钟或 GPU 小时超限而被停止，是错误的；估计不准时实验应正常跑完。
- 改动：`scripts/k2_probe.py` 删除 `SMOKE_STOP_GPU_H`；`sck` 的 `stop` 恒为 false，只报告外推值；对应单测改为 `test_sck_no_time_stop`。指南中所有“外推超过 X 即停”“推算超过 X 即停”的条款改为只报告。
- 保留不变：`runs/STOP` 人工停止文件；格式试跑的计划有效率判据（那是质量判据，不是时间判据）；退出码与核对类停止条件。
- SR-RAG（ACL Findings 2026）全文核验：用户于 2026-12-17 明确豁免，不再作为占卡的前置条件。豁免的风险是：B 未能核对它是否与 K2 致命重合，结论写作时须注明该项未核验。

## 16. CPU 批：甲的可达性分解、T0-①′、T0-②（W1-1222-02；零 GPU；判据运行前写死，执行 agent 照此执行）

### 16.0 范围、授权与预算

- 一个 CPU 作业给出三项诊断读数，用来决定三个候选方向要不要继续：
  - **甲**：C1 的池子缺金标页时，缺页能不能经“提及”够到；其中多少题次只能靠反向提及（缺页提到池中的页）。
  - **T0-①′**：就算每一跳的桥值都已知，检索能不能把整条链走完。
  - **T0-②**：题一道接一道地来时，前面题的金标事实有多少会在后面用上；这是“跨题记忆”的上界。
- **金标标注只用于诊断与上界，不是方法的输入**；输出里都写明了这一点。
- **三项读数只用于停走判断。即使通过，也不自动进入任何占卡实验**；下一步由 A 通知。
- 零 GPU：不加载模型，不占卡，不下载，不联网；检索只访问本机的 C1 BM25 接口。不改旧结果，只读 `runs/c1/` 与数据目录，只写 `runs/c1/cpu_batch/`。
- 代码：`scripts/cpu_batch.py`（入口）与 `cpubatch/`（规则与门槛）。门槛写死在 `cpubatch/jia.py`、`chainreach.py`、`recur.py` 的文首，不得在看到结果之后修改。
- 用时（推算，未在真实语料上测过）：几分钟到十几分钟。合成语料上扫库约每 10 万段 10 秒，三个库共 102 万段，并行扫。没有时间上限，正常跑完即可。内存留 16 GB（2Wiki 的 train.json 要整份读入）。
- 退出码：0 正常（判定为停也是 0）；1 运行中出错（没有写结果，修好后重跑）；2 参数或输入有误；3 实现检查不通过（结果照写，不下结论，停下回报）。

### 16.1 环境与输入

环境变量：`STEPRAG_DATA_DIR`、`STEPRAG_C1_DIR`（第 13.1 节，值不变）。只用 Python 标准库；接口进程仍用第 13 节的 pyserini 环境。

| 输入 | 位置 | 来自 |
|---|---|---|
| C1 库与建库记录 ×3 | `$STEPRAG_C1_DIR/corpus/<数据集>/corpus.jsonl`、`$STEPRAG_C1_DIR/corpus/<数据集>.build.json` | 13.2 (b) |
| C1 的 BM25 索引（2Wiki、MuSiQue） | `$STEPRAG_C1_DIR/bm25/<数据集>/` | 13.2 (c) |
| 2Wiki 官方发布包 | `$STEPRAG_C1_DIR/src/2wikimultihopqa/train.json`、`dev.json`；**要有顶层字段 `evidences`**（[主语, 关系, 值] 的列表） | 13.1 (c) |
| FlashRAG 的 dev 与 train | `$STEPRAG_DATA_DIR/<数据集>/questions.jsonl`、`train.jsonl` | 第 2 节、第 11.2 节 |
| 题号清单 | `$STEPRAG_DATA_DIR/qids/` 下三个数据集的 `_probe300`；2Wiki 与 MuSiQue 的 `_k1probe300`、`_k1tune100`、`_k1screen500`；`musique_eval50`、`musique_eval150` | 第 10.2、11.2 节 |
| C1 的 0a 记录 | `runs/c1/bka/0a.*.jsonl` | 13.2 (f) |
| C1 的 D0 逐题数值 ×6 | `runs/c1/n2/d0.<数据集>.<骨干>.numeric.jsonl` | 13.4 |

- `evidences` 此前没有在执行环境的回传里出现过，所以由 `check` 先核对。**缺这个字段，或缺上表任何一项，就停下回报，不要找替代文件，也不要改代码绕过。**
- 冻结的确认集 k1confirm（第 11.2 节）**不参加任何读数**：脚本在内存里按原规则重算它，与登记的 SHA-256 相同才继续，并把其中的题全部排除；清单不写文件。

### 16.2 命令

```bash
mkdir -p runs/c1/cpu_batch_logs
L=runs/c1/cpu_batch_logs
# 1. 单元测试
python -m unittest discover -s tests -p "test_*.py"
# 2. 启动两个 C1 接口（第 13.2 节 (c) 的同一命令；已经在跑就不用再起）
STEPRAG_BM25_INDEX="$STEPRAG_C1_DIR/bm25/2wikimultihopqa" python scripts/bm25_shim.py --port 9211 > $L/shim.2wikimultihopqa.log 2>&1 &
STEPRAG_BM25_INDEX="$STEPRAG_C1_DIR/bm25/musique" python scripts/bm25_shim.py --port 9213 > $L/shim.musique.log 2>&1 &
B="--bm25 2wikimultihopqa=http://localhost:9211/c1_2wikimultihopqa --bm25 musique=http://localhost:9213/c1_musique"
# 3. 核对输入（只读；接口起来之后再跑）
python scripts/cpu_batch.py check $B > $L/check.out.json 2> $L/check.stderr.log; echo "check 退出码 $?"
# 4. 冒烟：每个数据集前 20 题，写到独立目录，不判定
python scripts/cpu_batch.py run $B --first 20 --out-dir runs/c1/cpu_batch_smoke > $L/smoke.out.json 2> $L/smoke.stderr.log; echo "smoke 退出码 $?"
# 5. 正式运行（只完整运行一次）
python scripts/cpu_batch.py run $B > $L/run.out.json 2> $L/run.stderr.log; echo "run 退出码 $?"
```

- 单元测试预期全部通过：**当前 441 项**（本节新增 `tests/test_cpu_batch.py` 30 项）；没有 torch 时跳过 2 项，没有 faiss 时跳过 1 项。
- 上一步退出码是 0 才做下一步。`check` 的退出码是 2 时，`failed` 列出不符的项，`items` 有每一项的细节（字段名、题数），回传这个文件。
- 端口被占用就换空闲端口，回传时写明。跑完后只关掉自己起的这两个接口。
- 0a 记录或 D0 数值不在默认位置时，用 `--in-dir`、`--d0-dir` 指明；扫库的进程数用 `--workers`（默认 6）。
- 结果目录里已有 `cpu_batch.summary.json` 时拒绝运行。需要重做时换 `--out-dir`，并写明原因。

### 16.3 甲：缺页的可达性分解

**(a) 对象**：C1 的 0a 记录，probe300 × 两个骨干 × 三个数据集 = 1,800 个题次。D0 的类别用 `n2probe/cover.py` 原样重算，并与已有的 D0 数值逐题核对。主分组 = 类别为 L1_nokey（草稿答错、非路由、池外至少一个金标页无钥），并且池中已有至少一个金标页。缺页 = 不在池 C 里的金标页。

**(b) 提及**：一页的正文（标题行之后）里出现另一页的完整标题。标题与正文都切成词与标点，逐项相同才算，所以区分大小写、保留括号；词典是本数据集 C1 库的全部标题，从左到右取最长匹配；提到自己不算。标题规范化后相同的各段合成一页。索引只由段落原文得出，不用题号、同题共现、来源划分或段号相邻关系。

**(c) 种子**：理想种子 = 池中全部金标页（要用金标才知道）；部署种子 = 池子按原次序（P0 在前，其后按草稿检索名次）去重后的前 4 个不同标题。

**(d) 缺页的类型**（只走一步）：仅反向（缺页提到种子，种子没提到它）、仅正向（种子提到它）、双向、都没有。

**(e) n** = 主分组里“每个缺页都够得着，且至少一页是仅反向”的题次数。百分点的分母是全部 1,800 个题次。

**(f) 只报告**：可补一页与可全部补齐的题次；多缺页的题次；不看草稿对错的宽分组；正向只看池中可见段落的口径；标题去掉括号的宽口径；部署种子只留金标页的口径；所依赖的种子至多被 25 个外页提及的题次。最后两项用来看 n 有没有被热门的干扰页抬高。

### 16.4 T0-①′：已知金标桥值时的链级可达率

- 题集：只用 train。2Wiki 用官方 train（`evidences`），MuSiQue 用 FlashRAG train（`question_decomposition`）；HotpotQA 没有分解字段，不参加。排除 k1probe300、k1tune100、k1screen500 里的题，再按固定哈希各取 1,000 道有桥跳的题。
- 桥跳：2Wiki 是“主语等于另一个三元组的值”的三元组；MuSiQue 是含 #k 引用的子问题。2Wiki 的 comparison 题没有桥值，不参加，只计数。
- 金标页：MuSiQue 是该步支撑段的标题。2Wiki 是与主语同名的支撑标题（先原样比，再去括号比，最后配唯一剩下的一页）；配不上的题不参加，只计数（`t01p.train` 的 `no_hops`）。这些题的桥值更难对上，排除它们会让可达率偏高，所以摘要里写出题数。
- 检索：先用桥值查标题，查到就只看查到的页；一个都查不到才用 BM25 查“主语加关系词”（MuSiQue 用代入答案后的子问题），看前 3 段。金标页在其中，这一跳可达。
- 链级可达率 = 全部桥跳都可达的题 ÷ 参加的题，两个数据集合并。
- 只报告：分数据集、分题型；单跳可达率；桥值与页标题对不上的比例；标题命中后再用 BM25 补满 3 页的口径；只用 BM25 的口径；把第一跳也算进去的口径。

### 16.5 T0-②：跨题复现率与神谕上界

- 题流：每个数据集一条，probe300 放在末尾，前面放 n − 300 道其他 dev 题（已排除 k1confirm）；3 个种子各排一次序。n 取 300、1,000、3,000 与全部可用。可用的题不足 n 时取全部：MuSiQue 只有 1,415 题。
- 金标事实：2Wiki 是 `evidences` 三元组与支撑标题；MuSiQue 是子问题加子答案，与支撑段标题；HotpotQA 只有支撑标题。2Wiki 的 dev 题按问题文字与支撑标题和官方题对齐，配不上的题计数。
- R(n) = 题流后半段的题里，至少有一个事实或一个页在它前面的题里出现过的比例。
- U(n) = 草稿答错的 L1_pool、L1_key、L1_nokey 题次里，至少一个缺失金标页（不在 P0 里）的实体在前面题的金标事实里出现过的题次数 ÷ 1,800。取 3 个种子的平均。
- 判定用 n = 3,000 时三个数据集合并的 U。
- 只报告：分数据集、分种子；事实与页分开的 R；缺页只算池外的 U；要求同一页出现过的 U；train → dev 的复现率。

### 16.6 判据、停止与结论分支（写死）

| 读数 | 通过 | 灰区 | 停 |
|---|---|---|---|
| 甲（部署种子的 n） | ≥ 5 个百分点（≥ 90 题次），且理想种子也 ≥ 5 | 2–5 个百分点：不进实验二，只记录 | < 2 个百分点，或理想种子 < 5 个百分点 |
| T0-①′（合并的链级可达率） | ≥ 0.60 | — | < 0.60 |
| T0-②（U） | ≥ 10 个百分点 | 3–10：只考虑作附加模块 | < 3 个百分点 |

甲的判定值（`jia.verdict`）：

| 值 | 条件 | 含义 |
|---|---|---|
| `pass` | 理想与部署都过线 | 可以做实验二（同预算的 CPU 检索对照，仍不占卡）；n 在 5–10 个百分点时，摘要注明“实验二预期偏弱” |
| `stop_seed_identification` | 理想过线，部署在 2–5 之间 | 停在“先要解决种子识别”，不进实验二 |
| `drop` | 理想不过线，或部署 < 2 | 放弃；理想过线时另有 `seed_identification` = true |
| `conflict` | 部署过线而理想不过线 | 两条规则相反，脚本不裁决，交 A 定 |

- 实现检查（`implementation_checks`）任一为 false：三项判定都记 `implementation_check_failed`，退出码 3，停下回报。检查的内容：库的行数、SHA-256 与段号；0a 池子与检索结果的正文都与库里逐字相同；金标页都在库里；D0 逐题相同；读不到金标事实的 dev 题不超过 1%；T0-①′ 的金标页不在库里的不超过 1%。
- 不论结果如何，都不要自行开始下一步实验。
- 改线后重判：`rejudge_counts` 里有三项读数的全部原始计数，不用重跑。

### 16.7 口径登记（运行前写定；原报告没写清、由实现补定的）

1. 甲的主分组取 L1_nokey 且池中已有部分金标页；分母是全部 1,800 个题次。
2. 甲只走一步，不沿新找到的页继续走。
3. T0-①′ 每个数据集取 1,000 题，合并率按题计；“前 3”指前 3 段；标题查到了别的页时不再退到 BM25。
4. T0-②排除冻结的确认集，所以“整个 dev”改为“全部可用的 dev 题”。
5. T0-②的“缺失”指不在 P0 里：L1_pool 的金标页都在池里，按“不在池里”算永远不会命中。
6. U 的分母是全部题次，不是答错的题次；后者的比例另报（`share_of_wrong_rows`）。

### 16.8 回传清单

| 文件 | 回传 |
|---|---|
| 单测的项数与跳过数；各步退出码与用时 | 回传 |
| `runs/c1/cpu_batch_logs/check.out.json`、`smoke.out.json`、`run.out.json` | 回传；只有字段名、计数与比例 |
| `runs/c1/cpu_batch/cpu_batch.summary.json`、`cpu_batch.summary.md` | 回传 |
| `runs/c1/cpu_batch/` 下 `jia.*.numeric.jsonl` ×6、`t01p.*.numeric.jsonl` ×2、`t02.numeric.jsonl` | 回传；只有题号与数值标记，没有正文、问题、标题与答案 |
| `run.stderr.log` 末 50 行 | 回传；出错时删去路径 |
| 接口日志、`runs/c1/cpu_batch_smoke/` | 不回传 |
