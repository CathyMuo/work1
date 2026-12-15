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
预期：全部通过（当前 264 项）。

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
2. `python -m unittest discover -s tests -p "test_*.py"` 全部通过（当前 264 项）。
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
2. `python -m unittest discover -s tests -p "test_*.py"` 全部通过（当前 264 项）。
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

- 入口脚本 `scripts/bka_probe.py`，五个子命令：`ids`（CPU）、`0a`（GPU）、`0b`（CPU）、`0c`（GPU）、`0d`（CPU），说明见脚本文首。执行 agent 不要自行修改或另写。单元测试 `tests/test_bka_probe.py` 在 CPU 上用假模型与假检索覆盖本脚本；全套单元测试当前 264 项。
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
python -m unittest discover -s tests -p "test_*.py"     # 预期：全部通过（当前 264 项）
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

- 冒烟通过 = 所有命令退出码 0，三个数据集的 prep 摘要 `n_with_chain` > 0。由冒烟估算：每题秒数（run 记录的 `seconds` 平均）× 1,800 ÷ 3,600 超过 16 GPUh 时，先停下回报 A（批准的总预算约 20 GPUh）。单进程显存峰值（`gpu_peak_gib`）超过 35 GiB 时，正式运行加 `--row-chunk 16`（只影响分批，不影响规则）；仍超就降为每卡 1 个进程。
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
