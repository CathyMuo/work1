# StepRead 实验指南（给执行实验的代理）

> **总则：只做推理，不做训练，只用一张卡。** 不下载任何东西：模型、数据与检索索引由用户事先准备好并放在本地。
> 每一步都有“预期输出”与“停止条件”；遇到停止条件就停下，把汇总输出原样报告给用户，不要自行改参数重跑。
> 文中【占位：…】由用户填写；未填写的占位不要猜。

## 1. 环境要求

| 项目 | 要求 |
|---|---|
| Python | ≥ 3.8 |
| 依赖（CPU 部分：单元测试、V0） | 只用 Python 标准库 |
| 依赖（GPU 部分：冒烟、主实验） | `torch`（≥ 2.6）与 `transformers`（已按 4.51.x 的接口编写；其他版本未验证），见 `requirements.txt` |
| GPU | **单卡，显存 ≥ 32 GB**。用 `CUDA_VISIBLE_DEVICES=<卡号>` 只暴露一张卡 |
| 网络 | 不需要。脚本只加载本地模型（`local_files_only`），检索只访问 `STEPRAG_INDEX_URL` |
| 磁盘 | 模型权重（每个 7–8B 骨干约 15 GB）＋检索索引＋输出（每个运行约数十 MB） |

依赖若要另装，装在单独的虚拟环境里，不要改动机器上其他项目正在使用的环境。

## 2. 数据准备（占位）

- 题集名称：【占位：例如 2WikiMultihopQA、HotpotQA、MuSiQue 开发集中抽出的题；由用户指定】
- 来源与抽题规则：【占位：由用户指定，包括需要排除的题号】
- 放置位置：`$STEPRAG_DATA_DIR/<数据集名>/questions.jsonl`（数据集名用小写，如 `2wikimultihopqa`、`hotpotqa`、`musique`）
- 格式（JSON Lines，每行一道题）：

```json
{"id": "<题号>", "question": "<问题>", "golden_answers": ["<主答案>", "<别名>", "..."]}
```

  第一个答案是主答案（用于“实体答案题”的判定与覆盖统计），其余是别名（计分时取最大值）。字段名不同时，
  用 `--id-field`、`--question-field`、`--answers-field` 指定。可选字段：`draft`（复用现成草稿）、
  `closed_book`（复用现成闭卷答案）。

- 示例文件（few-shot 示例）：`$STEPRAG_DATA_DIR/demos/<数据集名>.json`

```json
{"cases": [{"question": "...", "cot": "...", "answer": "..."}]}
```

  或 `{"demo": "<完整示例文本>"}`。每条示例渲染为 `Question: {question}\nAnswer: {cot} So the answer is {answer}.`，
  条目之间以换行连接。【占位：示例的来源、条数与顺序由用户提供，须与对照臂所用的完全相同】

## 3. 模型准备（占位）

- 骨干名称与版本：【占位：例如 Llama-3.1-8B-Instruct、Qwen3-8B、Mistral-7B-Instruct-v0.3 等；由用户指定】
- 放置位置：【占位：本地目录】；`STEPRAG_MODEL_DIR` 指向含 `config.json`、分词器文件与权重的 HuggingFace 格式目录。
- 加载方式：bf16，单卡；不套聊天模板（提示是纯文本）。

## 4. 检索索引准备（占位）

- 语料：【占位：语料名称与版本，例如 2018 年维基百科的 100 词段落】
- 索引：与 Elasticsearch 兼容、提供 `_search` 接口的 BM25 索引，**单个主分片**（保证同一查询的排序确定）。
  每个文档含段落 id（文档 `_id`）、正文字段（默认 `txt`）与标题字段（默认 `title`）。
  【占位：构建工具、版本与 BM25 参数由用户指定】
- 查询方式（代码中写死）：`multi_match`，`type = best_fields`，字段为正文与标题，`tie_breaker = 0.5`，
  `search_type = dfs_query_then_fetch`；返回给模型的是正文字段。
- `STEPRAG_INDEX_URL`：索引地址，形如 `http://<主机>:<端口>/<索引名>`。字段名不同时，用 `--text-field`、`--title-field` 指定。

## 5. 步骤

先设置环境变量（每个终端都要设）：

```bash
export STEPRAG_MODEL_DIR=<本地模型目录>
export STEPRAG_DATA_DIR=<数据目录>
export STEPRAG_INDEX_URL=<检索服务的索引地址>
export CUDA_VISIBLE_DEVICES=<一张卡的编号>
```

所有命令都在仓库根目录执行。

### 第 1 步：环境检查

```bash
python scripts/check_env.py --datasets hotpotqa,2wikimultihopqa,musique
```

- 预期输出：一段 JSON，`status` 为“通过”；`gpu` 一项显示一张卡、显存 ≥ 32 GiB；检索测试查询返回 3 段。
- 停止条件：`status` 为“不通过”。报告不通过的项目，不要继续。

### 第 2 步：单元测试（CPU）

```bash
python -m unittest discover -s tests -p "test_*.py"
```

- 预期输出：最后一行为 `OK`（当前共 81 项）。
- 停止条件：任何一项失败或报错。

### 第 3 步：V0 池子覆盖模拟（零 GPU，只读检索）

用途：按写死的覆盖规则决定 K（见 README 的 S2）。**若 K 已由用户事先给定，本步可跳过**，
【占位：由用户决定本步是否执行、在哪个题集上执行】。

1. 需要各骨干的草稿。题集里没有现成草稿时，先用 GPU 只生成草稿（每个骨干一次）：

```bash
python scripts/run_steprag.py --dataset hotpotqa --drafts-only --out runs/drafts.hotpotqa.<骨干>.jsonl
```

2. 写清单（JSON，路径换成实际位置）：

```json
{
  "rule_backbones": ["llama", "qwen3"],
  "fields": {"question_id": "id", "question": "question", "answers": "golden_answers",
             "record_id": "id", "draft": "draft", "context": "context"},
  "datasets": [
    {"name": "hotpotqa",
     "questions": "<题集文件>",
     "qids": "<可选：题号清单，JSON 列表；不给则用题集里的全部题>",
     "backbones": {
       "llama": {"drafts": ["<草稿文件，第一份用于规则>", "<可选：同骨干其他种子的草稿>"],
                 "baseline": "<可选：两遍流程基线的实际上下文，每行 {id, context: [段落正文…]}>"},
       "qwen3": {"drafts": ["<草稿文件>"]}
     }}
  ]
}
```

   `rule_backbones` 是规则里的两个骨干（Llama-3.1-8B-Instruct 与 Qwen3-8B），名字须与 `backbones` 的键一致。
   不给 `baseline` 时，基线上下文按“P0 ∪ 草稿前 5，至多 8 段”模拟；给了时用给定的上下文，并逐题核对模拟是否与之一致。

3. 运行（8 个线程；只发 `_search` 查询，不写任何文件）：

```bash
python scripts/v0_coverage.py --manifest manifest.json > runs/v0_out.jsonl
```

   也可以不落盘脚本、经标准输入传入：`python - --manifest-json "$(cat manifest.json)" < scripts/v0_coverage.py > runs/v0_out.jsonl`。

- 预期输出：`runs/v0_out.jsonl` 每行一条逐题记录，最后一行是汇总（`"type": "summary"`）。看汇总里的
  `decision`：`K`（10、20 或 30）、`stop`、`valid`、`reason`；以及各骨干的 `cov`、`gain_pp`、`mean_pool`、`selfcheck_match`。
- 停止条件：
  - `decision.stop` 为 true（10、20、30 都不满足规则）：**停止全部后续实验**；
  - `decision.valid` 为 false（检索出错、规则骨干缺草稿，或浅池模拟与给定基线不一致）：停下，报告 `note` 与 `errors`。

### 第 4 步：冒烟（单卡）

两个骨干各运行一次（【占位：骨干名称，例如 Llama-3.1-8B-Instruct 与 Mistral-7B-Instruct-v0.3】），每次换 `STEPRAG_MODEL_DIR`：

```bash
python scripts/smoke.py --dataset hotpotqa --deep-k <K> --n 20 --out runs/smoke.<骨干>.jsonl
```

- 检查内容：各分支已落笔前缀同步；每句的结束原因与文字相符；试写不超过 12 个 token；落笔以胜者自己的试写开头；
  每句记下出处；前 2 道题的深池不用缓存重算对数概率并与缓存路径比较；（草稿 + 深池）的平均每题 GPU 秒与 Single 之比。
- 预期输出：标准输出一段 JSON，`result` 为“通过”；`cost_ratio_draft_plus_deep_over_single` ≤ 8；
  `spot_check` 里的 `median_abs` ≤ 0.05、`max_abs` ≤ 1.0、`greedy_agree` ≥ 0.95；`n_structural_errors` 为 0。
- 停止条件：`result` 为“不通过”。报告 `failed_parts` 与整段汇总；不要进入第 5 步。
- 显存不足时：可把 `--score-chunk` 从 8 调小（只影响分块大小，不影响结果）；仍不足则停下报告。

### 第 5 步：主实验（只在冒烟通过之后）

每个骨干、每个数据集各运行一次深池（K 为第 3 步或用户给定的值），需要时再运行一次浅池（`--k 5`）：

```bash
python scripts/run_steprag.py --dataset hotpotqa --k <K> --out runs/<数据集>.<骨干>.k<K>.jsonl --stop-file runs/STOP
```

- 断点续跑：同一命令加 `--resume`（跳过结果文件里已有的题）。结果文件已存在而没加 `--resume` 时脚本拒绝运行。
- 让卡：创建 `runs/STOP` 文件，脚本在做完当前这道题后停下。
- 预期输出：逐题结果追加写入 `--out`；结束时标准输出打印纯 ASCII 的汇总 JSON（各口径的 EM、F1、包含式，
  每题秒数，平均池子大小，闭卷分支落笔的句子比例，停止原因）。
- 停止条件：脚本报错退出；或汇总里 `stop_reasons` 大部分是 `max_tokens`（说明生成失控），停下报告。
- 对照臂：【占位：本仓库目前只含 StepRead 与 Single；其余对照臂由后续版本加入】。
- 回传：只回传汇总 JSON，不回传逐题记录。

## 6. 各步一览

| 步骤 | 命令 | GPU | 预期输出 | 停止条件 |
|---|---|---|---|---|
| 1 环境检查 | `scripts/check_env.py` | 不用 | `status` 通过 | 任一必需项不通过 |
| 2 单元测试 | `python -m unittest …` | 不用 | `OK` | 任一失败 |
| 3 V0 | `scripts/v0_coverage.py` | 不用（生成草稿时用一张卡） | 汇总的 `decision` | `stop` 为 true，或 `valid` 为 false |
| 4 冒烟 | `scripts/smoke.py` | 一张卡 | `result` 通过 | `result` 不通过 |
| 5 主实验 | `scripts/run_steprag.py` | 一张卡 | 逐题结果与汇总 | 报错，或大面积 `max_tokens` |

再次强调：**只做推理，不做训练，只用一张卡。**
