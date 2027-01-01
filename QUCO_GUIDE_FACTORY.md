# QuCo-RAG 双骨干四任务执行指南

厂内 Agent 直接使用 `python -m quco.factory all`（§2）。底层入口为 `python -m quco`，仅做推理。代码分支为 `gmst/quco-rag-factory`。所有资产、配置、缓存、题目和结果放在源码树外；不要把运行目录提交到 Git。分支发布后，在获准同步代码的机器使用以下命令，隔离计算节点可使用相同提交的本地副本。

```bash
git clone --single-branch --branch gmst/quco-rag-factory https://github.com/CathyMuo/work1.git quco-runner
cd quco-runner
git rev-parse HEAD
```

已有本地分支可直接 `git switch gmst/quco-rag-factory`。下文在仓库根目录用 Bash 执行。真正启动的前提是两套本地模型、提取器、英语分句管线、冻结数据、授权的 Wikipedia 检索服务以及能回答所有实际查询的频次来源已经就绪。没有获准计数服务且本地缓存不全时，停在预检或第一个未命中的分片。

## 实验定义

|任务名|切片|示例|问题实体平均频次阈值|qwen25|qwen3|
|---|---|---:|---:|---|---|
|2wikimultihopqa|dev 前 1,000|6|1,000|作者配置移植|跨骨干移植|
|hotpotqa|dev 前 1,000|8|100,000|作者配置移植|跨骨干移植|
|strategyqa|train 前 1,000|6|1,000|扩展|扩展|
|iirc|dev 全部可回答 954|8|1,000|扩展|扩展|

每个骨干 3,954 题，总计 7,908 题次，冒烟另算。qwen25 为 Qwen2.5-7B-Instruct，qwen3 为 Qwen3-8B。前两项沿用上游 Qwen2.5 对应 JSON，后两项事先沿用 2Wiki 的问题阈值，示例数依任务冻结。没有在评估题上选阈值。单一骨干或任务的结果按各自配置报告；不能据此声称相同检索预算、等成本或复现了作者表格。

### 版本和实现边界

固定 [QuCo-RAG 源码](https://github.com/ZhishanQ/QuCo-RAG/tree/00423120de9a1f240616e79e4a33ce775524a80b) 提交 `00423120de9a1f240616e79e4a33ce775524a80b`。原 MIT 许可在 [quco/LICENSE](quco/LICENSE)。模型、索引及数据分别按其许可取得。

- `quco/parser.py` 取自 `src/generate_quco.py` 的 parse_case，保留作者嵌套列表解析，增加来源说明。`quco/core.py` 只移植两阶段本地路径，读取原 `src/prompt_templates.json` 的提取模板及 new_prompt_v1。模板含示例，须由运行方从对应的获准源码快照本地提供，仓库不打包。原文件 SHA-256 为 `ce9ae02fe8f55de7f96071eead494538d8a959cf6736392b59cc8c9e2fb602ce`。
- 问题实体去重后用真实出现次数求均值，严格低于题级阈值才检索原问题。逐句提取二元或三元组。二元组头实体频次 <20，或三元组两实体的 `head AND tail` 共现 <1 时，取首个触发句内每个命中项的头实体与关系发查询。每次 BM25 保留至多 3 段，多查询合并按原序去重。保留已通过的前文，接修复首句，按作者规则可附加紧随的答案句并检查剩余文本。检索词取主分词器末 64 个词元。
- `runtime.py` 将作者的自动分卡及可选 API 改为同卡本地主模型和提取器。BF16、单题、每次生成最多 128 个新词元，提取器走自身聊天模板、最多 256 个新词元。qwen25 沿用原 JSON 默认的纯文本输入，qwen3 使用单轮 user 模板并传 `enable_thinking=False`。采样、EOS 等使用各自已指纹化的本地 generation_config.json，非跨骨干统一采样。按累计编码长度 >128、答案标记、Question:、EOS 或无进展终止，异常循环达到 256 轮直接失败。种子由基础种子、任务、qid 的 JSON 数组 SHA-256 前 8 位十六进制确定，独立于 GPU 和分片；与按进程连续抽样的历史结果可能不同。
- `services.py` 使用仓库 BM25 请求体，去掉上游自动外部服务、异源检索缓存及失败后继续生成的路径。合法空提取列表允许通过，解析失败、缺失计数、无效回复和超长上下文使当前分片失败。未用原版商业接口。扩展的任务模板及无续写计分见下文。

## 1. 离线环境

用 Linux、Python 3.10 或 3.11、兼容当前驱动的 PyTorch。先检查现场环境，使用独立环境避免与仓库其他试验的 Transformers 版本冲突。以下是与固定源码匹配的起点，未在目标卡上实测。只允许使用已批准的本地 wheel 和模型。

```bash
set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
python --version
python -m pip list | grep -Ei 'torch|transformers|accelerate|spacy|safetensors|numpy' || true
# 仅在缺依赖时，在隔离环境中用本地源安装
# python -m pip install --no-index --find-links "$WHEELS" torch==2.6.0 transformers==4.56.1 accelerate==1.10.1 safetensors==0.6.2 spacy==3.7.2 numpy==1.26.4
python -m pip check
python -m unittest discover -s tests -p 'test_quco*.py'
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
```

## 2. 厂内 Agent 无交互入口

在已获准的计算节点上从仓库根目录执行。调度器或私有作业文件预先导出下列变量，不要把具体值提交到仓库。脚本不会询问路径、寻找其他 GPU 或下载缺失资产。

|变量|约定|
|---|---|
|`ASSETS`|授权资产根目录的绝对路径，按下表布置。可用只读链接映射到现有资产|
|`LEGACY_DATA_PY`|本地 IIRC 示例源文件的绝对路径。可用下方指定的 DRAGIN 公开版本或历史 GMST 的 `src/data.py`|
|`JOB`|仓库外尚不存在的私有作业绝对路径。续跑沿用同一路径|
|`RELEASE`|四套题版的冻结标识，可以用本地数据清单的摘要|
|`FROZEN`|可选，已有四份独立有序题号清单的目录。设置后必须全部匹配，不设也强制核验历史题序哈希|
|`BM25_URL`、`BM25_INDEX`、`WIKI_SNAPSHOT`|显式授权的索引 URL、路径末级名称、实际 Wikipedia 快照与索引标识，见 §3|
|`COUNT_MODE`|必须明确设置。选 `service` 时提供获准的 `COUNT_URL`，可另给同源 `COUNT_CACHE`。选 `cache_only` 时只给缓存绝对路径 `COUNT_CACHE`，取消设置 `COUNT_URL`|
|`COUNT_INDEX`|默认 `v4_olmo-2-0325-32b-instruct_llama`。仅在核准不同来源时改值并另列协议|
|`GPUS`、`P`|显式分配给作业的物理序号，半角逗号分隔。P 是正式运行每卡进程上限，默认 1，按 §4 控制|
|`SMOKE_N`|可选，每组合的冒烟题数，默认 5。只在新建作业时读取|

|相对 `ASSETS` 的位置|本地所需内容|
|---|---|
|`Qwen2.5-7B-Instruct/`、`Qwen3-8B/`、`QuCo-extractor-0.5B/`|三个本地模型快照，含 safetensors 权重、配置、生成配置及 tokenizer。核实 [提取器来源](https://huggingface.co/ZhishanQ/QuCo-extractor-0.5B) 及版本|
|`en_core_web_sm/`|实际英文 spaCy 管线目录，直接包含 config.cfg 和 meta.json|
|`QuCo-RAG/src/`|固定上游版本原始 data.py 与 prompt_templates.json，按原字节核 SHA-256|
|`raw/2wikimultihopqa/`|dev.json 与逐行 JSON 的 id_aliases.json|
|`raw/hotpotqa/`|hotpotqa-dev.json|
|`raw/strategyqa/`|完整 2,290 条的 strategyqa_train.json，含原始 facts|
|`raw/iirc/`|dev.json，保留文档及内部 questions 原序|

**没有历史 GMST 源码时**，可使用 [DRAGIN 作者仓的固定文件](https://github.com/oneal2000/DRAGIN/blob/9380c94bba500733e64e49c150de7385a1d75086/src/data.py)。由获准的资产准备流程把提交 `9380c94bba500733e64e49c150de7385a1d75086` 中的 `src/data.py` 放到下面的本地位置。运行器不联网获取它。此文件只提供 IIRC 演示，仍需保留上表的 QuCo-RAG 文件。

```bash
: "${ASSETS:?set the absolute asset root}"
export LEGACY_DATA_PY="$ASSETS/DRAGIN/src/data.py"
test -r "$LEGACY_DATA_PY" || exit 1
```

两份来源的 `IIRC.examplars` 前 8 条经 `literal_demos` 渲染后完全一致。准备程序自动核验 `iirc/demos.json` 的 SHA-256 为 `b5323a4f48c5e4caa92fccb7443e59f7a40e94d6b381daf417e4bb272bdfffc8`。执行 prepare 后可用 `sha256sum "$JOB/data/iirc/demos.json"` 复核。源文件本身的摘要另存于 `data/sources.json` 的 `legacy_sha256` 字段。

**一次启动**前完成 §1 的环境检查，按 §3.2 或 §3.3 选定并导出计数配置，确认 BM25 已就绪。如下命令一次完成准备、预检、每卡单进程冒烟、八组合正式推理和合并。退出非零即停止，日志和失败分片留在私有环境。无需手工生成示例、编辑配置或输入确认。

```bash
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1
python -m quco.factory all
```

**分段执行**可用于先检查结果再提高并发。与上面的一次启动二选一。prepare 只做离线文件准备，无需 GPU 或探测服务。smoke 会先做 check。每次启动 run 都会重验冒烟完整性，校验所有组合的显存测量，要求整轮至少有一次可计时的真实 BM25 调用。若没有调用，用更大的 SMOKE_N 在新作业做诊断。门槛与答案分数无关。

```bash
set -euo pipefail
umask 077
python -m quco.factory prepare
python -m quco.factory smoke
python -m quco.factory run
```

准备成功后只需导出已有的 JOB、获准的 GPUS 及可选 P。冒烟中断重试 `python -m quco.factory smoke`，正式阶段中断重试 `python -m quco.factory run`。不要重复 all 或 prepare。入口在新目录生成 `config.json`、`data/sources.json` 和四组输入。默认 seed 为 42，每组 4 个正式分片。只有合并成功才可使用 `$JOB/run/summary.json`。

### 演示来源、选取与去重

- 只对指定 data.py 做 AST 静态读取。通过 `ast.literal_eval` 取类内名为 `examplars` 的列表前若干项，不导入文件。QuCo-RAG 的 `WikiMultiHopQA` 取前 6 条，`HotpotQA` 取前 8 条。`LEGACY_DATA_PY` 中的 `IIRC` 取前 8 条。按原格式生成 `Question: {question}\nAnswer: {cot} So the answer is {answer}.`，片段型 cot 直接拼接。HotpotQA 只在待答问题前加原始指令 `Answer the following question following the format of the example above.` 和换行，示例不加。
- 历史 StrategyQA 的 6 条示例中，4 条与本次评估的前 1,000 题重合，故禁用整套。按官方 train 从第 1,001 条起顺序扫描，跳过与评估题或已选示例重复的 qid 或归一化题面，按布尔答案各取最先出现的 3 条，保持原序。冻结版本实际取第 1,001–1,006 条。每条 facts 去首尾空白后用单空格连接，保留原标点，答案渲染为 yes 或 no。测试指令见 `quco/data.py`。这是固定适配，不按评估表现挑选。
- 每个任务在 `load_task` 中独立做 Unicode NFKC、casefold、仅保留字母数字的题面检查。重复示例或与任一评估题重合均中止，原提示保持原样。此检查不识别语义改写。自动准备还核对 4 个演示文件 SHA-256，记录源摘要和零基选例下标，题面、示例和原始文件均留在私有环境。

### 只生成数据或接入已有演示

若计数入口尚未就绪，可单独构建和核验四套输入，不触发服务请求或推理。DATA_OUT 为仓库外尚不存在的独立目录，避免占用后续 JOB。该命令和自动准备使用相同转换逻辑。

```bash
set -euo pipefail
: "${DATA_OUT:?set a fresh private data directory}"
qid_args=()
if [[ -n "${FROZEN:-}" ]]; then qid_args=(--qids "$FROZEN"); fi
python -m quco.demos --raw "$ASSETS/raw" --upstream "$ASSETS/QuCo-RAG/src/data.py" \
  --legacy "$LEGACY_DATA_PY" --version "$RELEASE" --out "$DATA_OUT" "${qid_args[@]}"
```

每个任务产出 qids.json、questions.jsonl、demos.json。前两任务用 _id，StrategyQA 用 qid。2Wiki 的 answer_id 对应别名文件的 Q_id 和 aliases。IIRC 过滤 answer.type 为 none 的题，保留 span、binary 和 value。独立题单用 `$FROZEN/<任务名>.json`，内容为 qid 数组或含 qids 数组的对象。历史指纹按每个 qid 转成字符串、按序各加一个换行后拼接取 SHA-256。禁止重排凑齐。已渲染的私有演示也可通过 `python -m quco.prepare --help` 中的单任务入口转换，输入为字符串数组或含 case 字段的对象数组。仅在获准使用其他切片时才用底层入口另建 alternate 协议，单列实际指纹与 matches_reference。

## 3. 检索与计数预检

只填执行方明确授权的端点。支持 localhost、回环、RFC1918、IPv6 ULA 和全部解析结果均属这些范围的内网主机名。固定解析地址直连，保留 TLS 证书校验，不读代理、不跟随重定向、不回退公网。禁止在 URL 写凭据。若服务要求不支持的鉴权方式，先由运行方提供获准的兼容入口。

- Wikipedia BM25 接口为 `POST /<index>/_search?search_type=dfs_query_then_fetch&size=3`，请求含 query.multi_match，响应取 hits.hits 的 _source.txt。URL 路径末级必须等于 bm25_index。显式填写 bm25_snapshot（经核的语料版本和索引指纹），预检不能证明后端没有换库。若用原工作区的已建 Lucene 索引，可在单独终端按 [旧指南 §4](EXPERIMENT_GUIDE_FACTORY.md) 核对 StandardAnalyzer、BM25 参数及检索重合后启动 `python scripts/bm25_shim.py --index "$WIKI_INDEX" --port 9200`。该 shim 的路径名不会切换物理索引，务必核实实际加载的目录。不要导入作者的 wiki_retrieval 缓存。

### 3.1 确认 Infini-gram 索引

优先请厂内管理员确认是否已有获准的 **同索引计数服务**，以及单项频次和双实体 AND 共现能否在同一端点查询。QuCo-RAG 固定版本的两份 Qwen2.5-7B-Instruct 配置都显式指定 `v4_olmo-2-0325-32b-instruct_llama`，推理时覆盖上游辅助函数的默认值。[官方 API 索引表](https://infini-gram.readthedocs.io/en/latest/api.html) 列出该完整 OLMo 索引，约 **4.61 万亿 token**。要核实服务端实际加载的语料、分词器、索引版本及共现参数，客户端只能核验发出的名称和服务返回的字段。

[官方 Python 包文档](https://infini-gram.readthedocs.io/en/latest/pkg.html) 的本地查询依赖已有索引，预构建下载列表没有把上述完整索引列成一个独立下载项。只安装 Python 包不会获得语料、索引或可用的 HTTP 端点。若厂内已有授权的完整索引，可由运行方在本地加载并提供下述兼容接口。小样本、单个子集、其他语料或 BM25 命中数都不能复现该频次口径。没有同源服务和覆盖全部实际键的缓存时，先按 §2 生成数据，报告缺少计数来源，暂缓正式运行。

### 3.2 有获准的计数服务

在执行 §2 的 prepare 或 all **之前**，通过私有环境注入完整 POST 地址 `APPROVED_COUNT_URL`。客户端直接请求此路径，不另加后缀，不默认调用官方公网 API。以下示例从无缓存开始，若另有已审核的同源预置缓存，可在之后导出 `COUNT_CACHE` 的绝对路径。

```bash
set -euo pipefail
: "${APPROVED_COUNT_URL:?provide the authorized private POST endpoint}"
export COUNT_MODE=service COUNT_URL="$APPROVED_COUNT_URL"
export COUNT_INDEX=v4_olmo-2-0325-32b-instruct_llama
unset COUNT_CACHE
```

预检直接发送以下两个 `Content-Type: application/json` 的 POST 请求，绕过预置缓存。单项频次请求只含三个字段。

```json
{"index":"v4_olmo-2-0325-32b-instruct_llama","query_type":"count","query":"lighthouse"}
```

AND 共现请求增加词元距离参数和高频子句阈值。沿用上游规则，出现大写 AND 或 OR 时携带这两个参数，不能用两次独立词频相加、相乘或取较小值代替。

```json
{"index":"v4_olmo-2-0325-32b-instruct_llama","query_type":"count","query":"lighthouse AND harbor","max_diff_tokens":1000,"max_clause_freq":500000}
```

要求 HTTP 200，推荐响应为含 `count` 的 JSON 对象，值为非负整数。也接受裸 JSON 非负整数。若返回 `index` 必须匹配。单项探针要求正数，AND 探针允许真实的零。后续正式查询的真实零值可用。超时、错误、缺失计数、错误索引或只支持单项的服务不能通过验收。探针只能验证接口，无法独立证明后台加载的物理索引。运行时每个分片将成功查询原子写入自己的私有缓存，分别记录命中、未命中、请求、错误与耗时。

### 3.3 只有本地计数缓存

与 §3.2 二选一。由运行方注入已授权的同索引缓存绝对路径 `APPROVED_COUNT_CACHE`。

```bash
set -euo pipefail
: "${APPROVED_COUNT_CACHE:?provide the approved count cache file}"
export COUNT_MODE=cache_only COUNT_CACHE="$APPROVED_COUNT_CACHE"
export COUNT_INDEX=v4_olmo-2-0325-32b-instruct_llama
unset COUNT_URL
```

`cache_only` 禁止发起 Infini-gram 请求，仍需本地或获准内网 BM25。缓存为非空 JSON 字典。键由 Python 的 `json.dumps({"args":[query],"kwargs":{"index":index}},ensure_ascii=False,sort_keys=True)` 生成，值为非负整数。混入异索引、重复键、null 或无效计数时拒绝加载。预检只验证缓存结构和索引，无法预知生成过程会提取哪些实体和实体对。作者的两项任务缓存只覆盖部分键，不含实体提取结果，也不能保证跨骨干或扩展任务命中。遇到首个缺失键会停止该分片并保留键摘要和失败记录，绝不补零或回退公网。补齐并核准新快照或切换计数模式须另建 JOB。

### 3.4 预检及恢复

已有本地 shim 的典型设置为 `BM25_URL=http://localhost:9200/wiki` 和 `BM25_INDEX=wiki`，仅当确认实际服务及授权时才导出。计数与 BM25 分别配置。

以下为分步诊断用的底层命令。已经使用 factory 完整启动时无需再执行。

```bash
export CFG="$JOB/config.json"
python -m quco check --config "$CFG"
```

check 读取本地权重和输入计算指纹，不加载 GPU。静态检查后请求 BM25 探针，服务模式另测单实体和 AND 请求。检查 probe.json 及 protocol.json。即便预检通过，实际键仍可能缺失。加载的索引、模型和语料在运行中须只读。不要并发修改脚本或配置。

## 4. 多卡调度与八组正式命令

仅把调度器确实分配给本次任务且空闲的卡填入 GPUS。使用 nvidia-smi 的物理序号。继承的 CUDA_VISIBLE_DEVICES 若有设置，要求为含这些卡的数字列表。不要扩大可见范围。每个子进程只见一张卡，加载一套主模型和提取器。

```bash
: "${GPUS:?set the allocated GPU list}"
python -m quco smoke --config "$CFG" --gpus "$GPUS" --per-gpu 1
python -m quco status --config "$CFG"
```

每组合先跑前 5 题，独立于正式目录。先核对主模型与提取器的调用、实际输出长度、计数请求和 BM25 结果，排除错模板、频次全缺、无有效提取及意外空答案。按 bm25_calls / bm25_seconds 检查检索吞吐，同时观察服务排队、nvidia-smi 实际进程显存、分配峰值 allocated_mib 和保留峰值 reserved_mib。探针和正式请求分开。若短样本没有触发检索，用更大的 smoke_n 在新运行目录重测。冒烟不代表长尾峰值，速度与可并发数均未经目标环境实测。

```bash
# 一条命令跑两模型 × 四任务。按实际测量设定上限，缺省一进程。
P="${P:-1}"
python -m quco run --config "$CFG" --gpus "$GPUS" --per-gpu "$P"
python -m quco status --config "$CFG"
python -m quco merge --config "$CFG"
```

上限可先由 1 调到 2，再到 3 或更高，但先在已授权卡上核实显存余量和服务并发。run 以所选组合最大的冒烟保留峰值 R 估算每卡槽位，取用户上限与 `floor((空闲 MiB − 2048)/(ceil(1.2×R) + 1024))` 的较小值，非正数跳过。此保护不能防止所有 OOM，也不能代替资源分配。4 分片 × 8 组合有 32 个独立作业。先交错调度各组合的第 0 片，再调度下一片。题号行下标从零起，按余数分片。一个作业一个子进程，结束释放 GPU。只运行已冒烟的组合。可用下列分组命令替代完整 run，不与其并发。

```bash
for model in qwen25 qwen3; do
  python -m quco run --config "$CFG" --gpus "$GPUS" --per-gpu "$P" --only \
    "$model.2wikimultihopqa" "$model.hotpotqa" "$model.strategyqa" "$model.iirc"
done
python -m quco merge --config "$CFG"
```

## 5. 失败、计分与回传

- 工作目录在 `$JOB/run/{smoke,formal}/<模型.任务>/<分片>/`。items 保存私有逐题记录，attempts 记录起止与异常，worker 日志和 exit 文件保留失败。每题原子写入，分片通过校验才写 done.json。同次启动中某组合失败会停止派发其待运行分片，其他组合继续。进程被终止后先检查是否有残留子进程和占卡。锁冲突时勿手删锁。status 只显示进度，merge 才做完整验收。
- OOM 后降低 P 或缩小 GPUS 再执行同一 run。进程数不参与种子与分片，已完成分片跳过，失败分片先复核已有记录再从缺失行续跑。服务暂时中断可原配置重试。改变模型、环境、模板、代码、索引、题单、种子、缓存快照或分片数均须另起输出目录并重做 check 和 smoke。损坏的已封存结果不能靠覆盖修复。
- 无评分续写。用仓库 steprag 的 legacy_cut 和逐任务抽取，遇正偏移的 Question:、#10000000、Note: 截断。取首个小写 the answer is 之后的回答，跳过紧随的一个字符，依任务清理尾缀。片段任务缺标置空，按规范化 EM 和词元 F1 取多答案及别名最大值。StrategyQA 取前三个字符忽略大小写判断 yes，其余含缺标均按 no，报告 Accuracy。报告百分制点值和缺标数。禁止把含评分续写的旧结果直接混入。已有同序原始预测可在本地使用 `python -m quco.rescore --task hotpotqa --data "$JOB/data" --source "$RAW_PREDICTIONS"`，要求 JSONL 每行 qid 和未经评分续写的 prediction，需另核两侧模型与协议。
- merge 按冻结清单重算评分，核验分片索引、逐行哈希、种子、分母和封存摘要。缺片、重题或配置漂移均不产出合格汇总。每题秒数含推理、提取、计数及检索，不含模型加载和离线计分。totals 以总次数、总词元、总秒数和显存最大值呈现；并行题时之和不等于作业墙钟。保留所有完成组合和失败记录，不按分数挑选。
- **只回传通过审核的 summary.json 中的数值、组合标识与指纹，以及代码提交号。** 不回传配置、逐题输出、缓存、日志、题面、权重、服务地址、内部报告或环境转储。未完成时仅报数量和错误类别，不发布部分成绩。
