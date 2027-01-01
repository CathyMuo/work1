# QuCo-RAG 双骨干四任务执行指南

入口为 `python -m quco`，仅做推理。代码分支为 `gmst/quco-rag-factory`。所有资产、配置、缓存、题目和结果放在源码树外；不要把运行目录提交到 Git。分支发布后，在获准同步代码的机器使用以下命令，隔离计算节点可使用相同提交的本地副本。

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

把 `ASSETS` 设为已授权资产的绝对路径，`JOB` 设为仓库外本次专用的绝对路径。示例假设以下布局，目录不同可改环境变量。模型必须是完整的本地 safetensors 检查点，含模型配置、生成配置和 tokenizer。提取器为 [QuCo-extractor-0.5B](https://huggingface.co/ZhishanQ/QuCo-extractor-0.5B) 的本地快照。英语管线指向 en_core_web_sm 的实际模型目录，含 config.cfg 和 meta.json。核实权重来源和版本，不能只看目录名。

```bash
: "${ASSETS:?set absolute asset root}" "${JOB:?set fresh private job root}"
export ASSETS JOB
mkdir -p "$JOB"
export RAW="$ASSETS/raw" DEMOS="$ASSETS/demos" FROZEN="$ASSETS/qids"
export CFG="$JOB/config.json"
```

## 2. 从四套原始数据生成输入

每个 `$DEMOS/<任务名>.json` 是按冻结顺序排好的 UTF-8 数组，元素为已渲染字符串或含 case 字段的对象，条数见表。每条以 `Question:` 开始，换行后有 `Answer:`，随后是推理及 `So the answer is <答案>.`。不要用本次评测的答案生成示例。每个 `$FROZEN/<任务名>.json` 是 qid 数组或含 qids 数组的对象。先核准四套数据版本，将 RELEASE 换成实际版本标识。不同任务可分别传不同版本。

```bash
: "${RELEASE:?set frozen data version}"
convert_task () {
  local task="$1" src="$2"
  shift 2
  python -m quco.prepare --task "$task" --source "$src" --out "$JOB/data" \
    --version "$RELEASE" --qids "$FROZEN/$task.json" --demos "$DEMOS/$task.json" "$@"
}
convert_task 2wikimultihopqa "$RAW/2wikimultihopqa/dev.json" --aliases "$RAW/2wikimultihopqa/id_aliases.json"
convert_task hotpotqa "$RAW/hotpotqa/hotpotqa-dev.json"
convert_task strategyqa "$RAW/strategyqa/strategyqa_train.json"
convert_task iirc "$RAW/iirc/dev.json"
```

原始输入为 JSON 数组。前两任务用 _id，StrategyQA 用 qid。2Wiki 的 answer_id 对应别名文件逐行的 Q_id 和 aliases。IIRC 依原文档及 questions 顺序展开，过滤 answer.type 为 none 的题，保留 span、binary、value。若已核过原版切片而暂无独立 qid 文件，可去掉 `--qids` 两个参数，由转换器直接生成并核对打印的顺序指纹。转换不会覆盖已有目录。禁止对另一题版强行重排凑齐。

输出为各任务独立的 qids.json、questions.jsonl 和 demos.json。默认 reference 模式逐个比对 `quco/plan.py` 中的历史指纹，算法是把每个 qid 转成字符串、按序各加一个换行后拼接取 SHA-256。题序、重复、分母、划分、别名、题版和演示不合格均应终止。仅在明确获准使用另一个冻结切片时才可在新目录改为 alternate，仍要求相同分母及有效清单，报告中保留实际指纹与 matches_reference。

## 3. 检索与计数预检

只填执行方明确授权的端点。支持 localhost、回环、RFC1918、IPv6 ULA 和全部解析结果均属这些范围的内网主机名。固定解析地址直连，保留 TLS 证书校验，不读代理、不跟随重定向、不回退公网。禁止在 URL 写凭据。若服务要求不支持的鉴权方式，先由运行方提供获准的兼容入口。

- Wikipedia BM25 接口为 `POST /<index>/_search?search_type=dfs_query_then_fetch&size=3`，请求含 query.multi_match，响应取 hits.hits 的 _source.txt。URL 路径末级必须等于 bm25_index。显式填写 bm25_snapshot（经核的语料版本和索引指纹），预检不能证明后端没有换库。若用原工作区的已建 Lucene 索引，可在单独终端按 [旧指南 §4](EXPERIMENT_GUIDE_FACTORY.md) 核对 StandardAnalyzer、BM25 参数及检索重合后启动 `python scripts/bm25_shim.py --index "$WIKI_INDEX" --port 9200`。该 shim 的路径名不会切换物理索引，务必核实实际加载的目录。不要导入作者的 wiki_retrieval 缓存。
- **cache_only** 只对 Infini-gram 禁联网，仍需本地或获准内网 BM25。授权的 `*_infini_gram.json` 是 JSON 字典，每个键通过 Python 的 `json.dumps({"args":[query],"kwargs":{"index":index}},ensure_ascii=False,sort_keys=True)` 生成，值须为非负整数。混入异索引、重复键、null 或坏计数均拒绝。两公开切片的部分缓存不含提取结果，无法保证四任务命中。未命中保留查询键摘要与失败记录，不能补零。补齐并核准新快照须新建输出目录。
- **service** 要求显式授权真实 Infini-gram 兼容 POST 地址。发送 index、query_type=count、query；含 AND/OR 时传 max_diff_tokens=1000、max_clause_freq=500000。响应含 count，若返回 index 必须一致。可选同源预置 count_cache；未命中调用该服务并在每个分片的私有目录原子缓存。记录命中、未命中、请求、错误、秒数。离线缺数据、服务返回错误、超时、索引不对或只支持单实体频次时，禁止用 BM25 命中量或近似常数代替。

配置只存私有目录。示例使用已确认的本地 shim，频次默认只读缓存。使用服务时先显式导出 `COUNT_MODE=service` 和 `COUNT_URL`，再运行生成配置的命令；如使用预置缓存，另设 `COUNT_CACHE`。默认使用与上游相同的计数索引。非同源索引须单列协议。

```bash
export BM25_URL=http://localhost:9200/wiki BM25_INDEX=wiki
: "${WIKI_SNAPSHOT:?set verified index snapshot}"
export WIKI_SNAPSHOT
# 仅在使用缓存时配置，服务模式可不加载缓存
# export COUNT_CACHE="$ASSETS/counts.json"
# 仅在获准使用真实兼容服务时配置
# export COUNT_MODE=service COUNT_URL="$APPROVED_COUNT_URL"
python - <<'PY'
import json, os
from pathlib import Path
env = os.environ
base, job = Path(env["ASSETS"]), Path(env["JOB"])
mode = env.get("COUNT_MODE", "cache_only")
service = dict(bm25_url=env["BM25_URL"], bm25_index=env["BM25_INDEX"],
               bm25_snapshot=env["WIKI_SNAPSHOT"], count_mode=mode, timeout=30,
               count_index="v4_olmo-2-0325-32b-instruct_llama")
if mode == "service":
    service["count_url"] = env["COUNT_URL"]
if mode == "cache_only" or env.get("COUNT_CACHE"):
    service["count_cache"] = env["COUNT_CACHE"]
cfg = dict(data=job/"data", output=job/"run", cohort="reference", seed=42, shards=4,
           smoke_n=5, services=service, spacy=base/"en_core_web_sm",
           templates=base/"QuCo-RAG"/"src"/"prompt_templates.json",
           models=dict(qwen25=base/"Qwen2.5-7B-Instruct", qwen3=base/"Qwen3-8B"),
           extractor=base/"QuCo-extractor-0.5B")
with open(env["CFG"], "x") as f:
    json.dump(cfg, f, default=str, indent=2)
PY
python -m quco check --config "$CFG"
```

check 读取本地权重和输入计算指纹，不加载 GPU。静态检查后请求 BM25 探针，服务模式另测单实体和 AND 请求。检查 probe.json 及 protocol.json。即便预检通过，实际键仍可能缺失。加载的索引、模型和语料在运行中须只读。不要并发修改脚本或配置。

## 4. 四卡示例与八组正式命令

仅把调度器确实分配给本次任务且空闲的卡填入 GPUS。下面假设已分给本任务四张卡，使用 nvidia-smi 的物理序号。继承的 CUDA_VISIBLE_DEVICES 若有设置，要求为含这些卡的数字列表。不要扩大可见范围。每个子进程只见一张卡，加载一套主模型和提取器。

```bash
GPUS=0,1,2,3
python -m quco smoke --config "$CFG" --gpus "$GPUS" --per-gpu 1
python -m quco status --config "$CFG"
```

每组合先跑前 5 题，独立于正式目录。先核对主模型与提取器的调用、实际输出长度、计数请求和 BM25 结果，排除错模板、频次全缺、无有效提取及意外空答案。按 bm25_calls / bm25_seconds 检查检索吞吐，同时观察服务排队、nvidia-smi 实际进程显存、分配峰值 allocated_mib 和保留峰值 reserved_mib。探针和正式请求分开。若短样本没有触发检索，用更大的 smoke_n 在新运行目录重测。冒烟不代表长尾峰值，速度与可并发数均未经目标环境实测。

```bash
# 一条命令跑两模型 × 四任务。按实际测量设定上限，缺省一进程。
P=1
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
