# 厂内执行指南 · Qwen3-8B 在 HotpotQA 上的融合与纯间隔对照

只运行本页这一组实验。两臂使用同一台机器、同一批已分配的同型卡、同一个只读 Wikipedia18 BM25 和同一版本的 GMST 引擎。训练集只用来按检索次数选阈值。正式评估 1,000 题，种子 42。即使本地有历史融合结果，也要在本环境完整跑两臂。保留所有方向的结果，禁止换种子、根据开发集调参或拼接旧分数。

**已有四份数据和 `src/legacy_generation.py` 时，按第 1 节克隆并核对提交，只需在仓库根执行以下两条命令。** `ASSETS` 沿用已导出的仓外绝对路径。首次应新增 5 件，重复执行新增 0 件。两步只用 Python 标准库，无需创建 `JOB` 或访问服务。

```bash
CUDA_VISIBLE_DEVICES="" python -B -m scripts.gmst_offline engine --portable --assets "$ASSETS"
CUDA_VISIBLE_DEVICES="" python -B -m gmst_margin dry-run
```

核对 `engine_profile=portable_v1`、`input_sizes.train=200` 和 `input_sizes.dev=1000`。五件都在[本分支](factory_assets/gmst/)，来源和裁剪见[声明](factory_assets/GMST_NOTICE.md)。缺输入数据时看[离线准备 B](GMST_MARGIN_OFFLINE.md#b现场生成四份输入)。若原有六件已齐，跳过补件，直接 `dry-run`，历史原版显示 `historical`。禁止合并两套源码。通过后核[离线轮子](GMST_MARGIN_OFFLINE.md#复用现场轮子)、模型和第 3 节服务，再按第 4 节四卡执行。

## 1. 取得分支和运行环境

在 Linux 上的独立目录拉取已核准提交。由任务调度方提供 `APPROVED_COMMIT`（完整提交号）和下文的资产路径。缺原件、权限或服务时先返回缺项。不要启动其他队列。代码不需要公网检索、Infini-gram 或模型仓库访问。若已有核准的仓库镜像，可以用 `APPROVED_REPO` 指定其地址。已有独立克隆时也可在仓库内执行 `git fetch origin gmst/qwen3-hotpot-margin-factory`，核 `git rev-parse FETCH_HEAD` 与 `APPROVED_COMMIT` 相等并确认工作树干净，再执行 `git merge --ff-only FETCH_HEAD`。使用本次发布席核准的完整提交号，不将本地 HEAD 自行填作批准值。

```bash
set -euo pipefail
umask 077
git clone --single-branch --branch gmst/qwen3-hotpot-margin-factory \
  "${APPROVED_REPO:-https://github.com/CathyMuo/work1.git}" gmst-margin
cd gmst-margin
test "$(git rev-parse HEAD)" = "$APPROVED_COMMIT"
test -z "$(git status --porcelain)"
unset PYTHONPATH
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

**已有四份数据时，先回到页首补齐五件、验收题序。** 以下环境步骤仅用于后续正式预检、推理及评分。

禁止在厂内构建 `pytrec-eval` 源码包，缺头文件时其构建脚本会主动联网。优先激活厂内已核的 GMST 环境。StepRead 的模型目录和索引服务可以先检查复用，其基础依赖、FlashRAG 题号和六条提示无法直接代用。原环境使用 Python 3.9、PyTorch 2.8.0 的 CUDA 12.8 构建、Transformers 4.51.3。若需另配，在专用环境从厂内已批准的离线轮子目录补齐依赖。下面的 `WHEELHOUSE` 需包含对应平台的 GPU 构建、英文 spaCy 模型及传递依赖。保留完整环境版本，不在共享环境就地升级。

```bash
# 仅在缺少既有环境时执行本段，先激活匹配 Python 和驱动的独立环境
python -m pip install --no-index --only-binary=:all: --find-links "$WHEELHOUSE" -r gmst-margin-requirements.txt
python -m pip check
CUDA_VISIBLE_DEVICES="" python -B -m scripts.gmst_offline env
```

## 2. 准备仓库外的原件

页首两条命令已通过时，保留现有 `ASSETS`，跳过下方散件链接，另行指定 `QWEN3_DIR`、新 `JOB`。若以散件交付，设置下列变量后执行一次链接命令。以下旧式散件链接仅适用于六件齐备时，`PRIVATE_SRC` 指向原运行的源码目录，训练和开发材料各由题号清单与对应原始 JSON 两件组成。`ASSETS`、`JOB` 和 `QWEN3_DIR` 均为不同的仓库外绝对路径。`JOB` 留给启动器创建。

```bash
export ASSETS JOB QWEN3_DIR
: "$ASSETS" "$JOB" "$QWEN3_DIR"
# 仅散件需要下列操作，使用新的 ASSETS 目录
mkdir -m 700 "$ASSETS"
mkdir "$ASSETS/src"
for f in main.py evaluate_.py generate.py legacy_generation.py data.py retriever.py; do
  ln -s "$PRIVATE_SRC/$f" "$ASSETS/src/$f"
done
ln -s "$TRAIN_IDS" "$ASSETS/train-qids.json"
ln -s "$DEV_IDS"   "$ASSETS/dev-qids.json"
ln -s "$TRAIN_JSON" "$ASSETS/train.json"
ln -s "$DEV_JSON"   "$ASSETS/dev.json"
```

- [pins.json](gmst_margin/pins.json) 分别列出便携版 `portable_v1` 和历史版 `engine` 的六个 SHA-256。两版共用同一适配，其他五件须属于同一套。`src` 中只放这六个文件。由 `HotpotQA.examplars` 原序前八条生成示例，渲染后指纹以 `61b2e8c8fcc4` 开头。引擎初始草稿按原实现分块拼接，问题紧接 `Question:`。缺标续写沿用原评分器的 HotpotQA 指令模板。
- `train-qids.json` 用独立的官方训练 200 题清单（抽取种子 20261015），`dev-qids.json` 用原开发 1,000 题清单。便携版只接受 `pins.json` 的 `assets` 四项完整文件指纹。下列宽格式仅供历史原版兼容，可用原清单对象或同序字符串数组。逐行题号加换行的 SHA-256 前缀分别为 `59a728e3790a` 和 `4b6a5cc919a9`。数据文件为原 HotpotQA 数组，每行对象含 `_id/question/answer/context`。优先使用同序预切片。也可给完整训练文件按清单提取、完整开发文件取前千，前提是题号、顺序和题面答案完全匹配。拒绝重复目标、缺题、错序及训练、开发和示例之间归一后题面重合。
- `QWEN3_DIR` 指向 Qwen3-8B 原模型目录，含五份 safetensors、分片索引、分词器和配置，共 12 个核验文件。`check` 启动时读取并比对 `pins.json` 中的全部哈希。不得用量化、其他变体或额外覆盖文件。

```bash
# 标准库 CPU 验收，合成测试不会触发模型或服务
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests -p 'test_gmst_margin*.py'
python -B -m gmst_margin inspect --src "$ASSETS/src" \
  --train-ids "$ASSETS/train-qids.json" --dev-ids "$ASSETS/dev-qids.json"
python -B -m gmst_margin dry-run
```

`inspect` 输出源码、示例和题单指纹、两臂权重及原入口。`dry-run` 还校验两份实际输入，应返回 `train=200` 和 `dev=1000`。均无需模型、网络或作业目录。

## 3. 绑定只读检索服务

首选已获准的原快照 Elasticsearch，`BM25_KIND=es`。`BM25_URL` 为完整 HTTP(S) 地址，末级只含一个索引名，例如 `http://localhost:9200/wiki`。仅允许回环或私网地址，内网主机名的所有解析结果均须满足条件。不会使用代理、重定向或其他备用地址。地址不得包含凭证。

验证 `_settings`、`_count`（21,015,324 条）、`_mapping`、`_segments` 及两个固定文本探针。请求沿用 `POST /<index>/_search?search_type=dfs_query_then_fetch&size=3` 和 `multi_match` 的 `txt,title`、`best_fields`、`tie_breaker=0.5`。返回 `hits.hits[]._source.txt`。失败、超时、分片不全或探针不足三条会停止。普通查询允许零命中，仍算一次调用。探针独立计数。

若现场只有已获准的 Wikipedia18 Lucene 服务，可在独立检索环境复用 [本仓 shim](scripts/bm25_shim.py)。用已验本地索引，显式声明 `BM25_KIND=shim`，提供对应不可变索引文件清单的 SHA-256。清单应由索引保管方提供，并先在索引根目录校验。现有服务无需重启。

```bash
# 仅在需要自启已批准的 shim 时，在单独的检索环境与终端运行
python scripts/bm25_shim.py --index "$INDEX_DIR" --port 9200
```

```bash
# 在推理环境选择一套服务，BM25_URL 由现场注入
export ASSETS JOB QWEN3_DIR BM25_URL BM25_KIND
: "${ASSETS:?}" "${JOB:?}" "${QWEN3_DIR:?}" "${BM25_URL:?}" "${BM25_KIND:?}"
if [ "$BM25_KIND" = shim ]; then
  : "${WIKI_SNAPSHOT:?需保管方确认的索引清单摘要}"
  if [ -n "${INDEX_DIR:-}" ]; then
    test "$(sha256sum "$INDEX_MANIFEST" | cut -d ' ' -f 1)" = "$WIKI_SNAPSHOT"
    (cd "$INDEX_DIR" && sha256sum --strict --check "$INDEX_MANIFEST")
  fi
  export WIKI_SNAPSHOT
else
  unset WIKI_SNAPSHOT
fi
CUDA_VISIBLE_DEVICES="" python -B -m scripts.gmst_offline env
CUDA_VISIBLE_DEVICES="" python -B -m gmst_margin check
```

远端托管的 shim 由保管方先校验索引并传入 `WIKI_SNAPSHOT`，推理环境不设置 `INDEX_DIR`。本机清单必须用绝对路径，已有清单需先核来源、完整性及与在服目录的对应关系。shim 用单字段和 StandardAnalyzer，未拆出原 ES 的标题字段。服务探针不能证明完整语料相同。`matches_historical_es` 仅表示文档数、UUID、映射与分段摘要是否匹配参考值。即便匹配，仍只比较本次同环境的两臂。`check` 不生成文本，子进程屏蔽 GPU，实测引擎导入、Transformers 版本和 spaCy 词性与分句管线。预检会访问指定的内网服务并在 `JOB` 冻结输入、环境和探针。

## 4. 单机四卡执行和恢复

用新提交新建 `JOB`。旧单卡版作业没有逐次设备记录，代码指纹、封存结构和设备协议都已变化。可以复用已验的 `ASSETS`、模型和检索服务，不能复制旧作业的封存文件。先执行第 3 节的 `check`。

### 推荐命令

调度器须将同一节点四张 H800 80 GB 独占分配给**一个启动器**。运行前核对 `nvidia-smi` 和调度器分配，确保没有其他进程占卡。以下例子适用于 `CUDA_VISIBLE_DEVICES` 已列出四个获准的物理序号或完整 GPU UUID，且顺序与 `nvidia-smi` 对应的环境。若调度器未提供该变量，由调度器另行注入 `GPUS`，省去从掩码赋值一行。禁止自动抢卡、清除已有分配掩码或自行扩大可用范围。

```bash
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total --format=csv
unset GPU
export GPUS="$CUDA_VISIBLE_DEVICES"
export GMST_LOOKAHEAD=1
python -B -m gmst_margin all
```

`GPUS` 是逗号分隔列表，按首轮提交顺序绑定，例如仅在四卡分配确为这组时才填 `0,1,2,3`。启动器核对设备序号、物理 UUID、同型 H800、显存和驱动，拒绝别名重复或越出可见掩码。使用整卡，不使用 MIG、张量并行、按题分片、额外种子或多个启动器。每个模型进程仅看到一张卡的 UUID，在内部使用 `cuda:0`。每臂的推理及其后独立原评分按顺序执行。

**备用档**。若共享检索服务受限、没有四卡或希望节约计算，首次运行可选按需模式。以下两段择一，变量由调度器提供。`APPROVED_GPUS` 为获准的 2 至 4 卡列表，`APPROVED_GPU` 为一张卡。按需模式最多并行两臂，训练首轮后只用一张卡。单卡维持原顺序。

```bash
unset GPU
export GPUS="$APPROVED_GPUS" GMST_LOOKAHEAD=0
python -B -m gmst_margin all
```

```bash
unset GPUS
export GPU="$APPROVED_GPU" GMST_LOOKAHEAD=0
python -B -m gmst_margin all
```

同样的环境变量也适用于分阶段命令。首段成功才进入下一段，后续会核验并跳过已封存阶段。`run` 和 `all` 均可从头开始。`status` 只需 `JOB`，可另开终端只读查看每次尝试的卡号、阶段、阈值、失败原因和开销。

```bash
python -B -m gmst_margin smoke
python -B -m gmst_margin calibrate
python -B -m gmst_margin run
python -B -m gmst_margin status
```

### 冻结实验与排程

| 阶段 | 工作与硬性约束 |
|---|---|
| 冒烟 | 两臂各取训练前 10 题，各跑推理和原评分，多卡同时启动。融合阈值 0.3047，纯间隔初值 0.3250。`matches_training_prefix` 只比较历史融合训练前十条的题号、输出和调用摘要。差异记录在案，不以此挑种子。 |
| 训练 | 融合固定 0.3047 跑完 200 题，先检查距目标 395 次是否超过 20 次。超差报 `fusion_outside_target`，不采纳任何纯间隔点，不进正式集。纯间隔按串行路径逐点读取 4 至 6 个候选，每个独立跑完整 200 题。 |
| 封存 | 在 0 至 0.65 之间二分，中点四位小数逢半向上。总调用大于 395 则提高下界，否则降低上界。从第 4 点起每步在串行已访问点中取距 395 最近者，同差取最早。差不超过 20 即封存。第 6 点仍失败则报 `calibration_failed` 并停止。只按训练调用选点。 |
| 正式 | 成功封存 `selection.json` 后，融合和纯间隔各完整推理开发 1,000 题，再各自评分。多卡两臂并行，单卡先融合。每臂独立核对配置、生效权重、生成参数、题序、唯一性、检索次数及逐题评分。每轮从头连续采样，禁止拼接。 |

四卡预跑首批分别执行融合、间隔点 1（0.3250）、点 2 的低分支（0.1625）和高分支（0.4875）。首点调用不超过 395 只读低分支，超过才读高分支。第二批从已确定的前两点计算点 3，并同时预跑点 4 的两种可能值。仅当第 4 点后仍无合格阈值才启动第三批，执行点 5 和点 6 的两支。第 5 点通过时不采纳任何第 6 点。并发完成顺序、未用点分数、调用和失败均不参与选点。每个候选单独保存在 `train-margin-序号-t万分位整数` 目录，只有 `selection.json` 的 `trials` 是判决路径。

每次推理以 `main.py -c request.json`、评分以 `evaluate_.py --dir results/0` 的参数执行同一套已核验引擎。包装层绑定检索服务、限制本地加载并记录调用。每次独立运行从种子 42 开始，原始连续采样，BF16、推理 eager 注意力、单次生成上限 128、温度 0.7、top-p 0.8、top-k 20、重复惩罚 1.05。两个条件均保留 `trigger_policy=js_kl_margin` 和 `trigger_ablation=none`。按反向概率间隔、分布变化、注意力证据不足的顺序，融合权重为 0.45/0.35/0.20，纯间隔为 1/0/0，运行时逐次检查生效值。保留实词门控、EWMA（旧值权重 0.65）、严格大于阈值、原切点与回退、`real_words` 注意力查询（最多 35）和 BM25 前三段。同一实现仍计算辅助信号，纯间隔不代表删去注意力计算。原历史目录标签曾写 0.25，执行取 `hallucination_threshold=0.3047`。

便携版保留历史组下标取分与首片截断，保留含 EOS 时的注意力行切片。删掉不参与当前决定的熵趋势诊断、其他任务与稠密检索路径。评分仍在缺标时才续写。CPU 固定张量和桩回放已核对新旧入口、查询与计分，不能由此推断真实 GPU 采样逐字相同或耗时相同。比较以本次同版本、同环境的两臂为准。

### 中断与重试

`protocol.json` 与 `summary.json` 的 `engine` 记录实际 `profile` 和整套 `sha256`。启动预检、推理、评分前都要匹配封存版本。旧版 `JOB` 保留在原提交使用。本次新提交或换引擎请新建 `JOB`，不要复用旧选择或拼接结果。

按 `Ctrl-C` 或发送 `SIGTERM` 后，启动器停止追加工作，终止并回收仍在运行的子进程。意外强杀启动器时子进程可继续持有作业锁，先由调度器确认原进程退出，不删锁、不抢占。普通单臂失败允许同批的其他臂完成封存。`status` 的 `unsealed` 表示尚未通过封存，结合调度器的进程状态区分在跑或中断。`failed` 可查阶段、卡号、退出码和原因，详见对应尝试的 `worker.log` 和 `failure.json`。

恢复时沿用同一提交、`JOB`、`GMST_LOOKAHEAD`、主机、环境、模型和索引，按原分配重发 `all`。获批卡数减少时只能用初始物理卡的子集。保留初始卡序，不按结果挑卡。启动器复核已封存阶段和原卡归属，未封存的整轮从第 1 题重跑，原尝试目录保留。评分失败只重跑评分。已封存的父节点不重复派发两支，缺少所需子点时只补该点。四卡作业降为一张原卡重试时保留预跑模式标记，按需跑未完成部分。

```bash
# 仅在原四卡预跑作业获批改用其中一张卡时
unset GPUS
export GPU="$APPROVED_GPU" GMST_LOOKAHEAD=1
python -B -m gmst_margin all
```

若训练失配或输入、设备、索引、哈希不符，保留现场并回报。禁止删改封存、重选阈值或把异常点当正式配平结果。确需换机、换卡集合或换策略时另建作业，从头配对，不合并结果。

## 5. 交回验收

以 `state.json` 中 `all` 或 `run` 成功完成且 `summary.json`、`calls.json` 完整为准。若训练停止，只报停止阶段、`selection.json` 中已有记录和故障原因。失败尝试的日志在对应阶段的时间戳目录内。下列命令只在厂内查看。

```bash
git rev-parse HEAD
python -B -m gmst_margin status
python -m json.tool "$JOB/summary.json"
sha256sum "$JOB"/{protocol,device,smoke,selection,summary,calls,accounting}.json
```

1. 内部简报列提交号、协议和模型指纹、包版本、索引类型及摘要、设备摘要、冒烟、训练全部阈值及总调用、选点、两臂正式分母、实际调用和两套 EM/F1。`protocol.json` 记录环境、输入和检索探针，`pins.json` 记录原件哈希。`calls.json` 依照冻结开发题序保存两列逐题次数，可按 `input/dev/ids.json` 在厂内对齐。对照 `summary.json` 的 `per_item_sha256`。
2. `formal` 的 `mean_calls` 为次/题，`stats` 按推理、评分分开记录实际 `generate` 次数、输入与新生成 token、注意力前向次数和分配/保留显存峰值（字节）。`seconds` 含该子进程载入时间。`totals.token_count` 是旧引擎的重分词计数。`scoring` 的 `em/f1` 为百分制原评分，按原规则在正偏移处依次截断 `Question:`、`#10000000`、`Note:`，缺少区分大小写的 `the answer is` 时原评分器续写最多 20 token。`missing` 核对实际续写次数。`empty_em/empty_f1` 在同一批预测上将缺标行记零，分母不变。这一口径也惩罚格式。
3. `paired` 差值均为融合减纯间隔。`abs_mean_gap` 是均值差的绝对值，`mean_item_gap` 是逐题绝对差的均值。前者 ≤0.10 才标 `close_calls`，超出标 `different_call_points`。禁止正式集回调。只有调用接近且两种 F1 差均为正，才支持这个单点的融合增量。持平、反向、评分方向改变或调用失配均原样报告。平均调用接近不意味着等成本或每题分配一致。
4. 每臂 `infer` 和 `score` 的 `sealed.json` 给出成功尝试编号、配置和文件指纹。对应 `results/0` 保存原 `config.json`、`output.txt` 和评分副本的 `details.txt`、`result.tsv`（实际为逗号分隔无表头）。任何原件、路径、题号、预测、私有日志和逐题数据均留在厂内，禁止对外上传。只通过指定内部渠道交接经审查的简报、指纹及受控记录位置。

## 6. 容量与用时

以下假设没有重试、训练门通过且资源持续可用。一次推理处理一道题计一题次。独立评分另外计入时间。每批的最短墙钟受同批最慢进程限制。两臂冒烟和正式阶段分别最多并行两个独立工作进程，多出的两张卡不会缩短单臂连续采样。

| 模式 | 冒烟批数 | 训练批数 | 正式批数 | 全部推理题次 | 理想同速下关键路径题次 |
|---|---:|---:|---:|---:|---:|
| 四卡预跑，第 4 点通过 | 1 | 2（4、3 个进程） | 1 | 3,420 | 1,410 |
| 四卡预跑，第 5 或 6 点通过 | 1 | 3（4、3、3 个进程） | 1 | 4,020 | 1,610 |
| 多卡按需 | 1 | 4 至 6（首批 2，其后 1） | 1 | 3,020 至 3,420 | 1,810 至 2,210 |
| 单卡 | 2 | 5 至 7 | 2 | 3,020 至 3,420 | 3,020 至 3,420 |

第 4、5、6 点通过时，四卡预跑分别额外处理 400、800、600 题次，全计入开销。融合门失败时同批纯间隔结果也都列作未用。每批等待所有已派发任务结束，一个低阈值分支或共享 BM25 排队就可能拖慢整批。冒烟后请以每批最长实耗之和加预检、调度和重试时间更新排程。只在规划时，可把冒烟及每训练题设为 13 至 25 秒、正式每题 15 至 21 秒（基于旧 5090 用时的假设），则四卡预跑的理想同速墙钟约 5.6 至 10.1 小时，按需并行约 7.1 至 14.2 小时，单卡约 12.0 至 21.5 小时。这里假设评分已摊入、无额外加载和检索竞争。**尚无 H800 实测速度或加速比。**

`accounting.json` 与 `status` 提供以下分项，交回时与正式效果分开列示。

- `invocations` 逐次记录启动器运行的 `wall_seconds`，含本次预检和等待，不含两次启动之间的停机。`completed_wall_seconds` 汇总已返回的各次调用，包括失败退出。`sealed_worker_seconds` 累加每个已封存推理及评分进程的秒数，包含模型加载和等待检索。并发时间段会重叠，不能当单请求时延或整机墙钟。
- `sealed_inference_items`、`sealed_searches`、`sealed_search_seconds` 汇总已封存的推理题次、请求次数和客户端等待 BM25 的累计秒数，不含健康探针。另列共享服务负载和限流状况。`attempts` 的 `selection_role=unused` 及 `unused_items`、`unused_worker_seconds`、`unused_searches` 单列未用预跑消耗，已含在上述总量中。
- `failed_attempt_seconds` 单列有失败记录的尝试耗时。未封存的残缺题次及请求没有完整计数，强杀后缺少计时的阶段由调度器记录补充，不能按零开销处理。
