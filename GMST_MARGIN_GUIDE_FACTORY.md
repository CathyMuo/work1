# 厂内执行指南 · Qwen3-8B 在 HotpotQA 上的融合与纯间隔对照

只运行本页这一组实验。两臂使用同一台机器、同一张已分配的卡、同一个只读 Wikipedia18 BM25 和同一份私有 GMST 引擎。训练集只用来按检索次数选阈值。正式评估 1,000 题，种子 42。即使本地有历史融合结果，也要在本环境完整跑两臂。保留所有方向的结果，禁止换种子、根据开发集调参或拼接旧分数。

## 1. 取得分支和运行环境

在 Linux 上的独立目录拉取已核准提交。由任务调度方提供 `APPROVED_COMMIT`（完整提交号）和下文的资产路径。缺原件、权限或服务时先返回缺项。不要启动其他队列。代码不需要公网检索、Infini-gram 或模型仓库访问。

```bash
set -euo pipefail
umask 077
git clone --single-branch --branch gmst/qwen3-hotpot-margin-factory \
  https://github.com/CathyMuo/work1.git gmst-margin
cd gmst-margin
test "$(git rev-parse HEAD)" = "$APPROVED_COMMIT"
test -z "$(git status --porcelain)"
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

优先激活厂内已核的 GMST 环境。StepRead 的模型目录和索引服务可以先检查复用，其基础依赖、FlashRAG 题号和六条提示无法直接代用。原环境使用 Python 3.9、PyTorch 2.8.0 的 CUDA 12.8 构建、Transformers 4.51.3。若需另配，在专用环境从厂内已批准的离线轮子目录补齐依赖。下面的 `WHEELHOUSE` 需包含对应平台的 GPU 构建、英文 spaCy 模型及传递依赖。保留完整环境版本，不在共享环境就地升级。

```bash
# 仅在缺少既有环境时执行本段，先激活匹配 Python 和驱动的独立环境
python -m pip install --no-index --find-links "$WHEELHOUSE" \
  torch==2.8.0 transformers==4.51.3 tokenizers==0.21.4 accelerate==1.10.1 \
  spacy==3.7.2 en-core-web-sm==3.7.1 datasets==2.14.1 pyarrow==20.0.0 \
  pandas==2.3.3 numpy==1.26.4 tqdm==4.67.3 beir==1.0.1 elasticsearch==7.9.1 \
  sentence-transformers==4.0.1 faiss-cpu==1.13.0 safetensors==0.7.0
python -m pip check
```

## 2. 准备仓库外的原件

由获授权的保管方在厂内挂载下列只读原件。可直接用已整理的 `ASSETS`。若以散件交付，设置下列变量后执行一次链接命令。`PRIVATE_SRC` 指向原运行的源码目录，训练和开发材料各由题号清单与对应原始 JSON 两件组成。`ASSETS`、`JOB` 和 `QWEN3_DIR` 均为不同的仓库外绝对路径。`JOB` 留给启动器创建。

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

- 以历史融合运行的六个生效文件为准，逐文件 SHA-256 见 [pins.json](gmst_margin/pins.json) 的 `engine`。优先使用运行快照，不能仅比对项目名或 Git 分支。`src` 中只放这六个文件。由 `HotpotQA.examplars` 原序前八条生成示例，渲染后指纹以 `61b2e8c8fcc4` 开头。引擎初始草稿按原实现分块拼接，问题紧接 `Question:`。缺标续写沿用原评分器的 HotpotQA 指令模板。
- `train-qids.json` 用独立的官方训练 200 题清单（抽取种子 20261015），`dev-qids.json` 用原开发 1,000 题清单。可用原清单对象或同序字符串数组。逐行题号加换行的 SHA-256 前缀分别为 `59a728e3790a` 和 `4b6a5cc919a9`。数据文件为原 HotpotQA 数组，每行对象含 `_id/question/answer/context`。优先使用同序预切片。也可给完整训练文件按清单提取、完整开发文件取前千，前提是题号、顺序和题面答案完全匹配。拒绝重复目标、缺题、错序及训练、开发和示例之间归一后题面重合。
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
export BM25_URL BM25_KIND
: "$BM25_URL" "$BM25_KIND"
if [ "$BM25_KIND" = shim ]; then
  (cd "$INDEX_DIR" && sha256sum --check "$INDEX_MANIFEST")
  WIKI_SNAPSHOT=$(sha256sum "$INDEX_MANIFEST" | cut -d ' ' -f 1)
  export WIKI_SNAPSHOT
else
  unset WIKI_SNAPSHOT
fi
python -B -m gmst_margin check
```

远端托管的 shim 由保管方先校验索引并传入 `WIKI_SNAPSHOT`，可省略本机 `sha256sum` 两步。shim 用单字段和 StandardAnalyzer，未拆出原 ES 的标题字段。服务探针不能证明完整语料相同。`matches_historical_es` 仅表示文档数、UUID、映射与分段摘要是否匹配参考值。即便匹配，仍只比较本次同环境的两臂。`check` 不生成文本，子进程屏蔽 GPU，实测引擎导入、Transformers 版本和 spaCy 词性与分句管线。预检会访问指定的内网服务并在 `JOB` 冻结输入、环境和探针。

## 4. 单卡执行和恢复

由调度器注入 `GPU` 为本进程获准使用的单个数字序号，应与 `nvidia-smi`、PCI 顺序和已有 `CUDA_VISIBLE_DEVICES` 分配一致。不要改写调度器分配或自动抢占空卡。使用持久作业执行，`JOB` 全程不变。完成上面的预检后按以下命令无人值守运行。

```bash
export GPU
: "$GPU"
python -B -m gmst_margin all
```

如需拆成调度阶段，依次运行 `smoke`、`calibrate`、`run`。每步会复核已有前置阶段并跳过已封存的计算。`run` 与 `all` 均能从头运行。每次进入都重新核验模型、源码和资产。查看进度只需 `JOB`。

```bash
python -B -m gmst_margin status
```

| 阶段 | 工作与硬性约束 |
|---|---|
| 冒烟 | 两臂各取训练前 10 题，各跑推理及原评分。融合阈值 0.3047，纯间隔初值 0.3250。`matches_training_prefix` 只比较历史融合训练前十条的题号、输出和调用摘要。差异记录在案，不以此挑种子。 |
| 训练 | 融合固定 0.3047 跑完 200 题，距原目标 395 次超过 20 次则报 `fusion_outside_target`，停止并核环境。纯间隔另跑 4 至 6 个完整候选，禁止读取开发分数或用冒烟替代。 |
| 封存 | 在 0 至 0.65 之间二分，保留四位小数，中点逢半向上。总调用大于 395 就提高下界，否则降低上界。从第 4 个点起取所有已试点中距 395 最近者，同差取最早。差不超过 20 即封存，否则试到第 6 个，仍失败则报 `calibration_failed`，不进正式集。 |
| 正式 | 先融合，再纯间隔，各按原序连续推理 1,000 题，再各自评分。每个阶段检查实际命令配置、权重、生成参数、题序、唯一性、检索次数与逐题评分。训练和开发均不拼接不同进程的随机轨迹。 |

每次推理以 `main.py -c request.json`、评分以 `evaluate_.py --dir results/0` 的参数执行核过哈希的私有原文件。包装层绑定检索服务、限制本地加载并记录调用。每次独立运行从种子 42 开始，原始连续采样，BF16、推理 eager 注意力、单次生成上限 128、温度 0.7、top-p 0.8、top-k 20、重复惩罚 1.05。两个条件均保留 `trigger_policy=js_kl_margin` 和 `trigger_ablation=none`。按反向概率间隔、分布变化、注意力证据不足的顺序，融合权重为 0.45/0.35/0.20，纯间隔为 1/0/0，运行时逐次检查生效值。保留实词门控、EWMA（旧值权重 0.65）、严格大于阈值、原切点与回退、`real_words` 注意力查询（最多 35）和 BM25 前三段。同一实现仍计算辅助信号，纯间隔不代表删去注意力计算。原历史目录标签曾写 0.25，执行取 `hallucination_threshold=0.3047`。

中断后先确认旧子进程已退出，再以同一环境、目录和卡重发 `all`。并发写入被锁拒绝。已封存阶段检查完整性后复用，未封存阶段保留旧尝试并从第 1 题重跑。评分中断只重跑该评分。遇到哈希、配置、设备、索引变化或训练失配，保留现场并回报原因，禁止删改封存、替换指标或把异常点当正式配平结果。若必须更换环境，另立目录并从头配对，不合并结果。

## 5. 交回验收

以 `state.json` 中 `all` 或 `run` 成功完成且 `summary.json`、`calls.json` 完整为准。若训练停止，只报停止阶段、`selection.json` 中已有记录和故障原因。失败尝试的日志在对应阶段的时间戳目录内。下列命令只在厂内查看。

```bash
git rev-parse HEAD
python -B -m gmst_margin status
python -m json.tool "$JOB/summary.json"
sha256sum "$JOB"/{protocol,smoke,selection,summary,calls}.json
```

1. 内部简报列提交号、协议和模型指纹、包版本、索引类型及摘要、设备摘要、冒烟、训练全部阈值及总调用、选点、两臂正式分母、实际调用和两套 EM/F1。`protocol.json` 记录环境、输入和检索探针，`pins.json` 记录原件哈希。`calls.json` 依照冻结开发题序保存两列逐题次数，可按 `input/dev/ids.json` 在厂内对齐。对照 `summary.json` 的 `per_item_sha256`。
2. `formal` 的 `mean_calls` 为次/题，`stats` 按推理、评分分开记录实际 `generate` 次数、输入与新生成 token、注意力前向次数和分配/保留显存峰值（字节）。`seconds` 含该子进程载入时间。`totals.token_count` 是旧引擎的重分词计数。`scoring` 的 `em/f1` 为百分制原评分，按原规则在正偏移处依次截断 `Question:`、`#10000000`、`Note:`，缺少区分大小写的 `the answer is` 时原评分器续写最多 20 token。`missing` 核对实际续写次数。`empty_em/empty_f1` 在同一批预测上将缺标行记零，分母不变。这一口径也惩罚格式。
3. `paired` 差值均为融合减纯间隔。`abs_mean_gap` 是均值差的绝对值，`mean_item_gap` 是逐题绝对差的均值。前者 ≤0.10 才标 `close_calls`，超出标 `different_call_points`。禁止正式集回调。只有调用接近且两种 F1 差均为正，才支持这个单点的融合增量。持平、反向、评分方向改变或调用失配均原样报告。平均调用接近不意味着等成本或每题分配一致。
4. 每臂 `infer` 和 `score` 的 `sealed.json` 给出成功尝试编号、配置和文件指纹。对应 `results/0` 保存原 `config.json`、`output.txt` 和评分副本的 `details.txt`、`result.tsv`（实际为逗号分隔无表头）。任何原件、路径、题号、预测、私有日志和逐题数据均留在厂内，禁止对外上传。只通过指定内部渠道交接经审查的简报、指纹及受控记录位置。

**工期只作排程参考。** 历史单卡 5090 融合目标点训练 200 题约 3,382 秒，正式千题约 16,861 秒。此次同场复跑融合，共 20 + 200 + (4 至 6) × 200 + 2,000，即 3,020 至 3,420 题次。按冒烟与训练 13 至 25 秒/题、正式 15 至 21 秒/题估算约 12.0 至 21.5 GPU 小时，未含资源准备、排队、重试和额外验收。纯间隔与现场 GPU 尚无实测，先按冒烟和第一轮训练实耗更新估时。
