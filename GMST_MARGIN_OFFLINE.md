# GMST Margin 离线准备与缺件处理

先按[主指南第 1 节](GMST_MARGIN_GUIDE_FACTORY.md)核对分支和调度方提供的完整提交号。命令从仓库根目录执行，路径用仓库外绝对路径。能拉 Git 不代表能访问下载站或获准使用内网服务。公开仓只交工具、版本和指纹。原件留在获准的存储内。

| 已有条件 | 现在可以做 | 仍需确认 |
| --- | --- | --- |
| 仅代码与 Python | 单测、核版本 | `dry-run` 首先读取环境变量 `ASSETS`，未设置时提示“请指定 ASSETS” |
| 收到完整原件包 | 走 A，免转题库 | 模型、依赖和服务仍单独核 |
| 有本地 HotpotQA | 走 B，独立重建四份输入 | 仓内含一份适配文件，另需内部交接五份原件。A、B 择一 |
| 有 BM25 shim | 走 D，保管方核在服索引 | 两个查询返回文本只说明接口可达 |

```bash
set -euo pipefail
umask 077
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
test "$(git rev-parse HEAD)" = "$APPROVED_COMMIT"
test -z "$(git status --porcelain)"
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests -p 'test_gmst_margin*.py'
```

## 五件补齐与验收

已有四份数据和一份适配时只缺五个引擎文件。先完成上面的提交核对，在仓库根执行。`ASSETS` 指向已有的可写输入目录。其 `src/` 应是独立目录，除引擎外不放清单或压缩包。`dry-run` 的“缺少 data.py”只指出遇到的第一个缺件。无需重新安装适配、生成数据或调服务。

1. 已获准挂载 `ENGINE_DROP` 时，令 `PRIVATE_SRC` 直接指向其内含 `data.py` 的目录，跳到第 3 步。已有完整原运行快照时也可直接指向该快照的 `src/`。新环境若只有整包，见 A。
2. 若收到内部交接的 `GMST-Margin-Engine-5.zip`，用 `DROP_ZIP` 指向收到的文件、`DROP_SHA256` 填保管方独立提供的完整归档摘要，`PRIVATE_ROOT` 指向私有可写目录。所有路径均为仓库外绝对路径。先校验再解包，禁止从待验文件自己计算批准值。

```bash
set -euo pipefail
umask 077
: "${DROP_ZIP:?}" "${DROP_SHA256:?}" "${PRIVATE_ROOT:?}"
test "$(sha256sum "$DROP_ZIP" | cut -d' ' -f1)" = "$DROP_SHA256"
stage=$(mktemp -d "$PRIVATE_ROOT/engine.XXXXXXXX")
python -B -m zipfile -e "$DROP_ZIP" "$stage"
export PRIVATE_SRC="$stage/ENGINE_DROP"
```

3. 核对四个数据文件完整字节（包括上下文），再由原 `engine --src` 逐件验收。五个文件共 152,476 字节，完整散列见 [pins.json](gmst_margin/pins.json) 的 `engine`。无需把交接清单放入 `src/`。全程屏蔽 GPU，不需要推理环境。

```bash
set -euo pipefail
: "${ASSETS:?}" "${PRIVATE_SRC:?}"
export ASSETS
python -B - "$ASSETS" <<'PY'
import sys
from pathlib import Path
from scripts.gmst_offline import DATA, external
from gmst_margin.protocol import verify_files
verify_files(external(Path(sys.argv[1])), DATA)
PY
CUDA_VISIBLE_DEVICES="" python -B -m scripts.gmst_offline engine --assets "$ASSETS" --src "$PRIVATE_SRC"
CUDA_VISIBLE_DEVICES="" python -B -m gmst_margin dry-run
```

若此前只有适配文件，预期新增 5 件。重复第 3 步预期新增 0 件，训练 200、开发 1,000。冲突时停止并核对来源，不删改原文件或指纹。省略 `--src` 只会补适配文件。已通过时直接去 C、D，跳过 A、B。拿不到获准的原件时，向保管方索取这五件，勿使用同名替代实现。

## A　已有完整原件包

向保管方索取 `GMST-Hotpot-Margin-ASSETS.tar.gz` 和同级 `SHA256SUMS`。仅走内部文件交接。保管方另传归档和清单各自的 SHA-256，分别注入 `BUNDLE_SHA256` 与 `LIST_SHA256`。`INBOX` 为收件目录，`PRIVATE_ROOT` 为已有的独占私有目录。

```bash
: "${INBOX:?}" "${PRIVATE_ROOT:?}" "${BUNDLE_SHA256:?}" "${LIST_SHA256:?}"
bundle=GMST-Hotpot-Margin-ASSETS.tar.gz
stage=$(mktemp -d "$PRIVATE_ROOT/inputs.XXXXXXXX")
(
  cd "$stage"
  cp "$INBOX/$bundle" "$INBOX/SHA256SUMS" .
  test "$(sha256sum "$bundle" | cut -d' ' -f1)" = "$BUNDLE_SHA256"
  test "$(sha256sum SHA256SUMS | cut -d' ' -f1)" = "$LIST_SHA256"
  tar --no-same-owner --no-same-permissions -xzf "$bundle"
  sha256sum --strict --check SHA256SUMS
)
export ASSETS="$stage/ASSETS"
CUDA_VISIBLE_DEVICES="" python -B -m gmst_margin dry-run
```

应有 11 项通过，`input_sizes` 为训练 200、开发 1000。若收到已解压只读目录，直接将 `ASSETS` 设为同时含 `src/` 和四个 JSON 的目录即可。整包无需 `PRIVATE_SRC`。通过后跳到 C。

## B　仅内传五个引擎文件，现场生成数据

授权快照的 `src/` 仅需交接 `data.py`、`evaluate_.py`、`generate.py`、`main.py` 和 `retriever.py`，合计 152,476 字节。五件须与 [engine 清单](gmst_margin/pins.json) 逐字节吻合，未提供公网链接。无需旧项目树或运行输出。保管方在持有原件的机器上从仓库根执行下段，把新建的 `ENGINE_DROP` 经批准的内部通道交接。收件端将其挂为 `PRIVATE_SRC`，目录下直接是五件。已有全六件时同样适用。

```bash
: "${ORIGINAL_SRC:?}" "${ENGINE_DROP:?}"
python -B - "$ORIGINAL_SRC" "$ENGINE_DROP" <<'PY'
from pathlib import Path
import os, shutil, sys
from gmst_margin.protocol import PINS, verify_files
from scripts.gmst_offline import ADAPTER, external
os.umask(0o077)
src, dest = (external(Path(s)) for s in sys.argv[1:])
pins = {k: v for k, v in PINS["engine"].items() if k != ADAPTER}
verify_files(src, pins)
dest.mkdir(mode=0o700)
for name in pins:
    shutil.copyfile(src / name, dest / name)
verify_files(dest, pins)
PY
```

仓内 [factory_assets/gmst/legacy_generation.py](factory_assets/gmst/legacy_generation.py) 为第六件，873 字节，SHA-256 为 `102574b82468e4c4177373fc7567a056da99cfde89cb84cd5282912c662885e5`。下方 `build --src` 自动补入。若已有本地可写的 `ASSETS`，仅需补这一个文件，可单独执行下段。目标是 `$ASSETS/src/legacy_generation.py`。命令先核仓内原件，目标缺失才排他创建，已有相同文件仅核验，不同则停下。不要向只读挂载补写。

```bash
python -B -m scripts.gmst_offline engine --assets "$ASSETS"
sha256sum "$ASSETS/src/legacy_generation.py"
```

开发集取 `hotpot_dev_distractor_v1.json` 原序前 1,000 题。不要用 fullwiki。训练集对全部 90,447 个题号按 `SHA256(UTF-8("20261015:hotpotqa:" + id))` 升序取前 200。历史构表还排除了开发题、演示、历史题和重复题面，逐题核过这些排除未改变本版前 200 名。不要随机抽样。选题种子与推理种子 42 分开。

`DEV_JSON` 指向开发文件。优先用已有的 distractor 训练 Parquet 两片，`TRAIN_PARTS` 仅含本版训练分片。需有 PyArrow 的准备环境，可与推理环境分开。脚本将 `id` 转为 `_id` 并恢复上下文和支持事实数组。无 PyArrow 或分片不符时用同版 `hotpot_train_v1.1.json`，或返回 A。以下两种 `train` 赋值只选一种。

```bash
train=("$TRAIN_PARTS"/train-*.parquet)
test "${#train[@]}" -eq 2
test -f "${train[0]}"
test -f "${train[1]}"
```

```bash
train=("$TRAIN_JSON")
test -f "$TRAIN_JSON"
```

```bash
: "${PRIVATE_ROOT:?}" "${DEV_JSON:?}"
stage=$(mktemp -d "$PRIVATE_ROOT/rebuild.XXXXXXXX")
export ASSETS="$stage/ASSETS"
engine=()
if [ -n "${PRIVATE_SRC:-}" ]; then engine=(--src "$PRIVATE_SRC"); fi
CUDA_VISIBLE_DEVICES="" python -B -m scripts.gmst_offline build \
  --dev "$DEV_JSON" --train "${train[@]}" "${engine[@]}" --out "$ASSETS"
```

仅在题序、题面与答案投影及四份文件完整字节全部通过后交付新目录。`train-qids.json`、`train.json`、`dev-qids.json`、`dev.json` 应依次为 6,503、1,449,371、32,165、7,189,091 字节。文件散列见[生成器 DATA](scripts/gmst_offline.py)，题序与投影见 [pins.json](gmst_margin/pins.json)。上下文、支持事实或字段不符也停止，禁止补空或改指纹。无源码时只生成数据。收到内部五件后执行下段。若 `build --src` 已拷入，重复执行只核验，不覆盖。

```bash
: "${PRIVATE_SRC:?}" "${ASSETS:?}"
python -B -m scripts.gmst_offline engine --assets "$ASSETS" --src "$PRIVATE_SRC"
python -B -m gmst_margin inspect --src "$ASSETS/src" \
  --train-ids "$ASSETS/train-qids.json" --dev-ids "$ASSETS/dev-qids.json"
CUDA_VISIBLE_DEVICES="" python -B -m gmst_margin dry-run
```

## C　离线环境与大文件

[固定取件表](gmst-margin-sources.tsv)列出文件名、字节、SHA-256 和下载地址。由获准的外部制品保管方按表取件并经内部渠道转入。共 37 项，含 20 个发行文件、15 个 Torch 的 CUDA 或 Triton 依赖和两个数据目标。发行文件散列来自官方发行说明或包索引，数据散列来自实验原件。表中列出的文件不能单独组成完整轮子目录。

- [HotpotQA 训练 v1.1](http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_train_v1.1.json) 566,426,227 字节，[开发 distractor v1](http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json) 46,320,117 字节。[官网](https://hotpotqa.github.io/)列出这些地址，尚未确认下载端可用。优先使用现场原件或 A 的冻结切片。不得换数据版本。
- [英文模型 3.7.1](https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl) 12,803,381 字节，搭配 spaCy 3.7.2。按 wheel 交付，不依赖包镜像能搜索到它。
- 历史环境 CPython 3.9.23、PyTorch 2.8.0、CUDA 12.8。实际发行元数据为 `torch==2.8.0`，优先复用已验环境或使用表中同版本 PyPI cp39 Linux 文件（888,024,302 字节）。表中另列的 `2.8.0+cu128` cp39 文件为 889,140,355 字节，构建来源和散列有别，须另核准，不能混放或当作同一文件。[cu128 官方索引](https://download.pytorch.org/whl/cu128/torch/)的 cp39、cp310 轮子需 Linux x86_64、glibc ≥2.28。cp310 仅供辨别 ABI，不据此改历史解释器。不混装 CPU、其他 CUDA 或异 ABI 构建。`QWEN3_DIR` 要核 [model 清单](gmst_margin/pins.json)全部十二项，含五个权重分片。小文件通过不代表权重通过，缺件按指纹向模型保管方索取。
- [依赖版本](gmst-margin-requirements.txt)列出运行器记录的 16 项和 BEIR 所需的 pytrec-eval。即使使用 shim，引擎仍会导入检索依赖。BEIR 1.0.1 在 PyPI 只有源码包，[固定 setup.py](https://github.com/beir-cellar/beir/blob/c3334fd5b336dba03c5e3e605a82fcfb1bdf667d/setup.py#L22-L30) 要求 Elasticsearch 7.9.1、sentence-transformers、FAISS、datasets、pytrec_eval。不要使用近似版本的现有共享环境。

**厂内禁止从 pytrec-eval 0.5 源码触发安装、生成元数据或构建。** [固定构建脚本](https://github.com/cvangysel/pytrec_eval/blob/0d8571efc2dea5a792358410d5affbe0ad383602/setup.py#L17-L62) 在缺少 `trec_eval/trec_eval.h` 时会尝试联网，`--no-index` 无法阻止。厂内只接收已核 CPython 3.9 对应 wheel。若需外部制轮，制品方须先备齐 [NIST trec_eval v9.0.8](https://github.com/usnistgov/trec_eval/archive/v9.0.8.tar.gz)（提交 `d95ca64e14a47d763ae349fb65e6d8cde4141dbd`，未见官方归档 SHA-256）。核对树和获取记录后，将完整 C 源和头文件放入解开的 pytrec-eval 源根目录下的 `trec_eval/`，配齐 Python 开发头、C/C++ 工具链和构建后端，在断网的匹配平台制轮。无法核准则向内部制品方索取已验 wheel。

### 复用现场轮子

先在已有环境运行 `CUDA_VISIBLE_DEVICES="" python -B -m scripts.gmst_offline env` 查看缺件和版本差异。已安装的同名包不能充当可转交的 wheel。若已有获准的本地轮子池，将 `LOCAL_WHEELS` 设为该目录。用匹配的 CPython 3.9、Linux x86_64 环境，按[哈希清单](gmst-margin-cp39-wheels.lock)从池中筛出 14 项指定的 PyPI 发行轮子和 15 项 Torch 依赖。该清单对应[取件表](gmst-margin-sources.tsv)的文件与 SHA-256，其中 PyArrow 两个已核平台构建择一。不得把其它 Torch 构建混入。

```bash
set -euo pipefail
: "${LOCAL_WHEELS:?}" "${WHEELHOUSE:?}"
test -d "$LOCAL_WHEELS"
test ! -e "$WHEELHOUSE"
mkdir -m 700 "$WHEELHOUSE"
python -m pip download --no-index --no-cache-dir --find-links "$LOCAL_WHEELS"   --only-binary=:all: --no-deps --require-hashes   -r gmst-margin-cp39-wheels.lock -d "$WHEELHOUSE"
python -B -m scripts.gmst_offline verify "$WHEELHOUSE"/*.whl
```

此步仅从本地文件池筛选。缺件时交制品方按固定文件名和散列从获准来源备齐，摘要不符或仅有同名包时不得替换。仍需单独补英文模型、BEIR、pytrec-eval 三件 wheel，以及其它传递依赖。禁止在厂内对 pytrec-eval 源码运行 pip。完整安装须通过后续离线安装和 `pip check`，缺件筛选不能代替验收。

由获准的制品方在匹配的 Python ABI、系统和架构下准备 `WHEELHOUSE`，内含本次指定版本、CUDA 运行库和全部传递依赖的轮子。源码包另存。下段展示已取得三件时的校验及 BEIR 离线制轮。`BUILD_PYTHON` 指向已有构建后端、setuptools 和 wheel 的专用解释器。其余表内文件也逐件传给 `verify`。构建产物按实际字节重新生成清单，不能套用源码包散列。厂内只装轮子。

```bash
python -B -m scripts.gmst_offline verify \
  "$WHEELHOUSE/en_core_web_sm-3.7.1-py3-none-any.whl" \
  "$WHEELHOUSE/transformers-4.51.3-py3-none-any.whl" "$SOURCES/beir-1.0.1.tar.gz"
"$BUILD_PYTHON" -m pip wheel --no-index --no-deps --no-build-isolation \
  --wheel-dir "$WHEELHOUSE" "$SOURCES/beir-1.0.1.tar.gz"
WHEEL_SHA256=$(python -B -m scripts.gmst_offline snapshot --create "$WHEELHOUSE" "$WHEEL_LIST")
printf '%s\n' "$WHEEL_SHA256"
```

制品方在隔离环境用下段实际安装、跑通 `pip check` 后交付。清单放在目录之外，清单本身的摘要经可信渠道另传 `WHEEL_SHA256`。接收端使用同一清单与命令，从全新虚拟环境 `VENV` 离线安装。不修改共享环境。已有匹配环境时只核版本和导入。

```bash
: "${WHEEL_SHA256:?}"
actual=$(python -B -m scripts.gmst_offline snapshot "$WHEELHOUSE" "$WHEEL_LIST")
test "$actual" = "$WHEEL_SHA256"
test ! -e "$VENV"
"$PYTHON39" -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install --no-index --only-binary=:all: --find-links "$WHEELHOUSE" -r gmst-margin-requirements.txt
python -m pip check
CUDA_VISIBLE_DEVICES="" python -B -m scripts.gmst_offline env
```

```bash
CUDA_VISIBLE_DEVICES="" python -B -m scripts.gmst_offline model "$QWEN3_DIR"
```

## D　核对索引与启动

现场保管方确认入口授权、在服进程实际使用的只读目录、Wikipedia18 来源、21,015,324 段及索引配置。现有 shim 须获服务与并发额度许可，分析器与参数符合[仓内实现](scripts/bm25_shim.py)，且快照已核。服务无需重启。不能从端口、探针、目录名或 ES 摘要推算 `WIKI_SNAPSHOT`。尚未获准时等待运营方提供只读 BM25，不换检索器。

保管方已有清单时按主指南验证。若缺清单，可在不可变快照上用下段生成，清单放在目录之外。将清单 SHA-256 和对应的在服路径、服务标识、批准并发数一并内部交接。出现链接、目录变动或清单差异时停下核查。

```bash
python -B -m scripts.gmst_offline snapshot --create "$INDEX_DIR" "$INDEX_MANIFEST"
python -B -m scripts.gmst_offline snapshot "$INDEX_DIR" "$INDEX_MANIFEST"
```

在推理环境配置获准的 `BM25_URL`，包含末级索引名。将获准的清单摘要填入 `WIKI_SNAPSHOT`。本地挂载上述工具生成的快照时再比一次。远端托管时由保管方核验并给摘要，不设 `INDEX_DIR`。若走原 Elasticsearch 接口，按主指南选 `BM25_KIND=es` 并清除 `WIKI_SNAPSHOT`。两类入口只选一个。

```bash
export BM25_KIND=shim BM25_URL WIKI_SNAPSHOT
: "${BM25_URL:?}" "${WIKI_SNAPSHOT:?}"
if [ -n "${INDEX_DIR:-}" ]; then
  actual=$(python -B -m scripts.gmst_offline snapshot "$INDEX_DIR" "$INDEX_MANIFEST")
  test "$actual" = "$WIKI_SNAPSHOT"
fi
```

最后回到[主指南第 3、4 节](GMST_MARGIN_GUIDE_FACTORY.md)。新建独立 `JOB`，先 `check`，通过后才按第 4 节启动一个四卡进程管理器。只有调度器已明确分配同机设备和检索并发额度才运行，不能停止其他进程。环境、索引或原件变更后另建 `JOB`。
