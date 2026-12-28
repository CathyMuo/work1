# 智能体强化学习预实验：执行指南

这份指南写给负责准备和执行的 agent。代码全在 `agentrl/`，与仓库里其它实验互不影响。从环境准备到结果回传，按顺序做即可。

> **仅准备旧数据时**，直接执行第八节「本次只回传既有从头采样明细」。
>
> **做案二 CPU 首筛时**，直接执行第八节「旧局动作后缀的 CPU 首筛」，只回传该命令的聚合 JSON。

## 一、要回答的问题

用强化学习训练会多步操作的语言模型时，常把同一道题跑 8 次，靠“有的成功、有的失败”来判断哪步走得好。如果 8 次全败或全胜，这一组就几乎学不到东西。对付这种白跑的组有两种办法：

- **扔掉重跑**：丢掉没用的组，换新题再采，直到凑够。很多论文用它涨分，但它多花了步数。
- **从半路起步**：题太难时，先按数据自带的标准走法替模型走几步，让它从半路接着做，成功率调到一半左右。

预实验只问一件事：**模型走的总步数相同时，从半路起步是不是比扔掉重跑学得更好。**

共训练六种方法，模型都是 Qwen2.5-3B-Instruct，环境都是 ALFWorld：

| | 白跑的组不管 | 扔掉重跑 | 从半路起步 |
|---|---|---|---|
| 功劳按整局算（GRPO） | 1 `grpo-plain` | 2 `grpo-resample` | 3 `grpo-midstart` |
| 功劳按每一步算（GraphGPO） | 4 `graph-plain` | 5 `graph-resample` | 6 `graph-midstart` |

表里的数字就是命令行参数 `--arm`。

流程：准备环境和数据 → 只读自检 → 四级冒烟 → 第一道检查（不训练）→ 第一遍六种训练 → 判定 → 需要时换种子跑第二遍 → 回传。

**几条规矩：**

- 冒烟和正式都用四张 H800。用哪几张卡、什么时候跑由执行方安排。占卡的保活训练可以随时暂停；不暂停的话显存不够。
- 代码里没有时间上限，本指南里的耗时都是推算，超过了也不要停。
- 冻结参数都在 `agentrl/protocol.py`，不要改。唯一可以改的是两项显存设置（见第七节）。
- 不要改动仓库里的其它实验，也不要装进已有的环境。

## 二、准备独立环境

要求 Python 3.10、CUDA 12.4 版的 torch 2.6.0。最难装的是 vLLM，所以推荐从已经能跑 vLLM 的环境克隆。

**办法一（推荐）：克隆现有的 vLLM 环境。** 厂内已有一个环境装着 torch 2.6.0、vLLM 0.8.5.post1、transformers 4.51.1、ray 2.60.0、xformers 0.0.29.post2，正好是需要的版本。

```bash
conda create -y -n agentrl --clone <上面那个环境的名字>
conda activate agentrl
pip install tensordict==0.9.1 omegaconf codetiming accelerate pandas psutil packaging einops
pip install alfworld==0.4.2 textworld==1.6.2
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

装完确认前面几项没有被连带换掉：

```bash
pip list | grep -i -E "^(torch|vllm|transformers|tensordict|ray|xformers|flash|alfworld|textworld) "
```

- **torch、vllm、transformers 被换了版本**：删掉环境重来，后几条命令加 `--no-deps`，再按报错逐个补缺的包。
- **flash-attn 编译不过**：厂内几个强化学习环境里装着同一版本，Python 都是 3.10，torch 都是 2.6.0。优先找 pip 缓存里编译好的 wheel；没有就把那边 `site-packages` 里的 `flash_attn` 目录、`flash_attn_2_cuda` 开头的 `.so` 文件和 `flash_attn-*.dist-info` 目录复制过来。还不行就不装，运行前设 `export AGENTRL_ATTN=sdpa`。结果口径不变，但会慢、显存占用更大，冒烟第四级要重点看显存。六种方法必须用同一种设置。
- **alfworld 装不上**：厂内也有装着 alfworld 0.4.2、textworld 1.6.2 的环境，可以照它的包版本装。

**办法二：从头新建。** `conda create -n agentrl python=3.10`，先装 torch 2.6.0（cu124；PyPI 上的 2.6.0 就是 cu124 版），再装 `agentrl/requirements.txt` 里的其余各项，flash-attn 最后单独装。

**环境里不要装 verl。** 训练用的 verl 子集已经收在 `agentrl/third_party/`，程序会把它排在最前面，并检查导入的确实是它。

版本能放宽多少：ray 2.41 以上都可以；vllm 0.8.5 与 transformers 4.51.1 请按写明的装，换版本要先回传说明。

## 三、模型和数据

### 环境变量

| 变量 | 指向哪里 | 必填 |
|---|---|---|
| `AGENTRL_MODEL` | Qwen2.5-3B-Instruct 的模型目录本身（里面直接有 `config.json`） | 是 |
| `AGENTRL_ALFWORLD_DATA` | ALFWorld 数据：`json_2.1.1` 目录，或它的上一级 | 是 |
| `AGENTRL_RUNS` | 运行目录，默认是仓库里的 `runs/` | 否 |
| `AGENTRL_ENV_WORKERS` | 环境进程数，默认 128。可用 CPU 少于 32 核时设 64 | 否 |
| `AGENTRL_ATTN` | 默认 `flash_attention_2`；没装 flash-attn 时设 `sdpa` | 否 |

运行目录请放在重启后不会清空的盘上，至少留 700 GB：每次运行保留一份断点，约 37 GB，两遍共 12 次。

### 模型

- **本轮**：`Qwen2.5-3B-Instruct`，厂内已有。需要 `config.json`、`generation_config.json`、`tokenizer.json`、`tokenizer_config.json` 和全部 `.safetensors`。自检会核对结构和参数个数（3,085,938,688），并打印每个权重文件的大小与 SHA-256，请一并回传。
- **以后可能用**：`Qwen2.5-7B-Instruct`，厂内已有，本轮不用。

### ALFWorld 数据

只用文字版游戏文件 `game.tw-pddl`，不需要图像版，也不需要 `traj_data.json`。目录结构：

```
json_2.1.1/
  train/        3,553 道，训练用
  valid_seen/     140 道，见过的房间，评测用
  valid_unseen/   134 道，没见过的房间，评测用
  valid_train/    200 道，本实验不用
```

**先核对厂内现有的那份。** 厂内已有 4,027 个 `.tw-pddl` 文件，数量对得上。还要确认两点：每个文件都带 `walkthrough`（标准走法），内容与官方包一致。运行第四节的自检就会核对，看 `data.walkthrough` 和 `data.fingerprint` 两行：

- 两行都是 `PASS`：直接用，不必下载。
- 任何一行是 `FAIL`：换成官方包，解压后把 `AGENTRL_ALFWORLD_DATA` 指过去。

| 文件 | 来源 | 大小 | SHA-256 |
|---|---|---|---|
| `json_2.1.3_tw-pddl.zip` | `https://github.com/alfworld/alfworld/releases/download/0.4.2/json_2.1.3_tw-pddl.zip` | 36,507,267 字节 | `5df77ea759f2211a4106082839ddbbb790f1ba4e7d097ed732cf453f72aa36cf` |

解压后根目录名就是 `json_2.1.1`，这是官方的命名，不是版本弄错了。取不到 GitHub 时请回传说明，由我们想办法送进去。

本轮不需要 WebShop，也不需要 Qwen2.5-1.5B。

## 四、只读自检

以下命令都在仓库根目录、`agentrl` 环境里执行。

```bash
python -m unittest discover -s tests -p "test_agentrl_*.py"
python -m agentrl.preflight
```

- 第一条是单元测试，约一分钟，应全部通过。装了 torch 时不应有跳过的项。
- 第二条不联网、不占显存、不写运行目录，约两分钟。逐行打印 `PASS` / `WARN` / `FAIL`，最后一行是 `SUMMARY`。

**把第二条的全部输出整段回传。** 有 `FAIL` 就先修好再往下走；`WARN` 可以继续，但要说明原因。

| 出现 | 怎么办 |
|---|---|
| `FAIL package.*` 或 `FAIL import.*` | 按第二节补装 |
| `WARN gpu.*` 空闲显存不够 | 先暂停保活训练 |
| `FAIL model.config` | 环境变量指错了模型 |
| `FAIL data.*` | 按第三节换官方包 |
| `FAIL env.*` | alfworld 或 textworld 装得不对，把该行回传 |

## 五、分级冒烟

一级一级做，前一级通过再做下一级。第二到四级的最后一行是 `SMOKE <名字> PASS failed_checks=0`，出问题时是 `FAIL`。先建日志目录：

```bash
mkdir -p runs/agentrl
```

**第一级：标准走法重放（只用 CPU，约 5 分钟）**

```bash
python -m agentrl.check_one --part replay 2>&1 | tee runs/agentrl/smoke1.log
```

预期：`REPLAY ok=200/200 PASS`。

**第二级：四卡只采样（约 10 分钟）**

```bash
python -m agentrl.smoke --step sample 2>&1 | tee runs/agentrl/smoke2.log
```

预期：同一道题的 8 个首步回答不全相同；格式合格率高于 0.5；从最后一步开始的 32 局里至少成功一局；会打印两段完整的提示和回答，请看一眼是否正常。

**第三级：小规模训练与续跑（约 40 分钟）**

```bash
python -m agentrl.smoke --step train 2>&1 | tee runs/agentrl/smoke3.log
python -m agentrl.smoke --step resume 2>&1 | tee runs/agentrl/smoke4.log
```

预期全部 `PASS`。几项检查的含义：

| 检查项 | 看什么 |
|---|---|
| `weight_sync` | 采样时的概率与训练模型重算的概率平均只差 0.03 以内。超过说明采样端用的不是当前权重 |
| `sampler_follows_training` | 采样端更接近更新后的模型，而不是原始模型 |
| `model_moves` | 模型确实在变 |
| `resume.weights_restored` | 续跑后没有退回原始模型 |

**第四级：正式大小做两次更新加一次完整评测（约 40 分钟）**

```bash
python -m agentrl.smoke --step full 2>&1 | tee runs/agentrl/smoke5.log
```

预期 `PASS`，并打印每次更新的耗时、显存和按此速度推算的总时间。爆显存就按第七节改微批量后重做这一级。

**回传什么：** 各级日志里所有以 `SMOKE` 或 `REPLAY` 开头的行，以及第二级打印的两段提示和回答。失败时再加上：

```bash
python -m agentrl.report --smoke
```

它会把冒烟运行的结果和 `failed.json` 整理成可粘贴的文本，见第八节。

**冒烟全部通过并回传后，等确认再开始正式运行。**

## 六、正式运行

一条命令从头跑到尾，建议放在 tmux 里：

```bash
python -m agentrl.run_all 2>&1 | tee -a runs/agentrl/run_all.log
```

它会依次做：

1. **第一道检查**（不训练）。没通过就停，不会开始训练。
2. **第一遍**，种子 1，顺序是 4、5、6、2、3、1。先跑 4，因为总步数由它定。
3. 判定第一遍，打印结论。
4. 方法 5 接着补满 75 次更新，用来和公开论文的涨幅对照。
5. 第一遍结论是继续时，用种子 2 跑**第二遍**六种，再做最终判定。

每次运行是独立进程，跑完就释放显存。也可以单独执行某一项：

```bash
python -m agentrl.check_one
python -m agentrl.train --arm 4 --seed 1
python -m agentrl.train --arm 5 --seed 1 --extend
python -m agentrl.judge
```

**请在这三个时间点各回传一次：** 第一道检查结束、第一遍结束、全部结束。

### 耗时推算

按四张 H800、3B 模型推算，不是实测。冒烟第四级之后请按实测值重估。

| 项目 | 推算 |
|---|---|
| 第一道检查 | 1–3 小时，模型约走 13 万步 |
| 一次更新 | 3–8 分钟 |
| 一次运行（含评测和存盘） | 5–12 小时 |
| 第一遍六种 | 30–72 小时，方法 5 补满另加 3–20 小时 |
| 第二遍六种 | 30–72 小时 |

## 七、停下、续跑和出错

- **想停下**：`touch runs/STOP`（改过 `AGENTRL_RUNS` 时放在那个目录下）。训练会在当前这次更新做完后存好断点再退出；第一道检查在当前这一部分做完后退出。
- **接着跑**：删掉 `runs/STOP`，重复同一条命令。`run_all` 会跳过已完成的，自动续跑没做完的。单独执行的命令要自己加 `--resume`。
- **被直接杀掉也没关系**：每 5 次更新和每次评测后都存断点，最多丢 5 次更新。重复同一条命令即可。
- **运行目录已存在时会拒绝覆盖。** 不要手动删除目录来绕过，先回传说明。
- **出错**：运行目录里会有 `failed.json`，`run_all` 停在那里。先回传；确认是机器故障一类可以继续的原因后，加 `--retry-failed` 接着跑。
- **爆显存**：只能改下面两项，并且所有运行一起改。

```bash
python -m agentrl.run_all --set train.micro_batch_per_gpu=8 --set train.gpu_memory_utilization=0.4
```

微批量只能取 8 或 4。这两项不影响算法，但六种方法要一致，最好在冒烟第四级就定下来：`python -m agentrl.train --arm 4 --seed 1 --smoke mem-try --max-updates 1 --eval-games 16 --set train.micro_batch_per_gpu=8`。

- **环境出错**：某一局卡死或崩溃时会自动换进程重来，日志里有“环境出错”。一次运行累计超过 20 次就会停下，请回传。

磁盘上每次运行的目录里有：`run.json`（全部设置与代码散列）、`metrics.jsonl`（每次更新一行）、`evals.jsonl`（每次评测一行）、`episodes/`（每次更新的完整走法，请保留，后续分析要用）、`ckpt/`（只留最新断点）。

## 八、回传结果

### 本次只回传既有从头采样明细

使用已经在第一道检查结束时保存的从头采样（scratch）。整个导出只用 Python 3 标准库和 CPU。无需安装环境、加载模型、暂停保活或重新运行任何检查。若旧文件缺失或不可读，回传脚本产生的文件状态和仍可读取的字段。

在仓库根目录运行下方命令。它只读旧运行的 `run.json`、`done.json`、`part_scratch.json` 和 `episodes/scratch.jsonl.gz`，所有输出写到标准输出。默认读取 `runs/agentrl/check1`。旧运行使用了 `AGENTRL_RUNS` 时，先把该变量设为当时的运行根目录。

- **布局分组**　如果能确认本次旧运行沿用通过数据指纹自检的官方 ALFWorld 文件，且保留了官方任务目录命名，在执行前设置 `export AGENTRL_SCRATCH_LAYOUT=official`。脚本按任务目录最后的 `sceneNum` 分组，再转换为 `L001` 一类的匿名编号。同一个场景里的不同任务与 trial 共用编号。目录命名依据见 [ALFWorld 数据说明](https://github.com/alfworld/alfworld/blob/master/alfworld/data/README.md#file-structure)。
- **其他可信来源**　若有经核验的布局映射，设置 `AGENTRL_SCRATCH_LAYOUT_MAP` 指向本地 JSON 文件，其键为原题标识、值为同房间共用的字符串或整数。映射优先于官方目录选项。两种依据都不具备时，留空并说明缺少布局依据。不要把每个 trial 或每种题型当作独立布局。映射文件和原始场景号仅在本机使用。
- **回传字段**　元数据块包含原检查的配置、代码和模型指纹、完成状态、`mixed` 判定、原摘要、导出对账与批计数。逐局表包含匿名题号、题型、匿名布局簇、组与副本编号、起点和步数上限、胜负、模型步数、格式无效步数。格式无效步数为 `valid` 中的零数，与环境是否接受动作是两个口径。批计数中的模型步已包含失败重试，额外开销单独保留在批级。缺值以 JSON 的 `null` 或 CSV 空单元格表示缺失，数字 0 表示实测为零。

```bash
python3 -B - <<'PY'
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

runs = Path(os.environ.get("AGENTRL_RUNS", "").strip() or "runs")
root = runs / "agentrl" / "check1"
sources = {}

def read_object(label, path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        sources[label] = "missing"
    except (OSError, ValueError):
        sources[label] = "unreadable"
    else:
        sources[label] = "ok" if isinstance(value, dict) else "invalid"
        if isinstance(value, dict):
            return value
    return {}

def count(value):
    return value if type(value) is int and value >= 0 else None

def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None

def fingerprint(value):
    return value if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{16}", value) else None

def flag(value):
    return value if type(value) is bool else None

def block(name, payload):
    digest = hashlib.sha256(payload.encode("ascii")).hexdigest()
    print(f"BEGIN {name} SHA256={digest}")
    print(payload, end="")
    print(f"END {name}")

run = read_object("run", root / "run.json")
done = read_object("done", root / "done.json")
part = read_object("part_scratch", root / "part_scratch.json")
map_file = os.environ.get("AGENTRL_SCRATCH_LAYOUT_MAP", "").strip()
layout_map = read_object("layout_map", Path(map_file)) if map_file else {}
official_layout = not map_file and os.environ.get("AGENTRL_SCRATCH_LAYOUT") == "official"
layout_source = "local_map" if map_file else "official_scene_suffix" if official_layout else "unknown"

task_types = {
    "pick_and_place_simple", "look_at_obj_in_light", "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep", "pick_two_obj_and_place",
}
task_ids, layout_ids = {}, {}
rows, group_tasks, group_reps, group_wins = [], defaultdict(set), defaultdict(list), Counter()
bad_rows = 0
episode_path = root / "episodes" / "scratch.jsonl.gz"
try:
    with gzip.open(episode_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError
                gid = item.get("gid")
                group, rep, prefix, cap, n = (count(item.get(k)) for k in ("group", "rep", "prefix", "cap", "n"))
                won, valid = item.get("won"), item.get("valid")
                if (not isinstance(gid, str) or not gid or None in (group, rep, prefix, cap, n)
                        or group >= 128 or rep >= 8 or n > cap
                        or type(won) is not bool or not isinstance(valid, list) or len(valid) != n
                        or any(type(v) is not int or v not in (0, 1) for v in valid)):
                    raise ValueError
            except ValueError:
                bad_rows += 1
                continue
            parts = gid.split("/")
            task_dir = parts[1] if len(parts) == 3 else ""
            task_type = task_dir.split("-", 1)[0]
            task_type = task_type if task_type in task_types else None
            layout_key = layout_map.get(gid)
            if official_layout and task_type and parts[0] == "train" and parts[2].startswith("trial_"):
                suffix = task_dir.rsplit("-", 1)[-1]
                if re.fullmatch(r"[0-9]{1,4}", suffix) and int(suffix) > 0:
                    layout_key = int(suffix)
            layout = None
            if type(layout_key) in (int, str) and str(layout_key).strip():
                layout = layout_ids.setdefault(str(layout_key), f"L{len(layout_ids) + 1:03d}")
            task = task_ids.setdefault(gid, f"Q{len(task_ids) + 1:03d}")
            rows.append((task, task_type, layout, group, rep, prefix, cap, int(won), n, valid.count(0)))
            group_tasks[group].add(task)
            group_reps[group].append(rep)
            group_wins[group] += int(won)
    sources["scratch_episodes"] = "ok"
except FileNotFoundError:
    sources["scratch_episodes"] = "missing"
except (OSError, EOFError, UnicodeError, zlib.error):
    sources["scratch_episodes"] = "unreadable"

summary = part.get("summary")
summary = summary if isinstance(summary, dict) else {}
summary = {k: number(summary.get(k)) for k in
           ("groups", "steps", "success", "mixed", "all_fail", "all_win", "valid_format", "anomalies")}
stats = part.get("stats")
stats = stats if isinstance(stats, dict) else {}
stats = {k: count(stats.get(k)) for k in ("model_steps", "prefix_steps", "env_errors", "tokens")}
gates = done.get("gates")
mixed = gates.get("mixed") if isinstance(gates, dict) else None
mixed = mixed if isinstance(mixed, dict) else {}
steps = sum(row[8] for row in rows)
wins = sum(group_wins.values())
histogram = Counter(group_wins.values())
groups = len(group_wins)
calc = {"groups": groups, "steps": steps, "success": wins / len(rows) if rows else None,
        "mixed": sum(histogram[h] for h in range(1, 8)) / groups if groups else None,
        "all_fail": histogram[0] / groups if groups else None,
        "all_win": histogram[8] / groups if groups else None,
        "valid_format": 1 - sum(row[9] for row in rows) / steps if steps else None}
matches = {k: math.isclose(summary[k], v, rel_tol=1e-9, abs_tol=1e-9)
           if summary[k] is not None and v is not None else None for k, v in calc.items()}
batch_steps = stats["model_steps"]
state = "done" if sources["done"] == "ok" else next(
    (label for label in ("failed", "stopped") if (root / f"{label}.json").is_file()), "unknown")
meta = {
    "files": sources, "status": state, "passed": flag(done.get("passed")),
    "mixed_gate": {"value": number(mixed.get("value")), "need": number(mixed.get("need")),
                   "pass": flag(mixed.get("pass"))},
    "run": {k: fingerprint(run.get(k)) for k in ("config_hash", "code", "model_id")},
    "layout_source": layout_source, "layout_groups": len(layout_ids),
    "episodes_without_layout": sum(row[2] is None for row in rows),
    "episodes_without_task_type": sum(row[1] is None for row in rows),
    "batch_stats": stats, "source_summary": summary, "recount": calc, "episodes": len(rows),
    "wins": wins, "win_histogram": dict(sorted(histogram.items())), "bad_rows": bad_rows,
    "episode_shape_ok": sources["scratch_episodes"] == "ok" and bad_rows == 0
                        and groups == len(task_ids) == 128
                        and all(len(ids) == 1 for ids in group_tasks.values())
                        and all(sorted(reps) == list(range(8)) for reps in group_reps.values())
                        and all(row[5:7] == (0, 50) for row in rows),
    "summary_matches": matches,
    "group_wins_match": [group_wins[g] for g in sorted(group_wins)] == part["wins"]
                        if isinstance(part.get("wins"), list) and groups else None,
    "batch_steps_minus_episode_steps": batch_steps - steps
                                       if batch_steps is not None and rows else None,
}
block("CHECK1_SCRATCH_META", json.dumps(meta, ensure_ascii=True, separators=(",", ":")) + "\n")
rows.sort(key=lambda row: (row[3], row[4]))
chunk_size = 256
chunks = (len(rows) + chunk_size - 1) // chunk_size
for i in range(chunks):
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("task_id", "task_type", "layout_cluster", "group", "rep",
                     "prefix", "cap", "won", "n", "invalid_format_count"))
    writer.writerows(rows[i * chunk_size:(i + 1) * chunk_size])
    block(f"CHECK1_SCRATCH_ROWS {i + 1}/{chunks}", buffer.getvalue())
PY
```

**请回传元数据块和所有逐局表块**，完整保留每块的 `BEGIN`、`SHA256`、内容和 `END`。核对 `episode_shape_ok`、`summary_matches` 和 `group_wins_match`，并用旧报告确认运行指纹和汇总对应。留空的布局或缺失的文件也请说明。只回传这些块，原题标识、动作、模型回答、原始日志和权重留在厂内。

### 旧局动作后缀的 CPU 首筛

在运行旧 check1 的厂内机器上，进入已装好 ALFWorld 0.4.2、TextWorld 1.6.2 的同版环境。在仓库根目录运行下方命令。默认从 `AGENTRL_RUNS` 对应的运行根目录读取 `agentrl/check1`，未设置时读取仓库的 `runs/agentrl/check1`。数据从 `AGENTRL_ALFWORLD_DATA` 读取。若当前变量没指到旧运行和原数据，可用后面的显式参数。

```bash
python -m agentrl.screen_suffix
python -m agentrl.screen_suffix --check1-dir /path/to/old/check1 --data-dir /path/to/old/alfworld
```

这是两个等价入口，按实际目录任选一个。程序只读 `run.json`、`done.json`、`part_scratch.json`、`episodes/scratch.jsonl.gz` 和同版游戏文件，并对官方训练集做指纹校验。请在厂内用旧报告确认选对 check1。已有本地对账 JSON 时可加 `--expected-local /path/to/local/expected.json`。可使用先前导出中元数据块的正文，或准备一个只含 `run` 对象的文件，其三个字段为 `config_hash`、`code`、`model_id`。若文件也含 `batch_stats`、`mixed_gate`、`recount`、`win_histogram` 或 `group_wins`，程序会一并核对。对账文件留在厂内。

程序使用一个 CPU 环境进程。它复用原 ALFWorld 适配器、动作、状态键和已保存的每步格式位。旧逐局文件只含动作与结局，核查以原动作序列、步数、胜负和相同前缀的重放一致性为准。第一步是重放抽中的所有原局，任一原局无法复现便停止。全败组没有成功端点，全胜组留在本轮覆盖之外。57 个混合组按旧组号对应的匿名题号排序，以 122605 为种子抽 16 组。

每个动作后节点枚举至多三个不同动作串，按长度、动作字典序和来源编号取最短无环路径，且长度不得比最短多两步。成功原局的自身后缀作为已证路径保留。参考重放先排除超时，再逐个核验候选。步限内执行完仍未成功才是实证失败。观测变化但仍成功时采用实际完成步数。环境报错或接收前缀无法复现计为未知。参考仅覆盖该候选池，预计最多 96 万环境步，另加原局重放和重置开销。可按一人日安排复核。

每种预算内方法用同一个参考库模拟付费查询。整批各臂上限为已抽原轨迹环境步数的 20%，向下取整。启动查询前先预留整段前缀与候选后缀的步数，实际发给环境的动作都收费，重置另计次数。拆键只改变图上可达路径，优势仍在同题同原出发键内比较，沿用原格式扣分。原图沿用 GraphGPO 的远距哨兵，所有限时臂共用超过 50 步的哨兵。真捷径保留率以到达行为单位。用于打分的最短距离须有同长实证借路，且优于本局自有后缀或本局无成功后缀。

**只回传命令的聚合 JSON。** `original` 是原局重放，`reference` 给出实证失败、已证捷径、未知和穷验成本。`methods` 给出各臂环境步、优势误差、符号翻转和保留率。各臂使用同一归一化分母，并按题成对重抽报区间。若无实证非超时失败、分母为零、仅限时误差低于 5%、相对最强廉价或同预算对照误差降幅不足 25%、或真捷径保留率低于 90%，摘要记为 `stop`。其余通过记为 `passes_cpu_screen`。两个状态都只说明这批 CPU 首筛。

若收到 `input_unavailable_or_invalid`、`original_replay_unverified`、`incomplete_reference` 或 `screen_error`，回传同一 JSON 供复核。未知参考会使评分悬而未定。命令使用已有环境，缺材料时不安装、不下载、不补采。原题号、原路径、过程观测、动作、凭据、运行指纹和逐组胜数串均留在厂内。旧运行目录只读，CPU 首筛流程无需加载模型、占卡或启动训练。

### 其他已批准运行的常规回传

```bash
python -m agentrl.report
```

它在 `runs/agentrl/report/` 下生成 `part_01.txt`、`part_02.txt` 等文件。每个不超过 80 KB，只含 ASCII 字符，路径和地址已经替换掉。**逐个打开，整段复制粘贴回来**，包括首尾的 `BEGIN` 和 `END` 行；末行的 `sha` 用来核对有没有粘坏。不需要回传权重和 `episodes/`。

## 九、写死的规则

以下数字在开跑前定死，由脚本计算，不看结果再改。

### 9.1 总步数和评测

- **步数只算模型自己走的步。** 扔掉的组、环境出错重来的局也算；替它走的步不算，另外报；评测走的步也另外报。
- **总步数由方法 4 的第一遍决定**：它训练 75 次更新，用掉多少步，其余 11 次运行就都用这么多步。每次更新 16 道题，每题 8 次。
- 方法 4 每 5 次更新评测一次，共 15 次，记下当时的累计步数。其余运行每当累计步数越过其中一个，就在那次更新做完后评测。所以各方法在同样的步数上比较。
- 最后一次更新会略微超过总步数，超出量会打印。扔掉重跑每次更新花的步数最多，超得也最多，这对它有利，不会让我们的方法占便宜。
- **评测题**是全部 274 道验证题：见过的房间 140 道，没见过的 134 道。每题从头做一次，最多 50 步，温度 0.4。
- **一次运行的分数**是最后三次评测的平均成功率。

### 9.2 三种办法的细节

- **不管**：采 16 组，直接训练。
- **扔掉重跑**：缺几组补几组，最多 10 轮，仍不够就用最近扔掉的组补齐。公开做法是整批 16 组重采，这里改成按需补，步数更省，对手更强。
- **从半路起步**：
  1. 每种题型记一条曲线：离完成还剩几步时，成功率大约多少。初值来自第一道检查，之后每次更新都用新结果修正，旧记录乘 0.8。
  2. 从头做的预计成功率在 20%–80%：从头做。低于 20%：从标准走法的半路开始，选预计最接近 50% 的位置，同组 8 次起点相同。高于 80%：换成最近一次没有全对的题，从头做。
  3. 16 组里至少 4 组从头做。
  4. 半路开始的步数上限是 min(25, 4 + 3 × 剩余步数)，从头做是 50。
  5. 替它走的几步只出现在提示的历史里，不参与训练。跑完不重采。

### 9.3 第一道检查的门槛

模型没有训练过，五道门槛全过才开始训练。

| 名字 | 怎么测 | 门槛 |
|---|---|---|
| `replay` | 200 道训练题按标准走法执行 | 200 道全部成功 |
| `wasted` | 128 道训练题从头做，每题 8 次 | 至少 50% 的组全败或全胜 |
| `band` | 另取一批题，每种题型在每个起点跑 12 道，每题 8 次 | 每种题型都有成功率在 20%–80% 的起点 |
| `mixed` | 按测出的曲线给那 128 道题定起点，再跑一遍 | 至少 80% 的组有成有败 |
| `cost` | 同上 | 每个有成有败的组花的步数，不到从头做的 50% |

另外会测一次没训练过的模型在 274 道验证题上的分数，只当基线，不设门槛。

**为什么换成 3B 后门槛不变。** 这些门槛最初是按 1.5B 想的。3B 更强，全败的组可能更少，所以重新推了一遍理由：

- **`wasted` 50%**：白跑的比例是 w 时，就算起点选得完美，有用的组最多变成原来的 1/(1−w) 倍。w 不到一半，最多也翻不了一倍，扔掉重跑多花的步数也不到一倍，两种办法就拉不开差距。这个道理与模型大小无关。作个参照：若每道题成功率都是 10%，8 次全败或全胜的机会约 43%；都是 5% 时约 66%。实际的题有难有易，白跑的会比这多一些。如果 3B 从头做的平均成功率明显高于一成，这一关仍可能过不去。那不是出错，而是说明 3B 在 ALFWorld 上没有足够的白跑可省，应当停下，换更难的环境或更小的模型。
- **`mixed` 80%**：成功率正好 20% 的题，8 次里有成有败的机会是 83%；50% 的题是 99%。如果起点选得毫无道理、成功率均匀散在 0 到 1，平均是 78%。所以 80% 这条线，要求起点至少选得比乱选好。
- **`cost` 50%**：有用的组要便宜一半以上，才抵得过半路开始的组可能只练到后半段的损失。

没通过就停下来回传。不要自己调门槛或强行训练；`--accept-check1 "理由"` 只在收到明确回复后使用，使用后判定结果里会标出来。

方案里原本还有一条：某种题型所有起点都太难或太易时，先替模型看几处没有目标物的地方，把要找的范围缩小。这一条没有写进代码，因为提示里只保留最近两步历史，替它看过的地方它看不到，起不了作用。`band` 若没过，回传结果里会写清是哪种题型，再另行决定。

### 9.4 判定

- H = 从半路起步的分数 − 扔掉重跑的分数，两种记功劳的办法各算一个，取平均。
- D = 扔掉重跑的分数 − 不管的分数，同样取平均。

| 时间 | 条件 | 脚本打印 | 含义 |
|---|---|---|---|
| 第一遍后 | H < 3 | `STOP` | 停，不跑第二遍 |
| 第一遍后 | H ≥ 3 | `RUN_SECOND_PASS` | 换种子跑第二遍 |
| 两遍平均 | H ≥ 8 且 D < 3 | `PASS` | 过线：同样步数下重跑没用，换起点有用 |
| 两遍平均 | H ≥ 8 且 D ≥ 3 | `USER_DECIDES` | 换起点有用，但重跑也有用，另行决定 |
| 两遍平均 | H < 8 | `STOP` | 停 |

单位都是百分点。各次运行的冻结参数、模型或总步数不一致时打印 `INVALID`，判定作废。两遍平均后 H 的标准误估计还有 2–3 点，所以 8 点只用来决定值不值得继续，不当论文结论。

## 十、解释结果时要知道的

**3B 没有现成的同台分数。** GraphGPO 原文只有 1.5B 和 7B，没有 3B 的 ALFWorld 结果。所以比较只看同一套代码里自己跑的六种方法。下面是别的论文在 Qwen2.5-3B 上报的 ALFWorld 总成功率，只当背景，不能直接比：题数、更新次数和给模型看的信息都不一样。GraphGPO 的环境会额外告诉模型当前位置、手里的东西和挪过的物品，本实验沿用。

| 方法 | arXiv | 总成功率 | 没见过的房间 |
|---|---|---|---|
| SCOPE（用更大的模型做过标注） | 2610.38391 | 97.7 | 89.6（没写明底座模型） |
| ICSD | 2608.14945 | 95.3 | — |
| ADRS | 2608.03223 | 94.5 | — |
| RetireOPD | 2609.20784 | 93.8 | — |
| UCOB | 2606.29502 | 92.2 | — |
| SEED（用更大的模型做过标注） | 2607.14777 | 91.8 | 86.2 |
| PCSD | 2608.01837 | 90.6 | 86.7 |
| OVCSD | 2607.27937 | 89.1 | — |
| GraphOPD | 2610.08959 | 88.6 | — |
| SMRC-SD | 2608.05219 | 88.3 | — |

能查到更新次数的几篇都在 150–180 次，本实验只有 75 次，分数偏低是正常的。扔掉重跑的公开涨幅是 1.5B 上从 92.71 到 98.43（GraphGPO 论文，更新次数相同、步数不同），方法 5 补满 75 次更新后的对照就是看这个涨幅在 3B 上能不能重现。

**全败的组也不是完全没有信号。** 回答格式不对会扣 0.1 分，所以全败的组里仍会学“格式要对”。六种方法都一样。

**和公开代码不同的地方：**

| 公开代码 | 这里 | 原因 |
|---|---|---|
| 1.5B 两卡，微批量 32 | 3B 四卡，微批量 16 | 显存；每次梯度更新仍是 256 条 |
| 扔掉重跑时整批重采，裁剪上限 0.28 | 缺几组补几组，裁剪上限 0.2 | 让对手更省步数；其它超参数与另外几种一致 |
| 提示超过 2048 个词元就报错 | 从左边截断并计数 | 避免中途中断 |
| 位置跟踪对不上时直接中断 | 计数后继续 | 同上 |
| 每走一步同步一次权重 | 一整轮采样只同步一次 | 省时间，权重在一轮内本来就不变 |
| 评测 128 道 | 全部 274 道 | 减小抽题误差 |
| 训练题由环境随机抽 | 按种子洗牌、不放回，各方法顺序相同 | 成对比较，波动更小 |

其余设置照搬 GraphGPO 的公开脚本：学习率 1e-6，KL 系数 0.01，训练温度 1.0，历史保留 2 步，回答最多 512 个词元，图上折扣 0.10。
