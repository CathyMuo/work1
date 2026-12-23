# -*- coding: utf-8 -*-
"""把结果整理成能整段粘贴回传的纯 ASCII 文本，每块不超过 80 KB，带散列，便于核对有没有粘坏。

用法：python -m agentrl.report [--smoke]      写到 runs/agentrl/report/part_XX.txt
"""
import argparse
import hashlib
import os
import re

from . import judge, protocol
from .common import ENV_DATA, ENV_MODEL, REPO, read_json, read_jsonl, runs_root, study_root

MAX_BYTES = 80_000


def scrub(text):
    """去掉本机路径与地址，再转成 ASCII。"""
    named = [(os.environ.get(ENV_MODEL), "<MODEL>"), (os.environ.get(ENV_DATA), "<DATA>"), (runs_root(), "<RUNS>"), (REPO, "<REPO>"),
             (os.path.expanduser("~"), "<HOME>")]
    for val, tag in sorted((x for x in named if x[0] and len(x[0]) > 1), key=lambda x: -len(x[0])):
        text = text.replace(val, tag)
    text = re.sub(r"(?<![\w.>])/(?:[^\s/'\":,()]+/)+([^\s/'\":,()]+)", r"<PATH>/\1", text)
    text = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<IP>", text)
    return text.encode("ascii", "backslashreplace").decode("ascii")


def num(x, nd=3):
    if x is None:
        return "-"
    return f"{x:.{nd}f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x)


def check_lines():
    base = os.path.join(study_root(), "check1")
    info = read_json(os.path.join(base, "run.json"))
    if info is None:
        return ["CHECK1 not started"]
    done = read_json(os.path.join(base, "done.json"))
    out = [f"CHECK1 hash={info['config_hash']} code={info['code']} model={info['model_id']} passed={done['passed'] if done else 'unfinished'}"]
    for name, g in (done or {}).get("gates", {}).items():
        out.append(f"  gate {name} pass={g['pass']} value={g['value']} need={g['need']}")
    for name in ("scratch", "tuned"):
        p = read_json(os.path.join(base, f"part_{name}.json"))
        if p:
            out.append(f"  {name} cost_per_mixed={num(p['cost'], 1)} " + " ".join(f"{k}={num(v)}" for k, v in p["summary"].items()))
            out.append(f"  {name} wins=" + "".join(str(w) for w in p["wins"]))
    p = read_json(os.path.join(base, "part_tuned.json"))
    if p:
        out.append("  tuned starts(remaining steps, 0=scratch)=" + ",".join(str(r or 0) for r in p["starts"]))
    p = read_json(os.path.join(base, "part_calib.json"))
    if p:
        for t, row in p["table"].items():
            out.append(f"  curve {t} " + " ".join(f"{k}:{c['raw']:.2f}/{c['fit']:.2f}(n{c['n']:.0f})" for k, c in row.items()))
    p = read_json(os.path.join(base, "part_base.json"))
    if p:
        out.append("  " + eval_line("untrained", p))
    return out


def eval_line(tag, e):
    types = " ".join(f"{t.split('_')[1] if t.startswith('pick') else 'look'}={w}/{n}" for t, (w, n) in e["by_type"].items())
    return f"eval {tag} {e['wins']}/{e['n']} all={100 * e['success']:.2f} seen={100 * e['valid_seen']:.2f} unseen={100 * e['valid_unseen']:.2f} steps={e['steps']} fmt={num(e['valid_format'])} {types}"


def update_line(m):
    a, x, i = m["all"], m["model"], m["info"]
    s = (f"u{m['update']} st={m['steps']} +{m['steps_now']} pre={m['prefix_steps_now']} ok={num(a['success'])} mix={num(a['mixed'])} fail={num(a['all_fail'])} "
         f"win={num(a['all_win'])} fmt={num(a['valid_format'])} tok={num(a['response_tokens'], 0)} cut={a['prompt_cut']}/{a['response_cut']} err={m['env_errors']} "
         f"pd={num(x.get('check/prob_diff_mean'), 4)} kl={num(x.get('actor/kl_loss'), 4)} gn={num(x.get('actor/grad_norm'), 2)} ent={num(x.get('train/entropy'))} "
         f"gap={num(x.get('check/ref_gap_mean'), 4)} mem={num(x.get('perf/max_memory_allocated_gb'), 1)} t={m['time_rollout']:.0f}/{m['time_total']:.0f}")
    if "rounds" in i and "sampled_groups" in i:
        s += f" rounds={i['rounds']} groups={i['sampled_groups']} unmixed_used={i['filled_with_unmixed']}"
    if "starts" in i:
        s += f" modes={i['modes']} r={','.join(map(str, i['starts']))} w={''.join(map(str, i['wins']))} miss={num(i['pred_gap'])}"
    return s


def run_lines(path, title):
    info = read_json(os.path.join(path, "run.json"))
    if info is None:
        return []
    done = read_json(os.path.join(path, "done.json"))
    state = "done" if done else "failed" if os.path.exists(os.path.join(path, "failed.json")) else "stopped" if os.path.exists(os.path.join(path, "stopped.json")) else "unfinished"
    out = [f"RUN {title} {info.get('name')} state={state} hash={info['config_hash']} code={info['code']} model={info['model_id']} memory={info['memory']}"]
    if done and "score" in done:
        out.append(f"  done score={ {k: round(v, 2) for k, v in done['score'].items()} } updates={done['updates']} steps={done['steps']} budget={done['budget']} env_errors={done['env_errors']}")
    fail = read_json(os.path.join(path, "failed.json"))
    if fail:
        out += [f"  FAILED {fail['where']} {fail['error']}: {fail['message']}"] + ["    " + x for x in fail["traceback"].split("\n")[-40:]]
    for name in ("evals.jsonl", "extend_evals.jsonl"):
        for e in read_jsonl(os.path.join(path, name)):
            out.append(f"  {'EXT ' if name.startswith('ext') else ''}{eval_line('u%d@%d' % (e['update'], e['train_steps']), e)}" + (" (copied)" if e.get("copied") else ""))
    out += ["  " + update_line(m) for m in read_jsonl(os.path.join(path, "metrics.jsonl"))]
    return out


def split_blocks(lines, max_bytes=MAX_BYTES):
    blocks, cur, size = [], [], 0
    for line in lines:
        for piece in [line[i:i + 4000] for i in range(0, max(1, len(line)), 4000)]:
            if cur and size + len(piece) + 1 > max_bytes:
                blocks.append(cur)
                cur, size = [], 0
            cur.append(piece)
            size += len(piece) + 1
    if cur:
        blocks.append(cur)
    return blocks


def block_sha(lines):
    """按行去掉首尾空白再算，粘贴时多出来的行尾空格不影响核对。"""
    return hashlib.sha256("\n".join(x.strip() for x in lines if x.strip()).encode("ascii")).hexdigest()[:16]


def main(argv=None):
    ap = argparse.ArgumentParser(description="生成可粘贴回传的结果")
    ap.add_argument("--smoke", action="store_true", help="只整理冒烟运行")
    args = ap.parse_args(argv)
    out = []
    if args.smoke:
        base = os.path.join(study_root(), "smoke")
        for name in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            out += run_lines(os.path.join(base, name), f"smoke/{name}")
    else:
        out += judge.lines(judge.judge()) + check_lines()
        for s in protocol.SEEDS:
            for a in protocol.ARMS:
                out += run_lines(os.path.join(study_root(), f"seed{s}", f"arm{a}"), f"seed{s}/arm{a}")
    body = [scrub(x) for line in out for x in str(line).split("\n")]
    blocks = split_blocks(body)
    where = os.path.join(study_root(), "report")
    os.makedirs(where, exist_ok=True)
    for f in os.listdir(where):
        if re.fullmatch(r"part_\d+\.txt", f):
            os.remove(os.path.join(where, f))
    for i, b in enumerate(blocks, 1):
        name = f"part_{i:02d}.txt"
        with open(os.path.join(where, name), "w", encoding="ascii") as f:
            f.write(f"BEGIN AGENTRL {i}/{len(blocks)}\n" + "\n".join(b) + f"\nEND AGENTRL {i}/{len(blocks)} sha={block_sha(b)}\n")
        print(f"{name}  {sum(len(x) + 1 for x in b)} 字节  sha={block_sha(b)}")
    print("以上文件在 runs/agentrl/report/，逐个整段粘贴回传")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
