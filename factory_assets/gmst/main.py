# Modified for GMST HotpotQA only. ETC (MIT, Copyright (c) 2025 pkuserc)
# and DRAGIN (Apache-2.0). See factory_assets/GMST_NOTICE.md for changes.
"""Inference entry for a single frozen HotpotQA attempt."""

import argparse
from copy import copy
import json
from pathlib import Path

import torch

from data import HotpotQA, seed_all
from generate import KGD


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config_path", required=True)
    path = parser.parse_args().config_path
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if (cfg["dataset"] != "hotpotqa" or cfg["shuffle"] or not cfg["use_counter"]
            or cfg["runtime_profile"] or cfg["trace_enabled"]):
        raise ValueError("Expected an ordered, counted HotpotQA run without profiling")
    seed_all(cfg["seed"])
    out = Path(cfg["output_dir"]) / "0"
    out.mkdir(parents=True, exist_ok=False)
    cfg.update(output_dir=str(out), config_path=path)
    (out / "config.json").write_text(json.dumps(cfg, indent=4), encoding="utf-8")
    questions = HotpotQA(cfg["data_path"])
    questions.format(cfg["fewshot"])
    if not 0 < cfg["sample"] <= len(questions.dataset):
        raise ValueError("Sample exceeds frozen input")
    engine = KGD(argparse.Namespace(**cfg))
    with (out / "output.txt").open("x", encoding="utf-8") as stream:
        for row in questions.dataset[:cfg["sample"]]:
            start = copy(engine.counter)
            answer = engine.inference(row["qid"], row["question"], row["demo"],
                                      row["case"], row["answer"])
            record = dict(qid=row["qid"], prediction=answer.strip(), **engine.counter.calc(start))
            print(json.dumps(record), file=stream, flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()
