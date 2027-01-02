# Modified for GMST HotpotQA only. ETC (MIT, Copyright (c) 2025 pkuserc)
# and DRAGIN (Apache-2.0). See factory_assets/GMST_NOTICE.md for changes.
"""HotpotQA scoring with the original conditional 20-token continuation."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import HotpotQA, seed_all
from legacy_generation import apply_legacy_generation

STOPS = ("Question:", "#10000000", "Note:")
COUNTERS = ("retrieve_count", "generate_count", "hallucinated_count", "token_count", "sentence_count")


def regenerate_answer(cot, tokenizer, model, case, demo):
    for marker in STOPS:
        pos = cot.find(marker)
        if pos > 0:
            cot = cot[:pos]
    if "the answer is" in cot:
        return cot
    prefix = cot + " So the answer is "
    prompt = "\n".join([ex["case"] for ex in demo] + [case + " " + prefix])
    ids = tokenizer.encode(prompt, return_tensors="pt").to(model.device)
    sequence = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=20)
    text = prefix + tokenizer.decode(sequence[0, ids.shape[1]:]).strip()
    for marker in STOPS:
        text = text.partition(marker)[0]
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    out = parser.parse_args().dir
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    if (cfg["dataset"], cfg["llm_dtype"], cfg["use_counter"]) != ("hotpotqa", "bf16", True):
        raise ValueError("Expected HotpotQA with BF16 and counters")
    seed_all(cfg["seed"])
    qa = HotpotQA(cfg["data_path"])
    qa.format(cfg["fewshot"])
    questions = {item["qid"]: item for item in qa.dataset}
    path = cfg["model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, device_map="auto", torch_dtype=torch.bfloat16,
                                                 trust_remote_code=False)
    model.eval()
    apply_legacy_generation(model)
    scores = {k: [] for k in ("EM", "F1", "Precision", "Recall", "Accuracy", *COUNTERS)}
    with (out / "output.txt").open(encoding="utf-8") as stream, \
            (out / "details.txt").open("x", encoding="utf-8") as details:
        for line in stream:
            row = json.loads(line)
            item = questions[row["qid"]]
            text = regenerate_answer(row["prediction"], tokenizer, model, item["case"], item["demo"])
            pred = qa.get_real_prediction(text)
            em = qa.exact_match_score(pred, item["answer"])["correct"]
            overlap = qa.f1_score(pred, item["answer"])
            detail = dict(qid=row["qid"], final_pred=pred, EM=str(em), F1=str(overlap["f1"]))
            print(json.dumps(detail), file=details)
            values = dict(EM=em, Accuracy=em, F1=overlap["f1"],
                          Precision=overlap["precision"], Recall=overlap["recall"])
            for key, column in scores.items():
                column.append(row[key] if key in COUNTERS else values[key])
    with (out / "result.tsv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerows((key, np.array(values).mean()) for key, values in scores.items())


if __name__ == "__main__":
    with torch.no_grad():
        main()
