# Modified for GMST HotpotQA only. ETC (MIT, Copyright (c) 2025 pkuserc)
# and DRAGIN (Apache-2.0). See factory_assets/GMST_NOTICE.md for changes.
"""Frozen HotpotQA input, eight demonstrations and single-answer metrics.

Eight literals extracted from DRAGIN src/data.py (first eight, reformatted).
"""

from collections import Counter
import json
from pathlib import Path
import re
import string


def seed_all(seed):
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalized(text):
    plain = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(?:the|an|a)\b", " ", plain).split())


class HotpotQA:
    examplars: list = [
        {
            "question": "Jeremy Theobald and Christopher Nolan share what profession?",
            "cot": "Jeremy Theobald is an actor and producer. Christopher Nolan is a director, producer, and screenwriter. Therefore, they both share the profession of being a producer.",
            "answer": "producer",
        },
        {
            "question": "What film directed by Brian Patrick Butler was inspired by a film directed by F.W. Murnau?",
            "cot": "Brian Patrick Butler directed the film The Phantom Hour. The Phantom Hour was inspired by the films such as Nosferatu and The Cabinet of Dr. Caligari. Of these Nosferatu was directed by F.W. Murnau.",
            "answer": "The Phantom Hour.",
        },
        {
            "question": "How many episodes were in the South Korean television series in which Ryu Hye-young played Bo-ra?",
            "cot": "The South Korean television series in which Ryu Hye-young played Bo-ra is Reply 1988. The number of episodes Reply 1988 has is 20.",
            "answer": "20",
        },
        {
            "question": "Were Lonny and Allure both founded in the 1990s?",
            "cot": "Lonny (magazine) was founded in 2009. Allure (magazine) was founded in 1991. Thus, of the two, only Allure was founded in 1990s.",
            "answer": "no",
        },
        {
            "question": "Vertical Limit stars which actor who also played astronaut Alan Shepard in \"The Right Stuff\"?",
            "cot": "The actor who played astronaut Alan Shepard in \"The Right Stuff\" is Scott Glenn. The movie Vertical Limit also starred Scott Glenn.",
            "answer": "Scott Glenn",
        },
        {
            "question": "What was the 2014 population of the city where Lake Wales Medical Center is located?",
            "cot": "Lake Wales Medical Center is located in the city of Polk County, Florida. The population of Polk County in 2014 was 15,140.",
            "answer": "15,140",
        },
        {
            "question": "Who was born first? Jan de Bont or Raoul Walsh?",
            "cot": "Jan de Bont was born on 22 October 1943. Raoul Walsh was born on March 11, 1887. Thus, Raoul Walsh was born the first.",
            "answer": "Raoul Walsh",
        },
        {
            "question": "In what country was Lost Gravity manufactured?",
            "cot": "The Lost Gravity (roller coaster) was manufactured by Mack Rides. Mack Rides is a German company.",
            "answer": "Germany",
        },
    ]

    def __init__(self, data_path):
        rows = json.loads((Path(data_path) / "hotpotqa-dev.json").read_text(encoding="utf-8"))
        self.dataset = [dict(qid=r["_id"], question=r["question"], answer=r["answer"])
                        for r in rows]

    def format(self, fewshot):
        if fewshot != 8:
            raise ValueError("Only the frozen eight demonstrations are supported")
        demo = [dict(question=ex["question"], ctxs=[],
                     case="Question: {question}\nAnswer: {cot} So the answer is {answer}.".format(**ex))
                for ex in self.examplars]
        instruction = "Answer the following question by reasoning step-by-step, following the example above."
        for row in self.dataset:
            row.update(demo=demo, case=f"{instruction}\nQuestion: {row['question']}\nAnswer:")

    @staticmethod
    def get_real_prediction(text):
        _, marker, tail = text.partition("the answer is")
        if not marker:
            return ""
        return tail[1:].removesuffix("</s>").removesuffix("<|endoftext|>").removesuffix(".")

    @staticmethod
    def exact_match_score(prediction, gold, ground_truth_id=None):
        hit = int(normalized(prediction) == normalized(gold))
        return dict(correct=hit, incorrect=1 - hit)

    @staticmethod
    def f1_score(prediction, gold, ground_truth_id=None):
        answer, target = normalized(prediction), normalized(gold)
        overlap = sum((Counter(answer.split()) & Counter(target.split())).values())
        if not overlap or (answer != target and {answer, target} & {"yes", "no", "noanswer"}):
            return dict(f1=0, precision=0, recall=0)
        p = overlap / len(answer.split())
        r = overlap / len(target.split())
        return dict(f1=2 * p * r / (p + r), precision=p, recall=r)
