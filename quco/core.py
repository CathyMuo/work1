"""Local-only two-stage path ported from QuCo-RAG's generate_quco.py (MIT).

Deliberately no model loading, API fallback, evaluator or on-disk state here.
"""
from .data import case_text
from .parser import parse_case

QUESTION_LIMIT = {"2wikimultihopqa": 1000, "hotpotqa": 100000,
                  "strategyqa": 1000, "iirc": 1000}
SKIP = ("happy to help", "here's the", "i'd be happy", "i'm happy to", "sure,",
        "certainly", "of course", "let me help", "i can help", "here are the",
        "here is the", "let me provide", "i'll help", "glad to help")
BREAK = ("does not", "not provide", "not mention", "not available", "not include",
         "not specif", "not explicitly", "not publicly", "No information")


def extract(lm, templates, text, question=False):
    key = "entity_extraction_prompt" + ("_for_question" if question else "")
    raw = lm.generate(templates[key].format(text), extractor=True).strip()
    raw = raw.removeprefix("entities:").strip()
    # Preserve [] (no checkable statements); never default a failed extraction to [].
    if "[" not in raw or raw.count("[") != raw.count("]"):
        raise ValueError("incomplete extractor output")
    items = parse_case(raw)
    if not items and "[]" not in "".join(raw.split()):
        raise ValueError("malformed extractor list")
    for item in items:
        if (not isinstance(item, list) or len(item) not in ((1, 2, 3) if question else (2, 3))
                or not all(isinstance(s, str) and s.strip() for s in item)):
            raise ValueError("malformed extracted entity")
    return items


def render(templates, demos, docs, repair, *parts):
    entry = templates["new_prompt_v1"]["hallucination" if repair else "initial"]
    prompt = "Examples:\n" + "".join(d + "\n" for d in demos)
    if docs or repair:
        prompt += entry["context_header"]
        for i, doc in enumerate(dict.fromkeys(docs), 1):
            safe = doc.replace("{", "{{").replace("}", "}}")
            prompt += entry["doc_format"].format(index=i, doc=safe)
        prompt += entry["post_doc"]
    return prompt + entry["instruction"] + " ".join(x for x in parts if x)


def inspect_sentences(lm, services, templates, text):
    clear = []
    for sentence in lm.sentences(text):
        if any(phrase in sentence for phrase in BREAK):
            break
        if "the answer is" in sentence:
            clear.append(sentence)
            break
        queries = []
        for item in extract(lm, templates, sentence):
            head, relation = item[:2]
            pair = len(item) == 3
            key = head + " AND " + item[2] if pair else head
            if services.count(key) < (1 if pair else 20):
                queries.append(head + " " + relation)
        if queries:
            return " ".join(clear), queries
        clear.append(sentence)
    return " ".join(clear), []


def infer(lm, services, templates, task, row, demos):
    """Return the unscored answer and stage counts. Preserve the unused repair tail."""
    def draft(prompt):
        return " ".join(s for s in lm.sentences(lm.generate(prompt, extractor=False))
                        if not any(phrase in s.lower() for phrase in SKIP))

    question = row["question"]
    entities = dict.fromkeys(t[0] for t in extract(lm, templates, question, question=True))
    counts = [services.count(head) for head in entities]
    initial = bool(counts and sum(counts) / len(counts) < QUESTION_LIMIT[task])
    docs = services.search(lm.query(question)) if initial else []
    case = case_text(task, row)
    prediction = pending = ""
    repairs = 0
    # Guard against non-terminating output. Never publish the partial answer.
    for _ in range(256):
        old = len(prediction)
        if not pending:
            pending = draft(render(templates, demos, docs, False, case, prediction))
            docs = []
        clear, queries = inspect_sentences(lm, services, templates, pending)
        if not queries:
            prediction = prediction.strip() + " " + clear.strip()
            pending = ""
        else:
            repairs += 1
            passages = [d for q in queries for d in services.search(lm.query(q))]
            repaired = draft(render(templates, demos, passages, True, case, prediction, clear))
            sentences = lm.sentences(repaired)
            first = sentences[0] if sentences else ""
            tail = repaired.replace(first, "", 1).strip()
            rest = lm.sentences(tail)
            if rest and rest[0][0].isalpha() and "the answer is" in rest[0]:
                first += " " + rest[0]
            prediction = " ".join(p for p in (prediction.strip(), clear, first.strip()) if p)
            pending = repaired.replace(first, "", 1).strip()
        if (lm.length(prediction) > 128 or len(prediction) <= old or
                "the answer is" in prediction or "Question:" in prediction or
                (lm.eos and lm.eos in prediction)):
            return prediction, {"initial_search": int(initial), "repairs": repairs,
                                "question_entities": len(counts)}
    raise RuntimeError("QuCo generation exceeded safety bound")
