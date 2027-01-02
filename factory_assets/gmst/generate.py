# Modified for GMST HotpotQA only. ETC (MIT, Copyright (c) 2025 pkuserc)
# and DRAGIN (Apache-2.0). See factory_assets/GMST_NOTICE.md for changes.
"""GMST fusion and margin-only path for the paired Qwen3 run.

Reduced from the GMST engine. ETC-derived generation, grouping, attention
and repair behavior: Copyright (c) 2025 pkuserc, MIT. See GMST_NOTICE.md.
"""

from dataclasses import dataclass
import string

import spacy
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from legacy_generation import apply_legacy_generation
from retriever import BM25

nlp = spacy.load("en_core_web_sm")
CONTENT = {"NOUN", "ADJ", "VERB", "PROPN", "NUM"}


def content_words(text):
    return {tok.text for tok in nlp(text) if tok.pos_ in CONTENT}


def get_top_sentence(text):
    prefix = ""
    for sent in nlp(text).sents:
        prefix += sent.text
        if sent.text.strip():
            return prefix
    return ""


class Counter:
    def __init__(self):
        self.retrieve = self.generate = self.hallucinated = 0
        self.token = self.sentence = 0
        self.bundle_query = self.evidence_select = self.margin_refine = 0

    def add_generate(self, text, tokenizer):
        self.generate += 1
        self.token += len(tokenizer(text, return_tensors="pt")["input_ids"][0])
        self.sentence += sum(1 for _ in nlp(text).sents)

    def calc(self, before):
        return {key + "_count": value - getattr(before, key) for key, value in vars(self).items()}


@dataclass
class Block:
    text: str
    tokens: list
    range_: list

    @property
    def len_words(self):
        return len(self.range_)

    @property
    def len_tokens(self):
        return len(self.tokens)


def merge_blocks(blocks):
    tokens, spans = [], []
    for block in blocks:
        offset = len(tokens)
        spans.extend((offset + lo, offset + hi) for lo, hi in block.range_)
        tokens.extend(block.tokens)
    return Block("".join(block.text for block in blocks), tokens, spans)


@dataclass
class GeneratorOutput:
    ended: bool
    empty: bool
    blocks: list = None
    merged_blocks: Block = None
    atten: torch.Tensor = None
    max_atten: torch.Tensor = None
    fun_word: list = None
    token_margin: torch.Tensor = None
    token_js: torch.Tensor = None

    @property
    def new_text(self):
        return self.blocks[-1].text


@dataclass
class CheckerOutput:
    hallucination: bool
    curr_st: int = None
    curr_en: int = None
    curr_thres: torch.Tensor = None


def token_signals(scores):
    # Sampling-processed scores, including the last step when EOS is present.
    token_probs = torch.stack(scores).softmax(dim=-1)[:, 0, :]
    top2 = token_probs.topk(k=2, dim=-1).values
    token_margin = top2[:, 0] - top2[:, 1]
    token_js = torch.zeros(token_probs.shape[0], dtype=token_probs.dtype, device=token_probs.device)
    if token_probs.shape[0] > 1:
        prev_probs = token_probs[:-1].clamp_min(1e-10)
        curr_probs = token_probs[1:].clamp_min(1e-10)
        mid_probs = 0.5 * (prev_probs + curr_probs)
        token_js[1:] = 0.5 * (
            (prev_probs * (prev_probs.log() - mid_probs.log())).sum(dim=-1)
            + (curr_probs * (curr_probs.log() - mid_probs.log())).sum(dim=-1)
        )
    return token_margin, token_js


class Generator:
    def __init__(self, model_name_or_path, llm_dtype):
        if llm_dtype != "bf16":
            raise ValueError("Expected BF16")
        tok = self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, device_map="auto", torch_dtype=torch.bfloat16,
            attn_implementation="eager")
        if hasattr(self.model, "set_attn_implementation"):
            self.model.set_attn_implementation("eager")
        self.model.eval()
        apply_legacy_generation(self.model)
        probe = tok.convert_ids_to_tokens(tok.encode(" boundary", add_special_tokens=False))
        if not any(piece.startswith("Ġ") for piece in probe):
            raise ValueError("Expected Qwen3 byte-level word boundaries")
        self.space_token = "Ġ"
        tok.pad_token = tok.eos_token
        self.tokens_cannot_merged = {
            tok.convert_ids_to_tokens(tok.encode("0" + ch)[-1:])[0]
            for ch in string.whitespace + string.punctuation
        } | {self.space_token, tok.bos_token, tok.eos_token}

    def tokenize(self, text, is_start=False):
        pieces = self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(text))
        if pieces and not is_start and pieces[0] == self.tokenizer.bos_token:
            return pieces[1:]
        return pieces

    def merge_tokens(self, tokens):
        spans = []
        for i, token in enumerate(tokens):
            if (not i or token.startswith(self.space_token) or token in self.tokens_cannot_merged
                    or tokens[i - 1] in self.tokens_cannot_merged):
                spans.append([i, i + 1])
            else:
                spans[-1][1] = i + 1
        return spans

    def build_block(self, text, is_start=False):
        tokens = self.tokenize(text, is_start)
        return Block(text, tokens, self.merge_tokens(tokens))

    def simply_generate(self, input_text, max_length):
        tok = self.tokenizer
        ids = tok.encode(input_text, return_tensors="pt").to(self.model.device)
        generated = self.model.generate(input_ids=ids, max_new_tokens=max_length,
                                        stop_strings=["\nQuestion:"], tokenizer=tok)[0, ids.shape[1]:]
        if not len(generated):
            return True, ""
        if generated[0] == tok.bos_token_id:
            generated = generated[1:]
        if generated[-1] == tok.eos_token_id:
            return True, tok.decode(generated[:-1])
        return False, tok.decode(generated)

    def generate(self, input_texts, max_length):
        tok = self.tokenizer
        blocks = [self.build_block(text, is_start=i == 0) for i, text in enumerate(input_texts)]
        prompt = [piece for block in blocks for piece in block.tokens]
        ids = torch.tensor([tok.convert_tokens_to_ids(prompt)], device=self.model.device)
        out = self.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids, device=self.model.device),
            max_new_tokens=max_length, return_dict_in_generate=True, output_scores=True,
            stop_strings=["\nQuestion:"], tokenizer=tok)
        tokens = tok.convert_ids_to_tokens(out.sequences[0, len(prompt):])
        if len(tokens) <= 1:
            return GeneratorOutput(ended=True, empty=True)
        ended = tokens[-1] == tok.eos_token
        if ended:
            tokens = tokens[:-1]
        new = Block(tok.convert_tokens_to_string(tokens), tokens, self.merge_tokens(tokens))
        blocks.append(new)
        merged = merge_blocks(blocks)
        # Keep the original last-N row slice of the full sequence, even with EOS.
        forward = self.model(out.sequences, attention_mask=torch.ones_like(out.sequences),
                             output_attentions=True)
        if forward.attentions is None:
            raise RuntimeError("Eager attention is required")
        att = forward.attentions[-1][0][:, -new.len_tokens:, :].mean(dim=0)
        att = torch.stack([att[:, l:r].sum(dim=-1) for l, r in merged.range_], dim=-1)
        att = torch.stack([att[l:r, :].mean(dim=-2) for l, r in new.range_], dim=-2)
        # In-place normalization also affects attention to the retained draft in queries.
        tail = att[:, -new.len_words:]
        tail /= att.sum(dim=-1, keepdim=True) + 1e-10
        maximum, _ = tail.max(dim=1)
        margin, js = token_signals(out.scores)
        words = content_words(new.text)
        mask = []
        for i, (left, right) in enumerate(new.range_):
            word = tok.convert_tokens_to_string(tokens[left:right])
            flag = int(any(term in word for term in words))
            mask.append(dict(key=i, val=torch.tensor(flag, dtype=torch.float64)))
        return GeneratorOutput(ended, False, blocks, merged, att, maximum, mask, margin, js)


class KGD:
    def __init__(self, args):
        vars(self).update(vars(args))
        if (self.retriever != "BM25" or self.trigger_ablation != "none"
                or self.trigger_policy != "js_kl_margin" or self.query_policy != "real_words"
                or self.use_query_bundle or self.use_evidence_selection or self.use_margin_finalizer):
            raise ValueError("Only the paired GMST configurations are supported")
        self.generator = Generator(self.model_name_or_path, self.llm_dtype)
        self.tokenizer = self.generator.tokenizer
        self.retriever_type = self.retriever
        self.retriever = BM25(self.es_index_name)
        self.counter = Counter()
        weights = {name: float(getattr(self, f"trigger_{name}_weight"))
                   for name in ("margin", "shift", "grounding")}
        if tuple(weights.values()) not in ((0.45, 0.35, 0.20), (1.0, 0.0, 0.0)):
            raise ValueError("Unexpected arm")
        self.trigger_component_weights = {k: v / sum(weights.values()) for k, v in weights.items()}
        for name, value in self.trigger_component_weights.items():
            setattr(self, f"trigger_{name}_weight", value)
        self.trigger_use_content_word_gate = self.trigger_use_ewma = True

    def hallucination_check(self, outputs):
        return self._hallucination_check_js_kl_margin(outputs)

    def _hallucination_check_js_kl_margin(self, outputs):
        block = outputs.blocks[-1]
        wr = 0
        for sentence in nlp(block.text).sents:
            sent = sentence.text.strip()
            if not sent:
                continue
            wl = wr
            if wl == block.len_words:
                break
            while wr < block.len_words:
                wr += 1
                pieces = block.tokens[block.range_[wl][0]:block.range_[wr - 1][1]]
                if sent in self.tokenizer.convert_tokens_to_string(pieces):
                    break

            # Historical convention: group i reads step i, not step range_[i][0].
            max_atten_sent = outputs.max_atten[wl:wr]
            max_atten_sent = max_atten_sent * (wr - wl) / (max_atten_sent.sum() + 1e-10)
            margin = outputs.token_margin[wl:wr].to(max_atten_sent.device)
            js_div = outputs.token_js[wl:wr].to(max_atten_sent.device)
            fun_mask = torch.tensor(
                [entry["val"].item() for entry in outputs.fun_word[wl:wr]],
                dtype=max_atten_sent.dtype, device=max_atten_sent.device)
            margin_risk = 1.0 - torch.clamp(margin, min=0.0, max=1.0)
            js_norm = js_div / (js_div.max() + 1e-10)
            grounding = 1.0 - torch.clamp(
                max_atten_sent / (max_atten_sent.max() + 1e-10), min=0.0, max=1.0)
            fused_risk = (self.trigger_margin_weight * margin_risk
                          + self.trigger_shift_weight * js_norm
                          + self.trigger_grounding_weight * grounding)
            gated_risk = fused_risk * fun_mask
            running = torch.tensor(0.0, dtype=gated_risk.dtype, device=gated_risk.device)
            ewma = []
            for risk in gated_risk:
                running = self.trigger_ewma_beta * running + (1.0 - self.trigger_ewma_beta) * risk
                ewma.append(running)
            thres = torch.stack(ewma) > self.hallucination_threshold
            for offset, hit in enumerate(thres):
                if hit.item():
                    return CheckerOutput(True, wl + offset, wr, thres[offset:])
        return CheckerOutput(False)

    def generate_retrieve_qry(self, outputs, check_info):
        blocks, merged = outputs.blocks, outputs.merged_blocks
        question_start = blocks[0].len_words + blocks[1].len_words
        question_end = question_start + blocks[2].len_words
        answer_start = question_end + blocks[3].len_words
        answer_end = answer_start + blocks[4].len_words + check_info.curr_st
        att = outputs.atten[check_info.curr_st:check_info.curr_en]
        words = content_words(merged.text)
        candidates = []
        for start, end in ((question_start, question_end), (answer_start, answer_end)):
            weights = att[:, start:end][check_info.curr_thres, :].sum(dim=0)
            for i in range(start, end):
                left, right = merged.range_[i]
                word = self.tokenizer.convert_tokens_to_string(merged.tokens[left:right])
                if any(term in word for term in words):
                    candidates.append((weights[i - start], word, i))
        candidates.sort(key=lambda item: -item[0])
        keep = sorted(candidates[:self.retrieve_keep_top_k], key=lambda item: item[2])
        return " ".join(word for _, word, _ in keep)

    def inference(self, qid, question, demo, case, gold_answer=None):
        examples = "\n".join(d["case"] for d in demo)
        text = ""
        while True:
            previous = len(text)
            draft = self.generator.generate(
                input_texts=[examples, "\nQuestion:", question, "\nAnswer:", text],
                max_length=self.generate_max_length)
            if draft.empty:
                break
            self.counter.add_generate(draft.new_text, self.tokenizer)
            check = self.hallucination_check(draft)
            if not check.hallucination:
                text = " ".join(filter(None, (text, draft.new_text.strip())))
                if draft.ended or draft.merged_blocks.len_tokens > self.generate_max_length:
                    break
            else:
                query = self.generate_retrieve_qry(draft, check)
                docs = self.retriever(query, topk=self.retrieve_topk)
                self.counter.retrieve += 1
                context = "".join(f"[{n}] {doc}\n" for n, doc in enumerate(docs, 1))
                block = draft.blocks[-1]
                cut = block.range_[check.curr_st][0]
                text = self.tokenizer.convert_tokens_to_string(
                    draft.blocks[-2].tokens + block.tokens[:cut])
                prompt = (examples + "\nContext:\n" + context + "Answer in the same format as before.\n"
                          + "".join(b.text for b in draft.blocks[1:4]) + text)
                ended, repair = self.generator.simply_generate(prompt, max_length=self.generate_max_length)
                self.counter.add_generate(repair, self.tokenizer)
                self.counter.hallucinated += 1
                first = get_top_sentence(repair)
                text = " ".join(filter(None, (text, first.strip())))
                if ended and len(first) >= len(repair.strip()):
                    break
                if len(self.tokenizer.encode(text)) > self.generate_max_length:
                    break
            if previous >= len(text):
                break
        return text
