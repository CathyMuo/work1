"""The launcher never imports torch; this adapter runs inside one isolated child."""
import os
import random
from collections import Counter


def offline():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
                      DO_NOT_TRACK="1", WANDB_MODE="disabled")


class LocalModels:
    def __init__(self, cfg, model):
        offline()
        import spacy
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("worker requires one visible BF16 GPU")
        self.torch = torch
        self.model = model
        self.nlp = spacy.load(cfg["spacy"])
        torch.cuda.reset_peak_memory_stats()
        self.pairs = {}
        for extractor, path in [(False, cfg["models"][model]), (True, cfg["extractor"])]:
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True,
                                                       trust_remote_code=False)
            if (extractor or model == "qwen3") and not tokenizer.chat_template:
                raise ValueError("missing local chat template")
            if tokenizer.eos_token_id is None:
                raise ValueError("tokenizer has no EOS")
            net = AutoModelForCausalLM.from_pretrained(
                path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
                torch_dtype=torch.bfloat16, device_map={"": 0},
            ).eval()
            if net.generation_config.eos_token_id is None:
                raise ValueError("missing generation EOS")
            self.pairs[extractor] = (tokenizer, net)
        self.tok = self.pairs[False][0]
        self.eos = self.tok.eos_token
        self.stats = Counter()

    def begin(self, seed):
        import numpy as np
        random.seed(seed)
        np.random.seed(seed)
        self.torch.manual_seed(seed)
        self.torch.cuda.synchronize()
        self.stats.clear()

    def generate(self, text, extractor):
        tokenizer, net = self.pairs[extractor]
        prefix = "extract" if extractor else "answer"
        if extractor or self.model == "qwen3":
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                **({} if extractor else {"enable_thinking": False}))
        inputs = tokenizer([text], return_tensors="pt").to("cuda:0")
        n = inputs.input_ids.shape[1]
        cap = 256 if extractor else 128
        if n + cap > net.config.max_position_embeddings:
            raise ValueError("prompt plus generation exceeds local context")
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        with self.torch.inference_mode():
            output = net.generate(**inputs, max_new_tokens=cap, pad_token_id=pad,
                                  return_dict_in_generate=False)[0, n:]
        self.stats[prefix + "_calls"] += 1
        self.stats[prefix + "_input"] += n
        self.stats[prefix + "_output"] += int(output.shape[0])
        return tokenizer.decode(output, skip_special_tokens=True)

    def length(self, text):
        return len(self.tok.encode(text))

    def query(self, text):
        ids = self.tok.encode(text, add_special_tokens=False)
        return self.tok.decode(ids[-64:], skip_special_tokens=True)

    def sentences(self, text):
        return [s.text.strip() for s in self.nlp(text).sents if s.text.strip()]

    def peaks(self):
        cuda = self.torch.cuda
        cuda.synchronize()
        return {"allocated_mib": cuda.max_memory_allocated() / 2**20,
                "reserved_mib": cuda.max_memory_reserved() / 2**20}
