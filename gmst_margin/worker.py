"""在独立进程中执行已核验的私有入口，只增加传输适配和观测。"""

import os
from pathlib import Path
import runpy
import sys

from .parallel import verify_visible
from .protocol import (GENERATION, PINS, TERMS, atomic, demo_hash, load, require, verify_files)
from .retrieval import Search


def validate_trigger(engine, cfg):
    expected = {k: cfg[f"trigger_{k}_weight"] for k in TERMS}
    require(engine.trigger_component_weights == expected and
            all(getattr(engine, f"trigger_{k}_weight") == w for k, w in expected.items()),
            "生效权重与配置不符")
    require(engine.trigger_policy == "js_kl_margin" and engine.trigger_ablation == "none"
            and engine.trigger_use_content_word_gate and engine.trigger_use_ewma
            and engine.trigger_ewma_beta == 0.65 and engine.check_real_words
            and engine.hallucination_threshold == cfg["hallucination_threshold"]
            and engine.query_policy == "real_words" and engine.retrieve_keep_top_k == 35
            and engine.retrieve_topk == 3 and engine.retriever_type == "BM25"
            and not (engine.use_query_bundle or engine.use_evidence_selection
                     or engine.use_margin_finalizer), "触发、门控或检索设置不符")
    return expected


def observe_engine(engine_class, cfg, stats):
    check = engine_class._hallucination_check_js_kl_margin
    inference = engine_class.inference

    def checked(self, outputs):
        stats["weights"] = validate_trigger(self, cfg)
        stats["risk_checks"] += 1
        return check(self, outputs)

    def validated(self, qid, question, demo, case, gold_answer=None):
        require(demo_hash([d["case"] for d in demo]) == PINS["demos"], "实际提示示例不符")
        return inference(self, qid, question, demo, case, gold_answer)

    engine_class.inference = validated
    engine_class._hallucination_check_js_kl_margin = checked


def observe_loaders(transformers, model_path, stats, phase):
    tokenizer_loader = transformers.AutoTokenizer.from_pretrained
    model_loader = transformers.AutoModelForCausalLM.from_pretrained

    def tokenizer(path, **kwargs):
        require(path == model_path, "分词器路径不符")
        return tokenizer_loader(path, local_files_only=True, **kwargs)

    def model(path, **kwargs):
        require(path == model_path and not kwargs.get("trust_remote_code"), "模型路径不符")
        net = model_loader(path, local_files_only=True, **kwargs)
        require(net.config.model_type == "qwen3" and str(net.dtype) == "torch.bfloat16"
                and all(p.device.type == "cuda" for p in net.parameters()), "模型类型、精度或显存不符")
        original = net.generate

        def counted(*args, **params):
            require(params["max_new_tokens"] == (20 if phase == "score" else 128), "生成上限不符")
            ids = params["input_ids"]
            result = original(*args, **params)
            sequences = result.sequences if hasattr(result, "sequences") else result
            stats["model_calls"] += 1
            stats["input_tokens"] += ids.shape[1]
            stats["output_tokens"] += sequences.shape[1] - ids.shape[1]
            return result

        net.generate = counted

        def forward(_net, _args, kwargs):
            if kwargs.get("output_attentions"):
                stats["attention_forwards"] += 1

        net.register_forward_pre_hook(forward, with_kwargs=True)
        return net

    transformers.AutoTokenizer.from_pretrained = staticmethod(tokenizer)
    transformers.AutoModelForCausalLM.from_pretrained = staticmethod(model)


def main():
    phase, raw = sys.argv[1:]
    require(phase in ("probe", "infer", "score"), "子进程阶段错误")
    opts = load(raw)
    src = Path(opts["src"])
    verify_files(src, PINS["engine"])
    require({p.name for p in src.iterdir()} <= set(PINS["engine"]) | {"__pycache__"},
            "请仅在独立 src 目录放置已核六个引擎文件")
    import torch
    import transformers

    sys.path.insert(0, str(src))
    import data
    import legacy_generation
    private = [data, legacy_generation]
    if phase != "score":
        import generate
        import retriever
        private.extend([generate, retriever])
    sys.path.pop(0)
    for module in private:
        require(Path(module.__file__).resolve() == (src / (module.__name__ + ".py")).resolve(),
                "私有引擎模块路径冲突")
    if phase == "probe":
        require(all(hasattr(generate.nlp, k) for k in ("pipe_names", "meta"))
                and "tagger" in generate.nlp.pipe_names
                and any(x in generate.nlp.pipe_names for x in ("parser", "senter", "sentencizer")),
                "spaCy 缺词性或分句管线")
        require(transformers.__version__ == "4.51.3", "检查原版 Transformers 环境")
        require(hasattr(data, "HotpotQA") and hasattr(retriever, "BM25"), "原引擎依赖未就绪")
        return

    verify_visible(torch, opts["gpu"])
    cfg = load(opts["config"])
    stats = dict(risk_checks=0, model_calls=0, input_tokens=0, output_tokens=0, attention_forwards=0)
    observe_loaders(transformers, cfg["model_name_or_path"], stats, phase)
    if phase == "infer":
        backend = Search(opts["service"])
        retriever.BM25Search = backend.binding
        observe_engine(generate.KGD, cfg, stats)
        sys.argv = [str(src / "main.py"), "-c", opts["config"]]
    else:
        sys.argv = [str(src / "evaluate_.py"), "--dir", opts["result"]]
    runpy.run_path(sys.argv[0], run_name="__main__")
    record = load(os.environ["GMST_REPRO_GENERATION_RECORD"])
    require(all(record[k] == v for k, v in GENERATION.items()), "采样配置与冻结版本不符")
    if phase == "infer":
        require(stats["risk_checks"] > 0, "未实际执行融合检测分支")
        stats["searches"] = backend.calls
        stats["search_seconds"] = backend.seconds
    stats["peak_allocated"] = torch.cuda.max_memory_allocated()
    stats["peak_reserved"] = torch.cuda.max_memory_reserved()
    atomic(Path(opts["observation"]), stats)


if __name__ == "__main__":
    main()
