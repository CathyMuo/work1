"""Minimal Qwen3 model-swap support; old model generation is untouched."""
import json
import os
from pathlib import Path
from transformers import GenerationConfig

def apply_legacy_generation(model):
    if model.config.model_type == "qwen3":
        # Qwen2.5-7B-Instruct local generation_config.json, frozen in provenance.
        config = GenerationConfig(
            do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
            repetition_penalty=1.05,
            bos_token_id=model.generation_config.bos_token_id,
            eos_token_id=model.generation_config.eos_token_id,
            pad_token_id=model.generation_config.pad_token_id,
        )
        model.generation_config = config
    record = os.environ.get("GMST_REPRO_GENERATION_RECORD")
    if record:
        Path(record).write_text(json.dumps(model.generation_config.to_dict(), indent=2)+"\n")
