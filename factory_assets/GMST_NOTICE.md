# GMST paired engine · sources and changes

`gmst/` is a HotpotQA-only adaptation for the paired Qwen3 run. The project
contributes the GMST risk combination, paired configuration, Qwen3 adapter
and integration with the verified worker. Repository licensing for original
contributions is in [LICENSE](../LICENSE). Retain this notice and both
license texts with the derived sources.

- [ETC](https://github.com/pkukcl/ETC/tree/facd465538d91a3c9017f002fe235aefb96389b8)
  (`facd465538d91a3c9017f002fe235aefb96389b8`). Copyright (c) 2025 pkuserc.
  [MIT license](ETC_LICENSE).
- [DRAGIN](https://github.com/oneal2000/DRAGIN/tree/9380c94bba500733e64e49c150de7385a1d75086)
  (`9380c94bba500733e64e49c150de7385a1d75086`).
  [Apache License 2.0](DRAGIN_LICENSE).

| Modified file | Retained material and changes |
| --- | --- |
| [data.py](gmst/data.py) | First eight `HotpotQA.examplars`, in order, from [DRAGIN src/data.py](https://github.com/oneal2000/DRAGIN/blob/9380c94bba500733e64e49c150de7385a1d75086/src/data.py#L335-L430), reformatted. Hotpot prompts and matching conventions are shared with ETC `data.py`. New ordered JSON reader and single-gold metric functions. No other examples or task loaders. |
| [evaluate_.py](gmst/evaluate_.py) | Adapted answer continuation and extraction from ETC `evaluate_.py` and DRAGIN `src/eval.py`. Only HotpotQA, local model loading, counted calls and the original output fields. |
| [retriever.py](gmst/retriever.py) | ETC `retriever.py` lexical search contract, with the worker binding required and only top-three text hits. No dense search, address discovery or fallback service. |
| [generate.py](gmst/generate.py) | Adapted ETC `generate.py` block grouping, attention aggregation, word query and repair flow, including counting behavior shared with DRAGIN `src/generate.py`. GMST uses the existing step-index risk calculation, gate and smoothing. Removed unused policies, diagnostics and resource defaults. |
| [main.py](gmst/main.py) | Single-attempt GMST entry with configuration, demonstration formatting and output conventions shared with ETC `main.py` and DRAGIN `src/main.py`. Removed all other task dispatch and profiling. |

[legacy_generation.py](gmst/legacy_generation.py) is the unchanged project
adapter. Input data, model weights and retrieval indexes are separate assets.
The Git checkout carries the notices. The runner stages only the six executable
files into a local working directory.
