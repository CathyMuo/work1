# -*- coding: utf-8 -*-
"""K1（链保持的上下文重采样与出处计票）第 0 阶段的检验代码：T0（零 GPU）与 J1 税探针（四卡）。只推理，不训练。

本包是新增模块，不改 ``steprag/`` 的冻结规则。规则与门槛登记在 EXPERIMENT_GUIDE_FACTORY.md 第 11 节（运行前写死）。

  chains.py    标题、页面、锚点、连边、链枚举、先验与选链（T0 与 J1 的 K1-mini 共用）
  batchgen.py  成批生成：逐行等同于 steprag.stepread.generate_plain 的停止与收尾规则；可按行设温度采样
  voting.py    出处门与加权计票（K1、随机子集、逐段隔离、自洽共用）
  bm25local.py 小集合上的 BM25 打分（J1 的段落名次）
  stats.py     税、收回比例、按题配对的分层自助法与判据
  data.py      题集读取、金标段落、题号清单的构造与哈希
"""

__version__ = "0.1.0"
