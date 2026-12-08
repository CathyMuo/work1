# -*- coding: utf-8 -*-
"""StepRead：并行择证读取（只推理，不训练）。规则 S1–S8 见 stepread.py 文首。"""

__version__ = "0.1.0"

from .stepread import (generate_plain, generate_stepread, run_question, select_branch,  # noqa: F401
                       support)
