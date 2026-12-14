"""Language policy tables for TensorFold (patch 0014).

The q4lp DFA policy engine vendored from Burntgogi/qwen38-fn-ko-output (Apache-2.0): engine.py builds
the per-profile ByteDFA over the checkpoint's tokenizer, ucd17/ carries the UCD 17.0.0 script data.
"""
from .engine import PolicyEngine, VocabPack
from .ucd import PROFILES, UCD_VERSION

__all__ = ["PolicyEngine", "VocabPack", "PROFILES", "UCD_VERSION"]
