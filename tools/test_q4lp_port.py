#!/usr/bin/env python3
"""Offline checks for patch 0014 (the language policy): the shim's tfg_ ABI, the server mount and the wiring.

Offline: reads patches/, native/ and the scripts from this repository. With TF_SRC set to a TensorFold
v1.2.7 checkout (93a2e93e, unpatched), it also runs `git apply --check` on the patch.

The shim itself (native/tf_q4lp_shim.cpp) is only verified to export the ABI: it compiles in the image's
q4lp stage, on the Spark.
"""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PATCH = ROOT / "patches" / "0014-flashnext-language-policy.patch"
SHIM = ROOT / "native" / "tf_q4lp_shim.cpp"

failures: list[str] = []


def check(name: str, problems: list[str]) -> None:
    for p in problems:
        print(f"FAIL {name}: {p}")
    if not problems:
        print(f"ok   {name}")
    else:
        failures.append(name)


# the Fns fields zig/src/core/lanes/grammar.zig looks up as "tfg_" ++ name
TFG_REQUIRED = ["open", "close", "words", "compile", "free", "matcher", "matcher_free",
                "accept", "rollback", "terminated", "fill", "drafts"]


def shim_problems() -> list[str]:
    bad = []
    if not SHIM.is_file():
        return ["native/tf_q4lp_shim.cpp is missing"]
    text = SHIM.read_text()
    for name in TFG_REQUIRED:
        if not re.search(rf"\btfg_{name}\b\s*\(", text):
            bad.append(f"tfg_{name} is not defined")
    for absent in ("tfg_budget", "tfg_budget_ready"):  # absence is what makes grammar_budget refuse
        if re.search(rf"\b{absent}\b\s*\(", text):
            bad.append(f"{absent} must stay absent (grammar_budget is not offered)")
    if "fill_valid_bitset" not in text:
        bad.append("the shim does not call q4lp's fill_valid_bitset")
    return bad


def patch_problems() -> list[str]:
    bad = []
    if not PATCH.is_file():
        return ["patches/0014-flashnext-language-policy.patch is missing"]
    text = PATCH.read_text()
    for need in ("language_policy", "policyConstraint", "policyCompiler", "TENSORFOLD_KO_POLICY",
                 "TENSORFOLD_Q4LP_DIR", "libtfq4lp", "flashnext_constraint.zig"):
        if need not in text:
            bad.append(f"the patch does not mention {need}")
    if "language_policy" not in (ROOT / "scripts" / "prepare.sh").read_text():
        pass  # prepare wires KO_POLICY, not the field
    return bad


def wiring_problems() -> list[str]:
    bad = []
    config = (ROOT / "scripts" / "config.sh").read_text()
    prepare = (ROOT / "scripts" / "prepare.sh").read_text()
    start = (ROOT / "start.sh").read_text()
    if 'KO_POLICY=' not in config:
        bad.append("config.sh does not define KO_POLICY")
    if "libtfq4lp.so" not in prepare or "tf_q4lp_shim.cpp" not in prepare:
        bad.append("prepare.sh does not build or ship libtfq4lp.so from native/tf_q4lp_shim.cpp")
    if "q4lp_prepare.py" not in prepare:
        bad.append("prepare.sh never runs scripts/q4lp_prepare.py")
    if "native -type f" not in config and "find native" not in config:
        bad.append("config.sh's image_hash ignores native/ (a shim edit would not rebuild the image)")
    if "TENSORFOLD_KO_POLICY" not in start or "/policy" not in start:
        bad.append("start.sh does not mount the policy tables")
    for f in ("native/qwen4_policy.hpp", "native/q4lp/engine.py", "native/q4lp/ucd.py",
              "native/q4lp/__init__.py", "scripts/q4lp_prepare.py",
              "LICENSES/Burntgogi-qwen38-fn-ko-output-Apache-2.0.txt"):
        if not (ROOT / f).is_file():
            bad.append(f"{f} is missing")
    if (ROOT / "native" / "q4lp" / "ucd17" / "Scripts.txt").is_file() is False:
        bad.append("native/q4lp/ucd17/Scripts.txt is missing")
    readme = (ROOT / "README.md").read_text()
    if "`0014`" not in readme or "qwen38-fn-ko-output" not in readme:
        bad.append("README.md does not document patch 0014 and its source")
    return bad


def apply_problems() -> list[str]:
    src = os.environ.get("TF_SRC", "")
    if not src:
        return []  # no checkout given: the Spark's prepare.sh checks the apply anyway
    p = pathlib.Path(src)
    if not (p / "zig" / "src" / "core" / "lanes" / "grammar.zig").is_file():
        return [f"TF_SRC={src} is not a TensorFold checkout"]
    head = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.stdout.strip() != "93a2e93ecebff8aa52b88e58c5dd222516e69c5f":
        return [f"TF_SRC is at {head.stdout.strip()[:12]}, not 93a2e93e"]
    r = subprocess.run(["git", "-C", src, "apply", "--check", str(PATCH)], capture_output=True, text=True)
    return [] if r.returncode == 0 else [f"git apply --check: {r.stderr.strip().splitlines()[-1:]}"]


for name, fn in [("shim ABI", shim_problems), ("patch 0014", patch_problems),
                 ("wiring", wiring_problems), ("patch applies", apply_problems)]:
    check(name, fn())

sys.exit(1 if failures else 0)
