#!/usr/bin/env python3
"""Build the language policy's .q4lp tables for TensorFold (patch 0014).

Reads the checkpoint's tokenizer (tokenizer.json, or a pack's vocab.json + token_type.json), compiles
one q4lp DFA per profile with the vendored native/q4lp engine, and writes <out>/<profile>.q4lp plus
runtime.json (the manifest the shim and the table check read). Run by scripts/prepare.sh when
KO_POLICY is set; needs numpy, like the rest of the tooling.

Usage: python3 scripts/q4lp_prepare.py <checkpoint-dir> <out-dir> [profile ...]   (default: ko)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "native"))

from q4lp import PROFILES, PolicyEngine, VocabPack  # noqa: E402

_BYTE_ALPHABET = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
_BYTE_DECODER = {chr(b): b for b in _BYTE_ALPHABET}
_BYTE_DECODER.update({chr(256 + i): b for i, b in enumerate(sorted(set(range(256)) - set(_BYTE_ALPHABET)))})
_EOS_TEXT = {"<|endoftext|>", "<|im_end|>"}


def load_vocab(pack_dir: Path) -> VocabPack:
    """The checkpoint's pieces as raw bytes, their types and its eos ids (same reader as the reference repo's)."""
    tok_dir = pack_dir / "tokenizer" if (pack_dir / "tokenizer").is_dir() else pack_dir
    if (tok_dir / "vocab.json").is_file() and (tok_dir / "token_type.json").is_file():
        vocab_json = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8-sig"))
        kinds = json.loads((tok_dir / "token_type.json").read_text(encoding="utf-8-sig"))
        tokens = [""] * len(vocab_json)
        for text, idx in vocab_json.items():
            tokens[idx] = text
        return VocabPack.from_strata_tokens(tokens, kinds)
    if (tok_dir / "tokenizer.json").is_file():
        tj = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8-sig"))
        model_vocab: dict[str, int] = tj.get("model", {}).get("vocab", {})
        added = tj.get("added_tokens", [])
        n = max([max(model_vocab.values(), default=-1)] + [int(t["id"]) for t in added if "id" in t]) + 1
        tokens = [b""] * n
        kinds = [5] * n
        ctrl = {}
        for text, idx in model_vocab.items():
            idx = int(idx)
            tokens[idx] = bytes(_BYTE_DECODER[ch] for ch in text) if all(ch in _BYTE_DECODER for ch in text) else text.encode("utf-8")
            kinds[idx] = 1
        for entry in added:
            idx = int(entry["id"])
            content = str(entry["content"])
            tokens[idx] = content.encode("utf-8")
            if entry.get("special", False):
                kinds[idx] = 3
                ctrl[idx] = content
            else:
                kinds[idx] = 1
        eos = [i for i, t in ctrl.items() if t in _EOS_TEXT]
        if not eos:
            raise SystemExit(f"no {_EOS_TEXT} among the added tokens of {tok_dir}/tokenizer.json")
        return VocabPack.from_raw(tokens, kinds, eos, ctrl)
    raise SystemExit(f"no tokenizer.json (or vocab.json/token_type.json) under {pack_dir}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("profiles", nargs="*", default=["ko"])
    a = ap.parse_args()
    for p in a.profiles:
        if p not in PROFILES:
            raise SystemExit(f"unknown profile {p!r}; the vendored engine offers: {', '.join(sorted(PROFILES))}")
    a.out.mkdir(parents=True, exist_ok=True)
    vocab = load_vocab(a.checkpoint)
    manifest = {"ucd_version": None, "vocab_size": len(vocab.tokens), "eos_ids": list(vocab.eos_ids),
                "tokenizer_fingerprint": vocab.tokenizer_fingerprint, "tables": {}}
    for profile in a.profiles:
        eng = PolicyEngine(profile, vocab)
        blob = eng.serialize()
        out_file = a.out / f"{profile}.q4lp"
        tmp = out_file.with_suffix(".tmp")
        tmp.write_bytes(blob)
        tmp.replace(out_file)
        manifest["ucd_version"] = eng.ucd_version if hasattr(eng, "ucd_version") else "UCD-17.0.0"
        manifest["tables"][profile] = {"file": out_file.name, "sha256": hashlib.sha256(blob).hexdigest(),
                                       "states": eng.num_states, "vocab_size": eng.vocab_size}
        print(f"{profile}: {out_file} ({len(blob)} bytes, {eng.num_states} DFA states)")
    (a.out / "runtime.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
