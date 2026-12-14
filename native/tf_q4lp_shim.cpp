// TensorFold's libtfgrammar ABI (tfg_*, zig/src/core/lanes/grammar.zig) over the vendored q4lp policy
// tables (native/qwen4_policy.hpp, from Burntgogi/qwen38-fn-ko-output, Apache-2.0). Built as
// libtfq4lp.so; patch 0014's server dlopens it beside xgrammar's libtfgrammar.so and hands its
// matcher to unstructured requests when TF_KO_POLICY_PROFILE and TF_Q4LP_DIR are set.
//
// tfg_open keeps only the vocab width; tfg_compile takes the .q4lp file path in `text` (the server
// reads it, the shim never reads the environment). tfg_words stays (vocab+31)/32 u32 words so every
// mask consumer's row stride is unchanged; fill copies through a u64 scratch because q4lp's
// fill_valid_bitset works in 64-bit words (bit_words = (V+63)/64) and would otherwise overrun the
// engine's ceil(V/32) u32 buffer when V % 64 is in 1..32.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "qwen4_policy.hpp"

#define TFG_API extern "C" __attribute__((visibility("default")))

using namespace qwen4::policy;

namespace {

// No token budget: allow every edge whose closing distance is finite.
constexpr uint32_t kRem = 0xFFFFu;
constexpr uint64_t kMaxTable = 256ull << 20;

struct Compiler {
    uint32_t vocab;
};

struct Compiled {
    CompiledPolicy* p;
};

struct Matcher {
    const CompiledPolicy* p;
    uint16_t st;
    std::vector<uint16_t> past;  // one entry per accepted token, for rollback
};

void setErr(char* err, size_t errlen, const char* msg) {
    if (!err || errlen == 0) return;
    std::snprintf(err, errlen, "%s", msg);
}

}  // namespace

extern "C" {

// tokenizer_json and stops are unused: the table carries the vocabulary's bytes, types and eos ids.
TFG_API void* tfg_open(const char*, size_t, int vocab, const int32_t*, int, char* err, size_t errlen) {
    if (vocab <= 0) {
        setErr(err, errlen, "language policy: vocab is not positive");
        return nullptr;
    }
    return new Compiler{static_cast<uint32_t>(vocab)};
}

TFG_API void tfg_close(void* c) { delete static_cast<Compiler*>(c); }

TFG_API int tfg_words(void* c) {
    return static_cast<int>((static_cast<Compiler*>(c)->vocab + 31) / 32);
}

// `text` is the .q4lp file path; kind is ignored (a policy table is one whole language profile).
TFG_API void* tfg_compile(void* cp, int, const char* text, size_t len, char* err, size_t errlen) {
    auto* c = static_cast<Compiler*>(cp);
    if (!text || len == 0 || len > 4096) {
        setErr(err, errlen, "language policy: no table path");
        return nullptr;
    }
    try {
        std::ifstream f(std::string(text, len), std::ios::binary | std::ios::ate);
        if (!f) {
            setErr(err, errlen, "language policy: the table cannot be opened");
            return nullptr;
        }
        const auto size = static_cast<uint64_t>(f.tellg());
        if (size == 0 || size > kMaxTable) {
            setErr(err, errlen, "language policy: the table is empty or too large");
            return nullptr;
        }
        std::vector<uint8_t> blob(size);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(size));
        if (!f) {
            setErr(err, errlen, "language policy: the table cannot be read");
            return nullptr;
        }
        auto* p = new CompiledPolicy(CompiledPolicy::deserialize(blob.data(), blob.size()));
        // A table built from the checkpoint's tokenizer is usually narrower: the model's padded tokens
        // stay masked off (fill leaves those bits 0), only a table wider than the logits is fatal.
        if (p->vocab_size > c->vocab) {
            setErr(err, errlen, "language policy: the table is wider than the model's vocabulary");
            delete p;
            return nullptr;
        }
        return new Compiled{p};
    } catch (...) {
        setErr(err, errlen, "language policy: the table is not a valid q4lp blob");
        return nullptr;
    }
}

TFG_API void tfg_free(void* g) {
    auto* c = static_cast<Compiled*>(g);
    if (!c) return;
    delete c->p;
    delete c;
}

TFG_API void* tfg_matcher(void* g) {
    try {
        return new Matcher{static_cast<Compiled*>(g)->p, 0, {}};  // state 0: the profile's base root
    } catch (...) {
        return nullptr;
    }
}

TFG_API void tfg_matcher_free(void* m) { delete static_cast<Matcher*>(m); }

// The token keeps the reply inside the policy: 1 taken, 0 refused (the state stays put), -1 failed.
// advance_token keeps eos at a root, so an accepted eos leaves the state where it was.
TFG_API int tfg_accept(void* m, int32_t token) {
    auto* w = static_cast<Matcher*>(m);
    if (token < 0) return 0;
    try {
        const uint32_t t = static_cast<uint32_t>(token);
        if (!w->p->is_allowed(w->st, t, kRem)) return 0;
        w->past.push_back(w->st);
        w->st = w->p->advance_token(w->st, t);
        return 1;
    } catch (...) {
        return -1;
    }
}

TFG_API int tfg_rollback(void* m, int n) {
    auto* w = static_cast<Matcher*>(m);
    if (n < 0 || static_cast<size_t>(n) > w->past.size()) return -1;
    try {
        for (int i = 0; i < n; ++i) {
            w->st = w->past.back();
            w->past.pop_back();
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

// The policy has no stop token of its own; the stream's eos ends the reply.
TFG_API int tfg_terminated(void*) { return 0; }

TFG_API int tfg_fill(void* m, int32_t* words, int n) {
    auto* w = static_cast<Matcher*>(m);
    if (!w->p || !words || n <= 0) return -1;
    try {
        thread_local std::vector<uint64_t> scratch;
        scratch.assign(w->p->bit_words, 0ull);
        w->p->fill_valid_bitset(w->st, kRem, scratch.data());
        const size_t u32_words = static_cast<size_t>(n);
        const size_t src = w->p->bit_words * 2;
        std::memcpy(words, scratch.data(), (u32_words < src ? u32_words : src) * sizeof(uint32_t));
        for (size_t i = src; i < u32_words; ++i) words[i] = 0;
        return 0;
    } catch (...) {
        return -1;
    }
}

// The policy forces no text (a single byte can complete a character in many tokens); MTP drafts stay the engine's.
TFG_API int tfg_drafts(void*, int32_t*, int) { return 0; }

// tfg_budget and tfg_budget_ready are absent: grammar_budget is not offered for a policy reply
// (lanes/grammar.zig reads the missing symbols as null and refuses grammar_budget requests).

}  // extern "C"
