// src/kernels/cpu/expert_layout.cpp - the per-layer expert table.  See the header.
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/hadamard.hpp"
#include "lamina/platform/cpu_arch.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#if LAMINA_X86 && defined(_MSC_VER)
#include <intrin.h>
#elif LAMINA_X86
#include <cpuid.h>
#endif

namespace lamina::kernels::cpu {

int cpu_isa_cap() {
    // LAMINA_FORCE_ISA (tests, the experimental older-CPU builds): the engine's own dispatch acts as if this CPU
    // stopped at that level.  ggml-cpu is not affected: it runs what the build compiled it for.
    static const int cap = [] {
        const char* f = std::getenv("LAMINA_FORCE_ISA");
        if (f == nullptr || f[0] == '\0') return 3;
        const std::string v(f);
        if (v == "avx2") return 2;
        if (v == "avx") return 1;
        if (v == "sse" || v == "sse4.2" || v == "none") return 0;
        std::fprintf(stderr, "lamina: LAMINA_FORCE_ISA=%s is not avx2, avx or sse; ignored\n", f);
        return 3;
    }();
    return cap;
}

const char* isa_floor_build() {
#if defined(LAMINA_ISA_FLOOR_AVX)
    return "avx";
#elif defined(LAMINA_ISA_FLOOR_NONE)
    return "sse4.2";
#else
    return "";
#endif
}

int iq256_gather_setting() {
    static const int s = [] {
        const char* v = std::getenv("LAMINA_IQ256_GATHER");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    return s;
}

#if LAMINA_X86
// ---- the AVX-512 probe (#795) ----
//
// expert.cpp and iq_avx512.cpp are compiled for AVX-512, and a TU compiled that way may use AVX-512 in ANY of its
// code.  The code that decides whether this CPU has AVX-512 therefore lives here, in a file compiled for the
// x86-64 baseline.
bool cpu_avx512_ok() {
    static const bool ok = [] {
        if (const char* f = std::getenv("LAMINA_FORCE_AVX2"); f != nullptr && f[0] == '1') return false;
        if (cpu_isa_cap() < 3) return false;
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
            int x[4];
            __cpuidex(x, (int) leaf, (int) sub);
            for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
            __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
        };
        cpuid(0, 0);
        if (r[0] < 7) return false;
        cpuid(1, 0);
        if (!((r[2] >> 27) & 1u)) return false;   // OSXSAVE
#if defined(_MSC_VER)
        const unsigned long long xcr0 = _xgetbv(0);
#else
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
        if ((xcr0 & 0xE6) != 0xE6) return false;   // the OS saves the AVX-512 state
        cpuid(7, 0);
        const unsigned ebx = r[1], ecx = r[2];
        return ((ebx >> 16) & 1u) && ((ebx >> 30) & 1u) && ((ebx >> 31) & 1u) && ((ecx >> 11) & 1u) &&
               ((ecx >> 1) & 1u);
    }();
    return ok;
}

bool cpu_avx2_ok() {
    static const bool ok = [] {
        if (cpu_isa_cap() < 2) return false;
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
            int x[4];
            __cpuidex(x, (int) leaf, (int) sub);
            for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
            __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
        };
        cpuid(0, 0);
        if (r[0] < 7) return false;
        cpuid(1, 0);
        const unsigned ecx1 = r[2];
        // FMA (12), OSXSAVE (27), AVX (28), F16C (29)
        if (!((ecx1 >> 12) & 1u) || !((ecx1 >> 27) & 1u) || !((ecx1 >> 28) & 1u) || !((ecx1 >> 29) & 1u)) return false;
#if defined(_MSC_VER)
        const unsigned long long xcr0 = _xgetbv(0);
#else
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
        if ((xcr0 & 0x6) != 0x6) return false;   // the OS saves the SSE and AVX state
        cpuid(7, 0);
        return ((r[1] >> 5) & 1u) != 0;   // AVX2
    }();
    return ok;
}

bool cpu_avx1_ok() {
    // AVX (Sandy Bridge, 2011): AVX + OSXSAVE with the OS saving the YMM state; FMA, F16C and AVX2 not needed.
    // From the Strata_Dirigo fork (rwkeyes).
    static const bool ok = [] {
        if (cpu_isa_cap() < 1) return false;
        unsigned r[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
        int x[4];
        __cpuidex(x, 1, 0);
        for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
        __cpuid_count(1, 0, r[0], r[1], r[2], r[3]);
#endif
        if (!((r[2] >> 27) & 1u) || !((r[2] >> 28) & 1u)) return false;   // OSXSAVE, AVX
#if defined(_MSC_VER)
        const unsigned long long xcr0 = _xgetbv(0);
#else
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
        return (xcr0 & 0x6) == 0x6;
    }();
    return ok;
}

namespace {
void cpuid_regs(unsigned leaf, unsigned sub, unsigned r[4]) {
#if defined(_MSC_VER)
    int x[4];
    __cpuidex(x, (int) leaf, (int) sub);
    for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}
}   // namespace

const char* cpu_floor_missing() {
    // cpu_avx2_ok's and cpu_avx1_ok's reading, without LAMINA_FORCE_ISA's cap
    unsigned r[4];
    cpuid_regs(0, 0, r);
    const unsigned max_leaf = r[0];
    cpuid_regs(1, 0, r);
    const unsigned ecx = r[2];
    bool avx = false;
    if (((ecx >> 27) & 1u) && ((ecx >> 28) & 1u)) {   // OSXSAVE and AVX: XGETBV may run
#if defined(_MSC_VER)
        const unsigned long long xcr0 = _xgetbv(0);
#else
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
        avx = (xcr0 & 0x6) == 0x6;   // the OS saves the SSE and AVX state
    }
    bool avx2 = avx && ((ecx >> 12) & 1u) && ((ecx >> 29) & 1u) && max_leaf >= 7;   // FMA, F16C
    if (avx2) {
        cpuid_regs(7, 0, r);
        avx2 = ((r[1] >> 5) & 1u) != 0;
    }
    const char* floor = isa_floor_build();
    if (std::strcmp(floor, "sse4.2") == 0) return ((ecx >> 20) & 1u) ? nullptr : "SSE4.2";
    if (std::strcmp(floor, "avx") == 0) return avx ? nullptr : "AVX";
    return avx2 ? nullptr : "AVX2 (with FMA and F16C)";
}

bool cpu_gather_fast() {
    static const bool ok = [] {
        if (cpu_isa_cap() < 3) return false;   // LAMINA_FORCE_ISA: as on a CPU that stops at AVX2
        unsigned r[4];
        cpuid_regs(0, 0, r);
        const unsigned max_leaf = r[0];
        if (!(r[1] == 0x756e6547u && r[3] == 0x49656e69u && r[2] == 0x6c65746eu)) return false;   // "GenuineIntel"
        if (max_leaf < 7) return false;
        cpuid_regs(7, 0, r);
        if (r[0] < 1) return false;   // no sub-leaf 1
        cpuid_regs(7, 1, r);
        if (!((r[0] >> 4) & 1u)) return false;   // AVX-VNNI: Alder Lake, Sapphire Rapids and later
        // The E-core-only parts with AVX-VNNI are not hybrid, so the core type below may not tell them apart: Alder
        // Lake-N / Twin Lake (6/BEh), Grand Ridge (6/B6h), Sierra Forest (6/AFh), Clearwater Forest (6/DDh).
        cpuid_regs(1, 0, r);
        const unsigned family = (r[0] >> 8) & 0xf, model = ((r[0] >> 4) & 0xf) | (((r[0] >> 16) & 0xf) << 4);
        if (family == 6 && (model == 0xBE || model == 0xB6 || model == 0xAF || model == 0xDD)) return false;
        return true;
    }();
    return ok;
}

bool cpu_gather_fast_here() {
    if (!cpu_gather_fast()) return false;
    static const unsigned max_leaf = [] {
        unsigned r[4];
        cpuid_regs(0, 0, r);
        return r[0];
    }();
    static const bool hybrid = [] {
        unsigned r[4];
        cpuid_regs(7, 0, r);
        return ((r[3] >> 15) & 1u) != 0;
    }();
    // A CPUID can cost a microsecond under a hypervisor (Windows with VBS), so once per thread.
    thread_local int here = -1;
    if (here < 0) {
        unsigned type = 0;
        if (max_leaf >= 0x1A) {
            unsigned r[4];
            cpuid_regs(0x1A, 0, r);
            type = r[0] >> 24;
        }
        // 40h a performance core, 20h an E-core; no core type is a non-hybrid part (P-cores, see cpu_gather_fast)
        here = type == 0x40 || (type == 0 && !hybrid) ? 1 : 0;
    }
    return here == 1;
}

bool cpu_avxvnni_ok() {
    static const bool ok = [] {
        if (const char* v = std::getenv("LAMINA_NO_AVXVNNI"); v != nullptr && std::atoi(v) != 0) return false;
        if (isa_floor_build()[0] != '\0' || cpu_isa_cap() < 3 || !cpu_avx2_ok()) return false;
        unsigned r[4];
        cpuid_regs(0, 0, r);
        if (r[0] < 7) return false;
        cpuid_regs(7, 0, r);
        if (r[0] < 1) return false;   // no sub-leaf 1
        cpuid_regs(7, 1, r);
        return ((r[0] >> 4) & 1u) != 0;   // AVX-VNNI; VEX-encoded, so the OS state is AVX's (cpu_avx2_ok)
    }();
    return ok;
}

bool cpu_mwaitx_ok() {
    static const bool ok = [] {
        if (const char* v = std::getenv("LAMINA_NO_MWAITX"); v != nullptr && std::atoi(v) != 0) return false;
        unsigned r[4];
        cpuid_regs(0x80000000u, 0, r);
        if (r[0] < 0x80000001u) return false;
        cpuid_regs(0x80000001u, 0, r);
        return ((r[2] >> 29) & 1u) != 0;   // MONITORX; a bit Intel's CPUs leave zero
    }();
    return ok;
}

bool cpu_waitpkg_ok() {
    static const bool ok = [] {
        if (const char* v = std::getenv("LAMINA_NO_UMWAIT"); v != nullptr && std::atoi(v) != 0) return false;
        unsigned r[4];
        cpuid_regs(0, 0, r);
        if (r[0] < 7u) return false;
        cpuid_regs(7, 0, r);
        return ((r[2] >> 5) & 1u) != 0;   // WAITPKG
    }();
    return ok;
}

std::string cpu_name() {
    unsigned r[12] = {};
#if defined(_MSC_VER)
    int x[4];
    __cpuid(x, (int) 0x80000000u);
    if ((unsigned) x[0] < 0x80000004u) return "unknown";
    for (unsigned i = 0; i < 3; ++i) {
        __cpuid(x, (int) (0x80000002u + i));
        for (int j = 0; j < 4; ++j) r[i * 4 + j] = (unsigned) x[j];
    }
#else
    unsigned a = 0, b = 0, c = 0, d = 0;
    __cpuid(0x80000000u, a, b, c, d);
    if (a < 0x80000004u) return "unknown";
    for (unsigned i = 0; i < 3; ++i) __cpuid(0x80000002u + i, r[i * 4], r[i * 4 + 1], r[i * 4 + 2], r[i * 4 + 3]);
#endif
    char s[49] = {};
    std::memcpy(s, r, 48);
    std::string name(s);
    const size_t b0 = name.find_first_not_of(' '), b1 = name.find_last_not_of(' ');
    return b0 == std::string::npos ? std::string("unknown") : name.substr(b0, b1 - b0 + 1);
}

void q2_rows_any(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                 int r0, int r1) {
    if (cpu_avx512_ok()) q2_0_gguf_rows_multi(w, row_bytes, nblocks, a, nt, out, r0, r1);
    else if (cpu_avx2_ok()) q2_0_gguf_rows_multi_avx2(w, row_bytes, nblocks, a, nt, out, r0, r1);
    else q2_0_gguf_rows_multi_avx1(w, row_bytes, nblocks, a, nt, out, r0, r1);   // issue #1699: the third rung
}

void act_quant_any(const float* x, int n, ActQ& a) {
    if (cpu_avx512_ok()) act_quant(x, n, a);
    else if (cpu_avx2_ok()) act_quant_avx2(x, n, a);
    else act_quant_avx1(x, n, a);   // issue #1699
}
#else
// arm64: none of the x86 kernels exist, so every probe answers no and the experts run on ggml-cpu's dot products
// (native_expert.cpp) or the scalar references (tq_cpu.cpp)
bool cpu_avx512_ok() { return false; }
bool cpu_avx2_ok() { return false; }
bool cpu_avx1_ok() { return false; }
const char* cpu_floor_missing() { return nullptr; }
bool cpu_gather_fast() { return false; }
bool cpu_gather_fast_here() { return false; }
bool cpu_avxvnni_ok() { return false; }
bool cpu_mwaitx_ok() { return false; }
bool cpu_waitpkg_ok() { return false; }
std::string cpu_name() { return "unknown"; }
// q2_native_kernels() is false here: a Q2_0 layer runs on ggml-cpu's Q2_0 dot
void q2_rows_any(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) { std::abort(); }
void act_quant_any(const float*, int, ActQ&) { std::abort(); }
#endif

bool expert_layout_of(const ExpertTable& table, int64_t n_layers, const HadamardSpec& h, ExpertLayout& L,
                      std::string& err) {
    if ((int64_t) table.layers.size() != n_layers) {
        err = "the pack's experts span " + std::to_string(table.layers.size()) + " layers, the model " +
              std::to_string(n_layers);
        return false;
    }
    L = ExpertLayout{};
    L.n_layers = n_layers;
    L.n_expert = table.n_expert;
    L.hadamard = &h;
    L.fmt.resize((size_t) n_layers);
    L.offset.assign((size_t) n_layers, 0);
    L.bytes.assign((size_t) n_layers, 0);
    uint64_t at = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        const ExpertTable::Layer& e = table.layers[(size_t) l];
        NativeFmt f;
        if (!native_fmt(e.gu_type, e.d_type, table.n_embd, table.n_ff, f, err)) return false;
        if (h.any()) {
            f.had_block = h.block;
            f.had_gu = h.gu(l);
            f.had_d = h.down(l);
            f.gu_signs = f.had_gu ? h.signs_of((int) f.n_embd) : nullptr;
            f.d_signs = f.had_d ? h.signs_of((int) f.n_ff) : nullptr;
        }
        if (f.bytes != e.blob) {
            err = "layer " + std::to_string(l) + "'s experts are " + std::to_string(e.blob) +
                  " B each, but their formats make " + std::to_string(f.bytes);
            return false;
        }
        L.fmt[(size_t) l] = f;
        L.offset[(size_t) l] = at;
        L.bytes[(size_t) l] = e.blob;
        if (e.blob > L.max_blob) L.max_blob = e.blob;
        at += e.blob * (uint64_t) L.n_expert;
    }
    L.total = at;
    return true;
}

}   // namespace lamina::kernels::cpu
