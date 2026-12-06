// include/lamina/kernels/cpu/expert_layout.hpp - where each routed expert lives in the arena.
//
// The pack computed from a model's GGUF (core::PackImage) keeps each expert's raw GGUF slices, so the blob size and
// the formats change from layer to layer; its `native_experts.txt` says how (expert_layout_parse_text).  Everything
// that touches an expert blob - the arena, the VRAM tier, the prompt path, the CPU pool, the GPU window - takes the
// model's table, which its run reads from the pack (core::ExpertSource::layout() hands it on).
#pragma once

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/cpu/hadamard.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace lamina::kernels::cpu {

struct ExpertLayout {
    int64_t n_layers = 0, n_expert = 0;
    std::vector<NativeFmt> fmt;            ///< per layer
    std::vector<uint64_t> offset, bytes;   ///< per layer: where its n_expert blobs start, bytes per blob
    int version = 0;                       ///< native_experts.txt's header version (0 = none given)
    uint64_t max_blob = 0;                 ///< the largest layer's blob
    uint64_t total = 0;                    ///< every layer's blobs
    /// The Hadamard spec the layout was read with (expert_layout_parse_text's, which its caller keeps while the layout
    /// is used): the layers' sign vectors point into it.  Null: none read.
    const HadamardSpec* hadamard = nullptr;

    uint64_t blob_bytes(int64_t layer) const { return bytes[(size_t) layer]; }
    /// The experts' rotation: that spec, or an empty one (none folded)
    const HadamardSpec& rotation() const {
        static const HadamardSpec none;
        return hadamard != nullptr ? *hadamard : none;
    }
};

/// Whether this CPU (and its OS) runs the AVX-512 kernels (F, BW, VL, VNNI, VBMI).  Probed in a
/// file compiled without AVX-512, so asking is safe everywhere; LAMINA_FORCE_AVX2=1 answers no (for tests).
bool cpu_avx512_ok();
/// Whether this CPU (and its OS) runs the AVX2 kernels (AVX, AVX2, FMA, F16C): the floor of every expert kernel
/// (q2_avx2.cpp, iq_avx2.cpp, and ggml-cpu in the portable build).  LAMINA_FORCE_AVX2 does not change it.
bool cpu_avx2_ok();
/// Whether this CPU (and its OS) runs AVX (Sandy Bridge and newer): the AVX1 router dot (kq_avx1.cpp) and ggml-cpu in
/// a LAMINA_ISA_FLOOR=avx build.  The other expert rows then run on ggml-cpu (experimental, slow).
bool cpu_avx1_ok();
/// LAMINA_FORCE_ISA=avx2|avx|sse caps the probes above (3 = no cap, 2 = AVX2, 1 = AVX, 0 = SSE4.2), so the older-CPU
/// paths run on any PC: tests and the experimental builds' checks.  ggml-cpu keeps what it was compiled for.
int cpu_isa_cap();
/// The experimental older-CPU build this engine is ("avx", "sse4.2"), or "" for the normal build (AVX2 floor).
const char* isa_floor_build();
/// What this build needs of the CPU and this one (with its OS) lacks: "AVX2 (with FMA and F16C)", or an older-CPU
/// build's "AVX" or "SSE4.2"; nullptr when it has it all, and on arm64. The CPU's own answer: LAMINA_FORCE_ISA does
/// not cap it. The programs ask it before anything else of theirs runs (src/platform/cpu_floor.cpp).
const char* cpu_floor_missing();
/// LAMINA_IQ256_GATHER, the AVX-2 i-quant kernels' gathered grid decode (iq_avx2.cpp): -1 unset (auto, see
/// cpu_gather_fast_here), 0 the scalar decode on every core, 1 the gathered one on every core.
int iq256_gather_setting();
/// Whether this CPU's performance cores gather the IQ grid entries faster than they assemble them from scalar loads:
/// an Intel CPU with AVX-VNNI, i.e. Alder Lake / Sapphire Rapids or newer, and not one of the E-core-only parts.
/// The older Intel cores gather slowly (Haswell, Broadwell) or under the Downfall (GDS) microcode (Skylake to Tiger
/// Lake), AMD Zen 2/3 gather slowly, and Zen 4/5 run the AVX-512 kernels.  LAMINA_FORCE_ISA answers no.
bool cpu_gather_fast();
/// cpu_gather_fast() and the CALLING THREAD runs on a performance core: CPUID 1Ah core type 40h on a hybrid CPU (its
/// E-cores, 20h, gather slower than they assemble).  Probed once per thread: the pool pins each worker to one core.
bool cpu_gather_fast_here();
/// Whether the AVX-2 expert kernels take their AVX-VNNI forms (vpdpwssd / vpdpbusd: Alder Lake, Sapphire Rapids and
/// later, P- and E-cores alike; the same integer sums): cpu_avx2_ok() and CPUID 7.1:EAX[4], not capped by
/// LAMINA_FORCE_ISA, and not an older-CPU build (LAMINA_ISA_FLOOR, which stays on its floor and AVX2).
/// LAMINA_NO_AVXVNNI=1 answers no.
bool cpu_avxvnni_ok();
/// Whether this CPU has MONITORX / MWAITX (AMD: CPUID 8000_0001h ECX[29]; user-mode instructions, nothing asked of
/// the OS): the pool's parked workers wait in them (pool.hpp).  LAMINA_NO_MWAITX=1 answers no.
bool cpu_mwaitx_ok();
/// Whether this CPU has UMONITOR / UMWAIT (Intel's WAITPKG: CPUID 7h ECX[5], Alder Lake and Sapphire Rapids on;
/// user-mode instructions, their longest wait the OS's limit): the pool's parked workers wait in them where the CPU
/// has no MWAITX (pool.hpp).  LAMINA_NO_UMWAIT=1 answers no.
bool cpu_waitpkg_ok();
/// Whether a native pack's matrices of this ggml type and input width `n_in` run on Lamina's own Q2_0 kernels
/// (q2_rows_any's AVX-512, AVX2 and AVX rungs; the AVX2 and AVX rows pair 64-value blocks, so a width that is not a
/// multiple of 128 takes ggml-cpu's dot there).  On a CPU without AVX (an older-CPU build: ggml-cpu compiled for its
/// SSE; LAMINA_FORCE_ISA=sse) a Q2_0 layer takes ggml-cpu's own Q2_0 vec_dot like every other native type: slower,
/// but it runs.
inline bool q2_native_kernels(int type, int64_t n_in) {
    return type == GgmlType::Q2_0 && cpu_avx1_ok() && (cpu_avx512_ok() || n_in % 128 == 0);
}
/// The CPU's brand string (CPUID 0x80000002..4), for messages; "unknown" when it has none.
std::string cpu_name();
/// Q2_0 GGUF rows / activation quantizer on the kernels this CPU has.
void q2_rows_any(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                 int r0, int r1);
void act_quant_any(const float* x, int n, ActQ& a);

/// Reads the native_experts.txt text of the pack computed from the model's GGUF (core::PackImage) into `out`: the
/// model's layout (its run's, and core::model_file_problem's check of a file), its layers folded as `hadamard` says
/// (the pack's: kept while `out` is used).  The header's expert count and widths win over `n_expert` and Flash-Next's
/// widths.  Versions up to kExpertLayoutVersion are read; a newer one is refused.
bool expert_layout_parse_text(const std::string& native_experts, int64_t n_layers, int64_t n_expert,
                              const HadamardSpec& hadamard, ExpertLayout& out, std::string& err);
/// The newest native_experts.txt this engine reads: v3, each layer's expert formats, offset and blob size.
inline constexpr int kExpertLayoutVersion = 3;

}   // namespace lamina::kernels::cpu
