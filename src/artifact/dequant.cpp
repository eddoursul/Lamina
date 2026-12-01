// src/artifact/dequant.cpp - the `lamina-dequant` CLI: Q2_0's structural invariant on a GGUF's first Q2_0 tensors,
// and for the first tensor of each other format the dequantizers read (Q5_0, IQ4_NL, Q6_K, Q4_K, Q5_K, Q3_K, IQ4_XS)
// a checksum of its first 64 blocks and its first values, to compare with another implementation on the same bytes.
// The dequantizers themselves are header-only in include/lamina/artifact/dequant.hpp.
//
// Usage: lamina-dequant <file.gguf>.  Exit 0: every Q2_0 value checked holds; 1: a violation, a tensor cut short (a
// download under way) or a file that does not open; 2: no Q2_0 tensor to check, or no file named.
#include "lamina/artifact/dequant.hpp"
#include "lamina/artifact/ggml_type.hpp"

#include <algorithm>
#include <set>

#ifdef LAMINA_DEQUANT_SELFTEST
using lamina::GgmlType;

namespace {
/// Whether the first `blocks` blocks of `bytes` each of `t` lie inside its file
bool inside(const lamina::GgufFile& g, const lamina::TensorInfo& t, uint64_t blocks, uint64_t bytes) {
    const uint64_t payload = g.file_size() - g.data_start();
    return t.offset <= payload && blocks * bytes <= payload - t.offset;
}
}   // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: lamina-dequant <file.gguf>\n");
        return 2;
    }
    try {
        lamina::GgufFile g(argv[1]);
        int checked = 0, bad = 0, cut = 0;
        for (const auto& t : g.tensors()) {
            if (t.type != GgmlType::Q2_0) continue;
            if (checked >= 8) break;
            const uint64_t nblocks = std::min<uint64_t>(t.elements() / 64, 64);
            if (!inside(g, t, nblocks, 18)) {
                std::printf("  TRUNCATED %s: its first %llu blocks are not all inside the file\n", t.name.c_str(),
                            (unsigned long long) nblocks);
                ++cut;
                continue;
            }
            const uint8_t* base = g.tensor_data(t);
            for (uint64_t b = 0; b < nblocks; ++b) {
                const uint8_t* blk = base + b * 18;
                float out[64];
                lamina::dequantize_q2_0(blk, out);
                const float d = lamina::fp16_to_fp32(lamina::read_u16(blk));
                // STRUCTURAL INVARIANT: every value must be exactly one of {-d, 0, d, 2d}.
                for (int j = 0; j < 64; ++j) {
                    const float v = out[j];
                    const bool ok = (v == -d) || (v == 0.0f) || (v == d) || (v == 2.0f * d) || (d == 0.0f);
                    if (!ok) {
                        ++bad;
                        if (bad < 4)
                            std::printf("  VIOLATION %s block %llu elem %d: v=%g d=%g\n", t.name.c_str(),
                                        (unsigned long long) b, j, v, d);
                    }
                }
            }
            if (checked == 0) {
                // A folded checksum over the FIRST 64 blocks, for cross-checking against another implementation on
                // identical bytes. A single implementation being self-consistent proves little - two disagreeing is
                // what finds bugs.
                double sum = 0, sumabs = 0;
                for (uint64_t b = 0; b < nblocks; ++b) {
                    float out[64];
                    lamina::dequantize_q2_0(base + b * 18, out);
                    for (int j = 0; j < 64; ++j) {
                        sum += out[j];
                        sumabs += std::fabs(out[j]);
                    }
                }
                std::printf("  CHECKSUM %s sum=%.10g sumabs=%.10g\n", t.name.c_str(), sum, sumabs);
            }
            ++checked;
        }
        // the same cross-check for the first tensor of each other format the dequantizers read
        std::set<uint32_t> seen;
        for (const auto& t : g.tensors()) {
            if (t.type != GgmlType::Q5_0 && t.type != GgmlType::IQ4_NL && t.type != GgmlType::Q6_K &&
                t.type != GgmlType::Q4_K && t.type != GgmlType::Q5_K && t.type != GgmlType::Q3_K &&
                t.type != GgmlType::IQ4_XS)
                continue;
            if (!seen.insert(t.type).second) continue;
            int nel = 0, bsz = 0;   // elements and bytes a block
            lamina::block_geometry(t.type, nel, bsz);
            const uint64_t nb = std::min<uint64_t>(t.elements() / (uint64_t) nel, 64);
            if (nb == 0 || !inside(g, t, nb, (uint64_t) bsz)) {
                std::printf("  TRUNCATED %s: its first %llu blocks are not all inside the file\n", t.name.c_str(),
                            (unsigned long long) nb);
                ++cut;
                continue;
            }
            const uint8_t* base = g.tensor_data(t);
            auto dequantize = [&](const uint8_t* blk, float* out) {
                if (t.type == GgmlType::IQ4_NL) lamina::dequantize_iq4_nl(blk, out);
                else if (t.type == GgmlType::Q6_K) lamina::dequantize_q6_K(blk, out);
                else if (t.type == GgmlType::Q4_K) lamina::dequantize_q4_K(blk, out);
                else if (t.type == GgmlType::Q5_K) lamina::dequantize_q5_K(blk, out);
                else if (t.type == GgmlType::Q3_K) lamina::dequantize_q3_K(blk, out);
                else if (t.type == GgmlType::IQ4_XS) lamina::dequantize_iq4_xs(blk, out);
                else lamina::dequantize_q5_0(blk, out);
            };
            double sum = 0, sumabs = 0;
            for (uint64_t b = 0; b < nb; ++b) {
                float out[256];
                dequantize(base + b * bsz, out);
                for (int j = 0; j < nel; ++j) {
                    sum += out[j];
                    sumabs += std::fabs(out[j]);
                }
            }
            std::printf("  CHECKSUM %s %s sum=%.10g sumabs=%.10g\n", t.type_name(), t.name.c_str(), sum, sumabs);
            float f8[256];
            dequantize(base, f8);
            std::printf("  REF first8:");
            for (int j = 0; j < 8; ++j) std::printf(" %.6g", f8[j]);
            std::printf("\n");
        }
        const char* verdict = bad || cut ? "FAIL" : checked ? "PASS" : "nothing to check";
        std::printf(
            "%s\n  Q2_0 tensors spot-checked: %d\n  symbolic invariant violations: %d, tensors cut short: %d -> %s\n",
            argv[1], checked, bad, cut, verdict);
        return bad || cut ? 1 : checked ? 0 : 2;
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 1;
    }
}
#endif
