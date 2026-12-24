// include/lamina/kernels/draft_proxy.hpp - a drafter's head argmax through a 2-bit copy of its rows (jesdga95/basalt's
// two-stage argmax): every row is scored from the copy (32-weight groups of four levels and a half scale: 800 bytes a
// row of 2560 against Q6_K's 2100 and Q8_0's 2720), the rows whose score is near the best are scored exactly (bitwise
// the logits of the head's product), and the exact best is the draft.  Its softmax probability takes the rescored
// rows' exact terms and the others' approximate ones.
#pragma once

#include <cstddef>
#include <cstdint>

namespace lamina::kernels {

/// The rows a draft picks among, as the head's product reads them: Q6_K, Q5_K, Q8_0 or Q4_0 (native_mmvq's logits from
/// the q8_1 column) or BF16 (bf16_gemv_fp32_mmvf_multi's from the FP32 one)
struct DraftRows {
    int type = -1;
    int n_in = 0;    ///< a row's values
    int64_t n = 0;   ///< the rows, up to INT32_MAX
    const void* data = nullptr;
    const int32_t* ids = nullptr;   ///< row r's token (on the device); null: r
    /// Row r's place among `data`'s rows (on the device; `ids` where `data` is the whole head); null: r
    const int32_t* at = nullptr;
};

/// Whether the copy has kernels for rows of `n_in` values of `ggml_type`
bool draft_proxy_supported(int ggml_type, int n_in) noexcept;
std::size_t draft_proxy_bytes(int64_t n_rows, int n_in);
/// `rows` into the copy.
void draft_proxy_pack(const DraftRows& rows, void* proxy, void* stream);

/// The argmax row of rows . x as its token, and its softmax probability over the rows.  `x`: the FP32 column, read by
/// BF16 rows alone; `x_q8_1`: its q8_1 one.  `scratch`: draft_proxy_scratch_bytes(rows.n), zeroed once before the first
/// launch.  Graph-capturable.
std::size_t draft_proxy_scratch_bytes(int64_t n_rows);
void draft_proxy_top1(const DraftRows& rows, const void* proxy, const float* x, const void* x_q8_1, int32_t* out_id,
                      float* out_prob, void* scratch, void* stream);

}   // namespace lamina::kernels
