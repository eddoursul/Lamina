// include/lamina/core/draft_head.hpp - a drafter's head through its 2-bit copy (lamina/kernels/draft_proxy.hpp), for
// the engines whose drafts take the head's argmax.  A draft only proposes: the verify window decides, so neither the
// copy's rare other pick nor its approximate probability reaches the answer.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/kernels/draft_proxy.hpp"

#include <cuda_runtime.h>

#include <cstdlib>

namespace lamina::core {

class DraftHead {
public:
    enum class Made { yes, off, no_kernels, no_room };

    /// The copy of `rows` on the current device, whose data and ids stay the caller's.  Nothing is held where it is not
    /// made: LAMINA_DRAFT_PROXY=0 (off), a type or width without kernels, or no VRAM for it.
    Made make(const lamina::kernels::DraftRows& rows, cudaStream_t st) {
        using namespace lamina::kernels;
        reset();
        const char* e = std::getenv("LAMINA_DRAFT_PROXY");
        if (e != nullptr && std::atoi(e) == 0) return Made::off;
        if (!draft_proxy_supported(rows.type, rows.n_in)) return Made::no_kernels;
        if (!copy_.alloc(draft_proxy_bytes(rows.n, rows.n_in)) || !scratch_.alloc(draft_proxy_scratch_bytes(rows.n))) {
            reset();
            return Made::no_room;
        }
        rows_ = rows;
        cudaMemsetAsync(scratch_, 0, draft_proxy_scratch_bytes(rows.n), st);
        draft_proxy_pack(rows, copy_, st);
        cudaStreamSynchronize(st);
        return Made::yes;
    }
    void reset() {
        copy_.reset();
        scratch_.reset();
        rows_ = {};
    }
    bool on() const { return copy_ != nullptr; }
    /// The VRAM a copy of `n` rows of `n_in` values takes
    static std::size_t need(int64_t n, int n_in) {
        return lamina::kernels::draft_proxy_bytes(n, n_in) + lamina::kernels::draft_proxy_scratch_bytes(n);
    }
    std::size_t bytes() const { return on() ? need(rows_.n, rows_.n_in) : 0; }
    /// The draft and its probability from the FP32 state (read by a BF16 head alone) and its q8_1 blocks.
    /// Graph-capturable.
    void pick(const float* x, const void* x_q8_1, int32_t* id, float* prob, cudaStream_t st) const {
        lamina::kernels::draft_proxy_top1(rows_, copy_, x, x_q8_1, id, prob, scratch_, st);
    }

private:
    lamina::kernels::DraftRows rows_;
    DeviceBuffer copy_, scratch_;
};

}   // namespace lamina::core
