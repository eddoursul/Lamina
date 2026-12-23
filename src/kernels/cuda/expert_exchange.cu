// src/kernels/cuda/expert_exchange.cu - the expert split's exchange through pinned memory (the header)
#include "lamina/kernels/expert_exchange.hpp"
#include "lamina/kernels/launch.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace lamina::kernels {
namespace {

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) cuda_failed("%s launch: %s", what, cudaGetErrorString(e));
}

constexpr int kThreads = 1024;   // a thread a load: a mapped access is a round trip of the link
constexpr int kLinkBlocks = 4;   // a chunk's rows: a few blocks take a link as fast as the whole card

/// `flag` shows `n`, after everything the block's threads have written
__device__ __forceinline__ void raise(uint32_t* flag, uint32_t n) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile uint32_t*) flag = n;
}
/// The block waits until `flag` shows `n`
__device__ __forceinline__ void await(const uint32_t* flag, uint32_t n) {
    while ((int32_t) (*(const volatile uint32_t*) flag - n) < 0) __nanosleep(100);
}

__global__ void __launch_bounds__(kThreads) post_kernel(const float4* __restrict__ x, const int32_t* __restrict__ ids,
                                                        const float* __restrict__ wts, int n4, int n_ent,
                                                        ExpertPost post, uint32_t* count) {
    const int i = threadIdx.x;
    if (i < n_ent) {
        post.ids[i] = ids[i];
        post.wts[i] = wts[i];
    }
    float4* const rows = reinterpret_cast<float4*>(post.rows);
    for (int c = i; c < n4; c += blockDim.x) rows[c] = x[c];
    const uint32_t n = *count + 1;
    __syncthreads();
    if (i == 0) *count = n;
    raise(post.rung, n);
}

__global__ void __launch_bounds__(kThreads) take_kernel(ExpertPost post, int n4, int n_ent, float4* __restrict__ x,
                                                        int32_t* __restrict__ ids, float* __restrict__ wts,
                                                        uint32_t* count) {
    const int i = threadIdx.x;
    if (i == 0) {
        const uint32_t n = *count + 1;
        *count = n;
        await(post.rung, n);
        __threadfence_system();
    }
    __syncthreads();
    if (i < n_ent) {
        ids[i] = post.ids[i];
        wts[i] = post.wts[i];
    }
    const float4* const rows = reinterpret_cast<const float4*>(post.rows);
    for (int c = i; c < n4; c += blockDim.x) x[c] = rows[c];
}

__global__ void __launch_bounds__(kThreads) answer_kernel(const float4* __restrict__ sum, int n4,
                                                          float4* __restrict__ rows, uint32_t* done,
                                                          const uint32_t* count) {
    for (int c = threadIdx.x; c < n4; c += blockDim.x) rows[c] = sum[c];
    raise(done, *count);
}

__global__ void __launch_bounds__(kThreads) add_kernel(float4* sum, bool own, int n4, ExpertAnswers a,
                                                       const uint32_t* count) {
    if (count != nullptr) {
        if (threadIdx.x == 0) {
            for (int s = 0; s < a.n; ++s) await(a.done[s], *count);
            __threadfence_system();
        }
        __syncthreads();
    }
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < n4; c += gridDim.x * blockDim.x) {
        float4 v = own ? sum[c] : make_float4(0.f, 0.f, 0.f, 0.f);
        for (int s = 0; s < a.n; ++s) {
            const float4 b = reinterpret_cast<const float4*>(a.rows[s])[c];
            v = make_float4(v.x + b.x, v.y + b.y, v.z + b.z, v.w + b.w);
        }
        sum[c] = v;
    }
}

/// n pieces, then `tail` words past them
template <class Piece>
__global__ void __launch_bounds__(kThreads) copy_kernel(Piece* __restrict__ to, const Piece* __restrict__ from,
                                                        size_t n, int tail) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (size_t c = i; c < n; c += (size_t) gridDim.x * blockDim.x) to[c] = from[c];
    if (i < (size_t) tail) reinterpret_cast<uint32_t*>(to + n)[i] = reinterpret_cast<const uint32_t*>(from + n)[i];
}
template <class Piece> void copy_pieces(void* to, const void* from, size_t bytes, cudaStream_t st) {
    const size_t n = bytes / sizeof(Piece);
    const auto blocks = (unsigned) std::clamp<size_t>((n + kThreads - 1) / kThreads, 1, kLinkBlocks);
    copy_kernel<Piece><<<blocks, kThreads, 0, st>>>(static_cast<Piece*>(to), static_cast<const Piece*>(from), n,
                                                    (int) (bytes % sizeof(Piece) / sizeof(uint32_t)));
}

/// A window's floats as 16-byte pieces, and a block's threads for them: a thread a piece, whole warps
int pieces(int T, int n_in) { return T * (n_in / 4); }
unsigned threads(int n4, int n_ent) { return (unsigned) std::min(kThreads, (std::max(n4, n_ent) + 31) / 32 * 32); }

void check_window(const char* what, int T, int top_k, int n_in) {
    if (T < 1 || T > kExchangeRows || top_k < 0 || T * top_k > kExchangeEntries || n_in % 4 != 0)
        refuse("%s: %d rows of %d values, %d picks each", what, T, n_in, top_k);
}

}   // namespace

void exchange_post(const float* x, const int32_t* ids, const float* wts, int T, int top_k, int n_in,
                   const ExpertPost& post, uint32_t* count, void* stream) {
    check_window("exchange_post", T, top_k, n_in);
    const int n4 = pieces(T, n_in), n_ent = T * top_k;
    post_kernel<<<1, threads(n4, n_ent), 0, (cudaStream_t) stream>>>(reinterpret_cast<const float4*>(x), ids, wts, n4,
                                                                     n_ent, post, count);
    check_launch("exchange_post");
}

void exchange_take(const ExpertPost& post, int T, int top_k, int n_in, float* x, int32_t* ids, float* wts,
                   uint32_t* count, void* stream) {
    check_window("exchange_take", T, top_k, n_in);
    const int n4 = pieces(T, n_in), n_ent = T * top_k;
    take_kernel<<<1, threads(n4, n_ent), 0, (cudaStream_t) stream>>>(post, n4, n_ent, reinterpret_cast<float4*>(x), ids,
                                                                     wts, count);
    check_launch("exchange_take");
}

void exchange_answer(const float* sum, int T, int n_in, float* rows, uint32_t* done, const uint32_t* count,
                     void* stream) {
    check_window("exchange_answer", T, 1, n_in);
    const int n4 = pieces(T, n_in);
    answer_kernel<<<1, threads(n4, 0), 0, (cudaStream_t) stream>>>(reinterpret_cast<const float4*>(sum), n4,
                                                                   reinterpret_cast<float4*>(rows), done, count);
    check_launch("exchange_answer");
}

void exchange_copy(void* to, const void* from, size_t bytes, void* stream) {
    if (bytes == 0 || bytes % sizeof(uint32_t) != 0) refuse("exchange_copy: %zu bytes", bytes);
    const bool wide = (reinterpret_cast<uintptr_t>(to) | reinterpret_cast<uintptr_t>(from)) % sizeof(uint4) == 0;
    if (wide) copy_pieces<uint4>(to, from, bytes, (cudaStream_t) stream);
    else copy_pieces<uint32_t>(to, from, bytes, (cudaStream_t) stream);
    check_launch("exchange_copy");
}

void exchange_add(float* sum, bool own, int T, int n_in, const ExpertAnswers& answers, const uint32_t* count,
                  void* stream) {
    if (T < 1 || n_in % 4 != 0 || answers.n < 1 || answers.n > kExchangeCards)
        refuse("exchange_add: %d rows of %d values from %d cards", T, n_in, answers.n);
    const int n4 = pieces(T, n_in);
    const unsigned blocks = count != nullptr ? 1 : (unsigned) std::min(kLinkBlocks, (n4 + kThreads - 1) / kThreads);
    add_kernel<<<blocks, threads(n4, 0), 0, (cudaStream_t) stream>>>(reinterpret_cast<float4*>(sum), own, n4, answers,
                                                                     count);
    check_launch("exchange_add");
}

}   // namespace lamina::kernels
