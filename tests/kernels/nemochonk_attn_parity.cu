// NemoChonk's attention against FP64 on synthetic cells: FP16 and q8_0 rows, rows that attend every cell they see and
// rows whose cells were picked, whole and split over blocks, one m-tile of heads and more.
#include "../../src/nemochonk/nemochonk_fa.cuh"
#include "parity.hpp"

#include <algorithm>
#include <cstring>
#include <random>

namespace {

constexpr int kDim = nck::kHeadDim;
constexpr double kTolerance = 5e-4;   // the queries and the probabilities round to FP16

/// Cells as the kernel reads them, and their values as it sees them
template <bool Q8> struct CellRows {
    std::vector<__half> bits;
    std::vector<double> values;
    CellRows(int cells, std::mt19937& rng) : values((size_t) cells * kDim) {
        std::normal_distribution<float> nd(0.f, 1.f);
        constexpr size_t row = Q8 ? nck::kQ8Row / sizeof(__half) : kDim;
        bits.resize(cells * row);
        for (int c = 0; c < cells; ++c)
            for (int i = 0; i < kDim; ++i) {
                __half* to = bits.data() + c * row;
                double& v = values[(size_t) c * kDim + i];
                if constexpr (Q8) {
                    const int code = (int) (rng() % 255) - 127;
                    __half& scale = to[(kDim + 2 * (i / 32)) / 2];
                    if (i % 32 == 0) scale = __float2half(0.01f + 0.01f * std::fabs(nd(rng)));
                    reinterpret_cast<int8_t*>(to)[i] = (int8_t) code;
                    v = __half2float(__float2half((float) code * __half2float(scale)));
                } else {
                    to[i] = __float2half(nd(rng));
                    v = __half2float(to[i]);
                }
            }
    }
};

template <bool Q8> bool attention(int heads, int rows, int parts, bool picked) {
    constexpr int cells = 300, k = 200;
    constexpr float scale = 1.f / 16;
    std::mt19937 rng(17);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int pos0 = picked ? cells - rows : k - rows - 7;
    std::vector<float> q((size_t) rows * heads * kDim);
    std::generate(q.begin(), q.end(), [&] { return nd(rng); });
    const CellRows<Q8> key(cells, rng), value(cells, rng);
    std::vector<int32_t> sel((size_t) rows * k);
    for (int t = 0; t < rows; ++t) {
        std::vector<int32_t> all(pos0 + t + 1);
        for (size_t i = 0; i < all.size(); ++i) all[i] = (int32_t) i;
        std::shuffle(all.begin(), all.end(), rng);
        all.resize(k);
        std::sort(all.begin(), all.end());
        std::copy(all.begin(), all.end(), sel.begin() + (size_t) t * k);
    }
    std::vector<double> want(q.size());
    for (int t = 0; t < rows; ++t)
        for (int h = 0; h < heads; ++h) {
            const float* qh = q.data() + ((size_t) t * heads + h) * kDim;
            const int n = picked ? k : pos0 + t + 1;
            const auto cell = [&](int i) { return (size_t) (picked ? sel[(size_t) t * k + i] : i) * kDim; };
            std::vector<double> s(n);
            for (int i = 0; i < n; ++i) {
                for (int d = 0; d < kDim; ++d) s[i] += (double) qh[d] * key.values[cell(i) + d];
                s[i] *= scale;
            }
            const double top = *std::max_element(s.begin(), s.end());
            double sum = 0;
            for (double& x : s) sum += x = std::exp(x - top);
            for (int i = 0; i < n; ++i)
                for (int d = 0; d < kDim; ++d)
                    want[((size_t) t * heads + h) * kDim + d] += s[i] / sum * value.values[cell(i) + d];
        }
    DevBuf<float> d_q(q), out(q.size());
    DevBuf<__half> d_k(key.bits), d_v(value.bits);
    DevBuf<int32_t> d_sel(sel), d_pos(std::vector<int32_t>{pos0});
    const size_t n_part = (size_t) rows * parts * heads;
    DevBuf<float> pm(n_part), pl(n_part), pacc(n_part * kDim);
    const int per = nck::blocks(nck::blocks(k, parts), nck::kFaBc) * nck::kFaBc;
    check(cudaFuncSetAttribute(nck::k_attn<Q8>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int) sizeof(nck::FaSmem<Q8>)),
          "k_attn's shared memory");
    nck::k_attn<Q8><<<dim3(parts, rows, nck::blocks(heads, nck::kFaRows)), nck::kFaThreads, sizeof(nck::FaSmem<Q8>)>>>(
        d_q.p, d_k.p, d_v.p, d_sel.p, k, d_pos.p, heads, scale, per, out.p, pm.p, pl.p, pacc.p);
    if (parts > 1) nck::k_attn_combine<<<dim3(heads, rows), kDim>>>(pm.p, pl.p, pacc.p, parts, heads, out.p);
    check(cudaGetLastError(), "k_attn");
    const double e = rel_l1(want, out.get());
    if (e <= kTolerance) return true;
    std::fprintf(stderr, "%s cells, %d heads, %d rows, %d parts, %s: %.2e from FP64\n", Q8 ? "q8_0" : "FP16", heads,
                 rows, parts, picked ? "picked" : "every cell seen", e);
    return false;
}

}   // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    bool ok = true;
    for (int heads : {16, 5, 24})
        for (int rows : {1, 9})
            for (int parts : {1, 4})
                for (bool picked : {false, true})
                    ok = attention<false>(heads, rows, parts, picked) && attention<true>(heads, rows, parts, picked) &&
                         ok;
    return ok ? 0 : 1;
}
