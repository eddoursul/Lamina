// The matrix products' planner (src/kernels/cuda/gemm_plan.hpp) on cards described by hand, without a GPU: the two
// fitted cards take their fits as they are, another card its lineage's fit (or both fits' mean) scaled by its own
// facts, and every card's plans keep the planner's rules.
#include "gemm_plan.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>

using namespace lamina::kernels::gemm_plan;

namespace {

int failed = 0;
void check(bool ok, const char* what) {
    std::printf("%s: %s\n", what, ok ? "ok" : "FAIL");
    failed += !ok;
}
bool near(double a, double b) { return std::fabs(a - b) <= 1e-9 * std::fabs(b); }

Device card(const char* name, int cc, int sms, int l2_mib, int clock_mhz, int mem_mhz, int bus_bits, int mma,
            int ffma) {
    Device d;
    std::snprintf(d.name, sizeof d.name, "%s", name);
    d.cc = cc;
    d.sms = sms;
    d.l2 = (int64_t) l2_mib << 20;
    d.clock_khz = (int64_t) clock_mhz * 1000;
    d.mem_khz = (int64_t) mem_mhz * 1000;
    d.bus_bits = bus_bits;
    d.mma = mma;
    d.ffma = ffma;
    return d;
}
Device fitted(int lineage) {
    Device d;
    static_cast<Facts&>(d) = kFits[lineage].facts;
    std::snprintf(d.name, sizeof d.name, "%s", kFits[lineage].card);
    return d;
}
bool same_fit(const Model& m, const Fit& f) {
    return m.r_tc == f.r_tc && m.r_f32 == f.r_f32 && m.floor == f.floor && m.ob == f.ob && m.ob_f32 == f.ob_f32 &&
           m.red == f.red && m.dram == f.dram && m.rows == f.rows && m.rows_min == f.rows_min &&
           m.l2 == (double) f.facts.l2;
}

/// The planner's rules over a grid of shapes on a card: the same plan again, a valid instance, the row kernel for a
/// few outputs a row alone, a split count of whole slabs with the partials within the scratch, X's tiles inner exactly
/// where W fills the L2 or more and X is the smaller.  (A split can pay with every SM's blocks full: it evens out a
/// last round of fewer warps.)
template <typename F, size_t n> bool rules(const Card& c, const F (&list)[n], bool rows) {
    const int ns[] = {1, 4, 8, 16, 48, 257, 320, 640, 1280, 2560, 6144, 10240, 17408};
    const int ks[] = {16, 64, 320, 640, 2304, 2560, 6144, 10240};
    const int ts[] = {1, 7, 16, 33, 64, 128, 256, 512, 1000, 2048, 4096, 16384};
    for (const int N : ns)
        for (const int K : ks)
            for (const int T : ts)
                for (const size_t scratch : {(size_t) 0, (size_t) 1 << 20, (size_t) 32 << 20}) {
                    const double other = rows && N <= 8 ? price_rows(c, T, N, K) : 1e300;
                    const Plan p = choose(c, list, T, N, K, scratch, other);
                    const Plan q = choose(c, list, T, N, K, scratch, other);
                    const size_t part = (size_t) (((int64_t) T * N + 3) / 4 * 4) * 4;
                    const char* broken = nullptr;
                    if (p.cfg != q.cfg || p.splits != q.splits || p.t_inner != q.t_inner) broken = "another plan again";
                    else if (p.cfg < -1 || p.cfg >= (int) n) broken = "no instance";
                    else if (p.cfg < 0 && !(rows && N <= 8)) broken = "the row kernel";
                    else if (p.splits < 1 || (p.splits > 1 && (size_t) p.splits * part > scratch))
                        broken = "the partials past the scratch";
                    else if (p.cfg >= 0 && p.splits > (K + list[p.cfg].bk() - 1) / list[p.cfg].bk())
                        broken = "a split without a slab";
                    else if (p.t_inner != ((double) N * (double) K * list[0].es() >= c.m.l2 && T < N))
                        broken = "the tiles' order";
                    if (broken != nullptr) {
                        std::printf("  %s at T %d, N %d, K %d, scratch %zu: instance %d, %d splits\n", broken, T, N, K,
                                    scratch, p.cfg, p.splits);
                        return false;
                    }
                }
    return true;
}

}   // namespace

int main() {
    // the fitted cards themselves: their fits to the bit
    for (const int lin : {0, 1}) {
        const Model m = model_of(fitted(lin));
        char what[96];
        std::snprintf(what, sizeof what, "the %s takes its fit as it is", kFits[lin].card);
        check(m.lineage == lin && same_fit(m, kFits[lin]), what);
    }
    // a card's facts not known: its lineage card's
    Device bare;
    bare.cc = 86;
    bare.sms = 82;
    check(same_fit(model_of(bare), kFits[0]), "facts not known take the lineage card's");

    check(lineage_of(80) == 0 && lineage_of(86) == 0 && lineage_of(87) == 0 && lineage_of(89) == 0,
          "compute capability 8.x: the RTX 3090's lineage");
    check(lineage_of(120) == 1 && lineage_of(121) == 1, "12.x: the RTX 5070 Ti's");
    check(lineage_of(90) < 0 && lineage_of(100) < 0 && lineage_of(103) < 0 && lineage_of(110) < 0,
          "9.x, 10.x, 11.x: both fits' mean");

    // an A100: the 3090's lineage, its rates a clock, clock, memory and L2 its own
    const Device a100 = card("A100", 80, 108, 40, 1410, 1215, 5120, 1024, 64);
    const Model ma = model_of(a100);
    const Facts& f0 = kFits[0].facts;
    check(ma.lineage == 0 && near(ma.r_tc, kFits[0].r_tc * 1024 * 1410e3 / ((double) f0.mma * f0.clock_khz)),
          "A100: the tensor rate by its multiply-adds a clock and its clock");
    check(near(ma.r_f32, kFits[0].r_f32 * 64 * 1410e3 / ((double) f0.ffma * f0.clock_khz)), "A100: the FP32 rate");
    check(near(ma.dram, kFits[0].dram * a100.mem_rate() / f0.mem_rate()) && ma.dram > 1.6 * kFits[0].dram,
          "A100: the memory by its peak");
    check(near(ma.rows, kFits[0].rows * 108 * 1410e3 / ((double) f0.sms * f0.clock_khz)), "A100: the L2's rate");
    check(ma.l2 == 40.0 * 1048576 && ma.floor == kFits[0].floor, "A100: its own L2, the fit's launch");
    check(near(ma.ob, kFits[0].ob * (double) f0.clock_khz / 1410e3), "A100: a block's fixed part by its clock");

    // an H100: neither lineage, the geometric mean of both fits scaled to it
    const Device h100 = card("H100", 90, 132, 50, 1980, 2619, 5120, 1024, 128);
    const Model mh = model_of(h100), m0 = scaled(kFits[0], h100, -1), m1 = scaled(kFits[1], h100, -1);
    check(mh.lineage < 0 && near(mh.r_tc, std::sqrt(m0.r_tc * m1.r_tc)) && near(mh.floor, std::sqrt(7.2 * 6.1)) &&
              mh.l2 == 50.0 * 1048576,
          "H100: both fits' mean on its facts");
    const Form fh = form_of(kTc[0], mh);
    check(near(fh.rate, std::sqrt(kTc[0].rate[0] * kTc[0].rate[1])), "H100: an instance's rate is both fits' mean");

    // the planner's rules on every card
    const Device cards[] = {fitted(0),
                            fitted(1),
                            a100,
                            h100,
                            card("RTX 4090", 89, 128, 72, 2520, 10501, 384, 256, 128),
                            card("RTX 4060", 89, 24, 24, 2460, 8501, 128, 256, 128),
                            card("RTX 4060 Laptop", 89, 24, 32, 2370, 8001, 128, 256, 128),
                            card("RTX PRO 6000", 120, 188, 128, 2617, 14001, 512, 512, 128),
                            card("DGX Spark", 121, 48, 24, 2418, 4266, 256, 256, 128)};
    for (const Device& d : cards) {
        const Card c = card_of(d);
        char what[128];
        std::snprintf(what, sizeof what, "%s: the tensor-core plans keep the rules", d.name);
        check(rules(c, kTc, true), what);
        std::snprintf(what, sizeof what, "%s: the FP32 plans keep the rules", d.name);
        check(rules(c, kSg, false), what);
    }

    // L2 decides the order alone: the 3090 with a 72 MiB L2 walks W's tiles inner where it walked X's
    Device big = fitted(0);
    big.l2 = 72ll << 20;
    const Plan small_l2 = choose(card_of(fitted(0)), kTc, 512, 6144, 2560, 32 << 20, 1e300);
    const Plan big_l2 = choose(card_of(big), kTc, 512, 6144, 2560, 32 << 20, 1e300);
    check(small_l2.t_inner && !big_l2.t_inner && small_l2.cfg == big_l2.cfg && small_l2.splits == big_l2.splits,
          "a larger L2 keeps a 30 MB W's tiles inner, the instance and splits the same");
    return failed ? 1 : 0;
}
