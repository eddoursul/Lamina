// tests/core/hy4_entry_plan_test.cpp - Hy4-flash's plan of a layer's routed entries (src/hy4/entry_plan.hpp): every
// entry once in a group of at most kPlanEntries, a group's rows by expert, and its runs each token's rows in pick order
// with their weights.  A second layer planned into the same vectors comes out as from new ones.
#include "hy4/entry_plan.hpp"

#include <cstdio>
#include <random>

using namespace lamina::hy4;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

constexpr int kTopK = 16, kExperts = 64, kGpus = 2;
constexpr size_t kStride = 100;
const uint8_t blobs[kGpus][kExperts * kStride] = {};

struct Routing {
    std::vector<int32_t> ids;   // [entry]: its expert, of kGpus * kExperts (GPU e / kExperts holds e at e % kExperts)
    std::vector<float> wts;
    std::vector<std::vector<int32_t>> entries;   // [expert]
};

/// T tokens' picks, expert 0 of each GPU taken by half of them: more entries than a group holds
Routing route(int T, uint32_t seed) {
    std::mt19937 rng(seed);
    Routing r;
    r.entries.resize((size_t) (kGpus * kExperts));
    for (int e = 0; e < T * kTopK; ++e) {
        const int gpu = (int) (rng() % kGpus);
        const int x = gpu * kExperts + (rng() % 2 ? 0 : (int) (rng() % kExperts));
        r.ids.push_back(x);
        r.wts.push_back((float) (e + 1));
        r.entries[(size_t) x].push_back(e);
    }
    return r;
}

void plan(EntryPlan& p, const Routing& r) {
    p.begin(kGpus, (int) r.ids.size());
    for (int d = 0; d < kGpus; ++d) {
        std::vector<std::pair<int, const std::vector<int32_t>*>> experts;
        for (int x = 0; x < kExperts; ++x)
            if (const auto& v = r.entries[(size_t) (d * kExperts + x)]; !v.empty()) experts.emplace_back(x, &v);
        p.add_groups((size_t) d, blobs[d], kStride, kTopK, experts);
    }
    p.order(kTopK, r.wts.data());
}

/// The weights stand for the entries (entry e: e + 1), so a run's weight tells which entry the plan sums there
void check_plan(const EntryPlan& p, const Routing& r) {
    std::vector<int> seen(r.ids.size());
    bool experts = true, tokens = true, runs = true, order = true, sizes = true;
    for (int d = 0; d < kGpus; ++d)
        for (const PlanGroup& gr : p.plans[(size_t) d].groups) {
            const int32_t* const P = p.plans[(size_t) d].P.data();
            const int32_t *bounds = P + gr.o_bounds, *start = P + gr.o_rstart;
            const int first = (int) ((size_t) (gr.w - blobs[d]) / kStride);
            sizes = sizes && gr.n_ent <= kPlanEntries && bounds[0] == 0 && bounds[gr.n] == gr.n_ent;
            std::vector<int> expert_of((size_t) gr.n_ent);
            for (int x = 0; x < gr.n; ++x) {
                sizes = sizes && bounds[x + 1] - bounds[x] <= gr.max_rows;
                for (int k = bounds[x]; k < bounds[x + 1]; ++k) expert_of[(size_t) k] = d * kExperts + first + x;
            }
            runs = runs && start[0] == 0 && start[gr.n_runs] == gr.n_ent;
            int last = -1;
            for (int run = 0; run < gr.n_runs; ++run)
                for (int i = start[run]; i < start[run + 1]; ++i) {
                    float w;
                    std::memcpy(&w, P + gr.o_rw + i, 4);
                    const int e = (int) w - 1, row = P[gr.o_rent + i];
                    ++seen[(size_t) e];
                    experts = experts && expert_of[(size_t) row] == r.ids[(size_t) e];
                    tokens = tokens && P[gr.o_tok + row] == e / kTopK && P[gr.o_rtok + run] == e / kTopK;
                    order = order && e > last;
                    last = e;
                }
        }
    bool once = true;
    for (const int n : seen) once = once && n == 1;
    check(once, "every entry is in one group");
    check(experts, "a row belongs to its entry's expert");
    check(tokens, "a row and its run belong to the entry's token");
    check(runs, "the runs cover the group");
    check(order, "a group's runs go in pick order");
    check(sizes, "the bounds cover a group of at most kPlanEntries entries");
}

bool same(const EntryPlan& a, const EntryPlan& b) {
    for (int d = 0; d < kGpus; ++d)
        if (a.plans[(size_t) d].P != b.plans[(size_t) d].P ||
            a.plans[(size_t) d].groups.size() != b.plans[(size_t) d].groups.size())
            return false;
    return true;
}
}   // namespace

int main() {
    EntryPlan p;
    const Routing big = route(2048, 1), small = route(40, 2);
    plan(p, big);
    check_plan(p, big);
    check(p.plans[0].groups.size() > 1, "an expert with more entries than a group holds is split");
    plan(p, small);   // fewer entries than before, in the same vectors
    check_plan(p, small);
    EntryPlan fresh;
    plan(fresh, small);
    check(same(p, fresh), "a layer's plan does not depend on the one before");
    if (failures == 0) std::printf("hy4_entry_plan_test: ok\n");
    return failures ? 1 : 0;
}
