// src/nemochonk/nemochonk_serve.cpp - the NemoChonk engine's command line (run_engine: the parse, the setup, generate
// mode; --serve: lamina/program/split_serve.hpp's protocol and conversation cache); lamina::nemochonk::run and
// check_args (lamina/nemochonk/engine.hpp).
#include "nemochonk_engine.hpp"

#include "lamina/core/peer_link.hpp"
#include "lamina/program/split_serve.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace lamina::nemochonk {

namespace {

constexpr int kPrefillRows = 1024;           // a prompt chunk's rows (--prefill)
constexpr int64_t kCheckpointCells = 8192;   // --serve's checkpoint at each multiple of these cells of a read

struct Args {
    std::string model;
    lamina::program::GenModeArgs gen;
    lamina::program::SplitArgs split;
    int prefill = kPrefillRows;
    bool serve = false, graphs = true;   // (--no-graph: windows launched eagerly)
    lamina::core::CacheOptions copt;
};

int parse_args(int argc, char** argv, Args& o) {
    o.copt.every = kCheckpointCells;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return lamina::program::flag_value(argc, argv, i); };
        if (a == "--native" || a == "--model") o.model = next();
        else if (o.split.parse(a, next) || o.gen.parse(a, next)) {
        } else if (a == "--prefill") {   // (auto: the default)
            const std::string v = next();
            o.prefill = v == "auto" ? kPrefillRows : std::max(0, std::atoi(v.c_str()));
        } else if (a == "--serve") o.serve = true;
        else if (a == "--no-graph") o.graphs = false;
        else if (o.copt.parse(a, [&] { return std::string(next()); }, false)) {
        } else {
            std::fprintf(stderr, "lamina: Mistral 5 Nano's path does not take %s\n", a.c_str());
            return 2;
        }
    }
    if (o.model.empty()) {
        std::fprintf(stderr, "lamina: --native MODEL is required\n");
        return 2;
    }
    return 0;
}

/// Generate mode: --tokens read, --n tokens greedy (--force's ids fed in their place), the full logits
/// (--dump-full-logits) and the run's numbers
int generate(Engine& E, const Args& o) {
    const Model& m = *E.m;
    std::vector<int32_t> prompt, forced;
    int n_gen = o.gen.n_gen;
    if (const std::string e =
            lamina::program::gen_inputs(o.gen.tokens, o.gen.force, m.g.n_vocab, E.ctx - kMaxT, prompt, forced, n_gen);
        !e.empty()) {
        std::fprintf(stderr, "lamina: %s\n", e.c_str());
        return 2;
    }
    FILE* ff = o.gen.dump_full.empty() ? nullptr : std::fopen(o.gen.dump_full.c_str(), "wb");
    const auto t0 = Clock::now();
    E.feed(prompt.data(), (int64_t) prompt.size());
    std::vector<float> lg;
    E.host_logits(0, lg);
    const double pp_ms = lamina::core::ms_since(t0);
    const auto t1 = Clock::now();
    std::vector<int32_t> gen, hist = lamina::program::penalty_history(prompt);
    auto emit = [&](int32_t t, int row) {
        gen.push_back(t);
        if (ff) {
            E.host_logits(row, lg);
            std::fwrite(lg.data(), 4, lg.size(), ff);
        }
        return (int) gen.size() < n_gen;
    };
    auto greedy_pick = [&] {
        int32_t x = -1;
        E.host_picks(1, &x);
        return x;
    };
    if (n_gen > 0)
        lamina::program::answer(E, greedy_pick(), n_gen, E.drafts, lamina::program::sampler_params({}), hist, forced,
                                emit, greedy_pick);
    const double tg_ms = lamina::core::ms_since(t1);
    if (ff) std::fclose(ff);
    lamina::program::print_gen(gen);
    lamina::program::print_gen_times(prompt.size(), pp_ms, gen.size(), tg_ms);
    return 0;
}

int run_engine(int argc, char** argv, bool check_only) {
    Args o;
    if (const int rc = parse_args(argc, argv, o); rc != 0) return rc;
    if (check_only) return 0;
    const Placement where = o.split.placement(o.prefill);
    CK(cudaSetDevice(where.devs[0]));
    // the split's cards' peer copies checked before the model fills their memory (a process of its own)
    if (where.devs.size() > 1) lamina::core::PeerLinks::get().check(where.devs);
    std::string err;
    Model m;
    if (!load(o.model, m, where, err)) {
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
        return 1;
    }
    std::vector<uint64_t> reserve;   // (by stage: the GPUs the plan took, in where's order)
    for (size_t s = 0; s < m.stages.dev.size(); ++s) reserve.push_back(where.reserve[s]);
    Engine E;
    E.init(m, std::min<int64_t>(o.split.max_ctx, m.g.n_ctx), o.prefill, reserve);
    E.use_graphs = o.graphs;
    lamina::core::GpuClocks clocks;
    o.split.add_clocks(clocks, m.stages.dev);
    if (o.serve) {
        lamina::program::SplitServe<Engine> sv(E, o.copt);
        sv.clocks = &clocks;
        sv.clocks_hold = o.split.clocks_hold;
        return sv.run();
    }
    clocks.hold();   // (generate mode: the run is one request)
    if (o.gen.tokens.empty()) {
        std::fprintf(stderr, "lamina: --tokens is required\n");
        return 2;
    }
    return generate(E, o);
}

}   // namespace

}   // namespace lamina::nemochonk

int lamina::nemochonk::run(int argc, char** argv) {
    return lamina::core::run_owned([&] { return run_engine(argc, argv, false); });
}

int lamina::nemochonk::check_args(int argc, char** argv) {
    return lamina::core::check_owned([&] { return run_engine(argc, argv, true); });
}
