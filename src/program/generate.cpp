// src/program/generate.cpp - the engine (`lamina-engine`): a model's prompt through the batched prompt path and its
// decoding in verify windows of the last token and the draft layer's drafts, the experts in the GPUs' VRAM tiers and
// the CPU pool.  Generate mode reads pretokenized ids (--tokens) and prints the tokens it decodes; --serve keeps
// the model loaded and takes requests on stdin, or on lamina's in-process channels (serve_io.hpp).

#include "device_owners.hpp"
#include "draft_dump.hpp"
#include "drive.hpp"
#include "family_switch.hpp"
#include "flash_engine.hpp"
#include "flash_options.hpp"
#include "kv_grow.hpp"
#include "lamina/artifact/draft_layer.hpp"
#include "lamina/artifact/drafter.hpp"
#include "lamina/artifact/gguf_split.hpp"
#include "lamina/core/adaptive_tier.hpp"
#include "lamina/core/control_vector.hpp"
#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/core/layout.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/mtp.hpp"
#include "lamina/core/native_dense.hpp"
#include "lamina/core/native_head.hpp"
#include "lamina/core/pack_image.hpp"
#include "lamina/core/prompt_cache.hpp"
#include "lamina/core/prompt_marks.hpp"
#include "lamina/core/second_gpu.hpp"
#include "lamina/core/session.hpp"
#include "lamina/core/split_head.hpp"
#include "lamina/core/verify.hpp"
#include "lamina/core/weights.hpp"
#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/hadamard.hpp"
#include "lamina/kernels/cpu/pool.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/mrope.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/ngram.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/qsa_select.hpp"
#include "lamina/kernels/rope_scaling.hpp"
#include "lamina/kernels/s2_expert_grouped.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/platform/cpu_arch.hpp"
#include "lamina/platform/memory.hpp"
#include "lamina/prefill/experts.hpp"
#include "lamina/prefill/prefill.hpp"
#include "lamina/prefill/split.hpp"
#include "lamina/program/engine.hpp"
#include "lamina/program/gpu_cards.hpp"
#include "lamina/program/options.hpp"
#include "lamina/program/prompt_plan.hpp"
#include "lamina/program/sampling.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/spec/suffix_drafter.hpp"
#include "prompt_buffers.hpp"
#include "prompt_path.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using lamina::program::serve_print;   // the --serve protocol's replies (serve_io.hpp)

namespace {

/// --prefill-profile: a stage's GPU ms per section since `before` (null: since the start)
void print_sections(const char* stage, const lamina::prefill::PrefillStats& now,
                    const lamina::prefill::PrefillStats* before) {
    std::fprintf(stderr, "lamina: prefill GPU ms by section%s:", stage);
    for (int i = 0; i < lamina::prefill::kPsCount; ++i)
        std::fprintf(stderr, "%s %s %.1f", i ? ";" : "", lamina::prefill::prefill_section_name(i),
                     now.ms_section[i] - (before != nullptr ? before->ms_section[i] : 0.0));
    std::fprintf(stderr, "\n");
}

using Clock = std::chrono::steady_clock;

using lamina::program::Options;

/// Qwen3.8-Flash-Next's trained context: --serve's --max-context by default.
constexpr int64_t kTrainedContext = 262144;

/// --gpu's cards into the options the engine reads: the first card names the main GPU and gives its settings, the
/// others name the tiers (tier_names, tier_cards).  A --main-gpu after the last --gpu names the main GPU in the first
/// card's place (its settings stay), a --second-gpu after it the tiers in the later cards' place (-1: none), as a later
/// flag takes an earlier one's place.  False (said) for a card's setting its place does not take.
bool apply_cards(Options& o, bool main_after, bool tiers_after) {
    using lamina::program::GpuCard;
    if (o.cards.empty()) return true;
    const GpuCard& m = o.cards[0];
    auto refuse = [&](const GpuCard& c, const char* why) {
        std::fprintf(stderr, "lamina: --gpu %s: %s\n", lamina::program::gpu_card_text(c).c_str(), why);
        return false;
    };
    if (m.name == "auto") {   // the main GPU as by default, every other one a tier
        if (o.cards.size() > 1) return refuse(m, "auto stands for every GPU: name the main GPU first, then auto");
        if (m.has_cache() || m.reserve || m.has_vram_only() || m.prefetch || m.clocks || m.sleep)
            return refuse(m, "auto as the first card takes no settings (name the main GPU to give it some)");
        if (!main_after) o.main_gpu_name = "0";
        if (!tiers_after) {
            o.tier_names = {"auto"};
            o.tier_cards.assign(1, GpuCard{});
            o.tier_cards[0].name = "auto";
        }
        return true;
    }
    if (m.prefetch || m.clocks || m.sleep || m.layers)
        return refuse(
            m, "the main GPU takes cache, reserve and vram-only (prefetch, clocks and sleep are a tier's, layers "
               "Inkling 2 Mini's)");
    if (!main_after) o.main_gpu_name = m.name;
    if (m.cache_auto) o.expert_cache = -1;
    else if (m.cache_slots) o.expert_cache = (int) *m.cache_slots;
    else if (m.cache_bytes) o.expert_cache_bytes = *m.cache_bytes;
    if (m.reserve) o.vram_reserve_mib = (int) (*m.reserve >> 20);
    if (m.vram_only_auto) o.vram_pin_auto = true;
    else if (m.vram_only) o.vram_pin_gib = (double) *m.vram_only / 1073741824.0;
    if (tiers_after) return true;   // --second-gpu's names, their settings the per-tier lists'
    o.tier_names.clear();
    o.tier_cards.clear();
    for (size_t i = 1; i < o.cards.size(); ++i) {
        const GpuCard& c = o.cards[i];
        if (c.cache_slots) return refuse(c, "a tier's cache is a size (22G) or auto, not a number of slots");
        if (c.layers) return refuse(c, "layers=A-B is Inkling 2 Mini's layer split: this model's tiers hold experts");
        if (c.name == "auto" && o.cards.size() > 2)
            return refuse(c, "auto stands for every other GPU: name the tiers, or give auto alone after the main GPU");
        if (c.name == "auto" && c.has_vram_only())
            return refuse(c, "vram-only needs a named card (an auto tier's place is known once its link is probed)");
        o.tier_names.push_back(c.name);
        o.tier_cards.push_back(c);
    }
    return true;
}

/// "A,B,C" as numbers; false on anything else.
bool number_list(const char* s, std::vector<double>& out) {
    out.clear();
    for (;;) {
        char* end = nullptr;
        const double v = std::strtod(s, &end);
        if (end == s) return false;
        out.push_back(v);
        if (*end == '\0') return true;
        if (*end != ',') return false;
        s = end + 1;
    }
}

/// --help: the options most runs set; --help-all: every one, then the deprecated spellings the engine still takes.
void usage(bool all = false) {
    std::fputs("lamina-engine --native MODEL.gguf [options]   (lamina runs it; generate mode also takes --tokens)\n"
               "\n"
               "A switch also takes --no-<name>.\n",
               stderr);
    std::fputs(lamina::program::options_help(all ? 0u : (unsigned) lamina::program::kListCommon, all, 118, 36).c_str(),
               stderr);
}

/// parse_id_list's ids (a request's rule) as the 64-bit list the command line keeps
bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err) {
    std::vector<int32_t> ids;
    const bool ok = lamina::program::parse_id_list(s, ids, err);
    out.assign(ids.begin(), ids.end());
    return ok;
}

/// A serve request that failed on a CUDA fault (an illegal address: the context is lost for the whole process) hands
/// it on at once (#224), the clock locks released first: the server gives the engine up, a standalone engine ends
/// (destructors run on the lost context can hang).  An out-of-memory (a window's graph that did not fit) loses nothing:
/// it is taken off the thread and the engine ends the ordinary way, so the request's ERR reaches the client and the
/// next request starts the engine again (#37).  cudaGetLastError() clears a fault from the thread too: the probe asks
/// each context (cudaMemGetInfo, which does not wait for queued work).
void hand_on_cuda_fault() {
    if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) (void) cudaGetLastError();
    (void) lamina::core::failed_call_code();
}

/// The command line into `o` (argv[0] the program's name): 0, else the exit code with the reason printed (and the
/// usage after it with `usage_on_error`); --help prints the usage and sets `help`.  No CUDA call: lamina checks
/// the options it is given with it (check_args) before anything loads.
int parse_options(int argc, char** argv, Options& o, bool& help, bool usage_on_error = true) {
    struct MissingValue {
        const char* what;
    };
    bool have_tokens = false;
    // the places of the last --gpu, --main-gpu and --second-gpu: a later one takes the earlier one's place
    int last_gpu = 0, last_main = 0, last_tiers = 0;
    // the switches, each also as --no-<name>; a negative one (--no-warmup) as --<name> too (--warmup): the later wins
    struct Switch {
        const char* name;
        bool* field;
        bool negative;   // the field is the --no- form's
    };
    const Switch switches[] = {{"hc-q8", &o.hc_q8, false},
                               {"arena-place", &o.arena_place, false},
                               {"file-cache", &o.no_file_cache, true},
                               {"prefill-borrow", &o.no_prefill_borrow, true},
                               {"prompt-offload", &o.no_prompt_offload, true},
                               {"warmup", &o.no_warmup, true},
                               {"tier-adapt", &o.no_second_gpu_adapt, true},
                               {"second-gpu-adapt", &o.no_second_gpu_adapt, true},
                               {"disable-hit", &o.disable_hit, false},
                               {"deterministic-adapt", &o.deterministic_adapt, false},
                               {"stop-eos", &o.stop_eos, false},
                               {"spec-split", &o.spec_split, false},
                               {"window-profile", &o.window_profile, false},
                               {"prefill-profile", &o.prefill_profile, false},
                               {"serve", &o.serve, false},
                               {"vision", &o.vision, false},
                               {"stats", &o.stats, false}};
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&](const char* what) -> const char* {
                if (i + 1 >= argc) throw MissingValue{what};
                return argv[++i];
            };
            {   // switches outside the chain below: MSVC refuses one this long (C1061)
                const bool no = a.rfind("--no-", 0) == 0;
                const std::string name = a.substr(no ? 5 : 2);
                bool hit = false;
                for (const Switch& s : switches)
                    if (a.rfind("--", 0) == 0 && name == s.name) {
                        *s.field = no == s.negative;
                        hit = true;
                    }
                if (hit) continue;
            }
            if (a == "--gpu") {   // a card: the first runs the model, the others are the tiers
                lamina::program::GpuCard card;
                std::string e;
                if (!lamina::program::parse_gpu_card(next("--gpu"), card, e)) {
                    std::fprintf(stderr, "lamina: --gpu %s\n", e.c_str());
                    return 2;
                }
                if (last_gpu < last_main || last_gpu < last_tiers) o.cards.clear();   // after the older flags: anew
                o.cards.push_back(std::move(card));
                last_gpu = i;
                continue;
            }
            if (a == "--clocks-hold" || a == "--clocks-lead") {   // a time with its unit (the lead: or off)
                const std::string v = next(a.c_str());
                double s = 0.0;
                std::string e;
                if (a == "--clocks-lead" && v == "off") {
                    o.clocks_lead = -1.0;
                } else if (!lamina::program::parse_seconds(v, s, e)) {
                    std::fprintf(stderr, "lamina: %s %s\n", a.c_str(), e.c_str());
                    return 2;
                } else {
                    (a == "--clocks-hold" ? o.clocks_hold : o.clocks_lead) = s;
                }
                continue;
            }
            if (a == "--tier-min") {   // a size with its unit
                uint64_t b = 0;
                std::string e;
                if (!lamina::program::parse_size(next("--tier-min"), b, e)) {
                    std::fprintf(stderr, "lamina: --tier-min %s\n", e.c_str());
                    return 2;
                }
                o.second_gpu_min_mb = (double) b / 1048576.0;
                continue;
            }
            if (a.rfind("--control-vector", 0) == 0 || a.rfind("--cvec-", 0) == 0) {   // core/control_vector.hpp
                std::string e;
                bool ok = true;
                if (a == "--control-vector" || a == "--control-vector-scaled") {
                    ok = lamina::core::parse_control_vectors(next(a.c_str()), a == "--control-vector-scaled",
                                                             o.cvec.files, e);
                } else if (a == "--control-vector-layer-range") {
                    o.cvec.first = std::atoi(next(a.c_str()));
                    o.cvec.last = std::atoi(next(a.c_str()));
                } else if (a == "--cvec-mode") {
                    const std::string m = next(a.c_str());
                    ok = m == "add" || m == "project";
                    o.cvec.project = m == "project";
                    if (!ok) e = "--cvec-mode: add or project, not '" + m + "'";
                } else if (a == "--cvec-dir") {
                    const std::string d = next(a.c_str());
                    char* end = nullptr;
                    const long l = d.rfind("single:", 0) == 0 ? std::strtol(d.c_str() + 7, &end, 10) : -1;
                    ok = d == "per-layer" || (l >= 1 && end != d.c_str() + 7 && *end == '\0');
                    o.cvec.single = d == "per-layer" ? -1 : (int) l;
                    if (!ok) e = "--cvec-dir: per-layer or single:L (L >= 1), not '" + d + "'";
                } else {
                    ok = false;
                    e = "unknown argument: " + a;
                }
                if (!ok) {
                    std::fprintf(stderr, "%s\n", e.c_str());
                    return 2;
                }
                continue;
            }
            {   // the knobs, the texts and the lists below outside the chain as well
                std::string* text = a == "--expert-profile-save" ? &o.expert_profile_save
                                    : a == "--dump-draft-data"   ? &o.dump_draft_data
                                    : a == "--rope-scaling"      ? &o.rope_scaling
                                                                 : nullptr;
                if (text != nullptr) {
                    *text = next(a.c_str());
                    continue;
                }
                if (a == "--prompt-split") {   // a layer, or two
                    const std::string v = next(a.c_str());
                    const size_t comma = v.find(',');
                    o.prompt_split = std::atof(v.c_str());
                    o.prompt_split2 = comma == std::string::npos ? 0.0 : std::atof(v.c_str() + comma + 1);
                    continue;
                }
                double* knob = a == "--prompt-shift"                ? &o.prompt_shift
                               : a == "--prompt-tiers"              ? &o.prompt_tiers
                               : a == "--prompt-split-from"         ? &o.prompt_split_from
                               : a == "--second-gpu-clocks-hold"    ? &o.clocks_hold
                               : a == "--second-gpu-clocks-lead"    ? &o.clocks_lead
                               : a == "--expert-profile-save-every" ? &o.expert_profile_save_min
                               : a == "--rope-scale"                ? &o.rope_scale
                               : a == "--rope-freq-base"            ? &o.rope_freq_base
                               : a == "--rope-freq-scale"           ? &o.rope_freq_scale
                               : a == "--yarn-orig-ctx"             ? &o.yarn_orig_ctx
                               : a == "--yarn-ext-factor"           ? &o.yarn_ext_factor
                               : a == "--yarn-attn-factor"          ? &o.yarn_attn_factor
                               : a == "--yarn-beta-fast"            ? &o.yarn_beta_fast
                               : a == "--yarn-beta-slow"            ? &o.yarn_beta_slow
                                                                    : nullptr;
                if (knob != nullptr) {
                    *knob = std::atof(next(a.c_str()));
                    continue;
                }
                if (a == "--second-gpu" || a == "--tier-gpus") {   // names, as --main-gpu's (a negative number: none)
                    last_tiers = i;
                    o.tier_names.clear();
                    std::stringstream names(next(a.c_str()));
                    for (std::string s; std::getline(names, s, ',');) {
                        s.erase(0, s.find_first_not_of(" \t"));
                        s.erase(s.find_last_not_of(" \t") + 1);
                        if (!s.empty() && s[0] != '-') o.tier_names.push_back(s);
                    }
                    continue;
                }
                if (a == "--second-gpu-clocks") {
                    o.second_gpu_clocks.clear();
                    std::stringstream specs(next(a.c_str()));
                    for (std::string s; std::getline(specs, s, ',');) {
                        s.erase(0, s.find_first_not_of(" \t"));
                        s.erase(s.find_last_not_of(" \t") + 1);
                        o.second_gpu_clocks.push_back(s);
                    }
                    continue;
                }
                std::vector<double>* list = a == "--second-gpu-gib"           ? &o.second_gpu_gib
                                            : a == "--second-gpu-reserve-mib" ? &o.second_gpu_reserve_mib
                                            : a == "--second-gpu-prefetch-mb" ? &o.second_gpu_prefetch_mb
                                            : a == "--second-gpu-sleep-us"    ? &o.second_gpu_sleep_us
                                                                              : nullptr;
                if (list != nullptr) {
                    if (!number_list(next(a.c_str()), *list)) {
                        std::fprintf(stderr, "lamina: %s takes a number or a comma-separated list\n", a.c_str());
                        return 2;
                    }
                    continue;
                }
            }
            if (a == "--help" || a == "-h" || a == "--help-all") {
                usage(a == "--help-all");
                help = true;
                return 0;
            } else if (a == "--tokens") {
                if (have_tokens) {
                    std::fprintf(stderr, "supply one token input only\n");
                    return 2;
                }
                std::string e;
                if (!parse_i64_list(next("--tokens"), o.tokens, e)) {
                    std::fprintf(stderr, "%s\n", e.c_str());
                    return 2;
                }
                have_tokens = true;
            } else if (a == "--tokens-file") {
                if (have_tokens) {
                    std::fprintf(stderr, "supply one token input only\n");
                    return 2;
                }
                std::ifstream input(next("--tokens-file"));
                if (!input) {
                    std::fprintf(stderr, "cannot open token file\n");
                    return 2;
                }
                std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
                if (input.bad()) {
                    std::fprintf(stderr, "cannot read token file\n");
                    return 2;
                }
                std::string error;
                if (text.find('\0') != std::string::npos || !parse_i64_list(text.c_str(), o.tokens, error)) {
                    std::fprintf(stderr, "malformed token file: %s\n", error.c_str());
                    return 2;
                }
                have_tokens = true;
            } else if (a == "--max-new") o.max_new = std::atoll(next("--max-new"));
            else if (a == "--max-context") o.max_context = std::atoll(next("--max-context"));
            else if (a == "--dump-routing") o.dump_routing = next("--dump-routing");
            else if (a == "--ple-gguf") o.ple_gguf = next("--ple-gguf");
            else if (a == "--ple-io") o.ple_io = next("--ple-io");
            else if (a == "--kv") o.kv = next("--kv");
            else if (a == "--expert-math") o.expert_math = next("--expert-math");
            else if (a == "--native") o.native_preset = next("--native");
            else if (a == "--pool-workers") o.pool_workers = std::atoi(next("--pool-workers"));
            else if (a == "--expert-cache") {
                const std::string v = next("--expert-cache");
                o.expert_cache = (v == "auto") ? -1 : std::atoi(v.c_str());
            } else if (a == "--vram-reserve-mib") o.vram_reserve_mib = std::atoi(next("--vram-reserve-mib"));
            else if (a == "--prefill") {   // auto: 16K-token chunks, halved until their buffers fit the lendable slots
                const std::string v = next("--prefill");
                o.prefill_chunk = v == "auto" ? 16384 : std::atoll(v.c_str());
            } else if (a == "--spec") o.spec = std::atoi(next("--spec"));
            else if (a == "--spec-follow") o.spec_follow = next("--spec-follow");
            else if (a == "--temperature") o.temperature = std::atof(next("--temperature"));
            else if (a == "--top-p") o.top_p = std::atof(next("--top-p"));
            else if (a == "--top-k") o.top_k = std::atoi(next("--top-k"));
            else if (a == "--min-p") o.min_p = std::atof(next("--min-p"));
            else if (a == "--seed") o.seed = std::strtoull(next("--seed"), nullptr, 10);
            else if (a == "--drafter" || a == "--mtp" || a == "--dspark" || a == "--dfly") {
                o.mtp_flag = a;
                o.mtp = next(a.c_str());
                if (!lamina::is_drafter_flag(a, o.mtp)) {   // --mtp N: the other paths' earlier draft count
                    std::fprintf(stderr,
                                 "lamina: %s %s is no file: Flash-Next's drafts a window are --spec T (T-1 drafts)\n",
                                 a.c_str(), o.mtp.c_str());
                    return 2;
                }
            } else if (a == "--mtp-window") o.mtp_window = std::atoll(next("--mtp-window"));
            else if (a == "--main-gpu") {
                o.main_gpu_name = next("--main-gpu");
                last_main = i;
            } else if (a == "--second-gpu-min-mb") o.second_gpu_min_mb = std::atof(next("--second-gpu-min-mb"));
            else if (a == "--vram-pin-gib") o.vram_pin_gib = std::atof(next("--vram-pin-gib"));
            else if (a == "--second-gpu-pin-gib") o.second_gpu_pin_gib = std::atof(next("--second-gpu-pin-gib"));
            else if (a == "--kv-grow") {
                o.kv_grow = true;
                o.no_kv_grow = false;
            } else if (a == "--no-kv-grow") {
                o.kv_grow = false;
                o.no_kv_grow = true;
            } else if (a == "--head-split") o.head_split = std::atof(next("--head-split"));
            else if (a == "--pcie-frac") o.pcie_frac = std::atof(next("--pcie-frac"));
            else if (a == "--adapt-every") o.adapt_every = std::atoi(next("--adapt-every"));
            else if (a == "--spec-min-p") o.spec_min_p = std::atof(next("--spec-min-p"));
            else if (a == "--spec-lookup") o.spec_lookup = std::max(0, std::atoi(next("--spec-lookup")));
            else if (a == "--window-hashes") o.window_hashes = next("--window-hashes");
            else if (a == "--window-logits") o.window_logits = next("--window-logits");
            else if (a == "--pcie-mode") o.pcie_mode = next("--pcie-mode");
            else if (o.cache.parse(a, [&] { return std::string(next(a.c_str())); })) {   // the prompt cache's flags
            } else if (a == "--feed-max") o.feed_max = std::max<int64_t>(0, std::atoll(next("--feed-max")));
            else if (a == "--eos-ids") {
                std::string e;
                if (!parse_i64_list(next("--eos-ids"), o.eos_ids, e)) {
                    std::fprintf(stderr, "--eos-ids: %s\n", e.c_str());
                    return 2;
                }
                o.stop_eos = true;
            } else if (a == "--adapt-swaps") o.adapt_swaps = std::atoi(next("--adapt-swaps"));
            else if (a == "--adapt-decay") {
                o.adapt_decay = (float) std::atof(next("--adapt-decay"));
                // at 1 or more the usage counts grow without end and the swap gains turn NaN (upstream PR #591)
                if (!(o.adapt_decay > 0.0f && o.adapt_decay < 1.0f)) {
                    std::fprintf(stderr, "--adapt-decay must be between 0 and 1 (exclusive)\n");
                    return 2;
                }
            } else if (a == "--expert-profile") o.expert_profile = next("--expert-profile");
            else if (a == "--lora" || a == "--lora-scaled" || a == "--lora-init-without-apply") {
                std::fprintf(stderr,
                             "lamina: %s: LoRA adapters run on the engine path of Qwen3.6-35B-A3B and Qwen3.8-27B "
                             "only\n",
                             a.c_str());
                return 2;
            } else {
                // An unknown flag is an ERROR and not a warning: a typo'd `--max-neww` that silently generated 16
                // tokens would look like a working run.
                std::fprintf(stderr, "lamina: unknown argument: %s\n", a.c_str());
                if (usage_on_error) usage();
                return 2;
            }
        }
    } catch (const MissingValue& m) {
        std::fprintf(stderr, "lamina: %s needs a value\n", m.what);
        return 2;
    }
    if (!apply_cards(o, last_main > last_gpu, last_tiers > last_gpu)) return 2;
    if (o.max_context == 0) o.max_context = o.serve ? kTrainedContext : 4096;
    if (!have_tokens && o.serve) {   // requests bring their own tokens
        o.tokens = {248045};
        o.max_new = 1;
        have_tokens = true;
        o.stop_eos = true;
    }
    if (!have_tokens) {
        std::fprintf(stderr, "lamina: --tokens is required (this build has no tokenizer; see the "
                             "header of src/program/generate.cpp)\n");
        if (usage_on_error) usage();
        return 2;
    }

    if (o.ple_io != "direct" && o.ple_io != "mmap" && o.ple_io != "ram") {
        std::fprintf(stderr, "lamina: --ple-io must be direct, mmap or ram\n");
        return 2;
    }
    if (o.kv != "fp16" && o.kv != "int8" && o.kv != "k8v4" && o.kv != "q4_0") {
        std::fprintf(stderr, "lamina: --kv must be fp16, int8, k8v4 or q4_0\n");
        return 2;
    }
    if (o.expert_math != "fast" && o.expert_math != "exact") {
        std::fprintf(stderr, "lamina: --expert-math must be fast or exact\n");
        return 2;
    }
    // the profile serve mode fills the VRAM tiers from when none is named: Qwen3.8-Flash-Next's, built in
    if (o.serve && o.expert_profile.empty()) o.expert_profile = lamina::core::kBuiltinExpertProfile;
    return 0;
}

}   // namespace

int lamina::program::check_args(int argc, char** argv) {
    if (const int rc = family_check(argc, argv); rc != kOwnFile) return rc;
    Options o;
    bool help = false;
    return parse_options(argc, argv, o, help, false);
}

const char* lamina::program::option_default(const char* flag) {
    static const std::vector<std::pair<std::string, std::string>> table = [] {
        const Options o;   // the defaults (--max-context: --serve's)
        auto num = [](double v) {
            char b[32];
            std::snprintf(b, sizeof b, "%g", v);
            return std::string(b);
        };
        auto on = [](bool b) { return std::string(b ? "on" : "off"); };
        return std::vector<std::pair<std::string, std::string>>{
            {"--expert-cache", o.expert_cache < 0 ? "auto" : std::to_string(o.expert_cache)},
            {"--prefill", std::to_string(o.prefill_chunk)},
            {"--spec", std::to_string(o.spec)},
            {"--spec-min-p", num(o.spec_min_p)},
            {"--spec-lookup", std::to_string(o.spec_lookup)},
            {"--adapt-every", std::to_string(o.adapt_every)},
            {"--adapt-swaps", std::to_string(o.adapt_swaps)},
            {"--adapt-decay", num(o.adapt_decay)},
            {"--feed-max", std::to_string(o.feed_max)},
            {"--pcie-frac", num(o.pcie_frac)},
            {"--pcie-mode", o.pcie_mode},
            {"--max-context", std::to_string(kTrainedContext)},
            {"--kv", o.kv},
            {"--head-split", num(o.head_split)},
            {"--prompt-shift", num(o.prompt_shift)},
            {"--prompt-tiers", num(o.prompt_tiers)},
            {"--prompt-cache", std::to_string(o.cache.chain)},
            {"--mtp-window", std::to_string(o.mtp_window)},
            {"--vram-reserve-mib", std::to_string(o.vram_reserve_mib)},
            {"--kv-grow", on(o.kv_grow)},
            {"--hc-q8", on(o.hc_q8)},
            {"--arena-place", on(o.arena_place)},
            {"--no-file-cache", on(o.no_file_cache)},
            {"--deterministic-adapt", on(o.deterministic_adapt)},
            {"--tier-adapt", on(!o.no_second_gpu_adapt)},
        };
    }();
    for (const auto& [f, v] : table)
        if (f == flag) return v.c_str();
    return "";
}

namespace lamina::program {
/// run()'s body: the family switch, then Qwen3.8-Flash-Next's engine
int run_paths(int argc, char** argv);
}   // namespace lamina::program

namespace {
bool g_fault_serving = false;   // the run is a --serve loop: a fault is a FAULT line too
/// A CUDA fault's hand-on, after the clock locks: said on stderr and to the serve loop's reader (lamina gives the
/// engine up: no new engine in its process); a standalone engine ends here, as destructors run on the lost context
/// could wait for ever
void hand_on_fault(const std::string& what) {
    std::fprintf(stderr, "lamina: a CUDA fault (%s): CUDA cannot be used again in this process\n", what.c_str());
    std::fflush(stderr);
    if (g_fault_serving) lamina::program::serve_print("FAULT %s\n", what.c_str());
    if (!lamina::program::serve_io().in_process) {
        std::fflush(nullptr);
        std::_Exit(lamina::core::kCudaFault);
    }
}
}   // namespace

int lamina::program::run(int argc, char** argv) {
    g_fault_serving = false;
    for (int i = 1; i < argc; ++i) g_fault_serving = g_fault_serving || std::strcmp(argv[i], "--serve") == 0;
    lamina::core::set_cuda_fault_hook(&hand_on_fault);
    int rc = 1;
    try {
        rc = run_paths(argc, argv);
    } catch (...) {   // (the caller says what it was; a lost context is reported first)
        (void) lamina::core::failed_call_code();
        throw;
    }
    if (rc != 0) (void) lamina::core::failed_call_code();
    return lamina::core::cuda_faulted() ? lamina::core::kCudaFault : rc;
}

int lamina::program::run_paths(int argc, char** argv) {
    // device ordinals in nvidia-smi's order, not CUDA's fastest-first guess (before the first CUDA call)
    if (std::getenv("CUDA_DEVICE_ORDER") == nullptr) {
#if defined(_WIN32)
        _putenv_s("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
#else
        setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 0);
#endif
    }
    if (const int rc = family_switch(argc, argv); rc != kOwnFile) return rc;   // another family's path
    Options o;
    bool help = false;
    if (const int rc = parse_options(argc, argv, o, help); rc != 0 || help) return rc;
    FlashEngine e(o);
    if (const int rc = e.start(); rc != 0) return rc;
    // what the serve loop and the generate mode read of the start
    auto& rv = e.rv;
    auto& err = e.err;
    auto& xlay = e.xlay;
    auto& native_embed = e.native_embed;
    auto& wt = e.wt;
    auto& mrope = e.mrope;
    auto& mrope_host = e.mrope_host;
    auto& g = e.g;
    auto& ss = e.ss;
    auto& main_cs = e.main_cs;
    auto& ple_table = e.ple_table;
    auto& pin1 = e.pin1;
    auto& arena_src = e.arena_src;
    auto& srcp = e.srcp;
    auto& mtp = e.mtp;
    auto& placement = *e.placement;
    auto& pool = *e.pool;
    auto& n_vocab = e.n_vocab;
    auto& native_head = e.native_head;
    auto& split_head = e.split_head;
    auto& xcache = e.xcache;
    auto& profile = e.profile;
    auto& drive = e.drive;
    auto& routing = e.routing;
    auto& produced = e.produced;
    auto& total_ms = e.total_ms;
    auto& prefill_ms = e.prefill_ms;
    auto& t_start = e.t_start;
    auto& ttft_ms = e.ttft_ms;
    auto& n_prompt = e.n_prompt;
    auto& tok = e.tok;
    auto& host_res = e.host_res;
    auto& d_res = e.d_res;
    auto& thits = e.thits;
    auto& tier = e.tier;
    auto& tiers = e.tiers;
    auto& work_pins = e.work_pins;
    auto& clocks = e.clocks;
    auto& n_tiers = e.n_tiers;
    auto worst_loan = [&](bool off) { return e.worst_loan(off); };
    auto& profile_rank = e.profile_rank;
    auto arena_on_gpu = [&]() { return e.arena_on_gpu(); };
    auto& adapt_err = e.adapt_err;
    auto prompt_inputs = [&]() { return e.prompt_inputs(); };
    auto hook_verifier = [&](lamina::core::Verifier& ver) { return e.hook_verifier(ver); };
    using TierSlot = FlashEngine::TierSlot;

    // ======================================= THE PERSISTENT ENGINE (--serve) =======================================
    //
    // The weights, the expert arena and the VRAM tier load once; then requests arrive on stdin, one per line,
    //
    //     GEN <max_new> <id,id,...>
    //
    // and each generated token is written to stdout as `T <id>` as soon as its verify window is done, followed by
    //
    //     DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length>
    //
    // (`ERR <message>` instead when a request cannot run; `QUIT` ends the process).  Every request starts from an
    // empty sequence (`session_zero`): the prompt goes through the batched prompt path and its last token through
    // the first verify window - the path all three model files share.  Decoding is greedy.
    if (o.serve) {
        if (o.spec < 2 || rv.prefill_chunk <= 0 || thits.d_res == nullptr || host_res.empty()) {
            std::fprintf(stderr,
                         "lamina serve: needs --spec T, --prefill CHUNK, --expert-profile P and --expert-cache\n");
            return 2;
        }
        // without the draft layer (said at its place in the start) the windows hold the last token alone, or prompt
        // lookup's drafts: the same tokens, a window each
        const bool use_mtp = !rv.mtp.empty();
        if (!use_mtp && !o.dump_draft_data.empty()) {
            std::fprintf(stderr, "lamina serve: --dump-draft-data needs the draft layer (--drafter FILE)\n");
            return 2;
        }
        PromptPath pp;
        lamina::prefill::Prefill& prefill = pp.prefill;
        lamina::prefill::ExpertRunner& offload = pp.offload;
        lamina::prefill::PromptSplit& psplit = pp.split;
        PromptBuffers& pbuf = pp.buf;
        DraftDump ddump;   // --dump-draft-data: every prompt position from the batched path, its final rows there
        ddump.dir = o.dump_draft_data;
        if (!ddump.dir.empty()) {
            rv.feed_max = 0;
            rv.prompt_split = 0;
        }
        if (!pp.setup(o, rv, prompt_inputs(), err)) {
            std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
            return 1;
        }
        if (pbuf.lend || pbuf.lend2)
            std::fprintf(stderr,
                         "lamina serve: the prompt path borrows up to %lld cache slots (%.2f GiB), %lld (%.2f GiB) "
                         "on the second GPU\n",
                         (long long) pbuf.loan.slots(), (double) pbuf.loan.bytes() / 1073741824.0,
                         (long long) pbuf.loan2.slots(), (double) pbuf.loan2.bytes() / 1073741824.0);
        else
            std::fprintf(stderr,
                         "lamina serve: the prompt path allocates its own buffers (too few cache slots to borrow)\n");
        mem_mark("the head and the prompt path");
        // ---- the elastic K/V (--kv-grow, kv_grow.hpp).  The slots it takes must stay below every loan the prompt path
        // can take.  Its buffers grow with the experts the cache does NOT hold (the prefetch area holds a layer's
        // streamed experts, Prefill::bytes_for), and every slot given up adds one: so the bound is the loan for the
        // longest chunk with a whole layer streamed, not the loan at start (that one let a later, larger loan reach the
        // given-up slots).
        KvGrow kvg;
        {
            int64_t top = xcache.slots();
            if (pbuf.lend) {
                SlotLoan probe;
                probe.cache = &xcache;
                top = probe.plan(worst_loan(pbuf.offload != nullptr))
                          ? std::min<int64_t>(probe.first, pbuf.loan.first >= 0 ? pbuf.loan.first : top)
                          : 0;   // no room for the worst loan: nothing can be given up
            }
            KvGrow::Home home;
            home.cache = &xcache;
            home.res = &host_res;
            home.d_res = d_res;
            home.profile = &profile;
            home.usage = &drive.d.usage;
            home.src = srcp;
            home.lay = &xlay;
            home.n_expert = g.n_expert;
            home.tier = &tier;
            home.quiesce = [&] {
                drive.join_adapt();
                cudaDeviceSynchronize();
                tier.apply_pending(true);
                for (TierSlot& ts : tiers) ts.adapt.apply_pending(true);
                cudaDeviceSynchronize();
            };
            if (!kvg.init(home, top, (int64_t) pin1.size(), o.max_context, o.vram_reserve_mib)) return 1;
        }
        lamina::core::Verifier ver;
        lamina::core::VerifyHits vh;
        vh.res = host_res.data();
        vh.cache_base = thits.cache_base;
        vh.slot_off = xcache.slot_offsets();
        vh.slots = xcache.slots();
        vh.blob = thits.blob;
        vh.layout = &xlay;
        ver.set_split_head(split_head.get());
        if (!ver.init(wt, native_embed, g, ss, vh, native_head.loaded() ? &native_head : nullptr, o.max_window(),
                      err) ||
            (use_mtp && !mtp.bind(wt, native_embed, &native_head, ver.final_R_all(), err))) {
            std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
            return 1;
        }
        mem_mark("the verifier and the drafter's binding");
        hook_verifier(ver);
        prefill.draft = use_mtp ? &mtp : nullptr;
        drive.d.plan = ver.plan_sink();
        drive.d.host_res = ver.residency();   // the snapshot the windows decide their GPU hits by
        drive.d.pcie_num = std::max(0, std::min(256, (int) (rv.pcie_frac * 256.0 + 0.5)));
        ver.set_pcie_share(drive.d.pcie_num > 0);
        if (rv.adapt_every > 0 && o.adapt_swaps > 0) drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
        // ---- #477 --expert-profile-save: the routing counted since the start (the verify windows' entries, and each
        // prompt's as the tiers take it: kPromptUsage a layer),
        // saved as a profile.  Off: nothing is counted or written.
        std::vector<double> prompt_heat;
        if (!o.expert_profile_save.empty()) {
            if (drive.d.usage.empty())
                std::fprintf(stderr, "lamina serve: --expert-profile-save needs the adaptive tiers (--adapt-every and "
                                     "--adapt-swaps above 0): nothing will be saved\n");
            else {
                drive.d.routed.assign(drive.d.usage.size(), 0);
                prompt_heat.assign(drive.d.usage.size(), 0.0);
            }
        }
        Clock::time_point profile_saved_at = Clock::now();
        bool profile_dirty = false;   // a request ran since the last save
        // the counted routing blended with the profile the engine started from (blend_learned_profile); through <P>.tmp
        auto save_profile = [&](const char* why) {
            if (prompt_heat.empty()) return;
            const auto t0 = Clock::now();
            std::vector<double> heat(prompt_heat.size());
            for (size_t i = 0; i < heat.size(); ++i) heat[i] = (double) drive.d.routed[i] + prompt_heat[i];
            const auto ranked = lamina::core::blend_learned_profile(g.n_layers, g.n_expert, heat, profile);
            std::string e;
            if (lamina::core::write_expert_profile(o.expert_profile_save, g.n_layers, g.n_expert, ranked, e))
                std::fprintf(stderr, "lamina serve: expert profile saved to %s (%s, %.0f ms)\n",
                             o.expert_profile_save.c_str(), why,
                             std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            else std::fprintf(stderr, "lamina serve: the expert profile was not saved: %s\n", e.c_str());
            profile_saved_at = Clock::now();
            profile_dirty = false;
        };
        // ---- the prompt cache (lamina/core/prompt_cache.hpp)
        std::vector<lamina::core::QsaState*> kv_states;
        for (int64_t i = 0; i < g.n_qsa_layers(); ++i) kv_states.push_back(&ss.qsa_states[i]);
        if (use_mtp) kv_states.push_back(&mtp.kv_state());
        lamina::core::PromptCache pcache(g, ss, kv_states, main_cs, o.cache.chain, (uint64_t) o.cache.park_mib << 20,
                                         (size_t) o.cache.park_slots, o.cache.min_tokens);
        // the elastic K/V: a parked conversation's restore (or the live one's park) copies all its cells
        if (kvg.on) pcache.ensure_kv = [&](int64_t cells) { return kvg.ensure(cells + 256); };
        // --ram-reserve-mib: the expert arena is pinned, so the parked conversations are what the RAM gives way to.
        // A 16 GiB park beside a 101 GiB arena on a 125 GiB PC swapped the rest of the system to a halt for hours.
        uint64_t ram_now = 0;
        const bool ram_known = pcache.reserve_ram(o.cache.ram_reserve_mib, &ram_now);
        if (pcache.enabled())
            std::fprintf(
                stderr,
                "lamina serve: prompt cache on: up to %d checkpoints of %.1f MiB per conversation, "
                "%lld MiB for the conversations requests replace%s%s\n",
                o.cache.chain, (double) pcache.ckpt_bytes() / 1048576.0, (long long) o.cache.park_mib,
                o.cache.park_slots > 0 ? (", at most " + std::to_string(o.cache.park_slots) + " of them").c_str() : "",
                ram_known ? (", above a RAM reserve of " + std::to_string(o.cache.ram_reserve_mib) + " MiB (" +
                             std::to_string(ram_now >> 20) + " MiB available now)")
                                .c_str()
                          : "");
        pcache.open_disk(o.cache.spill_dir, o.cache.spill_mib);   // the disk tier below the park
        // the CACHE line (the server's Conversation cache card): at READY, then after each request before its DONE
        auto print_cache = [&] {
            if (!pcache.enabled()) return;
            serve_print("%s\n", pcache.cache_line(1).c_str());
        };
        // stdin is read on its own thread, so a STOP line reaches a request that is still running (the client went
        // away, or pressed Esc): the flag is checked between prompt chunks and between verify windows.  Ctrl+C in the
        // console ends the engine as QUIT does, before any request queued: the running one stops at its next chunk or
        // window, then the exit work runs (the learned profile).  In-process the host handles it.
        const lamina::program::ServeIo& io = lamina::program::serve_io();
        lamina::program::ServeInput in(true);
        // --arena-place: after a request, the arena's swaps for the residency the tiers left, a slice at a time while
        // no request waits (the GPUs' copies from the arena are done first: nothing reads it meanwhile)
        const char* replace_env = std::getenv("LAMINA_ARENA_REPLACE");   // =0: the A/B arm without it
        const bool replace = o.arena_place && srcp == &arena_src && !profile_rank.empty() &&
                             !(replace_env != nullptr && std::atoi(replace_env) == 0);
        size_t replace_left = 0, replace_planned = 0;
        Clock::time_point replace_t0{};
        auto replan = [&] {
            cudaSetDevice(rv.main_gpu);
            cudaDeviceSynchronize();
            for (const int d : rv.tier_gpus) {
                cudaSetDevice(d);
                cudaDeviceSynchronize();
            }
            cudaSetDevice(rv.main_gpu);
            // the CPU's experts the most routed lately first (the tiers' counts), the profile's order between equals
            const size_t n = profile_rank.size();
            std::vector<int32_t> order(n), rank(n);
            for (size_t i = 0; i < n; ++i) order[i] = (int32_t) i;
            const std::vector<float>& u = drive.d.usage;
            std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                const float ua = u.empty() ? 0.0f : u[(size_t) a], ub = u.empty() ? 0.0f : u[(size_t) b];
                return ua != ub ? ua > ub : profile_rank[(size_t) a] < profile_rank[(size_t) b];
            });
            for (size_t k = 0; k < n; ++k) rank[(size_t) order[k]] = (int32_t) k;
            replace_planned = replace_left = arena_src.replan(rank, arena_on_gpu());
            replace_t0 = Clock::now();
        };
        auto next_line = [&](std::string& out) -> bool {
            while (replace_left > 0 && !in.ready()) {
                replace_left = arena_src.replace_some(16);
                if (replace_left == 0)
                    std::fprintf(stderr, "lamina serve: --arena-place: %zu swaps between requests in %.0f ms\n",
                                 replace_planned,
                                 std::chrono::duration<double, std::milli>(Clock::now() - replace_t0).count());
            }
            if (replace_left > 0)
                std::fprintf(stderr, "lamina serve: --arena-place: %zu of %zu swaps made before the request\n",
                             replace_planned - replace_left, replace_planned);
            // the learned profile, while no request waits, once its interval has passed since the last save
            const bool periodic = !prompt_heat.empty() && o.expert_profile_save_min > 0;
            const auto every = std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(o.expert_profile_save_min * 60.0));
            while (periodic && profile_dirty && !in.ready()) {
                if (Clock::now() >= profile_saved_at + every) save_profile("between requests");
                else in.wait_until(profile_saved_at + every);
            }
            return in.next(out);
        };
        // A throw-away part of one chunk through the prompt path before READY: a fresh engine's first prompt loads
        // each kernel it launches on each GPU (CUDA's lazy loading: a first 2K-token part 0.5 s slower than the next
        // on IQ3_S), so the first request does not.  The lent slots come back from the arena as they were (not by the
        // part's routing), the session is as at load, and the tiers and the learned profile do not count its routing.
        if (!o.no_warmup) {
            const Clock::time_point w0 = Clock::now();
            const int64_t wn = std::min<int64_t>(2048, rv.prefill_chunk);
            const std::vector<int64_t> wtok((size_t) wn, 198);   // newlines: any token does
            tier.apply_pending(true);
            for (TierSlot& ts : tiers) ts.adapt.apply_pending(true);
            pbuf.use_helper(true);
            if ((kvg.on && !kvg.ensure(wn + 256)) || !pbuf.take(wn, err) || !prefill.run(wtok.data(), wn, 0, err) ||
                !pbuf.give_back(*srcp, err)) {
                std::fprintf(stderr, "lamina serve: the warm-up: %s\n",
                             err.empty() ? "no VRAM for its cells" : err.c_str());
                return 1;
            }
            prefill.clear_routed();
            lamina::core::session_zero(ss, g, nullptr, main_cs);
            cudaStreamSynchronize((cudaStream_t) main_cs);
            std::fprintf(stderr, "lamina serve: warmed up in %.0f ms (a prompt part of %lld tokens)\n",
                         std::chrono::duration<double, std::milli>(Clock::now() - w0).count(), (long long) wn);
        }
        // PP <done> <total> <ms> <tok/s>: the prompt's progress, one line per chunk (the server's progress and
        // keep-alives); `pp_at` is where the running segment starts, `pp_total` 0 outside a prompt
        int64_t pp_from = 0, pp_at = 0, pp_total = 0;
        Clock::time_point pp_t0 = Clock::now();
        auto pp_line = [&](int64_t done) {
            if (pp_total <= 0) return;
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
            serve_print("PP %lld %lld %.0f %.1f\n", (long long) (done - pp_from), (long long) pp_total, ms,
                        ms > 0 ? 1000.0 * (double) (done - pp_from) / ms : 0.0);
        };
        // LAMINA_TRACE=1: one stderr line per step of a request (the log shows where a request stops)
        const bool trace = std::getenv("LAMINA_TRACE") != nullptr;
        const Clock::time_point trace_t0 = Clock::now();
        auto tr = [&](const char* what, long long a = -1, long long b = -1) {
            if (!trace) return;
            std::fprintf(stderr, "lamina trace: %s %lld %lld (%.1f ms)\n", what, a, b,
                         std::chrono::duration<double, std::milli>(Clock::now() - trace_t0).count());
            std::fflush(stderr);
        };
        // --second-gpu-clocks: held from the batched part's last chunk on (a chunk takes seconds, a lock half of one);
        // `hold_from` is where that chunk starts, `pp_chunks` the chunks begun since `pp_at`.  With
        // --second-gpu-clocks-lead they are asked for that long before the part's end instead: the time since the
        // part's first layer over the share of its layer-tokens queued tells how far the end is, on the path that
        // ends the part (the main GPU's, or with --prompt-split the last stage's, on its thread).  And until
        // --second-gpu-clocks-hold after a request.
        int64_t hold_from = 0, pp_chunk = 1, pp_chunks = 0;
        std::atomic<bool> lead_on{false};
        bool lead_split = false;
        int64_t lead_from = 0, lead_seg = 0, lead_total = 1;
        Clock::time_point lead_t0{};
        const auto lead_tick = [&](double all) {   // `all`: the share of the part read
            if (!lead_on.load(std::memory_order_relaxed)) return;
            const Clock::time_point now = Clock::now();
            if (lead_t0 == Clock::time_point{}) lead_t0 = now;
            if (all < 0.02 || std::chrono::duration<double>(now - lead_t0).count() * (1.0 - all) / all > o.clocks_lead)
                return;
            lead_on.store(false);
            clocks.hold();
            tr("clocks asked for, at this 1/1000 of the part", (long long) (1000.0 * all));
        };
        prefill.on_progress = [&](double done) {
            if (!lead_split) lead_tick(((double) (pp_at - lead_from) + done * (double) lead_seg) / (double) lead_total);
        };
        psplit.on_progress = [&](int64_t p0, int64_t T, double done) {
            if (lead_split) lead_tick(((double) (p0 - lead_from) + done * (double) T) / (double) lead_total);
        };
        prefill.should_stop = [&] {
            pp_line(pp_at + prefill.processed());
            if (pp_at + pp_chunks++ * pp_chunk >= hold_from) clocks.hold();
            return in.stop.load();
        };
        {
            // every verify window's graph and the draft layer's, captured now rather than by the first request that
            // needs each: the VRAM line below counts their instantiates and the kernels they load
            const Clock::time_point c0 = Clock::now();
            if (!ver.capture_all(err) || (use_mtp && !mtp.capture_all(err))) {
                std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "lamina serve: the windows' graphs captured in %.0f ms\n",
                         std::chrono::duration<double, std::milli>(Clock::now() - c0).count());
        }
        {
            // what is left once everything is allocated: under WDDM a GPU filled to the brim does not fail, it pages -
            // and a page-in while the verify graph spins on a host flag stalls the request for good
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            std::string others;
            for (int t = 0; t < n_tiers; ++t) {
                size_t free_t = 0;
                cudaSetDevice(rv.tier_gpus[(size_t) t]);
                cudaMemGetInfo(&free_t, &total_b);
                others += ", " + std::to_string(free_t >> 20) + " MiB on the " + kTierName[t] + " GPU";
            }
            cudaSetDevice(rv.main_gpu);
            std::fprintf(stderr, "lamina serve: %lld MiB of VRAM free with everything loaded%s%s\n",
                         (long long) (free_b >> 20), others.c_str(),
                         free_b < ((size_t) 128 << 20)
                             ? " - LOW: requests may stall; lower --max-context or raise --vram-reserve-mib"
                             : "");
        }
        // the penalty-history buffer: one row per window row (`penalty_rows`), allocated once for the widest window
        constexpr size_t kHistSlots = (size_t) lamina::program::kPenaltyWindow * (size_t) lamina::kernels::kVerifyMaxT;
        DeviceBuffer hist_buf;
        std::vector<int32_t> hist_stage(kHistSlots, -1);
        if (!hist_buf.alloc(kHistSlots * sizeof(int32_t))) {
            std::fprintf(stderr, "lamina serve: the penalty-history allocation failed\n");
            return 1;
        }
        int32_t* const d_hist = (int32_t*) hist_buf.get();
        {
            // what the server's Monitor tab shows; the experts in VRAM are every GPU's, as its VRAM figures
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            int64_t vram_slots = xcache.slots(), vram_bytes = xcache.bytes();
            for (int t = 0; t < n_tiers; ++t) {
                vram_slots += tiers[(size_t) t].gpu.cache().slots();
                vram_bytes += tiers[(size_t) t].gpu.cache().bytes();
            }
            serve_print("INFO context=%lld kv=%s kv_resident=0 expert_slots=%lld expert_cache_mib=%lld spec=%d "
                        "mtp_max=%d lookup=%d vram_free_mib=%lld arena_mib=%lld pool_workers=%d pcie_frac=%.2f "
                        "spec_min_p=%.2f second_gpu=%d tail_role_token=%lld engine=" LAMINA_VERSION " fork=lamina\n",
                        (long long) o.max_context, o.kv.c_str(), (long long) vram_slots, (long long) (vram_bytes >> 20),
                        o.spec, o.spec, o.spec_lookup, (long long) (free_b >> 20), (long long) (xlay.total >> 20),
                        pool.workers(), rv.pcie_frac, o.spec_min_p, rv.second_gpu, (long long) o.cache.tail_role);
        }
        print_cache();
        // --ple-io ram: READY only once the table is in RAM.  While it loads, its 28.8 GB of reads compete with the
        // requests and the rows still come from the SSD: a first chat right after READY decoded at ~21 tok/s instead
        // of ~95 and a 32K prompt read 13% slower.  LAMINA_PLE_RAM_NOWAIT=1: before.
        if (ple_table.is_open() && ple_table.mode() == lamina::kernels::PleIo::Ram && !ple_table.ram_ready() &&
            !std::getenv("LAMINA_PLE_RAM_NOWAIT")) {
            const auto w0 = std::chrono::steady_clock::now();
            ple_table.wait_ram_load();
            std::fprintf(stderr, "lamina serve: waited %.1f s for the PLE table before READY (%s)\n",
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count(),
                         ple_table.ram_ready() ? "in RAM" : "its rows stay on the SSD");
        }
        serve_print("READY %lld stop\n", (long long) o.max_context);   // "stop": this engine honours STOP
        std::string line;
        int64_t rounds = 0;
        const int S = o.spec, W = o.max_window();   // the draft layer's windows; with prompt lookup's
        // prompt lookup: the text so far, kept across requests (a conversation's next request shares its prefix)
        lamina::spec::SuffixDrafter lookup(o.spec_lookup, 32, o.spec_lookup > 0 ? (size_t) o.max_context + 16 : 16);
        std::vector<int32_t> ids32, ldrafts((size_t) W, 0);
        // The previous request's prompt and its pictures: where a new one leaves it, it gets a checkpoint
        // (prompt_plan.hpp's `fork`).
        std::vector<int64_t> prev_prompt;
        std::vector<lamina::core::ImgKey> prev_imgs;
        // The vision path (--vision): GENI <max_new> <embeddings file> <id,id,...> carries images.  The file is one
        // or more of the image encoder's records (int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats) in prompt
        // order, or a list of such files (read_vision_records); each image's rows go to its run of <|image_pad|> tokens
        // (a video's group: of <|video_pad|> tokens), whose M-RoPE positions are mtmd's: t = p, h = p + y, w = p + x,
        // and the text after the image continues at p + max(nx, ny) (the pads: prompt_plan.hpp's kImagePad, kVideoPad).
        bool mrope_identity = true;
        std::vector<float> img_rows;
        std::vector<const float*> row_ptr;
        std::vector<lamina::core::ImgKey> req_imgs;
        bool poisoned = false;   // the last request ended on non-finite logits: the next one reads its prompt anew
        // The expert tiers' counters over a request, as a TIERS line before its DONE (whose positional fields are
        // upstream's protocol): the moves of every GPU's adaptive tier, the GPU tiers' work and prefetch (the first
        // tier's fields are named second_*, the next ones' third_* and fourth_*; second_cpu_layers counts the layers
        // the CPU took all the tiers' shares of).
        struct TierCounters {
            int64_t main_swaps, main_fills, main_dropped, cpu_layers;
            struct Gpu {
                int64_t entries, experts, layers, swaps, fills, dropped, prefetched, prefetch_used;
                int64_t rounds, rounds_asleep, sleeps;   // a card's sleep=
                double us_awake, us_asleep;              // its measure, summed over the rounds awake and asleep
            } gpu[lamina::core::kMaxGpuTiers];
        };
        const auto tier_counters = [&]() {
            TierCounters c{tier.swaps, tier.fills, tier.dropped, drive.d.tier_skipped, {}};
            for (int t = 0; t < n_tiers; ++t) {
                const lamina::core::SecondGpu& gp = tiers[(size_t) t].gpu;
                const lamina::core::AdaptiveTier& ad = tiers[(size_t) t].adapt;
                const Drive::TierPower& pw = drive.power[t];
                c.gpu[t] = {gp.entries_done, gp.experts,         gp.layers,        ad.swaps,  ad.fills,
                            ad.dropped,      gp.prefetch_copied, gp.prefetch_used, pw.rounds, pw.rounds_asleep,
                            pw.sleeps,       pw.us_awake,        pw.us_asleep};
            }
            return c;
        };
        TierCounters req_tiers{};
        // The server's image encoder, which runs in this process, holds no VRAM of its own between pictures where the
        // server has it borrow (its "vision" section's "lend"): for a new picture it asks for a GPU's last cache
        // slots, as a prompt's buffers take them, loads its weights there, encodes and gives them back, all between
        // two requests.  LEND <device> <bytes> -> LENT <address> <bytes> <slots> <experts out> or ERR; UNLEND ->
        // UNLENT, the slots' experts copied in again from the arena.
        SlotLoan enc_loan;
        const auto enc_unlend = [&](std::string& why) {
            if (enc_loan.cache == nullptr) return true;
            const bool ok = enc_loan.give_back(*srcp, g.n_expert, why);
            enc_loan = SlotLoan{};
            return ok;
        };
        while (next_line(line)) {
            if (line == "QUIT") break;
            if (line.rfind("LEND ", 0) == 0) {
                long long dev = -1;
                unsigned long long bytes = 0;
                std::string why;
                if (std::sscanf(line.c_str() + 5, "%lld %llu", &dev, &bytes) != 2 || bytes == 0) {
                    why = "expected LEND <device> <bytes>";
                } else if (!io.in_process) {
                    why = "a loan is memory of the engine's own process";
                } else if (enc_loan.cache != nullptr) {
                    why = "a loan is out already";
                } else if (srcp == nullptr) {
                    why = "the experts have no arena to come back from";
                } else {
                    SlotLoan l;
                    if (dev == rv.main_gpu && d_res != nullptr && !host_res.empty()) {
                        l.cache = &xcache;
                        l.res = &host_res;
                        l.d_res = d_res;
                        l.keep = (int64_t) pin1.size();
                    }
                    for (int t = 0; t < n_tiers && l.cache == nullptr; ++t)
                        if (tiers[(size_t) t].gpu.device() == dev && !tiers[(size_t) t].res.empty()) {
                            l.cache = &tiers[(size_t) t].gpu.cache();
                            l.res = &tiers[(size_t) t].res;
                            l.keep = (int64_t) work_pins[(size_t) t].size();
                        }
                    l.device = (int) dev;
                    l.main_device = rv.main_gpu;
                    if (l.cache == nullptr) {
                        why = "the engine has no expert cache on GPU " + std::to_string(dev);
                    } else {
                        tier.apply_pending(true);   // no copy may still land in a lent slot
                        for (TierSlot& ts : tiers) ts.adapt.apply_pending(true);
                        if (!l.plan((bytes + 255) & ~255ull)) {
                            why = "GPU " + std::to_string(dev) + "'s expert cache cannot spare " +
                                  std::to_string(bytes >> 20) + " MiB";
                        } else if (kvg.reaches(l)) {
                            // (the slots below the prompt path's worst loan are the elastic K/V's to take)
                            why = "the main GPU's cache lends " +
                                  std::to_string(((uint64_t) xcache.bytes() - l.offset(kvg.top)) >> 20) +
                                  " MiB above the slots the K/V may take, less than the " +
                                  std::to_string(bytes >> 20) + " asked for";
                        } else {
                            l.lend();
                            enc_loan = l;
                        }
                    }
                }
                if (why.empty())
                    serve_print("LENT %llu %llu %lld %zu\n", (unsigned long long) (uintptr_t) enc_loan.base(),
                                (unsigned long long) enc_loan.bytes(), (long long) enc_loan.slots(),
                                enc_loan.lent.size());
                else serve_print("ERR no loan: %s\n", why.c_str());
                continue;
            }
            if (line == "UNLEND") {
                std::string why;
                if (enc_unlend(why)) serve_print("UNLENT\n");
                else serve_print("ERR refilling a lent slot failed: %s\n", why.c_str());
                continue;
            }
            if (enc_loan.cache != nullptr) {   // a request while a loan is out: the slots come back first
                std::string why;
                std::fprintf(stderr,
                             "lamina serve: a request came while the image encoder's loan was out: taken back\n");
                if (!enc_unlend(why)) {
                    serve_print("ERR refilling a lent slot failed: %s\n", why.c_str());
                    return 1;
                }
            }
            in.stop.store(false);   // a STOP that arrived between requests is stale
            err.clear();            // and so is a stopped request's "cancelled"
            const bool geni = line.rfind("GENI ", 0) == 0;
            if (!geni && line.rfind("GEN ", 0) != 0) {
                serve_print("ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> <file> <id,id,...>\n");
                continue;
            }
            // optional keys between max_new and the ids: the sampler's (temperature=F, top_p=F, top_k=N, min_p=F,
            // penalty_last_n=N, penalty_repeat=F, penalty_freq=F, penalty_present=F, seed=N), img_keys (each
            // picture's key from the server, its normalized bytes' hash, in prompt order: the conversation cache then
            // matches a picture by key and grid, not by its embedding floats), and this path's spec_min_p=F (this
            // request's draft floor) and score=ID:ID:... (an `LP` line with those ids' log-probabilities after the
            // prompt, before the first `T`); unknown keys are skipped.  Absent keys: greedy, no penalties.
            lamina::program::GenRequest gq;
            double req_spec_min_p = o.spec_min_p;
            std::vector<int32_t> req_score;   // score=ID:ID:...: see the first window
            std::string bad = lamina::program::parse_gen(
                line.c_str() + (geni ? 5 : 4), geni, gq, [&](const std::string& key, const char* v) {
                    if (key == "spec_min_p") {
                        req_spec_min_p = std::clamp((double) std::strtof(v, nullptr), 0.0, 1.0);
                    } else if (key == "score") {
                        for (const char* q = v; *q != '\0';) {
                            char* qe = nullptr;
                            const long id = std::strtol(q, &qe, 10);
                            if (qe == q) break;
                            req_score.push_back((int32_t) id);
                            q = (*qe == ':') ? qe + 1 : qe;
                        }
                    }
                });
            // the room: before a cell's position is written (the image path's table holds max_context + 64 of them)
            if (bad.empty()) bad = lamina::program::gen_fits(gq, n_vocab, o.max_context - 8);
            if (!bad.empty()) {
                serve_print("ERR %s\n", bad.c_str());
                continue;
            }
            const long long max_new = gq.max_new;
            const lamina::program::Sampling& req_smp = gq.smp;   // the sampler's keys
            const std::vector<uint64_t>& req_img_keys = gq.img_keys;
            const std::string& emb_path = gq.emb;
            const std::vector<int64_t> ids(gq.ids.begin(), gq.ids.end());
            const int64_t n = (int64_t) ids.size();
            req_imgs.clear();
            if (geni && !o.vision) {
                serve_print("ERR this engine was started without --vision\n");
                continue;
            }
            if (geni || !mrope_identity) {
                // positions for every cell this request can reach; the identity again for a text request
                std::string ve;
                row_ptr.assign((size_t) n, nullptr);
                const int64_t cells = (int64_t) mrope_host.size() / 3;
                auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
                    mrope_host[(size_t) c * 3] = (int32_t) t;
                    mrope_host[(size_t) c * 3 + 1] = (int32_t) h;
                    mrope_host[(size_t) c * 3 + 2] = (int32_t) w;
                };
                if (!geni) {
                    for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
                } else {
                    lamina::program::ImageCells ic;
                    ve = lamina::program::picture_cells(emb_path, ids, {(int32_t) kImagePad, (int32_t) kVideoPad},
                                                        g.n_embd, req_img_keys, ic);
                    if (ve.empty()) {
                        img_rows = std::move(ic.rows);
                        for (const auto& pic : ic.pictures) req_imgs.push_back({pic.cell, pic.key});
                        for (int64_t c = 0; c < n; ++c) {
                            put(c, ic.mrope[(size_t) c * 3], ic.mrope[(size_t) c * 3 + 1],
                                ic.mrope[(size_t) c * 3 + 2]);
                            if (ic.cell_row[(size_t) c] >= 0)
                                row_ptr[(size_t) c] =
                                    img_rows.data() + (size_t) ic.cell_row[(size_t) c] * (size_t) g.n_embd;
                        }
                        for (int64_t c = n; c < cells; ++c)
                            put(c, ic.next + (c - n), ic.next + (c - n), ic.next + (c - n));
                    }
                }
                tr("positions built", (long long) img_rows.size());
                cudaDeviceSynchronize();
                tr("device idle");
                if (ve.empty() && !mrope.upload(mrope_host)) ve = "the image position upload failed";
                if (!ve.empty()) {
                    // leave the table as the identity so the next text request is untouched
                    for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
                    mrope.upload(mrope_host);
                    mrope_identity = true;
                    serve_print("ERR %s\n", ve.c_str());
                    continue;
                }
                mrope_identity = !geni;
            }
            prefill.embd_rows = geni ? row_ptr.data() : nullptr;
            // the elastic K/V: room for this prompt (KvGrow::fit)
            if (const char* no = kvg.fit(n, pcache.live_cells())) {
                serve_print("ERR %s\n", no);
                return 1;
            }
            const lamina::kernels::SamplerParams req_sp = lamina::program::sampler_params(req_smp);
            ver.set_sampling(req_sp);
            mtp.set_sampling(req_sp);                   // a sampled request's drafts are kept by their chance to pass
            const int hist_n = req_sp.penalty_last_n;   // (kPenaltyWindow at most)
            ver.set_history(hist_n > 0 ? d_hist : nullptr, hist_n);
            req_tiers = tier_counters();
            const Clock::time_point r0 = Clock::now();
            auto report = [&](const std::string& e) {   // a failed request: the engine exits after it
                std::fprintf(stderr, "lamina serve: %s\n", e.c_str());
                hand_on_cuda_fault();   // (a fault's FAULT first: lamina's read of the request ends at an ERR)
                serve_print("ERR %s\n", e.c_str());
            };
            // ---- the prompt cache: continue from the longest prefix it holds (or start from an empty sequence).
            // GENI requests are cacheable too, but only after the parser has supplied embedding/grid identities.
            const bool track = pcache.enabled();
            if (poisoned) {
                pcache.clear();
                poisoned = false;
            }
            const int64_t reuse = pcache.begin(ids, req_imgs);
            tr("request", n, reuse);
            if (!ddump.dir.empty()) {
                if (!ddump.open(err)) {
                    report(err);
                    return 1;
                }
                const int64_t HCN = g.hc * g.n_embd;
                prefill.on_final = [&ddump, &ids, HCN](const float* R, int64_t T, int64_t p0, void* s) {
                    cudaStreamSynchronize((cudaStream_t) s);
                    ddump.put_rows(R, T, HCN);
                    for (int64_t t = 0; t < T; ++t)
                        ddump.put_meta((int32_t) (p0 + t), (int32_t) ids[(size_t) (p0 + t)], -1, nullptr, 0);
                };
            }
            mtp.set_prompt_len(n);
            std::vector<int32_t> drafts((size_t) W, 0), window((size_t) W), outv((size_t) W);
            std::vector<float> dprob((size_t) W, 0.0f);
            int kept = 0;   // the drafts the last round kept: the next window's
            // ---- the rest of the prompt, [reuse, n - 1): its batched part, the checkpoints on the way
            // (prompt_plan.hpp)
            PromptPlan plan = plan_prompt(
                ids, req_imgs, prev_prompt, prev_imgs, reuse,
                {track, o.cache.tail_role, rv.feed_max, rv.prefill_chunk, lamina::prefill::Prefill::kMarkGrid});
            prev_prompt.assign(ids.begin(), ids.end());
            prev_imgs = req_imgs;
            const int64_t q = plan.q, media_end = plan.media_end, optional = plan.optional;
            int64_t batched_end = plan.batched_end;   // (a run cut short below moves it)
            std::vector<int64_t>& wanted = plan.wanted;
            if (batched_end > reuse) {
                tr("prompt tiers", batched_end - reuse);
                tier.apply_pending(true);   // no copy may still land in a lent slot
                for (TierSlot& ts : tiers) ts.adapt.apply_pending(true);
                tr("prompt tiers landed");
                // --prompt-split: a prompt of more than one chunk, when the stages' caches can lend the split's bytes.
                // The checkpoints every --prompt-cache-every cells fall at the chunks' ends.
                // --prompt-split-from: a part of one chunk in two, where it is long enough for the stages to pay.
                const int64_t part = batched_end - reuse;
                if (!pp.take_for(part, batched_end, err)) {
                    report(err);
                    return 1;
                }
                const bool halves = pp.halves, split_on = pp.split_on();
                const int64_t chunk = pp.chunk;
                if (pp.split_try && !split_on) tr("prompt split: the stages' caches cannot lend its bytes");
                // (a part in two halves keeps its one checkpoint, at its end)
                const int64_t step =
                    halves && split_on ? part : std::max<int64_t>(1, o.cache.every / rv.prefill_chunk) * chunk;
                pp_chunk = chunk;
                tr("prompt slots lent", chunk);
                // (a later tier that computes its experts in the prompt, or runs a stage of it, works from its first
                // chunk on; a part in two halves is held from its start, as in one chunk)
                const bool tier_in_prompt = pbuf.helping || (split_on && pbuf.mid);
                hold_from = tier_in_prompt || halves ? reuse : batched_end - chunk;
                lead_on.store(false);
                if (tier_in_prompt) {
                    clocks.sleep(rv.tier_gpus[1], false);   // (a tier that sleeps wakes for a prompt it computes in)
                } else if (o.clocks_lead >= 0) {
                    hold_from = INT64_MAX;
                    lead_split = split_on;
                    lead_from = reuse;
                    lead_total = part;
                    lead_t0 = Clock::time_point{};
                    lead_on.store(true);
                }
                // a return on an error below lets the second stage end first: its worker writes checkpoints into
                // pcache's buffers, which go before psplit (finish after a finish does nothing)
                struct SplitEnd {
                    lamina::prefill::PromptSplit* s = nullptr;
                    ~SplitEnd() {
                        std::string e;
                        if (s != nullptr) s->finish(e);
                    }
                } split_end;
                if (split_on) {
                    if (!psplit.begin(pbuf.split_regions, chunk, reuse, batched_end, track, err)) {
                        report(err);
                        return 1;
                    }
                    split_end.s = &psplit;
                    pcache.split_from = psplit.at();
                    pcache.split_save = [&psplit](int64_t pos, void* host) { psplit.checkpoint(pos, host); };
                }
                prefill.clear_routed();
                // --prefill-profile: this part's sections (the stats count from the start)
                prefill.profile = o.prefill_profile;
                if (pbuf.split != nullptr) psplit.set_profile(o.prefill_profile);
                const lamina::prefill::PrefillStats prof0 = prefill.stats();
                std::vector<lamina::prefill::PrefillStats> prof0_st;
                for (int st = 0; o.prefill_profile && split_on && st < psplit.stages(); ++st)
                    prof0_st.push_back(psplit.stats(st));
                if (pbuf.lend && kvg.reaches(pbuf.loan) && kvg.lo < kvg.top) {
                    report("the prompt path's loan reached the slots the elastic K/V took (a bug: --no-kv-grow)");
                    return 1;
                }
                tr("prompt start", reuse, batched_end);
                pp_from = reuse;
                pp_total = n - 1 - reuse;
                pp_t0 = r0;
                for (int64_t a0 = reuse; a0 < batched_end;) {
                    int64_t b0 = track ? std::min(batched_end, a0 + step) : batched_end;
                    // the run fills the checkpoint at its end as it goes (Prefill::set_checkpoint), and the `wanted`
                    // ones inside it (Prefill::set_marks; a split prompt's stages theirs), each into a pinned buffer of
                    // its own: the run ends at one that gets none, or at the first if the marks' device buffers are
                    // not there (its checkpoint then the run's end); the `optional` one is left out there instead
                    void* const ck = track ? pcache.prepare() : nullptr;
                    std::vector<std::pair<int64_t, void*>> marks;
                    bool cut = false;
                    for (auto c = wanted.begin(); c != wanted.end();) {
                        if (*c <= a0 || *c >= b0) {
                            ++c;
                            continue;
                        }
                        void* const h = pcache.prepare_more();
                        if (h == nullptr && *c == optional) {
                            c = wanted.erase(c);
                            continue;
                        }
                        if (h == nullptr) {
                            b0 = *c;
                            cut = true;
                            break;
                        }
                        marks.emplace_back(*c, h);
                        ++c;
                    }
                    if ((split_on && !psplit.set_marks(marks)) || !prefill.set_marks(marks)) {
                        wanted.erase(std::remove(wanted.begin(), wanted.end(), optional), wanted.end());
                        for (const auto& mk : marks)   // (set_marks fails with marks alone; they ascend)
                            if (mk.first != optional) {
                                b0 = mk.first;
                                cut = true;
                                break;
                            }
                        marks.clear();   // (their buffers go back at the next prepare())
                        prefill.set_marks({});
                        if (split_on) psplit.set_marks({});
                    }
                    // a short piece after such a cut goes through verify windows, as a short last chunk
                    if (cut && b0 >= media_end && batched_end - b0 <= rv.feed_max) batched_end = b0;
                    prefill.set_checkpoint(b0, ck);
                    tr("prompt run begins", a0, b0);   // (its checkpoints' buffers ready)
                    pp_at = a0;
                    pp_chunks = 0;
                    lead_seg = b0 - a0;
                    if (!prefill.run(ids.data() + a0, b0 - a0, a0, err)) {
                        prefill.checkpoint_wait();   // (its copies land before the buffers go back)
                        // an error while a STOP is set is still an error: the states may have gone past the chunks
                        if (!prefill.stopped()) {
                            report(err);
                            return 1;
                        }
                        // STOP: the session holds the chunks read before it
                        if (track && prefill.processed() > 0) pcache.set(a0, ids.data() + a0, prefill.processed());
                        break;
                    }
                    tr("prompt run", a0, b0);
                    const bool filled = prefill.checkpoint_wait();
                    if (track) {
                        int64_t at = a0;
                        for (const auto& [pos, host] : marks) {
                            pcache.set(at, ids.data() + at, pos - at);
                            if (filled) pcache.checkpoint(pos, host);
                            tr("prompt checkpoint inside the run", pos);
                            at = pos;
                        }
                        pcache.set(at, ids.data() + at, b0 - at);
                        pcache.checkpoint(b0, filled ? ck : nullptr);
                        tr("prompt checkpoint", b0);
                    }
                    if (split_on) psplit.ran(b0);
                    a0 = b0;
                }
                if (split_on) {   // the second stage's last chunk, and its layers' state back in the session
                    pcache.split_from = 0;
                    pcache.split_save = nullptr;
                    if (!psplit.finish(err)) {
                        report(err);
                        return 1;
                    }
                    tr("prompt split done");
                }
                // the tiers' moves (deterministic modes: refilled before the windows, as they were)
                if (!pp.give_back(err)) {
                    report("refilling a lent slot failed: " + err);
                    return 1;
                }
                add_prompt_usage(drive.d.usage, prefill.routed(), g.n_expert);
                add_prompt_usage(prompt_heat, prefill.routed(), g.n_expert);   // (empty: no learned profile)
                tr("prompt done (slots refilled)");
                if (o.prefill_profile) {
                    std::fprintf(stderr,
                                 "lamina serve: a batched part of %lld tokens at %lld, %.1f ms; its PLE rows "
                                 "waited for %.1f ms\n",
                                 (long long) (batched_end - reuse), (long long) reuse,
                                 prefill.stats().ms_total - prof0.ms_total, prefill.stats().ms_ple - prof0.ms_ple);
                    print_sections("", prefill.stats(), &prof0);
                    for (size_t st = 0; st < prof0_st.size(); ++st)
                        print_sections(st == 0 ? " (the second stage)" : " (the third stage)", psplit.stats((int) st),
                                       &prof0_st[st]);
                    std::fflush(stderr);
                }
                if (trace) {   // the runners' totals since the start (a request's: the difference from the line before)
                    const lamina::prefill::PrefillStats& ps = prefill.stats();
                    std::fprintf(stderr,
                                 "lamina trace: prompt experts so far: %lld chunks in %.0f ms; main GPU streamed %lld, "
                                 "resident %lld, %.1f ms queuing",
                                 (long long) ps.chunks, ps.ms_total, (long long) ps.experts_streamed,
                                 (long long) ps.experts_resident, ps.ms_experts_host);
                    if (pbuf.offload != nullptr)
                        std::fprintf(stderr,
                                     "; second GPU streamed %lld (%lld ahead), resident %lld, %.1f ms queuing, %.1f "
                                     "ms GPU",
                                     (long long) offload.experts_streamed, (long long) offload.experts_prefetched,
                                     (long long) offload.experts_resident, offload.ms_host, offload.ms_gpu);
                    if (pbuf.help)
                        std::fprintf(stderr, "; %s GPU resident %lld, %.1f ms queuing, %.1f ms GPU", kTierName[1],
                                     (long long) pbuf.helper.experts_resident, pbuf.helper.ms_host, pbuf.helper.ms_gpu);
                    for (int st = 0; pbuf.split != nullptr && st < psplit.stages(); ++st) {
                        const lamina::prefill::PrefillStats& p2 = psplit.stats(st);
                        std::fprintf(stderr,
                                     "; stage %d %lld chunks in %.0f ms, streamed %lld (%lld ahead), resident %lld, "
                                     "%.1f ms queuing",
                                     st + 2, (long long) p2.chunks, p2.ms_total, (long long) p2.experts_streamed,
                                     (long long) p2.experts_prefetched, (long long) p2.experts_resident,
                                     p2.ms_experts_host);
                        if (pbuf.mid && st == 0)
                            std::fprintf(stderr,
                                         ", its share on the second GPU streamed %lld (%lld ahead), resident %lld, "
                                         "%.1f ms queuing, %.1f ms GPU",
                                         (long long) pbuf.offload_mid.experts_streamed,
                                         (long long) pbuf.offload_mid.experts_prefetched,
                                         (long long) pbuf.offload_mid.experts_resident, pbuf.offload_mid.ms_host,
                                         pbuf.offload_mid.ms_gpu);
                    }
                    std::fprintf(stderr, "\n");
                    std::fflush(stderr);
                }
            }
            // A window whose logits held a NaN or an infinity (upstream #879): nothing of it is used, the request
            // ends with the finish "nonfinite", and the next one starts from an empty sequence.
            int64_t poison_at = -1;
            // prompt tokens through verify windows as wide as the verifier's: each window is committed whole, and the
            // draft layer catches up on the same cells (its drafts are not used, so its chain stops at the first)
            auto feed = [&](int64_t from, int64_t to) -> bool {
                mtp.set_max_drafts(1);
                for (int64_t j = from; j < to;) {
                    const int T = (int) std::min<int64_t>(W, to - j);
                    for (int i = 0; i < T; ++i) window[(size_t) i] = (int32_t) ids[(size_t) (j + i)];
                    drive.d.layers = 0;
                    drive.d.experts = 0;
                    drive.d.failed = false;
                    drive.adapt_next = drive.flush_next = false;
                    drive_window(&drive, T, true);
                    if (!ver.run(T, window.data(), j, &drive_pool_multi, &drive, outv.data(), err) || drive.d.failed) {
                        if (drive.d.failed && drive.d.fail) err = drive.d.fail;
                        return false;
                    }
                    if (const int r = ver.nonfinite(T); r >= 0) {
                        poison_at = j + r;
                        return true;
                    }
                    if (!ver.commit(T, err, false)) return false;   // beside the draft
                    for (int i = 0; i < T; ++i) outv[(size_t) i] = (int32_t) ids[(size_t) (j + i + 1)];
                    if ((use_mtp && !mtp.draft(T, outv.data(), j, T - 1, drafts.data(), err, dprob.data(),
                                               (float) o.spec_min_p)) ||
                        !ver.wait_commit(err))
                        return false;
                    if (track) pcache.set(j, ids.data() + j, T);
                    j += T;
                }
                return true;
            };
            int64_t merge_from = n - 1;   // the first decode window's first position: [merge_from, n) are prompt tokens
            clocks.hold();
            if (!in.stop.load()) {
                struct NoHeadSampling {   // every token is committed and the picks are discarded
                    lamina::core::Verifier& v;
                    explicit NoHeadSampling(lamina::core::Verifier& x) : v(x) { v.set_head_sampling(false); }
                    ~NoHeadSampling() { v.set_head_sampling(true); }
                } no_head_sampling(ver);
                if (pp_total == 0) {
                    pp_from = reuse;
                    pp_total = n - 1 - reuse;
                    pp_t0 = r0;
                }
                auto feed_to = [&](int64_t from, int64_t to) -> bool {   // with the `wanted` checkpoints on the way
                    for (int64_t c : wanted)
                        if (track && c > from && c < to) {
                            if (!feed(from, c)) return false;
                            if (poison_at >= 0) return true;
                            pcache.checkpoint(c);
                            from = c;
                        }
                    return feed(from, to);
                };
                // the turn's checkpoint, and the last feed window as the first decode window where it has room
                const MergePoint mp =
                    merge_point(n, q, batched_end, wanted, track, W, max_new > 0 && req_score.empty() && !ddump.on());
                const int64_t split = mp.split;
                merge_from = mp.merge_from;
                if (!feed_to(batched_end, split)) {
                    report(err);
                    return 1;
                }
                if (split > batched_end) pp_line(split);
                if (track && split == q && poison_at < 0) pcache.checkpoint(q);
                if (poison_at < 0 && !feed_to(split, merge_from)) {
                    report(err);
                    return 1;
                }
                if (merge_from > split) pp_line(merge_from);
                if (track && poison_at < 0) pcache.checkpoint(merge_from);
            }
            pp_total = 0;
            const double prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
            // the verify windows: the first holds the prompt's tokens from merge_from on (its last alone when the last
            // feed window was full, or none ran)
            int64_t p = merge_from;
            int32_t x = (int32_t) ids[(size_t) merge_from];
            bool first_window = true;
            int64_t produced_n = 0;
            const char* finish = poison_at >= 0 ? "nonfinite" : "length";
            const Clock::time_point d0 = Clock::now();
            int64_t draft_offered = 0, draft_accepted = 0;
            // the expert-cache hits of the decode: rows either GPU computes from its VRAM cache, of all routed rows
            const int64_t hits0 = drive.d.cache_hits + drive.d.tier_entries, look0 = hits0 + drive.d.cache_refused;
            std::vector<int32_t> consumed;   // what the state has read, for the penalties
            if (hist_n > 0)
                for (int64_t i = 0; i < merge_from; ++i) consumed.push_back((int32_t) ids[(size_t) i]);
            int lk = 0;   // the next window's drafts from the lookup (0: the draft layer's)
            if (o.spec_lookup > 0) {
                ids32.resize((size_t) n);
                for (int64_t i = 0; i < n; ++i) ids32[(size_t) i] = (int32_t) ids[(size_t) i];
                lookup.assign(ids32.data(), ids32.size());
            }
            mtp.on_draft = [&](int j, int32_t tok, bool keeps) {   // the drafts the next window will verify
                if (lk == 0 && keeps) ver.ple_ahead(j + 1, tok);
            };
            ver.set_logits_wanted(!req_score.empty() || ddump.on());   // score=: a split head's first row whole
            std::vector<float> dd_logits(ddump.on() ? (size_t) W * (size_t) n_vocab : 0);
            while (poison_at < 0 && produced_n < max_new) {
                if (in.stop.load()) {
                    finish = "cancel";
                    break;
                }   // the client went away
                int T = 1 + kept;
                if (lk > 0) T = 1 + lk;
                if (first_window) T = (int) (n - merge_from);   // the prompt's last tokens (1: its last alone)
                const std::vector<int32_t>& dr = lk > 0 ? ldrafts : drafts;
                // Never verify past what this request emits: the committed cells then hold exactly the tokens the
                // client saw, so its next turn continues from them.  So the window stops at the output limit and
                // at a drafted end-of-turn token.
                if (!first_window) {
                    T = (int) std::min<int64_t>(T, max_new - produced_n);
                    for (int i = 1; i < T; ++i)
                        if (std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) dr[(size_t) i - 1]) !=
                            o.eos_ids.end()) {
                            T = i + 1;
                            break;
                        }
                }
                if (p + T > o.max_context) break;
                // the elastic K/V: the window's cells and the drafter's beyond them
                if (kvg.on && p + T + 64 > kvg.cells && !kvg.ensure(p + T + 64)) {
                    drive.join_adapt();
                    report("the K/V cannot grow: no VRAM is left");
                    return 1;
                }
                window[0] = x;
                for (int i = 1; i < T; ++i)
                    window[(size_t) i] = first_window ? (int32_t) ids[(size_t) (merge_from + i)] : dr[(size_t) i - 1];
                if (hist_n > 0) {
                    // row t counts what plain decode would have: the state's tokens, then window[0..t]
                    lamina::kernels::penalty_rows(consumed.data(), (int64_t) consumed.size(), window.data(), T, hist_n,
                                                  hist_stage.data());
                    cudaMemcpy(d_hist, hist_stage.data(), (size_t) T * (size_t) hist_n * sizeof(int32_t),
                               cudaMemcpyHostToDevice);
                }
                drive.d.layers = 0;
                drive.d.experts = 0;
                drive.d.failed = false;
                drive.pos = p;
                drive_window(&drive, T);
                tr("window", p, T);
                drive.adapt_next = !drive.d.usage.empty() && ((rounds + 1) % rv.adapt_every) == 0;
                drive.flush_next = !drive.d.usage.empty() && ((rounds + 2) % rv.adapt_every) == 0;
                if (!ver.run(T, window.data(), p, &drive_pool_multi, &drive, outv.data(), err) || drive.d.failed) {
                    drive.join_adapt();
                    report(drive.d.failed && drive.d.fail ? drive.d.fail : err);
                    return 1;
                }
                if (const int r = ver.nonfinite(T); r >= 0) {
                    drive.join_adapt();
                    poison_at = p + r;
                    finish = "nonfinite";
                    break;
                }
                // score=: the first window's row is the distribution right after the prompt; the candidates'
                // log-probabilities go out as one `LP id:logprob ...` line before the first `T` (an `LP` alone when
                // the row cannot be read: the request fails, the engine goes on)
                if (first_window && !req_score.empty()) {
                    std::vector<float> lp(req_score.size());
                    serve_print("LP");
                    if (ver.candidate_logprobs(req_score.data(), (int) req_score.size(), lp.data(), err))
                        for (size_t i = 0; i < req_score.size(); ++i)
                            serve_print(" %d:%.6g", (int) req_score[i], lp[i]);
                    else std::fprintf(stderr, "lamina serve: score=: %s\n", err.c_str());
                    serve_print("\n");
                    ver.set_logits_wanted(false);
                }
                const bool fw = first_window;
                int a = fw ? T - 1 : 0;   // the first window's prompt tokens are all committed
                while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
                if (!ver.commit(a + 1, err, false)) {   // beside the draft
                    drive.join_adapt();
                    report(err);
                    return 1;
                }
                if (track) pcache.set(p, window.data(), a + 1);   // the committed cells p .. p + a
                if (hist_n > 0) consumed.insert(consumed.end(), window.begin(), window.begin() + a + 1);
                if (!fw) {
                    draft_offered += T - 1;
                    draft_accepted += a;
                }
                ver.ple_ahead(0, outv[(size_t) a]);
                first_window = false;
                bool eos = false;
                for (int i = fw ? a : 0; i <= a && produced_n < max_new && !eos; ++i) {
                    serve_print("T %d\n", (int) outv[(size_t) i]);
                    if (o.spec_lookup > 0) lookup.append(outv[(size_t) i]);
                    ++produced_n;
                    eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) outv[(size_t) i]) != o.eos_ids.end();
                }
                ++rounds;
                // the next window's drafts: the lookup's when they are more than the draft layer's chain allows (the
                // chain stops at its first draft then)
                lk = 0;
                if (o.spec_lookup > 0 && !eos && produced_n < max_new) {
                    lk = lookup.propose(W - 1, ldrafts.data());
                    if (lk < S) lk = 0;
                    for (int j = 0; j < lk; ++j) ver.ple_ahead(j + 1, ldrafts[(size_t) j]);
                }
                mtp.set_max_drafts(lk > 0 ? 1 : S - 1);
                if (fw)   // the draft layer catches up on the prompt tokens: each position's next token is the prompt's
                    for (int i = 0; i < T - 1; ++i) outv[(size_t) i] = (int32_t) ids[(size_t) (merge_from + i + 1)];
                const bool drafted = (eos || produced_n >= max_new || !use_mtp ||   // (no layer: kept stays 0)
                                      mtp.draft(T, outv.data(), p, a, drafts.data(), err, dprob.data(),
                                                (float) req_spec_min_p, nullptr, &kept)) &&
                                     ver.wait_commit(err);
                if (!drive.join_adapt()) {
                    report("an adaptive refill failed");
                    return 1;
                }
                if (!drafted) {
                    report(err);
                    return 1;
                }
                if (ddump.on()) {   // the window's committed positions: rows, logits, and the drafts made after them
                    if (!ver.copy_logits(a + 1, dd_logits.data(), err)) {
                        report(err);
                        return 1;
                    }
                    ddump.put_rows(ver.final_R_all(), a + 1, g.hc * g.n_embd);
                    for (int i = 0; i <= a; ++i)
                        ddump.put_meta((int32_t) (p + i), window[(size_t) i], outv[(size_t) i],
                                       dd_logits.data() + (size_t) i * (size_t) n_vocab, n_vocab);
                    const bool none = eos || produced_n >= max_new;
                    const float* ch = mtp.chances();
                    const int32_t d3[3] = {none ? -1 : drafts[0], none || W < 3 ? -1 : drafts[1],
                                           none || W < 4 ? -1 : drafts[2]};
                    const float p3[3] = {none ? 0.0f : dprob[0], none || W < 3 ? 0.0f : dprob[1],
                                         none || W < 4 ? 0.0f : dprob[2]};
                    const float c3[3] = {none ? 0.0f : ch[0], none || W < 3 ? 0.0f : ch[1],
                                         none || W < 4 ? 0.0f : ch[2]};
                    ddump.put_round((int32_t) p, T, a, d3, p3, c3, none ? 0 : kept);
                }
                if (eos) {
                    finish = "stop";
                    break;
                }
                x = outv[(size_t) a];
                p += a + 1;
            }
            // max_new reached where the client stopped too: "cancel", as finish_of has it on the other paths (a
            // stop is looked at a window's start)
            if (std::strcmp(finish, "length") == 0 && in.stop.load()) finish = "cancel";
            mtp.on_draft = nullptr;
            ver.set_logits_wanted(false);
            if (ddump.on()) {
                prefill.on_final = nullptr;
                ddump.close();
                if (ddump.overflow > 0)
                    std::fprintf(stderr, "lamina serve: --dump-draft-data: %lld values past FP16's range so far\n",
                                 (long long) ddump.overflow);
            }
            if (poison_at >= 0) {
                std::fprintf(stderr,
                             "lamina serve: non-finite logits at position %lld: the request ends, and the next "
                             "one reads its prompt from the start\n",
                             (long long) poison_at);
                poisoned = true;
            }
            const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
            const int64_t hits1 = drive.d.cache_hits + drive.d.tier_entries, look1 = hits1 + drive.d.cache_refused;
            const TierCounters t1 = tier_counters(), &t0 = req_tiers;
            std::string per_tier;
            for (int t = 0; t < std::max(n_tiers, 1); ++t) {   // the first tier's fields even without one
                const TierCounters::Gpu &a = t0.gpu[t], &b = t1.gpu[t];
                const std::string nm = kTierName[t];
                auto field = [&](const char* key, int64_t v) {
                    per_tier += " " + nm + "_" + key + "=" + std::to_string(v);
                };
                field("entries", b.entries - a.entries);
                field("experts", b.experts - a.experts);
                field("layers", b.layers - a.layers);
                if (t == 0) per_tier += " second_cpu_layers=" + std::to_string(t1.cpu_layers - t0.cpu_layers);
                field("swaps", b.swaps - a.swaps);
                field("fills", b.fills - a.fills);
                field("dropped", b.dropped - a.dropped);
                field("empty_slots", tiers[(size_t) t].adapt.free_slots());
                field("prefetched", b.prefetched - a.prefetched);
                field("prefetch_used", b.prefetch_used - a.prefetch_used);
                if (drive.power[t].sleep_us > 0) {   // a card's sleep=: the rounds it slept through
                    field("rounds", b.rounds - a.rounds);
                    field("asleep_rounds", b.rounds_asleep - a.rounds_asleep);
                    field("sleeps", b.sleeps - a.sleeps);
                    // the measure its threshold is held against, the pool's us a layer without the tier: predicted
                    // over the request's rounds awake, measured over its rounds asleep (no rounds: no field)
                    const int64_t asleep = b.rounds_asleep - a.rounds_asleep, awake = b.rounds - a.rounds - asleep;
                    if (awake > 0) field("awake_us", std::llround((b.us_awake - a.us_awake) / (double) awake));
                    if (asleep > 0) field("asleep_us", std::llround((b.us_asleep - a.us_asleep) / (double) asleep));
                }
            }
            serve_print("TIERS main_swaps=%lld main_fills=%lld main_dropped=%lld%s deterministic_adapt=%d\n",
                        (long long) (t1.main_swaps - t0.main_swaps), (long long) (t1.main_fills - t0.main_fills),
                        (long long) (t1.main_dropped - t0.main_dropped), per_tier.c_str(),
                        o.deterministic_adapt ? 1 : 0);
            pcache.shed();
            print_cache();
            // DONE <generated> <prompt> <prompt ms> <decode ms> <finish> <drafts accepted> <drafts offered> <reused>
            // <expert-cache hits> <lookups>
            serve_print("DONE %lld %lld %.1f %.1f %s %lld %lld %lld %lld %lld\n", (long long) produced_n, (long long) n,
                        prompt_ms, decode_ms, finish, (long long) draft_accepted, (long long) draft_offered,
                        (long long) reuse, (long long) (hits1 - hits0), (long long) (look1 - look0));
            clocks.release_after(o.clocks_hold);
            lamina::program::print_request_line((size_t) n, (size_t) reuse, prompt_ms, (long long) produced_n,
                                                decode_ms, finish, "");
            if (pcache.enabled()) std::fprintf(stderr, "lamina serve: prompt cache: %s\n", pcache.summary().c_str());
            pcache.spare();   // (the next run's checkpoint buffers, pinned, after the answer)
            check_stack_limit(rv.main_gpu, rv.main_gpu);
            for (const int d : rv.tier_gpus) check_stack_limit(d, rv.main_gpu);
            if (replace) replan();
            profile_dirty = true;
        }
        if (profile_dirty) save_profile("exit");   // QUIT, Ctrl+C, or the server closed stdin
        return 0;
    }

    // ---- the prompt's conditioning positions [0, n_prompt - 1) in batched chunks.  The verify windows then start
    // at the last prompt position (0: a one-token prompt), whose prediction is the first generated token.
    int64_t pos_start = 0;
    PromptPath pp;
    lamina::prefill::Prefill& prefill = pp.prefill;
    lamina::prefill::ExpertRunner& offload = pp.offload;
    lamina::prefill::PromptSplit& psplit = pp.split;
    PromptBuffers& pbuf = pp.buf;
    double prefill_batched_ms = 0;
    if (rv.prefill_chunk > 0 && n_prompt > 1) {
        const int64_t n_batched = n_prompt - 1;
        if (!pp.setup(o, rv, prompt_inputs(), err) || !pp.take_for(n_batched, n_batched, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        const int64_t chunk = pp.chunk;
        if (pbuf.lend || pbuf.lend2)
            std::fprintf(stderr,
                         "lamina: prompt path borrows %lld cache slots (%.2f GiB), %lld (%.2f GiB) on the "
                         "second GPU\n",
                         (long long) pbuf.loan.slots(), (double) pbuf.loan.bytes() / 1073741824.0,
                         (long long) pbuf.loan2.slots(), (double) pbuf.loan2.bytes() / 1073741824.0);
        else std::fprintf(stderr, "lamina: prompt path allocates its own buffers (no cache slots to borrow)\n");
        if (!rv.mtp.empty()) {
            if (!mtp.bind(wt, native_embed, &native_head, nullptr, err)) {
                std::fprintf(stderr, "lamina: %s\n", err.c_str());
                return 1;
            }
            prefill.draft = &mtp;   // cell i pairs R_i with the token at i + 1 (every such token is in the prompt)
        }
        prefill.profile = o.prefill_profile;
        const bool split_on = !pbuf.split_regions.empty();
        if (pbuf.split != nullptr) psplit.set_profile(o.prefill_profile);
        const Clock::time_point tp0 = Clock::now();
        // LAMINA_PREFILL_CUT=n (tests): the prompt in two runs split at position n, as a follow-up turn continues a
        // cached prefix (the split's second stage copies that prefix's state in)
        const char* cut_env = std::getenv("LAMINA_PREFILL_CUT");
        const int64_t cut =
            cut_env != nullptr ? std::min<int64_t>(std::max<int64_t>(std::atoll(cut_env), 0), n_batched) : 0;
        int64_t run_at = 0, run_chunks = 0;   // --second-gpu-clocks: held from the prompt's last chunk on
        prefill.should_stop = [&] {
            if (pbuf.helping || (split_on && pbuf.mid) || run_at + run_chunks++ * chunk >= n_batched - chunk)
                clocks.hold();
            return false;
        };
        for (int64_t a = 0; a < n_batched;) {
            const int64_t b = a < cut ? cut : n_batched;
            run_at = a;
            run_chunks = 0;
            if ((split_on && !psplit.begin(pbuf.split_regions, chunk, a, n_batched, false, err)) ||
                !prefill.run(o.tokens.data() + a, b - a, a, err) || (split_on && !psplit.finish(err))) {
                std::fprintf(stderr, "lamina: %s\n", err.c_str());
                return 1;
            }
            a = b;
        }
        prefill.should_stop = nullptr;
        // refill the lent slots from the arena and give them back to the decode tiers
        const size_t n_lent[3] = {pbuf.loan.lent.size(), pbuf.loan2.lent.size(), pbuf.loan3.lent.size()};
        const Clock::time_point tr = Clock::now();
        const bool through_tiers = pp.through_tiers();
        if (!pp.give_back(err)) {
            std::fprintf(stderr, "lamina: refilling a lent slot failed: %s\n", err.c_str());
            return 1;
        }
        if (n_lent[0] + n_lent[1] + n_lent[2] > 0) {
            char third[48] = "";   // (the tier after the first: PromptBuffers::loan3)
            if (n_tiers >= 2) std::snprintf(third, sizeof third, ", %zu on the %s", n_lent[2], kTierName[1]);
            std::fprintf(stderr, "lamina: lent slots %s (%zu, %zu on the second GPU%s) in %.1f ms\n",
                         through_tiers ? "given back to the tiers" : "refilled", n_lent[0], n_lent[1], third,
                         std::chrono::duration<double, std::milli>(Clock::now() - tr).count());
        }
        prefill_batched_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        prefill_ms += prefill_batched_ms;
        pos_start = n_batched;
        tok = o.tokens[(size_t) pos_start];
        // the PLE window of the token path: the two tokens before `pos_start`
        ss.ple_prev[0] = pos_start >= 2 ? (int32_t) o.tokens[(size_t) (pos_start - 2)] : -1;
        ss.ple_prev[1] = pos_start >= 1 ? (int32_t) o.tokens[(size_t) (pos_start - 1)] : -1;
        const lamina::prefill::PrefillStats& ps = prefill.stats();
        std::fprintf(stderr,
                     "lamina: prefill %lld tokens in %lld chunks, %.1f ms (%.1f tok/s); experts "
                     "streamed %lld (%lld ahead), host %.1f ms, resident %lld; PLE %.1f ms\n",
                     (long long) ps.tokens, (long long) ps.chunks, ps.ms_total,
                     ps.ms_total > 0 ? 1000.0 * (double) ps.tokens / ps.ms_total : 0.0, (long long) ps.experts_streamed,
                     (long long) ps.experts_prefetched, ps.ms_experts_host, (long long) ps.experts_resident, ps.ms_ple);
        if (pbuf.offload != nullptr)
            std::fprintf(stderr,
                         "lamina: prefill on the second GPU: experts streamed %lld (%lld ahead), "
                         "resident %lld; %.1f ms queuing, %.1f ms GPU\n",
                         (long long) offload.experts_streamed, (long long) offload.experts_prefetched,
                         (long long) offload.experts_resident, offload.ms_host, offload.ms_gpu);
        if (pbuf.helping)
            std::fprintf(stderr, "lamina: prefill on the %s GPU: resident %lld; %.1f ms queuing, %.1f ms GPU\n",
                         kTierName[1], (long long) pbuf.helper.experts_resident, pbuf.helper.ms_host,
                         pbuf.helper.ms_gpu);
        if (split_on) {
            const lamina::prefill::PrefillStats& s2 = psplit.stats();
            std::fprintf(stderr,
                         "lamina: prefill split at layer %lld: the second stage %.1f ms (its experts "
                         "streamed %lld (%lld ahead), resident %lld, host %.1f ms), the first waited %.1f ms to "
                         "hand a chunk on, the end %.1f ms, the state's copy in %.1f ms\n",
                         (long long) psplit.at(), s2.ms_total, (long long) s2.experts_streamed,
                         (long long) s2.experts_prefetched, (long long) s2.experts_resident, s2.ms_experts_host,
                         psplit.ms_first_waited, psplit.ms_finish, psplit.ms_copy_in);
            if (pbuf.mid) {
                const lamina::prefill::PrefillStats& s3 = psplit.stats(1);
                std::fprintf(
                    stderr,
                    "lamina: prefill split at layer %lld: the third stage %.1f ms (its experts streamed "
                    "%lld (%lld ahead), resident %lld, host %.1f ms); the second stage's share on the "
                    "second GPU: experts streamed %lld (%lld ahead), resident %lld; %.1f ms queuing, "
                    "%.1f ms GPU\n",
                    (long long) psplit.at(1), s3.ms_total, (long long) s3.experts_streamed,
                    (long long) s3.experts_prefetched, (long long) s3.experts_resident, s3.ms_experts_host,
                    (long long) pbuf.offload_mid.experts_streamed, (long long) pbuf.offload_mid.experts_prefetched,
                    (long long) pbuf.offload_mid.experts_resident, pbuf.offload_mid.ms_host, pbuf.offload_mid.ms_gpu);
            }
        }
        if (o.prefill_profile) {
            const int n_st = split_on ? 1 + psplit.stages() : 1;
            for (int st = 0; st < n_st; ++st)
                print_sections(st == 0   ? ""
                               : st == 1 ? " (the second stage)"
                                         : " (the third stage)",
                               st == 0 ? ps : psplit.stats(st - 1), nullptr);
        }
    }

    // ======================================= SPECULATIVE DECODING =======================================
    //
    // Each round verifies [the last emitted token, drafts...] in one window; the window's argmax after token t
    // is exactly what greedy decode would emit there, so the first draft that differs ends the round and the
    // round emits (accepted drafts + 1) tokens.  `commit` keeps the state of the tokens that were emitted.
    if (o.max_new > 0) {
        auto read_ids = [](const std::string& path, std::vector<int64_t>& ids) {
            std::ifstream in(path);
            std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            std::string e;
            return (bool) in && parse_i64_list(text.c_str(), ids, e);
        };
        std::vector<int64_t> follow;
        if (!o.spec_follow.empty() && !read_ids(o.spec_follow, follow)) {
            std::fprintf(stderr, "lamina: cannot read --spec-follow %s\n", o.spec_follow.c_str());
            return 2;
        }
        // --spec-follow: the run ends with the continuation
        const int64_t max_new = follow.empty() ? o.max_new : std::min<int64_t>(o.max_new, (int64_t) follow.size());
        int64_t follow_differ = 0, follow_emitted = 0;
        if (thits.d_res == nullptr) {
            std::fprintf(stderr, "lamina: --spec needs the device residency table (--expert-profile, "
                                 "--expert-cache and the token graph)\n");
            return 2;
        }
        mem_mark("the head and the prompt path");
        lamina::core::Verifier ver;
        lamina::core::VerifyHits vh;
        vh.res = host_res.data();
        vh.cache_base = thits.cache_base;
        vh.slot_off = xcache.slot_offsets();
        vh.slots = xcache.slots();
        vh.blob = thits.blob;
        vh.layout = &xlay;
        ver.set_split_head(split_head.get());
        ver.set_logits_wanted(!o.window_logits.empty());
        if (!ver.init(wt, native_embed, g, ss, vh, native_head.loaded() ? &native_head : nullptr, o.max_window(),
                      err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        const bool use_mtp = !rv.mtp.empty();
        if (use_mtp && !mtp.bind(wt, native_embed, &native_head, ver.final_R_all(), err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        if (o.temperature > 0.0) {   // a sampled run: its windows draw as a request with these settings does
            lamina::program::Sampling run_smp;
            run_smp.temperature = (float) o.temperature;
            run_smp.top_p = (float) o.top_p;
            run_smp.top_k = o.top_k;
            run_smp.min_p = (float) o.min_p;
            run_smp.seed = o.seed;
            const lamina::kernels::SamplerParams sp = lamina::program::sampler_params(run_smp);
            ver.set_sampling(sp);
            mtp.set_sampling(sp);
        }
        mem_mark("the verifier and the drafter's binding");
        ver.set_host_rows(!o.window_hashes.empty());
        hook_verifier(ver);
        drive.d.plan = ver.plan_sink();
        drive.d.host_res = ver.residency();   // the snapshot the windows decide their GPU hits by
        drive.d.pcie_num = (int) (rv.pcie_frac * 256.0 + 0.5);
        if (drive.d.pcie_num < 0) drive.d.pcie_num = 0;
        if (drive.d.pcie_num > 256) drive.d.pcie_num = 256;
        ver.set_pcie_share(drive.d.pcie_num > 0);
        const int64_t pcie0 = drive.d.pcie_experts;
        if (rv.adapt_every > 0 && o.adapt_swaps > 0) drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
        if (rv.prefill_chunk > 0 && n_prompt > 1) add_prompt_usage(drive.d.usage, prefill.routed(), g.n_expert);
        int64_t p = pos_start;   // the last prompt token is the first verify window
        int32_t x = (int32_t) tok;
        const int W = o.max_window();
        std::vector<int32_t> drafts((size_t) W, 0);
        int kept = 0;   // the drafts the last round kept: the next window's
        std::vector<int64_t> window_hist((size_t) W + 1, 0);
        // the first window is the last prompt token alone (it produces the first generated token and the MTP's
        // first cell)
        bool first_window = true;
        std::vector<int32_t> window((size_t) W), outv((size_t) W);
        std::vector<uint8_t> fdiff((size_t) W, 0);
        std::FILE* hashes = o.window_hashes.empty() ? nullptr : std::fopen(o.window_hashes.c_str(), "w");
        if (!o.window_hashes.empty() && hashes == nullptr) {
            std::fprintf(stderr, "lamina: cannot write %s\n", o.window_hashes.c_str());
            return 1;
        }
        std::FILE* wlog = o.window_logits.empty() ? nullptr : std::fopen(o.window_logits.c_str(), "w");
        if (!o.window_logits.empty() && wlog == nullptr) {
            std::fprintf(stderr, "lamina: cannot write %s\n", o.window_logits.c_str());
            return 1;
        }
        std::vector<float> wl(wlog != nullptr ? (size_t) W * (size_t) n_vocab : 0);
        std::vector<int32_t> wl_ids(wlog != nullptr ? (size_t) n_vocab : 0);
        auto write_logits = [&](int64_t k, int32_t emitted, const float* l) {   // generated token k's line
            constexpr int K = 64;
            double m = l[0], s = 0;
            for (int64_t i = 1; i < n_vocab; ++i) m = std::max(m, (double) l[i]);
            for (int64_t i = 0; i < n_vocab; ++i) s += std::exp((double) l[i] - m);
            const double lse = m + std::log(s);
            for (int64_t i = 0; i < n_vocab; ++i) wl_ids[(size_t) i] = (int32_t) i;
            std::partial_sort(wl_ids.begin(), wl_ids.begin() + K, wl_ids.end(),
                              [&](int32_t a, int32_t b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
            std::fprintf(wlog, "%lld %d", (long long) k, (int) emitted);
            for (int j = 0; j < K; ++j)
                std::fprintf(wlog, " %d:%.6f", (int) wl_ids[(size_t) j], (double) l[wl_ids[(size_t) j]] - lse);
            std::fprintf(wlog, "\n");
        };
        std::vector<int64_t> accepted_hist((size_t) W, 0);
        int64_t rounds = 0, drafts_total = 0, drafts_ok = 0;
        clocks.hold();
        // prompt lookup: the text so far, the prompt and then each emitted token
        lamina::spec::SuffixDrafter lookup(o.spec_lookup, 32,
                                           o.spec_lookup > 0 ? (size_t) (n_prompt + max_new) + 16 : 16);
        if (o.spec_lookup > 0)
            for (int64_t t : o.tokens) lookup.append((int32_t) t);
        std::vector<int32_t> ldrafts((size_t) W, 0);
        int lk = 0;   // the next window's drafts from the lookup (0: the draft layer's)
        int64_t lookup_rounds = 0, lookup_drafts = 0, lookup_ok = 0;
        const double pool_ms0 = drive.cpu_ms;
        const int64_t misses0 = drive.d.multi_misses, entries0 = drive.d.multi_entries;
        const uint32_t sleeps0 = pool.sleeps();
        if (o.stats) drive.d.routed.assign((size_t) (g.n_layers * g.n_expert), 0);
        if (use_mtp)
            mtp.on_draft = [&](int j, int32_t tok, bool keeps) {   // the drafts the next window will verify
                if (lk == 0 && keeps) ver.ple_ahead(j + 1, tok);
            };
        while ((int64_t) produced.size() < max_new) {
            const Clock::time_point t0 = Clock::now();
            int T = use_mtp ? 1 + kept : o.spec;   // (without a draft layer: windows of zeros, a measurement arm)
            if (lk > 0) T = 1 + lk;
            if (first_window) T = 1;
            T = (int) std::min<int64_t>(T, o.max_context - p);   // near the context's end, the rows that fit
            ++window_hist[(size_t) T];
            window[0] = x;
            for (int i = 1; i < T; ++i) {
                window[(size_t) i] = lk > 0 ? ldrafts[(size_t) i - 1] : use_mtp ? drafts[(size_t) i - 1] : 0;
            }
            drive.d.layers = 0;
            drive.d.experts = 0;
            drive.d.failed = false;
            drive.pos = p;
            drive_window(&drive, T);
            drive.adapt_next = !drive.d.usage.empty() && ((rounds + 1) % rv.adapt_every) == 0;
            drive.flush_next = !drive.d.usage.empty() && ((rounds + 2) % rv.adapt_every) == 0;
            if (!ver.run(T, window.data(), p, &drive_pool_multi, &drive, outv.data(), err)) {
                drive.join_adapt();
                std::fprintf(stderr, "lamina: %s\n", err.c_str());
                return 1;
            }
            if (drive.d.failed) {
                drive.join_adapt();
                std::fprintf(stderr, "lamina: the expert pool failed at layer %lld expert %lld: %s\n",
                             (long long) drive.d.fail_layer, (long long) drive.d.fail_expert,
                             drive.d.fail ? drive.d.fail : "(no message)");
                return 1;
            }
            if (wlog != nullptr && !ver.copy_logits(T, wl.data(), err)) {
                drive.join_adapt();
                std::fprintf(stderr, "lamina: %s\n", err.c_str());
                return 1;
            }
            if (hashes != nullptr) {   // FNV-1a over the window's final residual rows
                const size_t n_floats = (size_t) T * (size_t) (g.hc * g.n_embd);
                uint64_t h = 1469598103934665603ull;
                const auto* bytes = (const uint8_t*) ver.final_R_host();
                for (size_t i = 0; i < n_floats * sizeof(float); ++i) h = (h ^ bytes[i]) * 1099511628211ull;
                std::fprintf(hashes, "%lld %lld %d %016llx", (long long) rounds, (long long) p, T,
                             (unsigned long long) h);
                for (int i = 0; i < T; ++i) std::fprintf(hashes, " %d", (int) outv[(size_t) i]);
                std::fprintf(hashes, "\n");
            }
            if (!follow.empty()) {   // the continuation stands in for the argmax
                const size_t k0 = produced.size();
                for (int i = 0; i < T && k0 + (size_t) i < follow.size(); ++i) {
                    fdiff[(size_t) i] = outv[(size_t) i] != (int32_t) follow[k0 + (size_t) i];
                    outv[(size_t) i] = (int32_t) follow[k0 + (size_t) i];
                }
            }
            int a = 0;
            while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
            if (lk > 0) {
                ++lookup_rounds;
                lookup_drafts += lk;
                lookup_ok += a;
            }
            if (first_window) {
                first_window = false;
                ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            }
            if (!ver.commit(a + 1, err, false)) {   // beside the draft
                drive.join_adapt();
                std::fprintf(stderr, "lamina: %s\n", err.c_str());
                return 1;
            }
            ver.ple_ahead(0, outv[(size_t) a]);
            ++rounds;
            drafts_total += T - 1;
            drafts_ok += a;
            ++accepted_hist[(size_t) a];
            bool eos = false;
            for (int i = 0; i <= a && (int64_t) produced.size() < max_new && !eos; ++i) {
                if (wlog != nullptr)
                    write_logits((int64_t) produced.size(), outv[(size_t) i],
                                 wl.data() + (size_t) i * (size_t) n_vocab);
                produced.push_back(outv[(size_t) i]);
                if (o.spec_lookup > 0) lookup.append(outv[(size_t) i]);
                eos = o.stop_eos &&
                      std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) outv[(size_t) i]) != o.eos_ids.end();
                if (!follow.empty()) {
                    follow_differ += fdiff[(size_t) i];
                    ++follow_emitted;
                }
            }
            if (eos) {
                drive.join_adapt();
                if (!ver.wait_commit(err)) {
                    std::fprintf(stderr, "lamina: %s\n", err.c_str());
                    return 1;
                }
                total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                break;
            }
            // the next window's drafts: the lookup's when they are more than the draft layer's chain allows (the
            // chain stops at its first draft then)
            lk = 0;
            if (o.spec_lookup > 0 && (int64_t) produced.size() < max_new) {
                lk = lookup.propose(W - 1, ldrafts.data());
                if (lk < o.spec) lk = 0;
                for (int j = 0; j < lk; ++j) ver.ple_ahead(j + 1, ldrafts[(size_t) j]);
            }
            mtp.set_max_drafts(lk > 0 ? 1 : o.spec - 1);
            const bool drafted =
                (!use_mtp || (int64_t) produced.size() >= max_new ||
                 mtp.draft(T, outv.data(), p, a, drafts.data(), err, nullptr, (float) o.spec_min_p, nullptr, &kept)) &&
                ver.wait_commit(err);
            if (!drive.join_adapt()) {
                std::fprintf(stderr, "lamina: %s\n", adapt_err.c_str());
                return 1;
            }
            if (!drafted) {
                std::fprintf(stderr, "lamina: %s\n", err.c_str());
                return 1;
            }
            x = outv[(size_t) a];
            p += a + 1;
            total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (rounds % 64 == 0)
                std::fprintf(stderr, "lamina: position %lld, %lld tokens, %lld rounds\n", (long long) p,
                             (long long) produced.size(), (long long) rounds);
        }
        if (hashes != nullptr) std::fclose(hashes);
        if (wlog != nullptr) std::fclose(wlog);
        serve_print("%-24s %lld rounds of %d, drafts accepted %lld of %lld (%.3f), %.2f tokens per round\n",
                    "speculation", (long long) rounds, o.spec, (long long) drafts_ok, (long long) drafts_total,
                    drafts_total > 0 ? (double) drafts_ok / (double) drafts_total : 0.0,
                    rounds > 0 ? (double) (drafts_ok + rounds) / (double) rounds : 0.0);
        if (!follow.empty())
            serve_print("%-24s %lld of %lld emitted tokens differ from the %s\n", "follow", (long long) follow_differ,
                        (long long) follow_emitted, o.temperature > 0.0 ? "draw" : "argmax");
        if (o.spec_min_p > 0.0) {
            serve_print("%-24s", "window sizes");
            for (size_t i = 1; i < window_hist.size(); ++i) serve_print(" T%zu:%lld", i, (long long) window_hist[i]);
            serve_print("  (min draft probability %.2f)\n", o.spec_min_p);
        }
        serve_print("%-24s", "accepted per round");
        for (size_t i = 0; i < accepted_hist.size(); ++i) serve_print(" %zu:%lld", i, (long long) accepted_hist[i]);
        serve_print("\n");
        if (o.spec_lookup > 0)
            serve_print("%-24s %lld windows of its drafts, %lld of %lld accepted\n", "prompt lookup",
                        (long long) lookup_rounds, (long long) lookup_ok, (long long) lookup_drafts);
        if (rounds > 0)
            serve_print("%-24s wait for rings %.3f  pool %.3f  host %.3f  commit %.3f ms/round; CPU experts %.2f "
                        "distinct / %.2f routed per layer\n",
                        "verify window", ver.ms_wait / rounds, ver.ms_pool / rounds, ver.ms_host / rounds,
                        ver.ms_commit / rounds,
                        (double) (drive.d.multi_misses - misses0) / (double) (rounds * g.n_layers),
                        (double) (drive.d.multi_entries - entries0) / (double) (rounds * g.n_layers));
        if (rounds > 0)
            serve_print("%-24s gate/up %.3f  quantize %.3f  down %.3f  fused %.3f ms/round; %.1f GB/s over the rows "
                        "phases; CPU pool call %.3f ms/round; %u worker sleeps; %lld thread moves\n",
                        "pool multi", pool.ms_multi_gu / rounds, pool.ms_multi_q / rounds, pool.ms_multi_down / rounds,
                        pool.ms_multi_fused / rounds,
                        (double) pool.multi_bytes / 1e6 /
                            std::max(1e-9, pool.ms_multi_gu + pool.ms_multi_down + pool.ms_multi_fused),
                        (drive.cpu_ms - pool_ms0) / rounds, pool.sleeps() - sleeps0, (long long) placement.moves);
        if (rounds > 0)
            serve_print("%-24s plan %.3f  activation quantize %.3f  jobs %.3f  run %.3f ms/round\n", "dispatch",
                        drive.d.ms_plan / rounds, drive.d.ms_actq / rounds, drive.d.ms_jobs / rounds,
                        drive.d.ms_run / rounds);
        ver.print_profile();
        if (rounds > 0 && !drive.d.usage.empty())
            serve_print("%-24s %lld experts swapped in and %lld into empty slots (every %d rounds, %.3f ms/round), "
                        "%lld moves dropped; %.1f MB/round copied\n",
                        "adaptive tier", (long long) tier.swaps, (long long) tier.fills, rv.adapt_every,
                        tier.ms / rounds, (long long) tier.dropped, (double) tier.sent_bytes / 1e6 / (double) rounds);
        for (int t = 0; rounds > 0 && t < n_tiers; ++t) {   // the layers left to the CPU and
                                                            // the predictions: all tiers'
            const lamina::core::SecondGpu& gp = tiers[(size_t) t].gpu;
            const lamina::core::AdaptiveTier& ad = tiers[(size_t) t].adapt;
            serve_print("%-24s %.2f routed entries and %.2f experts per round in %.2f layers (%.2f left to the CPU), "
                        "its rows after the CPU's in %.2f layers, %.3f ms/round; %lld experts swapped in and %lld into "
                        "empty slots (%lld still empty, %lld moves dropped; its copies between windows, %.2f ms, at "
                        "%.1f GB/s); %.2f experts per round prefetched, %.2f of them used (%.3f ms/round of host "
                        "time, %lld predictions waited for)\n",
                        (std::string(kTierName[t]) + " GPU").c_str(), (double) gp.entries_done / (double) rounds,
                        (double) gp.experts / (double) rounds, (double) gp.layers / (double) rounds,
                        (double) drive.d.tier_skipped / (double) rounds, (double) ver.late2[t] / (double) rounds,
                        ver.ms_late2[t] / (double) rounds, (long long) ad.swaps, (long long) ad.fills,
                        (long long) ad.free_slots(), (long long) ad.dropped, drive.gap_ms, ad.copy_rate() / 1e6,
                        (double) gp.prefetch_copied / (double) rounds, (double) gp.prefetch_used / (double) rounds,
                        ver.ms_predict / (double) rounds, (long long) ver.predict_late);
            if (const Drive::TierPower& pw = drive.power[t]; pw.sleep_us > 0)
                serve_print(
                    "%-24s asleep in %lld of %lld rounds, %lld sleeps (below %.0f us a layer of the pool without "
                    "it: %.0f predicted over the rounds awake, %.0f measured over the rounds asleep; %.1f of "
                    "its experts a round left to others)\n",
                    (std::string(kTierName[t]) + " GPU").c_str(), (long long) pw.rounds_asleep, (long long) pw.rounds,
                    (long long) pw.sleeps, pw.sleep_us,
                    pw.us_awake / (double) std::max<int64_t>(1, pw.rounds - pw.rounds_asleep),
                    pw.us_asleep / (double) std::max<int64_t>(1, pw.rounds_asleep),
                    (double) drive.d.tiers[t].slept / (double) rounds);
        }
        if (rounds > 0 && !drive.d.routed.empty()) {
            // the share of the routed entries the N most-routed experts of this run take
            std::vector<uint32_t> c = drive.d.routed;
            std::sort(c.begin(), c.end(), std::greater<uint32_t>());
            double total = 0;
            for (uint32_t v : c) total += v;
            serve_print("%-24s", "routing concentration");
            double acc = 0;
            size_t at = 0;
            for (size_t n : {1000, 2000, 4000, 6000, 8000, 10000, 12000, 16000, 20000}) {
                for (; at < n && at < c.size(); ++at) acc += c[at];
                serve_print(" %zu:%.3f", n, total > 0 ? acc / total : 0.0);
            }
            serve_print("  (top-N experts' share of %.0f routed entries)\n", total);
        }
        if (rounds > 0 && drive.d.pcie_num > 0)
            serve_print("%-24s %.2f distinct experts per layer read over PCIe (share %d/256 of the misses)\n",
                        "pcie experts", (double) (drive.d.pcie_experts - pcie0) / (double) (rounds * g.n_layers),
                        drive.d.pcie_num);
        (void) pool_ms0;
        if (use_mtp && rounds > 0)
            serve_print("%-24s %.3f ms/round drafting (%lld rounds), %.0f MiB of VRAM\n", "mtp",
                        mtp.ms_draft / (double) mtp.rounds, (long long) mtp.rounds,
                        (double) mtp.vram_bytes() / 1048576.0);
        drive.d.host_res = host_res.data();   // the verifier's snapshot goes with it
    }

    if (routing != nullptr) {
        routing.reset();
        drive.routing = nullptr;
        serve_print("%-24s %s (%lld records of layer, k, ids, weights)\n", "routing dumped", o.dump_routing.c_str(),
                    (long long) drive.records);
    }

    const int64_t decoded = (int64_t) produced.size();
    serve_print("prompt  :");
    for (int64_t t : o.tokens) serve_print(" %lld", (long long) t);
    serve_print("\noutput  :");
    for (int64_t t : produced) serve_print(" %lld", (long long) t);
    serve_print("\n");
    const double decode_ms = decoded > 0 ? total_ms / (double) decoded : 0.0;
    serve_print("%-24s %lld tokens in %.1f ms  ->  %.2f tok/s\n", "decode", (long long) decoded, total_ms,
                decode_ms > 0.0 ? 1000.0 / decode_ms : 0.0);
    if (n_prompt > 1)
        serve_print("%-24s %lld tokens in %.1f ms  ->  %.2f tok/s  (time to first token %.1f ms)\n", "prefill",
                    (long long) (n_prompt - 1), prefill_ms,
                    prefill_ms > 0 ? 1000.0 * (double) (n_prompt - 1) / prefill_ms : 0.0, ttft_ms);

    if (o.stats) {
        serve_print("%-24s %.3f ms/token (wall clock)\n", "  per token", decode_ms);
        if (const std::string io = ple_table.io_report(); !io.empty()) serve_print("  %s\n", io.c_str());
        // **THE DENOMINATOR IS THE POSITIONS THE POOL ACTUALLY RAN ON, NOT THE DECODED TOKENS (A6).**
        // `drive_pool` is called once per layer per position and PREFILL runs the loop too, so accumulating
        // `cpu_ms` over prefill and then dividing by `decoded` inflates this figure.  `drive.calls / n_layers`
        // is the number of positions - the same correction the ring counters below already received, which is
        // why they print "of 192" rather than "240 of 192".
        const double pool_positions = g.n_layers > 0 ? (double) drive.calls / (double) g.n_layers : 0.0;
        serve_print("%-24s %.3f ms/token over %lld layers (%.0f positions, %lld dispatches)\n", "  the CPU expert pool",
                    pool_positions > 0.0 ? drive.cpu_ms / pool_positions : 0.0, (long long) g.n_layers, pool_positions,
                    (long long) drive.calls);
        // **AND WHERE INSIDE `run()` IT WENT.**  They were one number, which cannot tell a pool that is slow at
        // the WORK from one that is slow at the SYNCHRONISATION - opposite fixes: the drain, or the barrier that
        // closes the phase.
        if (pool_positions > 0.0) {
            double dr = 0, cl = 0;
            pool.phase_ms(dr, cl);
            const double per = pool_positions;
            serve_print("%-24s   drain %.3f  close %.3f  ms/token\n", "  pool phases", dr / per, cl / per);
        }
        serve_print("%-24s %lld blobs read\n", "  expert blobs", (long long) srcp->reads());
        // ---- **THE DISPATCH MEASUREMENT: h, ON THE ENGINE'S OWN ROUTING.**  No offline trace, no corpus
        // question, no k-fold - these are the ids the router actually produced on this run.  Reported as
        // hits/lookups so it can be read directly as the h the cache would deliver, and alongside `refused`
        // so a full cache is visible rather than silently capping the rate.
        if (rv.expert_cache > 0) {
            const int64_t look = drive.d.cache_hits + drive.d.cache_refused;
            serve_print("%-24s %lld of %lld = %.4f\n", "  expert-cache hits", (long long) drive.d.cache_hits,
                        (long long) look, look > 0 ? (double) drive.d.cache_hits / (double) look : 0.0);
        }
    }

    check_stack_limit(rv.main_gpu, rv.main_gpu);
    for (const int d : rv.tier_gpus) check_stack_limit(d, rv.main_gpu);
    return 0;
}
