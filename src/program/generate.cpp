// src/program/generate.cpp - the engine (`lamina-engine`): a model's prompt through the batched prompt path and its
// decoding in verify windows of the last token and the draft layer's drafts, the experts in the GPUs' VRAM tiers and
// the CPU pool.  Generate mode reads pretokenized ids (--tokens) and prints the tokens it decodes; --serve keeps
// the model loaded and takes requests on stdin, or on lamina's in-process channels (serve_io.hpp).

#include "decode_round.hpp"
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
#include "serve_loop.hpp"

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
    // what the generate mode reads of the start
    auto& rv = e.rv;
    auto& err = e.err;
    auto& native_embed = e.native_embed;
    auto& wt = e.wt;
    auto& g = e.g;
    auto& ss = e.ss;
    auto& ple_table = e.ple_table;
    auto& srcp = e.srcp;
    auto& mtp = e.mtp;
    auto& placement = *e.placement;
    auto& pool = *e.pool;
    auto& n_vocab = e.n_vocab;
    auto& native_head = e.native_head;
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
    auto& thits = e.thits;
    auto& tier = e.tier;
    auto& tiers = e.tiers;
    auto& clocks = e.clocks;
    auto& n_tiers = e.n_tiers;
    auto& adapt_err = e.adapt_err;
    auto prompt_inputs = [&]() { return e.prompt_inputs(); };
    auto make_verifier = [&](lamina::core::Verifier& ver, bool use_mtp) { return e.make_verifier(ver, use_mtp); };
    auto hook_verifier = [&](lamina::core::Verifier& ver) { return e.hook_verifier(ver); };

    // --serve: the persistent engine, requests on stdin or lamina's channels (serve_loop.hpp)
    if (o.serve) {
        ServeLoop loop(e);
        return loop.run();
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
        const bool use_mtp = !rv.mtp.empty();
        if (!make_verifier(ver, use_mtp)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        ver.set_logits_wanted(!o.window_logits.empty());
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
        const int64_t pcie0 = drive.d.pcie_experts;
        if (rv.prefill_chunk > 0 && n_prompt > 1) add_prompt_usage(drive.d.usage, prefill.routed(), g.n_expert);
        const int W = o.max_window();
        std::vector<int64_t> window_hist((size_t) W + 1, 0);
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
        DecodeRound dr(ver, mtp, drive, lookup, rounds, o, rv.adapt_every, use_mtp);
        int64_t lookup_rounds = 0, lookup_drafts = 0, lookup_ok = 0;
        const double pool_ms0 = drive.cpu_ms;
        const int64_t misses0 = drive.d.multi_misses, entries0 = drive.d.multi_entries;
        const uint32_t sleeps0 = pool.sleeps();
        if (o.stats) drive.d.routed.assign((size_t) (g.n_layers * g.n_expert), 0);
        // the first window is the last prompt token alone (it produces the first generated token and the MTP's first
        // cell); without a draft layer the windows are --spec wide, their drafts zeros (a measurement arm); at the
        // context's end the rows that fit
        dr.begin(pos_start, (int32_t) tok, max_new,
                 {.bare_T = o.spec, .clamp = true, .eos = o.stop_eos, .min_p = (float) o.spec_min_p});
        dr.before_run = [&](int T, std::string&) {
            ++window_hist[(size_t) T];
            return true;
        };
        dr.after_run = [&](int T, std::string& e) {
            if (wlog != nullptr && !ver.copy_logits(T, wl.data(), e)) return false;
            if (hashes != nullptr) {   // FNV-1a over the window's final residual rows
                const size_t n_floats = (size_t) T * (size_t) (g.hc * g.n_embd);
                uint64_t h = 1469598103934665603ull;
                const auto* bytes = (const uint8_t*) ver.final_R_host();
                for (size_t i = 0; i < n_floats * sizeof(float); ++i) h = (h ^ bytes[i]) * 1099511628211ull;
                std::fprintf(hashes, "%lld %lld %d %016llx", (long long) rounds, (long long) dr.p, T,
                             (unsigned long long) h);
                for (int i = 0; i < T; ++i) std::fprintf(hashes, " %d", (int) dr.outv[(size_t) i]);
                std::fprintf(hashes, "\n");
            }
            if (!follow.empty()) {   // the continuation stands in for the argmax
                const size_t k0 = produced.size();
                for (int i = 0; i < T && k0 + (size_t) i < follow.size(); ++i) {
                    fdiff[(size_t) i] = dr.outv[(size_t) i] != (int32_t) follow[k0 + (size_t) i];
                    dr.outv[(size_t) i] = (int32_t) follow[k0 + (size_t) i];
                }
            }
            return true;
        };
        dr.on_accept = [&](int, int a) {
            if (dr.lk > 0) {
                ++lookup_rounds;
                lookup_drafts += dr.lk;
                lookup_ok += a;
            }
            if (dr.first_window) ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        };
        dr.on_commit = [&](int T, int a) {
            drafts_total += T - 1;
            drafts_ok += a;
            ++accepted_hist[(size_t) a];
        };
        dr.on_token = [&](int i, int32_t t) {
            if (wlog != nullptr) write_logits((int64_t) produced.size(), t, wl.data() + (size_t) i * (size_t) n_vocab);
            produced.push_back(t);
            if (!follow.empty()) {
                follow_differ += fdiff[(size_t) i];
                ++follow_emitted;
            }
        };
        while ((int64_t) produced.size() < max_new) {
            const Clock::time_point t0 = Clock::now();
            const DecodeRound::Step s = dr.step(err);
            if (s == DecodeRound::Step::Failed) {
                if (dr.fail == DecodeRound::Fail::Pool)
                    std::fprintf(stderr, "lamina: the expert pool failed at layer %lld expert %lld: %s\n",
                                 (long long) drive.d.fail_layer, (long long) drive.d.fail_expert,
                                 drive.d.fail ? drive.d.fail : "(no message)");
                else
                    std::fprintf(stderr, "lamina: %s\n",
                                 (dr.fail == DecodeRound::Fail::Adapt ? adapt_err : err).c_str());
                return 1;
            }
            total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (s != DecodeRound::Step::Go) break;   // (an end of turn)
            if (rounds % 64 == 0)
                std::fprintf(stderr, "lamina: position %lld, %lld tokens, %lld rounds\n", (long long) dr.p,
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
