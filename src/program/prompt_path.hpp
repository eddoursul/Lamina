// src/program/prompt_path.hpp - Qwen3.8-Flash-Next's batched prompt path with every GPU's share (PromptPath): set up
// once on the GPUs the start placed, then for each batched part its chunk and buffers taken, and the lent slots given
// back after it; one for --serve and the generate mode alike (prompt_path.cpp).
#pragma once

#include "device_owners.hpp"
#include "flash_options.hpp"
#include "prompt_buffers.hpp"

#include "lamina/core/adaptive_tier.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/core/mtp.hpp"
#include "lamina/core/session.hpp"
#include "lamina/core/weights.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/prefill/experts.hpp"
#include "lamina/prefill/prefill.hpp"
#include "lamina/prefill/split.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace lamina::program {

/// The batched prompt path: the main GPU's Prefill, the second GPU's runner for the experts the main GPU's cache lacks
/// (not --no-prompt-offload), --prompt-split's stages and their buffers on each GPU.
struct PromptPath {
    /// A GPU's experts as the prompt path reads them: its cache, its residency table (n_layers x n_expert: a slot or
    /// kNotResident), the experts pinned in its lowest slots (vram-only), its adaptive tier (null: none at work)
    struct Home {
        lamina::core::ExpertCache* cache = nullptr;
        std::vector<int32_t>* res = nullptr;
        const std::vector<std::pair<int32_t, int32_t>>* pins = nullptr;
        lamina::core::AdaptiveTier* adapt = nullptr;
    };
    /// What the start built that the prompt path reads
    struct Inputs {
        const lamina::core::WeightTable* wt = nullptr;
        const lamina::core::NativeEmbed* embed = nullptr;   // the token embedding
        const lamina::core::ModelGeometry* g = nullptr;
        lamina::core::SessionState* ss = nullptr;
        lamina::core::ExpertSource* src = nullptr;                           // the experts in RAM
        const lamina::kernels::cpu::ExpertLayout* lay = nullptr;             // their layout
        const std::vector<std::pair<int32_t, int32_t>>* profile = nullptr;   // the expert profile, by rank
        void* stream = nullptr;                                              // the main stream
        Home main;                                                           // the main GPU's
        int32_t* d_res = nullptr;                           // its residency table's device copy (null: none)
        Home tiers[2];                                      // the GPU tiers': the second GPU's, the one after it
        int n_tiers = 0;                                    // the tiers at work
        lamina::core::MtpDrafter* mtp = nullptr;            // the draft layer (with --drafter)
        MropeTables* mrope = nullptr;                       // the image position tables (empty: no vision path)
        const std::vector<int32_t>* mrope_host = nullptr;   // the positions they hold
    };

    lamina::prefill::Prefill prefill;
    lamina::prefill::ExpertRunner offload;   // the second GPU's share
    lamina::prefill::PromptSplit split;      // (its second stage refers to the first: destroyed before it)
    PromptBuffers buf;

    /// The prompt path on the start's GPUs, `o` as the start left it; false with the reason in `e`.
    bool setup(const Options& o, const Resolved& rv, const Inputs& in, std::string& e);

    /// The batched part take_for took: its chunk, whether it runs in two chunks of one size through the stages
    /// (--prompt-split-from) and whether the stages were tried (a prompt of more than one chunk, or such halves).
    int64_t chunk = 0;
    bool halves = false, split_try = false;
    /// Whether the part runs through the split's stages: their caches could lend its bytes.
    bool split_on() const { return !buf.split_regions.empty(); }
    /// After setup, before a batched part of `part` tokens that ends at position `end`: its chunk and its buffers in
    /// each GPU's lent slots (the stages' regions too, when their caches can lend them; halves that cannot run as one
    /// chunk).  False with the reason in `err`.
    bool take_for(int64_t part, int64_t end, std::string& err);
    /// Whether the lent slots go back through the GPUs' adaptive tiers (an adapting run, not --deterministic-adapt),
    /// else refilled at once.
    bool through_tiers() const { return rv_->adapt_every > 0 && !o_->deterministic_adapt; }
    /// After the part: the lent slots given back as through_tiers() says, by the part's routing.  False with the reason
    /// in `err`.
    bool give_back(std::string& err);

private:
    const Options* o_ = nullptr;
    const Resolved* rv_ = nullptr;
    lamina::core::ExpertSource* src_ = nullptr;
    lamina::core::AdaptiveTier* adapt_[3] = {};   // the main GPU's, then the two tiers' (Inputs's)
};

}   // namespace lamina::program
