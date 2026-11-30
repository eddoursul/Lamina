// src/server/family.hpp - what the server knows of each model family, in one table: the name it serves under, the
// preset -m builds from, the model card's sampling, where its engine lends VRAM to the image encoder, where its drafts
// come from.
#pragma once

#include "json.hpp"
#include "lamina/artifact/model_family.hpp"

#include <string>

namespace lamina {

/// where a family's drafts come from
enum class DraftSource {
    kNone,         ///< none the server knows of (a family it does not know)
    kDraftLayer,   ///< Qwen3.8-Flash-Next: its draft layer's file, beside the model (resolve_draft_layer)
    kMtpBlock,     ///< Qwen3.6, Qwen3.8-27B: the file's MTP block
    kDSpark,       ///< Inkling 2: a DSpark drafter beside the model, asked for by default (resolve_drafter)
    kDFly2,        ///< Hy4-flash: DFly2 beside the model, else the file's MTP block, where drafts are asked for
};

struct FamilyFacts {
    const char* served_name;       ///< the model's name where the config gives none
    const char* preset;            ///< the built-in preset -m builds from (preset_name: Flash-Next's by its quantizer)
    json sampling_thinking;        ///< the model card's sampling while thinking (an empty object: none)
    json sampling_plain;           ///< and without thinking
    const char* lends_main_only;   ///< its engine lends the image encoder VRAM on its main GPU alone: why it lends on
                                   ///< no other ("": on any of its cards)
    DraftSource drafts;
    bool expert_tiers;   ///< its cards after the first hold the experts used most (lamina check's words)
};

/// a family's facts; a family the server does not know has Qwen3.8-Flash-Next's name and no preset, sampling or drafts
const FamilyFacts& family_facts(ModelFamily family);
inline const FamilyFacts& family_facts(const std::string& arch) { return family_facts(model_family_from_arch(arch)); }

}   // namespace lamina
