// src/nemochonk/nemochonk_load.cpp - NemoChonk's model read from its file (nemochonk_model.hpp): the layer split by
// the GPUs' room, each stage's weights on its GPU in their GGUF blocks (the norms, the hyper-connections' weights, the
// conv's taps and the router as floats), the routed experts as native blobs [up | down], the MTP block (the model
// file's, or an MTP head's file) with the last stage, the embedding in pinned RAM.
#include "nemochonk_engine.hpp"
#include "nemochonk_model.hpp"

#include "lamina/artifact/block_name.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/card_loader.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/model_check.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/nemochonk/kernel_limits.hpp"
#include "lamina/nemochonk/split.hpp"
#include "lamina/platform/units.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

namespace lamina::nemochonk {

namespace {

using Loader = lamina::core::CardLoader;

constexpr int kReadAheadThreads = 8;   // the file's reads in flight (GgufLoader::read_ahead)
constexpr size_t kExpertAlign = 256;   // an expert blob's alignment

bool is_experts(const std::string& n) { return n.ends_with("_exps.weight"); }

/// Whether `f` has an F16 or BF16 matrix the products read (not the experts, nor what block() reads as floats: the
/// router, the conv's taps, the hyper-connections' weights)
bool has_float16_matrix(const lamina::GgufModel& f) {
    for (size_t si = 0; si < f.size(); ++si)
        for (const lamina::TensorInfo& t : f.shard(si).tensors()) {
            const std::string& n = t.name;
            if ((t.type == lamina::GgmlType::F16 || t.type == lamina::GgmlType::BF16) && t.rows() > 1 &&
                !is_experts(n) && n.find("ffn_gate_inp") == std::string::npos &&
                n.find("ssm_conv1d") == std::string::npos && n.find("hc_") == std::string::npos)
                return true;
        }
    return false;
}

std::string gib_text(uint64_t bytes) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2f", (double) bytes / (double) lamina::kGiB);
    return b;
}

/// Block l's weights but its experts: a trunk layer's, or the MTP block's attention and MoE (l = n_layers: no
/// hyper-connections, its ffn_pre_exp_norm optional)
void block(Loader& L, const Geometry& g, int64_t l, Layer& y) {
    const std::string p = lamina::block_prefix(l);
    const bool trunk = l < g.n_layers;
    y.attn = g.attn(l);
    y.attn_norm = L.vec(p + "attn_norm.weight");
    if (trunk)
        y.hc_attn = {L.vec(p + "hc_attn_read.weight"), L.vec(p + "hc_attn_write.weight"),
                     L.vec(p + "hc_attn_mix.weight")};
    y.wq = L.mat(p + "attn_q.weight");
    y.wk = L.mat(p + "attn_k.weight");
    y.wv = L.mat(p + "attn_v.weight");
    y.wo = L.mat(p + "attn_output.weight");
    if (y.attn) {
        y.iq = L.mat(p + "indexer.attn_q_b.weight");
        y.ik = L.mat(p + "indexer.attn_k.weight");
        y.iw = L.mat(p + "indexer.proj.weight");
        y.iq_norm = L.vec(p + "indexer.q_norm.weight");
        y.iq_norm_b = L.vec(p + "indexer.q_norm.bias");
        y.ik_norm = L.vec(p + "indexer.k_norm.weight");
        y.ik_norm_b = L.vec(p + "indexer.k_norm.bias");
    } else {
        y.wg = L.mat(p + "attn_gate.weight");
        y.alpha = L.mat(p + "ssm_alpha.weight");
        y.beta = L.mat(p + "ssm_beta.weight");
        y.conv = L.vec(p + "ssm_conv1d.weight");
        y.ssm_a = L.vec(p + "ssm_a.weight");
        y.dt_b = L.vec(p + "ssm_dt.bias");
        y.ssm_norm = L.vec(p + "ssm_norm.weight");
    }
    if (!g.has_ffn(l)) return;
    y.ffn_norm = L.vec(p + "ffn_norm.weight");
    if (trunk)
        y.hc_ffn = {L.vec(p + "hc_ffn_read.weight"), L.vec(p + "hc_ffn_write.weight"), L.vec(p + "hc_ffn_mix.weight")};
    if (g.dense(l)) {
        y.up = L.mat(p + "ffn_up.weight");
        y.down = L.mat(p + "ffn_down.weight");
        return;
    }
    if (trunk) y.hc_moe = L.vec(p + "hc_moe_read.weight");
    if (L.has(p + "ffn_pre_exp_norm.weight")) y.pre_exp_norm = L.vec(p + "ffn_pre_exp_norm.weight");
    y.router = L.vec(p + "ffn_gate_inp.weight");
    y.probs_b = L.vec(p + "exp_probs_b.bias");
    y.latent_down = L.mat(p + "ffn_latent_down.weight");
    y.latent_up = L.mat(p + "ffn_latent_up.weight");
    y.routed_norm = L.vec(p + "ffn_routed_norm.weight");
    y.up = L.mat(p + "ffn_up_shexp.weight");
    y.down = L.mat(p + "ffn_down_shexp.weight");
}

/// The MTP block's weights but its experts (block n_layers of the loader's file)
void mtp_block(Loader& L, const Geometry& g, Mtp& y) {
    const std::string p = lamina::block_prefix(g.n_layers);
    block(L, g, g.n_layers, y.L);
    y.eh_proj = L.mat(p + "nextn.eh_proj.weight");
    y.enorm = L.vec(p + "nextn.enorm.weight");
    y.hnorm = L.vec(p + "nextn.hnorm.weight");
    y.shnorm = L.vec(p + "nextn.shared_head_norm.weight");
}

/// Layer l's routed experts as native blobs [up | down] (no gate rows: ExpertAct::relu2), uploaded as they are filled
bool experts(Loader& L, const Geometry& g, int64_t l, Layer& y, std::string& err) {
    const std::string p = lamina::block_prefix(l);
    const lamina::TensorInfo* tu = L.find(p + "ffn_up_exps.weight");
    const lamina::TensorInfo* td = L.find(p + "ffn_down_exps.weight");
    y.gl =
        K::ungated_layout(K::native_expert_layout((int) tu->type, (int) td->type, g.n_latent, g.n_ff_exp[(size_t) l]));
    y.gl.act = K::ExpertAct::relu2;
    y.gl.act_beta = kReluClamp;
    y.stride = lamina::core::expert_stride(y.gl.gu_type, y.gl.d_type, y.gl.bytes, kExpertAlign);
    const uint8_t* up = L.host(p + "ffn_up_exps.weight");
    const uint8_t* dn = L.host(p + "ffn_down_exps.weight");
    const size_t up_bytes = y.gl.down_off, dn_bytes = y.gl.bytes - y.gl.down_off;
    // (MMQ's k loop reads past the last expert's down rows: zeros there, as after every weight)
    y.experts = L.arena.take((uint64_t) g.n_expert * y.stride + lamina::kWeightPad);
    CK(cudaMemset(y.experts + (size_t) g.n_expert * y.stride, 0, lamina::kWeightPad));
    L.bytes += (uint64_t) g.n_expert * y.stride;
    return lamina::core::upload_filled(
        y.experts, (size_t) g.n_expert, y.stride,
        [&](size_t e, uint8_t* stage, std::string&) {
            std::memcpy(stage, up + e * up_bytes, up_bytes);
            std::memcpy(stage + up_bytes, dn + e * dn_bytes, dn_bytes);
            std::memset(stage + y.gl.bytes, 0, y.stride - y.gl.bytes);
            return true;
        },
        "Mistral 5 Nano's experts", err);
}

/// The embedding in pinned RAM the GPU maps: a forward reads a row a token (3.3 KiB) across the bus, and its 0.8 GiB
/// stay off the cards, as llama.cpp keeps it on the host; false where the host does not pin that much (WSL2's budget),
/// the table then the first card's
bool embedding_table(Loader& L, Model& m) {
    const lamina::TensorInfo* t = nullptr;
    const uint8_t* src = L.host("token_embd.weight", &t);
    const size_t bytes = lamina::tensor_payload_bytes(*t);
    if (!m.embd_host.alloc(bytes, cudaHostAllocMapped | cudaHostAllocPortable)) {
        std::fprintf(stderr, "lamina: %.2f GiB of pinned RAM refused: the embedding in VRAM\n",
                     (double) bytes / (double) lamina::kGiB);
        return false;
    }
    std::memcpy(m.embd_host.h, src, bytes);
    m.embd.d = m.embd_host.d;
    m.embd.type = (int) t->type;
    m.embd.n_in = (int) t->shape[0];
    m.embd.n_out = (int) t->shape[1];
    return true;
}

/// A layer split's bytes by the context: each layer's weights, the last GPU's (the head, the logits, the MTP block
/// and its buffers), each GPU's free VRAM less its reserve; at a context, each layer's cells or state beside its
/// weights, the MTP block's cells, and each GPU's room past the engine's buffers there (Engine::card_bytes at a prompt
/// chunk's rows)
struct SplitBytes {
    const Model* m = nullptr;
    std::vector<uint64_t> weights, room;
    uint64_t last = 0, mtp_cell = 0;
    int chunk = 0;
    uint64_t last_at(int64_t cells) const { return last + mtp_cell * (uint64_t) cells; }
    std::vector<uint64_t> cost_at(int64_t cells) const {
        std::vector<uint64_t> c = weights;
        for (size_t l = 0; l < c.size(); ++l) c[l] += layer_context_bytes(m->g, (int64_t) l, cells);
        return c;
    }
    std::vector<uint64_t> room_at(int64_t cells) const {
        const uint64_t buffers = Engine::card_bytes(*m, chunk, cells);
        std::vector<uint64_t> r;
        for (const uint64_t b : room) r.push_back(b > buffers ? b - buffers : 0);
        return r;
    }
};

SplitBytes split_bytes(const lamina::GgufModel& gm, const lamina::GgufModel* mtp_file, const Model& m,
                       const Placement& where, const std::vector<int>& devs) {
    const int nl = (int) m.g.n_layers;
    SplitBytes b;
    b.m = &m;
    b.chunk = std::max(kMaxT, where.chunk);
    b.weights.assign((size_t) nl, 0);
    b.last = (uint64_t) kMaxT * m.g.n_vocab * sizeof(float);   // (the logits)
    for (size_t si = 0; si < gm.size(); ++si)
        for (const lamina::TensorInfo& t : gm.shard(si).tensors()) {
            if (t.name == "token_embd.weight") continue;   // (pinned RAM)
            const uint64_t n = lamina::tensor_payload_bytes(t);
            const int64_t l = lamina::block_layer(t.name);
            if (l >= 0 && l < nl) b.weights[(size_t) l] += n;
            else if (l < 0 || mtp_file == &gm) b.last += n;   // (the file's MTP block where it drafts)
        }
    if (mtp_file != nullptr) {   // (a head's file: its block alone, the trunk's embedding and head read)
        if (mtp_file != &gm)
            for (const lamina::TensorInfo& t : mtp_file->shard(0).tensors())
                if (lamina::block_layer(t.name) >= 0) b.last += lamina::tensor_payload_bytes(t);
        b.mtp_cell = cell_bytes(m.g);
        b.last += mtp_buffer_bytes(m.g.n_embd, b.chunk);
        for (int l = 0; l < nl; ++l)
            if (!m.g.attn(l)) b.weights[(size_t) l] += gdp_window_bytes(m.g);
    }
    for (size_t i = 0; i < devs.size(); ++i) {
        CK(cudaSetDevice(devs[i]));
        size_t fr = 0, tot = 0;
        CK(lamina::core::device_mem_info(&fr, &tot));
        b.room.push_back(fr > where.reserve[i] ? fr - where.reserve[i] : 0);
    }
    CK(cudaSetDevice(devs[0]));
    return b;
}

/// The layer split (m.stages) by `where`: its layer counts, else the fewest of its GPUs that hold the model, each its
/// share by its room (lamina/core/layer_split.hpp) at where.ctx's cells, else at the longest context they hold (up to
/// the trained one: the start's context fills what the split leaves), the last GPU the head too
bool plan_stages(const lamina::GgufModel& gm, const lamina::GgufModel* mtp_file, Model& m, const Placement& where,
                 std::string& err) {
    const Geometry& g = m.g;
    const int nl = (int) g.n_layers;
    const std::vector<int> devs = where.devs.empty() ? std::vector<int>{Loader::current_device()} : where.devs;
    m.stages.dev = {devs[0]};
    m.stages.end = {nl};
    if (devs.size() == 1) return true;
    const int last_from = nl - 1;   // (the head's card takes a layer at least)
    std::vector<int> ends;
    if (!where.split.empty()) {
        ends = lamina::core::counted_stages(where.split, devs.size(), nl, last_from, err);
        if (ends.empty()) return false;
    } else {
        const SplitBytes b = split_bytes(gm, mtp_file, m, where, devs);
        const auto split_at = [&](int64_t cells) {
            return lamina::core::split_stages(b.cost_at(cells), b.room_at(cells), b.last_at(cells), last_from);
        };
        const auto holds = [&](int64_t c) { return !split_at(c).empty(); };
        const int64_t cells =
            where.ctx > 0 ? where.ctx : std::max(kCellGrain, lamina::core::most_cells(kCellGrain, g.n_ctx, holds));
        ends = split_at(cells);
        if (ends.empty()) {
            uint64_t need = b.last_at(cells);
            for (const uint64_t c : b.cost_at(cells)) need += c;
            std::string rooms;
            for (const uint64_t r : b.room_at(cells)) rooms += (rooms.empty() ? "" : ", ") + gib_text(r);
            err = "the GPUs do not hold the model at a context of " + std::to_string(cells) + " cells (" +
                  gib_text(need) + " in rooms of " + rooms +
                  " GiB): --max-context sets a shorter one, --layer-split the layers each takes, or another GPU";
            return false;
        }
    }
    m.stages.dev.assign(devs.begin(), devs.begin() + (std::ptrdiff_t) ends.size());
    m.stages.end = ends;
    for (size_t i = ends.size(); i < devs.size(); ++i) lamina::core::gpu_reset_unused(devs[i]);   // (the plan's)
    CK(cudaSetDevice(devs[0]));
    return true;
}

/// The file of the MTP block `mtp` asks for (the model's, or its head's opened into `head`), g taking the block's
/// facts; null where none drafts: none asked for, or the model's own block cannot (said); a head's file that cannot
/// ends the load (err)
const lamina::GgufModel* mtp_source(const lamina::GgufModel& gm, const MtpSource& mtp, Geometry& g,
                                    std::unique_ptr<lamina::GgufModel>& head, std::string& err) {
    if (!mtp.want) return nullptr;
    if (!mtp.head.empty()) {
        try {
            head = std::make_unique<lamina::GgufModel>(lamina::GgufModel::open(mtp.head));
        } catch (const std::exception& e) {
            err = mtp.head + ": " + e.what();
            return nullptr;
        }
    }
    if (const std::string why = lamina::core::nemochonk_mtp_problem(gm, head.get(), g); !why.empty()) {
        if (head) err = why;
        else std::fprintf(stderr, "lamina: no drafts: %s\n", why.c_str());
        return nullptr;
    }
    return head ? head.get() : &gm;
}

/// Block l's experts (its prefix's alone in host memory meanwhile) on the current device
bool read_experts(Loader& L, const Geometry& g, int64_t l, Layer& y, std::string& err) {
    const std::string p = lamina::block_prefix(l);
    const bool ok = L.read_ahead([&](const std::string& n) { return n.starts_with(p) && is_experts(n); },
                                 kReadAheadThreads, false, err) &&
                    experts(L, g, l, y, err);
    L.drop_ahead();
    return ok;
}

/// An MTP head's block (its file's, beside the trunk's on the current device): its weights, then its experts
bool head_block(const lamina::GgufModel& head, Model& m, uint64_t& bytes, std::string& err) {
    Loader H(head, m.weights);
    const std::string p = lamina::block_prefix(m.g.n_layers);
    if (!H.read_ahead([&](const std::string& n) { return n.starts_with(p) && !is_experts(n); }, kReadAheadThreads,
                      false, err))
        return false;
    mtp_block(H, m.g, m.mtp);
    if (!H.send("Mistral 5 Nano's MTP head", err)) return false;
    H.drop_ahead();
    if (!read_experts(H, m.g, m.g.n_layers, m.mtp.L, err)) return false;
    bytes += H.bytes;
    return true;
}

}   // namespace

bool load(const std::string& path, Model& m, const Placement& where, const MtpSource& mtp, std::string& err) {
    const auto t0 = Clock::now();
    m.file = std::make_shared<lamina::GgufModel>(lamina::GgufModel::open(path));
    const lamina::GgufModel& gm = *m.file;
    if (err = lamina::core::nemochonk_file_problem(gm); !err.empty()) return false;
    if (err = read_geometry(gm.meta(), m.g); !err.empty()) return false;
    std::unique_ptr<lamina::GgufModel> head;
    const lamina::GgufModel* mtp_file = mtp_source(gm, mtp, m.g, head, err);
    if (!err.empty()) return false;
    m.float_mats = has_float16_matrix(gm) || (head && has_float16_matrix(*head));
    const bool own_mtp = mtp_file == &gm;
    const Geometry& g = m.g;
    if (!plan_stages(gm, mtp_file, m, where, err)) return false;
    const int S = m.stages.count();
    Loader L(gm, m.weights);
    const auto first_pass = [&](const std::string& n) {   // (the MTP block's where it drafts)
        return !is_experts(n) && (own_mtp || lamina::block_layer(n) < g.n_layers);
    };
    if (!L.read_ahead(first_pass, kReadAheadThreads, false, err)) return false;
    std::vector<uint64_t> stage_bytes((size_t) S, 0);
    m.layers.resize((size_t) g.n_layers);
    CK(cudaSetDevice(m.stages.dev[0]));
    const bool pinned = embedding_table(L, m);
    for (int s = 0; s < S; ++s) {   // each stage's layers on its GPU, the last's the head and the MTP block
        CK(cudaSetDevice(m.stages.dev[(size_t) s]));
        const uint64_t before = L.bytes;
        if (s == 0 && !pinned) m.embd = L.mat("token_embd.weight");
        for (int64_t l = m.stages.begin(s); l < m.stages.end[(size_t) s]; ++l) block(L, g, l, m.layers[(size_t) l]);
        if (s + 1 == S) {
            m.head = L.mat("output.weight");
            m.out_norm = L.vec("output_norm.weight");
            m.hc_head = L.vec("hc_head_read.weight");
            if (own_mtp) mtp_block(L, g, m.mtp);
        }
        stage_bytes[(size_t) s] += L.bytes - before;
    }
    m.embd_row = K::iq_row_bytes(m.embd.type, g.n_embd);
    if (!L.send("Mistral 5 Nano's weights", err)) return false;
    L.drop_ahead();
    for (int64_t l = 0; l < g.n_layers + (own_mtp ? 1 : 0); ++l) {   // a layer's experts in host memory at a time
        if (!g.moe(l)) continue;
        const int s = l < g.n_layers ? m.stages.of(l) : S - 1;
        CK(cudaSetDevice(m.stages.dev[(size_t) s]));
        const uint64_t before = L.bytes;
        if (!read_experts(L, g, l, l < g.n_layers ? m.layers[(size_t) l] : m.mtp.L, err)) return false;
        stage_bytes[(size_t) s] += L.bytes - before;
    }
    CK(cudaSetDevice(m.stages.dev.back()));
    uint64_t head_bytes = 0;
    if (head && !head_block(*head, m, head_bytes, err)) return false;
    stage_bytes.back() += head_bytes;
    for (const int64_t id : gm.meta().end_ids()) m.end_ids.push_back((int32_t) id);
    m.gib = (double) (L.bytes + head_bytes) / (double) lamina::kGiB;
    std::fprintf(stderr, "lamina: %s: %.2f GiB on the GPU%s in %.1f s\n", path.c_str(), m.gib, S > 1 ? "s" : "",
                 lamina::core::ms_since(t0) / 1000.0);
    for (int s = 0; S > 1 && s < S; ++s)
        std::fprintf(stderr, "lamina: layers %d-%d on GPU %d, %.2f GiB%s\n", m.stages.begin(s),
                     m.stages.end[(size_t) s] - 1, m.stages.dev[(size_t) s],
                     (double) stage_bytes[(size_t) s] / (double) lamina::kGiB, s + 1 == S ? " with the head" : "");
    if (m.mtp.on())
        std::fprintf(stderr, "lamina: the MTP block drafts%s%s\n", head ? ", from " : " (the model file's)",
                     head ? mtp.head.c_str() : "");
    if (pinned)
        std::fprintf(stderr, "lamina: the embedding in pinned RAM, %.2f GiB\n",
                     (double) m.embd.n_out * (double) m.embd_row / (double) lamina::kGiB);
    return true;
}

}   // namespace lamina::nemochonk
