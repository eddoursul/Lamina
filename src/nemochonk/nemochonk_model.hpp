// src/nemochonk/nemochonk_model.hpp - NemoChonk's model as the engine path holds it (Model): every weight but the
// embedding in VRAM in its GGUF blocks (the matrices for the native MMVQ and llama.cpp's MMQ, F16 and BF16 ones for
// float activations, the norms, the hyper-connections' weights and the router as floats, the routed experts as
// native blobs [up | down]), its layers split over the GPUs; the embedding in pinned RAM the GPU reads (a row a
// token).  nemochonk_load.cpp reads them from the files.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/layer_split.hpp"
#include "lamina/core/weight_arena.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/nemochonk/geometry.hpp"
#include "lamina/nemochonk/kernel_sizes.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lamina::nemochonk {

namespace K = lamina::kernels;
using lamina::core::Mat;
using lamina::core::Placement;
using sizes::kMaxT;

/// A layer part's hyper-connections: its read of the streams (weights [hc]), its write back (the output's weights
/// [hc], the streams' mix [hc][hc]: stream i gets sum_k mix[k + hc i] stream k)
struct Hc {
    const float *read = nullptr, *write = nullptr, *mix = nullptr;
};

/// A trunk layer's weights
struct Layer {
    bool attn = false;   // its mixer: multi-query attention, else the gated DeltaProduct
    Hc hc_attn, hc_ffn;
    const float* hc_moe = nullptr;   // the routed input's read of the streams before the mixer (MoE layers)
    const float *attn_norm = nullptr, *ffn_norm = nullptr, *pre_exp_norm = nullptr;
    Mat wq, wk, wv, wo;   // the mixer's projections (the DeltaProduct's q, its steps' k and v, its output)
    // attention: the indexer's query (after its layer norm), key (layer-normed) and heads' weights
    Mat iq, ik, iw;
    const float *iq_norm = nullptr, *iq_norm_b = nullptr, *ik_norm = nullptr, *ik_norm_b = nullptr;
    // the gated DeltaProduct: its output gate, decay and betas' projections, its conv, its decay's terms, its norm
    Mat wg, alpha, beta;
    const float *conv = nullptr, *ssm_a = nullptr, *dt_b = nullptr, *ssm_norm = nullptr;
    // FFN: the dense MLP's or the shared expert's up and down (relu^2 between)
    Mat up, down;
    // MoE: the router (F32 [n_expert][n_embd]) and its selection bias, the latent's projections and norm, the experts
    const float *router = nullptr, *probs_b = nullptr, *routed_norm = nullptr;
    Mat latent_down, latent_up;
    K::NativeExpertLayout gl;
    uint8_t* experts = nullptr;   // n_expert blobs, `stride` bytes apart
    size_t stride = 0;
    /// its dense matrices (the experts aside); a missing one's d null
    std::array<const Mat*, 14> mats() const {
        return {&wq, &wk, &wv, &wo, &iq, &ik, &iw, &wg, &alpha, &beta, &up, &down, &latent_down, &latent_up};
    }
};

struct Model {
    /// its weights on the GPUs, a range each: the first member, the last to go
    lamina::core::WeightArena weights;
    std::shared_ptr<lamina::GgufModel> file;
    Geometry g;
    std::vector<Layer> layers;   // the trunk's (the file's MTP block is not read)
    // token_embd [n_vocab][n_embd] in embd_host (pinned RAM mapped for the GPU; in VRAM where the host does not pin
    // it), a row embd_row bytes
    Mat embd;
    lamina::core::Mapped<uint8_t> embd_host;
    size_t embd_row = 0;
    Mat head;                          // output [n_vocab][n_embd]
    const float* out_norm = nullptr;   // output_norm
    const float* hc_head = nullptr;    // hc_head_read: the head's read of the streams
    std::vector<int32_t> end_ids;      // the tokens an answer ends with
    double gib = 0;                    // the weights' GiB on the GPUs
    // the layer split: the last stage holds the head and the final norm
    lamina::core::Stages stages;
};

/// The model's file at `path` into `m`, its layers on `where`'s GPUs: false, with the reason in `err`
bool load(const std::string& path, Model& m, const Placement& where, std::string& err);

}   // namespace lamina::nemochonk
