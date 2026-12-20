// src/nemochonk/nemochonk_engine.hpp - the engine path of NemoChonk (GGUF architecture nemochonk: Mistral 5 Nano
// Preview), a driver of its own built from the engine's kernels and src/nemochonk/nemochonk_kernels.cuh:
//
//   * the model as lamina/nemochonk/geometry.hpp reads it (llama.cpp's src/models/nemochonk.cpp is the reference);
//     every weight but the embedding in VRAM in its GGUF blocks: the products on the native MMVQ (a decode or verify
//     window: q8_1 activations) and on llama.cpp's MMQ (a prompt chunk), F16 and BF16 matrices on float activations
//     (prefill/products.hpp); the routed experts as native blobs [up | down], grouped per expert in a window, sorted by
//     expert for MMQ in a prompt chunk;
//   * a layer split: each GPU its stage's layers, their cells, states and buffers of its own (a Card), the residual
//     streams handed from one to the next by a peer copy; the last holds the head;
//   * T rows at consecutive positions through every layer: the streams read and written by each layer's parts (a
//     pending write applied with the next part's read); the attention layers' K, V and indexer keys in cells by
//     position, a row's queries over its cells, or over the indexer's top-k of them once it sees more; the gated
//     DeltaProduct's conv and recurrent state carried from one forward to the next; the latent experts beside the
//     shared one;
//   * generate mode: --tokens IDS [--n N] [--force IDS] [--dump-full-logits F] (parity runs against llama.cpp);
//     --serve: lamina's engine protocol with its conversation cache (lamina/program/split_serve.hpp).
// The engine's methods: nemochonk_engine.cu holds those that launch kernels (it alone includes the kernel header),
// nemochonk_engine.cpp the host's; the model and its loading: nemochonk_model.hpp, nemochonk_load.cpp; the command
// line: nemochonk_serve.cpp.
#pragma once

#include "nemochonk_model.hpp"

#include "lamina/artifact/model_family.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/core/split_cards.hpp"
#include "lamina/core/token_stage.hpp"
#include "lamina/kernels/gemm.hpp"
#include "lamina/nemochonk/engine.hpp"
#include "lamina/nemochonk/split.hpp"
#include "lamina/prefill/moe_mmq.hpp"
#include "lamina/prefill/products.hpp"
#include "lamina/program/head_sampler.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace lamina::nemochonk {

namespace MMQ = lamina::prefill::mmq;
using Clock = std::chrono::steady_clock;
#define CK(x) LAMINA_CK(x)

/// An attention block's cells on its card: K and V [cap][head_dim], the indexer's keys [cap][idx_dim], all F16
struct AttnCells {
    __half *k = nullptr, *v = nullptr, *ik = nullptr;
};
/// A DeltaProduct layer's state on its card: the recurrence [heads][state][values] and the conv's last rows
/// [ssm_conv - 1][channels]
struct GdpState {
    float *s = nullptr, *conv = nullptr;
};

constexpr int kAttnPer = 256;   // a decode block's cells of a row's (k_attn's split)

/// What a forward works with on one GPU: its stream, its rows' buffers ([tmax] rows), its products' and attention's
/// scratch.  One GPU: the engine's own; a layer split: a card a stage (Engine::cards), the one the engine works on
/// swapped into it (use_card).  The last card's alone: the logits and the picks.
struct Card {
    int dev = 0;
    cudaStream_t st = nullptr;
    cudaEvent_t ev = nullptr;   // a layer split: the point a hand-off waits for
    lamina::prefill::Products pr;

    // ---- the rows: the streams [T][hc][n_embd], a part's input and output, the routed input
    float *hs = nullptr, *x = nullptr, *xr = nullptr, *o = nullptr, *o2 = nullptr, *hfin = nullptr;
    // attention: q, k, v, the heads' output; the indexer's query input (layer-normed), query, key and heads' weights
    float *aq = nullptr, *ak = nullptr, *av = nullptr, *att = nullptr, *xln = nullptr, *iq = nullptr, *ikr = nullptr,
          *iw = nullptr;
    // the DeltaProduct: q, the steps' k and v, the output gate, the decay's and betas' inputs, the conv's output, y
    float *gq = nullptr, *gk = nullptr, *gv = nullptr, *gz = nullptr, *ga = nullptr, *gb = nullptr, *gmix = nullptr,
          *gy = nullptr;
    // FFN: the MLP's hidden rows; MoE: the latent, its experts' sum, the router's logits, the entries' rows and weights
    float *fu = nullptr, *lat = nullptr, *lsum = nullptr, *lg_r = nullptr, *erows = nullptr, *ewts = nullptr;
    int32_t* ids = nullptr;
    unsigned long long* grp_ptr = nullptr;
    int32_t *grp_start = nullptr, *n_groups = nullptr, *ent_dst = nullptr, *ent_tok = nullptr;
    void* escr = nullptr;   // the grouped experts' scratch
    // the indexer's scores [Engine::score_rows][ctx] and picks [tmax][top_k]; the decode attention's partials
    float* scores = nullptr;
    int32_t* sel = nullptr;
    float *pm = nullptr, *pl = nullptr, *pacc = nullptr;
    int score_blocks = 1;      // k_scores' blocks a row: the context's tiles, a full wave of the card at most
    int32_t* pos0 = nullptr;   // [0] the position, [1..] the tokens
    lamina::core::TokenStage tok_stage;   // their pinned staging
    // the head (the last card's)
    float* logits = nullptr;
    int32_t* pick = nullptr;
    void* argmax_scratch = nullptr;
    // a prompt chunk's experts on MMQ: the entries sorted by expert (expert_groups.cuh's sort_entries), MMQ's row
    // map, their up and hidden rows
    int32_t *rcnt = nullptr, *rcur = nullptr, *rbounds = nullptr, *rmax = nullptr, *ident = nullptr, *rinv = nullptr;
    int64_t ident_rows = 0;
    float *mq_u = nullptr, *mq_h = nullptr;
    void* mq_hq = nullptr;
    cudaGraphExec_t gx[2][kMaxT + 1] = {};   // a window's part: [the indexer picks][rows]
};

struct Engine : Card, lamina::core::SplitCards<Engine, Card> {
    // what lamina/program/split_serve.hpp's templates read: the family, a window's rows, the cells the state goes back
    // without a checkpoint (none: the DeltaProduct layers' state goes back by checkpoints alone), drafts, pictures
    static constexpr ModelFamily kFamily = ModelFamily::NemoChonk;
    static constexpr int kWindow = kMaxT;
    static constexpr int64_t kRewind = 0;
    static constexpr bool kDrafts = false, kPictures = false;
    int drafts = 0;
    const Model* m = nullptr;
    int64_t ctx = 0;                // the attention layers' cells
    int tmax = kMaxT;               // rows a forward takes: a prompt chunk's, at least a window's
    int score_rows = 0;             // the rows of the indexer's scores a card holds at once
    int attn_parts = 1;             // a window's attention blocks a row: the most cells a row attends, kAttnPer a block
    bool use_graphs = true;         // windows through CUDA graphs
    int64_t pos = 0;                // cells holding a processed token
    std::vector<int32_t> seq;       // the tokens in the state, in order
    bool use_mmq = false;           // a prompt chunk's products and experts on MMQ
    std::vector<AttnCells> cells;   // an attention block's (else empty)
    std::vector<GdpState> states;   // a DeltaProduct layer's (else empty)

    // ---- a layer split (SplitCards): the current card's streams' T rows to card `to`'s
    void hand(int to, int T) {
        hand_off(to, cards[(size_t) to].hs, hs, (size_t) T * m->g.hc * m->g.n_embd * sizeof(float));
    }

    /// The buffers, cells and states on each card for `max_ctx` cells (0: what every card's free VRAM above its
    /// `reserve` holds, up to the trained context) and prompt chunks of `prefill` rows (kMaxT or fewer: the decode's
    /// forwards)
    void init(Model& model, int64_t max_ctx, int prefill, const std::vector<uint64_t>& reserve);
    /// The VRAM a card's part of the engine takes beside its weights, cells and states at a prompt chunk of `rows`
    /// and `ctx` cells (nemochonk_load.cpp's plan)
    static uint64_t card_bytes(const Model& m, int rows, int64_t ctx);
    /// The kernels' launch settings on the current device (k_attn's shared memory for `heads`)
    static void kernels_setup(int heads);
    /// k_scores' blocks a row on the current device over `cells`
    static int score_grid(int64_t cells);
    /// The buffers a forward of T rows takes, each through take(buffer, count) (core/row_buffers.hpp's passes)
    template <class Take> void row_buffers(int T, int64_t cells, Take& take);
    void reset();   // a fresh sequence: the states zeroed

    /// The rows' tokens and position on the device (pinned staging)
    void put_tokens(const int32_t* toks, int T);
    /// T <= tmax rows (put_tokens' tokens) at the position `pos` through every layer; the last `heads` rows' logits
    /// in `logits` and their greedy picks in `pick` (the last card's, current after).  The position does not move.
    void forward(int T, int heads);
    /// The current card's part of it: its layers (forward_part: through a graph where it takes one)
    void forward_part(int T, int heads);
    void part_body(int T, int heads);
    /// A forward of T rows at the position picks cells by the indexer: a row sees more than its top-k
    bool picks(int T) const { return pos + T > m->g.idx_top_k; }
    void advance(int T) { pos += T; }
    /// The tokens at the position, in forwards of up to tmax rows; the last row's logits stay.  on_chunk(done) after
    /// each forward is queued, false: the read ends there (the tokens read are returned).  The forwards are not
    /// waited for in between: a layer split's cards run consecutive ones at once.
    int64_t feed(const int32_t* toks, int64_t n, const std::function<bool(int64_t)>& on_chunk = nullptr);
    /// Logits row r (host)
    void host_logits(int r, std::vector<float>& out);
    /// The greedy picks of the last forward's head rows (host)
    void host_picks(int n, int32_t* out);
    /// One token at the position through the model: its logits in row 0
    void step(int32_t t);

    // ---- sampling (the last card's)
    lamina::program::HeadSampler sampler{kMaxT};
    lamina::program::BiasRow logit_bias;
    /// The next token by a request's chain from logits row r
    int32_t pick_next(const lamina::kernels::SamplerParams& sp, int r, const std::vector<int32_t>& hist);

    // ---- the state the conversation cache keeps beside the cells: each DeltaProduct layer's recurrence and conv
    // rows, then a prompt end's logits
    uint64_t state_bytes() const;
    bool state_out(uint8_t* host);
    bool state_in(int64_t p, const uint8_t* host);
    /// The states to or from `host` in state_bytes' layout, queued on each card's stream: the end of them in `host`
    uint8_t* states_copy(uint8_t* host, bool to_host);
    /// The attention blocks' cells: a copy of cells [lo, held) holds each block's K, V and indexer keys in turn
    uint64_t kv_bytes(int64_t cells) const;
    bool kv_range(int64_t lo, int64_t hi, int64_t held, uint8_t* host, bool to_host);
    void kv_pack(int64_t lo, int64_t hi, const uint8_t* copy, int64_t held, uint8_t* out) const;
    const std::vector<float>* end_logits = nullptr;   // a prompt's end's logits, which its checkpoint keeps
    bool logits_held = false;                         // the state brought back held them ...
    std::vector<float> held_logits;                   // ... these

    // ---- the forward's parts (the current card's rows)
    void attention(size_t li, int T);
    void deltaproduct(size_t li, int T);
    void mlp(const Mat& up, const Mat& down, const float* in, float* out, int T);
    void moe(const Layer& L, int T);
    /// The experts of rows r0 .. r0 + T - 1 (T <= kMaxT): grouped by expert on the native kernels, into erows
    void experts_rows(const Layer& L, int r0, int T);
    /// A prompt chunk's experts on MMQ: the entries sorted by expert, up and down a launch each, into erows
    void experts_mmq(const Layer& L, int T);
    void head(int T, int heads);
    /// The current card's products: their input, then out [T][w.n_out] = w . it
    void quant(const float* in, int n, int T) { pr.quant(in, n, T, st); }
    void mm(const Mat& w, float* out, int T) { pr.mm(w, out, T, st); }
};

}   // namespace lamina::nemochonk
