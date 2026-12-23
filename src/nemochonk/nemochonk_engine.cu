// src/nemochonk/nemochonk_engine.cu - the NemoChonk engine's methods that launch kernels: a forward's parts on a
// card, the hand-off of the streams between cards, the head, the MTP block, a verify window's commit.  The host's:
// nemochonk_engine.cpp.
#include "nemochonk_engine.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/run_owned.hpp"
#include "lamina/kernels/expert_groups.cuh"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/launch.hpp"
#include "lamina/kernels/route.cuh"
#include "lamina/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>

#include "nemochonk_kernels.cuh"

namespace lamina::nemochonk {

namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) lamina::kernels::cuda_failed("%s: %s", what, cudaGetErrorString(e));
}

}   // namespace

void Engine::kernels_setup(int heads, int n_embd) {
    CK(cudaFuncSetAttribute(nck::k_hc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) nck::hc_smem(n_embd, 2)));
    CK(cudaFuncSetAttribute(nck::k_layer_norm, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            (int) nck::layer_norm_smem(n_embd)));
    CK(cudaFuncSetAttribute(nck::k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) nck::attn_smem(heads)));
}

int Engine::score_grid(int64_t cells) {
    int dev = 0, sms = 0, per_sm = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, nck::k_scores<nck::kScoreRows>, nck::kScoreCells, 0));
    return (int) std::clamp<int64_t>(nck::blocks(cells, nck::kScoreCells), 1, (int64_t) sms * std::max(1, per_sm));
}

void Engine::put_tokens(const int32_t* toks, int T) {
    each_card([&](int) { tok_stage.put(pos0, pos, toks, T, st); });
}

void Engine::attention(const Layer& L, const AttnCells& c, const int32_t* p0, int64_t at, int T) {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd, H = (int) g.n_head, IH = (int) g.idx_heads, K = (int) g.idx_top_k;
    quant(x, N, T);
    mm_group({{L.wq, aq}, {L.wk, ak}, {L.wv, av}, {L.ik, ikr}, {L.iw, iw}}, T);
    const nck::Cells nc{c.k, c.v, c.ik, m->kv_q8};
    nck::k_put_cells<<<T, nck::kIdxDim, 0, st>>>(ak, av, ikr, L.ik_norm, L.ik_norm_b, g.eps_ln, nc, p0);
    check("k_put_cells");
    const bool picked = picks_at(at, T);
    if (picked) {
        nck::k_layer_norm<<<T, nck::layer_norm_threads(T), nck::layer_norm_smem(N), st>>>(x, L.iq_norm, L.iq_norm_b,
                                                                                          xln, N, g.eps_ln);
        quant(xln, N, T);
        mm(L.iq, iq, T);
        const float wscale = 1.0f / std::sqrt((float) (g.idx_dim * IH));
        for (int r0 = 0; r0 < T; r0 += score_rows) {
            const int nr = std::min(score_rows, T - r0);
            const auto score = [&](auto rows) {
                constexpr int R = decltype(rows)::value;
                nck::k_scores<R><<<dim3(score_blocks, (nr + R - 1) / R), nck::kScoreCells, 0, st>>>(
                    iq, iw, IH, c.ik, p0, K, r0, nr, wscale, scores, (size_t) ctx);
            };
            if (nr == 1) score(std::integral_constant<int, 1>{});
            else if (nr == 2) score(std::integral_constant<int, 2>{});
            else if (nr <= 4) score(std::integral_constant<int, 4>{});
            else score(std::integral_constant<int, nck::kScoreRows>{});
            nck::k_select<<<nr, nck::kSelectThreads, 0, st>>>(scores, (size_t) ctx, p0, K, r0, sel);
        }
        check("k_scores / k_select");
    }
    // a window's rows split over blocks of kAttnPer cells (their partials combined), as many as the most cells a row
    // attends take (the position's own: empty); a prompt chunk's a block a row (a row attends k cells at most)
    const bool window = T <= kMaxT;
    const int parts = window ? attn_parts : 1, per = window ? kAttnPer : K;
    const float scale = 1.0f / std::sqrt((float) g.head_dim);
    nck::k_attn<<<dim3(parts, T), nck::kAttnThreads, nck::attn_smem(H), st>>>(aq, nc, picked ? sel : nullptr, K, p0, H,
                                                                              scale, per, att, pm, pl, pacc);
    check("k_attn");
    if (parts > 1) {
        nck::k_attn_combine<<<dim3(H, T), nck::kHeadDim, 0, st>>>(pm, pl, pacc, parts, H, att);
        check("k_attn_combine");
    }
    quant(att, (int) g.q_width(), T);
    mm(L.wo, o, T);
}

void Engine::deltaproduct(size_t li, int T) {
    const Geometry& g = m->g;
    const Layer& L = m->layers[li];
    const int N = (int) g.n_embd, H = (int) g.ssm_heads;
    // (a verify window's inputs into the layer's own buffers, its kept rows replayed from them: commit_part)
    const GdpWindow w = verifying ? wins[li] : GdpWindow{gq, gk, gv, gmix, ga, gb};
    quant(x, N, T);
    mm_group({{L.wq, w.q}, {L.wk, w.k}, {L.wv, w.v}, {L.wg, gz}, {L.alpha, w.a}, {L.beta, w.b}}, T);
    const GdpState& s = states[li];
    const nck::ConvIn in{w.q, w.k, w.v, L.wq.n_out, L.wk.n_out, L.wv.n_out};
    const int C = (int) g.ssm_channels();
    const int per = T > kMaxT ? nck::kConvRows : 1;
    nck::k_gdp_conv<<<dim3(nck::blocks(C, nck::kConvThreads), nck::blocks(T, per)), nck::kConvThreads, 0, st>>>(
        in, L.conv, s.conv, w.mix, lamina::nemochonk::kL2Eps, T, per);
    if (!verifying) nck::k_gdp_conv_state<<<nck::blocks(C), nck::kThreads, 0, st>>>(in, s.conv, T);
    const nck::GdpGates gates{w.a, w.b, L.dt_b, L.ssm_a, g.decay_min};
    nck::k_gdp_scan<<<dim3(H, nck::kSsmV / nck::kGdpCols), nck::kGdpScanThreads, 0, st>>>(s.s, w.mix, C, gates, H, gy,
                                                                                          T, !verifying);
    nck::k_gdp_norm<<<dim3(H, T), nck::kSsmV, 0, st>>>(gy, gz, L.ssm_norm, g.eps, H);
    check("deltaproduct");
    quant(gy, (int) g.ssm_inner, T);
    mm(L.wo, o, T);
}

void Engine::mlp_down(const Mat& down, int T) {
    const int64_t n = (int64_t) T * down.n_in;
    nck::k_relu2<<<nck::blocks(n), nck::kThreads, 0, st>>>(fu, n);
    quant(fu, down.n_in, T);
    mm(down, o, T);
}

void Engine::mlp(const Layer& L, int T) {
    quant(x, L.up.n_in, T);
    mm(L.up, fu, T);
    mlp_down(L.down, T);
}

void Engine::experts_rows(const Layer& L, int li, int r0, int T) {
    const Geometry& g = m->g;
    const int Kp = (int) g.top_k, LT = (int) g.n_latent, n_ent = T * Kp;
    const int32_t* rid = ids + (size_t) r0 * Kp;
    float* const rows = erows + (size_t) r0 * Kp * LT;
    const auto group = [&](auto held, const int32_t* cell, const uint8_t* blobs) {   // (held: those with a cell alone)
        constexpr bool HY = decltype(held)::value;
        if (g.n_expert <= K::kGroupScanExperts && n_ent <= K::kGroupScanEntries)
            K::group_scan<HY><<<1, K::kGroupScanExperts, 0, st>>>(rid, n_ent, Kp, (int) g.n_expert, cell, blobs,
                                                                  L.ex.stride, grp_ptr, grp_start, n_groups, ent_dst,
                                                                  ent_tok);
        else
            K::group_serial<1024, HY><<<1, K::kGroupScanExperts, 0, st>>>(rid, n_ent, Kp, (int) g.n_expert, cell, blobs,
                                                                          L.ex.stride, grp_ptr, grp_start, n_groups,
                                                                          ent_dst, ent_tok);
    };
    quant(lat + (size_t) r0 * LT, LT, T);
    const auto grouped = [&](const unsigned long long* blobs) {
        K::native_expert_grouped(L.gl, blobs, grp_start, n_groups, ent_dst, ent_tok,
                                 std::min<int64_t>(n_ent, g.n_expert), n_ent, pr.xq,
                                 (int64_t) (LT / 32) * lamina::kQ8_1Bytes, escr, rows, st);
    };
    if (!ram.split(li)) {
        group(std::false_type{}, nullptr, L.ex.card);
        grouped(grp_ptr);
        return;
    }
    group(std::true_type{}, ram.slots(li), L.ex.card);
    grouped(grp_ptr);
    if (ram.cpu()) {
        ram.merge(li, rid, rows, T);
        return;
    }
    group(std::true_type{}, ram.ram_cells(li), L.ex.ram);   // those in RAM on the card too, their blobs into VRAM first
    grouped(ram.stage(li, grp_ptr, n_groups));
}

void Engine::experts_mmq(const Layer& L, int li, int T) {
    const Geometry& g = m->g;
    const int LT = (int) g.n_latent, E = (int) g.n_expert, Kp = (int) g.top_k, FE = (int) L.gl.n_ff, n_ent = T * Kp;
    const lamina::core::ChunkOrder* const c = ram.split(li) ? ram.plan_chunk(li, ids, n_ent) : nullptr;
    // the entries sorted by expert, MMQ's tiles laid out from the bounds on the device where every expert is there (no
    // wait for the host, so a layer split's cards run a prompt's chunks at once)
    CK(K::sort_entries(ids, n_ent, Kp, E, rcnt, rcur, rbounds, rmax, ent_dst, ent_tok, rinv, st));
    // up of each expert's rows, relu^2, down into the sorted rows (k_moe_sum reads them through rinv)
    MMQ::quantize_scatter(lat, rinv, pr.mq_x, L.gl.gu_type, LT, LT, T, Kp, st);
    MMQ::Product up;
    up.w = L.ex.card;
    up.type = L.gl.gu_type;
    up.w_rows = FE;
    up.w_cols = LT;
    up.expert_bytes = L.ex.stride;
    up.n = E;
    up.xq = pr.mq_x;
    up.bounds = rbounds;
    up.bounds_h = c ? c->bounds.data() : nullptr;
    up.ids = ident;
    up.ids_rows = ident_rows;
    up.total_rows = n_ent;
    up.max_rows = c ? c->max_rows : T;           // (a token picks an expert once)
    up.opt_rows = c ? 0 : (n_ent + E - 1) / E;   // the tile width for an expert's mean rows, as llama.cpp's launches
    up.dst = mq_u;
    up.ld_dst = FE;
    const bool direct = MMQ::relu2_quantizes(L.gl.d_type);
    const auto relu2 = [&](int64_t row, int64_t rows) {
        float* const u = mq_u + row * FE;
        if (direct) MMQ::relu2_quantize(u, mq_hq, L.gl.d_type, rows, FE, kReluClamp, nullptr, st);
        else nck::k_relu2<<<nck::blocks(rows * FE), nck::kThreads, 0, st>>>(u, rows * FE);
    };
    const MMQ::Context::Down down{L.gl.down_off, L.gl.d_type, direct ? nullptr : mq_u, mq_hq, erows, false, direct};
    if (!ram.split(li)) pr.mctx->run_all(up, E, nullptr, down, relu2, st);
    else if (c == nullptr)
        ram.run_streamed(li, [&](const uint8_t* rest) { pr.mctx->run_all(up, L.ex.on_card, rest, down, relu2, st); });
    else
        ram.run_chunk(li, lat, ent_tok, erows, [&](const uint8_t* w, int first, int n) {
            pr.mctx->run_part(up, w, first, n, down, rrel, relu2, st);
        });
}

void Engine::moe(const Layer& L, int li, int T) {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd, E = (int) g.n_expert, Kp = (int) g.top_k, LT = (int) g.n_latent;
    // the shared expert on the streams after the mixer, the routed input's latent beside its up: both are ready
    pr.mm_pair({L.up, fu}, x, {L.latent_down, lat}, xr, T, st);
    const bool chunk = T > kMaxT;
    if (chunk) {
        K::Gemm32 r;
        r.x = xr;
        r.w = L.router;
        r.y = lg_r;
        r.T = T;
        r.N = E;
        r.K = N;
        K::gemm32(r, pr.gscr, st);
    } else {
        constexpr int kRows = nck::kThreads / 32;
        K::k_gemv_f32<<<dim3((unsigned) ((E + kRows - 1) / kRows), T), nck::kThreads, 0, st>>>(L.router, xr, lg_r, N, E,
                                                                                               1.f);
    }
    K::k_route_w<<<(unsigned) ((T + K::kRouteBlock / 32 - 1) / (K::kRouteBlock / 32)), K::kRouteBlock, 0, st>>>(
        lg_r, L.probs_b, E, Kp, g.w_norm, g.w_scale, T, ids, ewts, g.bias_on_logits);
    check("router");
    if (ram.split(li) && !chunk) ram.publish(li, ids, lat, T);   // (the CPU's experts beside the shared one)
    mlp_down(L.down, T);
    if (chunk && use_mmq) experts_mmq(L, li, T);
    else
        for (int r0 = 0; r0 < T; r0 += kMaxT) {
            const int n = std::min(kMaxT, T - r0);
            if (ram.split(li) && chunk) ram.publish(li, ids + (size_t) r0 * Kp, lat + (size_t) r0 * LT, n);
            experts_rows(L, li, r0, n);
        }
    K::k_moe_sum<<<dim3(nck::blocks(LT), T), nck::kThreads, 0, st>>>(erows, ewts, lsum, Kp, LT,
                                                                     chunk && use_mmq ? rinv : nullptr);
    nck::k_rms<<<T, nck::kThreads, 0, st>>>(lsum, L.routed_norm, lsum, LT, g.eps);
    check("experts");
    quant(lsum, LT, T);
    mm(L.latent_up, o2, T);
}

void Engine::head(const float* rows, int n) {
    const Geometry& g = m->g;
    quant(rows, (int) g.n_embd, n);
    mm(m->head, logits, n);
    K::argmax_rows(logits, n, (int) g.n_vocab, argmax_scratch, pick, st);
}

void Engine::commit_part(int n) {
    const Geometry& g = m->g;
    const int H = (int) g.ssm_heads, C = (int) g.ssm_channels();
    for (int li = m->stages.begin(cur); li < m->stages.end[(size_t) cur]; ++li) {
        const Layer& L = m->layers[(size_t) li];
        if (L.attn) continue;
        const GdpWindow& w = wins[(size_t) li];
        const GdpState& s = states[(size_t) li];
        const nck::ConvIn in{w.q, w.k, w.v, L.wq.n_out, L.wk.n_out, L.wv.n_out};
        nck::k_gdp_conv_state<<<nck::blocks(C), nck::kThreads, 0, st>>>(in, s.conv, n);
        const nck::GdpGates gates{w.a, w.b, L.dt_b, L.ssm_a, g.decay_min};
        nck::k_gdp_scan<<<dim3(H, nck::kSsmV / nck::kGdpCols), nck::kGdpScanThreads, 0, st>>>(s.s, w.mix, C, gates, H,
                                                                                              nullptr, n, true);
    }
    check("commit");
}

void Engine::mtp_body(const int32_t* p0, int64_t at, int R, const float* h0, int nh, const float* h1, bool head_on) {
    const Geometry& g = m->g;
    const Mtp& M = m->mtp;
    const Layer& L = M.L;
    const int N = (int) g.n_embd;
    const int64_t n = (int64_t) R * N;
    // x = eh_proj [rms(e) enorm | rms(h) hnorm]; the attention's input rms(x) attn_norm, the routed rms(x) pre_exp_norm
    K::iq_embed_rows(m->embd.type, m->embd.d, m->embd_row, g.n_vocab, p0 + 1, R, N, x, st);
    picture_rows(x, R);   // (a prompt chunk's rows: mtp_after's)
    nck::k_mtp_in<<<R, nck::kThreads, 0, st>>>(x, h0, nh, h1, M.enorm, M.hnorm, mcat, N, g.eps);
    quant(mcat, 2 * N, R);
    mm(M.eh_proj, mx, R);
    nck::k_rms<<<R, nck::kThreads, 0, st>>>(mx, L.attn_norm, x, N, g.eps);
    if (L.pre_exp_norm) nck::k_rms<<<R, nck::kThreads, 0, st>>>(mx, L.pre_exp_norm, xr, N, g.eps);
    attention(L, cells.back(), p0, at, R);
    // r = x + attention; out = r + moe(rms(r) ffn_norm, the routed input), into mx
    nck::k_add<<<nck::blocks(n), nck::kThreads, 0, st>>>(mx, o, nullptr, n);
    nck::k_rms<<<R, nck::kThreads, 0, st>>>(mx, L.ffn_norm, x, N, g.eps);
    if (!L.pre_exp_norm) nck::k_rms<<<R, nck::kThreads, 0, st>>>(mx, L.ffn_norm, xr, N, g.eps);
    moe(L, -1, R);
    nck::k_add<<<nck::blocks(n), nck::kThreads, 0, st>>>(mx, o, o2, n);
    check("mtp");
    if (!head_on) return;
    nck::k_rms<<<1, nck::kThreads, 0, st>>>(mx + (size_t) (R - 1) * N, M.shnorm, hseed, N, g.eps);
    draft_head();
}

void Engine::draft_head() {
    const bool floor = draft_min_p > 0.f;
    if (vocab.wide()) {
        head(hseed, 1);
        if (floor) K::row_top_prob_split(logits, 1, (int) m->g.n_vocab, pick, pick_prob, prob_scratch, st);
        return;
    }
    quant(hseed, (int) m->g.n_embd, 1);
    Mat first = m->head;   // (its first rows: the matrix is row-major, so they are its first bytes)
    first.n_out = vocab.n;
    mm(first, logits, 1);
    const bool tail = dtail.rows.d != nullptr;
    if (tail) mm(dtail.rows, logits + vocab.n, 1);
    const int width = (int) vocab.n + (tail ? (int) dtail.rows.n_out : 0);
    K::argmax_rows(logits, 1, width, argmax_scratch, pick, st);
    if (floor) K::row_top_prob_split(logits, 1, width, pick, pick_prob, prob_scratch, st);   // (the pick in the row)
    if (tail) K::pick_tail(pick, vocab.n, dtail.ids, st);
}

void Engine::mtp_after(int T) {
    const int N = (int) m->g.n_embd;
    mtp_body(pos0, pos, T, hpend, 1, hfin, false);
    CK(cudaMemcpyAsync(hpend, hfin + (size_t) (T - 1) * N, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, st));
}

void Engine::mtp_rows(int64_t at, int R, bool chained) {
    const auto body = [&] { mtp_body(mpos0, at, R, chained ? hseed : hpend, R, nullptr, true); };
    if (use_graphs)
        lamina::core::graph_launch(
            st, gm[chained ? 1 : 0][picks_at(at, R) ? 1 : 0][vocab.wide() ? 1 : 0][draft_min_p > 0.f ? 1 : 0][R], body);
    else body();
}

void Engine::part_body(int T, int heads) {
    const Geometry& g = m->g;
    const int N = (int) g.n_embd;
    if (cur == 0) {   // the embedding's rows as every stream
        K::iq_embed_rows(m->embd.type, m->embd.d, m->embd_row, g.n_vocab, pos0 + 1, T, N, x, st);
        picture_rows(x, T);
        const int64_t n = (int64_t) T * N;
        nck::k_streams<<<nck::blocks(n), nck::kThreads, 0, st>>>(x, hs, N, T);
    }
    nck::HcWrite pend;   // the last part's write, applied with the next part's read
    auto hc = [&](nck::HcRead r0, nck::HcRead r1) {
        const int reads = (r0.out ? 1 : 0) + (r1.out ? 1 : 0);
        nck::k_hc<<<T, nck::kRowThreads, nck::hc_smem(N, reads), st>>>(hs, N, pend, r0, r1, g.eps);
        check("k_hc");
        pend = {};
    };
    for (int li = m->stages.begin(cur); li < m->stages.end[(size_t) cur]; ++li) {
        const Layer& L = m->layers[(size_t) li];
        hc({L.hc_attn.read, L.attn_norm, x}, g.moe(li) ? nck::HcRead{L.hc_moe, L.pre_exp_norm, xr} : nck::HcRead{});
        if (L.attn) attention(L, cells[(size_t) li], pos0, pos, T);
        else deltaproduct((size_t) li, T);
        pend = {L.hc_attn.mix, L.hc_attn.write, o};
        if (!g.has_ffn(li)) continue;
        hc({L.hc_ffn.read, L.ffn_norm, x}, {});
        if (g.moe(li)) moe(L, li, T);
        else mlp(L, T);
        pend = {L.hc_ffn.mix, L.hc_ffn.write, o, g.moe(li) ? o2 : nullptr};
    }
    if (!last_card()) {
        hc({}, {});   // (the last write, before the hand-off)
        return;
    }
    if (heads == 0 && !mtp()) return;   // (the streams are the forward's alone; the MTP block reads every row's)
    hc({m->hc_head, m->out_norm, hfin}, {});
    if (heads > 0) head(hfin + (size_t) (T - heads) * N, heads);
}

void Engine::picture_rows(float* rows, int T) {
    if (map_on) K::put_rows<<<T, nck::kThreads, 0, st>>>(rows, d_img, d_map, (int) m->g.n_embd);
}

void Engine::forward_part(int T, int heads) {
    // a window's every row's logits through a graph (a graph each: the rows, whether the indexer picks), else eagerly
    // (a chunk with a picture's rows too)
    if (use_graphs && T <= kMaxT && heads == T && !map_on) {
        lamina::core::graph_launch(st, gx[verifying ? 1 : 0][picks(T) ? 1 : 0][T], [&] { part_body(T, heads); });
        ram.serve(cur, T);
        return;
    }
    part_body(T, heads);
}

void Engine::forward(int T, int heads, bool verify) {
    verifying = verify;
    for (int s = 0; s < n_cards(); ++s) {
        use_card(s);
        forward_part(T, heads);
        if (s + 1 < n_cards()) hand(s + 1, T);
    }
    verifying = false;
}

}   // namespace lamina::nemochonk
