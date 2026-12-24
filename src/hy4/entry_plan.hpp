// src/hy4/prompt_plan.hpp - the prompt path's plan of a layer's routed entries (host only).  An entry is a token's pick
// of an expert, numbered in pick order (entry e: token e / top_k).  Each GPU runs groups of experts of consecutive
// blobs whose entries (up to kPlanEntries) make one matrix product, and then sums a group's rows into its tokens: a
// run of rows a token, in pick order.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace lamina::hy4 {

constexpr int kPlanEntries = 4096;   // a group's entries at most

struct PlanGroup {
    const uint8_t* w = nullptr;   // the first expert's blob on its GPU
    int n = 0, n_ent = 0, max_rows = 0, n_runs = 0;
    int o_bounds = 0, o_tok = 0, o_rtok = 0, o_rstart = 0, o_rent = 0, o_rw = 0;   // into the plan (int32)
    int first = 0;   // its entries' place in EntryPlan's order
};
struct PlanBatch {   // the streamer's experts copied into one staging buffer, and its groups
    std::vector<int32_t> experts;
    int g0 = 0, g1 = 0;
};
struct DevPlan {
    std::vector<int32_t> P;          // what the kernels read: each group's bounds, tokens and runs
    std::vector<PlanGroup> groups;   // the batches' groups first, then the slots'
    std::vector<PlanBatch> batches;
    int n_slot_groups = 0;
};

/// A layer's plans, a DevPlan a GPU; its vectors keep their memory from layer to layer.  begin(), then add_groups()
/// for every GPU's experts, then order().
class EntryPlan {
public:
    std::vector<DevPlan> plans;

    void begin(size_t gpus, int n_entries) {
        plans.resize(gpus);
        for (DevPlan& dp : plans) {
            dp.P.clear();
            dp.groups.clear();
            dp.batches.clear();
            dp.n_slot_groups = 0;
        }
        place_.assign((size_t) n_entries, {-1, 0});
        next_.clear();
        planned_ = 0;
    }

    /// GPU `gpu`'s groups over (blob index, its expert's entries in pick order), ascending by blob, the blobs `stride`
    /// apart from `blob0`; an expert's entries past a full group begin the next one
    void add_groups(size_t gpu, const uint8_t* blob0, size_t stride, int top_k,
                    const std::vector<std::pair<int, const std::vector<int32_t>*>>& experts) {
        DevPlan& dp = plans[gpu];
        std::vector<int32_t>& P = dp.P;
        size_t i = 0, off = 0;
        while (i < experts.size()) {
            ents_.clear();
            cnt_.clear();
            const int first_blob = experts[i].first;
            while (i < experts.size() && (int) ents_.size() < kPlanEntries) {
                const std::vector<int32_t>& v = *experts[i].second;
                const size_t take = std::min((size_t) kPlanEntries - ents_.size(), v.size() - off);
                cnt_.resize((size_t) (experts[i].first - first_blob + 1), 0);
                cnt_.back() += (int32_t) take;
                ents_.insert(ents_.end(), v.begin() + (ptrdiff_t) off, v.begin() + (ptrdiff_t) (off + take));
                off += take;
                if (off < v.size()) break;   // the rest of this expert's entries: the next group
                ++i;
                off = 0;
            }
            PlanGroup gr;
            gr.w = blob0 + (size_t) first_blob * stride;
            gr.n = (int) cnt_.size();
            gr.n_ent = (int) ents_.size();
            gr.max_rows = *std::max_element(cnt_.begin(), cnt_.end());
            gr.first = planned_;
            gr.o_bounds = (int) P.size();
            int32_t* const bounds = append(P, gr.n + 1);
            bounds[0] = 0;
            for (int k = 0; k < gr.n; ++k) bounds[k + 1] = bounds[k] + cnt_[(size_t) k];
            gr.o_tok = (int) P.size();
            int32_t* const tok = append(P, gr.n_ent);
            for (int k = 0; k < gr.n_ent; ++k) {
                const int32_t e = ents_[(size_t) k];
                tok[k] = e / top_k;
                place_[(size_t) e] = {(int32_t) next_.size(), k};
            }
            next_.push_back(planned_);
            planned_ += gr.n_ent;
            dp.groups.push_back(gr);
        }
    }

    /// Every group's runs: its rows by token in pick order, with their weights.  One pass over the entries in pick
    /// order leaves each group's in it.
    void order(int top_k, const float* wts) {
        order_.resize((size_t) planned_);
        for (size_t e = 0; e < place_.size(); ++e)
            if (const Place p = place_[e]; p.group >= 0)
                order_[(size_t) next_[(size_t) p.group]++] = {(int32_t) e, p.row};
        for (DevPlan& dp : plans)
            for (PlanGroup& gr : dp.groups) {
                std::vector<int32_t>& P = dp.P;
                const Row* const q = order_.data() + gr.first;
                starts_.clear();
                gr.o_rtok = (int) P.size();
                for (int i = 0, last = -1; i < gr.n_ent; ++i)
                    if (const int tok = q[i].entry / top_k; tok != last) {
                        P.push_back(last = tok);
                        starts_.push_back(i);
                    }
                gr.n_runs = (int) starts_.size();
                starts_.push_back(gr.n_ent);
                gr.o_rstart = (int) P.size();
                P.insert(P.end(), starts_.begin(), starts_.end());
                gr.o_rent = (int) P.size();
                gr.o_rw = gr.o_rent + gr.n_ent;
                int32_t* const rent = append(P, 2 * gr.n_ent);
                for (int i = 0; i < gr.n_ent; ++i) {
                    rent[i] = q[i].row;
                    std::memcpy(&rent[gr.n_ent + i], &wts[q[i].entry], 4);
                }
            }
    }

private:
    /// n values more at v's end
    static int32_t* append(std::vector<int32_t>& v, int n) {
        v.resize(v.size() + (size_t) n);
        return v.data() + v.size() - n;
    }

    struct Place {   // an entry's group, counted over the GPUs (-1: none), and its row there
        int32_t group, row;
    };
    struct Row {
        int32_t entry, row;
    };
    std::vector<Place> place_;
    std::vector<int> next_;    // [group]: where its next entry goes in order_
    std::vector<Row> order_;   // the groups' entries, each group's in pick order
    std::vector<int32_t> ents_, cnt_, starts_;
    int planned_ = 0;
};

}   // namespace lamina::hy4
