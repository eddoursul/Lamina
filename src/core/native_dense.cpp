#include "lamina/core/native_dense.hpp"

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/gguf_loader.hpp"
#include "lamina/core/weights.hpp"
#include "lamina/kernels/bf16_bits.hpp"
#include "lamina/kernels/cpu/q8_0_rows.hpp"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/platform/cpu_arch.hpp"
#include "lamina/platform/workers.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <set>

namespace lamina::core {
bool past_trunk(const std::string& name, int64_t n_layers) {
    return name.rfind("blk.", 0) == 0 && std::strtoll(name.c_str() + 4, nullptr, 10) >= n_layers;
}

int64_t trunk_layers(const lamina::GgufFile& meta) {
    const lamina::MetaValue* arch = meta.get("general.architecture");
    const lamina::MetaValue* n = arch != nullptr ? meta.get(arch->s + ".block_count") : nullptr;
    if (n == nullptr || !n->is_int()) return std::numeric_limits<int64_t>::max();
    const lamina::MetaValue* mtp = meta.get(arch->s + ".nextn_predict_layers");
    return (int64_t) n->u - (mtp != nullptr && mtp->is_int() ? (int64_t) mtp->u : 0);
}

bool native_dense_name(const std::string& name, bool include_ple_key, int64_t n_layers) {
    if (name.rfind("blk.", 0) != 0 || past_trunk(name, n_layers)) return false;
    if (include_ple_key && name.ends_with(".ple_key.weight")) return true;
    static const char* suffixes[] = {".attn_qkv.weight",      ".attn_gate.weight",      ".ssm_out.weight",
                                     ".attn_q.weight",        ".attn_k.weight",         ".attn_v.weight",
                                     ".attn_output.weight",   ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight",
                                     ".ffn_down_shexp.weight"};
    for (const char* suffix : suffixes)
        if (name.ends_with(suffix)) return true;
    return false;
}

bool native_dense_served(const std::string& name, uint32_t type, bool include_ple_key, int64_t n_layers) {
    if (!native_dense_name(name, include_ple_key, n_layers)) return false;
    if (type == GgmlType::BF16) return !name.ends_with(".ple_key.weight");
    return lamina::kernels::native_mmvq_supported((int) type);
}

uint64_t native_dense_bytes(uint32_t type, int64_t n_in, int64_t n_out) {
    if (type == GgmlType::BF16) return (uint64_t) n_in * (uint64_t) n_out * 2;
    return lamina::kernels::native_mmvq_weight_bytes((int) type, (int) n_in, (int) n_out);
}

bool hc_q8_type(uint32_t type) {
    return type == GgmlType::Q8_0 || type == GgmlType::BF16 || type == GgmlType::F16 || type == GgmlType::F32;
}

bool hc_q8_name(const std::string& name, int64_t n_layers) {
    if (name.rfind("blk.", 0) != 0) return name == "output_hc_down.weight" || name == "output_hc_up.weight";
    if (past_trunk(name, n_layers)) return false;
    return name.ends_with(".hc_attn_down.weight") || name.ends_with(".hc_attn_up.weight") ||
           name.ends_with(".hc_ffn_down.weight") || name.ends_with(".hc_ffn_up.weight");
}

std::string ShardDirectory::check(const lamina::GgufFile& gguf) {
    const auto* count = gguf.get("split.count");
    const auto* number = gguf.get("split.no");
    const auto* tensors = gguf.get("split.tensors.count");
    const auto* architecture = gguf.get("general.architecture");
    if (number && !numbers_.insert(number->u).second) return "native dense: duplicate split shard number";
    // A re-split GGUF (Huihui's Q8_0) repeats general.architecture on every shard but keeps the architecture's numeric
    // keys (block_count ...) on the first one only: the full guard is the first shard's (or a single file's); a later
    // shard that names an architecture must name the same one
    if (architecture && (!number || number->u == 0)) {
        have_architecture_ = true;
        first_arch_ = architecture->s;
        if (count && number && tensors && number->u == 0 && count->u > 1) {
            split_count_ = count->u;
            split_tensors_ = tensors->u;
        }
    } else if (!have_architecture_ || !split_count_ || !count || !number || !tensors || count->u != split_count_ ||
               number->u == 0 || number->u >= split_count_ || tensors->u != split_tensors_ ||
               (architecture && architecture->s != first_arch_)) {
        return "native dense: additional shard must match the architecture-validated first shard's split metadata";
    }
    // every directory span inside the file, the tensors not uploaded too (the reader refused spans that overlap when it
    // opened the file)
    const uint64_t payload = gguf.file_size() - gguf.data_start();
    for (const auto& tensor : gguf.tensors()) {
        const uint64_t bytes = lamina::tensor_payload_bytes(tensor);
        if (bytes == 0)   // a type without a block geometry, a row no block divides, no values or an overflow
            return "native dense: invalid block geometry or extent " + tensor.name;
        if (tensor.offset > payload || bytes > payload - tensor.offset)
            return "native dense: truncated payload " + tensor.name;
    }
    return {};
}

namespace {
/// A matrix's place in its owner's one allocation: at cudaMalloc's alignment, with room for `tail` bytes after it
constexpr uint64_t kMatrixAlign = 256;
uint64_t room_of(uint64_t bytes, uint64_t tail = 0) {
    return (bytes + tail + kMatrixAlign - 1) / kMatrixAlign * kMatrixAlign;
}

/// An owner's allocation of `bytes` on the current device (`zero`: cleared, and the clearing ended before any other
/// stream writes into it); false with what failed in `err`.
bool alloc_all(DeviceBuffer& data, uint64_t bytes, bool zero, const char* who, size_t n, std::string& err) {
    cudaError_t status = data.alloc(bytes) ? cudaSuccess : cudaGetLastError();
    if (status == cudaSuccess && zero) status = cudaMemset(data.get(), 0, bytes);
    if (status == cudaSuccess && zero) status = cudaDeviceSynchronize();   // (upload_parallel's streams do not wait)
    if (status == cudaSuccess) return true;
    (void) cudaGetLastError();
    char what[96];
    std::snprintf(what, sizeof what, "%s: %zu matrices, %.1f MiB: ", who, n, (double) bytes / (1024.0 * 1024.0));
    err = what + std::string(cudaGetErrorString(status));
    return false;
}

struct Pending {
    WeightRef* ref;
    int type;
    uint64_t at;   // its place in the allocation
    Upload job;    // its bytes (`dev` set once allocated)
};
}   // namespace

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key, std::set<std::string>& out,
                               std::string& err) {
    try {
        const lamina::GgufModel model(shards);
        const int64_t n_layers = trunk_layers(model.meta());
        for (size_t s = 0; s < model.size(); ++s)
            for (const auto& tensor : model.shard(s).tensors())
                if (native_dense_served(tensor.name, tensor.type, include_ple_key, n_layers) &&
                    tensor.shape.size() == 2)
                    out.insert(tensor.name);
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key) {
    if (data_.get() != nullptr) {
        err = "native dense: already loaded";
        return false;
    }
    if (shards.empty()) {
        err = "native dense: at least one GGUF shard is required";
        return false;
    }
    try {
        std::vector<Pending> pending;
        std::set<std::string> seen;
        uint64_t total = 0, room = 0;
        ShardDirectory dir;
        // the shards together: a later shard's merged weights are listed by their halves (lamina::split_merged)
        const lamina::GgufModel model(shards);
        err = lamina::check_architecture(model.meta());   // (the metadata shard's guard)
        if (!err.empty()) return false;
        const int64_t n_layers = trunk_layers(model.meta());
        for (size_t s = 0; s < model.size(); ++s) {
            const lamina::GgufFile& gguf = model.shard(s);
            err = dir.check(gguf);
            if (!err.empty()) return false;
            for (const auto& tensor : gguf.tensors()) {
                if (!native_dense_name(tensor.name, include_ple_key, n_layers)) continue;
                if (!seen.insert(tensor.name).second) {
                    err = "native dense: duplicate tensor " + tensor.name;
                    return false;
                }
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name;
                    return false;
                }
                auto& ref = found->second;
                if (ref.native_data) {
                    err = "native dense: override already attached";
                    return false;
                }
                if (!native_dense_served(tensor.name, tensor.type, include_ple_key, n_layers)) continue;
                // (a BF16 matrix's rows are read in pairs: MMVF's)
                if (ref.kind != WeightKind::Native || tensor.shape.size() != 2 || ref.ne0 <= 0 || ref.ne0 > INT_MAX ||
                    ref.ne1 <= 0 || ref.ne1 > INT_MAX || tensor.shape[0] != (uint64_t) ref.ne0 ||
                    tensor.shape[1] != (uint64_t) ref.ne1 || (tensor.type == GgmlType::BF16 && ref.ne0 % 2 != 0)) {
                    err = "native dense: incompatible matrix " + tensor.name;
                    return false;
                }
                const auto bytes = native_dense_bytes(tensor.type, ref.ne0, ref.ne1);
                pending.push_back(Pending{&ref, (int) tensor.type, room,
                                          Upload{nullptr, (const uint8_t*) gguf.tensor_data(tensor), bytes}});
                total += bytes;
                // a zeroed tail: the prompt path's MMQ reads past the last row of a matrix whose rows are not whole
                // 256-value steps (the shared expert's down projection, 640), and NaN times a zero input is NaN
                room += room_of(bytes, kWeightPad);
            }
        }
        if (pending.empty()) {
            err = "native dense: no supported GDN/QSA matrices in supplied shards";
            return false;
        }
        DeviceBuffer data;
        if (!alloc_all(data, room, true, "native dense", pending.size(), err)) return false;
        std::vector<Upload> jobs;
        jobs.reserve(pending.size());
        for (Pending& p : pending) {
            p.job.dev = data.as<uint8_t>() + p.at;
            jobs.push_back(p.job);
        }
        if (!upload_parallel(jobs, "native dense upload", err)) return false;
        // All checks and the upload finish before publishing any reference.
        for (const Pending& p : pending) {
            p.ref->native_data = data.as<uint8_t>() + p.at;
            p.ref->native_type = p.type;
        }
        data_ = std::move(data);
        count_ = pending.size();
        bytes_ = total;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

bool HcQ8::names(const std::vector<std::string>& shards, std::set<std::string>& out, std::string& err) {
    try {
        const lamina::GgufModel model(shards);
        const int64_t n_layers = trunk_layers(model.meta());
        for (size_t s = 0; s < model.size(); ++s)
            for (const auto& t : model.shard(s).tensors())
                if (hc_q8_name(t.name, n_layers) && hc_q8_type(t.type)) out.insert(t.name);
        return true;
    } catch (const std::exception& error) {
        err = std::string("hc q8: ") + error.what();
        return false;
    }
}

bool HcQ8::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err) {
    try {
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) {
            err = "hc q8: no device";
            return false;
        }
        struct Job {
            const lamina::GgufFile* gguf;
            const lamina::TensorInfo* t;
            WeightRef* ref;
            bool q8_0;             // the GGUF's own Q8_0 blocks, split into codes and scales
            int kind;              // else the rows' type: 0 F32, 1 F16, 2 BF16
            uint64_t q_at, s_at;   // its codes' and its scales' places in the allocation
        };
        const lamina::GgufModel model(shards);
        const int64_t n_layers = trunk_layers(model.meta());
        std::vector<Job> jobs;
        uint64_t room = 0;
        for (size_t s = 0; s < model.size(); ++s) {
            const lamina::GgufFile& gguf = model.shard(s);
            for (const auto& t : gguf.tensors()) {
                if (!hc_q8_name(t.name, n_layers) || !hc_q8_type(t.type)) continue;
                auto found = table.table_.find(t.name);
                if (found == table.table_.end()) {
                    err = "hc q8: tensor absent from the canonical table: " + t.name;
                    return false;
                }
                WeightRef& ref = found->second;
                const std::string tn = t.type_name();
                if (t.shape.size() != 2 || t.shape[0] != (uint64_t) ref.ne0 || t.shape[1] != (uint64_t) ref.ne1 ||
                    ref.ne0 % 32 != 0) {
                    err = "hc q8: " + t.name + " has another shape (" + tn + ")";
                    return false;
                }
                const uint64_t n = (uint64_t) (ref.ne0 * ref.ne1);
                const uint64_t q_at = room;
                room += room_of(n);
                jobs.push_back(Job{&gguf, &t, &ref, tn == "Q8_0", tn == "F32" ? 0 : tn == "F16" ? 1 : 2, q_at, room});
                room += room_of(n / 32 * 2);
            }
        }
        if (jobs.empty()) return true;
        DeviceBuffer data;
        if (!alloc_all(data, room, false, "hc q8", jobs.size(), err)) return false;
        auto* base = data.as<uint8_t>();
        // a matrix at a time to each of up to 8 threads (one thread rounded IQ3_S's 194 BF16 matrices in 2 s)
        std::atomic<size_t> next{0};
        std::atomic<bool> bad{false};
        std::mutex err_mu;
        auto worker = [&] {
            std::vector<int8_t> q;
            std::vector<uint16_t> s;
            std::vector<float> row;
            if (cudaSetDevice(device) != cudaSuccess) bad = true;
            for (size_t k; !bad && (k = next++) < jobs.size();) {
                const Job& j = jobs[k];
                const int64_t cols = j.ref->ne0, rows = j.ref->ne1;
                q.resize((size_t) (rows * cols));
                s.resize((size_t) (rows * cols / 32));
                row.resize((size_t) cols);
                const uint8_t* src = j.gguf->tensor_data(*j.t);
                for (int64_t r = 0; r < rows; ++r) {
                    int8_t* qr = q.data() + r * cols;
                    uint16_t* sr = s.data() + r * (cols / 32);
                    if (j.q8_0) {   // as stored: {f16 d, 32 codes} a block
                        const uint8_t* bl = src + (size_t) (r * (cols / 32)) * kQ8_0Bytes;
                        for (int64_t b = 0; b < cols / 32; ++b) {
                            std::memcpy(sr + b, bl + b * kQ8_0Bytes, 2);
                            std::memcpy(qr + b * 32, bl + b * kQ8_0Bytes + 2, 32);
                        }
                        continue;
                    }
                    for (int64_t c = 0; c < cols; ++c) {
                        const size_t i = (size_t) (r * cols + c);
                        if (j.kind == 0) {
                            std::memcpy(&row[(size_t) c], src + i * 4, 4);
                        } else {
                            uint16_t h;
                            std::memcpy(&h, src + i * 2, 2);
                            if (j.kind == 1) {
                                row[(size_t) c] = lamina::kernels::f32_from_f16(h);
                            } else {
                                row[(size_t) c] = lamina::kernels::f32_from_bf16(h);
                            }
                        }
                    }
                    lamina::kernels::cpu::quantize_q8_0_row_split(row.data(), cols, qr, sr);
                }
                if (cudaMemcpy(base + j.q_at, q.data(), q.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(base + j.s_at, s.data(), s.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!bad) err = "hc q8: upload of " + j.t->name + ": " + cudaGetErrorString(cudaGetLastError());
                    bad = true;
                }
            }
        };
        lamina::platform::run_workers(std::min<size_t>(8, jobs.size()), worker);
        if (bad) {
            if (err.empty()) err = "hc q8: no device on a loader thread";
            return false;
        }
        for (const Job& j : jobs) {
            bytes_ += (uint64_t) (j.ref->ne0 * j.ref->ne1) / 32 * kQ8_0Bytes;   // the codes and an f16 scale a 32
            if (j.q8_0) ++q8_0_;
            j.ref->hc_codes = (const int8_t*) (base + j.q_at);
            j.ref->hc_scales = (const uint16_t*) (base + j.s_at);
        }
        data_ = std::move(data);
        count_ = jobs.size();
        return true;
    } catch (const std::exception& error) {
        err = std::string("hc q8: ") + error.what();
        return false;
    }
}
}   // namespace lamina::core
