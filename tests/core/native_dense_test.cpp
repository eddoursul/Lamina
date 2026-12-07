// tests/core/native_dense_test.cpp - native_dense.hpp's choices from a GGUF's headers: the trunk's projections it
// serves in their GGUF blocks (an MMVQ type or BF16, two-dimensional; the PLE key only when asked and not in BF16;
// none past the trunk, none of another name), and the files refused before any upload: payloads that overlap (by the
// GGUF reader, at open), one cut short, a block that does not divide a row, a later shard whose split metadata is not
// the first's.  Synthetic GGUFs; CPU only.
#include "gguf_fixture.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/native_dense.hpp"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using fixture::Tensor;
using lamina::GgmlType;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

constexpr uint64_t kVocab = 16;
constexpr uint64_t kIn = 256, kOut = 8;   // each projection's shape

std::string names(const std::set<std::string>& s) {
    std::string out;
    for (const auto& n : s) out += (out.empty() ? "" : ", ") + n;
    return out;
}

/// ShardDirectory's verdict on the files, in order, or the reader's where it refuses one first (empty: every one
/// taken)
std::string shard_check(const std::vector<fs::path>& paths) {
    lamina::core::ShardDirectory dir;
    try {
        for (const fs::path& p : paths) {
            const lamina::GgufFile f(p.string());
            if (std::string why = dir.check(f); !why.empty()) return why;
        }
    } catch (const std::exception& e) {
        return std::string("the reader: ") + e.what();
    }
    return {};
}

/// The files refused, the verdict naming `why`
void refused(const std::vector<fs::path>& paths, const char* why, const std::string& what) {
    const std::string verdict = shard_check(paths);
    check(verdict.find(why) != std::string::npos, what + ": " + (verdict.empty() ? "taken" : verdict));
}

}   // namespace

int main() {
    std::printf("native_dense_test\n");
    std::error_code ec;
    const fs::path dir = fs::temp_directory_path(ec) / "lamina-native-dense-test";
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const auto meta = fixture::metadata("qwen4exp", fixture::kFlashNext, kVocab);
    const uint64_t trunk = fixture::kFlashNext.block_count;

    std::printf("the projections served\n");
    {
        const fs::path path = dir / "model.gguf";
        fixture::write(path, meta,
                       {
                           Tensor{"blk.0.attn_qkv.weight", {kIn, kOut}, GgmlType::Q8_0, 1},
                           Tensor{"blk.0.ssm_out.weight", {kIn, kOut}, GgmlType::BF16, 2},
                           Tensor{"blk.3.attn_q.weight", {kIn, kOut}, GgmlType::F32, 3},
                           Tensor{"blk.1.ple_key.weight", {kIn, kOut}, GgmlType::Q8_0, 4},
                           Tensor{"blk.2.ple_key.weight", {kIn, kOut}, GgmlType::BF16, 5},
                           Tensor{"blk.0.ffn_gate_inp.weight", {kIn, kOut}, GgmlType::Q8_0, 6},
                           Tensor{"blk." + std::to_string(trunk) + ".attn_qkv.weight", {kIn, kOut}, GgmlType::Q8_0, 7},
                           Tensor{"blk.0.attn_k.weight", {kIn, 2, 4}, GgmlType::Q8_0, 8},
                       });
        std::set<std::string> plain, with_key;
        std::string err;
        const bool a = lamina::core::NativeDense::served_names({path.string()}, false, plain, err);
        const bool b = lamina::core::NativeDense::served_names({path.string()}, true, with_key, err);
        check(a && plain == std::set<std::string>{"blk.0.attn_qkv.weight", "blk.0.ssm_out.weight"},
              "a Q8_0 and a BF16 projection: " + names(plain));
        check(b && with_key ==
                       std::set<std::string>{"blk.0.attn_qkv.weight", "blk.0.ssm_out.weight", "blk.1.ple_key.weight"},
              "and the PLE key asked for, not its BF16 copy: " + names(with_key));
        check(shard_check({path}).empty(), "its shard taken");
    }

    std::printf("the shard checks\n");
    {
        const std::vector<Tensor> two = {Tensor{"blk.0.attn_qkv.weight", {kIn, kOut}, GgmlType::Q8_0, 1},
                                         Tensor{"blk.0.attn_gate.weight", {kIn, kOut}, GgmlType::Q8_0, 2}};
        const uint64_t bytes = kIn / 32 * lamina::kQ8_0Bytes * kOut;
        fixture::Layout same;
        same.offsets = {0, 0};
        const fs::path dup = dir / "same-offset.gguf";
        fixture::write(dup, meta, two, 0, same);
        refused({dup}, "runs into", "two payloads at one offset, by the reader");
        fixture::Layout over;
        over.offsets = {0, bytes / 2};
        const fs::path overlap = dir / "overlap.gguf";
        fixture::write(overlap, meta, two, 0, over);
        refused({overlap}, "runs into", "a payload over the next, by the reader");
        const fs::path cut = dir / "cut.gguf";
        fixture::write(cut, meta, two, 100);
        refused({cut}, "truncated payload", "a payload cut short");
        fixture::Layout odd;
        odd.sizes = {lamina::kQ8_0Bytes};
        const fs::path block = dir / "block.gguf";
        fixture::write(block, meta, {Tensor{"blk.0.attn_qkv.weight", {33}, GgmlType::Q8_0, 1}}, 0, odd);
        refused({block}, "invalid block geometry", "a row no block divides");
        // two shards of one split, then a second whose count disagrees
        auto shard = [&](const char* name, uint64_t no, uint64_t count) {
            std::vector<fixture::Kv> kv = no == 0 ? meta : std::vector<fixture::Kv>{};
            for (const auto& k : fixture::split_keys(no, count, 2)) kv.push_back(k);
            const fs::path p = dir / name;
            fixture::write(p, kv, {two[no]});
            return p;
        };
        const fs::path s0 = shard("s-00001-of-00002.gguf", 0, 2), s1 = shard("s-00002-of-00002.gguf", 1, 2),
                       s1bad = shard("t-00002-of-00003.gguf", 1, 3);
        check(shard_check({s0, s1}).empty(), "a split's two shards taken");
        refused({s0, s1bad}, "split metadata", "a later shard of another split");
        refused({s1}, "split metadata", "a later shard without the first");
    }
    fs::remove_all(dir, ec);
    std::printf(g_fail == 0 ? "all passed\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
