// tests/core/gguf_reader_test.cpp - the GGUF reader (lamina/artifact/gguf_reader.hpp) on synthetic files: no model,
// no GPU.
//
//   * the type table: every id ggml knows named and sized as ggml_type_name, ggml_blck_size and ggml_type_size say
//     (with LAMINA_GGUF_TEST_GGML: the build's ggml), the forks' ids too
//   * the errors name the file: a bad magic, a truncated header, an empty file, a missing one, a split model's bad
//     shard; a header read without a file (gguf_header_length) names none
//   * the header's refusals as llama.cpp's gguf: a key twice
//   * a tensor of no dimensions (a 0-d array gguf-py wrote) read as ggml reads it: one value
//   * the offsets: in any order and with gaps, each a multiple of the alignment, no two payloads sharing a byte
#include "gguf_fixture.hpp"

#include "lamina/artifact/ggml_type.hpp"

#include <cctype>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#ifdef LAMINA_GGUF_TEST_GGML
#include "ggml.h"
#endif

namespace fs = std::filesystem;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path =
            fs::temp_directory_path() /
            ("lamina-gguf-reader-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

using fixture::Kv;
using fixture::Tensor;

std::vector<uint8_t> bytes_of(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}
void write_bytes(const fs::path& p, const std::vector<uint8_t>& b) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write((const char*) b.data(), (std::streamsize) b.size());
}
bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }
/// What opening `p` throws, "" where it opens
std::string open_error(const fs::path& p) {
    try {
        const lamina::GgufFile f(p.string());
        return {};
    } catch (const std::exception& e) {
        return e.what();
    }
}
/// A file of one key and one F32 tensor
fs::path small_file(const fs::path& dir, const std::string& name, std::vector<Kv> kv = {},
                    std::vector<Tensor> ts = {{"t.weight", {32}, 0, 1}}) {
    kv.insert(kv.begin(), fixture::str("general.architecture", "test"));
    const fs::path p = dir / name;
    fixture::write(p, kv, ts);
    return p;
}

#ifdef LAMINA_GGUF_TEST_GGML
std::string upper(std::string s) {
    for (char& c : s) c = (char) std::toupper((unsigned char) c);
    return s;
}
#endif

void type_table() {
    std::printf("the type table\n");
    using T = lamina::GgmlType;
    // every id GgmlType holds: a name and a block size
    const int ids[] = {T::F32,     T::F16,   T::Q4_0,   T::Q4_1,    T::Q5_0,   T::Q5_1,   T::Q8_0,    T::Q8_1,
                       T::Q2_K,    T::Q3_K,  T::Q4_K,   T::Q5_K,    T::Q6_K,   T::Q8_K,   T::IQ2_XXS, T::IQ2_XS,
                       T::IQ3_XXS, T::IQ1_S, T::IQ4_NL, T::IQ3_S,   T::IQ2_S,  T::IQ4_XS, T::I8,      T::I16,
                       T::I32,     T::I64,   T::F64,    T::IQ1_M,   T::BF16,   T::TQ1_0,  T::TQ2_0,   T::MXFP4,
                       T::NVFP4,   T::Q1_0,  T::Q2_0,   T::F8_E4M3, T::PTQ1_0, T::TQ2_T,  T::TQK6,    T::TQK7,
                       T::TQP5,    T::TQP6,  T::TQP7};
    std::string unnamed, unsized;
    for (const int id : ids) {
        int el = 0, by = 0;
        if (std::string(lamina::ggml_type_name((uint32_t) id)) == "?") unnamed += " " + std::to_string(id);
        if (!lamina::block_geometry((uint32_t) id, el, by)) unsized += " " + std::to_string(id);
    }
    check(unnamed.empty(), "every GgmlType id has a name" + (unnamed.empty() ? "" : ", not:" + unnamed));
    check(unsized.empty(), "every GgmlType id has a block size" + (unsized.empty() ? "" : ", not:" + unsized));
#ifdef LAMINA_GGUF_TEST_GGML
    // ggml's own table: each id it sizes, named and sized alike
    std::string differ;
    int compared = 0;
    for (int id = 0; id < GGML_TYPE_COUNT; ++id) {
        const int64_t blck = ggml_blck_size((ggml_type) id);
        const size_t size = ggml_type_size((ggml_type) id);
        if (blck <= 0 || size == 0) continue;   // an id ggml no longer has
        ++compared;
        int el = 0, by = 0;
        const bool sized = lamina::block_geometry((uint32_t) id, el, by);
        if (!sized || el != blck || (size_t) by != size ||
            upper(lamina::ggml_type_name((uint32_t) id)) != upper(ggml_type_name((ggml_type) id)))
            differ += " " + std::string(ggml_type_name((ggml_type) id));
    }
    check(compared > 30 && differ.empty(), "ggml's " + std::to_string(compared) +
                                               " types named and sized as ggml does" +
                                               (differ.empty() ? "" : ", not:" + differ));
#endif
}

void errors_name_the_file(const fs::path& dir) {
    std::printf("the errors name the file\n");
    const fs::path good = small_file(dir, "good.gguf");
    check(open_error(good).empty(), "a good file opens");
    const std::vector<uint8_t> b = bytes_of(good);
    auto broken = [&](const char* name, std::vector<uint8_t> bytes) {
        write_bytes(dir / name, bytes);
        return std::make_pair((dir / name).string(), open_error(dir / name));
    };
    std::vector<uint8_t> magic = b;
    magic[0] = 'X';
    const auto [p1, e1] = broken("magic.gguf", magic);
    check(has(e1, p1) && has(e1, "bad magic"), "a bad magic names the file: " + e1);
    const auto [p2, e2] = broken("cut.gguf", std::vector<uint8_t>(b.begin(), b.begin() + 30));
    check(has(e2, p2) && has(e2, "end of file"), "a header cut short names the file: " + e2);
    const auto [p3, e3] = broken("empty.gguf", {});
    check(has(e3, p3) && has(e3, "empty"), "an empty file is said so, by its name: " + e3);
    const std::string e4 = open_error(dir / "none.gguf");
    check(has(e4, (dir / "none.gguf").string()) && has(e4, "cannot open"), "a missing file names it: " + e4);
    // the header alone, as the remote check reads it: no file to name, and no " in " left hanging
    const fs::path twice = small_file(dir, "twice.gguf", {}, {{"a.weight", {32}, 0, 1}, {"a.weight", {32}, 0, 2}});
    const std::vector<uint8_t> t = bytes_of(twice);
    std::string e5;
    try {
        lamina::gguf_header_length(t.data(), t.size());
    } catch (const std::exception& e) {
        e5 = e.what();
    }
    check(has(e5, "duplicate tensor name 'a.weight'") && !has(e5, " in"), "a header without a file names none: " + e5);
    // a split model's bad shard, by its name
    const fs::path s1 = small_file(dir, "split-00001-of-00002.gguf", fixture::split_keys(0, 2, 2));
    const fs::path s2 = dir / "split-00002-of-00002.gguf";
    fixture::write(s2, fixture::split_keys(1, 2, 2), {{"u.weight", {32}, 0, 3}});
    std::vector<uint8_t> b2 = bytes_of(s2);
    b2[1] = 'X';
    write_bytes(s2, b2);
    std::string e6;
    try {
        const lamina::GgufModel m({s1.string(), s2.string()});
    } catch (const std::exception& e) {
        e6 = e.what();
    }
    check(has(e6, s2.string()), "a split model's bad shard is named: " + e6);
}

void header_refusals(const fs::path& dir) {
    std::printf("the header's refusals\n");
    const fs::path twice = small_file(dir, "key-twice.gguf", {fixture::str("general.architecture", "other")});
    const std::string e = open_error(twice);
    check(has(e, "duplicate key 'general.architecture'") && has(e, twice.string()),
          "a key twice is refused, by its name: " + e);
}

void scalar_tensor(const fs::path& dir) {
    std::printf("a tensor of no dimensions\n");
    const fs::path p = small_file(dir, "scalar.gguf", {}, {{"s.weight", {}, 0, 5}, {"t.weight", {32}, 0, 1}});
    try {
        const lamina::GgufModel m({p.string()});
        size_t s = 0;
        const lamina::TensorInfo* t = m.find("s.weight", &s);
        const uint8_t* d = t ? m.shard(s).tensor_data(*t) : nullptr;
        check(t && t->shape == std::vector<uint64_t>{1} && t->elements() == 1 &&
                  lamina::tensor_payload_bytes(*t) == 4 && m.in_bounds(*t, s) && d[0] == fixture::pattern(5, 0) &&
                  d[3] == fixture::pattern(5, 3),
              "a scalar reads as one value of shape [1], its 4 bytes inside the file");
    } catch (const std::exception& e) {
        check(false, std::string("a scalar reads as one value: ") + e.what());
    }
}

void offsets(const fs::path& dir) {
    std::printf("the tensors' offsets\n");
    const std::vector<Tensor> two = {{"a.weight", {64}, 0, 1}, {"b.weight", {32}, 0, 2}};   // 256 and 128 bytes
    auto at = [&](const char* name, std::vector<uint64_t> offs, uint64_t alignment = 32) {
        const fs::path p = dir / name;
        std::vector<Kv> kv = {fixture::str("general.architecture", "test")};
        if (alignment != 32) kv.push_back(fixture::u32("general.alignment", alignment));
        fixture::Layout lay;
        lay.offsets = std::move(offs);
        lay.alignment = alignment;
        fixture::write(p, kv, two, 0, lay);
        return open_error(p);
    };
    check(at("packed.gguf", {0, 256}).empty(), "packed in order: read");
    check(at("apart.gguf", {512, 0}).empty(), "in another order, with a gap: read");
    check(at("wide.gguf", {0, 256}, 256).empty(), "at a 256-byte alignment: read");
    const std::string e1 = at("unaligned.gguf", {0, 272});
    check(has(e1, "b.weight's offset 272 is not a multiple of the alignment, 32"),
          "an offset off the alignment: " + e1);
    const std::string e2 = at("unaligned-wide.gguf", {0, 288}, 64);
    check(has(e2, "b.weight's offset 288 is not a multiple of the alignment, 64"),
          "an offset off general.alignment: " + e2);
    const std::string e3 = at("overlap.gguf", {0, 224});
    check(has(e3, "a.weight (256 bytes at 0) runs into b.weight (at 224)"), "two payloads sharing bytes: " + e3);
    const std::string e4 = at("same.gguf", {64, 64});
    check(has(e4, "runs into"), "two payloads at one offset: " + e4);
}
}   // namespace

int main() {
    TempDir dir;
    type_table();
    errors_name_the_file(dir.path);
    header_refusals(dir.path);
    scalar_tensor(dir.path);
    offsets(dir.path);
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
