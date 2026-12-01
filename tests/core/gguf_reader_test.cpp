// tests/core/gguf_reader_test.cpp - the GGUF reader (lamina/artifact/gguf_reader.hpp) on synthetic files: no model,
// no GPU.
//
//   * the type table: every id ggml knows named and sized as ggml_type_name, ggml_blck_size and ggml_type_size say
//     (with LAMINA_GGUF_TEST_GGML: the build's ggml), the forks' ids too
#include "gguf_fixture.hpp"

#include "lamina/artifact/ggml_type.hpp"

#include <cctype>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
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
}   // namespace

int main() {
    TempDir dir;
    type_table();
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
