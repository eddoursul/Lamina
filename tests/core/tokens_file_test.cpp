// tests/core/tokens_file_test.cpp - --tokens-file's reader (program/serve_io.hpp, read_tokens_file), every path's: the
// file's bytes as --tokens' text, which gen_inputs reads as the prompt; a file that is not there and one holding a NUL
// byte are errors. CPU only.
#include "lamina/program/serve_io.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using lamina::program::gen_inputs;
using lamina::program::read_tokens_file;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

void text_file(const fs::path& p, const std::string& text) {
    std::FILE* f = std::fopen(p.string().c_str(), "wb");
    std::fwrite(text.data(), 1, text.size(), f);
    std::fclose(f);
}

/// gen_inputs' prompt from `text`, as the paths read --tokens: the ids, or none with the message in `err`
std::vector<int32_t> prompt_of(const std::string& text, std::string& err) {
    std::vector<int32_t> prompt, forced;
    int n_gen = 1;
    err = gen_inputs(text, "", 1 << 20, 1 << 20, prompt, forced, n_gen);
    return prompt;
}

}   // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / "lamina-tokens-file-test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    std::string text = "7,8", err;

    const std::string ids = "1, 2,3\r\n4\t5\n";
    text_file(dir / "ids.txt", ids);
    check(read_tokens_file((dir / "ids.txt").string(), text).empty(), "a file of ids reads");
    check(text == ids, "its text is the file's bytes, in place of the text before (the last flag's prompt)");
    check(prompt_of(text, err) == std::vector<int32_t>{1, 2, 3, 4, 5} && err.empty(),
          "gen_inputs reads it as --tokens: commas, spaces, tabs and line breaks");

    std::string many;
    for (int i = 0; i < 30000; ++i) many += std::to_string(100000 + i) + (i % 16 == 15 ? "\n" : ",");
    text_file(dir / "many.txt", many);
    check(read_tokens_file((dir / "many.txt").string(), text).empty() && text == many,
          "a file past the read buffer (210 KB) reads whole");
    check(prompt_of(text, err).size() == 30000, "its 30,000 ids");

    text_file(dir / "empty.txt", "");
    check(read_tokens_file((dir / "empty.txt").string(), text).empty() && text.empty(), "an empty file reads empty");
    prompt_of(text, err);
    check(err == "--tokens: token list was empty", "gen_inputs refuses it as an empty --tokens");

    const std::string gone = (dir / "gone.txt").string();
    check(read_tokens_file(gone, text) == "cannot read the tokens file " + gone,
          "a file that is not there: the message");

    // (not nul.txt: Windows 10 and Server 2022 open NUL with any extension as the null device)
    text_file(dir / "zero-byte.txt", std::string("1,2") + '\0' + "3");
    const std::string nul = (dir / "zero-byte.txt").string();
    check(read_tokens_file(nul, text) == "cannot read the tokens file " + nul + ": it holds a NUL byte",
          "a file holding a NUL byte, where the list would end unseen: the message");

    fs::remove_all(dir, ec);
    std::printf(g_fail == 0 ? "tokens_file_test OK\n" : "tokens_file_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
