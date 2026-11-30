// tests/server/engine_peer_test.cpp - the server's engine adapter (LaminaEngine, src/server/engine.cpp) against a
// scripted engine on its thread (LaminaEngine's runner), CPU only: the line protocol's two halves, each its own side's
// code -
//   1. the start: INFO, CACHE and READY read (the context; no batch slots);
//   2. a request: the GEN line the server writes from a request's sampling, read by the engine's parse_gen (max_new,
//      every sampler key, the path's own keys, the ids); RESUME and PP into the progress; the tokens to the callback;
//      TIERS and LP notes, and DONE as the engine's print_done writes it, into the request's figures; a shorter DONE
//      of ten fields;
//   3. GENI: the pictures' file after the keys;
//   4. ERR: the engine's refusal as an EngineError with its words;
//   5. a callback that ends the request: STOP, the request read to its DONE, the next one answered;
//   6. close(): STOP and QUIT, the engine thread returned;
//   7. the verify graph's hangs (cuda_fault.hpp's messages): the engine ended;
//   8. an engine that ends itself: the note quotes its log's last line of its own, not the image encoder's.
#include "check.hpp"
#include "engine.hpp"
#include "lamina/core/cuda_fault.hpp"
#include "lamina/program/serve_io.hpp"
#include "log.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace P = lamina::program;
using lamina::json;

namespace {

std::mutex g_mu;
std::function<void(const std::string&)> g_reply;   // a request's line: the engine's replies, written by the test's
std::vector<std::string> g_heard;                  // every line the engine read
bool g_die = false;                                // the engine ends itself after the reply (code 1)

/// The scripted engine: its start's lines, then each request's replies (g_reply); STOP is noted, QUIT ends it
int peer(int, char**) {
    P::serve_io().write("INFO engine=peer\nCACHE live=0 cells=0\nREADY 32768 stop\n");
    std::string line;
    while (P::serve_io().read_line(line)) {
        std::function<void(const std::string&)> reply;
        {
            const std::lock_guard<std::mutex> g(g_mu);
            g_heard.push_back(line);
            reply = g_reply;
        }
        if (line == "QUIT") return 0;
        if (line != "STOP" && reply) reply(line);
        const std::lock_guard<std::mutex> g(g_mu);
        if (g_die) return 1;
    }
    return 0;
}

void script(std::function<void(const std::string&)> reply) {
    const std::lock_guard<std::mutex> g(g_mu);
    g_reply = std::move(reply);
}

bool heard(const std::string& line) {
    const std::lock_guard<std::mutex> g(g_mu);
    for (const std::string& l : g_heard)
        if (l == line) return true;
    return false;
}

bool near(double a, double b) { return std::fabs(a - b) < 1e-6; }

}   // namespace

int main() {
    lamina::LaminaEngine eng({"--max-context", "4096"}, "", false, peer);
    // 1. the start
    CHECK(eng.alive());
    CHECK(eng.max_context() == 32768);

    // 2. a request through GEN, every sampler key from the request's JSON
    const json sampling = {{"temperature", 0.7},
                           {"top_p", 0.9},
                           {"top_k", 20},
                           {"min_p", 0.05},
                           {"repetition_penalty", 1.1},
                           {"frequency_penalty", 0.2},
                           {"presence_penalty", 0.3},
                           {"penalty_last_n", 32},
                           {"seed", 42},
                           {"score", {5, 7}},
                           {"lamina_lora", {0.5, 1.0}},
                           {"lamina_checkpoint", false}};
    P::GenRequest got;
    std::string bad = "(no request)";
    std::map<std::string, std::string> own;
    script([&](const std::string& line) {
        if (line.rfind("GEN ", 0) != 0) return P::serve_print("ERR not a GEN line\n");
        bad = P::parse_gen(line.c_str() + 4, false, got, [&](const std::string& k, const char* v) { own[k] = v; });
        P::serve_io().write("RESUME 1\nPP 3 3 1.5 2000\nLP 5:-0.5 7:-1.25\nT 10\nT 11\n");
        P::serve_io().write("TIERS main_swaps=2 bad=x\n");
        P::print_done({2, 3, 1.5, 4.0, "length", 1, 2, 1, 7, 9, 2});
    });
    lamina::Cancel cancel;
    std::vector<int32_t> tokens;
    const auto take = [&](int32_t t) {
        tokens.push_back(t);
        return true;
    };
    eng.generate({1, 2, 3}, 5, sampling, cancel, "", take, [] { return true; });
    CHECK(bad.empty());
    CHECK(got.max_new == 5 && got.ids == std::vector<int32_t>({1, 2, 3}) && got.emb.empty());
    CHECK(near(got.smp.temperature, 0.7f) && near(got.smp.top_p, 0.9f) && got.smp.top_k == 20);
    CHECK(near(got.smp.min_p, 0.05f) && near(got.smp.repeat, 1.1f) && near(got.smp.freq, 0.2f));
    CHECK(near(got.smp.present, 0.3f) && got.smp.last_n == 32 && got.smp.seed == 42);
    CHECK(own == (std::map<std::string, std::string>{{"score", "5:7"}, {"lora", "0.5,1.0"}, {"ckpt", "0"}}));
    CHECK(tokens == std::vector<int32_t>({10, 11}));
    json fig = eng.last_figures();
    CHECK(fig.value("generated", -1) == 2 && fig.value("prompt_tokens", -1) == 3);
    CHECK(near(fig.value("prompt_ms", 0.0), 1.5) && near(fig.value("decode_ms", 0.0), 4.0));
    CHECK(fig.value("finish", std::string()) == "length");
    CHECK(fig.value("drafts_accepted", -1) == 1 && fig.value("drafts_offered", -1) == 2 &&
          fig.value("reused", -1) == 1);
    CHECK(fig.value("hits", -1) == 7 && fig.value("lookups", -1) == 9 && fig.value("prompt_read", -1) == 2);
    CHECK(fig.value("ram_blobs", -1) == 0 && fig.value("file_blobs", -1) == 0 && fig.value("offloaded", -1) == 0);
    CHECK(fig.contains("expert_tiers") && fig["expert_tiers"] == json({{"main_swaps", 2}}));   // (the malformed left)
    CHECK(fig.contains("scores") && near(fig["scores"].value("5", 0.0), -0.5) &&
          near(fig["scores"].value("7", 0.0), -1.25));
    CHECK(eng.done_count() == 1);
    //    a request with no sampling keys: greedy, and a DONE of ten fields (the figures the line holds)
    script([&](const std::string& line) {
        bad = P::parse_gen(line.c_str() + 4, false, got);
        P::serve_io().write("T 12\nDONE 1 4 2.0 3.0 stop 0 0 0 5 6\n");
    });
    tokens.clear();
    eng.generate({4, 5, 6, 7}, 9, json::object(), cancel, "", take, [] { return true; });
    CHECK(bad.empty() && got.max_new == 9 && got.ids.size() == 4 && got.smp.temperature == 0.f && got.smp.seed == 0);
    fig = eng.last_figures();
    CHECK(tokens == std::vector<int32_t>({12}) && fig.value("finish", std::string()) == "stop");
    CHECK(fig.value("hits", -1) == 5 && fig.value("lookups", -1) == 6 && !fig.contains("prompt_read"));
    CHECK(!fig.contains("expert_tiers"));   // (a request's notes are its own)
    //    the penalties' window: llama.cpp's 64 where a request names none, 0 off, -1 the widest the engine keeps
    script([&](const std::string& line) {
        bad = P::parse_gen(line.c_str() + 4, false, got);
        P::serve_io().write("DONE 0 1 1.0 0.0 length 0 0 0 0 0\n");
    });
    for (const auto& [given, want] :
         std::vector<std::pair<json, int>>{{json(), 64}, {0, 0}, {-1, P::kPenaltyWindow}, {32, 32}}) {
        json s = {{"repetition_penalty", 1.1}};
        if (!given.is_null()) s["penalty_last_n"] = given;
        eng.generate({1}, 1, s, cancel, "", take, [] { return true; });
        CHECK(bad.empty() && got.smp.last_n == want);
    }

    // 3. GENI: the pictures' file after the keys
    script([&](const std::string& line) {
        bad = line.rfind("GENI ", 0) == 0 ? P::parse_gen(line.c_str() + 5, true, got) : "not GENI";
        P::print_done({0, 2, 1.0, 0.0, "stop", 0, 0, 0, 0, 0, 2});
    });
    eng.generate({8, 9}, 3, json{{"seed", 7}}, cancel, "D:/x/rows.bin", take, [] { return true; });
    CHECK(bad.empty() && got.emb == "D:/x/rows.bin" && got.smp.seed == 7 && got.ids == std::vector<int32_t>({8, 9}));

    // 4. ERR: the engine's words
    script([](const std::string&) { P::serve_print("ERR the prompt is too long\n"); });
    std::string refused;
    try {
        eng.generate({1}, 1, json::object(), cancel, "", take, [] { return true; });
    } catch (const lamina::EngineError& e) {
        refused = e.what();
    }
    CHECK(refused == "the prompt is too long");

    // 5. a callback that ends the request: STOP, the rest read to its DONE, the next request answered
    script([](const std::string&) {
        P::serve_io().write("T 20\nT 21\nT 22\n");
        P::print_done({3, 1, 1.0, 2.0, "cancel", 0, 0, 0, 0, 0, 1});
    });
    tokens.clear();
    const auto first_only = [&](int32_t t) {
        tokens.push_back(t);
        return false;
    };
    eng.generate({1}, 8, json::object(), cancel, "", first_only, [] { return true; });
    CHECK(tokens == std::vector<int32_t>({20}));
    script([](const std::string&) { P::serve_io().write("T 30\nDONE 1 1 1.0 1.0 length 0 0 0 0 0\n"); });
    tokens.clear();
    eng.generate({1}, 1, json::object(), cancel, "", take, [] { return true; });
    CHECK(tokens == std::vector<int32_t>({30}) && eng.last_figures().value("finish", std::string()) == "length");
    CHECK(heard("STOP"));   // (read before the request after it)

    // 6. close(): QUIT, the engine's thread returned
    eng.close();
    CHECK(heard("QUIT") && !eng.alive());

    // 7. the verify graph's hangs: the engine's state is lost, so the adapter ends it (EngineDied), where any other ERR
    //    refuses the request alone
    for (const std::string& line : {std::string("ERR ") + lamina::core::kVerifyTimedOut + "3",
                                    std::string("ERR ") + lamina::core::kVerifyNeverRang + "3 (graph finished)"}) {
        lamina::LaminaEngine dead({"--max-context", "4096"}, "", false, peer);
        script([&](const std::string&) { P::serve_print("%s\n", line.c_str()); });
        bool died = false;
        try {
            dead.generate({1}, 1, json::object(), cancel, "", take, [] { return true; });
        } catch (const lamina::EngineDied&) {
            died = true;
        } catch (const std::exception&) {}
        CHECK(died && !dead.alive());
        dead.close();
    }

    // 8. the engine ends itself; its log's last line is the image encoder's (the server's stderr goes to the log too)
    {
        const std::filesystem::path log = std::filesystem::temp_directory_path() / "engine_peer_test.log";
        {
            std::ofstream f(log, std::ios::binary);
            f << "lamina: the engine's own last words\n"
              << LAMINA_VISION_LOG
                "the image encoder borrowed 0.30 GiB for 1 picture: 0.10 s, and 0.01 s to give it back"
              << "\n";
        }
        lamina::LaminaEngine dead({"--max-context", "4096"}, log.string(), false, peer);
        script([&](const std::string&) {
            const std::lock_guard<std::mutex> g(g_mu);
            g_die = true;
        });
        bool ended = false;
        try {
            dead.generate({1}, 1, json::object(), cancel, "", take, [] { return true; });
        } catch (const lamina::EngineDied&) {
            ended = true;
        }
        const std::string note = dead.death_note();   // (what the server says of it)
        CHECK(ended);
        CHECK(note.find("lamina: the engine's own last words") != std::string::npos);
        CHECK(note.find("image encoder") == std::string::npos);
        dead.close();
        std::filesystem::remove(log);
    }

    std::printf(fails ? "engine_peer_test: %d failed\n" : "engine_peer_test: all passed\n", fails);
    return fails ? 1 : 0;
}
