// tests/server/prometheus_test.cpp - GET /metrics' Prometheus text (src/server/prometheus.cpp) from a record as
// Service::metrics() writes it: the batch slots counted in each state the engine adapter gives them, and the requests
// waiting for the turn, the control lines and a slot together (CPU only).
#include "check.hpp"
#include "prometheus.hpp"

#include <cstdio>
#include <string>

using lamina::json;

namespace {

/// the sample of `name` with the label `state`, or "" where the text holds none
std::string sample(const std::string& text, const std::string& name, const std::string& state) {
    const std::string head = "lamina:" + name + "{";
    for (size_t at = text.find(head); at != std::string::npos; at = text.find(head, at + 1)) {
        const size_t end = text.find('\n', at);
        const std::string line = text.substr(at, end - at);
        if (line.find("state=\"" + state + "\"}") != std::string::npos) return line.substr(line.rfind(' ') + 1);
    }
    return "";
}

/// the sample of vLLM's `name` (no label but the model's), or ""
std::string vllm_sample(const std::string& text, const std::string& name) {
    const size_t at = text.find("\n" + name + "{");
    if (at == std::string::npos) return "";
    const std::string line = text.substr(at + 1, text.find('\n', at + 1) - at - 1);
    return line.substr(line.rfind(' ') + 1);
}

}   // namespace

int main() {
    // four slots, as the adapter's slots_view() gives them: one idle, one reading its prompt, two decoding
    const json m = {{"model", "m"},
                    {"live",
                     {{"state", "generating"},
                      {"queued", 1},
                      {"waiting", 2},
                      {"admitting", 3},
                      {"slots",
                       {{{"slot", 0}, {"state", "idle"}},
                        {{"slot", 1}, {"state", "reading"}},
                        {{"slot", 2}, {"state", "decoding"}},
                        {{"slot", 3}, {"state", "decoding"}}}}}}};
    const std::string text = lamina::prometheus::render(m, lamina::prometheus::Latencies().snapshot());
    CHECK(sample(text, "live_slots", "idle") == "1");
    CHECK(sample(text, "live_slots", "reading") == "1");
    CHECK(sample(text, "live_slots", "decoding") == "2");
    CHECK(sample(text, "live_state", "generating") == "1");
    CHECK(vllm_sample(text, "vllm:num_requests_waiting") == "6");   // before the engine, its lines, a slot's line

    std::printf(fails ? "prometheus_test: %d failed\n" : "prometheus_test: all passed\n", fails);
    return fails ? 1 : 0;
}
