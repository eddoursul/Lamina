// src/core/peer_rules.cpp - --p2p's rules and a check's lines (peer_link.hpp): plain C++, no CUDA (peer_pick_test
// builds it alone).
#include <cctype>
#include <cstdio>
#include <sstream>

#include "lamina/core/peer_link.hpp"

namespace lamina::core {
namespace {

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char) s[a])) ++a;
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

std::string lower(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

}   // namespace

bool parse_peer_rules(const std::string& text, std::vector<PeerRule>& rules, std::string& err) {
    rules.clear();
    const std::string t = trim(text);
    if (t.empty() || lower(t) == "auto") return true;
    if (lower(t) == "off") {
        rules.push_back({"*", "*", "off"});
        return true;
    }
    for (size_t at = 0; at <= t.size();) {
        const size_t comma = std::min(t.find(',', at), t.size());
        const std::string r = trim(t.substr(at, comma - at));
        at = comma + 1;
        if (r.empty()) continue;
        const size_t eq = r.rfind('=');
        const size_t plus = r.find('+');
        if (eq == std::string::npos || plus == std::string::npos || plus > eq) {
            if (eq != std::string::npos && trim(r.substr(0, eq)) == "*") {   // "*=MODE": every pair
                rules.push_back({"*", "*", trim(r.substr(eq + 1))});
            } else {
                err = "\"" + r + "\": a rule is CARD+CARD=MODE (* any card; MODE auto, off, both or one of the pair)";
                return false;
            }
        } else {
            rules.push_back({trim(r.substr(0, plus)), trim(r.substr(plus + 1, eq - plus - 1)), trim(r.substr(eq + 1))});
        }
        PeerRule& got = rules.back();
        if (got.a.empty() || got.b.empty() || got.mode.empty()) {
            err = "\"" + r + "\": a card or the mode is missing";
            return false;
        }
        const std::string m = lower(got.mode);
        if (m == "auto" || m == "off" || m == "both") got.mode = m;
    }
    return true;
}

std::string check_line(int i, int j, const PeerCheck& c, int s) {
    char b[200];
    std::snprintf(b, sizeof b, "%d %d %d %d %d %.9g %.9g %.9g %.9g", i, j, s, c.offered[s] ? 1 : 0, c.right[s] ? 1 : 0,
                  c.t[s][0][0], c.t[s][0][1], c.t[s][1][0], c.t[s][1][1]);
    return b;
}

bool parse_check_line(const std::string& line, int& i, int& j, PeerCheck& c) {
    std::istringstream in(line);
    int s = -1, offered = 0, right = 0;
    double t[4] = {};
    if (!(in >> i >> j >> s >> offered >> right >> t[0] >> t[1] >> t[2] >> t[3]) || s < 0 || s > 3) return false;
    c.done = true;
    c.offered[s] = offered != 0;
    c.right[s] = right != 0;
    c.t[s][0][0] = t[0];
    c.t[s][0][1] = t[1];
    c.t[s][1][0] = t[2];
    c.t[s][1][1] = t[3];
    return true;
}

}   // namespace lamina::core
