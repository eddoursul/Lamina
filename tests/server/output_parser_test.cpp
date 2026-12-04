// The output parser fed in pieces, in both chat forms: each reply below (Qwen's form: the replies of the port's parser
// checks, of the HTTP tests' scripts and edge cases, and Qwen4's compact flavor's; Inkling 2's block form) under each
// setting (thinking, tools, streamed calls, recovery, how the turn ended) gives, split in two at every character
// boundary, a character at a time and in random pieces, what it gives whole: the same events once a kind's text and a
// call's streamed arguments are joined, the same calls read from the reasoning, the same error. A streamed call's
// pieces come after its start, under its id, and join into JSON of the call's arguments. (CPU only.)
// --dump: every feed's events as they came (a call's by its number), for comparing two builds' parsers event for
// event (their outputs the same bytes).
#include "check.hpp"
#include "dialect.hpp"
#include "frontend.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <string_view>
#include <vector>

using lamina::Event;
using lamina::EventKind;
using lamina::json;

namespace {

const json kTools = json::parse(R"([
    {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                                                                         "limit": {"type": "integer"}}}},
    {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}},
    {"name": "edit", "parameters": {"type": "object", "properties": {"old": {"type": "string"},
                                                                    "new": {"type": "string"},
                                                                    "all": {"type": "boolean"}}}},
    {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
    {"name": "get_time", "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}}},
    {"name": "apply_patch", "parameters": {"type": "object", "properties": {"input": {"type": "string"}}}},
    {"name": "write_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                                                                          "content": {"type": "string"}}}}])");

const char* const kQwen[] = {
    // the port's parser checks
    "Let me think.\nOK.</think>\n\nThe answer is 4.",
    "thinking</think>\n\n<tool_call>\n<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n"
    "<parameter=limit>\n50\n</parameter>\n</function>\n</tool_call>",
    "hmm</think>\nSure:\n<tool_call>\n<function=bash>\n<parameter=command>\necho '</parameter>' && ls\n"
    "</parameter>\n</function>\n</tool_call>\n",
    "I'll call it.\n<tool_call>\n<function=read_file>\n<parameter=path>\nx\n</parameter>\n</function>\n"
    "</tool_call>\nnow wait</think>\n\nDone",
    "Plan: use `<tool_call>` blocks.</think>\n\nI'll use a <tool_call> block to read it.",
    "</think>\n\n```\n<tool_call>\n<function=bash>\n</function>\n</tool_call>\n```\nThat's the format.",
    "x</think>\n\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>",
    "x</think>\n\n<tool_call>\n<parameter=bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>",
    "x</think>\n\n<function=read_file>\n<parameter=path>\nq.py\n</parameter>\n</function>\n</tool_call>",
    "x</think>\n\n<tool_call>\n<function=read_file>\n<parameter=path>\na\n</parameter>\n</function>\n"
    "<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
    "He wrote \"</think>\" there. Still thinking.</think>\n"
    "Answer: \xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x98\x80",
    "unterminated <tool_call>\n<function=bash>\n<parameter=command>\nls",
    "a</think>\n\n<tool_call>\n<function=edit>\n<parameter=old>\nline1\nline2\n</parameter>\n<parameter=new>\n"
    "new \xC3\xA9 \"q\"\n</parameter>\n<parameter=all>\ntrue\n</parameter>\n</function>\n</tool_call>",
    "no think end, cut off",
    "</think>\n\nPlain answer with <tool_call> but no tools declared.",
    // the HTTP tests' scripts (tests/server/test_http.py)
    "Let me think about it.</think>\n\nHello there, this is the answer.",
    "Checking the weather.</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
    "</function>\n</tool_call>",
    "</think>\n\n{\"name\": \"Ada\", \"age\": 36}",
    "Short thought.</think>\n\nOne. Two. STOP here. Three.",
    "Plain answer without thinking markers.",
    "Thinking.</think>\n\nThe file says: <think> is a tag and </tool_call> too.",
    "Two calls.</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n"
    "</tool_call>\n<tool_call>\n<function=get_time>\n<parameter=zone>\nUTC\n</parameter>\n</function>\n</tool_call>",
    "The marker is `<|im_end|>` in its text.</think>\n\nThe `<|im_end|>` token ends a turn.",
    "A thought.</think>\n\n<tool_call>\n<function=get_time>\n</function>\n<parameter=zone\n</tool_call>",
    "</think>\n\n<tool_call>\n<function=apply_patch>\n<parameter=input>\n*** Begin Patch\n*** End Patch\n"
    "</parameter>\n</function>",
    "</think>\n\n<tool_call>\n<function=get_weather >\n<parameter=city>\n123\n</parameter>\n</function>\n</tool_call>",
    // calls inside the reasoning: made acts by </think>, quoted by text after them, or the turn ends on them
    "First.\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>\n"
    "</think>\n\n",
    "First.\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>\n"
    "Then more thought.</think>\n\nAnswer.",
    "First.\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>\n"
    "<tool_call>\n<function=get_time>\n<parameter=zone>\nUTC\n</parameter>\n</function>\n</tool_call>\n\n</think>",
    "First.\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
    "Use the form `<tool_call>` inline. And a fence:\n```\n<tool_call>\n<function=bash>\n</function>\n"
    "</tool_call>\n```\n</think>\n\nOK",
    "Mid <tool_call> sentence.\n<tool_call>\n<function=nope>\n</function>\n</tool_call>\nAfter.</think>\n\nx",
    // a quoted </think>, a held one at the end, CRLF
    "The tag '</think>' is quoted, and `</think>` too, and \"</think>\".</think>\n\nEnd.",
    "Ends on a quote '</think>",
    "Ends held </think>",
    "</think>",
    "Thought.</think>\r\n\r\nWindows lines.\r\n",
    // the answer: text around a call, code and inline code, prose that names the tag, values with tags and newlines
    "</think>\n\nBefore.\n\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n"
    "</function>\n</tool_call>\n\nAfter.",
    "</think>\n\nInline `<tool_call>\n<function=bash>` here.\nNext line.",
    "</think>\n\n~~~\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n"
    "</tool_call>\n~~~\nDone.",
    "</think>\n\n<tool_call>\nnot a call at all\n</tool_call>\nText.",
    "</think>\n\n<tool_call> and prose that names it.",
    "</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nNew\nYork\n\n</parameter>\n</function>\n"
    "</tool_call>",
    "</think>\n\n<tool_call>\n<function=write_file>\n<parameter=path>\nd.md\n</parameter>\n<parameter=content>\n"
    "The call ends with </parameter> then </function> and </tool_call>.\n</parameter>\n</function>\n</tool_call>",
    "</think>\n\n<tool_call>\n<function=edit>\n<parameter=old>\na\n</parameter>\n<parameter=new>\nb\n</parameter>\n"
    "<parameter=all>\nTrue\n</parameter>\n</function>\n</tool_call>",
    "</think>\n\n<tool_call>\n<function=read_file>\n<parameter=path>\n"
    "\xC3\xA9\xC3\xA8 \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x9A\x80\n</parameter>\n<parameter=limit>\n10\n</parameter>\n"
    "</function>\n</tool_call>",
    "</think>\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nx\n</parameter>\n</function>",
    "</think>\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nx",
    "</think>\n\n<tool_call>\n<function=undeclared>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>",
    // recovery's forms: a bare <function=, a <parameter= opener, a JSON call (fenced too), a batch in one wrapper
    "</think>\n\nText.\n<function=get_weather>\n<parameter=city>\nLima\n</parameter>\n</function>\nMore.",
    "</think>\n\n<function=get_weather>\n<parameter=city>\nLima\n</parameter>\n</function>",
    "</think>\n\nA line: <function=get_weather> inside.\n",
    "</think>\n\n<tool_call>\n```json\n{\"name\": \"get_time\", \"arguments\": {\"zone\": \"CET\"}}\n```\n"
    "</tool_call>",
    "</think>\n\n<tool_call>\n{\"name\": \"undeclared\", \"arguments\": {}}\n</tool_call>",
    "</think>\n\n<tool_call>\n<parameter=get_time>\n<parameter=zone>\nUTC\n</parameter>\n</function>\n"
    "<parameter=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>",
    "</think>\n\n<tool_call>\n<parameter=\nget_time>\n</function>\n</tool_call>",
    "</think>\n\n<tool_call>\n```\nnot json\n```\n</tool_call>",
    // spaces before a call, an indented call without its <tool_call>, a function without parameters before
    // another in its wrapper
    "</think>\n\nText.  <tool_call>\n<function=get_weather>\n<parameter=city>\nLima\n</parameter>\n</function>\n"
    "</tool_call>",
    "</think>\n\nText.\n  <function=get_weather>\n<parameter=city>\nLima\n</parameter>\n</function>",
    "</think>\n\n<tool_call>\n<function=get_time>\n</function>\n<function=bash>\n<parameter=command>\nls\n"
    "</parameter>\n</function>\n</tool_call>",
};

// Qwen's compact flavor (Qwen4's): the answer right after </think>
const char* const kCompact[] = {
    "I'm\nthinking</think>Hello, world!\nWhat's up?",
    "The command is `ls`</think>Run `ls`.",
    "He said \"hi\"</think>Hi!",
    "The tag `</think>` ends it, and '</think>' too.</think>Done.",
    "Need Paris.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n"
    "</tool_call><tool_call>\n<function=get_time>\n<parameter=zone>\nUTC\n</parameter>\n</function>\n</tool_call>",
    "Need Paris.</think>Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
    "</function>\n</tool_call>",
    "First.\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call></think>",
    "Ends held `</think>",
};

// the block form, its tags as text (blocks_control makes them the parser's control characters)
const char* const kBlocks[] = {
    "<|message_model|><|content_thinking|>Let me write it.<|end_message|><|message_model|><|content_text|>"
    "Here it is.<|end_message|><|message_model|>write_file<|content_invoke_tool_json|>"
    "{\"name\":\"write_file\",\"args\":{\"content\":\"a \\\"q\\\" and a \\\\ and {braces}\\n\",\"path\":\"n.txt\"}}"
    "<|end_message|>",
    "<|message_model|><|content_text|>One.<|end_message|><|message_model|><|content_text|>Two.<|end_message|>",
    "<|message_model|><|content_thinking|>A.<|end_message|><|message_model|><|content_thinking|>B.<|end_message|>"
    "<|message_model|><|content_text|>C.<|end_message|>",
    "Unopened text, then<|message_model|><|content_text|> a block.<|end_message|>",
    "<|message_model|>get_time<|content_invoke_tool_json|>{\"name\": \"get_time\", \"args\": {\"zone\": \"UTC\"}}"
    "<|end_message|><|message_model|><|content_text|>After.<|end_message|>",
    "<|message_model|>get_time<|content_invoke_tool_json|>"
    "{\"name\": \"get_time\", \"args\": \"{\\\"zone\\\": \\\"UTC\\\"}\"}<|end_message|>",
    "<|message_model|>get_time<|content_invoke_tool_json|>"
    "{\"name\": \"get_time\", \"args\": {\"zone\": [1, {\"x\": \"}\"}]}}<|end_message|>",
    "<|message_model|>get_time<|content_invoke_tool_json|>"
    "{\"name\": \"get_time\", \"arguments\": {\"zone\": \"UTC\"}, \"args\": {\"no\": 1}}<|end_message|>",
    "<|message_model|>get_time<|content_invoke_tool_json|>{not json<|end_message|><|message_model|>"
    "<|content_text|>Next.<|end_message|>",
    "<|message_model|>get_time<|content_invoke_tool_json|>{\"name\": \"get_time\", \"args\": {\"zone\": \"U",
    "<|message_model|><|content_text|>Cut inside text",
    "<|message_model|><|content_invoke_tool_json|>{\"name\": \"bash\", \"args\": {\"command\": \"ls\"}}<|end_message|>",
    "<|message_model|><|content_thinking|>\xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x98\x80<|end_message|>"
    "<|message_model|><|content_text|>\xF0\x9F\x9A\x80<|end_message|>",
    "<|message_model|><|content_thinking|>Thinking<|message_model|><|content_text|>Text with no end, a new block "
    "opens.<|end_message|>",
    "<|message_model|>get_time<|content_invoke_tool_json|>"
    "{\"name\": \"get_time\", \"args\": \"{\\\"zone\\\": \\\"UTC\\\"}\", \"arguments\": {\"no\": 1}}<|end_message|>",
};

struct Setting {
    bool blocks, compact, thinking, tools, stream, recover;
    const char* reason;
};

/// an event as compared: a kind's text joined across its pieces, a call by its order of appearance
struct Ev {
    EventKind kind;
    std::string text, name;
    json args;
    int call = -1;
    bool operator==(const Ev&) const = default;
};

struct Reply {
    std::vector<Ev> evs;
    int rescued = 0, refused = 0;
    std::string error;
    bool operator==(const Reply&) const = default;
};

std::string describe(const Reply& r) {
    if (!r.error.empty()) return "error: " + r.error;
    std::string s;
    for (const Ev& e : r.evs) {
        s += std::string(lamina::event_kind_name(e.kind)) + "(";
        if (e.call >= 0) s += "#" + std::to_string(e.call) + " " + e.name + " ";
        s += lamina::py_dumps(json(e.text)) + (e.args.is_null() ? "" : " " + lamina::py_dumps(e.args)) + ") ";
    }
    return s + "rescued " + std::to_string(r.rescued) + " refused " + std::to_string(r.refused);
}

int stream_fails = 0;
bool g_dump = false;   ///< --dump

/// --dump: a feed's events as they came, a call's by its number, then the counts or the error
void dump(const std::string& label, const std::vector<Event>& evs, const lamina::OutputParser* p,
          const std::string& error) {
    std::string out = label + "\n";
    std::vector<std::string> ids;
    for (const Event& e : evs) {
        out += std::string("  ") + lamina::event_kind_name(e.kind);
        if (e.call != nullptr) {
            const auto at = std::find(ids.begin(), ids.end(), e.call->id);
            out += " #" + std::to_string(at - ids.begin()) + " " + e.call->name;
            if (at == ids.end()) ids.push_back(e.call->id);
            if (e.kind == EventKind::kToolCall) out += " " + lamina::py_dumps(e.call->arguments);
        }
        out += " " + lamina::py_dumps(json(e.text)) + "\n";
    }
    out += error.empty() ? "  rescued " + std::to_string(p->rescued) + " refused " + std::to_string(p->refused) + "\n"
                         : "  error " + error + "\n";
    std::fputs(out.c_str(), stdout);
}

/// the reply fed in these pieces, and its stream's own checks (a call's pieces after its start, joining into JSON
/// of its arguments)
Reply run(const Setting& s, const std::vector<std::string_view>& pieces, const std::string& label) {
    const std::unique_ptr<lamina::OutputParser> p = lamina::make_output_parser(
        s.blocks, s.thinking, s.tools ? kTools : json(nullptr), s.stream, s.recover, s.compact);
    std::vector<Event> evs;
    Reply r;
    try {
        for (const std::string_view piece : pieces)
            for (Event& e : p->feed(piece)) evs.push_back(std::move(e));
        for (Event& e : p->finish(s.reason)) evs.push_back(std::move(e));
    } catch (const lamina::ToolCallError& e) {
        r.error = e.what();
        if (g_dump) dump(label, evs, p.get(), r.error);
        return r;
    }
    if (g_dump) dump(label, evs, p.get(), "");
    r.rescued = p->rescued;
    r.refused = p->refused;
    std::vector<std::string> ids;
    std::map<int, std::string> started, joined;
    auto fail = [&](const std::string& what) {
        if (++stream_fails <= 10) std::fprintf(stderr, "FAIL %s: %s\n", label.c_str(), what.c_str());
    };
    for (const Event& e : evs) {
        Ev v{e.kind, e.text, "", nullptr, -1};
        if (e.call != nullptr) {
            const auto at = std::find(ids.begin(), ids.end(), e.call->id);
            v.call = (int) (at - ids.begin());
            if (at == ids.end()) ids.push_back(e.call->id);
            v.name = e.call->name;
            if (e.kind == EventKind::kToolCall) v.args = e.call->arguments;
        }
        if (e.kind == EventKind::kToolStart) started[v.call] = v.name;
        if (e.kind == EventKind::kToolArgs) {
            if (!started.count(v.call)) fail("a call's arguments before its start");
            joined[v.call] += e.text;
        }
        if (e.kind == EventKind::kToolCall && started.count(v.call)) {
            json streamed;
            if (!lamina::py_loads(joined[v.call], streamed) || streamed != v.args)
                fail("streamed arguments " + joined[v.call] + " for the call's " + lamina::py_dumps(v.args));
        }
        const bool joins =
            e.kind == EventKind::kReasoning || e.kind == EventKind::kContent || e.kind == EventKind::kToolArgs;
        if (joins && !r.evs.empty() && r.evs.back().kind == v.kind && r.evs.back().call == v.call)
            r.evs.back().text += v.text;
        else r.evs.push_back(std::move(v));
    }
    return r;
}

/// where a piece may end: between UTF-8 characters (the detokenizer hands whole characters on)
std::vector<size_t> boundaries(std::string_view text) {
    std::vector<size_t> out;
    for (size_t i = 1; i < text.size(); ++i)
        if (((unsigned char) text[i] & 0xC0) != 0x80) out.push_back(i);
    return out;
}

}   // namespace

int main(int argc, char** argv) {
    g_dump = argc > 1 && std::string_view(argv[1]) == "--dump";
    enum class Form { kQwen, kCompact, kBlocks };
    std::vector<std::pair<std::string, Form>> replies;
    for (const char* t : kQwen) replies.emplace_back(t, Form::kQwen);
    for (const char* t : kCompact) replies.emplace_back(t, Form::kCompact);
    for (const char* t : kBlocks) replies.emplace_back(lamina::blocks_control(t, lamina::BlockTags{}), Form::kBlocks);
    std::mt19937 rng(7);
    long feeds = 0;
    int differ = 0;
    for (size_t ri = 0; ri < replies.size(); ++ri) {
        const auto& [text, form] = replies[ri];
        const bool blocks = form == Form::kBlocks;
        const std::string_view all(text);
        const std::vector<size_t> cuts = boundaries(all);
        for (int bits = 0; bits < 32; ++bits) {
            const Setting s{
                blocks,          form == Form::kCompact,       (bits & 1) != 0, (bits & 2) != 0, (bits & 4) != 0,
                (bits & 8) != 0, bits & 16 ? "length" : "stop"};
            const std::string name = (blocks                   ? "block reply "
                                      : form == Form::kCompact ? "compact reply "
                                                               : "reply ") +
                                     std::to_string(ri) + ", setting " + std::to_string(bits);
            const Reply whole = run(s, {all}, name + ", whole");
            auto check = [&](const std::vector<std::string_view>& pieces, const std::string& how) {
                ++feeds;
                const Reply got = run(s, pieces, name + ", " + how);
                if (got == whole) return;
                if (++differ <= 10)
                    std::fprintf(stderr, "FAIL %s, %s:\n  whole: %s\n  split: %s\n", name.c_str(), how.c_str(),
                                 describe(whole).c_str(), describe(got).c_str());
            };
            for (const size_t k : cuts) check({all.substr(0, k), all.substr(k)}, "split at " + std::to_string(k));
            std::vector<std::string_view> chars;
            size_t at = 0;
            for (const size_t k : cuts) {
                chars.push_back(all.substr(at, k - at));
                at = k;
            }
            chars.push_back(all.substr(at));
            check(chars, "a character at a time");
            for (int round = 0; round < 8; ++round) {
                std::vector<std::string_view> pieces;
                size_t from = 0, c = 0;
                while (c < cuts.size()) {
                    c += std::uniform_int_distribution<size_t>(1, 13)(rng) - 1;
                    if (c >= cuts.size()) break;
                    pieces.push_back(all.substr(from, cuts[c] - from));
                    from = cuts[c++];
                }
                pieces.push_back(all.substr(from));
                check(pieces, "random pieces " + std::to_string(round));
            }
        }
    }
    CHECK(differ == 0);
    CHECK(stream_fails == 0);
    if (fails == 0)
        std::printf("output_parser_test: OK (%zu replies, 32 settings each, %ld feeds)\n", replies.size(), feeds);
    else std::fprintf(stderr, "%d feeds differ from the whole reply, %d stream checks failed\n", differ, stream_fails);
    return fails == 0 ? 0 : 1;
}
