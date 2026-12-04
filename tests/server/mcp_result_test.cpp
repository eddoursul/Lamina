// An MCP tool result as the content parts the model reads: text blocks joined, other blocks named; pictures and videos
// (image blocks, embedded resources and resource links of an image/* or video/* type) as the server's media hook gives
// them, a link's media fragment (#t=) as the part of the video, and the text cap over the parts. (CPU only.)
#include "check.hpp"
#include "mcp.hpp"

#include <string>
#include <vector>

using lamina::json;

static json result(const json& content) { return {{"content", content}}; }

int main() {
    // text alone: one text part, the blocks a line apart; no hook, so a picture is named as before
    const json text_only = result(json::array({{{"type", "text"}, {"text", "a"}}, {{"type", "text"}, {"text", "b"}}}));
    CHECK(lamina::result_parts(text_only) == json::array({{{"type", "text"}, {"text", "a\nb"}}}));
    CHECK(lamina::parts_text(lamina::result_parts(text_only)) == "a\nb");
    const json image = {{"type", "image"}, {"data", "AAAA"}, {"mimeType", "image/png"}};
    CHECK(lamina::parts_text(lamina::result_parts(result(json::array({image})))) ==
          "[image (image/png, 3 bytes): not shown to the model]");
    CHECK(lamina::parts_text(lamina::result_parts(
              result(json::array({{{"type", "audio"}, {"data", "AAAA"}, {"mimeType", "audio/wav"}}})))) ==
          "[audio (audio/wav, 3 bytes): not shown to the model]");

    // the hook: what it was asked, and a part where it reads one
    std::vector<json> asked;
    const lamina::McpMedia take = [&](const json& m) -> json {
        asked.push_back(m);
        const std::string url = m.contains("url") ? m["url"].get<std::string>() : "lamina-media:x";
        return m["kind"] == "video" ? json{{"type", "video_url"}, {"video_url", {{"url", url}}}}
                                    : json{{"type", "image_url"}, {"image_url", {{"url", url}}}};
    };
    json parts = lamina::result_parts(
        result(json::array({{{"type", "text"}, {"text", "before"}}, image, {{"type", "text"}, {"text", "after"}}})),
        take);
    CHECK(parts.size() == 3 && parts[1]["type"] == "image_url" && parts[2]["text"] == "after");
    CHECK(asked.size() == 1 && asked[0] == json({{"kind", "image"}, {"mimeType", "image/png"}, {"data", "AAAA"}}));
    CHECK(lamina::parts_text(parts) == "before\nafter");

    // a hook that reads none says why, in the block's note
    const lamina::McpMedia refuse = [](const json&) -> json { return "no encoder"; };
    CHECK(lamina::parts_text(lamina::result_parts(result(json::array({image})), refuse)) ==
          "[image (image/png, 3 bytes): not shown to the model: no encoder]");

    // an embedded resource's video bytes; its text as before
    asked.clear();
    parts = lamina::result_parts(
        result(json::array({{{"type", "resource"},
                             {"resource", {{"uri", "file:///v.mp4"}, {"mimeType", "video/mp4"}, {"blob", "AAAA"}}}},
                            {{"type", "resource"}, {"resource", {{"uri", "file:///a.txt"}, {"text", "notes"}}}}})),
        take);
    CHECK(asked.size() == 1 && asked[0] == json({{"kind", "video"}, {"mimeType", "video/mp4"}, {"data", "AAAA"}}));
    CHECK(parts.size() == 2 && parts[0]["type"] == "video_url" && parts[1]["text"] == "notes");
    CHECK(lamina::parts_text(lamina::result_parts(
              result(json::array(
                  {{{"type", "resource"}, {"resource", {{"uri", "x"}, {"mimeType", "video/mp4"}, {"blob", "AAAA"}}}}})),
              refuse)) == "[resource x (video/mp4), not shown: no encoder]");

    // resource links: a file or http(s) URI of a picture or video type; its media fragment as the video's part
    auto link = [&](const std::string& uri, const char* mime = "video/mp4") {
        asked.clear();
        json block = {{"type", "resource_link"}, {"uri", uri}, {"name", "clip"}};
        if (mime != nullptr) block["mimeType"] = mime;
        return lamina::result_parts(result(json::array({block})), take);
    };
    auto range = [&](const std::string& uri) {
        link(uri);
        if (asked.size() != 1) return json("not asked");
        json r = json::object();
        for (const char* k : {"video_start", "video_end"})
            if (asked[0].contains(k)) r[k] = asked[0][k];
        r["url"] = asked[0]["url"];
        return r;
    };
    CHECK(range("file:///D:/v.mp4") == json({{"url", "file:///D:/v.mp4"}}));
    CHECK(range("file:///D:/v.mp4#t=10,1:00") ==
          json({{"video_start", 10.0}, {"video_end", 60.0}, {"url", "file:///D:/v.mp4"}}));
    CHECK(range("https://x.org/v.mp4#t=npt:1:02:03.5") ==
          json({{"video_start", 3723.5}, {"url", "https://x.org/v.mp4"}}));
    CHECK(range("file:///v.mp4#t=,20") == json({{"video_end", 20.0}, {"url", "file:///v.mp4"}}));
    CHECK(range("file:///v.mp4#xywh=1,2,3,4&t=5") == json({{"video_start", 5.0}, {"url", "file:///v.mp4"}}));
    CHECK(range("file:///v.mp4#t=npt%3A7.25") == json({{"video_start", 7.25}, {"url", "file:///v.mp4"}}));
    CHECK(range("file:///v.mp4#t=10,5&t=2,4") ==
          json({{"video_start", 2.0}, {"video_end", 4.0}, {"url", "file:///v.mp4"}}));
    // forms it does not read: the whole video, the fragment dropped
    for (const char* uri :
         {"file:///v.mp4#t=0", "file:///v.mp4#t=20,10", "file:///v.mp4#t=10,", "file:///v.mp4#t=1:60",
          "file:///v.mp4#t=smpte:0:00:10", "file:///v.mp4#t=", "file:///v.mp4#t=2,4&t=x", "file:///v.mp4#page=2"})
        CHECK(range(uri) == json({{"url", "file:///v.mp4"}}));
    // a picture's link: no part of it
    link("file:///p.png#t=5", "image/png");
    CHECK(asked.size() == 1 && !asked[0].contains("video_start") && asked[0]["url"] == "file:///p.png");
    // another scheme, or no media type: the link as text, the hook not asked
    CHECK(lamina::parts_text(link("mcp://server/v.mp4")) == "[resource link: clip mcp://server/v.mp4]" &&
          asked.empty());
    CHECK(lamina::parts_text(link("file:///v.mp4", nullptr)) == "[resource link: clip file:///v.mp4]" && asked.empty());
    CHECK(lamina::parts_text(link("file:///notes.txt", "text/plain")) == "[resource link: clip file:///notes.txt]");
    CHECK(
        lamina::parts_text(lamina::result_parts(
            result(json::array(
                {{{"type", "resource_link"}, {"uri", "file:///v.mp4"}, {"mimeType", "video/mp4"}, {"name", "clip"}}})),
            refuse)) == "[resource link: clip file:///v.mp4, not shown: no encoder]");

    // the cap: over the text parts in order, the pictures and videos kept
    size_t full = 0;
    const json pic = {{"type", "image_url"}, {"image_url", {{"url", "lamina-media:x"}}}};
    json capped = lamina::cap_parts(
        json::array({{{"type", "text"}, {"text", "abcdef"}}, pic, {{"type", "text"}, {"text", "ghij"}}}), 8, &full);
    CHECK(full == 10);
    CHECK(capped.size() == 3 && capped[0]["text"] == "abcdef" && capped[1] == pic &&
          capped[2]["text"] == "gh\n\n[... truncated: the tool returned 10 characters; only the first 8 are shown]");
    capped = lamina::cap_parts(
        json::array({{{"type", "text"}, {"text", "abcdef"}}, pic, {{"type", "text"}, {"text", "ghij"}}}), 6, &full);
    CHECK(capped.size() == 2 && capped[1] == pic &&
          capped[0]["text"] ==
              "abcdef\n\n[... truncated: the tool returned 10 characters; only the first 6 are shown]");
    const json under = json::array({{{"type", "text"}, {"text", "abc"}}, pic});
    CHECK(lamina::cap_parts(under, 3, &full) == under && full == 3);
    CHECK(lamina::cap_parts(under, 0) == under);
    // a cut counts characters, not bytes
    capped = lamina::cap_parts(json::array({{{"type", "text"}, {"text", "\xc3\xa9\xc3\xa9\xc3\xa9"}}}), 2, &full);
    CHECK(full == 3 && lamina::parts_text(capped).rfind("\xc3\xa9\xc3\xa9\n\n[... truncated", 0) == 0);

    if (fails == 0) std::printf("mcp_result_test: ok\n");
    return fails == 0 ? 0 : 1;
}
