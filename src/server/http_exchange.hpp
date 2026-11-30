// src/server/http_exchange.hpp - the HTTP side's own parts, shared by http_server.cpp and the APIs' routes
// (http_openai.cpp, http_anthropic.cpp, http_responses.cpp): one request's exchange (its answer, its monitor record,
// its client watch), a streamed answer, the error answers' forms, a request field read as Python's int().
#pragma once

#include "service.hpp"

#include <httplib.h>

#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace lamina {
class HttpServer;
}

namespace lamina::http {

/// llama-server's error answer, {"error": {"type": type, "code": code, "message": message}}: the type and the
/// code where given
json error_json(const std::string& message, std::string_view type = {}, std::string_view code = {});
/// a server error in the Responses API's shape
json responses_server_error(const std::string& message);

/// explicit model controls must not interrupt running or queued requests: a 409
struct ModelBusy : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// int() of a request field: an int, a float (truncated), a bool or a string of digits; RequestError otherwise
int64_t py_int(const json& v);
/// `or` of request fields as Python reads them: the first truthy one
const json& first_truthy(std::initializer_list<const json*> vs);
/// the API key a request sends: "Authorization: Bearer KEY", else x-api-key (Anthropic's)
std::string given_key(const httplib::Request& req);

struct Watch;

/// one request: its answer, its monitor record, its client watch, what it holds (given back by finish())
class Exchange {
public:
    Exchange(Service& svc, HttpServer& server, const httplib::Request& req, httplib::Response& res);
    /// every way out, an exception past do_post's handlers too: what the request held is given back
    ~Exchange();

    Service& svc;
    HttpServer& server;
    const httplib::Request& req;
    httplib::Response& res;
    std::string path;
    std::shared_ptr<json> record;     // #332: this request's monitor record, when the monitor is on
    std::shared_ptr<Cancel> cancel;   // (before watch: its thread reads it until watch is gone)
    std::shared_ptr<Watch> watch;     // #430 #431: cancels the request when its client hangs up
    bool reserved = false, streaming = false, finished = false;

    std::string header(const char* name) const { return req.get_header_value(name); }
    std::optional<std::string> param(const char* name) const;
    /// fields of the request's monitor record
    void note(const json& values);
    /// #321: the CORS headers, for an API path and an origin the config lists in cors_origins
    void cors();
    /// a JSON answer (the monitor's record keeps its status and its start); `retry_after`: the Retry-After header
    void reply(int code, const json& obj, const json& headers = json::object(),
               std::optional<int> retry_after = std::nullopt);
    /// an answer that is not JSON (an asset, an image)
    void raw(int code, std::string body, const char* type, const char* cache = nullptr);
    /// the API key is right (or none is set); a 401 otherwise
    bool authorized();
    /// a web page of another origin sent this (its Origin is neither this server's address nor a trusted origin)
    bool foreign_origin();
    /// without an API key, a /v1 POST from a browser page of another site would burn GPU time: an Origin must name an
    /// allowed page, and the body must be JSON then
    bool foreign_page();
    /// only JSON (no form can send it without a preflight, which is never granted) and no foreign Origin
    bool own_page(const std::string& what);
    /// a web page of another origin must not have a file (this computer's or a network share's) read as an image or a
    /// video
    void no_local_images(const json& messages);
    /// a control request's body is small; a 413 otherwise
    bool control_body();
    /// #430 #431: the request is cancelled as soon as its client hangs up (checked every 0.5 s)
    Cancel& watch_client();
    /// the end of a POST (Python's finally): what this request held is given back, its record closed
    void finish();
    /// what the monitor keeps of the answer, without changing it
    void capture(const std::string& api, const json& item);
    /// a streamed answer's status and headers
    void sse_headers();
};

/// a streamed answer (text/event-stream): `body` writes it on the connection's thread after the route returned
void stream(std::shared_ptr<Exchange> x, std::function<void(httplib::DataSink&)> body);
/// false: the client is gone
bool write(httplib::DataSink& sink, const std::string& data);

// ---- the APIs' routes: OpenAI's Chat Completions and llama-server's own (http_openai.cpp)
void post_openai(std::shared_ptr<Exchange> xp, json req);
void post_tokenize(Exchange& x, const json& req);
void post_detokenize(Exchange& x, const json& req);
void post_apply_template(Exchange& x, json req);
void post_choose(Exchange& x, const json& req);
// Anthropic's Messages (http_anthropic.cpp)
void post_anthropic(std::shared_ptr<Exchange> xp, json req);
void post_count_tokens(Exchange& x, json req);
// OpenAI's Responses (http_responses.cpp)
void post_responses(std::shared_ptr<Exchange> xp, json req);

}   // namespace lamina::http
