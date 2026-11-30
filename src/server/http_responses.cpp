// src/server/http_responses.cpp - OpenAI's Responses route (#451): stateless, on the chat path.
#include "http_exchange.hpp"

#include "api.hpp"
#include "frontend.hpp"
#include "log.hpp"
#include "responses.hpp"
#include "structured.hpp"

#include <algorithm>

namespace lamina::http {
namespace {
constexpr double kCodexBeatS = 15;   // a Responses stream's in_progress while a prompt is read

void responses_ready(std::shared_ptr<Exchange> xp, const json& req, std::vector<json> events) {
    if (!truthy(jget(req, "stream"))) {
        xp->reply(200, responses::collect(events));
        return;
    }
    stream(xp, [xp, events](httplib::DataSink& sink) {
        for (const auto& e : events)
            if (!write(sink, "event: " + jstr(e, "type") + "\ndata: " + py_dumps(e, false) + "\n\n")) {
                xp->note({{"outcome", "disconnected"}});
                return;
            }
    });
}

}   // namespace

void post_responses(std::shared_ptr<Exchange> xp, json req) {
    Exchange& x = *xp;
    Service& svc = x.svc;
    std::optional<std::vector<json>> title;
    try {
        if (svc.codex_thread_titles) title = responses::thread_title_events(req, svc.model_for(req));
    } catch (const responses::ResponsesError& e) {
        x.reply(e.status, e.body());
        return;
    }
    if (title) {
        responses_ready(xp, req, *title);
        return;
    }
    Cancel& cancel = x.watch_client();   // #430 #431 (#1999: before prepare, which can take long)
    Prepared p;
    json tools;
    std::shared_ptr<responses::Assembler> asm_;
    std::shared_ptr<const Validator> validator;
    try {
        responses::check_request(req);
        json messages = responses::input_messages(req);
        responses::RequestTools rt = responses::request_tools(req);
        tools = rt.tools;
        const json kw = responses::template_kwargs(req, {{"reasoning_effort", svc.effort_default()}});
        try {
            x.no_local_images(messages);   // as on the chat route: no file read for a foreign page
        } catch (const std::invalid_argument& e) {
            throw responses::ResponsesError(e.what(), "input");
        }
        try {
            auto [m, v] = prepare_format(responses::text_format(req), messages, truthy(tools), xp->req.body,
                                         {"text", "format", "schema"});
            messages = std::move(m);
            validator = v;
        } catch (const std::invalid_argument& e) {
            throw responses::ResponsesError(replace_all(e.what(), "response_format", "text.format"), "text.format");
        }
        std::vector<std::string> fresh;
        {
            std::lock_guard<std::mutex> lk(svc.status_mu);
            for (const auto& s : rt.skipped)
                if (svc.hosted_tools_noted.insert(s).second) fresh.push_back(s);
        }
        if (!fresh.empty()) {
            std::sort(fresh.begin(), fresh.end());
            std::string list;
            for (const auto& s : fresh) list += (list.empty() ? "" : ", ") + s;
            log_line("/v1/responses: left out the hosted tools " + list + " (this server cannot run them)");
        }
        if (const json shared = svc.shared(); jget(req, "max_output_tokens").is_null() && shared.contains("max_tokens"))
            req["max_output_tokens"] = shared["max_tokens"];   // the shared Chat settings
        try {
            svc.reasoning_budget(req);
        } catch (const std::invalid_argument& e) {
            throw responses::ResponsesError(e.what(), "reasoning_budget_tokens");
        }
        try {
            stop_strings(req);
        } catch (const std::invalid_argument& e) {
            throw responses::ResponsesError(e.what(), "stop");
        }
        // a check whose message starts with the field's name: the param
        auto named = [](const std::function<void()>& check) {
            try {
                check();
            } catch (const std::invalid_argument& e) {
                const std::string m = e.what();
                throw responses::ResponsesError(m, m.substr(0, m.find(':')));
            }
        };
        named([&] { check_request_sampling(req); });   // the request is also the sampling dict
        svc.load();
        named([&] { svc.check_lora(req); });   // the engine's adapters: after the load, as on the chat routes
        // #924 (opt-in): a Codex compaction request is rendered with its conversation's tools, so its prompt starts as
        // the cached one did; the parser and the response keep the request's own tools
        json shown = svc.codex_compaction_cache ? responses::prompt_tools(req, tools) : tools;
        const json& mo = jget(req, "max_output_tokens");
        const int64_t max_out = truthy(mo) ? py_int(mo) : 0;
        try {
            try {
                p = svc.prepare(messages, shown, kw, max_out, std::nullopt, &req, &cancel);
            } catch (const RequestError&) {
                if (shown == tools) throw;
                shown = tools;   // too long with the kept tools: the request as sent
                p = svc.prepare(messages, shown, kw, max_out, std::nullopt, &req, &cancel);
            }
        } catch (const responses::ResponsesError&) {
            throw;
        } catch (const std::invalid_argument& e) {   // too long for the context, an image without vision
            const std::string m = e.what();
            throw responses::ResponsesError(m, "input",
                                            m.find("context") != std::string::npos ? "context_length_exceeded" : "");
        }
        if (svc.codex_compaction_cache) responses::prompt_made(req, shown);
        debug_request("responses", req, messages, tools, p.max_new, p.thinking, p.ids.size());
        const json& include = jget(req, "include");
        bool encrypted = false;
        if (include.is_array())
            for (const auto& i : include) encrypted = encrypted || i == "reasoning.encrypted_content";
        asm_ = std::make_shared<responses::Assembler>(req, svc.model_for(req), (int64_t) p.ids.size(), rt.names,
                                                      encrypted, validator != nullptr);
    } catch (const ClientGone&) {
        x.note({{"outcome", "disconnected"}});
        return;
    } catch (const responses::ResponsesError& e) {
        x.reply(e.status, e.body());
        return;
    } catch (const ModelBusy& e) {
        x.reply(409, responses::error_body(e.what(), "server_error", nullptr, "model_busy"));
        return;
    } catch (const GpuBusy& e) {
        x.reply(503, responses_server_error(e.what()));
        return;
    } catch (const EngineStarting& e) {
        x.reply(503, responses_server_error(e.what()));
        return;
    } catch (const EngineDied& e) {
        x.reply(503, responses_server_error(e.what()));
        return;
    }
    auto produce = [xp, req, p, tools, asm_, validator](const std::function<bool(const json*)>& out) {
        Exchange& x = *xp;
        auto emit = [&](const json& e) {
            x.capture("responses", e);
            return out(&e);
        };
        for (const auto& e : asm_->start())
            if (!emit(e)) return;
        json done;
        bool gone = false;
        x.svc.run(p.ids, p.thinking, tools, p.max_new, req, *x.cancel, std::nullopt,
                  [&](SinkKind kind, const json& v, const Event* ev) -> bool {
                      if (kind == SinkKind::kPing) return out(nullptr) || !(gone = true);
                      if (kind == SinkKind::kEvent) {
                          for (const auto& e : asm_->feed(*ev))
                              if (!emit(e)) return !(gone = true);
                      } else if (kind == SinkKind::kDone) {
                          done = v;
                      }
                      return true;
                  });
        if (gone || done.is_null() || jstr(done, "finish") == "cancel" || x.cancel->is_set()) return;
        std::function<std::string(const std::string&, const std::string&)> check;
        if (validator != nullptr)
            check = [validator](const std::string& text, const std::string& finish) {
                return validated_json(text, validator.get(), finish);
            };
        for (const auto& e : asm_->finish(done, check))
            if (!emit(e)) return;
    };
    if (!truthy(jget(req, "stream"))) {
        std::vector<json> items;
        try {
            produce([&](const json* e) {
                items.push_back(e != nullptr ? *e : json(nullptr));
                return true;
            });
        } catch (const StructuredOutputError& e) {
            x.reply(502, responses::error_body(e.what(), "server_error", nullptr, "structured_output_failed"));
            return;
        } catch (const QueueWaitExpired& e) {
            x.reply(429, responses::error_body(e.what(), "server_error", nullptr, "queue_wait_timeout"), json::object(),
                    1);
            return;
        } catch (const EngineDied& e) {
            x.reply(503, responses::error_body(died_text(e), "server_error", nullptr, "server_error"));
            return;
        } catch (const EngineNonFinite& e) {   // #879, twice: not the request's fault
            x.reply(503, responses_server_error(e.what()));
            return;
        } catch (const ToolCallError& e) {
            x.reply(502, responses::error_body(e.what(), "server_error", nullptr, "tool_call_failed"));
            return;
        } catch (const std::invalid_argument& e) {   // the engine's ERR line
            x.reply(500, responses_server_error(e.what()));
            return;
        }
        x.reply(200, responses::collect(items));
        return;
    }
    stream(xp, [xp, produce, asm_](httplib::DataSink& sink) {
        Exchange& x = *xp;
        double last = mono_s();
        bool gone = false;
        auto send = [&](const json& e) {
            return write(sink, "event: " + jstr(e, "type") + "\ndata: " + py_dumps(e, false) + "\n\n");
        };
        auto failed = [&](const std::string& message, const std::string& code) {
            const json e = asm_->failed(message, code);
            x.note({{"error", e["response"]["error"]}});
            send(e);
        };
        try {
            produce([&](const json* e) {
                bool ok;
                if (e == nullptr) {
                    // Codex's idle timeout counts events, not SSE comments: while a long prompt is read, a
                    // response.in_progress every kCodexBeatS tells it the server is still working
                    if (mono_s() - last >= kCodexBeatS) {
                        ok = send(asm_->in_progress());
                        last = mono_s();
                    } else {
                        ok = write(sink, ": keep-alive\n\n");
                    }
                } else {
                    ok = send(*e);
                    last = mono_s();
                }
                if (!ok) gone = true;
                return ok;
            });
            if (gone) {
                x.note({{"outcome", "disconnected"}});
                x.svc.note_client_disconnect(*x.cancel);
            }
        } catch (const EngineDied& e) {   // mid-stream: response.failed, then the stream ends
            failed(died_text(e), "server_error");
        } catch (const QueueWaitExpired& e) {
            failed(e.what(), "queue_wait_timeout");
        } catch (const StructuredOutputError& e) {
            failed(e.what(), "structured_output_failed");
        } catch (const std::invalid_argument& e) {   // the engine's ERR after the stream started
            failed(e.what(), "server_error");
        }
    });
}

}   // namespace lamina::http
