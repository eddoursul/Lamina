// tests/server/qwen_form_test.cpp - Qwen's chat form under templates of its two kinds, small ones written here: Qwen4's
// effort levels (xhigh, high its default, low, off; medium refused) and Qwen3.5's (low, medium, xhigh its default,
// high read as xhigh): a request's effort as the template takes it, rendered. (CPU only.)
#include "check.hpp"
#include "dialect.hpp"
#include "frontend.hpp"

#include <cstdio>
#include <string>

using lamina::json;

namespace {

// Qwen4's: the levels it takes, thinking off as effort off, the system turn saying the effort
const char* const kQwen4 = R"({%- set effort = reasoning_effort | default('high') -%}
{%- if enable_thinking is defined and enable_thinking is false -%}{%- set effort = 'off' -%}{%- endif -%}
{%- if effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ effort ~ '.') -}}
{%- endif -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.<|im_end|>\n' -}}
{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n<think>' -}}
    {%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}
{%- endif -%})";

// Qwen3.5's (Qwen3.8-Flash-Next's): high read as xhigh
const char* const kQwen35 = R"({%- set effort = reasoning_effort | default('xhigh') -%}
{%- if effort == 'high' -%}{%- set effort = 'xhigh' -%}{%- endif -%}
{%- if effort not in ('xhigh', 'medium', 'low') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ effort ~ '.') -}}
{%- endif -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.<|im_end|>\n' -}}
{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {%- if enable_thinking is defined and enable_thinking is false -%}{{- '<think>\n\n</think>\n\n' -}}
    {%- else -%}{{- '<think>\n' -}}{%- endif -%}
{%- endif -%})";

// one that takes low and medium alone: a level above them is the nearest below
const char* const kLowMedium = R"({%- if reasoning_effort is defined and reasoning_effort not in ('low', 'medium') -%}
    {{- raise_exception('no') -}}
{%- endif -%}
{{- reasoning_effort | default('none') -}})";

const json kUser = json::array({{{"role", "user"}, {"content", "Hi"}}});

/// the prompt for a request's reasoning_effort, its kwargs through the form as the server's
std::string prompt(const char* source, const json& effort) {
    const lamina::ChatForm form = lamina::ChatForm::of_template(source);
    const lamina::ChatTemplate tpl(source, form);
    return tpl.render(kUser, nullptr, true, form.kwargs(lamina::effort_kwargs(effort)));
}

bool ends_with(const std::string& s, const std::string& end) {
    return s.size() >= end.size() && s.compare(s.size() - end.size(), end.size(), end) == 0;
}

}   // namespace

int main() {
    // a request's levels as Qwen's: high is high (Qwen4's own), off and none are no thinking
    CHECK(lamina::effort_kwargs("off") == json({{"enable_thinking", false}}));
    CHECK(lamina::effort_kwargs("none") == json({{"enable_thinking", false}}));
    CHECK(lamina::effort_kwargs("medium") == json({{"reasoning_effort", "medium"}}));
    CHECK(lamina::effort_kwargs("high") == json({{"reasoning_effort", "high"}}));
    CHECK(lamina::effort_kwargs("xhigh") == json({{"reasoning_effort", "xhigh"}}));
    CHECK(lamina::effort_kwargs("max") == json({{"reasoning_effort", "xhigh"}}));
    CHECK(lamina::budget_effort(1000) == json({{"reasoning_effort", "low"}}));
    CHECK(lamina::budget_effort(4000) == json({{"reasoning_effort", "medium"}}));
    CHECK(lamina::budget_effort(32000) == json({{"reasoning_effort", "high"}}));

    // Qwen4's: medium, which it refuses, is its high; its own levels as they are
    const lamina::ChatForm q4 = lamina::ChatForm::of_template(kQwen4);
    CHECK(q4.qwen());
    CHECK(q4.kwargs({{"reasoning_effort", "medium"}}) == json({{"reasoning_effort", "high"}}));
    for (const char* level : {"low", "high", "xhigh"})
        CHECK(q4.kwargs({{"reasoning_effort", level}}) == json({{"reasoning_effort", level}}));
    CHECK(q4.kwargs({{"enable_thinking", false}}) == json({{"enable_thinking", false}}));
    CHECK(q4.kwargs(json::object()) == json::object());
    const std::string sys = "<|im_start|>system\nReasoning effort is set to ";
    CHECK(prompt(kQwen4, "medium").find(sys + "high.") == 0);
    CHECK(prompt(kQwen4, "high").find(sys + "high.") == 0);
    CHECK(prompt(kQwen4, "xhigh").find(sys + "xhigh.") == 0);
    CHECK(prompt(kQwen4, "low").find(sys + "low.") == 0);
    CHECK(prompt(kQwen4, nullptr).find(sys + "high.") == 0);
    for (const char* off : {"off", "none"}) {
        const std::string p = prompt(kQwen4, off);
        CHECK(p.find(sys + "off.") == 0 && ends_with(p, "<|im_start|>assistant\n<think></think>"));
    }

    // Qwen3.5's: every level taken, high as the template reads it
    const lamina::ChatForm q35 = lamina::ChatForm::of_template(kQwen35);
    for (const char* level : {"low", "medium", "high", "xhigh"})
        CHECK(q35.kwargs({{"reasoning_effort", level}}) == json({{"reasoning_effort", level}}));
    CHECK(prompt(kQwen35, "high").find(sys + "xhigh.") == 0);
    CHECK(prompt(kQwen35, "medium").find(sys + "medium.") == 0);
    CHECK(ends_with(prompt(kQwen35, "off"), "<think>\n\n</think>\n\n"));

    // nothing above the level taken: the nearest below; a template that renders none of them keeps them
    const lamina::ChatForm lm = lamina::ChatForm::of_template(kLowMedium);
    CHECK(lm.kwargs({{"reasoning_effort", "xhigh"}}) == json({{"reasoning_effort", "medium"}}));
    CHECK(lm.kwargs({{"reasoning_effort", "high"}}) == json({{"reasoning_effort", "medium"}}));
    CHECK(lm.kwargs({{"reasoning_effort", "low"}}) == json({{"reasoning_effort", "low"}}));
    const lamina::ChatForm broken = lamina::ChatForm::of_template("{{ raise_exception('never') }}");
    CHECK(broken.kwargs({{"reasoning_effort", "medium"}}) == json({{"reasoning_effort", "medium"}}));
    CHECK(lamina::ChatForm::of_template("").kwargs({{"reasoning_effort", "xhigh"}}) ==
          json({{"reasoning_effort", "xhigh"}}));

    if (fails == 0) std::printf("qwen_form_test: OK\n");
    return fails == 0 ? 0 : 1;
}
