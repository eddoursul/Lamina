// include/lamina/platform/notice.hpp - a line for the person who runs Lamina, at its start: a feature left off because
// the system refuses it (rights the process lacks, a setting of the kernel or the driver), why, and how to have it.
// The start goes on without the feature.
#pragma once

#include <functional>
#include <string>

namespace lamina::platform {

/// `text` as one line on stderr ("lamina: <text>": the engine's log under lamina serve, the console otherwise) and to
/// the sink a server set (its console).  Thread-safe.
void notice(const std::string& text);

/// lamina serve's console for notice() (its stderr goes to the engine's log); an empty function: none
void set_notice_sink(std::function<void(const std::string&)> sink);

}   // namespace lamina::platform
