// include/lamina/core/graph_dump.hpp - a captured CUDA graph written out node by node: two builds' graphs of one
// capture compared (LAMINA_GRAPH_DUMP, a test switch the graph comparison runs).
#pragma once

#include <cuda_runtime.h>

#include <string>

namespace lamina::core {

/// `graph` as text in `path`, a line a node in the graph's order: its index and kind; a kernel's function, grid, block,
/// dynamic shared memory and each argument's bytes in hex; a copy's, a set's or a host call's parameters; then the
/// indices of the nodes it follows.  Two captures of one call sequence write the same lines but for the addresses
/// they were given.  False, with `err`, when it could not be read or written.
bool dump_graph(cudaGraph_t graph, const std::string& path, std::string& err);

/// With LAMINA_GRAPH_DUMP set to a folder, `graph` written there as `<name>.txt` (dump_graph); a failure is printed.
void dump_graph_if_asked(cudaGraph_t graph, const std::string& name);

}   // namespace lamina::core
