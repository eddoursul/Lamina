// include/lamina/core/graph_capture.hpp - a stream's capture ended into a graph ready to launch: instantiated, uploaded
// and its stream synchronized, a step's failure reported as that step's and cleared.
#pragma once

#include <cuda_runtime.h>

#include <string>

namespace lamina::core {

/// Ends the capture `s` began (cudaStreamBeginCapture) into `exec`: the graph instantiated, uploaded and `s`
/// synchronized, so neither the instantiation nor the kernels it loads wait for a first launch (whose implicit upload
/// waited behind a device-side spin); with LAMINA_GRAPH_DUMP set, the graph written out first as `dump` (empty: not).
/// `recorded` false (the recording failed, its reason in `err`): the capture ended and dropped, `err` as it was.
/// Otherwise false on the first step that fails, `err` "<what>: <step>: <CUDA's words>".  On every failure `exec` is
/// null and the thread's last error cleared: the kernels' launch checks would take it for theirs and end the process.
bool end_capture(cudaStream_t s, bool recorded, cudaGraphExec_t& exec, const std::string& what, std::string& err,
                 const std::string& dump = {});

}   // namespace lamina::core
