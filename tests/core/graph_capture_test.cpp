// tests/core/graph_capture_test.cpp - end_capture (graph_capture.hpp): a capture ended into a graph that runs; a failed
// recording's capture ended and dropped, its reason kept; a capture a refused call invalidated, and a stream that was
// not capturing, reported as the end's failure; after each failure no error left for the next launch's check, and the
// stream capturing again.  A GPU, well under a second; no device: skipped (77).
#include "lamina/core/graph_capture.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

constexpr size_t kBytes = 256;
constexpr int kValue = 7;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

bool begin(cudaStream_t s) { return cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess; }

/// A capture of a memset of `d` to `value`, ended, launched and its bytes read back: all of them `value`
bool runs(cudaStream_t s, uint8_t* d, int value, std::string& err) {
    cudaGraphExec_t x = nullptr;
    bool ok = cudaMemset(d, 0, kBytes) == cudaSuccess && begin(s);
    ok = ok && cudaMemsetAsync(d, value, kBytes, s) == cudaSuccess;
    ok = lamina::core::end_capture(s, ok, x, "a memset", err) && cudaGraphLaunch(x, s) == cudaSuccess &&
         cudaStreamSynchronize(s) == cudaSuccess;
    uint8_t h[kBytes] = {};
    ok = ok && cudaMemcpy(h, d, kBytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    for (size_t i = 0; ok && i < kBytes; ++i) ok = h[i] == value;
    if (x != nullptr) cudaGraphExecDestroy(x);
    return ok;
}

/// After a failure: none left as the thread's last error, the stream not capturing
bool clean(cudaStream_t s) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusActive;
    return cudaGetLastError() == cudaSuccess && cudaStreamIsCapturing(s, &st) == cudaSuccess &&
           st == cudaStreamCaptureStatusNone;
}

}   // namespace

int main() {
    std::printf("graph_capture_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    cudaStream_t s = nullptr;
    uint8_t* d = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc((void**) &d, kBytes) != cudaSuccess) {
        std::printf("FAIL: the stream and buffer: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    using lamina::core::end_capture;
    std::string err;
    check(runs(s, d, kValue, err) && err.empty(), "a capture ended, instantiated, uploaded: its launch does the work");
    {
        err = "the recording's reason";
        cudaGraphExec_t x = nullptr;
        const bool began = begin(s) && cudaMemsetAsync(d, 1, kBytes, s) == cudaSuccess;
        const bool r = end_capture(s, false, x, "a memset", err);
        check(began && !r && x == nullptr && err == "the recording's reason" && clean(s),
              "a failed recording: the capture ended and dropped, its reason kept");
    }
    {
        err.clear();
        cudaGraphExec_t x = nullptr;
        const bool began = begin(s);
        const bool refused = cudaStreamSynchronize(s) != cudaSuccess;   // refused under capture: it invalidates it
        const bool r = end_capture(s, true, x, "a memset", err);
        check(began && refused && !r && x == nullptr && err.rfind("a memset: end capture: ", 0) == 0 && clean(s),
              "an invalidated capture: refused as the end's (" + err + "), no error left");
    }
    {
        err.clear();
        cudaGraphExec_t x = nullptr;
        const bool r = end_capture(s, true, x, "a memset", err);
        check(!r && x == nullptr && err.rfind("a memset: end capture: ", 0) == 0 && clean(s),
              "a stream not capturing: refused as the end's (" + err + "), no error left");
    }
    err.clear();
    check(runs(s, d, kValue + 1, err) && err.empty(), "the stream captures again after them");
    std::printf(g_fail ? "FAILED: %d\n" : "all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
