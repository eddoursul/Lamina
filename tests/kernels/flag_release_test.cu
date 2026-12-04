// tests/kernels/flag_release_test.cu - a failed verify window's release (release_flags, verify_kernels.hpp) while a GPU
// tier's share is still under way: the window's graph waits on the tier's flag at layer l and again at layer l+1
// (wait_flag_ge), and the tier's rows kernel (native_expert_rows_out) raises that flag with a plain store of its ring
// once its share lands - here 200 ms in, after the host has given the window up (20 ms in) and before the graph reaches
// layer l+1 (520 ms in).
//
//   1. the negative control: the release as one write of the flags before the wait for the graph - the share's store
//      lowers the flag again and the graph waits at layer l+1 for good (given up after 2 s, the flag raised by hand);
//   2. release_flags: the graph runs to its end.
// A GPU, ~3 s; no device: skipped (77).  No kernel is left spinning: a watchdog raises the flag after 5 s whatever the
// code under test does.
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>

namespace {

using Clock = std::chrono::steady_clock;

__global__ void sleep_kernel(unsigned long long ns) {
    unsigned long long t0 = 0, t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        __nanosleep(10000);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < ns);
}

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

}   // namespace

int main() {
    std::printf("flag_release_test\n");
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    // the window's flag (mapped host memory), and the rows kernel's arguments: no rows (no groups), the flag's
    // address, the ring 1 it stores, its block counter
    uint32_t *flag = nullptr, *flag_d = nullptr;
    int32_t* ints = nullptr;   // n_groups 0, grp_start {0}, ent_dst {0}, ring 1
    float* rows = nullptr;
    float** out = nullptr;
    uint32_t** flag_at = nullptr;
    unsigned* counter = nullptr;
    cudaStream_t window = nullptr, tier = nullptr;
    const int32_t ints_h[4] = {0, 0, 0, 1};
    if (cudaHostAlloc((void**) &flag, 64, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &flag_d, flag, 0) != cudaSuccess ||
        cudaMalloc((void**) &ints, sizeof ints_h) != cudaSuccess || cudaMalloc((void**) &rows, 16) != cudaSuccess ||
        cudaMalloc((void**) &out, sizeof(float*)) != cudaSuccess ||
        cudaMalloc((void**) &flag_at, sizeof(uint32_t*)) != cudaSuccess ||
        cudaMalloc((void**) &counter, sizeof(unsigned)) != cudaSuccess ||
        cudaMemcpy(ints, ints_h, sizeof ints_h, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(out, &rows, sizeof(float*), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(flag_at, &flag_d, sizeof(uint32_t*), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(counter, 0, sizeof(unsigned)) != cudaSuccess ||
        cudaStreamCreateWithFlags(&window, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&tier, cudaStreamNonBlocking) != cudaSuccess) {
        std::printf("FAIL the setup: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    auto ended = [&] { return cudaStreamQuery(window) != cudaErrorNotReady; };
    auto start = [&] {
        *(volatile uint32_t*) flag = 0;
        sleep_kernel<<<1, 1, 0, tier>>>(200000000ull);   // the tier's share lands 200 ms in
        lamina::kernels::native_expert_rows_out(rows, ints, ints + 1, ints + 2, 4, 1, out, flag_at, ints + 3, counter,
                                                tier);
        lamina::kernels::wait_flag_ge(flag_d, 1, window);   // layer l
        sleep_kernel<<<1, 1, 0, window>>>(500000000ull);
        lamina::kernels::wait_flag_ge(flag_d, 2, window);   // layer l+1
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    };
    // every kernel launched once first: a module loads at its kernel's first launch, on the host, which took longer
    // than the tier's 200 ms and so had its store land before the release
    *(volatile uint32_t*) flag = 0;
    sleep_kernel<<<1, 1, 0, tier>>>(0);
    lamina::kernels::native_expert_rows_out(rows, ints, ints + 1, ints + 2, 4, 1, out, flag_at, ints + 3, counter,
                                            tier);
    lamina::kernels::wait_flag_ge(flag_d, 1, window);
    if (cudaDeviceSynchronize() != cudaSuccess || *(volatile uint32_t*) flag != 1) {
        std::printf("FAIL the kernels' first launches: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    std::atomic<bool> done{false};
    std::thread watchdog([&] {   // after 5 s, the flag held up until the window has ended
        const Clock::time_point t0 = Clock::now();
        while (!done.load() && ms_since(t0) < 5000.0) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        while (!done.load() && !ended()) *(volatile uint32_t*) flag = 0xffffffffu;
    });

    // 1. one write of the flag, then the wait for the graph.  The case needs the host's write before the tier's store:
    // a host held up past the store's 200 ms (a busy PC: one run in ~30 during a build) leaves nothing to show, so
    // such a run is made again, up to five times
    bool released = false, late = true;
    for (int attempt = 0; attempt < 5 && late; ++attempt) {
        start();
        late = *(volatile uint32_t*) flag != 0;   // the tier's store came first
        *(volatile uint32_t*) flag = 0xffffffffu;
        const Clock::time_point t1 = Clock::now();
        released = false;
        while (!released && ms_since(t1) < 2000.0) {
            released = ended();
            if (!released) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!late && !released && *(volatile uint32_t*) flag != 1) late = true;   // (the store never landed)
        while (!ended()) *(volatile uint32_t*) flag = 0xffffffffu;                // (let it go)
        cudaStreamSynchronize(window);
        cudaStreamSynchronize(tier);
        if (late) std::printf("  (the host's write came after the tier's store: made again)\n");
    }
    check(!late && !released,
          "one write of the flag: the share's late store (its ring, 1) leaves the graph waiting at layer l+1 (2 s)");

    // 2. release_flags
    start();
    const Clock::time_point t2 = Clock::now();
    uint32_t* flags[1] = {flag};
    lamina::kernels::release_flags(flags, 1, window);
    const double ms = ms_since(t2);
    char what[160];
    std::snprintf(what, sizeof what, "release_flags: the graph runs to its end (in %.0f ms)", ms);
    check(ended() && cudaStreamQuery(window) == cudaSuccess && ms < 2000.0, what);
    cudaStreamSynchronize(tier);

    done.store(true);
    watchdog.join();
    const cudaError_t e = cudaDeviceSynchronize();
    check(e == cudaSuccess, "no error on the device");
    cudaStreamDestroy(window);
    cudaStreamDestroy(tier);
    cudaFree(ints);
    cudaFree(rows);
    cudaFree(out);
    cudaFree(flag_at);
    cudaFree(counter);
    cudaFreeHost(flag);
    std::printf(g_fail == 0 ? "all passed\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
