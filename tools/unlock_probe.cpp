// tools/unlock_probe.cpp - maya-unlock-probe: how many BF16 operations a tensor core of the first visible GPU does per
// clock, with FP32 sums (serve/gpu_unlock.py says what the figure means and picks the card by CUDA_VISIBLE_DEVICES).
// Prints "UNLOCK ops=<per clock and tensor core> clock_mhz=<mean> tflops=<rate>"; exit 1 and a reason on stderr otherwise.
// It only reads the clock: nothing on the card is changed.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

namespace {

constexpr int kN = 6144, kBatch = 10;
constexpr double kWarmS = 1.0, kRunS = 3.0;
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

int fail(const char* what) {
    std::fprintf(stderr, "maya-unlock-probe: %s\n", what);
    return 1;
}

// NVML by hand, as the driver installs it (no header or link library needed)
struct Nvml {
    using Init = int (*)();
    using ByPci = int (*)(const char*, void**);
    using ClockInfo = int (*)(void*, int, unsigned*);
    void* dev = nullptr;
    ClockInfo clock = nullptr;
    bool open(const char* pci) {
        void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW);
        if (lib == nullptr) return false;
        const auto init = (Init) dlsym(lib, "nvmlInit_v2");
        const auto by_pci = (ByPci) dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2");
        clock = (ClockInfo) dlsym(lib, "nvmlDeviceGetClockInfo");
        return init && by_pci && clock && init() == 0 && by_pci(pci, &dev) == 0;
    }
    unsigned sm_mhz() const {
        unsigned v = 0;
        return clock(dev, 1 /* NVML_CLOCK_SM */, &v) == 0 ? v : 0;
    }
};

}  // namespace

int main() {
    char pci[32] = {};
    int sms = 0;
    if (cudaSetDevice(0) != cudaSuccess || cudaDeviceGetPCIBusId(pci, sizeof pci, 0) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess || sms <= 0)
        return fail("no CUDA device");
    Nvml nvml;
    if (!nvml.open(pci)) return fail("NVML cannot read this card's clock");
    const size_t bytes = (size_t) kN * kN * 2;
    void *a = nullptr, *b = nullptr, *c = nullptr;
    cublasHandle_t h = nullptr;
    if (cudaMalloc(&a, bytes) != cudaSuccess || cudaMalloc(&b, bytes) != cudaSuccess ||
        cudaMalloc(&c, bytes) != cudaSuccess || cublasCreate(&h) != CUBLAS_STATUS_SUCCESS)
        return fail("not enough free GPU memory");
    cudaMemset(a, 0, bytes);   // (the values do not change the speed)
    cudaMemset(b, 0, bytes);
    const float one = 1.0f, zero = 0.0f;
    const auto products = [&] {
        for (int i = 0; i < kBatch; ++i)
            if (cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, kN, kN, kN, &one, a, CUDA_R_16BF, kN, b, CUDA_R_16BF, kN, &zero, c,
                             CUDA_R_16BF, kN, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                return false;
        return cudaDeviceSynchronize() == cudaSuccess;
    };
    for (const auto t = Clock::now(); since(t) < kWarmS;)
        if (!products()) return fail("the BF16 product failed");

    std::atomic<bool> stop{false};
    double sum = 0.0;
    int samples = 0;
    std::thread reader([&] {
        while (!stop.load()) {
            if (const unsigned v = nvml.sm_mhz(); v > 0) sum += v, ++samples;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    });
    long done = 0;
    bool ok = true;
    const auto t0 = Clock::now();
    while (ok && since(t0) < kRunS) ok = products(), done += kBatch;
    const double s = since(t0);
    stop = true;
    reader.join();
    if (!ok) return fail("the BF16 product failed");
    if (samples < 20) return fail("too few clock readings");
    const double rate = 2.0 * kN * kN * (double) kN * (double) done / s, mhz = sum / samples;
    std::printf("UNLOCK ops=%.1f clock_mhz=%.0f tflops=%.1f\n", rate / (mhz * 1e6 * sms * 4), mhz, rate / 1e12);
    return 0;
}
