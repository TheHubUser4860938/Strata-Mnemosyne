#pragma once

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

namespace strata::nemochonk::nano {

// A tap is valid only during the synchronous callback.
struct Observer {
    virtual ~Observer() = default;
    virtual void op(int block,const char* name,const char* leaf,int rows,int n,int k,bool rotate) = 0;
    virtual void tap(int block,const char* name,char type,int rows,int cols,const void* bytes) = 0;
};

namespace prefill {
using BF = __nv_bfloat16;
static_assert(sizeof(BF) == sizeof(uint16_t));

inline void require(bool ok,const char* what) {
    if (!ok) throw std::runtime_error(what);
}
inline void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error: ")+cudaGetErrorString(result));
}

// Process-wide lease for existing leaf implementations with global scratch.
// The caller's byte ceiling covers this arena only, not CUDA/library overhead.
class Resources {
    struct Allocation { void* address; size_t size; };
    inline static std::atomic_flag leased_ = ATOMIC_FLAG_INIT;
    const size_t limit_;
    std::vector<Allocation> allocations_;
    bool started_ = false;

    void transfer(void* dst,const void* src,size_t n,cudaMemcpyKind direction) {
        require(open && blas && dst && src && n,"invalid transfer");
        const bool upload = direction == cudaMemcpyHostToDevice;
        const uintptr_t device = reinterpret_cast<uintptr_t>(upload ? dst : src);
        const uintptr_t host = reinterpret_cast<uintptr_t>(upload ? src : dst);
        require(n <= UINTPTR_MAX-host,"host extent overflow");
        bool contained = false;
        for (const auto& a : allocations_) {
            const auto addr = reinterpret_cast<uintptr_t>(a.address);
            if (device >= addr && n <= a.size && device-addr <= a.size-n)
                contained = true;
            require(host+n <= addr || (host >= addr && host-addr >= a.size),
                    "wrong transfer direction");
        }
        require(contained,"transfer outside allocation");
        check(cudaMemcpyAsync(dst,src,n,direction,stream));
        // The CPU owner may now release or reuse either host buffer. Device
        // inputs and scratch overwrites are ordered on this same stream.
        check(cudaStreamSynchronize(stream));
    }

public:
    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr;
    cublasHandle_t blas = nullptr;
    size_t bytes = 0;
    bool open = true;

    explicit Resources(size_t limit = size_t(1)<<30) : limit_(limit) {
        require(limit && limit <= (uint64_t(20)<<30),"invalid allocation ceiling");
        require(!leased_.test_and_set(std::memory_order_acquire),"Nano scratch already in use");
    }
    Resources(const Resources&) = delete;
    Resources& operator=(const Resources&) = delete;
    ~Resources() { close(); }

    void start(int sm) {
        require(open && !started_,"invalid start");
        started_ = true;
        int device = -1, major = 0, minor = 0;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device));
        check(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,device));
        require(device == 0 && 10*major + minor == sm,"unsupported device");
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
        require(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS &&
                cublasSetStream(blas,stream) == CUBLAS_STATUS_SUCCESS &&
                cublasSetMathMode(blas,CUBLAS_DEFAULT_MATH) == CUBLAS_STATUS_SUCCESS,"cuBLAS init");
    }

    template<class T>
    T* allocate(size_t count) {
        require(open && blas && count && count <= (limit_-bytes)/sizeof(T),"invalid allocation or budget");
        const size_t n = count*sizeof(T);
        allocations_.push_back({nullptr,n});
        const auto result = cudaMalloc(&allocations_.back().address,n);
        if (result != cudaSuccess) {
            allocations_.pop_back();
            check(result);
        }
        bytes += n;
        return static_cast<T*>(allocations_.back().address);
    }

    void store(void* dst,const void* src,size_t n) {
        transfer(dst,src,n,cudaMemcpyHostToDevice);
    }
    void download(void* dst,const void* src,size_t n) {
        transfer(dst,src,n,cudaMemcpyDeviceToHost);
    }
    template<class T,class S>
    T* upload(const std::vector<S>& src) {
        static_assert(sizeof(T) == sizeof(S));
        auto* dst = allocate<T>(src.size());
        store(dst,src.data(),src.size()*sizeof(T));
        return dst;
    }

    bool close() noexcept {
        if (!open) return true;
        bool ok = !stream || cudaStreamSynchronize(stream) == cudaSuccess;
        if (blas && cublasDestroy(blas) != CUBLAS_STATUS_SUCCESS) ok = false;
        for (const auto& a : allocations_)
            if (cudaFree(a.address) != cudaSuccess) ok = false;
        if (done && cudaEventDestroy(done) != cudaSuccess) ok = false;
        if (stream && cudaStreamDestroy(stream) != cudaSuccess) ok = false;
        open = false;
        bytes = 0;
        leased_.clear(std::memory_order_release);
        return ok;
    }
};
} // namespace prefill
} // namespace strata::nemochonk::nano
