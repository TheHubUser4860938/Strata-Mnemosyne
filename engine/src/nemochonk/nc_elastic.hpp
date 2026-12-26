// engine/src/nemochonk/nc_elastic.hpp - Per-GPU CUDA Virtual Memory Management (VMM) for Elastic VRAM (--elastic).
// Reserves fixed virtual address ranges for DSA KV caches and MoE expert pools on each GPU,
// dynamically borrowing 2 MiB physical chunks from tail MoE expert slots as context grows
// and returning them on reset_state().
#pragma once

#if defined(STRATA_USE_HIP)
#include <cstdint>
#include <vector>

namespace strata::nemochonk {

// CUDA VMM (--elastic) is not yet wired for HIP; return unsupported cleanly so HIP builds do not require <cuda.h>.
inline uint64_t nc_vmm_granularity(int) { return 0; }
inline uint64_t nc_vmm_chunk_new(int, uint64_t) { return 0; }
inline uint64_t nc_vmm_chunk_new_host(int, uint64_t) { return 0; }
inline void nc_vmm_chunk_free(uint64_t) {}

class NcVmmRange {
public:
    NcVmmRange() = default;
    ~NcVmmRange() = default;
    NcVmmRange(const NcVmmRange&) = delete;
    NcVmmRange& operator=(const NcVmmRange&) = delete;
    NcVmmRange(NcVmmRange&&) noexcept = default;
    NcVmmRange& operator=(NcVmmRange&&) noexcept = default;
    bool reserve(int, uint64_t) { return false; }
    void release() {}
    uint8_t* base() const { return nullptr; }
    uint64_t granularity() const { return 0; }
    int64_t chunks() const { return 0; }
    bool mapped(int64_t) const { return false; }
    int64_t mapped_prefix() const { return 0; }
    uint64_t mapped_bytes() const { return 0; }
    uint64_t unmap(int64_t) { return 0; }
    bool is_host_chunk(int64_t) const { return false; }
    template <class TakeFn>
    bool map_range(int64_t, int64_t, TakeFn&&) { return false; }
    bool map_range_host(int64_t, int64_t) { return false; }
};

}  // namespace strata::nemochonk
#else

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcVmmApi {
    bool ok = false;
    decltype(&cuDeviceGetAttribute)          dev_attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) get_gran = nullptr;
    decltype(&cuMemAddressReserve)           reserve  = nullptr;
    decltype(&cuMemAddressFree)              free_va  = nullptr;
    decltype(&cuMemCreate)                   create   = nullptr;
    decltype(&cuMemRelease)                  release  = nullptr;
    decltype(&cuMemMap)                      map      = nullptr;
    decltype(&cuMemUnmap)                    unmap    = nullptr;
    decltype(&cuMemSetAccess)                access   = nullptr;

    template <class F>
    static bool resolve(const char* name, F& f) {
        cudaDriverEntryPointQueryResult q{};
        void* p = nullptr;
#if CUDART_VERSION >= 12050
        const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else
        const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
        if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
            (void)cudaGetLastError();
            return false;
        }
        f = reinterpret_cast<F>(p);
        return true;
    }

    static const NcVmmApi& get() {
        static NcVmmApi a;
        static std::once_flag once;
        std::call_once(once, [] {
            if (!resolve("cuDeviceGetAttribute", a.dev_attr) ||
                !resolve("cuMemGetAllocationGranularity", a.get_gran) ||
                !resolve("cuMemAddressReserve", a.reserve) ||
                !resolve("cuMemAddressFree", a.free_va) ||
                !resolve("cuMemCreate", a.create) ||
                !resolve("cuMemRelease", a.release) ||
                !resolve("cuMemMap", a.map) ||
                !resolve("cuMemUnmap", a.unmap) ||
                !resolve("cuMemSetAccess", a.access)) {
                return;
            }
            a.ok = true;
        });
        return a;
    }
};

inline uint64_t nc_vmm_granularity(int dev_id) {
    const auto& a = NcVmmApi::get();
    if (!a.ok) return 0;
    int vmm = 0;
    if (a.dev_attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice)dev_id) != CUDA_SUCCESS || !vmm)
        return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev_id;
    size_t g = 0;
    if (a.get_gran(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return 0;
    return (uint64_t)g;
}

inline uint64_t nc_vmm_chunk_new(int dev_id, uint64_t gran) {
    const auto& a = NcVmmApi::get();
    if (!a.ok || gran == 0) return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev_id;
    CUmemGenericAllocationHandle h = 0;
    if (a.create(&h, (size_t)gran, &prop, 0) != CUDA_SUCCESS) return 0;
    return (uint64_t)h;
}

// Host-backed chunk (--kv-resident): a pinned host allocation mapped into a reserved VA range.
// The GPU reads/writes it over PCIe (zero-copy); the physical pages live in system RAM, so these
// chunks cost no VRAM. Returns 0 where the driver/platform does not support host VMM allocations.
inline uint64_t nc_vmm_chunk_new_host(int, uint64_t gran) {
#if CUDA_VERSION >= 12060
    const auto& a = NcVmmApi::get();
    if (!a.ok || gran == 0) return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST;
    prop.location.id = 0;
    CUmemGenericAllocationHandle h = 0;
    if (a.create(&h, (size_t)gran, &prop, 0) != CUDA_SUCCESS) return 0;
    return (uint64_t)h;
#else
    return 0;
#endif
}

inline void nc_vmm_chunk_free(uint64_t h) {
    if (h != 0 && NcVmmApi::get().ok) {
        NcVmmApi::get().release((CUmemGenericAllocationHandle)h);
    }
}

class NcVmmRange {
public:
    NcVmmRange() = default;
    ~NcVmmRange() { release(); }
    NcVmmRange(const NcVmmRange&) = delete;
    NcVmmRange& operator=(const NcVmmRange&) = delete;
    NcVmmRange(NcVmmRange&& o) noexcept
        : dev_id_(o.dev_id_), gran_(o.gran_), base_(o.base_), h_(std::move(o.h_)), host_(std::move(o.host_)) {
        o.dev_id_ = -1; o.gran_ = 0; o.base_ = 0;
    }
    NcVmmRange& operator=(NcVmmRange&& o) noexcept {
        if (this != &o) {
            release();
            dev_id_ = o.dev_id_; gran_ = o.gran_; base_ = o.base_; h_ = std::move(o.h_); host_ = std::move(o.host_);
            o.dev_id_ = -1; o.gran_ = 0; o.base_ = 0;
        }
        return *this;
    }

    bool reserve(int dev_id, uint64_t bytes) {
        release();
        const auto& a = NcVmmApi::get();
        const uint64_t g = nc_vmm_granularity(dev_id);
        if (!a.ok || g == 0 || bytes == 0) return false;
        const uint64_t n = (bytes + g - 1) / g;
        CUdeviceptr p = 0;
        if (a.reserve(&p, (size_t)(n * g), 0, 0, 0) != CUDA_SUCCESS) return false;
        dev_id_ = dev_id;
        gran_ = g;
        base_ = (uint64_t)p;
        h_.assign((size_t)n, 0);
        host_.assign((size_t)n, 0);
        return true;
    }

    void release() {
        if (base_ == 0) return;
        const auto& a = NcVmmApi::get();
        for (int64_t i = 0; i < chunks(); ++i) nc_vmm_chunk_free(unmap(i));
        a.free_va((CUdeviceptr)base_, (size_t)((uint64_t)h_.size() * gran_));
        base_ = 0;
        gran_ = 0;
        dev_id_ = -1;
        h_.clear();
        host_.clear();
    }

    // True when chunk i is host-backed (pinned RAM mapped into this VA range): its handle must be
    // freed with nc_vmm_chunk_free, never recycled as a device chunk (expert pool / borrow).
    bool is_host_chunk(int64_t i) const { return mapped(i) && host_[(size_t)i] != 0; }
    // A contiguous reservation can cover many distinct physical allocations.
    // Keep each restore upload inside one mapping, including a device/host
    // transition in the middle of a packed KV row. Never cross an unmapped gap.
    cudaError_t upload_prefix(const uint8_t* src, size_t bytes, cudaStream_t stream,
                              size_t* submitted = nullptr) const {
        if (!bytes) return cudaSuccess;
        if (!src || !base_ || !gran_ || bytes > mapped_bytes()) return cudaErrorInvalidValue;
        for (size_t off = 0; off < bytes;) {
            const size_t n = bytes - off < gran_ ? bytes - off : (size_t)gran_;
            const auto rc = cudaMemcpyAsync(base() + off, src + off, n, cudaMemcpyHostToDevice, stream);
            if (rc != cudaSuccess) return rc;
            if (submitted) *submitted += n;
            off += n;
        }
        return cudaSuccess;
    }


    uint8_t* base() const { return reinterpret_cast<uint8_t*>((uintptr_t)base_); }
    uint64_t granularity() const { return gran_; }
    int64_t chunks() const { return (int64_t)h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(size_t)i] != 0; }

    int64_t mapped_prefix() const {
        int64_t n = 0;
        while (n < chunks() && h_[(size_t)n] != 0) ++n;
        return n;
    }

    uint64_t mapped_bytes() const { return (uint64_t)mapped_prefix() * gran_; }

    uint64_t unmap(int64_t i) {
        if (!mapped(i)) return 0;
        const auto& a = NcVmmApi::get();
        const uint64_t h = h_[(size_t)i];
        if (a.unmap((CUdeviceptr)(base_ + (uint64_t)i * gran_), (size_t)gran_) != CUDA_SUCCESS) return 0;
        h_[(size_t)i] = 0;
        host_[(size_t)i] = 0;
        return h;
    }

    template <class TakeFn>
    bool map_range(int64_t lo, int64_t hi, TakeFn&& take) {
        return map_range_impl(lo, hi, take, false);
    }

    // Host-backed chunks for [lo, hi): pinned system RAM mapped into this VA range (see
    // nc_vmm_chunk_new_host). No device fallback: a failed host allocation fails the range.
    bool map_range_host(int64_t lo, int64_t hi) {
        if (lo < 0 || hi < lo || hi > chunks()) return false;
        return map_range_impl(lo, hi, [&]() { return nc_vmm_chunk_new_host(dev_id_, gran_); }, true);
    }

private:
    template <class TakeFn>
    bool map_range_impl(int64_t lo, int64_t hi, TakeFn&& take, bool host) {
        lo = lo < 0 ? 0 : lo;
        hi = hi > chunks() ? chunks() : hi;
        int64_t run = -1;
        for (int64_t i = lo; i < hi; ++i) {
            if (mapped(i)) {
                if (run >= 0 && !commit_run(run, i)) return false;
                if (is_host_chunk(i) != host) return false;
                run = -1;
                continue;
            }
            uint64_t h = take();
            if (h == 0 && !host) h = nc_vmm_chunk_new(dev_id_, gran_);
            if (h == 0 || !map_one(i, h, host)) {
                if (h != 0) nc_vmm_chunk_free(h);
                if (run >= 0) commit_run(run, i);
                return false;
            }
            if (run < 0) run = i;
        }
        return run < 0 || commit_run(run, hi);
    }

    bool map_one(int64_t i, uint64_t h, bool host) {
        const auto& a = NcVmmApi::get();
        if (a.map((CUdeviceptr)(base_ + (uint64_t)i * gran_), (size_t)gran_, 0, (CUmemGenericAllocationHandle)h, 0) != CUDA_SUCCESS)
            return false;
        h_[(size_t)i] = h;
        host_[(size_t)i] = host;
        return true;
    }

    bool commit_run(int64_t lo, int64_t hi) {
        if (hi <= lo) return true;
        const auto& a = NcVmmApi::get();
        CUmemAccessDesc d{};
        d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        d.location.id = dev_id_;
        d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (a.access((CUdeviceptr)(base_ + (uint64_t)lo * gran_), (size_t)((uint64_t)(hi - lo) * gran_), &d, 1) == CUDA_SUCCESS)
            return true;
        for (int64_t c = lo; c < hi; ++c) nc_vmm_chunk_free(unmap(c));
        return false;
    }

    int dev_id_ = -1;
    uint64_t gran_ = 0;
    uint64_t base_ = 0;
    std::vector<uint64_t> h_;
    std::vector<char> host_;
};

// Non-owning scratch. Each mixer call reads a new prefix: do not retain
// row counts across layers, requests, checkpoint rewinds or KV remaps.
struct NcKvStage {
    uint8_t* keys = nullptr;
    uint8_t* values = nullptr;
    size_t capacity = 0;  // bytes per plane

#ifdef NC_ADA
    size_t filled = 0;

    bool extend(const NcVmmRange& k, const NcVmmRange& v, size_t bytes, cudaStream_t stream) {
        if (bytes <= filled || bytes > capacity) return false;
        // VMM rounds the resident limit up to chunks. Do not stage if
        // the last active byte is still on the device.
        const uint64_t gran = k.granularity();
        if (!gran || gran != v.granularity()) return false;
        const int64_t last = (bytes - 1) / gran;
        if (!k.is_host_chunk(last) || !v.is_host_chunk(last)) return false;
        const size_t n = bytes - filled;
        if (cudaMemcpyAsync(keys + filled, k.base() + filled, n, cudaMemcpyDefault, stream) != cudaSuccess ||
            cudaMemcpyAsync(values + filled, v.base() + filled, n, cudaMemcpyDefault, stream) != cudaSuccess)
            return false;
        filled = bytes;
        return true;
    }
#endif

    cudaError_t load(const NcVmmRange& k, const NcVmmRange& v, size_t bytes,
                     cudaStream_t stream, bool& staged) const {
        staged = false;
        if (!bytes || bytes > capacity) return cudaSuccess;
        const uint64_t gran = k.granularity();
        if (!keys || !values || !gran || gran != v.granularity() ||
            bytes > k.mapped_bytes() || bytes > v.mapped_bytes()) return cudaErrorInvalidValue;
        const int64_t last = (bytes - 1) / gran;
        if (!k.is_host_chunk(last) || !v.is_host_chunk(last)) return cudaSuccess;
        auto rc = cudaMemcpyAsync(keys, k.base(), bytes, cudaMemcpyDefault, stream);
        if (rc != cudaSuccess) return rc;
        rc = cudaMemcpyAsync(values, v.base(), bytes, cudaMemcpyDefault, stream);
        staged = rc == cudaSuccess;
        return rc;
    }
};

}  // namespace strata::nemochonk
#endif  // !STRATA_USE_HIP
