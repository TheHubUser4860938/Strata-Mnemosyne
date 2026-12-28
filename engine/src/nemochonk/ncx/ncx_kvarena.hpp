// ncx_kvarena.hpp - elastic KV cache: virtual address range reserved for the whole context, physical memory mapped as the
// context grows (2 MiB granules, CUDA VMM) and given back when it shrinks (nc-spark lane; NCX_ELASTIC_KV=1).
//
// The DSA layers keep K, V and the indexer key per token (bf16: 512 + 512 + 256 B x 8 layers = 10 KiB per token). A 1M-token
// context is 10 GiB, a 4K one 40 MiB: the arena maps only what the positions in use need, so the footprint follows the
// context in both directions (the shrink happens in reset()). The kernels see one contiguous pointer per tensor.
#pragma once
#if defined(STRATA_USE_HIP)
// AMD: the CUDA driver VMM API is not available. HIP builds use ncx_elastic_hip.hpp (ElasticBuf, NCX_ELASTIC_KV=1, self-tested: off where the chunks alias,
// i.e. TheRock 10.2 on Windows); this stub keeps the engine code that talks to a KvArena compiling and always reports "unavailable".
#include <cstddef>
#include <cstdint>
namespace ncx {
class KvArena {
public:
    bool init(int, size_t) { return false; }
    size_t granule() const { return 0; }
    void* add(size_t, size_t = 0) { return nullptr; }
    void* add_host(size_t) { return nullptr; }
    bool ensure(size_t) { return true; }
    void shrink(size_t) {}
    size_t mapped_bytes() const { return 0; }
    size_t reserved_bytes() const { return 0; }
    size_t bytes_for(size_t) const { return 0; }
    size_t bytes_needed(size_t) const { return 0; }
    size_t device_bytes_needed(size_t) const { return 0; }
    size_t host_bytes() const { return 0; }
    bool host_failure() const { return false; }
};

class PoolArena {
public:
    bool init(int, size_t, size_t = 0) { return false; }
    uint8_t* base() const { return nullptr; }
    size_t mapped_bytes() const { return 0; }
    size_t reserved_bytes() const { return 0; }
    size_t trim_amount(size_t) const { return 0; }
    size_t trim_to(size_t) { return 0; }
    size_t grow_to(size_t, size_t = SIZE_MAX) { return 0; }
    void release_all() {}
};
}  // namespace ncx
#else
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "nc_elastic.hpp"  // NcVmmApi (driver entry points resolved at run time, no -lcuda)

namespace ncx {

class KvArena {
public:
    KvArena() = default;
    KvArena(const KvArena&) = delete;
    KvArena& operator=(const KvArena&) = delete;
    ~KvArena() {
        if (regions_.empty()) return;
        shrink(0);
        const auto& api = strata::nemochonk::NcVmmApi::get();
        for (const auto& r : regions_) api.free_va(r.va, r.reserved);
    }

    struct Region {
        CUdeviceptr va = 0;
        size_t bytes_per_token = 0;
        size_t reserved = 0;
        size_t mapped = 0;
        size_t device_limit = 0;
        struct Chunk { CUmemGenericAllocationHandle h; size_t off, size; };
        std::vector<Chunk> chunks;
    };

    bool init(int dev, size_t max_tokens) {
        if (!max_tokens || !regions_.empty()) return false;
        dev_ = dev;
        max_tokens_ = max_tokens;
        gran_ = (size_t)strata::nemochonk::nc_vmm_granularity(dev);
        return gran_ != 0;
    }
    size_t granule() const { return gran_; }

    // Keep zero as the legacy all-device choice, including the index.
    void* add(size_t bytes_per_token, size_t resident = 0) {
        return reserve_region(bytes_per_token, resident ? resident : max_tokens_);
    }
    void* add_host(size_t bytes_per_token) {
        return reserve_region(bytes_per_token, 0);
    }

private:
    // Reserve the VA only. Here resident is the actual device row count.
    void* reserve_region(size_t bytes_per_token, size_t resident) {
        if (!gran_ || !max_tokens_ || !bytes_per_token || resident > max_tokens_ ||
            bytes_per_token > (SIZE_MAX - gran_ + 1) / max_tokens_) return nullptr;
        const auto& a = strata::nemochonk::NcVmmApi::get();
        Region r;
        r.bytes_per_token = bytes_per_token;
        r.reserved = round_up(max_tokens_ * bytes_per_token);
        if (r.reserved > SIZE_MAX - reserved_bytes()) return nullptr;
        r.device_limit = round_up(resident * bytes_per_token);
        if (a.reserve(&r.va, r.reserved, gran_, 0, 0) != CUDA_SUCCESS) return nullptr;
        regions_.push_back(r);
        return (void*)r.va;
    }

public:
    // Never grow past the split just for slack. A single prefill may
    // require both physical memory types, with distinct allocation handles.
    size_t growth_target(const Region& r, size_t tokens) const {
        if (tokens > max_tokens_) return r.mapped; // no debit for a rejected request
        const size_t need = round_up(tokens * r.bytes_per_token);
        if (need <= r.mapped) return r.mapped;
        const size_t step = r.mapped ? round_up(4u << 20) : gran_;
        const size_t limit = need <= r.device_limit ? r.device_limit : r.reserved;
        // All extents are granule-aligned. Clamp the step before adding it.
        return std::max(need, r.mapped + std::min(step, limit - r.mapped));
    }

    bool ensure(size_t tokens) {
        host_failure_ = false;
        if (!gran_ || tokens > max_tokens_) return false;
        const auto& a = strata::nemochonk::NcVmmApi::get();
        for (auto& r : regions_) {
            const size_t target = growth_target(r, tokens);
            while (r.mapped < target) {
                const bool host = r.mapped >= r.device_limit;
                const size_t end = host ? target : std::min(target, r.device_limit);
                const size_t add = end - r.mapped;
                host_failure_ = host;
                using namespace strata::nemochonk;
                CUmemGenericAllocationHandle h = host ? nc_vmm_chunk_new_host(dev_, add)
                                                      : nc_vmm_chunk_new(dev_, add);
                if (!h) return false;
                if (a.map(r.va + r.mapped, add, 0, h, 0) != CUDA_SUCCESS) { a.release(h); return false; }
                CUmemAccessDesc d{};
                d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                d.location.id = dev_;
                d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                if (a.access(r.va + r.mapped, add, &d, 1) != CUDA_SUCCESS) {
                    a.unmap(r.va + r.mapped, add); a.release(h); return false;
                }
                r.chunks.push_back({h, r.mapped, add});
                r.mapped = end;
                host_failure_ = false;
            }
        }
        return true;
    }

    // give back every chunk that lies wholly beyond the first `tokens` rows
    void shrink(size_t tokens) {
        if (tokens > max_tokens_) return;
        const auto& a = strata::nemochonk::NcVmmApi::get();
        for (auto& r : regions_) {
            const size_t keep = round_up(tokens * r.bytes_per_token);
            while (!r.chunks.empty() && r.chunks.back().off >= keep) {
                const auto c = r.chunks.back();
                r.chunks.pop_back();
                a.unmap(r.va + c.off, c.size);
                a.release(c.h);
                r.mapped = c.off;
            }
        }
    }

    size_t mapped_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.mapped;
        return t;
    }
    size_t reserved_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.reserved;
        return t;
    }
    // Minimum page-rounded footprint, excluding growth slack.
    size_t bytes_for(size_t tokens) const {
        if (tokens > max_tokens_) return 0;
        size_t t = 0;
        for (const auto& r : regions_) t += round_up(tokens * r.bytes_per_token);
        return t;
    }
    // additional bytes ensure(tokens) must map across regions (0 when every region already covers `tokens` rows).
    // Checking per region prevents skipping ensure() when one region overshot due to the 4 MiB growth step while another needs growth.
    size_t bytes_needed(size_t tokens) const {
        size_t total = 0;
        for (const auto& r : regions_) total += growth_target(r, tokens) - r.mapped;
        return total;
    }
    size_t device_bytes_needed(size_t tokens) const {
        size_t total = 0;
        for (const auto& r : regions_) {
            if (r.mapped < r.device_limit)
                total += std::min(r.device_limit, growth_target(r, tokens)) - r.mapped;
        }
        return total;
    }
    size_t host_bytes() const {
        size_t total = 0;
        for (const auto& r : regions_) if (r.mapped > r.device_limit) total += r.mapped - r.device_limit;
        return total;
    }
    bool host_failure() const { return host_failure_; }
    size_t tokens_max() const { return max_tokens_; }

private:
    bool host_failure_ = false;
    size_t round_up(size_t n) const { return (n + (gran_ - 1)) / gran_ * gran_; }
    int dev_ = 0;
    size_t max_tokens_ = 0, gran_ = 0;
    std::vector<Region> regions_;
};

// Elastic VMM backing for the expert pool: reserves one contiguous VA range and maps physical
// VRAM in chunk_gran (default 16 MiB) steps so tail hot slots can be unmapped to feed elastic KV
// growth at 128K-512K-1M context without OOM, then re-mapped as space permits.
class PoolArena {
public:
    ~PoolArena() { release_all(); }
    bool init(int dev, size_t bytes, size_t chunk_hint = 16ull << 20) {
        release_all();
        dev_ = dev;
        gran_ = (size_t)strata::nemochonk::nc_vmm_granularity(dev);
        if (gran_ == 0 || bytes == 0) return false;
        chunk_ = round_up(std::max(gran_, chunk_hint));
        reserved_ = round_up(bytes);
        const auto& a = strata::nemochonk::NcVmmApi::get();
        if (a.reserve(&va_, reserved_, gran_, 0, 0) != CUDA_SUCCESS) { va_ = 0; reserved_ = 0; return false; }
        if (grow_to(reserved_) < bytes) { release_all(); return false; }
        return true;
    }
    uint8_t* base() const { return reinterpret_cast<uint8_t*>(va_); }
    size_t mapped_bytes() const { return mapped_; }
    size_t reserved_bytes() const { return reserved_; }
    size_t granule() const { return gran_; }

    // trim_to frees whole allocations, not arbitrary numbers of expert slots.
    // The last allocation may be shorter than chunk_ after a restore.
    size_t trim_amount(size_t wanted) const {
        size_t bytes = 0;
        for (auto i = chunks_.rbegin(); i != chunks_.rend() && bytes < wanted; ++i) bytes += i->size;
        return bytes;
    }

    size_t trim_to(size_t keep_bytes) {
        if (!va_) return 0;
        const auto& a = strata::nemochonk::NcVmmApi::get();
        const size_t keep = round_up(keep_bytes);
        size_t freed = 0;
        while (!chunks_.empty() && chunks_.back().off >= keep) {
            const Chunk c = chunks_.back();
            chunks_.pop_back();
            a.unmap(va_ + c.off, c.size);
            a.release(c.h);
            mapped_ = c.off;
            freed += c.size;
        }
        return freed;
    }

    size_t grow_to(size_t target_bytes, size_t allowance = SIZE_MAX) {
        if (!va_) return 0;
        const auto& a = strata::nemochonk::NcVmmApi::get();
        const size_t target = std::min(reserved_, round_up(target_bytes));
        while (mapped_ < target) {
            const size_t add = std::min(chunk_, target - mapped_);
            if (add > allowance) break;  // Never round the available bytes up to a chunk.
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = dev_;
            CUmemGenericAllocationHandle h;
            if (a.create(&h, add, &prop, 0) != CUDA_SUCCESS) break;
            if (a.map(va_ + mapped_, add, 0, h, 0) != CUDA_SUCCESS) { a.release(h); break; }
            CUmemAccessDesc d{};
            d.location = prop.location;
            d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if (a.access(va_ + mapped_, add, &d, 1) != CUDA_SUCCESS) {
                a.unmap(va_ + mapped_, add);
                a.release(h);
                break;
            }
            chunks_.push_back({h, mapped_, add});
            mapped_ += add;
            allowance -= add;
        }
        return mapped_;
    }

    void release_all() {
        if (!va_) return;
        trim_to(0);
        const auto& a = strata::nemochonk::NcVmmApi::get();
        a.free_va(va_, reserved_);
        va_ = 0;
        reserved_ = 0;
        mapped_ = 0;
    }

private:
    struct Chunk { CUmemGenericAllocationHandle h; size_t off, size; };
    size_t round_up(size_t n) const { return (n + gran_ - 1) / gran_ * gran_; }
    int dev_ = 0;
    CUdeviceptr va_ = 0;
    size_t gran_ = 0, chunk_ = 0, reserved_ = 0, mapped_ = 0;
    std::vector<Chunk> chunks_;
};

}  // namespace ncx
#endif  // STRATA_USE_HIP

namespace ncx {
// Non-owning mirror for consecutive chunks of one DSA layer in one super-batch.
// Append, copies and attention are ordered on the same stream.
struct KvStage {
    uint8_t* keys = nullptr;
    uint8_t* values = nullptr;
    size_t capacity_per_plane = 0;
    size_t filled = 0;
    size_t row_bytes = 512; // 256 BF16 values, or 272 bytes for packed Q8_0

#if !defined(STRATA_USE_HIP)
    // Only the unused tail of the fixed arena is available. An incremental
    // append may still write right up to the end of the second plane.
    float* score_space(size_t arena_bytes, size_t end, int rows) const {
        if (!keys || !end || rows <= 0 || capacity_per_plane > arena_bytes / 2 ||
            !row_bytes || end > capacity_per_plane / row_bytes || values != keys + capacity_per_plane) return nullptr;
        const size_t available = arena_bytes - 2 * capacity_per_plane;
        if (end > available / sizeof(float) / size_t(rows)) return nullptr;
        return reinterpret_cast<float*>(values + capacity_per_plane);
    }

    cudaError_t extend(const void* k, const void* v, size_t bytes, cudaStream_t st, bool& staged) {
        staged = false;
        if (bytes <= filled || bytes > capacity_per_plane) return cudaSuccess;
        if (!keys || !values || !k || !v) return cudaErrorInvalidValue;
        const size_t n = bytes - filled;
        auto rc = cudaMemcpyAsync(keys + filled, static_cast<const uint8_t*>(k) + filled, n, cudaMemcpyDefault, st);
        if (rc != cudaSuccess) return rc;
        rc = cudaMemcpyAsync(values + filled, static_cast<const uint8_t*>(v) + filled, n, cudaMemcpyDefault, st);
        if (rc != cudaSuccess) return rc;
        filled = bytes;
        staged = true;
        return cudaSuccess;
    }
#endif
};
}  // namespace ncx
