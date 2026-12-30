#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ncx/ncx_kvarena.hpp"
#include "ncx/ncx_kv_stream.hpp"
#include "nc_kernels.cuh"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
using strata::nemochonk::NcVmmApi;
constexpr size_t capacity = 65536, index_row = 256;
constexpr int probes = 5;

// No need to exhaust RAM to test partial growth. Only this single-threaded
// fixture substitutes the driver's allocation callback, for a single call.
static decltype(&cuMemCreate) real_create;
static CUmemLocationType fail_type;
static int until_failure;
static CUresult CUDAAPI fail_nth(CUmemGenericAllocationHandle* h, size_t size,
                                 const CUmemAllocationProp* prop, unsigned long long flags) {
    if (prop->location.type == fail_type && --until_failure == 0) return CUDA_ERROR_OUT_OF_MEMORY;
    return real_create(h, size, prop, flags);
}

void fail_growth(ncx::KvArena& arena, size_t n, CUmemLocationType type, int nth) {
    auto& api = const_cast<NcVmmApi&>(NcVmmApi::get());
    real_create = api.create;
    fail_type = type;
    until_failure = nth;
    api.create = fail_nth;
    const bool ok = arena.ensure(n);
    api.create = real_create;
    assert(!ok && until_failure == 0 && arena.host_failure() == (type == CU_MEM_LOCATION_TYPE_HOST));
}

// --kv-grow reuses device handles. The split layout must never borrow
// or return any, even for its device-only index.
void test_pool_exchange() {
    ncx::KvArena device, split;
    assert(device.init(0, capacity) && split.init(0, capacity));
    const size_t g = device.granule();
    ncx::PoolArena pool;
    assert(pool.init(0, 4 * g, 2 * g, 2 * g));
    auto take = [&] { return pool.take_chunk(2 * g); };
    auto give = [&](ncx::KvArena::Handle h) { return pool.give_chunk(h); };
    assert(device.add(512) && device.add(index_row));
    assert(device.ensure_with(1, take));
    assert(device.borrowed_chunks() == 2 && pool.mapped_bytes() == 2 * g);
    device.shrink_with(0, give);
    assert(device.returned_chunks() == 2 && pool.mapped_bytes() == 4 * g);
    assert(split.add_host(512) && split.add(index_row));
    assert(split.ensure_with(1, take));
    assert(split.borrowed_chunks() == 0 && split.host_bytes() == g && pool.mapped_bytes() == 4 * g);
    split.shrink_with(0, [](ncx::KvArena::Handle) { assert(false); return false; });
    assert(split.mapped_bytes() == 0);
}

void test_index_failure() {
    ncx::KvArena a;
    assert(a.init(0, capacity));
    const size_t g = a.granule();
    for (int layer = 0; layer < 2; ++layer)
        assert(a.add_host(512) && a.add_host(512) && a.add(index_row));
    assert(a.device_bytes_needed(1) == 2 * g);
    fail_growth(a, 1, CU_MEM_LOCATION_TYPE_DEVICE, 2);
    assert(a.host_bytes() == 4 * g && a.mapped_bytes() == 5 * g);
    assert(a.bytes_needed(1) == g && a.device_bytes_needed(1) == g);
    assert(a.ensure(1) && !a.host_failure());
    assert(a.host_bytes() == 4 * g && a.mapped_bytes() == 6 * g);
    assert(!a.bytes_needed(1) && !a.device_bytes_needed(1));
}

void test_growth_failure(size_t prefix) {
    ncx::KvArena arena;
    assert(arena.init(0, capacity));
    assert(arena.add(512, prefix) && arena.add(index_row));
    const size_t expected = arena.device_bytes_needed(capacity);
    fail_growth(arena, capacity, CU_MEM_LOCATION_TYPE_HOST, 1);
    assert(!arena.host_bytes());
    assert(arena.mapped_bytes() == prefix * 512);
    assert(arena.device_bytes_needed(capacity) == expected - arena.mapped_bytes());
    assert(arena.ensure(capacity) && !arena.host_failure());
    assert(arena.mapped_bytes() - arena.host_bytes() == expected);
    assert(!arena.device_bytes_needed(capacity));
    ncx::PoolArena pool;
    const size_t g = arena.granule();
    assert(pool.init(0, 9 * g, 4 * g));
    // A partial last chunk and rounding below it: don't evict slots without
    // freeing enough actual pages to meet the configured budget.
    assert(pool.trim_amount(0) == 0);
    assert(pool.trim_amount(1) == g);
    assert(pool.trim_amount(g + 1) == 5 * g);
    assert(pool.trim_to(9 * g - pool.trim_amount(g + 1)) == 5 * g);
    assert(pool.trim_amount(g) == 4 * g);
    // An allowance one byte short must not round up into the reserve.
    // Restore only complete chunks, including the short final chunk.
    assert(pool.grow_to(9 * g, 4 * g - 1) == 4 * g);
    assert(pool.grow_to(9 * g, 5 * g - 1) == 8 * g);
    assert(pool.grow_to(9 * g, 0) == 8 * g);
    assert(pool.grow_to(9 * g, g) == 9 * g);
    assert(pool.trim_to(4 * g) == 5 * g);
    assert(pool.grow_to(9 * g) == 9 * g);
}

// Use the same VAs for two different layers. An old extent must never
// suppress a copy for the next layer or a subsequent, shorter request.
template<size_t row = 512>
void test_stage(size_t prefix) {
    ncx::KvArena a;
    assert(a.init(0, capacity));
    constexpr size_t bytes = capacity * row;
    auto* k = static_cast<uint8_t*>(prefix ? a.add(row, prefix) : a.add_host(row));
    auto* v = static_cast<uint8_t*>(prefix ? a.add(row, prefix) : a.add_host(row));
    assert(k && v && a.ensure(capacity) && a.host_bytes() > 0);
    if (!prefix) assert(a.host_bytes() == a.mapped_bytes());
    uint8_t* scratch = nullptr;
    cudaStream_t st;
    assert(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    constexpr size_t score_bytes = 64 * capacity * sizeof(float);
    constexpr size_t total = 2 * bytes + score_bytes;
    assert(cudaMalloc(&scratch, total) == cudaSuccess);
    // Streamed prefill keeps both planes elsewhere. Only an empty stage
    // may give its entire fixed row arena to the indexer.
    ncx::KvStage empty{};
    assert(empty.score_space(score_bytes, capacity, 64, scratch) == reinterpret_cast<float*>(scratch));
    assert(!empty.score_space(score_bytes - 1, capacity, 64, scratch));
    assert(!empty.score_space(score_bytes, capacity, 0, scratch));
    assert(!empty.score_space(score_bytes, 0, 64, scratch));
    assert(!empty.score_space(score_bytes, capacity, 64, scratch + 1));
    // Include the row crossing the rounded device boundary for packed Q8.
    const size_t edge = (prefix * row + a.granule() - 1) / a.granule() * a.granule();
    const size_t first = (edge / row + 1) * row;
    assert(first < bytes);
    std::vector<uint8_t> result(bytes);
    assert(cudaMemsetAsync(scratch, 0xcc, total, st) == cudaSuccess);
    for (int layer : {1, 2}) {
        ncx::KvStage stage{scratch, scratch + bytes, bytes, 0, row};
        bool staged = true;
        assert(stage.extend(k, v, bytes + row, st, staged) == cudaSuccess && !staged);
        assert(cudaMemsetAsync(k, layer, bytes, st) == cudaSuccess);
        assert(cudaMemsetAsync(v, layer + 10, bytes, st) == cudaSuccess);
        assert(stage.extend(k, v, first, st, staged) == cudaSuccess && staged);
        auto verify = [&](size_t n) {
            for (int plane : {0, 1}) {
                assert(cudaMemcpyAsync(result.data(), scratch + plane * bytes, n, cudaMemcpyDeviceToHost, st) == cudaSuccess);
                assert(cudaStreamSynchronize(st) == cudaSuccess);
                for (size_t i = 0; i < n; ++i) assert(result[i] == layer + 10 * plane + (i >= first));
            }
        };
        verify(first); // The whole prefix plus one host row (row zero for all-host).
        // Reserve both complete planes, not just the rows copied so far.
        float* scores = stage.score_space(total, capacity, 64);
        assert(!stage.score_space(total, capacity, 64, scratch));
        assert(reinterpret_cast<uint8_t*>(scores) == scratch + 2 * bytes);
        assert(!stage.score_space(total - 1, capacity, 64));
        assert(!stage.score_space(total, capacity + 1, 32));
        assert(!ncx::KvStage{}.score_space(total, capacity, 64));
        assert(cudaMemsetAsync(scores, 0xa5, score_bytes, st) == cudaSuccess);
        // Poison the old source to catch accidentally copying it again.
        assert(cudaMemsetAsync(k, 99, first, st) == cudaSuccess);
        assert(cudaMemsetAsync(v, 98, first, st) == cudaSuccess);
        assert(cudaMemsetAsync(k + first, layer + 1, bytes - first, st) == cudaSuccess);
        assert(cudaMemsetAsync(v + first, layer + 11, bytes - first, st) == cudaSuccess);
        assert(stage.extend(k, v, bytes, st, staged) == cudaSuccess && staged);
        assert(cudaMemcpyAsync(result.data(), scores, score_bytes, cudaMemcpyDeviceToHost, st) == cudaSuccess);
        assert(cudaStreamSynchronize(st) == cudaSuccess);
        for (size_t i = 0; i < score_bytes; ++i) assert(result[i] == 0xa5);
        verify(bytes);
    }
    assert(cudaFree(scratch) == cudaSuccess);
    assert(cudaStreamDestroy(st) == cudaSuccess);
}

// Exercise the real BF16 append and the same pageable copies as conversation
// parking. A host-only allocation must work from row zero in both directions.
void test_host_restore() {
    constexpr int rows = 4097, dim = 256;
    constexpr size_t row = dim * sizeof(__nv_bfloat16), bytes = rows * row;
    constexpr size_t keep = (rows - 2) * row;
    ncx::KvArena a;
    assert(a.init(0, capacity) && !a.add_host(0) && !a.add_host(SIZE_MAX));
    auto* k = static_cast<uint8_t*>(a.add_host(row));
    auto* v = static_cast<uint8_t*>(a.add_host(row));
    assert(k && v && a.ensure(rows - 2) && a.mapped_bytes() == a.host_bytes());
    cudaStream_t st;
    assert(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    uint8_t* buf = nullptr;
    assert(cudaMalloc(&buf, 2 * bytes) == cudaSuccess);
    std::vector<uint8_t> src(2 * bytes), parked(src.size()), out(src.size());
    for (size_t i = 0; i < src.size(); ++i) src[i] = (i * 31 + i / row) % 251;
    assert(cudaMemcpyAsync(buf, src.data(), src.size(), cudaMemcpyHostToDevice, st) == cudaSuccess);
    auto append = [&](int pos, int count) {
        strata::nemochonk::nc_kv_cache_append(reinterpret_cast<__nv_bfloat16*>(buf + pos * row),
                                             reinterpret_cast<__nv_bfloat16*>(buf + bytes + pos * row),
                                             k, v, pos, count, dim, st);
        assert(cudaGetLastError() == cudaSuccess);
    };
    append(0, rows - 2);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(a.ensure(rows) && a.mapped_bytes() == a.host_bytes());
    append(rows - 2, 2); // Cross the 2 MiB boundary between separate host allocations.
    auto check_stage = [&](size_t n) {
        assert(cudaMemsetAsync(buf, 0xcc, 2 * bytes, st) == cudaSuccess);
        ncx::KvStage stage{buf, buf + bytes, bytes};
        bool copied = false;
        assert(stage.extend(k, v, n, st, copied) == cudaSuccess && copied);
        assert(cudaMemcpyAsync(out.data(), buf, out.size(), cudaMemcpyDeviceToHost, st) == cudaSuccess);
        assert(cudaStreamSynchronize(st) == cudaSuccess);
        for (size_t base : {size_t(0), bytes})
            for (size_t i = 0; i < bytes; ++i) assert(out[base + i] == (i < n ? src[base + i] : 0xcc));
    };
    check_stage(bytes);
    assert(cudaMemcpyAsync(parked.data(), k, bytes, cudaMemcpyDeviceToHost, st) == cudaSuccess);
    assert(cudaMemcpyAsync(parked.data() + bytes, v, bytes, cudaMemcpyDeviceToHost, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess && parked == src);
    a.shrink(0);
    assert(!a.mapped_bytes() && a.ensure(rows - 2) && a.mapped_bytes() == a.host_bytes());
    assert(cudaMemsetAsync(k, 0xff, keep, st) == cudaSuccess && cudaMemsetAsync(v, 0xff, keep, st) == cudaSuccess);
    assert(cudaMemcpyAsync(k, parked.data(), keep, cudaMemcpyHostToDevice, st) == cudaSuccess);
    assert(cudaMemcpyAsync(v, parked.data() + bytes, keep, cudaMemcpyHostToDevice, st) == cudaSuccess);
    check_stage(keep);
    assert(cudaFree(buf) == cudaSuccess);
    assert(cudaStreamDestroy(st) == cudaSuccess);
    std::puts("verified host-only BF16 append=4097 park=4097 restore=4095");
}

// One block per row: first, either side of the first row touching host
// memory, that row itself, and last. Only copy the small staging buffer
// through the runtime; the GPU accesses both halves of a split packed row.
__global__ void transfer(uint8_t* k, uint8_t* v, uint8_t* index, size_t row,
                         size_t split_row, uint8_t* staging, bool store) {
    const size_t b = blockIdx.x;
    const size_t pos = b == 0 ? 0 : b == probes - 1 ? capacity - 1 : split_row + b - 2;
    const size_t stride = 2 * row + index_row;
    for (size_t i = threadIdx.x; i < stride; i += blockDim.x) {
        uint8_t* p = i < row ? k + pos * row + i :
                     i < 2 * row ? v + pos * row + (i - row) :
                                   index + pos * index_row + (i - 2 * row);
        if (store) *p = staging[b * stride + i];
        else staging[b * stride + i] = *p;
    }
}

void test_split(size_t row, size_t prefix, bool host_only = false) {
    ncx::KvArena a;
    assert(a.init(0, capacity));
    const size_t g = a.granule();
    assert(g);
    const auto up = [g](size_t n) { return (n + g - 1) / g * g; };
    // The probe before the marker must be valid even with zero device rows.
    const size_t marker = host_only ? 4096 : (prefix ? prefix : 32768);
    const size_t edge = up(marker * row), split_row = edge / row;
    const size_t kv_cap = up(capacity * row), idx_cap = up(capacity * index_row);
    const size_t limit = host_only ? 0 : (prefix ? edge : kv_cap);
    assert(split_row > 1 && split_row + 1 < capacity - 1);
    if (g == (2u << 20)) assert((edge % row != 0) == (row == 272));

    assert(!a.add(0) && !a.add(row, capacity + 1) && !a.add(SIZE_MAX));
    assert(!a.reserved_bytes());
    auto* k = static_cast<uint8_t*>(host_only ? a.add_host(row) : a.add(row, prefix));
    auto* v = static_cast<uint8_t*>(host_only ? a.add_host(row) : a.add(row, prefix));
    auto* idx = static_cast<uint8_t*>(a.add(index_row));
    assert(k && v && idx && a.reserved_bytes() == 2 * kv_cap + idx_cap);
    assert(!a.ensure(capacity + 1) && !a.mapped_bytes() && !a.host_bytes());

    // A GPU-accessible VA and the arena's counters do not prove residency.
    // Inspect the underlying allocation for each newly mapped granule.
    decltype(&cuMemRetainAllocationHandle) retain = nullptr;
    decltype(&cuMemGetAllocationPropertiesFromHandle) properties = nullptr;
    assert(NcVmmApi::resolve("cuMemRetainAllocationHandle", retain));
    assert(NcVmmApi::resolve("cuMemGetAllocationPropertiesFromHandle", properties));
    auto backing = [&](uint8_t* p, size_t from, size_t to, size_t device_end) {
        for (size_t off = from; off < to; off += g) {
            CUmemGenericAllocationHandle h{};
            CUmemAllocationProp prop{};
            assert(retain(&h, p + off) == CUDA_SUCCESS);
            const auto rc = properties(&prop, h);
            assert(NcVmmApi::get().release(h) == CUDA_SUCCESS);
            assert(rc == CUDA_SUCCESS && prop.type == CU_MEM_ALLOCATION_TYPE_PINNED);
            if (off < device_end) {
                assert(prop.location.type == CU_MEM_LOCATION_TYPE_DEVICE && prop.location.id == 0);
            } else {
#if CUDA_VERSION >= 12060
                assert(prop.location.type == CU_MEM_LOCATION_TYPE_HOST ||
                       prop.location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA);
#else
                assert(false && "host VMM requires CUDA 12.6+");
#endif
            }
        }
    };

    // Include NCX's 4 MiB growth slack, but never cross the split for slack.
    size_t kv = 0, index = 0;
    auto next = [&](size_t old, size_t need, size_t cap) {
        if (need <= old) return old;
        return std::min(cap, std::max(up(need), old ? old + up(4u << 20) : g));
    };
    auto grow = [&](size_t n) {
        const size_t nk = next(kv, n * row, n * row <= limit ? limit : kv_cap);
        const size_t ni = next(index, n * index_row, idx_cap);
        const size_t host = 2 * (nk - std::min(nk, limit));
        const size_t gpu = 2 * std::min(nk, limit) + ni;
        assert(a.bytes_for(n) == 2 * up(n * row) + up(n * index_row));
        assert(a.bytes_needed(n) == gpu + host - a.mapped_bytes());
        assert(a.device_bytes_needed(n) == gpu - (a.mapped_bytes() - a.host_bytes()));
        assert(a.ensure(n) && !a.host_failure());
        assert(!a.bytes_needed(n) && !a.device_bytes_needed(n));
        assert(a.mapped_bytes() == gpu + host && a.host_bytes() == host);
        backing(k, kv, nk, limit);
        backing(v, kv, nk, limit);
        backing(idx, index, ni, idx_cap);
        kv = nk;
        index = ni;
    };
    auto reset = [&] {
        a.shrink(0);
        assert(!a.mapped_bytes() && !a.host_bytes());
        assert(a.reserved_bytes() == 2 * kv_cap + idx_cap);
        kv = index = 0;
    };

    const size_t stride = 2 * row + index_row;
    std::vector<uint8_t> ref(probes * stride), out(ref.size());
    uint8_t* staging = nullptr;
    assert(cudaMalloc(&staging, ref.size()) == cudaSuccess);
    auto store = [&](int count, int generation) {
        for (size_t i = 0; i < count * stride; ++i) ref[i] = (31 * i + generation) % 251;
        assert(cudaMemcpy(staging, ref.data(), count * stride, cudaMemcpyHostToDevice) == cudaSuccess);
        transfer<<<count, 256>>>(k, v, idx, row, split_row, staging, true);
        assert(cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
    };
    auto verify = [&](int count) {
        assert(cudaMemset(staging, 0xff, count * stride) == cudaSuccess);
        transfer<<<count, 256>>>(k, v, idx, row, split_row, staging, false);
        assert(cudaGetLastError() == cudaSuccess);
        assert(cudaMemcpy(out.data(), staging, count * stride, cudaMemcpyDeviceToHost) == cudaSuccess);
        assert(std::equal(out.begin(), out.begin() + count * stride, ref.begin()));
    };

    grow(0);
    grow(1);
    if (edge > g) grow((edge - g) / row);
    grow(marker - 1);
    grow(marker);
    if (split_row > marker) {
        grow(marker + 1);
        grow(split_row);
    }
    store(2, 1);
    grow(split_row + 1);
    if (host_only && g == (2u << 20)) {
        // One granule covers 4096 BF16 rows but 8192 index rows. Drop
        // just the two 4 MiB host growth chunks, then fail V after K grows.
        constexpr size_t step = 4u << 20;
        a.shrink(4096);
        kv = g;
        assert(a.host_bytes() == 2 * g && a.mapped_bytes() == 3 * g);
        verify(2);
        assert(a.bytes_needed(4097) == 2 * step && !a.device_bytes_needed(4097));
        fail_growth(a, 4097, CU_MEM_LOCATION_TYPE_HOST, 2);
        assert(a.host_bytes() == 2 * g + step && a.mapped_bytes() == 3 * g + step);
        assert(a.bytes_needed(4097) == step && !a.device_bytes_needed(4097));
        grow(4097);
        verify(2);
        std::puts("verified host-only BF16 shrink/regrow rows=0,4095 retry=4097 device_growth=0");
    } else if (host_only) {
        std::puts("host-only 4097 retry requires 2 MiB granules");
    }
    grow(capacity);
    verify(2);
    store(probes, 2);
    assert(!a.ensure(capacity + 1) && !a.ensure(SIZE_MAX) && !a.host_failure());
    assert(a.mapped_bytes() == 2 * kv_cap + idx_cap && a.host_bytes() == 2 * (kv_cap - limit));
    verify(probes);
    reset();

    grow(capacity); // one call must map both memory types at the same addresses
    store(probes, 3);
    verify(probes);
    if (prefix) {
        // The one-shot index allocation is still live. Only K/V host
        // chunks are released, so regrowth must not charge a single GPU byte.
        a.shrink(prefix);
        kv = limit;
        assert(!a.host_bytes() && a.mapped_bytes() == 2 * limit + idx_cap);
        assert(a.bytes_needed(capacity) == 2 * (kv_cap - limit) && !a.device_bytes_needed(capacity));
        grow(capacity);
        verify(split_row == prefix ? 2 : 1); // The packed probe can lie beyond the logical prefix.
        store(probes, 4);
        verify(probes);
    }
    reset();
    assert(cudaFree(staging) == cudaSuccess);
    std::printf("verified %s row=%zu prefix=%zu granule=%zu split_row=%zu offset=%zu "
                "device=%zu host=%zu\n", host_only ? "host-only" : "split", row, prefix, g, split_row, edge % row,
                2 * limit + idx_cap, 2 * (kv_cap - limit));
}
} // namespace

static void test_stream_index(bool full) {
    ncx::KvStreamLayer layer;
    ncx::KvStreamStage stage;
    constexpr int prefix = 4096, ctx = 8192;
    size_t device = 0;
    assert(layer.init(ctx, prefix, 512, &device, nullptr, /*host_ram_cells=*/-1, full));
    assert(!layer.ssd_spill);
    assert(layer.idx_cells == (full ? ctx : prefix));
    assert(layer.idx_rows_to_vram(prefix - 1, 3) == (full ? 3 : 1));
    assert(stage.init(3, 512, nullptr));
    assert(cudaMemset(stage.d_kc, 0, 3 * 512) == cudaSuccess);
    assert(cudaMemset(stage.d_vc, 0, 3 * 512) == cudaSuccess);
    auto check = [&](int pos, int value, int mirrored) {
        assert(cudaMemset(stage.d_ikc, value, 3 * index_row) == cudaSuccess);
        stage.unstage_to_host(layer, pos, 3, nullptr);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        const auto* h = static_cast<const uint8_t*>(layer.h_ikc) + pos * index_row;
        assert(std::all_of(h, h + 3 * index_row, [=](uint8_t b) { return b == value; }));
        if (mirrored) {
            std::vector<uint8_t> got(mirrored * index_row);
            const auto* d = static_cast<const uint8_t*>(layer.d_res_ikc) + pos * index_row;
            assert(cudaMemcpy(got.data(), d, got.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
            assert(std::equal(got.begin(), got.end(), h));
        }
    };
    check(prefix - 1, 11, full ? 3 : 1);
    layer.hot_cache_engaged = true;
    assert(layer.idx_rows_to_vram(0, 3) == (full ? 3 : 0));
    check(ctx - 3, 22, full ? 3 : 0);
    check(ctx - 3, 33, full ? 3 : 0); // rewritten draft suffix
    stage.release();
    layer.release();
}

int main() {
    assert(cudaSetDevice(0) == cudaSuccess && cudaFree(nullptr) == cudaSuccess);
    test_stream_index(false);
    test_stream_index(true);
    ncx::KvArena arena;
    assert(arena.init(0, capacity) && arena.granule());
    test_pool_exchange();
    test_index_failure();
    test_host_restore();
    test_stage(0);
    test_split(512, 0, true);
    if ((4096 * 512) % arena.granule() == 0) {
        test_growth_failure(4096);
        test_stage(4096);
        test_split(512, 4096);
    } else {
        std::puts("4096-row BF16 split unsupported at this granularity");
    }
    test_growth_failure(16384);
    test_stage(16384);
    test_stage<272>(16384);
    for (size_t row : {512u, 272u})
        for (size_t prefix : {0u, 16384u, 32768u}) test_split(row, prefix);
}
