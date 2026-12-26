// Host only. Track handles, not the contents of the reserved addresses.
#include "../nc_nano_kv.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace {
#define CHECK(ok) do { if (!(ok)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #ok); std::exit(1); } } while (0)

constexpr int full = 1048576;
constexpr uint64_t page = 2u << 20;

struct Range {
    struct Chunk { uint64_t handle = 0; bool host = false; };
    static constexpr int count = 8*3; // K, V, device index per DSA layer
    static inline Range* plane[count]{};
    static inline uint64_t gran[count]{};
    static inline uint64_t created = 0, detached = 0, freed = 0;
    static inline int maps = 0, fail_reserve = -1;

    int id = -1;
    int64_t fail_map = -1, fail_unmap = -1;
    bool fail_access = false;
    uint64_t requested = 0;
    mutable uint8_t tag = 0;
    std::vector<Chunk> pages;

    bool reserve(int device, uint64_t bytes) {
        CHECK(device == 7 && id == -1 && bytes);
        int n = 0;
        while (n < count && plane[n]) ++n;
        CHECK(n < count);
        if (n == fail_reserve) return false;
        plane[n] = this;
        id = n;
        fail_map = fail_unmap = -1;
        fail_access = false;
        requested = bytes;
        pages.resize(1 + (bytes - 1) / gran[id]);
        return true;
    }
    uint8_t* base() const { return id < 0 ? nullptr : &tag; }
    uint64_t granularity() const { return id < 0 ? 0 : gran[id]; }
    int64_t chunks() const { return int64_t(pages.size()); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && pages[i].handle; }
    bool is_host_chunk(int64_t i) const { return mapped(i) && pages[i].host; }

    template<class Take>
    bool map_range(int64_t lo, int64_t hi, Take&& take) {
        CHECK(take() == 0); // NcVmmRange allocates its own device chunk.
        return map(lo,hi,false);
    }
    bool map_range_host(int64_t lo, int64_t hi) {
        CHECK(id % 3 != 2);
        return map(lo,hi,true);
    }
    bool map(int64_t lo, int64_t hi, bool host) {
        CHECK(lo >= 0 && lo < hi && hi <= chunks());
        ++maps;
        for (auto i = lo; i < hi; ++i) {
            CHECK(!mapped(i));
            if (i == fail_map) return false;
            pages[i] = {++created,host};
        }
        if (!fail_access) return true;
        // A failed access commit can roll back with a hole before a live page.
        for (auto i = lo; i < hi - 1; ++i) free_chunk(unmap(i));
        return false;
    }
    uint64_t unmap(int64_t i) {
        CHECK(!detached && mapped(i));
        if (i == fail_unmap) return 0;
        detached = std::exchange(pages[i].handle, 0);
        return detached;
    }
    static void free_chunk(uint64_t h) {
        CHECK(h && h == detached);
        detached = 0;
        ++freed;
    }
    void release() {
        if (id < 0) return;
        for (int64_t i = 0; i < chunks(); ++i)
            if (mapped(i)) free_chunk(unmap(i));
        pages.clear();
        plane[id] = nullptr;
        id = -1;
    }
    ~Range() { release(); }
};

using Layer = strata::nemochonk::nano::KvLayer<Range, Range::free_chunk>;
auto& planes = Range::plane;

void clean() {
    for (const auto* r : planes) CHECK(!r);
    CHECK(!Range::detached && Range::freed == Range::created);
}

// Count attached handles, including any survivors after an incomplete change.
template<class Owner>
void physical(const Owner& kv, Layer::Footprint expected) {
    Layer::Footprint actual{};
    for (const auto* r : planes) {
        if (!r) continue;
        for (const auto& p : r->pages) {
            if (!p.handle) continue;
            (p.host ? actual.host : actual.device) += r->granularity();
            if (r->id % 3 == 2) actual.index += r->granularity();
        }
    }
    CHECK(kv.device_bytes() == actual.device && kv.host_bytes() == actual.host);
    CHECK(expected.device == actual.device && expected.host == actual.host && expected.index == actual.index);
}

// Expected whole pages *per plane*, independently of the owner's arithmetic.
void check(const Layer& kv, int rows, int device, int host, int index) {
    CHECK(kv.mapped_rows() == rows && !kv.bases(0,rows+1));
    const auto b = kv.bases(0,rows);
    CHECK(b && b->k == planes[0]->base() && b->v == planes[1]->base() && b->index == planes[2]->base());
    const auto gran = Range::gran[0];
    CHECK(kv.device_bytes() == (2*device + index)*gran);
    CHECK(kv.host_bytes() == 2*host*gran);
    const auto f = kv.footprint(rows);
    CHECK(f && f->device == kv.device_bytes() && f->host == kv.host_bytes() && f->index == index*gran);
    for (auto* r : planes) {
        if (!r) continue;
        CHECK(r->id < 3);
        const int count = r->id == 2 ? index : device + host;
        for (int64_t i = 0; i < r->chunks(); ++i) {
            CHECK(r->mapped(i) == (i < count));
            CHECK(r->is_host_chunk(i) == (r->id != 2 && i >= device && i < count));
        }
    }
}

void packed() {
    Layer kv;
    CHECK(kv.reserve(7,full,272,32768));
    CHECK(planes[0]->requested == 272*full && planes[1]->requested == 272*full);
    CHECK(planes[2]->requested == 256*full);
    check(kv,0,0,0,0);
    const auto start = *kv.bases(0,0);
    CHECK(kv.ensure(32768));
    check(kv,32768,5,0,4);
    const auto first = planes[0]->pages[0].handle;
    CHECK(kv.ensure(32769));
    check(kv,32769,5,0,5);
    const int calls = Range::maps;
    CHECK(kv.ensure(38550) && kv.ensure(38550) && kv.ensure(1));
    CHECK(Range::maps == calls);
    const auto one = kv.footprint(1); // Unlike ensure(1), forecast an exact trim.
    CHECK(one && one->device == 3*page && !one->host && one->index == page);
    check(kv,38550,5,0,5);
    // Row 38550 needs 160 bytes on device and 112 on host, in both K and V.
    static_assert(38550*272 + 160 == 5*page);
    CHECK(!kv.bases(38550,1) && kv.ensure(38551) && kv.bases(38550,1));
    check(kv,38551,5,1,5);
    CHECK(kv.ensure(full));
    check(kv,full,5,131,128);
    CHECK(kv.rewind(38551));
    check(kv,38551,5,1,5);
    CHECK(kv.rewind(38550));
    check(kv,38550,5,0,5);
    CHECK(kv.rewind(1) && planes[0]->pages[0].handle == first);
    check(kv,1,1,0,1);
    CHECK(kv.reset() && kv.reset());
    check(kv,0,0,0,0);
    CHECK(Range::created == Range::freed);
    CHECK(kv.ensure(full));
    check(kv,full,5,131,128);
    const auto end = kv.bases(full-1,1);
    CHECK(end && start.k == end->k && start.v == end->v && start.index == end->index);
}

void bounds_and_bf16() {
    Layer kv;
    CHECK(!kv.footprint(0));
    CHECK(!kv.bases(0,0) && !kv.ensure(0) && !kv.reset());
    CHECK(!kv.reserve(-1,32,512,0) && !kv.reserve(7,0,512,0) && !kv.reserve(7,full+1,512,0));
    CHECK(!kv.reserve(7,32,256,0) && !kv.reserve(7,32,272,-1) && !kv.reserve(7,32,512,33));
    Range::fail_reserve = 2;
    CHECK(!kv.reserve(7,32768,512,0) && !kv.bases(0,0));
    CHECK(!kv.footprint(0));
    clean();
    Range::fail_reserve = -1;
    CHECK(kv.reserve(7,32768,512,0) && !kv.reserve(7,32768,512,0));
    CHECK(!kv.footprint(-1) && !kv.footprint(32769) && !kv.footprint(INT64_MAX));
    CHECK(kv.ensure(0) && kv.ensure(32768));
    CHECK(!kv.ensure(-1) && !kv.ensure(32769) && !kv.rewind(-1) && !kv.rewind(32769));
    CHECK(!kv.bases(-1,1) && !kv.bases(0,-1) && !kv.bases(INT64_MAX,1) && !kv.bases(1,INT64_MAX));
    check(kv,32768,8,0,4);
    CHECK(kv.release() && !kv.bases(0,0) && !kv.footprint(0));
    clean();
    CHECK(kv.reserve(7,full,512,32768) && kv.ensure(32769));
    check(kv,32769,8,1,5);
    CHECK(kv.ensure(full));
    check(kv,full,8,248,128);
}

void blocked(Layer& kv, int device, int host, int index) {
    CHECK(!kv.bases(0,0) && !kv.bases(0,1) && kv.mapped_rows() == 0);
    CHECK(!kv.ensure(1) && !kv.ensure(full) && !kv.rewind(1) && !kv.reset());
    CHECK(!kv.reserve(7,full,512,0));
    CHECK(!kv.footprint(0) && !kv.footprint(full));
    physical(kv,{device*page,host*page,index*page});
}

void failures() {
    Layer kv;
    CHECK(kv.reserve(7,full,272,32768) && kv.ensure(32768));
    planes[1]->fail_map = 7;
    const auto f = kv.footprint(65536);
    CHECK(f && f->device == 18*page && f->host == 8*page && f->index == 8*page);
    CHECK(!kv.ensure(65536)); // K gained four host pages; V only two.
    blocked(kv,14,6,4);
    CHECK(kv.release());
    clean();

    CHECK(kv.reserve(7,full,512,0));
    planes[2]->fail_map = 2;
    CHECK(!kv.ensure(32768));
    blocked(kv,18,0,2);
    CHECK(kv.release());
    clean();

    CHECK(kv.reserve(7,full,512,32768) && kv.ensure(32769));
    planes[1]->fail_unmap = 8;
    CHECK(!kv.rewind(32768)); // Only K's host page was detached.
    blocked(kv,21,1,5);
    CHECK(!kv.release() && planes[1]->mapped(8));
    blocked(kv,13,1,5);
    planes[1]->fail_unmap = -1;
    CHECK(kv.release());
    clean();

    CHECK(kv.reserve(7,full,512,0));
    planes[0]->fail_access = true;
    CHECK(!kv.ensure(32768) && !planes[0]->mapped(0) && planes[0]->mapped(7));
    blocked(kv,1,0,0); // Sparse survivor, not part of mapped_prefix(). Destructor cleans it.
}

void prospective() {
    Layer kv;
    Range::gran[1] = 2*page;
    Range::gran[2] = page/2;
    CHECK(kv.reserve(7,full,272,32768));
    // Index pages cover 4096 rows. K crosses to host at 38551, V at 46261.
    for (const int target : {0,1,4095,4096,4097,7709,7710,7711,32767,32768,32769,
                             38550,38551,46260,46261,full,46260,38550,1,0,full}) {
        const auto rows = kv.mapped_rows();
        const auto device = kv.device_bytes(), host = kv.host_bytes();
        const auto maps = Range::maps;
        const auto created = Range::created, freed = Range::freed;
        const auto f = std::as_const(kv).footprint(target);
        CHECK(f && f->index <= f->device);
        CHECK(rows == kv.mapped_rows() && device == kv.device_bytes() && host == kv.host_bytes());
        CHECK(maps == Range::maps && created == Range::created && freed == Range::freed);
        CHECK(target < rows ? kv.rewind(target) : kv.ensure(target));
        CHECK(kv.mapped_rows() == target);
        physical(kv,*f);
    }
}

void granularity_limits() {
    Layer kv;
    for (auto& g : Range::gran) g = UINT64_MAX/3;
    CHECK(kv.reserve(7,1,512,0));
    const auto f = kv.footprint(1);
    CHECK(f && f->device == UINT64_MAX && !f->host && f->index == UINT64_MAX/3);
    // Bad range metadata must not cause a divide by zero or wrap the sum.
    Range::gran[0] = 0;
    CHECK(!kv.footprint(1));
    Range::gran[0] = UINT64_MAX/3 + 1;
    CHECK(!kv.footprint(1));
    Range::gran[0] = UINT64_MAX/3;
    CHECK(kv.ensure(1));
    physical(kv,*f);
    CHECK(kv.release());
}

using Bank = strata::nemochonk::nano::KvBank<Range, Range::free_chunk>;

void bank_mappings() {
    for (auto& g : Range::gran) g = page;
    Range::gran[22] = 2*page; // last layer rounds V and index differently
    Range::gran[23] = page/2;
    Bank kv;
    CHECK(!kv.ensure(0) && !kv.rewind(0) && !kv.bases(0,0,0) && !kv.footprint(0));
    Range::fail_reserve = 23;
    CHECK(!kv.reserve(7,full,272,32768) && !kv.bases(0,0,0) && !kv.footprint(0));
    clean();
    Range::fail_reserve = -1;
    CHECK(kv.reserve(7,full,272,32768) && !kv.rewind(1));
    CHECK(!kv.footprint(-1) && !kv.footprint(full+1) && !kv.footprint(INT64_MAX));
    const auto split = kv.footprint(38551);
    CHECK(split && split->device == 121*page && split->host == 15*page && split->index == 40*page);
    for (const int target : {0,32768,32769,38550,38551,full,38550,1,0,full}) {
        const auto rows = kv.mapped_rows();
        const auto created = Range::created, freed = Range::freed;
        const auto f = std::as_const(kv).footprint(target);
        CHECK(f && kv.mapped_rows() == rows && Range::created == created && Range::freed == freed);
        CHECK(target < rows ? kv.rewind(target) : kv.ensure(target));
        CHECK(kv.mapped_rows() == target);
        physical(kv,*f);
        for (int i = 0; i < 8; ++i) {
            const auto b = kv.bases(i,target ? target-1 : 0,target ? 1 : 0);
            CHECK(b && b->k == planes[3*i]->base() && b->v == planes[3*i+1]->base() &&
                  b->index == planes[3*i+2]->base() && !kv.bases(i,target,1));
        }
    }
    CHECK(!kv.reserve(7,full,512,0) && !kv.ensure(-1) && !kv.ensure(full+1));
    CHECK(!kv.rewind(-1) && !kv.rewind(full+1) && kv.ensure(1) && kv.mapped_rows() == full);
    CHECK(!kv.bases(-1,0,1) && !kv.bases(8,0,1) && !kv.bases(7,1,INT64_MAX));
    CHECK(kv.bases(7,full-1,1) && kv.release() && !kv.bases(7,0,0) && !kv.footprint(0));
}

void blocked(Bank& kv, int device, int host, int index) {
    CHECK(!kv.mapped_rows() && !kv.footprint(0) && !kv.footprint(full));
    for (int i = 0; i < 8; ++i) CHECK(!kv.bases(i,0,0) && !kv.bases(i,0,1));
    CHECK(!kv.ensure(0) && !kv.ensure(full) && !kv.rewind(0) && !kv.reserve(7,full,512,0));
    physical(kv,{device*page,host*page,index*page});
}

void bank_failures() {
    for (auto& g : Range::gran) g = page;
    Bank kv;
    CHECK(kv.reserve(7,full,512,32768) && kv.ensure(32768));
    planes[3*4+1]->fail_map = 8;
    CHECK(!kv.ensure(32769)); // four layers grew, then only K on layer 4
    blocked(kv,164,9,36);
    CHECK(kv.release());
    clean();

    CHECK(kv.reserve(7,full,512,32768) && kv.ensure(32769));
    planes[3*4+1]->fail_unmap = 8;
    CHECK(!kv.rewind(32768));
    blocked(kv,164,7,36);
    CHECK(!kv.release());
    blocked(kv,13,1,5); // only layer 4's V and index remain mapped
    planes[3*4+1]->fail_unmap = -1;
    CHECK(kv.release());
    clean();

    CHECK(kv.reserve(7,full,512,0) && kv.ensure(1));
    planes[0]->fail_unmap = 0;
    CHECK(!kv.release());
    blocked(kv,3,0,1);
    for (int i = 3; i < Range::count; ++i) CHECK(!planes[i]);
    planes[0]->fail_unmap = -1;
    CHECK(kv.release() && kv.release());
}

void bank_limits() {
    for (auto& g : Range::gran) g = UINT64_MAX / Range::count;
    Range::gran[23] += UINT64_MAX % Range::count;
    Bank kv;
    CHECK(kv.reserve(7,1,512,0));
    const auto f = kv.footprint(1);
    CHECK(f && f->device == UINT64_MAX);
    ++Range::gran[23]; // each layer still fits, but the bank no longer does
    CHECK(!kv.footprint(1) && !kv.ensure(1) && kv.footprint(0) && !kv.device_bytes());
    --Range::gran[23];
    CHECK(kv.ensure(1));
    physical(kv,*f);
    CHECK(kv.release());
}
} // namespace

int main() {
    for (auto& g : Range::gran) g = page;
    packed();
    clean();
    bounds_and_bf16();
    clean();
    failures();
    clean();
    prospective();
    clean();
    granularity_limits();
    clean();
    for (auto& g : Range::gran) g = 4096;
    {
        Layer kv;
        CHECK(kv.reserve(7,32,272,15) && kv.ensure(15));
        check(kv,15,1,0,1);
        CHECK(kv.ensure(16));
        check(kv,16,1,1,1);
        CHECK(kv.ensure(17));
        check(kv,17,1,1,2);
    }
    clean();
    bank_mappings();
    clean();
    bank_failures();
    clean();
    bank_limits();
    clean();
    std::puts("PASS Nano per-layer KV mappings");
}
