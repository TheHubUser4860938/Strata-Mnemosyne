// Linux host only. No model data or changes to the process lock limit.
#include "nc_nano_locked.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <utility>
#include <sys/mman.h>
#include <unistd.h>

using strata::nemochonk::nano::LockedPlane;

namespace {
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

constexpr size_t limit = 1u << 20;
static_assert(!std::is_copy_constructible_v<LockedPlane> && !std::is_copy_assignable_v<LockedPlane>);
static_assert(std::is_nothrow_move_constructible_v<LockedPlane>);

uint8_t pattern(size_t row, size_t col) {
    return uint8_t(1 + (row * 71 + col * 31 + (col >> 8)) % 255);
}

void fill(LockedPlane& plane, size_t first) {
    for (size_t i = first; i < plane.rows(); ++i) {
        const auto [dst, n] = plane.writable(i);
        CHECK(dst && n == plane.row_bytes());
        for (size_t j = 0; j < n; ++j) dst[j] = pattern(i, j);
    }
}

// All rows after the retained prefix must be fresh, even inside a shared page.
void verify(const LockedPlane& plane, const uint8_t* base, size_t width, size_t rows, size_t retained) {
    CHECK(plane.rows() == rows && plane.row_bytes() == width);
    for (size_t i = 0; i < rows; ++i) {
        const auto [src, n] = plane.read(i);
        static_assert(std::is_same_v<decltype(src), const uint8_t*>);
        CHECK(src == base + i * width && n == width);
        for (size_t j = 0; j < width; ++j)
            CHECK(src[j] == (i < retained ? pattern(i, j) : 0));
    }
    CHECK(!plane.read(rows).first && plane.read(rows).second == 0);
}

void absent(LockedPlane& plane, size_t i) {
    CHECK(!plane.read(i).first && !plane.read(i).second);
    CHECK(!plane.writable(i).first && !plane.writable(i).second);
}

void unmapped(uintptr_t address, size_t page) {
    unsigned char status = 0;
    CHECK(::mincore(reinterpret_cast<void*>(address), page, &status) == -1 && errno == ENOMEM);
}

void exercise(size_t width, size_t page) {
    const size_t one = page / width, two = 2 * page / width;
    // The next row fits in the nominal ceiling but would charge a third page.
    auto p = LockedPlane::make(width, limit, 3 * page - 1);
    CHECK(p && p->capacity() == two && p->reserved_bytes() == 2 * page);
    CHECK(p->grow(0) && p->rows() == 0 && !p->locked_bytes());
    absent(*p, 0);
    CHECK(p->grow(one) && p->locked_bytes() == page);
    auto* base = p->writable(0).first;
    CHECK(base && uintptr_t(base) % page == 0);
    unsigned char status[2]{};
    CHECK(!::mincore(base, 2 * page, status) && (status[0] & 1) && !(status[1] & 1));
    fill(*p, 0);
    absent(*p, one);
    CHECK(p->grow(one + 1) && p->locked_bytes() == 2 * page);
    verify(*p, base, width, one + 1, one);
    if (width == 272) CHECK(one * width < page && (one + 1) * width > page);
    CHECK(p->grow(two) && p->grow(two));
    fill(*p, one);
    verify(*p, base, width, two, two);

    CHECK((two + 1) * width <= 3 * page - 1);
    CHECK(!p->grow(two + 1) && !p->grow(limit + 1) && !p->grow(SIZE_MAX));
    CHECK(!p->grow(one) && !p->trim(two + 1) && !p->trim(SIZE_MAX));
    absent(*p, two);
    absent(*p, SIZE_MAX);
    CHECK(p->locked_bytes() == 2 * page && p->reserved_bytes() == 2 * page);
    verify(*p, base, width, two, two);

    CHECK(p->trim(one + 1) && p->locked_bytes() == 2 * page);
    absent(*p, one + 1);
    CHECK(p->grow(two));
    verify(*p, base, width, two, one + 1);
    fill(*p, one + 1);
    CHECK(p->trim(one) && p->locked_bytes() == page);
    absent(*p, one);
    CHECK(!::mincore(base, 2 * page, status) && (status[0] & 1) && !(status[1] & 1));
    CHECK(p->grow(two));
    verify(*p, base, width, two, one);
    CHECK(p->trim(0) && !p->locked_bytes() && !p->rows());
    absent(*p, 0);
    CHECK(p->grow(two));
    verify(*p, base, width, two, 0);
    fill(*p, 0);

    const auto address = uintptr_t(base);
    {
        LockedPlane owned(std::move(*p));
        absent(*p, 0);
        CHECK(!p->locked_bytes() && !p->reserved_bytes() && !p->grow(1));
        p.reset();
        verify(owned, base, width, two, two);
    }
    unmapped(address, page);
    unmapped(address + page, page);
}
} // namespace

int main() {
    const long bytes = ::sysconf(_SC_PAGESIZE);
    CHECK(bytes >= 1024);
    const size_t page = size_t(bytes);
    for (size_t bad : {size_t(0), size_t(255), size_t(271), size_t(513), SIZE_MAX})
        CHECK(!LockedPlane::make(bad, 1, page));
    CHECK(!LockedPlane::make(272, 0, page) && !LockedPlane::make(272, limit + 1, page));
    CHECK(!LockedPlane::make(272, SIZE_MAX, SIZE_MAX));
    CHECK(!LockedPlane::make(272, 1, 0) && !LockedPlane::make(272, 1, page - 1));
    for (size_t width : {256u, 272u, 512u}) exercise(width, page);

    auto p = LockedPlane::make(512, 1, SIZE_MAX);
    CHECK(p && p->capacity() == 1 && p->reserved_bytes() == page);
    CHECK(p->grow(1) && !p->grow(2));
    absent(*p, 1); // capacity, not page padding
    const auto address = uintptr_t(p->read(0).first);
    p->release();
    p->release();
    CHECK(!p->rows() && !p->reserved_bytes() && !p->locked_bytes() && !p->grow(1));
    absent(*p, 0);
    unmapped(address, page);
    std::puts("PASS Nano locked host plane");
}
