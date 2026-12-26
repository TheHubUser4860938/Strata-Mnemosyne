// Host only. Literal NCEPROF1 fixture, independent of the engine's writer.
#include "../nc_expert_profile.hpp"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using strata::nemochonk::read_expert_profile;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); return 1; } } while (0)

namespace {
using Bytes = std::vector<unsigned char>;

bool write_fixture(const std::string& path, const Bytes& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!bytes.empty())
        f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    f.close();
    return f.good();
}

void set_shape(Bytes& bytes, int layers, int experts) {
    const std::uint32_t dims[] = {std::uint32_t(layers), std::uint32_t(experts)};
    std::memcpy(bytes.data() + 8, dims, sizeof dims);
}

int exercise(const std::string& path) {
    Bytes valid = {
        'N','C','E','P','R','O','F','1', 2,0,0,0, 4,0,0,0,
        8,7,6,5,4,3,2,1,  255,255,255,255,255,255,255,255,
        0,0,0,0,0,0,0,0,  255,255,255,255,255,255,255,255,
        3,0,0,0,0,0,32,0, 4,0,0,0,0,0,32,0,
        254,255,255,255,255,255,255,255, 0,0,0,0,0,0,0,128
    };
    // The literals above are little-endian; legacy files use host byte order.
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) == 0) {
        std::reverse(valid.begin() + 8, valid.begin() + 12);
        std::reverse(valid.begin() + 12, valid.begin() + 16);
        for (auto p = valid.begin() + 16; p != valid.end(); p += 8) std::reverse(p, p + 8);
    }
    const std::vector<std::uint64_t> expected = {
        0x0102030405060708ULL, UINT64_MAX, 0, UINT64_MAX,  // tied IDs 1 and 3
        (1ULL << 53) + 3, (1ULL << 53) + 4, UINT64_MAX - 1, 1ULL << 63
    };
    std::vector<std::uint64_t> out(8, 0);  // unload starts with a zero-filled merge buffer
    const auto reject = [&](int layers, int experts) {
        const auto before = out;
        return !read_expert_profile(path, layers, experts, out) && out == before;
    };
    CHECK(!read_expert_profile("", 2, 4, out) && out == std::vector<std::uint64_t>(8, 0));
    CHECK(reject(2, 4) && !fs::exists(path));
    for (auto end = valid.begin(); end != valid.end(); ++end) {
        CHECK(write_fixture(path, Bytes(valid.begin(), end)));
        CHECK(reject(2, 4));  // every truncated header and payload, including partial counts
    }
    for (std::size_t i = 0; i < 8; ++i) {
        auto bad = valid;
        bad[i] ^= 1;
        CHECK(write_fixture(path, bad) && reject(2, 4));
    }
    CHECK(write_fixture(path, valid));
    CHECK(reject(4, 2) && reject(1, 4) && reject(2, 2));
    CHECK(read_expert_profile(path, 2, 4, out) && out == expected);

    // Also match the bad dimensions at the call site: don't just test mismatch.
    const int shapes[][2] = {{0,4}, {2,0}, {-1,4}, {2,-1}, {INT_MAX,INT_MAX}, {INT_MAX,1}};
    for (const auto& [layers, experts] : shapes) {
        auto bad = valid;
        set_shape(bad, layers, experts);
        CHECK(write_fixture(path, bad) && reject(2, 4) && reject(layers, experts));
    }
    auto extra = valid;
    extra.insert(extra.end(), {0, 255, 1});
    out.clear();
    CHECK(write_fixture(path, extra) && read_expert_profile(path, 2, 4, out) && out == expected);

    // Cross a read boundary. A short final block must not publish the first one.
    Bytes large(valid.begin(), valid.begin() + 16);
    set_shape(large, 33, 512);
    large.resize(16 + 33 * 512 * 8 - 1);
    CHECK(write_fixture(path, large) && reject(33, 512));
    large.push_back(0);
    std::vector<std::uint64_t> table(33 * 512, 0);
    CHECK(write_fixture(path, large) && read_expert_profile(path, 33, 512, out) && out == table);
    std::fill(large.end() - 8, large.end(), 255);
    table.back() = UINT64_MAX;
    CHECK(write_fixture(path, large) && read_expert_profile(path, 33, 512, out) && out == table);
    return 0;
}
} // namespace

int main() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("nc-eprof-" + std::to_string(stamp));
    CHECK(fs::create_directory(dir));
    const auto file = dir / "fixture.eprof";
    const int result = exercise(file.string());
    fs::remove(file);
    CHECK(fs::remove(dir));
    if (!result) std::puts("PASS NCEPROF1: exact counts, trailing bytes and transactional failures");
    return result;
}
