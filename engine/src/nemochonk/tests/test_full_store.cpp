// Host test for nc_full::SnapshotStore (../nc_snapshot_store.hpp). Linux-only.
// Build: g++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra this_file -o test && ./test
#include "../nc_snapshot_store.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include <sys/stat.h>

namespace fs = std::filesystem;
int fails = 0;
#define CHECK(c) do { if (!(c)) { ++fails; std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #c); } } while (0)
#define CHECK_FAIL(expr) do { e.clear(); bool ok_ = (expr); CHECK(!ok_ && !e.empty()); } while (0)

bool write_raw(const fs::path& p, const std::vector<std::uint8_t>& d) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    if (!d.empty()) out.write(reinterpret_cast<const char*>(d.data()), (std::streamsize)d.size());
    out.flush(); return out.good();
}
std::vector<std::uint8_t> read_raw(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
bool lexists(const fs::path& p) {
    std::error_code ec; auto st = fs::symlink_status(p, ec);
    return !ec && st.type() != fs::file_type::not_found;
}
fs::path sub(const fs::path& r, const std::string& n, unsigned m = 0700) {
    fs::path p = r / n; fs::create_directories(p); ::chmod(p.c_str(), (mode_t)m); return p;
}
std::vector<std::uint8_t> fill(std::size_t n, std::uint8_t b) { return std::vector<std::uint8_t>(n, b); }

int main() {
    fs::path base = "/tmp/opencode";
    if (!fs::is_directory(base)) { const char* t = std::getenv("TMPDIR"); base = (t && *t) ? t : fs::temp_directory_path(); }
    std::string tmpl = (base / "nc_full_store_XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end()); buf.push_back('\0');
    char* made = ::mkdtemp(buf.data()); CHECK(made != nullptr);
    if (!made) return 2;
    fs::path root = made; ::chmod(root.c_str(), 0700);
    std::string e; std::vector<std::uint8_t> out; const std::vector<std::uint8_t> one{1};

    { nc_full::SnapshotStore s; CHECK_FAIL(s.save("x", one, e)); CHECK_FAIL(s.can_save("x", one.size(), e)); CHECK_FAIL(s.load("x", out, e)); CHECK_FAIL(s.erase("x", e)); }
    auto reg = root / "file"; CHECK(write_raw(reg, {1}));
    { nc_full::SnapshotStore s; CHECK_FAIL(s.open(reg.string(), 1024, e)); }
    auto pub = sub(root, "pub", 0755);
    { nc_full::SnapshotStore s; CHECK_FAIL(s.open(pub.string(), 1024, e)); }
    auto real = sub(root, "real"); auto linkdir = root / "linkdir";
    fs::create_symlink(real, linkdir); CHECK(fs::is_symlink(linkdir));
    { nc_full::SnapshotStore s; CHECK_FAIL(s.open(linkdir.string(), 1024, e)); }
    { nc_full::SnapshotStore s; CHECK_FAIL(s.open((root / "nope").string(), 1024, e)); CHECK(!lexists(root / "nope")); }

    auto d1 = sub(root, "basic");
    { nc_full::SnapshotStore s; CHECK(s.open(d1.string(), 1u << 20, e));
      const std::vector<std::string> bad{"", std::string(65, 'a'), "..", "../x", "a/b", "a\\b", "a.bin", "a b", std::string("a\0b", 3)};
      for (const auto& n : bad) { CHECK_FAIL(s.save(n, one, e)); CHECK_FAIL(s.can_save(n, one.size(), e)); CHECK_FAIL(s.load(n, out, e)); CHECK_FAIL(s.erase(n, e)); }
      CHECK(fs::is_empty(d1)); CHECK(!lexists(root / "x.bin"));
      std::vector<std::uint8_t> bin(1024);
      for (std::size_t i = 0; i < bin.size(); ++i) bin[i] = (std::uint8_t)i;
      CHECK(s.can_save("a", bin.size(), e)); CHECK(!lexists(d1 / "a.bin"));
      CHECK(s.save("a", bin, e)); CHECK(read_raw(d1 / "a.bin") == bin);
      CHECK(s.load("a", out, e) && out == bin);
      CHECK(s.save(std::string(64, 'Z'), {0}, e));
      CHECK(s.load(std::string(64, 'Z'), out, e) && out == std::vector<std::uint8_t>{0});
    }

    auto d2 = sub(root, "quota");
    { nc_full::SnapshotStore s; CHECK(s.open(d2.string(), 10, e));
      CHECK(s.can_save("slot", 10, e)); CHECK(!lexists(d2 / "slot.bin"));
      CHECK_FAIL(s.can_save("slot", 11, e)); CHECK(!lexists(d2 / "slot.bin"));
      CHECK(s.save("slot", fill(10, 'B'), e));
      CHECK(s.can_save("slot", 10, e));
      CHECK_FAIL(s.can_save("slot", 11, e));
      CHECK_FAIL(s.can_save("other", 1, e)); CHECK(!lexists(d2 / "other.bin"));
      CHECK(s.load("slot", out, e) && out == fill(10, 'B'));
      CHECK_FAIL(s.save("slot", fill(11, 'E'), e));
      CHECK(s.load("slot", out, e) && out == fill(10, 'B'));
      CHECK_FAIL(s.save("other", fill(1, 'x'), e)); CHECK(!lexists(d2 / "other.bin")); CHECK_FAIL(s.load("other", out, e));
    }

    auto d3 = sub(root, "preexisting");
    CHECK(write_raw(d3 / "external.bin", fill(5, 'X'))); CHECK(write_raw(d3 / "notes.txt", fill(100, 'n')));
    { nc_full::SnapshotStore s; CHECK(s.open(d3.string(), 10, e));
      CHECK_FAIL(s.save("x", fill(6, 'x'), e)); CHECK(!lexists(d3 / "x.bin"));
      CHECK(s.save("x", fill(5, 'x'), e)); CHECK_FAIL(s.save("y", fill(1, 'y'), e));
      CHECK(s.save("external", fill(5, 'Y'), e));
      CHECK(s.load("external", out, e) && out == fill(5, 'Y'));
    }

    auto d4 = sub(root, "reopen");
    { nc_full::SnapshotStore s; CHECK(s.open(d4.string(), 12, e));
      CHECK(s.save("a", fill(6, 'A'), e)); CHECK(s.save("b", fill(6, 'B'), e)); }
    { nc_full::SnapshotStore s; CHECK(s.open(d4.string(), 12, e));
      CHECK(s.load("a", out, e) && out == fill(6, 'A')); CHECK(s.load("b", out, e) && out == fill(6, 'B'));
      CHECK(s.erase("a", e)); CHECK_FAIL(s.load("a", out, e)); CHECK_FAIL(s.erase("a", e));
      CHECK(s.save("c", fill(6, 'C'), e)); CHECK(s.load("c", out, e) && out == fill(6, 'C'));
    }

    auto scen = sub(root, "sym"); auto d5 = sub(scen, "store");
    const std::vector<std::uint8_t> victim_data{'v', 'i', 'c', 't', 'i', 'm'}; auto victim = scen / "victim.bin";
    CHECK(write_raw(victim, victim_data));
    fs::create_symlink(victim, d5 / "link.bin"); CHECK(fs::is_symlink(d5 / "link.bin"));
    auto broken = scen / "nope.bin"; fs::create_symlink(broken, d5 / "broken.bin");
    { nc_full::SnapshotStore s; CHECK(s.open(d5.string(), 1u << 20, e));
      CHECK_FAIL(s.load("link", out, e)); CHECK_FAIL(s.can_save("link", 3, e)); CHECK_FAIL(s.save("link", fill(3, 'Z'), e)); CHECK_FAIL(s.erase("link", e));
      CHECK(read_raw(victim) == victim_data); CHECK(fs::is_symlink(d5 / "link.bin"));
      CHECK_FAIL(s.can_save("broken", 3, e)); CHECK_FAIL(s.save("broken", fill(3, 'Z'), e)); CHECK(!lexists(broken));
      CHECK_FAIL(s.load("../victim", out, e)); CHECK_FAIL(s.erase("../victim", e));
      CHECK(read_raw(victim) == victim_data);
      CHECK(s.can_save("ok", 1, e)); CHECK(!lexists(d5 / "ok.bin"));
      CHECK(s.save("ok", {7}, e)); CHECK(s.load("ok", out, e) && out == std::vector<std::uint8_t>{7});
    }

    auto d6 = sub(root, "stale");
    { nc_full::SnapshotStore s; CHECK(s.open(d6.string(), 10, e));
      CHECK(s.save("a", fill(4, 'A'), e));
      CHECK(s.can_save("a", 10, e));
      CHECK(s.save("b", fill(4, 'B'), e));
      CHECK_FAIL(s.can_save("a", 10, e));
      CHECK_FAIL(s.save("a", fill(10, 'Z'), e));
      CHECK(s.load("a", out, e) && out == fill(4, 'A'));
      CHECK(s.load("b", out, e) && out == fill(4, 'B'));
    }

    std::error_code ec; fs::remove_all(root, ec);
    if (fails) { std::fprintf(stderr, "FAILED: %d checks\n", fails); return 1; }
    std::printf("PASS: SnapshotStore checks passed\n"); return 0;
}
