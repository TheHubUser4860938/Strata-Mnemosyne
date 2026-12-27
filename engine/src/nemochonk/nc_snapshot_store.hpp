#pragma once

// Private Linux storage for explicit text-pipe SAVE/RESTORE. The directory
// is operator supplied; requests can name slots, never filesystem paths.
#include <cerrno>
#include <cstdint>
#include <dirent.h>
#include <fcntl.h>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace nc_full {
class SnapshotStore {
    int dir = -1;
    size_t budget = 0;

    static bool fail(std::string& err, const char* message) {
        err = message;
        return false;
    }
    static bool regular(const struct stat& st) {
        return S_ISREG(st.st_mode) && st.st_uid == geteuid() && st.st_nlink == 1;
    }
    bool name(const std::string& slot, std::string& file, bool create, std::string& err) const {
        if (dir < 0) return fail(err, "snapshot store disabled");
        if (slot.empty() || slot.size() > 64 ||
            slot.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos)
            return fail(err, "invalid snapshot name");
        file = slot + ".bin";
        struct stat st{};
        if (::fstatat(dir, file.c_str(), &st, AT_SYMLINK_NOFOLLOW))
            return (create && errno == ENOENT) || fail(err, "snapshot not found");
        return regular(st) || fail(err, "unsafe snapshot slot");
    }
    bool fits(const std::string& file, size_t bytes) const {
        if (bytes > budget) return false;
        size_t left = budget - bytes;
        // Fresh open file description: dup would share readdir's offset.
        int fd = ::openat(dir, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (fd < 0) return false;
        DIR* stream = ::fdopendir(fd);
        if (!stream) { ::close(fd); return false; }
        bool ok = true;
        while (true) {
            errno = 0;
            auto* entry = ::readdir(stream);
            if (!entry) { ok = errno == 0; break; }
            std::string n(entry->d_name);
            if (n == file || n.size() < 4 || n.compare(n.size() - 4, 4, ".bin") != 0) continue;
            struct stat st{};
            if (::fstatat(dir, n.c_str(), &st, AT_SYMLINK_NOFOLLOW)) { ok = false; break; }
            if (!S_ISREG(st.st_mode)) continue;
            if (size_t(st.st_size) > left) { ok = false; break; }
            left -= size_t(st.st_size);
        }
        ::closedir(stream);
        return ok;
    }
    bool admission(const std::string& slot, size_t bytes, std::string& file, std::string& err) const {
        if (!name(slot, file, true, err)) return false;
        if (!fits(file, bytes)) return fail(err, "snapshot quota exceeded or unreadable");
        return true;
    }
public:
    SnapshotStore() = default;
    SnapshotStore(const SnapshotStore&) = delete;
    SnapshotStore& operator=(const SnapshotStore&) = delete;
    ~SnapshotStore() { if (dir >= 0) ::close(dir); }

    bool open(std::string path, size_t limit, std::string& err) {
        while (path.size() > 1 && path.back() == '/') path.pop_back();
        if (dir >= 0 || !limit || path.find('\0') != std::string::npos)
            return fail(err, "invalid snapshot configuration");
        int fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
        struct stat st{};
        if (fd < 0 || ::fstat(fd, &st) || st.st_uid != geteuid() || (st.st_mode & 0777) != 0700 ||
            ::flock(fd, LOCK_EX | LOCK_NB)) {
            if (fd >= 0) ::close(fd);
            return fail(err, "need an unused, existing, private 0700 snapshot directory");
        }
        dir = fd;
        budget = limit;
        return true;
    }
    bool can_save(const std::string& slot, size_t encoded_bytes, std::string& err) const {
        std::string file;
        return admission(slot, encoded_bytes, file, err);
    }
    bool save(const std::string& slot, const std::vector<uint8_t>& data, std::string& err) {
        std::string file;
        if (!admission(slot, data.size(), file, err)) return false;
        const std::string tmp = ".pending-" + std::to_string(::getpid());
        int fd = ::openat(dir, tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd < 0) return fail(err, "cannot create temporary snapshot");
        size_t off = 0;
        while (off < data.size()) {
            ssize_t n = ::write(fd, data.data() + off, data.size() - off);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            off += size_t(n);
        }
        bool ok = off == data.size() && ::fsync(fd) == 0;
        if (::close(fd) || !ok || ::renameat(dir, tmp.c_str(), dir, file.c_str())) {
            ::unlinkat(dir, tmp.c_str(), 0);
            return fail(err, "snapshot write failed");
        }
        return ::fsync(dir) == 0 || fail(err, "snapshot replaced but directory sync failed");
    }
    bool load(const std::string& slot, std::vector<uint8_t>& out, std::string& err) {
        std::string file;
        if (!name(slot, file, false, err)) return false;
        int fd = ::openat(dir, file.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        struct stat st{};
        if (fd < 0 || ::fstat(fd, &st) || !regular(st) || size_t(st.st_size) > budget) {
            if (fd >= 0) ::close(fd);
            return fail(err, "cannot read snapshot within budget");
        }
        try { out.resize(size_t(st.st_size)); }
        catch (...) { ::close(fd); return fail(err, "snapshot allocation failed"); }
        size_t off = 0;
        while (off < out.size()) {
            ssize_t n = ::read(fd, out.data() + off, out.size() - off);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            off += size_t(n);
        }
        ::close(fd);
        return off == out.size() || fail(err, "short snapshot read");
    }
    bool erase(const std::string& slot, std::string& err) {
        std::string file;
        if (!name(slot, file, false, err)) return false;
        return (::unlinkat(dir, file.c_str(), 0) == 0 && ::fsync(dir) == 0) ||
               fail(err, "cannot erase or sync snapshot");
    }
};
} // namespace nc_full
