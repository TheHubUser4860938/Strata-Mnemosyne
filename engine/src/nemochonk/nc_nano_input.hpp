// Linux text pipe for the opt-in Nano serve path.
#pragma once

#ifdef __linux__
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <mutex>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>

namespace strata::nemochonk::nano {

// Borrow fd as its sole reader. The handler borrows both arguments only
// for the call. Only a clean EOF drains the queue on shutdown.
template<class Handle>
void serve_input(int fd, Handle&& handle, int context = 2048) {
    if (context < 9 || context > 1048576) throw std::invalid_argument("invalid_context");
    constexpr size_t short_limit = 16 * 1024, queue_limit = 16;
    // Six digits and a separator per token, plus header space, excluding CRLF.
    const size_t line_limit = std::max(short_limit, 7 * size_t(context) + 2048);
    // Only waiting commands share this budget. The active command and the
    // line being assembled are each bounded separately by line_limit.
    const size_t queue_bytes = line_limit + (queue_limit - 1) * short_limit;

    struct Command {
        std::string line;
        bool stopped = false;
    };
    std::deque<Command> pending;
    size_t pending_bytes = 0;
    std::mutex mutex;
    std::condition_variable ready;
    std::atomic<bool> cancel{false}, done{false};
    std::exception_ptr input_error, handler_error;

    const auto receive = [&] {
        const auto io_error = [](int code) {
            return std::system_error(code, std::generic_category(), "Nano serve input");
        };
        if (fd < 0) throw io_error(EBADF);  // poll ignores negative descriptors.
        std::string line;
        bool cr = false;
        char bytes[4096];
        while (!done) {
            // Bound the join on handler failure even with an idle, open pipe.
            pollfd input{fd, POLLIN, 0};
            const int rc = ::poll(&input, 1, 50);
            if (!rc || (rc < 0 && errno == EINTR)) continue;
            if (rc < 0) throw io_error(errno);
            if (input.revents & POLLNVAL) throw io_error(EBADF);
            if (input.revents & POLLERR) throw io_error(EIO);
            // POLLHUP can accompany unread bytes. Only read() == 0 is EOF.
            const auto n = ::read(fd, bytes, sizeof(bytes));
            if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
            if (n < 0) throw io_error(errno);
            if (!n) {
                if (cr || !line.empty()) throw std::runtime_error("unterminated Nano command");
                return true;
            }
            for (ssize_t i = 0; i < n; ++i) {
                const char c = bytes[i];
                if (c == '\0' || (cr && c != '\n')) throw std::runtime_error("invalid Nano text frame");
                if (c == '\r') { cr = true; continue; }
                if (c != '\n') {
                    if (line.size() == line_limit) throw std::overflow_error("Nano command too long");
                    line.push_back(c);
                    continue;
                }
                cr = false;
                if (line.empty()) continue;
                if (line == "QUIT" || line == "EXIT") return false;
                std::lock_guard lock(mutex);
                if (line == "STOP") {
                    // The same lock transfers a queued stop to the active
                    // flag, so a racing STOP cannot be overwritten or leak.
                    cancel = true;
                    for (auto& cmd : pending) cmd.stopped = true;
                } else {
                    if (pending.size() == queue_limit || line.size() > queue_bytes - pending_bytes)
                        throw std::overflow_error("Nano command queue full");
                    pending.push_back({std::move(line)});
                    pending_bytes += pending.back().line.size();
                    ready.notify_one();
                }
                line.clear();
            }
        }
        return false;
    };

    std::thread reader([&] {
        bool drain = false;
        try { drain = receive(); }
        catch (...) { input_error = std::current_exception(); }
        std::lock_guard lock(mutex);
        if (!drain) {
            cancel = true;
            pending.clear();
            pending_bytes = 0;
        }
        done = true;
        ready.notify_one();
    });
    try {
        for (;;) {
            std::unique_lock lock(mutex);
            ready.wait(lock, [&] { return done || !pending.empty(); });
            if (pending.empty()) break;
            const auto cmd = std::move(pending.front());
            pending.pop_front();
            pending_bytes -= cmd.line.size();
            cancel = cmd.stopped;
            lock.unlock();
            handle(cmd.line, std::as_const(cancel));
        }
    } catch (...) {
        handler_error = std::current_exception();
        done = true;
    }
    reader.join();
    // A reader failure can itself cause the handler to throw on cancellation.
    if (input_error) std::rethrow_exception(input_error);
    if (handler_error) std::rethrow_exception(handler_error);
}

}  // namespace strata::nemochonk::nano
#endif
