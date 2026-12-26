// Host only. Write controls from inside the handler so cancellation cannot
// pass just because the reader happened to run first.
#include "nc_nano_input.hpp"
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>

using strata::nemochonk::nano::serve_input;

namespace {
#define CHECK(ok) do { if (!(ok)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #ok); std::exit(1); } } while (0)

struct Pipe {
    int fd[2];
    Pipe() { CHECK(::pipe(fd) == 0); }
    ~Pipe() { ::close(fd[0]); if (fd[1] >= 0) ::close(fd[1]); }
    void finish() { CHECK(::close(fd[1]) == 0); fd[1] = -1; }
    void send(const std::string& bytes) {
        for (size_t pos = 0; pos < bytes.size();) {
            const auto n = ::write(fd[1], bytes.data() + pos, bytes.size() - pos);
            if (n < 0 && errno == EINTR) continue;
            CHECK(n > 0);
            pos += n;
        }
    }
};

void wait_cancel(const std::atomic<bool>& cancel) {
    while (!cancel.load()) std::this_thread::yield();
}

void check_stop_and_eof() {
    Pipe pipe;
    pipe.send("\n\r\nSTOP\nGEN active\r\n");
    const auto caller = std::this_thread::get_id();
    int calls = 0;
    serve_input(pipe.fd[0], [&](const std::string& line, const std::atomic<bool>& cancel) {
        CHECK(std::this_thread::get_id() == caller);
        switch (++calls) {
        case 1:
            CHECK(line == "GEN active" && !cancel);
            pipe.send("GEN queued\nGEN queued2\r\nSTOP\r\nGEN fresh\nSTOP extra\n");
            pipe.finish();
            wait_cancel(cancel);
            break;
        case 2: CHECK(line == "GEN queued" && cancel); break;
        case 3: CHECK(line == "GEN queued2" && cancel); break;
        case 4: CHECK(line == "GEN fresh" && !cancel); break;
        case 5: CHECK(line == "STOP extra" && !cancel); break;
        default: CHECK(false);
        }
    });
    CHECK(calls == 5);
}

void check_quit(const std::string& command) {
    Pipe pipe;
    pipe.send("GEN active\n");
    int calls = 0;
    serve_input(pipe.fd[0], [&](const std::string& line, const std::atomic<bool>& cancel) {
        CHECK(++calls == 1 && line == "GEN active" && !cancel);
        pipe.send("GEN pending\n" + command + "\r\nGEN ignored\n");
        wait_cancel(cancel);
    });
    CHECK(calls == 1);  // Writer is still open.
}

void check_queue(int count) {
    Pipe pipe;
    pipe.send("active\n");
    int calls = 0;
    bool overflow = false;
    try {
        serve_input(pipe.fd[0], [&](const std::string& line, const std::atomic<bool>& cancel) {
            if (++calls == 1) {
                CHECK(line == "active" && !cancel);
                for (int i = 0; i < count; ++i) pipe.send("pending\n");
                if (count == 16) { pipe.send("STOP\n"); pipe.finish(); }
                wait_cancel(cancel);  // Hold the consumer until STOP or overflow.
            } else {
                CHECK(line == "pending" && cancel);
            }
        });
    } catch (const std::overflow_error&) { overflow = true; }
    CHECK(overflow == (count > 16) && calls == (overflow ? 1 : 17));
}

void check_frame(const std::string& bytes, bool valid) {
    Pipe pipe;
    // The legal boundary may be larger than the kernel pipe capacity.
    std::thread writer([&] { pipe.send(bytes); pipe.finish(); });
    int calls = 0;
    bool failed = false;
    try {
        serve_input(pipe.fd[0], [&](const std::string& line, const std::atomic<bool>& cancel) {
            CHECK(++calls == 1 && !cancel && line + "\r\n" == bytes);
        });
    } catch (const std::runtime_error&) { failed = true; }
    writer.join();
    CHECK(failed == !valid && calls == int(valid));
}

void check_failures() {
    Pipe pipe;
    pipe.send("GEN active\npartial");
    struct HandlerError {};
    try {
        serve_input(pipe.fd[0], [](const auto&, const auto&) { throw HandlerError{}; });
        CHECK(false);  // Must join and rethrow without waiting for EOF.
    } catch (const HandlerError&) {}

    const int closed = pipe.fd[1];
    pipe.finish();
    for (int fd : {closed, -1}) {
        try {
            serve_input(fd, [](const auto&, const auto&) { CHECK(false); });
            CHECK(false);
        } catch (const std::system_error& e) { CHECK(e.code().value() == EBADF); }
    }
}
}  // namespace

int main() {
    check_stop_and_eof();
    check_quit("QUIT");
    check_quit("EXIT");
    check_queue(16);
    check_queue(17);
    const std::string limit(16 * 1024, 'x');
    check_frame(limit + "\r\n", true);
    check_frame(limit + "x\n", false);
    check_frame("GEN 1 1,2,3,4,5,6,7,8,9", false);
    check_frame(std::string("GEN 1") + '\0' + "hidden\n", false);
    check_failures();
}
