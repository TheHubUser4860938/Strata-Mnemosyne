// Host only. Write controls from inside the handler so cancellation cannot
// pass just because the reader happened to run first.
#include "nc_nano_input.hpp"
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

using strata::nemochonk::nano::serve_input;

namespace {
#define CHECK(ok) do { if (!(ok)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #ok); std::exit(1); } } while (0)

struct Pipe {
    int fd[2];
    std::thread writer;
    Pipe() { CHECK(::pipe(fd) == 0); }
    ~Pipe() {
        if (writer.joinable()) {
            // On early rejection serve_input has joined its reader, but a
            // split write can still be blocked on our borrowed pipe.
            char discard[4096];
            ssize_t n;
            do {
                n = ::read(fd[0], discard, sizeof(discard));
            } while (n > 0 || (n < 0 && errno == EINTR));
            CHECK(n == 0);
            writer.join();
        }
        ::close(fd[0]);
        if (fd[1] >= 0) ::close(fd[1]);
    }
    void finish() { CHECK(::close(fd[1]) == 0); fd[1] = -1; }
    void send(std::string_view bytes) {
        for (size_t pos = 0; pos < bytes.size();) {
            const auto n = ::write(fd[1], bytes.data() + pos, bytes.size() - pos);
            if (n < 0 && errno == EINTR) continue;
            CHECK(n > 0);
            pos += n;
        }
    }
    void send_split(std::string bytes) {
        writer = std::thread([this, bytes = std::move(bytes)] {
            constexpr size_t chunk = 4093;  // Deliberately off the reader's block size.
            for (size_t pos = 0; pos < bytes.size(); pos += chunk)
                send(std::string_view(bytes).substr(pos, chunk));
            finish();
        });
    }
};

void wait_cancel(const std::atomic<bool>& cancel) {
    while (!cancel.load()) std::this_thread::yield();
}

void check_stop_and_eof() {
    constexpr int context = 32768;
    const auto queued = "GEN " + std::string(7 * context, 'q');
    const auto fresh = "GEN " + std::string(7 * context, 'f');
    Pipe pipe;
    pipe.send("\n\r\nSTOP\nGEN active\r\n");
    const auto caller = std::this_thread::get_id();
    int calls = 0;
    serve_input(pipe.fd[0], [&](const std::string& line, const std::atomic<bool>& cancel) {
        CHECK(std::this_thread::get_id() == caller);
        switch (++calls) {
        case 1:
            CHECK(line == "GEN active" && !cancel);
            pipe.send_split(queued + "\nGEN queued2\r\nSTOP\r\n" + fresh + "\nSTOP extra\n");
            wait_cancel(cancel);
            break;
        case 2: CHECK(line == queued && cancel); break;
        case 3: CHECK(line == "GEN queued2" && cancel); break;
        case 4: CHECK(line == fresh && !cancel); break;
        case 5: CHECK(line == "STOP extra" && !cancel); break;
        default: CHECK(false);
        }
    }, context);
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

void check_queue(const std::vector<std::string>& pending, bool expect_overflow, int context = 2048) {
    Pipe pipe;
    pipe.send("active\n");
    size_t calls = 0;
    bool overflow = false;
    try {
        serve_input(pipe.fd[0], [&](const std::string& line, const std::atomic<bool>& cancel) {
            if (++calls == 1) {
                CHECK(line == "active" && !cancel);
                std::string batch;
                for (const auto& cmd : pending) batch.append(cmd).push_back('\n');
                batch += "STOP\n";
                pipe.send_split(std::move(batch));
                wait_cancel(cancel);  // Hold the consumer until STOP or overflow.
            } else {
                CHECK(cancel && calls <= pending.size() + 1 && line == pending[calls - 2]);
            }
        }, context);
    } catch (const std::overflow_error&) { overflow = true; }
    CHECK(overflow == expect_overflow && calls == (overflow ? 1 : pending.size() + 1));
}

enum class Frame { Ok, Invalid, TooLong, BadContext };

void check_frame(const std::string& bytes, Frame expected, std::optional<int> context = {}) {
    Pipe pipe;
    pipe.send_split(bytes);
    int calls = 0;
    const auto handle = [&](const std::string& line, const std::atomic<bool>& cancel) {
        const std::string_view sent(bytes);
        CHECK(++calls == 1 && !cancel && sent.substr(0, line.size()) == line &&
              sent.substr(line.size()) == "\r\n");
    };
    Frame result = Frame::Ok;
    try {
        if (context) serve_input(pipe.fd[0], handle, *context);
        else serve_input(pipe.fd[0], handle);
    } catch (const std::invalid_argument&) { result = Frame::BadContext; }
      catch (const std::overflow_error&) { result = Frame::TooLong; }
      catch (const std::runtime_error&) { result = Frame::Invalid; }
    CHECK(result == expected && calls == int(expected == Frame::Ok));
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
    check_queue(std::vector<std::string>(16, "pending"), false);
    check_queue(std::vector<std::string>(17, "pending"), true);
    const std::string limit(16 * 1024, 'x');
    check_frame(limit + "\r\n", Frame::Ok);
    check_frame(limit + "x\n", Frame::TooLong);
    check_frame(limit + "\r\n", Frame::Ok, 9);
    // Reject while the writer still has much more than a pipeful to send.
    check_frame(std::string(512 * 1024, 'x') + "\r\n", Frame::TooLong, 9);
    check_frame("GEN 1 1,2,3,4,5,6,7,8,9", Frame::Invalid);
    check_frame(std::string("GEN 1") + '\0' + "hidden\n", Frame::Invalid);
    for (int bad : {INT_MIN, 0, 8, 1048577, INT_MAX})
        check_frame("active\r\n", Frame::BadContext, bad);
    for (int context : {2049, 1048576}) {
        const std::string full(7 * context + 2048, 'z');
        check_frame(full + "\r\n", Frame::Ok, context);
        check_frame(full + "z\r\n", Frame::TooLong, context);
    }

    // Fill both budgets exactly, then exceed just the byte budget by one
    // with two individually legal commands while the consumer is active.
    constexpr int context = 65536;
    std::vector<std::string> batch(16, limit);
    batch.front() = std::string(7 * context + 2048, 'l');
    check_queue(batch, false, context);
    check_queue({batch.front(), std::string(15 * limit.size() + 1, 's')}, true, context);
    check_failures();
}
