// CPU-only regression tests for the NEMOCHONK_FULL Nano HTTP keepalive port
// (d5ad4108e fork: early SSE headers + `: keepalive` during prefill).
//
// No GPU, model, or external network is involved. The keepalive helpers in
// nc_http_server.hpp (http_detail::send_sse_keepalive,
// http_detail::nc_http_keepalive_due, http_detail::prefill_keepalive_tick and
// http_detail::sock_peer_closed) are exercised directly on a local socketpair
// with synthetic timestamps, independent of NcEngine. The server's prefill
// calls pass prefill_progress straight to the engine forward_* APIs, which
// take it as their final progress_cb parameter (default {} = off).
//
// Build (from the checkout root; CUDA headers are pulled in transitively by
// nc_engine.hpp, but nothing is linked against CUDA and no GPU is used):
//   g++ -std=c++20 -DNEMOCHONK_FULL -I engine/src/nemochonk
//       -I engine/include -I /opt/cuda/include
//       engine/src/nemochonk/tests/test_full_http_keepalive.cpp
//       -o /tmp/test_full_http_keepalive
// Without -DNEMOCHONK_FULL the helpers are compiled out and this is a no-op.
#include "../nc_http_server.hpp"

#include <chrono>
#include <cstdio>
#include <string>

#ifndef _WIN32
#  include <poll.h>
#  include <sys/socket.h>
#  include <unistd.h>
#endif

using namespace strata::nemochonk;
using namespace strata::nemochonk::http_detail;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

#ifdef NEMOCHONK_FULL
#  ifndef _WIN32
namespace {

// Read whatever is already queued on fd (tick/send are synchronous, so a
// zero-timeout poll + recv is exact here). Returns "" when nothing is queued.
std::string drain(int fd) {
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    if (::poll(&pfd, 1, 0) <= 0) return {};
    std::string out;
    char buf[64];
    ssize_t n = ::recv(fd, buf, sizeof(buf), MSG_DONTWAIT);
    if (n > 0) out.append(buf, (size_t)n);
    return out;
}

bool no_data(int fd) {
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    return ::poll(&pfd, 1, 0) == 0;
}

}  // namespace
#  endif
#endif

int main() {
#ifdef NEMOCHONK_FULL
#  ifndef _WIN32
    const auto t0 = std::chrono::steady_clock::now();
    const std::string kLine = ": keepalive\n\n";

    // 5s cadence: not due before 5s, due at/after 5s.
    CHECK(!nc_http_keepalive_due(t0, t0));
    CHECK(!nc_http_keepalive_due(t0, t0 + std::chrono::milliseconds(4999)));
    CHECK(nc_http_keepalive_due(t0, t0 + std::chrono::seconds(5)));
    CHECK(nc_http_keepalive_due(t0, t0 + std::chrono::seconds(6)));

    // Early keepalive line: exactly the SSE comment the server's early
    // headers are followed by, reusable as the periodic line.
    {
        int sv[2];
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        CHECK(send_sse_keepalive(sv[0]));
        CHECK(drain(sv[1]) == kLine);
        ::close(sv[0]);
        ::close(sv[1]);
    }

    // Periodic tick, due: sends one keepalive line and re-arms the cadence.
    {
        int sv[2];
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        bool alive = true;
        auto last = t0;
        CHECK(prefill_keepalive_tick(sv[0], true, alive, last, t0 + std::chrono::seconds(6)));
        CHECK(alive && last == t0 + std::chrono::seconds(6));
        CHECK(drain(sv[1]) == kLine);
        ::close(sv[0]);
        ::close(sv[1]);
    }

    // Periodic tick, not due yet: sends nothing, cadence untouched.
    {
        int sv[2];
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        bool alive = true;
        auto last = t0;
        CHECK(prefill_keepalive_tick(sv[0], true, alive, last, t0 + std::chrono::seconds(1)));
        CHECK(alive && last == t0);
        CHECK(no_data(sv[1]));
        ::close(sv[0]);
        ::close(sv[1]);
    }

    // Tick on a non-stream request: peer-liveness only, never sends.
    {
        int sv[2];
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        bool alive = true;
        auto last = t0;
        CHECK(prefill_keepalive_tick(sv[0], false, alive, last, t0 + std::chrono::seconds(60)));
        CHECK(alive && last == t0);
        CHECK(no_data(sv[1]));
        ::close(sv[0]);
        ::close(sv[1]);
    }

    // Tick after the peer went away: aborts and clears client_alive, for
    // streams and non-streams alike (peer-closed is checked first).
    for (bool stream : {true, false}) {
        int sv[2];
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        ::close(sv[1]);
        bool alive = true;
        auto last = t0;
        CHECK(!prefill_keepalive_tick(sv[0], stream, alive, last, t0 + std::chrono::seconds(6)));
        CHECK(!alive);
        ::close(sv[0]);
    }

    // sock_peer_closed on a socketpair: open and peer-sent-byte read as alive,
    // a closed peer (with or without an unread byte) reads as closed.
    {
        int sv[2];
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        CHECK(!sock_peer_closed(sv[0]));
        CHECK(::send(sv[1], "x", 1, 0) == 1);
        CHECK(!sock_peer_closed(sv[0]));  // peek sees the byte, not EOF
        ::close(sv[1]);
        CHECK(sock_peer_closed(sv[0]));
        ::close(sv[0]);

        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        ::close(sv[1]);
        CHECK(sock_peer_closed(sv[0]));
        ::close(sv[0]);
    }
#  endif
#endif
    return 0;
}
