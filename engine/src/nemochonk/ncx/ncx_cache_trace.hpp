#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::nemochonk::trace {

// Call only after the restore stream has joined. Live checkpoint reuse
// also produces RESUME, but does not execute the parked-conversation path.
inline void park_restore(std::uint64_t req, int budget_mib, bool prefix, bool parked,
                         int reused, std::size_t bytes) {
    const char* profile = std::getenv("STRATA_NC_PROFILE");
    if (!profile || std::strcmp(profile, "dispatch-v1") != 0) return;

    const char* reason = budget_mib <= 0 ? "disabled" : !prefix ? "ineligible" :
                         parked ? "hit" : reused > 0 ? "live" : "miss";
    std::fprintf(stderr,
        "NC_TRACE {\"v\":1,\"req\":%llu,\"event\":\"cache\",\"phase\":\"pp\","
        "\"op\":\"ram_restore\",\"leaf\":\"ncx_park_restore\",\"requested\":%d,"
        "\"eligible\":%d,\"selected\":%d,\"executions\":%d,\"unit\":\"tokens\","
        "\"work\":%d,\"h2d_bytes\":%zu,\"reason\":\"%s\"}\n",
        static_cast<unsigned long long>(req), budget_mib > 0, prefix, parked, parked,
        parked ? reused : 0, parked ? bytes : 0, reason);
}

} // namespace strata::nemochonk::trace
