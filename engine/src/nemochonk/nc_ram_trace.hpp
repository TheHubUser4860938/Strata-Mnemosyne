#pragma once

#include "nc_ram_cache.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::nemochonk::ram_cache {

enum class Legacy { none, ram, spill };

// One text request. A ring hit means the loader finished (including stream
// joins), not that reuse_prefix will consume the entire restored snapshot.
class RestoreTrace {
public:
    RestoreTrace() {
        const char* profile = std::getenv("STRATA_NC_PROFILE");
        enabled_ = profile && std::strcmp(profile, "dispatch-v1") == 0;
    }

    template<class Load>
    size_t restore(Ring& ring, const std::vector<int>& ids, Load&& load) {
        searched_ = true;
        tokens_ = ring.restore(ids, [&](const Snapshot& snapshot) {
            if (!enabled_) return load(snapshot, nullptr);
            ++attempts_;
            // Count successful copy submissions, not snapshot storage or
            // measured bus traffic. Keep partial work on rejected loads.
            size_t submitted = 0;
            if (!load(snapshot, &submitted)) {
                rejected_bytes_ += submitted;
                ++rejected_;
                return false;
            }
            bytes_ = submitted;
            return true;
        });
        return tokens_;
    }

    void report(uint64_t req, Policy policy, Legacy legacy) const {
        if (!enabled_) return;
        const char* reason = !policy.requested ? "disabled" : !policy.eligible ? "ineligible" :
                             !searched_ ? "live" : tokens_ ? "hit" : attempts_ ? "rejected" : "miss";
        const char* source = legacy == Legacy::ram ? "ram" : legacy == Legacy::spill ? "spill" : "none";
        std::fprintf(stderr,
            "NC_TRACE {\"v\":1,\"req\":%llu,\"event\":\"cache\",\"phase\":\"pp\","
            "\"op\":\"ram_restore\",\"leaf\":\"native_g14\",\"requested\":%d,\"eligible\":%d,"
            "\"selected\":%d,\"executions\":%d,\"unit\":\"tokens\",\"work\":%zu,"
            "\"h2d_bytes\":%zu,\"rejected_h2d_bytes\":%zu,\"attempts\":%zu,\"rejected\":%zu,"
            "\"legacy\":\"%s\",\"reason\":\"%s\"}\n",
            static_cast<unsigned long long>(req), policy.requested, policy.eligible,
            attempts_ != 0, tokens_ != 0, tokens_, bytes_, rejected_bytes_, attempts_, rejected_, source, reason);
    }

private:
    bool enabled_, searched_ = false;
    size_t tokens_ = 0, attempts_ = 0, rejected_ = 0;
    size_t bytes_ = 0, rejected_bytes_ = 0;
};

}  // namespace strata::nemochonk::ram_cache
