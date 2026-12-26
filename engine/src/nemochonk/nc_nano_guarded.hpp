// Host protocol for the opt-in diagnostic, not a serving protocol.
#pragma once

#include "nc_nano_request.hpp"
#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strata::nemochonk::nano {

// The caller has fenced the load and not yet installed a trace. As with
// scored requests, reset the sequence but retain placement and slot ages.
template<class Backend, class Clock>
void guarded_warmup(Backend& device, const std::vector<int>& prompt,
                    std::istream& commands, std::ostream& status, Clock now) {
    if (prompt.size() != 31) throw std::invalid_argument("expected 31 Nano warm-up IDs");
    const auto permit = [&](std::string_view notice, std::string_view expected) {
        if (!status.write(notice.data(),std::streamsize(notice.size())).flush())
            throw std::runtime_error("Nano status write failed");
        for (char c : expected)
            if (commands.get() != c)
                throw std::runtime_error("Nano permission missing");
    };
    permit("LOADED\n","START\n");
    const long long start = now();
    if (start <= 0) throw std::runtime_error("invalid warm-up start");
    for (int pass = 0; pass < 4; ++pass) {
        const auto result = run_short(device,prompt,0,
            [](int pos,int n,const auto& scores,int id) {
                return pos == 0 && n == 31 && scores.size() == vocabulary && id == -1;
            });
        if (result.processed != 31 || !result.tokens.empty() || result.eos)
            throw std::runtime_error("warm-up did not complete");
    }
    const long long finish = now();
    if (finish <= start) throw std::runtime_error("invalid warm-up end");
    permit("WARM " + std::to_string(start) + " " + std::to_string(finish) + " 4 31\n","GO\n");
}

} // namespace strata::nemochonk::nano
