#pragma once

#include "nc_nano_cold.hpp"
#include <type_traits>

namespace strata::nemochonk::nano {

// Borrow an idle, exclusive CpuMxfp4Pool for one DevicePool::submit_cold.
// issue() runs once on the caller after Split preparation, even if all
// routes are cold (clear the resident sum and visit the empty partition).
// It may throw, but must not reuse the CPU pool or invalidate its storage.
// Rejected preparation issues nothing. A nonfinite CPU result can still
// reject the submission *after* issue; only merge a returned partial.
template<class Pool, class Cpu, class Issue>
[[nodiscard]] std::optional<CpuPartial> submit_cold_overlap(
        const Pool& pool,Cpu& cpu,const ExpertWork& work,
        const std::vector<uint16_t>& input,Issue&& issue) {
    static_assert(std::is_void_v<decltype(issue())>, "report resident failures by exception");
    struct Overlap {
        Cpu& team;
        Issue& resident;

        int num_threads() const { return team.num_threads(); }
        auto reduction() const { return team.reduction(); }
        void run_groups(const CpuExpertGroup* groups,int count,const float* in,float* out,
                        int rows,int width,int inner,float clamp) {
            // No signal: the job borrows run_cold's descriptors, slabs and
            // buffers. Drain here, before its finiteness check or unwind.
            // Arm before publication; waiting on the idle pool is harmless.
            struct Wait {
                Cpu& worker;
                ~Wait() noexcept { worker.wait_groups_async(); }
            } wait{team};
            team.start_groups_async(groups,count,in,out,rows,width,inner,clamp);
            resident();
        }
    } overlap{cpu,issue};

    auto part = pool.submit_cold(overlap,work,input);
    if (part && !part->groups) issue(); // all hot: run_cold skipped run_groups
    return part;
}

} // namespace strata::nemochonk::nano
