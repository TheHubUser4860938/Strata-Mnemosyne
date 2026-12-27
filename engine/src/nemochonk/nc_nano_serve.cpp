// Opt-in text service in the ordinary executable. No legacy engine owns
// the model, stream or request state on this path.
#include "nc_expert_profile.hpp"
#include "nc_load_plan.hpp"
#include "nc_nano_args.hpp"
#include "nc_nano_device.hpp"
#include "nc_nano_input.hpp"
#include "nc_nano_request.hpp"
#include <csignal>
#include <iostream>

namespace strata::nemochonk::nano {

int serve_shared(int argc, char** argv) try {
    const auto args = parse_serve_args(argc, argv);
    if (!args) {
        std::cerr << "Nano shared: invalid arguments; require --serve --nano-shared --model PATH "
                     "--ctx 9..1048576 and one of --vram-gib or --vram-reserve-gb (greedy text only)\n";
        return 2;
    }
    std::string error;
    auto plan = load_model_plan(args->model, error);
    if (!plan) throw std::runtime_error("model: " + error);
    const auto embedding = bind_embeddings(*plan, error);
    if (!embedding) throw std::runtime_error("model: " + error);

    // Select the numerical contract from the validated operands. CudaTarget
    // checks the rest of the trunk, head, norms and experts against it.
    const bool split = embedding->codec == WeightCodec::BF16;
    if (!split && embedding->codec != WeightCodec::S8_K)
        throw std::runtime_error("model: unsupported Nano trunk");
    if (!split && args->cpu_threads)
        throw std::runtime_error("--cpu-threads requires split placement");
    const ForwardShape shape{89, args->context, split ? Recurrence::Serial : Recurrence::Scan,
                             Scope::Logits, true};
    FullLimits limits{{split ? RoutePolicy::Split : RoutePolicy::Paged, 0, 0, 0},
                      size_t(20) << 30, args->cpu_threads > 1 ? args->cpu_threads : 0,
                      args->cap, args->reserve, args->ram};
    limits.mapped_upload = args->mapped_upload;
    limits.ordered_batches = args->ordered_batches;
    limits.overlap = args->overlap;
    limits.q8_kv = args->q8_kv;
    limits.kv_resident = args->kv_resident;
    limits.ordered_index = args->ordered_index;
    if (!args->expert_profile.empty()) {
        if (!split) throw std::runtime_error("--expert-profile requires split placement");
        if (!read_expert_profile(args->expert_profile, 28, experts, limits.seed))
            throw std::runtime_error("cannot read Nano expert profile");
    }
    CudaTarget device(std::move(plan), split ? LatentNorm::Learned : LatentNorm::Unit,
                      shape, std::move(limits), split ? MqaMath::Fast : MqaMath::Standard);
    prefill::check(cudaDeviceSynchronize());
    if (!args->expert_profile.empty())
        std::cerr << "[nano] read-only expert profile: " << device.pool_counts().first
                  << " resident, " << device.promoted_by_seed() << " new IDs\n";
    if (device.cpu_workers())
        std::cerr << "[nano] CPU expert pool: " << device.cpu_workers()
                  << " workers, available ISA " << active_mxfp4_cpu_isa() << '\n';
    if (args->ram)
        std::cerr << "[nano] fixed CPU experts: " << device.cold_bytes()
                  << " payload bytes, limit " << args->ram << '\n';
    std::signal(SIGPIPE, SIG_IGN);
    std::cout.exceptions(std::ios::failbit | std::ios::badbit);
    serve_ready(device, split, device.pool_counts(), device.resident_bytes(), std::cout);
    serve_input(STDIN_FILENO, [&](const std::string& line, const std::atomic<bool>& stop) {
        serve_greedy(device, line, stop, std::cout);
    }, args->context);
    device.close();
    if (args->kv_resident) {
        const auto p = device.kv_pages();
        std::cerr << "[nano] mapped KV: prefix=" << args->kv_resident << " peak_rows=" << p.rows
                  << " device=" << p.device << " index=" << p.index << " host=" << p.host
                  << " planned_device=" << p.reserved_growth << " trims=" << p.trims
                  << " released\n";
    }
    const auto kv = device.kv_counts();
    std::cerr << "[nano] " << nc_kv_type_name(device.kv_type()) << " KV layer rows: "
              << kv.appended << " appended, " << kv.prefill << " prefill, " << kv.decode << " decode\n";
    if (args->context > indexing::top) {
        const auto c = device.index_counts();
        std::cerr << "[nano] indexed layer rows: " << c.prefill_rows << " prefill, " << c.decode_rows
                  << " decode, " << c.tiles << " tiles, " << c.parallel << " parallel selections\n";
        std::cerr << "[nano] native ordered selections: " << c.native_ordered << '\n';
    }
    if (args->overlap) {
        const auto c = device.split_counts();
        std::cerr << "[nano] async CPU: " << c.published << " submissions, " << c.mixed
                  << " mixed, " << c.cold_tasks << " cold tasks\n";
    }
    if (args->ordered_batches) {
        const auto c = device.split_counts();
        std::cerr << "[nano] resident batches: " << c.launches << " launches, " << c.groups
                  << " groups, " << c.tasks << " tasks, " << c.singles << " single-row hits\n";
    }
    if (args->mapped_upload) {
        const auto [direct, staged] = device.uploads();
        std::cerr << "[nano] expert uploads: " << direct << " mapped, " << staged << " staged\n";
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Nano shared: " << e.what() << '\n';
    return 1;
}

}  // namespace strata::nemochonk::nano
