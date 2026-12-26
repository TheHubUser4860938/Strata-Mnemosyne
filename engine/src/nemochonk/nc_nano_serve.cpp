// Opt-in text service in the ordinary executable. No legacy engine owns
// the model, stream or request state on this path.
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
                     "--ctx 9..2048 and one of --vram-gib or --vram-reserve-gb (greedy text only)\n";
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
    const ForwardShape shape{89, args->context, split ? Recurrence::Serial : Recurrence::Scan,
                             Scope::Logits, true};
    const FullLimits limits{{split ? RoutePolicy::Split : RoutePolicy::Paged, 0, 0, 0},
                            size_t(20) << 30, 0, args->cap, args->reserve};
    CudaTarget device(std::move(plan), split ? LatentNorm::Learned : LatentNorm::Unit,
                      shape, limits, split ? MqaMath::Fast : MqaMath::Standard);
    prefill::check(cudaDeviceSynchronize());
    const auto [resident, scratch] = device.pool_counts();
    std::signal(SIGPIPE, SIG_IGN);
    std::cout.exceptions(std::ios::failbit | std::ios::badbit);
    std::cout << "INFO engine=strata-nano-shared-0 arch=nemochonk backend=cuda gpus=1 blocks=44"
              << " vocab=" << vocabulary << " chunk=31 vram_experts=" << resident << '/' << 28 * experts
              << " expert_slots=" << resident << " experts=" << 28 * experts << " scratch_slots=" << scratch
              << " arena_bytes=" << device.resident_bytes() << " placement=" << (split ? "split" : "paged")
              << " mtp=0 images=0 prefix_cache=0 conversation_cache_mib=0\n"
              << "READY " << shape.context << " stop\n" << std::flush;
    serve_input(STDIN_FILENO, [&](const std::string& line, const std::atomic<bool>& stop) {
        serve_greedy(device, line, stop, std::cout);
    });
    device.close();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Nano shared: " << e.what() << '\n';
    return 1;
}

}  // namespace strata::nemochonk::nano
