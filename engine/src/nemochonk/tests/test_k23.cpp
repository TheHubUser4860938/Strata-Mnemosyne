#include "../nc_k23.hpp"

using namespace strata::nemochonk::k23;

// The score buffer is 64 x max_context floats, not 64 x current_stride.
constexpr size_t cap = 64u * 1048576;
constexpr auto ok = [](int end, int rows, size_t scores = cap, size_t scratch = 4333696) {
    return fits(end, rows, 2048, scores, scratch);
};
static_assert(!ok(524288, 128, cap, cap));
static_assert(ok(524289, 96, cap, 3348960));
static_assert(!ok(524289, 128, cap, cap));
static_assert(ok(699050, 96, cap, cap));
static_assert(!ok(699051, 96, cap, cap));
static_assert(ok(891257, 64));
static_assert(ok(1048576, 64));
static_assert(!ok(1048576, 64, cap - 1));
static_assert(!ok(1048576, 64, cap, 4333695));
static_assert(!ok(1048577, 32));
static_assert(ok(524320, 32));
static_assert(!ok(524320, 31));
static_assert(!ok(524320, 257, cap * 4, cap));
static_assert(!fits(1048576, 64, 1024, cap, cap));

int main() {
    alignas(16) unsigned data[8] = {};
    if (!aligned(data, data, data) || aligned(nullptr, data, data) ||
        aligned(data + 1, data, data) || aligned(data, data + 2, data) ||
        aligned(data, data, data + 3)) return 1;
    if (!enabled(nullptr) || enabled("0") || enabled("") || enabled("11") || !enabled("1")) return 2;
    struct Layout {
        int num_experts = 512, num_experts_per_tok = 10, num_moe_layers = 28, expert_latent_dim = 768;
    } nano;
    if (!native_ada(nano, 89, 1, false, false) || native_ada(nano, 86, 1, false, false) ||
        native_ada(nano, 89, 2, false, false) || native_ada(nano, 89, 1, true, false) ||
        native_ada(nano, 89, 1, false, true)) return 3;
    nano.num_moe_layers = 40;
    if (native_ada(nano, 89, 1, false, false)) return 4;
    return 0;
}
