#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ncx/ncx_dflash.hpp"
#include <array>
#include <cassert>
#include <cstdio>

using namespace ncx::df;

static void test_history() {
    History h;
    assert(!h.ready(0));
    for (int n : {1, 4095, 4096, 4097, 16383, 16384, 16385, 32768}) {
        h.clear(0);
        assert(h.append(0, n));
        assert(h.ready(n) && !h.ready(n + 1));
        // Reject a gap or a duplicate submission without changing the live prefix.
        assert(!h.append(n + 1, 1) && !h.append(n - 1, 1) && !h.append(n, -1) && h.ready(n));
        // A rewind can leave a hole even if all global attention cells still exist.
        h.rewind(n - 1);
        assert(h.ready(n - 1) == (n > 1 && n <= 4096));
        assert(h.append(n - 1, 1) && h.ready(n));
    }
    h.clear(12000);  // restored a target prefix with no sidecar
    assert(h.append(12000, 16383) && !h.ready(28383));
    assert(h.append(28383, 1) && h.ready(28384));
    h.rewind(15000);
    assert(h.append(15000, 13383) && !h.ready(28383));
    assert(h.append(28383, 1) && h.ready(28384));
    h.rewind(123);
    assert(!h.ready(123));
    h.rewind(0);
    assert(h.append(0, 2) && h.ready(2));
    for (int accepted = 0; accepted <= 5; ++accepted) {
        h.clear(0);
        assert(h.append(0, 16384));
        assert(h.append(16384, accepted + 1));  // y_cur + accepted, never rejected rows or the bonus
        assert(h.ready(16385 + accepted));
        assert(!h.ready(16386 + accepted));
    }
    assert(snapshot_bytes(1) == 5 * 4096);
    assert(snapshot_bytes(4096) == 80u << 20);
    assert(snapshot_bytes(16384) == 128u << 20);
    assert(snapshot_bytes(1048576) == 128u << 20);
}

static void test_local_pack(const std::string& dir) {
    std::string err;
    assert(validate_dir(dir, err));
    assert(!validate_dir(dir + "/missing", err));
    strata::image::StFile file;
    const auto path = dir + "/model.safetensors";
    assert(strata::image::st_read_header(path, file).empty());
    const auto bytes = std::filesystem::file_size(path);
    assert(valid_layout(file, bytes));
    assert(!valid_layout(file, bytes - 1) && !valid_layout(file, bytes + 1));
    auto copy = file;
    std::swap(copy.tensors.at("fc.weight").shape[0], copy.tensors.at("fc.weight").shape[1]);
    assert(!valid_layout(copy, bytes));  // same element count, wrong geometry
    copy = file;
    copy.tensors.at("candidate_selector.predecessor_codebook").dtype = "F16";
    assert(!valid_layout(copy, bytes));
    copy = file;
    copy.tensors.at("layers.3.self_attn.q_proj.weight.df15_q4_g64").begin++;
    assert(!valid_layout(copy, bytes));
    copy = file;
    copy.tensors["layers.3.self_attn.k_proj.weight"] = copy.tensors.at("layers.2.self_attn.k_proj.weight");
    assert(!valid_layout(copy, bytes));
    copy = file;
    copy.tensors.erase("layers.0.mlp.down_proj.weight.df15_q4_g64");
    assert(!valid_layout(copy, bytes));
    std::ifstream in(dir + "/config.json");
    const std::string config((std::istreambuf_iterator<char>(in)), {});
    assert(valid_config(config));
    assert(!valid_config("{}") && !valid_config("[]"));
    for (const char* key : {"block_readout", "selector_rank", "num_target_layers", "no_rope_layers", "sliding_window"}) {
        auto bad = config;
        bad[bad.find(key)] = 'X';
        assert(!valid_config(bad));
    }
}

// The target mixes attention-only and FFN-only sublayers. Using array
// indices or the trained mixer numbers directly selects the wrong taps.
static void test_target(const std::string& path) {
    ncx::Pack target;
    std::string err;
    assert(target.open(path, err));
    std::array<int, 4> layers;
    assert(target_taps(target, layers));
    assert((layers == std::array<int, 4>{2, 20, 36, 54}));
    target.is_gguf = true;
    assert(!target_taps(target, layers));
    target.is_gguf = false;
    target.n_experts = 64;
    assert(!target_taps(target, layers));
    target.n_experts = 512;
    auto& tensor = target.tensors.at(target.index.at("tok_embeddings.weight"));
    assert(tensor.bytes == 824180736); // packed file, not expanded device scale planes
    tensor.bytes = 855638016;
    assert(!target_taps(target, layers));
    tensor.bytes = 824180736;
    std::swap(tensor.shape.front(), tensor.shape.back());
    assert(!target_taps(target, layers));
    std::swap(tensor.shape.front(), tensor.shape.back());
    assert(target_taps(target, layers));
    target.index.erase("layers.20.attention_norm.weight");
    assert(!target_taps(target, layers));
}

int main(int argc, char** argv) {
    test_history();
    std::string dir;
    assert(resolve_dir(nullptr, nullptr, dir) && dir.empty());
    assert(resolve_dir("0", nullptr, dir) && dir.empty());
    for (auto bad : {"", "1", "yes", "./model", "0 ", " 1"}) assert(!resolve_dir(bad, nullptr, dir));
    assert(resolve_dir("1", "/home/test", dir) && dir == "/home/test/Strata-data/dflash2/nano-code-c3c0150-q4");
    assert(resolve_dir("/a/model", nullptr, dir) && dir == "/a/model");
    assert(resolve_dir("0", nullptr, dir) && dir.empty());
    if (argc >= 2) test_local_pack(argv[1]);
    if (argc == 3) test_target(argv[2]);
    std::printf("NCX DFlash2 history, path and bounds passed; real DF15 layout: %s; Ultra taps: %s\n",
                argc >= 2 ? "passed" : "not requested", argc == 3 ? "passed" : "not requested");
}
