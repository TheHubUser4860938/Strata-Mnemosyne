#include "nc_load_plan.hpp"
#include "nc_gguf_plan.hpp"
#include "nc_pack_plan.hpp"
#include "nc_st_plan.hpp"

#include <filesystem>
#include <fstream>

namespace strata::nemochonk {
namespace {

using Plan = std::shared_ptr<const ModelPlan>;

Plan refuse(std::string& err, const std::string& message) {
    err = message;
    return {};
}

// Only IQ file types unsupported by the native directory. Storage geometry
// comes from the same catalog as the views, not from a runtime R4 format.
size_t iq_row_bytes(uint32_t id, int64_t columns) {
    WeightCodec codec;
    switch (id) {
        case 16: codec = WeightCodec::IQ2_XXS; break;
        case 17: codec = WeightCodec::IQ2_XS; break;
        case 18: codec = WeightCodec::IQ3_XXS; break;
        case 19: codec = WeightCodec::IQ1_S; break;
        case 21: codec = WeightCodec::IQ3_S; break;
        case 22: codec = WeightCodec::IQ2_S; break;
        case 23: codec = WeightCodec::IQ4_XS; break;
        case 29: codec = WeightCodec::IQ1_M; break;
        default: return 0;
    }
    const auto b = weight_block(codec);
    if (columns <= 0 || columns % b.elements || uint64_t(columns / b.elements) > SIZE_MAX / b.bytes)
        return 0;
    return size_t(columns / b.elements) * b.bytes;
}

bool expert_dims(const GgufTensorInfo& t, int cols, int rows, int count) {
    // The NCX alias reader addresses contiguous slices of fixed Nano size.
    // A single expert may omit the slowest dimension.
    return (t.dims == std::vector<int64_t>{cols, rows, count} ||
            (count == 1 && t.dims == std::vector<int64_t>{cols, rows})) &&
           (t.qtype == NcQuantType::UNKNOWN || t.qtype == NcQuantType::Q4_K ||
            t.qtype == NcQuantType::Q8_0);
}

int read_count(const NcGgufDir& dir, const char* key, int max) {
    const auto* v = dir.get_meta(key);
    if (!v || (v->type != 4 && v->type != 5)) return 0;
    const auto n = v->as_i64();
    return n > 0 && n <= max ? int(n) : 0;
}

Plan load_iq(const NcGgufDir& dir, int blocks, std::string& err) {
    if (dir.shard_paths().size() != 1) return refuse(err, "split IQ GGUF not supported");
    const int count = read_count(dir, "nemochonk.expert_count", 512);
    if (!count) return refuse(err, "invalid IQ GGUF expert count");
    for (const auto& kv : dir.tensors()) {
        const auto& t = kv.second;
        if (t.qtype == NcQuantType::F32 && t.file_offset % alignof(float))
            return refuse(err, "misaligned IQ GGUF float: " + kv.first);
        if (t.qtype != NcQuantType::UNKNOWN && t.qtype != NcQuantType::F32 &&
            t.qtype != NcQuantType::BF16 && t.qtype != NcQuantType::Q4_K && t.qtype != NcQuantType::Q8_0)
            return refuse(err, "unsupported IQ GGUF mix: " + kv.first);
    }
    std::vector<int> layers;
    for (int i = 0; i < blocks; ++i) {
        const auto prefix = "blk." + std::to_string(i) + ".";
        const auto* up = dir.find(prefix + "ffn_up_exps.weight");
        const auto* down = dir.find(prefix + "ffn_down_exps.weight");
        if (!up && !down) continue;
        if (!up || !down || !dir.has(prefix + "ffn_norm.weight") || dir.has(prefix + "ffn_up.weight") ||
            !expert_dims(*up, 768, 4096, count) || !expert_dims(*down, 4096, 768, count))
            return refuse(err, "invalid IQ GGUF expert layout: " + prefix);
        layers.push_back(i);
    }
    if (layers.empty()) return refuse(err, "no IQ GGUF experts");
    // Reuse NCX's existing derived tensors (GDP permutations, HC diagonals).
    // Require its interpretation of every source slice to match the inventory.
    auto p = std::make_unique<ncx::Pack>();
    if (!p->open(dir.shard_paths().front(), err)) return {};
    if (!p->is_gguf || p->moe_ids != layers || p->layer_ids.size() != size_t(blocks) ||
        p->n_experts != count || p->experts.size() != layers.size() * size_t(count))
        return refuse(err, "IQ GGUF directory mismatch");
    for (size_t slot = 0; slot < layers.size(); ++slot) {
        const auto prefix = "blk." + std::to_string(layers[slot]) + ".";
        const auto& up = *dir.find(prefix + "ffn_up_exps.weight");
        const auto& down = *dir.find(prefix + "ffn_down_exps.weight");
        const auto w1 = up.nbytes / count, w2 = down.nbytes / count;
        for (int e = 0; e < count; ++e) {
            const auto& x = p->expert(int(slot), e);
            if (x.off != up.file_offset + e*w1 || x.w2_file_off != down.file_offset + e*w2 ||
                x.w1_raw_bytes != w1 || x.w2_raw_bytes != w2)
                return refuse(err, "IQ GGUF slice mismatch: " + prefix);
        }
    }
    return make_pack_plan(std::move(p), err);
}

Plan load_gguf(const std::string& path, std::string& err) {
    auto dir = std::make_shared<NcGgufDir>();
    if (!dir->open_strict(path, err, iq_row_bytes)) return {};
    const auto* arch = dir->get_meta("general.architecture");
    const int blocks = read_count(*dir, "nemochonk.block_count", 256);
    if (!arch || arch->str != "nemochonk" || !blocks) return refuse(err, "invalid Nano GGUF metadata");
    for (const auto& kv : dir->tensors()) {
        if (kv.second.qtype == NcQuantType::UNKNOWN) return load_iq(*dir, blocks, err);
    }
    return make_gguf_plan(std::move(dir), err);
}

}  // namespace

Plan load_model_plan(const std::string& path, std::string& err) {
    namespace fs = std::filesystem;
    err.clear();
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        const auto params = fs::path(path) / "params.json";
        if (!fs::exists(params, ec)) return load_gguf(path, err);
        NcConfig cfg;
        auto dir = std::make_unique<SafetensorsDir>();
        if (!parse_nc_config(params.string(), cfg, err)) return {};
        if (cfg.n_sublayers <= 0 || size_t(cfg.n_sublayers) != cfg.hybrid_layer_pattern.size())
            return refuse(err, "invalid native sublayer count");
        if (!dir->open_strict(path, err)) return {};
        return make_st_plan(std::move(dir), cfg, err);
    }
    if (!fs::is_regular_file(path, ec)) return refuse(err, "not a model file or directory");
    char magic[8];
    if (!std::ifstream(path, std::ios::binary).read(magic, sizeof(magic))) return refuse(err, "short model file");
    if (!std::memcmp(magic, "GGUF", 4)) return load_gguf(path, err);
    if (std::memcmp(magic, "STRATA\0\1", 8)) return refuse(err, "unknown model format");
    auto p = std::make_unique<ncx::Pack>();
    if (!p->open_strata(path, err)) return {};
    return make_pack_plan(std::move(p), err);
}

}  // namespace strata::nemochonk
