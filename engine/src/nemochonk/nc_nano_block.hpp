// Target-only Nano GDP + dense block. Bind storage to operation inputs once,
// without making the execution path depend on the reader or the source filename.
#pragma once

#include "nc_model_plan.hpp"
#include <algorithm>
#include <array>
#include <optional>

namespace strata::nemochonk::nano {

constexpr int hidden = 3072, residuals = 3, vocabulary = 262144, dense = 12288;
constexpr int heads = 24, reflections = 3, qk_dim = 128, v_dim = 64, taps = 4;
constexpr int dq = heads * qk_dim, dk = dq * reflections, dg = heads * v_dim, dv = dg * reflections;
constexpr int dd = heads, db = heads * reflections;
constexpr std::array<int, 6> projection_rows{dq, dk, dv, dg, dd, db};
constexpr int conv_rows = dq + dk + dv;
constexpr int input_rows = conv_rows + dg + dd + db;

struct Linear {
    TensorView weight;
    // Native BF16 linears may require the block-32 E4M3 round trip. These
    // scales are parameters of that operation, not an encoded weight plane.
    std::optional<TensorView> qscale;
};

struct WideConnection {
    TensorView norm, read, write, retention;
};

struct Gdp {
    std::array<Linear, 6> in;  // Q, K, V, output gate, decay, beta
    std::array<TensorView, 3> conv;
    TensorView a_log, dt_bias, o_norm;
    Linear out;
};

struct GdpDense {
    int mixer_id, ffn_id;
    WideConnection mixer, ffn;
    Gdp gdp;
    Linear w1, w2;
};

namespace binding {

inline bool matrix(const TensorView& t, int rows, int cols) {
    return t.shape.size() == 2 && t.shape[0] == rows && t.shape[1] == cols &&
           (t.codec == WeightCodec::S8_K || (t.codec == WeightCodec::BF16 && !t.fwht128)) &&
           t.tail.absent() && t.valid();
}

// Both supported codecs are row-addressable. Preserve even a false FWHT
// bit; the dispatch layer must not infer transforms from a codec.
inline TensorView rows(const TensorView& t, int first, int count) {
    TensorView part = t;
    part.shape[0] = count;
    part.values = t.values.slice(first * t.row_bytes(), count * t.row_bytes());
    return part;
}

struct Binder {
    const ModelPlan& plan;
    std::string& err;

    bool fail(const std::string& key) {
        err = "missing, ambiguous or unsupported Nano input: " + key;
        return false;
    }

    bool vector(TensorView& out, const std::string& key, int n) {
        const auto* t = plan.find(key);
        if (!t || t->shape.size() != 1 || t->shape[0] != n ||
            (t->codec != WeightCodec::BF16 && t->codec != WeightCodec::F32) ||
            t->fwht128 || !t->tail.absent() || !t->valid()) return fail(key);
        out = *t;
        return true;
    }

    bool connection(WideConnection& out, const std::string& base) {
        const auto c = base + "_connection.";
        return vector(out.norm, base + "_norm.weight", hidden) &&
               vector(out.read, c + "reader.read_logit", residuals) &&
               vector(out.write, c + "writer.write_logit", residuals) &&
               vector(out.retention, c + "writer.discount.retention_logit", residuals);
    }

    bool linear(Linear& out, const std::string& name, int n, int k) {
        const auto* w = plan.find(name + ".weight");
        if (!w || !matrix(*w, n, k)) return fail(name);
        out.weight = *w;
        if (const auto* s = plan.find(name + ".qscale_weight")) {
            if (w->codec != WeightCodec::BF16 || s->codec != WeightCodec::F32 || s->fwht128 ||
                !s->tail.absent() || !s->valid() || s->shape != std::vector<int64_t>{n, k/32})
                return fail(name + ".qscale_weight");
            out.qscale = *s;
        }
        return true;
    }

    bool projections(Gdp& g, const std::string& base) {
        const auto* fused = plan.find(base + "w_gdp_in.weight");
        const auto* conv = plan.find(base + "w_conv1d.weight");
        if ((fused && !matrix(*fused, input_rows, hidden)) || plan.find(base + "w_gdp_in.qscale_weight"))
            return fail(base + "w_gdp_in");
        if (conv && (!matrix(*conv, conv_rows, taps) || conv->codec != WeightCodec::BF16))
            return fail(base + "w_conv1d");
        constexpr const char* names[] = {"wq", "wk", "wv", "wo_gate", "w_decay", "w_beta"};
        constexpr const char* filters[] = {"q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"};
        int offset = 0;
        for (size_t i = 0; i < g.in.size(); ++i) {
            const int n = projection_rows[i];
            const auto name = base + names[i];
            if (fused) {
                if (plan.find(name + ".weight") || plan.find(name + ".qscale_weight")) return fail(name);
                g.in[i].weight = rows(*fused, offset, n);
            } else if (!linear(g.in[i], name, n, hidden)) {
                return false;
            }
            if (i < g.conv.size()) {
                const auto key = base + filters[i];
                const auto* t = plan.find(key);
                if (conv) {
                    if (t) return fail(key);
                    g.conv[i] = rows(*conv, offset, n);
                } else {
                    if (!t || !matrix(*t, n, taps) || t->codec != WeightCodec::BF16) return fail(key);
                    g.conv[i] = *t;
                }
            }
            offset += n;
        }
        return true;
    }
};

}  // namespace binding

inline std::optional<TensorView> bind_embeddings(const ModelPlan& plan, std::string& err) {
    const auto* t = plan.find("tok_embeddings.weight");
    if (!t || !binding::matrix(*t, vocabulary, hidden)) {
        err = "missing or unsupported Nano token embeddings";
        return std::nullopt;
    }
    err.clear();
    return *t;
}

// Validate the entire token list before touching staging. On an I/O failure
// the caller must discard staging and must not enqueue any of the rows.
inline bool gather_embeddings(const TensorView& t, const int* ids, size_t count,
                              void* dst, size_t bytes, std::string& err) {
    if (!ids || !dst || !count || !binding::matrix(t, vocabulary, hidden) ||
        count > SIZE_MAX / t.row_bytes() || bytes != count * t.row_bytes()) {
        err = "invalid Nano embedding batch";
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] < 0 || ids[i] >= vocabulary) {
            err = "token out of range at row " + std::to_string(i);
            return false;
        }
    }
    const size_t stride = size_t(t.row_bytes());
    for (size_t i = 0; i < count; ++i) {
        if (!t.row(ids[i]).read(static_cast<uint8_t*>(dst) + i * stride, stride)) {
            err = "embedding read failed at row " + std::to_string(i);
            return false;
        }
    }
    err.clear();
    return true;
}

inline std::optional<GdpDense> bind_gdp_dense(const ModelPlan& plan, size_t first, std::string& err) {
    const auto& ids = plan.layer_ids;
    const auto is_moe = [&](int id) {
        return std::find(plan.moe_ids.begin(), plan.moe_ids.end(), id) != plan.moe_ids.end();
    };
    if (first >= ids.size() || ids.size() - first < 2 || ids[first] < 0 || ids[first+1] <= ids[first] ||
        is_moe(ids[first]) || is_moe(ids[first+1])) {
        err = "expected a Nano GDP mixer followed by a dense layer";
        return std::nullopt;
    }
    GdpDense b;
    b.mixer_id = ids[first];
    b.ffn_id = ids[first+1];
    const auto a = "layers." + std::to_string(b.mixer_id) + ".attention";
    const auto f = "layers." + std::to_string(b.ffn_id) + ".ffn";
    binding::Binder bind{plan, err};
    if (!bind.connection(b.mixer, a) || !bind.connection(b.ffn, f) ||
        !bind.projections(b.gdp, a + ".") ||
        !bind.vector(b.gdp.a_log, a + ".decay.A_log", heads) ||
        !bind.vector(b.gdp.dt_bias, a + ".decay.dt_bias", heads) ||
        !bind.vector(b.gdp.o_norm, a + ".o_norm.weight", dg) ||
        !bind.linear(b.gdp.out, a + ".wo", hidden, dg) ||
        !bind.linear(b.w1, f + ".ffn.w1", dense, hidden) ||
        !bind.linear(b.w2, f + ".ffn.w2", hidden, dense)) return std::nullopt;
    err.clear();
    return b;
}

}  // namespace strata::nemochonk::nano
