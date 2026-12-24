// nc_dmtp5_load.cpp - host-side DMTP-5 weight loading: .strata shard dequantization.
// Sec1 linears (S8_K+FWHT / BF16 / F32) -> BF16 host buffers (FWHT128 inverse applied
// where the tensor is stored FWHT-rotated); Sec4 experts (S2_E8P/MXFP4) -> MXFP4 slab
// for the CPU expert pool; 32K draft head (MXFP4 slab file) -> BF16.
// Codec primitives vendored from upstream strata/nemochonk_codecs.hpp (nc_dmtp5_codecs.hpp).

#include "nc_dmtp5_load.hpp"
#include "nc_dmtp5_codecs.hpp"
#include "ncx/ncx_pack.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <thread>

namespace strata::nemochonk {
namespace {

bool read_file(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "cannot open " + path; return false; }
    const std::streamsize n = f.tellg();
    if (n <= 0) { err = "empty file " + path; return false; }
    out.resize((size_t)n);
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(out.data()), n)) { err = "short read " + path; return false; }
    return true;
}

// Dequantize one sec1 tensor to f32 (applying the FWHT128 inverse when flagged).
bool tensor_f32(const ncx::Pack& pk, const char* name, const uint8_t tab[256][8],
                std::vector<float>& out, std::string& err) {
    const ncx::Tensor* t = pk.find(name);
    if (!t) { err = std::string("missing tensor ") + name; return false; }
    // Total numel: rank-3 adapter tensors ([4,64,6144] etc.) must not truncate to shape[0]*shape.back().
    size_t numel = 1;
    for (int64_t d : t->shape) {
        if (d <= 0 || size_t(d) > (size_t(3072) * 6144) / numel) {
            err = std::string("invalid DMTP-5 extent: ") + name; return false;
        }
        numel *= size_t(d);
    }
    if ((t->code != ncx::C_BF16 && t->code != ncx::C_F32 && t->code != ncx::C_S8_K) ||
        (t->code == ncx::C_S8_K && numel % 256) || (t->fwht && numel % 128) ||
        dmtp5::encoded_matrix_bytes(1, numel, t->code) != t->bytes ||
        t->off > pk.size || t->bytes > pk.size - t->off) {
        err = std::string("invalid DMTP-5 payload: ") + name; return false;
    }
    out.assign(numel, 0.0f);
    if (!dmtp5::dequant_matrix(pk.ptr(*t), 1, numel, (uint8_t)t->code, out.data(), tab)) {
        err = std::string("dequant failed for ") + name;
        return false;
    }
    if (t->fwht) dmtp5::fwht128_inplace(out.data(), out.size());
    return true;
}

std::vector<__nv_bfloat16> to_bf16(const std::vector<float>& f) {
    std::vector<__nv_bfloat16> o(f.size());
    for (size_t i = 0; i < f.size(); ++i) {
        const uint16_t b = dmtp5::fp32_to_bf16(f[i]);
        std::memcpy(&o[i], &b, 2);
    }
    return o;
}

bool get_bf16(const ncx::Pack& pk, const char* name, const uint8_t tab[256][8],
              std::vector<__nv_bfloat16>& out, std::string& err) {
    std::vector<float> f;
    if (!tensor_f32(pk, name, tab, f, err)) return false;
    out = to_bf16(f);
    return true;
}

bool get_lin(const ncx::Pack& pk, const char* name, const uint8_t tab[256][8],
             Dmtp5HostWeights::Lin& out, std::string& err) {
    const ncx::Tensor* t = pk.find(name);
    if (!t) { err = std::string("missing tensor ") + name; return false; }
    if (t->shape.size() != 2) { err = std::string("not a matrix: ") + name; return false; }
    out.rows = (int)t->shape[0];
    out.cols = (int)t->shape[1];
    return get_bf16(pk, name, tab, out.w, err);
}

constexpr int kExpW1R = 4096, kExpW1C = 768, kExpW2R = 768, kExpW2C = 4096;
constexpr size_t kMxPacked1 = (size_t)kExpW1R * kExpW1C / 2;   // w1 packed plane
constexpr size_t kMxScale1  = (size_t)kExpW1R * kExpW1C / 32;  // w1 scale plane
constexpr size_t kMxPacked2 = (size_t)kExpW2R * kExpW2C / 2;
constexpr size_t kMxScale2  = (size_t)kExpW2R * kExpW2C / 32;
constexpr size_t kExpSlabBytes = kMxPacked1 + kMxScale1 + kMxPacked2 + kMxScale2;

}  // namespace

bool load_dmtp5_host(const std::string& shard_path, const std::string& head_dir,
                     Dmtp5HostWeights& out, std::string& err) {
    out = Dmtp5HostWeights{};
    // E8P codebook (range-extracted from trunk pack sec1 sq.e8p_tables).
    uint8_t tab[256][8] = {};
    {
        std::vector<uint8_t> tb;
        if (!read_file(head_dir + "/sq_e8p_tables.bin", tb, err)) return false;
        if (tb.size() != sizeof(tab)) { err = "sq_e8p_tables.bin size mismatch"; return false; }
        std::memcpy(tab, tb.data(), sizeof(tab));
    }
    ncx::Pack pk;
    if (!pk.open(shard_path, err)) { err = "dmtp5 pack open: " + err; return false; }
    if (pk.is_gguf) { err = "DMTP-5 needs a .strata shard"; return false; }
    if (!pk.read_sec1(err)) { err = "dmtp5 pack read_sec1: " + err; return false; }

    const std::string P = "mtp_layers.0.";
    auto norm = [&](const std::string& n, std::vector<__nv_bfloat16>& dst) {
        return get_bf16(pk, n.c_str(), tab, dst, err);
    };
    if (!norm("mtp_norm_e.weight", out.norm_e)) return false;
    if (!norm("mtp_norm_h.weight", out.norm_h)) return false;
    if (!norm("mtp_norm.weight", out.norm_out)) return false;
    if (!norm(P + "attention_norm.weight", out.attn_norm)) return false;
    if (!norm(P + "ffn_norm.weight", out.ffn_norm)) return false;
    if (!norm(P + "shortcut_moe_pre_norm.weight", out.sc_norm)) return false;
    if (!norm(P + "attention.indexer.q_input_norm.weight", out.qn_w)) return false;
    if (!norm(P + "attention.indexer.q_input_norm.bias", out.qn_b)) return false;
    if (!get_lin(pk, (P + "attention.indexer.wq_b.weight").c_str(), tab, out.idx_wq_b, err)) return false;
    if (!get_lin(pk, (P + "attention.indexer.wk.weight").c_str(), tab, out.idx_wk, err)) return false;
    if (!norm(P + "attention.indexer.k_norm.weight", out.kn_w)) return false;
    if (!norm(P + "attention.indexer.k_norm.bias", out.kn_b)) return false;
    if (!get_lin(pk, (P + "attention.indexer.weights_proj.weight").c_str(), tab, out.idx_wp, err)) return false;
    if (!get_lin(pk, "mtp_linear.weight", tab, out.linear, err)) return false;
    if (!get_lin(pk, (P + "attention.wq.weight").c_str(), tab, out.wq, err)) return false;
    if (!get_lin(pk, (P + "attention.wk.weight").c_str(), tab, out.wk, err)) return false;
    if (!get_lin(pk, (P + "attention.wv.weight").c_str(), tab, out.wv, err)) return false;
    if (!get_lin(pk, (P + "attention.wo.weight").c_str(), tab, out.wo, err)) return false;
    if (!get_lin(pk, (P + "routed_expert_down_proj.weight").c_str(), tab, out.down, err)) return false;
    if (!get_lin(pk, (P + "routed_expert_up_proj.weight").c_str(), tab, out.up, err)) return false;
    if (!get_lin(pk, (P + "shared_experts.w1.weight").c_str(), tab, out.sh_w1, err)) return false;
    if (!get_lin(pk, (P + "shared_experts.w2.weight").c_str(), tab, out.sh_w2, err)) return false;
    if (!get_lin(pk, (P + "gate.weight").c_str(), tab, out.gate, err)) return false;
    if (!norm("dmtp5.slot_pos_emb", out.slot_pos)) return false;
    if (!norm("dmtp5.lora_A", out.lora_A)) return false;
    if (!norm("dmtp5.lora_B", out.lora_B)) return false;
    if (!norm("dmtp5.W_tree", out.w_tree)) return false;
    {
        std::vector<float> rb;
        if (!tensor_f32(pk, (P + "router_biases").c_str(), tab, rb, err)) return false;
        out.router_bias = std::move(rb);
        std::vector<float> cw;
        if (!tensor_f32(pk, "dmtp5.conf_head.weight", tab, cw, err)) return false;
        out.conf_w = std::move(cw);
        std::vector<float> cb;
        if (!tensor_f32(pk, "dmtp5.conf_head.bias", tab, cb, err)) return false;
        if (cb.size() != 1) { err = "DMTP-5: invalid confidence bias"; return false; }
        out.conf_b = cb[0];
    }
    auto matrix = [](const Dmtp5HostWeights::Lin& m, int rows, int cols) {
        return m.rows == rows && m.cols == cols;
    };
    if (out.norm_e.size() != 3072 || out.norm_h.size() != 3072 || out.norm_out.size() != 3072 ||
        out.attn_norm.size() != 3072 || out.ffn_norm.size() != 3072 || out.sc_norm.size() != 3072 ||
        out.qn_w.size() != 3072 || out.qn_b.size() != 3072 || out.kn_w.size() != 128 || out.kn_b.size() != 128 ||
        out.router_bias.size() != 512 || out.slot_pos.size() != 4*3072 || out.lora_A.size() != 256*6144 ||
        out.lora_B.size() != 256*3072 || out.w_tree.size() != 256*3072 || out.conf_w.size() != 3072 ||
        !matrix(out.linear,3072,6144) || !matrix(out.wq,4096,3072) || !matrix(out.wo,3072,4096) ||
        !matrix(out.wk,256,3072) || !matrix(out.wv,256,3072) || !matrix(out.down,768,3072) ||
        !matrix(out.up,3072,768) || !matrix(out.sh_w1,4096,3072) || !matrix(out.sh_w2,3072,4096) ||
        !matrix(out.gate,512,3072) || !matrix(out.idx_wq_b,512,3072) || !matrix(out.idx_wk,128,3072) ||
        !matrix(out.idx_wp,4,3072)) {
        err = "DMTP-5: incompatible Nano layout"; return false;
    }
    if (pk.experts.size() != 512) { err = "dmtp5: expected 512 experts"; return false; }
    for (const auto& x : pk.experts) {
        auto supported = [](unsigned c) { return c == ncx::C_MXFP4 || c == ncx::C_S2_E8P; };
        if (!supported(x.c1) || !supported(x.c2) || x.off > pk.size || x.bytes > pk.size - x.off ||
            x.w2off > x.bytes || x.w2off != dmtp5::encoded_matrix_bytes(kExpW1R,kExpW1C,x.c1) ||
            x.bytes - x.w2off != dmtp5::encoded_matrix_bytes(kExpW2R,kExpW2C,x.c2)) {
            err = "DMTP-5: unsupported expert payload"; return false;
        }
    }

    // --- Sec4 experts: dequant (S2_E8P/MXFP4, FWHT-inverse where flagged) -> MXFP4 slab.
    out.slab.assign(pk.experts.size() * kExpSlabBytes, 0);
    out.experts.resize(pk.experts.size());
    std::atomic<int> next_exp{0};
    std::atomic<bool> exp_ok{true};
    const int nthreads = 7;
    std::vector<std::thread> pool;
    for (int t = 0; t < nthreads; ++t) {
        pool.emplace_back([&]() {
            std::vector<float> f1((size_t)kExpW1R * kExpW1C), f2((size_t)kExpW2R * kExpW2C);
            while (exp_ok.load()) {
                const int e = next_exp.fetch_add(1);
                if (e >= (int)pk.experts.size()) break;
                const ncx::Expert& x = pk.experts[(size_t)e];
                uint8_t* base = out.slab.data() + (size_t)e * kExpSlabBytes;
                auto deq = [&](uint8_t code, uint16_t flags, bool is_w1) -> bool {
                    const uint8_t* src = pk.map + x.off + (is_w1 ? 0 : x.w2off);
                    std::vector<float>& f = is_w1 ? f1 : f2;
                    const int rows = is_w1 ? kExpW1R : kExpW2R;
                    const int cols = is_w1 ? kExpW1C : kExpW2C;
                    if (!dmtp5::dequant_matrix(src, (size_t)rows, (size_t)cols, code, f.data(), tab)) return false;
                    // Upstream ncx clears the fwht bits for MXFP4 experts (their GPU kernel reads them
                    // plain; S2_E8P experts keep the flag and the kernel rotates activations instead).
                    // Our CPU pool dots plain activations, so: un-rotate rows for S2_E8P only, MXFP4 plain.
                    if ((flags & (is_w1 ? 1u : 2u)) && code != ncx::C_MXFP4)
                        dmtp5::fwht128_inplace(f.data(), f.size());
                    dmtp5::detail::encode_mxfp4_planar(f.data(), (size_t)rows, (size_t)cols, base + (is_w1 ? 0 : kMxPacked1 + kMxScale1));
                    return true;
                };
                if (!deq(x.c1, x.flags, true) || !deq(x.c2, x.flags, false)) { exp_ok = false; break; }
                Dmtp5HostWeights::ExpOff o;
                o.w1p = (uint64_t)(base - out.slab.data());
                o.w1s = o.w1p + kMxPacked1;
                o.w2p = o.w1p + kMxPacked1 + kMxScale1;
                o.w2s = o.w2p + kMxPacked2;
                out.experts[(size_t)e] = o;
            }
        });
    }
    for (auto& th : pool) th.join();
    if (!exp_ok.load()) { err = "dmtp5 expert dequant failed"; return false; }

    // --- 32K draft head (MXFP4 slab file) + ids.
    {
        std::vector<uint8_t> slabf, idf;
        if (!read_file(head_dir + "/draft32k_mxfp4_slab.bin", slabf, err)) return false;
        if (!read_file(head_dir + "/draft32k_ids_i32.bin", idf, err)) return false;
        if (idf.size() != 32768 * 4) { err = "draft32k_ids size mismatch"; return false; }
        out.ids32k.assign(32768, 0);
        std::memcpy(out.ids32k.data(), idf.data(), idf.size());
        if (slabf.size() != dmtp5::encoded_matrix_bytes(32768, 3072, ncx::C_MXFP4) ||
            std::any_of(out.ids32k.begin(), out.ids32k.end(), [](int id) { return id < 0 || id >= 262144; })) {
            err = "invalid draft head size or token index"; return false;
        }
        std::vector<float> hf((size_t)32768 * 3072);
        if (!dmtp5::dequant_matrix(slabf.data(), 32768, 3072, ncx::C_MXFP4, hf.data(), tab)) {
            err = "draft head dequant failed";
            return false;
        }
        out.head = to_bf16(hf);
    }
    out.ok = true;
    return true;
}

}  // namespace strata::nemochonk
