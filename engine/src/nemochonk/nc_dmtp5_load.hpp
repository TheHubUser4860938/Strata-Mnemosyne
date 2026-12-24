#pragma once
// nc_dmtp5_load.hpp - host-side loader for the DMTP-5 drafter pack (.strata shard)
// plus the 32K draft head range-extracted from the trunk pack's Section 2.
// Dequantizes S8_K (+FWHT128 inverse) linears to BF16 and requantizes the
// Section-4 experts (S2_E8P/MXFP4) to MXFP4 for the CPU expert pool.
// Reference codec semantics: upstream engine/include/strata/nemochonk/nemochonk_codecs.hpp
// (vendored here as nc_dmtp5_codecs.hpp) and pack/nemochonk_cpu_kernels.cpp.

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_bf16.h>

namespace strata::nemochonk {

struct Dmtp5HostWeights {
    bool ok = false;
    // RMSNorm weights, BF16 [3072] each.
    std::vector<__nv_bfloat16> norm_e, norm_h, norm_out, attn_norm, ffn_norm, sc_norm;
    // Indexer norms/proj (BF16 after load conversion).
    std::vector<__nv_bfloat16> qn_w, qn_b, kn_w, kn_b;
    std::vector<float> router_bias;  // [512]
    struct Lin {
        int rows = 0, cols = 0;
        std::vector<__nv_bfloat16> w;  // row-major [rows, cols]
    };
    Lin linear, wq, wk, wv, wo, down, up, sh_w1, sh_w2, gate;
    Lin idx_wq_b, idx_wk, idx_wp;
    // LoRA adapter.
    std::vector<__nv_bfloat16> slot_pos;  // [4, 3072]
    std::vector<__nv_bfloat16> lora_A;    // [256, 6144]
    std::vector<__nv_bfloat16> lora_B;    // [12288, 64] (4 slot blocks of [3072, 64])
    std::vector<__nv_bfloat16> w_tree;    // [256, 3072] (4 slot blocks of [64, 3072])
    std::vector<float> conf_w;            // [3072]
    float conf_b = 0.0f;
    // Experts: MXFP4-requantized slab (planar per matrix: packed plane then scale plane).
    struct ExpOff { uint64_t w1p = 0, w1s = 0, w2p = 0, w2s = 0; };
    std::vector<uint8_t> slab;
    std::vector<ExpOff> experts;  // 512
    // 32K draft head (BF16 [32768, 3072]) + row->token map.
    std::vector<__nv_bfloat16> head;
    std::vector<int32_t> ids32k;
};

// shard_path: NemoChonk-Nano-95B-A7B-DMTP5.strata
// head_dir:   dir holding draft32k_ids_i32.bin, draft32k_mxfp4_slab.bin, sq_e8p_tables.bin
//             (range-extracted from the trunk Compact pack Sections 1/2).
bool load_dmtp5_host(const std::string& shard_path, const std::string& head_dir,
                     Dmtp5HostWeights& out, std::string& err);

}  // namespace strata::nemochonk
