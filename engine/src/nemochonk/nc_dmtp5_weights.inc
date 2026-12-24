// DMTP-5 drafter (upstream ncx_dmtp.inc adapted): MTP block + LoRA adapter + 32K head.
// Experts live in a host MXFP4 slab (CPU pool executes the draft block's MoE; the trunk
// verify forward stays on GPU). Linears uploaded BF16 (S8_K/FWHT dequantized at load).
struct Dmtp5Weights {
    bool loaded = false;
    NcLinearWeight linear, down, up, sh_w1, sh_w2, gate;
    DsaWeights dsa;
    __nv_bfloat16 *norm_e = nullptr, *norm_h = nullptr, *norm_out = nullptr;
    __nv_bfloat16 *attn_norm = nullptr, *ffn_norm = nullptr, *sc_norm = nullptr;
    float* router_bias = nullptr;
    __nv_bfloat16 *slot_pos = nullptr, *lora_A = nullptr, *lora_B = nullptr, *w_tree = nullptr;
    std::vector<float> conf_w;
    float conf_b = 0.0f;
    std::vector<uint8_t> slab;                    // host MXFP4 experts
    std::vector<CpuExpertGroup> exp_groups;       // host templates into slab (tok fields set per call)
    __nv_bfloat16* head = nullptr;                // [32768, 3072] BF16
    NcLinearWeight head_lin;
    __nv_bfloat16* ones_lat = nullptr;            // [768] all-ones latent norm (DMTP block uses identity norm)
    std::vector<int32_t> ids32k;
    DsaCache cache;
    int pos = 0;
    float dcut = 0.22f;
    // Draft-pass scratch (sized Tsub rows; draft passes use <=5 rows + prefill fill pieces).
    __nv_bfloat16 *pe = nullptr, *ph = nullptr, *pair = nullptr, *u0 = nullptr;
    __nv_bfloat16 *u1 = nullptr, *out = nullptr;
    __nv_bfloat16 *hid4 = nullptr, *slot_off = nullptr, *pair1 = nullptr, *hlow = nullptr;
    __nv_bfloat16 *delta = nullptr, *qbuf = nullptr, *cproj = nullptr, *pall = nullptr;
    float* d_lg = nullptr;
    int32_t* d_tp = nullptr;
    float* d_tv = nullptr;
    float* d_pm = nullptr;
};
