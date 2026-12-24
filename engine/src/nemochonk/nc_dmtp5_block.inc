    // DMTP-5 drafter load: host dequant (nc_dmtp5_load.cpp) + GPU upload on the last GPU.
    bool load_dmtp5(const NcConfig& cfg, const NcEngineOpts& opts, std::string& err) {
        const auto t0 = std::chrono::steady_clock::now();
        auto& g = gpus.back();
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        std::string head_dir = opts.dmtp5_head_dir;
        if (head_dir.empty()) {
            std::filesystem::path sp(opts.dmtp5_path);
            head_dir = (sp.parent_path() / "dmtp5-head").string();
        }
        Dmtp5HostWeights hw;
        if (!load_dmtp5_host(opts.dmtp5_path, head_dir, hw, err)) return false;
        Dmtp5Weights& d = dmtp5;
        auto up_bf16 = [&](const std::vector<__nv_bfloat16>& v, __nv_bfloat16*& dst) -> bool {
            dst = g.dev_alloc<__nv_bfloat16>(v.size(), err);
            if (!dst) return false;
            NC_CUDA_CHECK(cudaMemcpy(dst, v.data(), v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            return true;
        };
        auto up_lin = [&](const Dmtp5HostWeights::Lin& L, NcLinearWeight& w) -> bool {
            w.qtype = NcQuantType::BF16; w.N = L.rows; w.K = L.cols; w.is_fp8 = false;
            return up_bf16(L.w, w.bf16);
        };
        if (!up_bf16(hw.norm_e, d.norm_e) || !up_bf16(hw.norm_h, d.norm_h) || !up_bf16(hw.norm_out, d.norm_out)) return false;
        if (!up_bf16(hw.attn_norm, d.attn_norm) || !up_bf16(hw.ffn_norm, d.ffn_norm) || !up_bf16(hw.sc_norm, d.sc_norm)) return false;
        if (!up_lin(hw.linear, d.linear) || !up_lin(hw.down, d.down) || !up_lin(hw.up, d.up)) return false;
        if (!up_lin(hw.sh_w1, d.sh_w1) || !up_lin(hw.sh_w2, d.sh_w2) || !up_lin(hw.gate, d.gate)) return false;
        if (!up_lin(hw.wq, d.dsa.wq) || !up_lin(hw.wk, d.dsa.wk) || !up_lin(hw.wv, d.dsa.wv) || !up_lin(hw.wo, d.dsa.wo)) return false;
        if (!up_bf16(hw.qn_w, d.dsa.idx_q_norm_w) || !up_bf16(hw.qn_b, d.dsa.idx_q_norm_b)) return false;
        if (!up_lin(hw.idx_wq_b, d.dsa.idx_wq_b) || !up_lin(hw.idx_wk, d.dsa.idx_wk) || !up_lin(hw.idx_wp, d.dsa.idx_w_proj)) return false;
        if (!up_bf16(hw.kn_w, d.dsa.idx_k_norm_w) || !up_bf16(hw.kn_b, d.dsa.idx_k_norm_b)) return false;
        d.router_bias = g.dev_alloc<float>(hw.router_bias.size(), err);
        if (!d.router_bias) return false;
        NC_CUDA_CHECK(cudaMemcpy(d.router_bias, hw.router_bias.data(), hw.router_bias.size() * sizeof(float),
                                 cudaMemcpyHostToDevice));
        if (!up_bf16(hw.slot_pos, d.slot_pos) || !up_bf16(hw.lora_A, d.lora_A) ||
            !up_bf16(hw.lora_B, d.lora_B) || !up_bf16(hw.w_tree, d.w_tree)) return false;
        d.conf_w = std::move(hw.conf_w);
        d.conf_b = hw.conf_b;
        d.slab = std::move(hw.slab);
        d.exp_groups.resize(hw.experts.size());
        for (size_t i = 0; i < hw.experts.size(); ++i) {
            CpuExpertGroup cg;
            cg.fmt = ExpertFmt::MXFP4;
            cg.w1_qtype = NcQuantType::MXFP4_OCP;
            cg.w2_qtype = NcQuantType::MXFP4_OCP;
            cg.w1_packed = d.slab.data() + hw.experts[i].w1p;
            cg.w1_scale = d.slab.data() + hw.experts[i].w1s;
            cg.w2_packed = d.slab.data() + hw.experts[i].w2p;
            cg.w2_scale = d.slab.data() + hw.experts[i].w2s;
            d.exp_groups[i] = cg;
        }
        if (!up_bf16(hw.head, d.head)) return false;
        d.head_lin.qtype = NcQuantType::BF16;
        d.head_lin.bf16 = d.head;
        d.head_lin.N = 32768;
        d.head_lin.K = cfg.dim;
        d.head_lin.is_fp8 = false;
        {
            std::vector<__nv_bfloat16> ones((size_t)cfg.expert_latent_dim, __nv_bfloat16(1.0f));
            if (!up_bf16(ones, d.ones_lat)) return false;
        }
        d.ids32k = std::move(hw.ids32k);
        if (!alloc_dsa_cache(g, d.cache, cfg, opts, err)) return false;
        const size_t T = (size_t)std::min(opts.max_chunk, 2048);
        const int H = cfg.dim;
        auto alloc_b = [&](__nv_bfloat16*& p, size_t n) -> bool { p = g.dev_alloc<__nv_bfloat16>(n, err); return p != nullptr; };
        if (!alloc_b(d.pe, T * H) || !alloc_b(d.ph, T * H) || !alloc_b(d.pair, T * 2 * H)) return false;
        if (!alloc_b(d.u0, T * H) || !alloc_b(d.u1, T * H) || !alloc_b(d.out, T * H)) return false;
        if (!alloc_b(d.hid4, 4 * H) || !alloc_b(d.slot_off, 4 * H)) return false;
        if (!alloc_b(d.pair1, 2 * H) || !alloc_b(d.hlow, 4 * 64) || !alloc_b(d.delta, 4 * H)) return false;
        if (!alloc_b(d.qbuf, 4 * 64 + 64) || !alloc_b(d.cproj, 33 * 64) || !alloc_b(d.pall, (size_t)4 * 33 * 64)) return false;
        d.d_lg = g.dev_alloc<float>((size_t)4 * 32768, err);
        d.d_tp = g.dev_alloc<int32_t>(32, err);
        d.d_tv = g.dev_alloc<float>(32, err);
        d.d_pm = g.dev_alloc<float>(4, err);
        if (!d.d_lg || !d.d_tp || !d.d_tv || !d.d_pm) return false;
        if (const char* dc = std::getenv("STRATA_NC_DTP_DCUT")) d.dcut = std::strtof(dc, nullptr);
        d.loaded = true;
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[nc] DMTP-5 loaded: block + adapter + 512 experts (host slab %.2f GiB) + 32K head in %.1fs (dcut=%.3f)\n",
                     (double)d.slab.size() / 1073741824.0, secs, d.dcut);
        return true;
    }

    // DMTP-5 draft block forward (adapted from upstream ncx_dmtp.inc mtp_forward):
    // pairs (tok[i], hidden[i]) -> d.out [N, H]. slot_off (Pass 2 LoRA offsets) or nullptr.
    // commit=true advances the drafter KV position by N (prefill fill + Pass 1 + cache sync).
    // Routed experts run on the CPU pool from the host MXFP4 slab (zero VRAM); the draft
    // block is one layer, so per-call expert work is small next to the trunk verify.
    bool dmtp5_forward(GpuCtx& gl, const NcConfig& cfg, const int* tok, const __nv_bfloat16* hidden,
                       int N, const __nv_bfloat16* slot_off, bool commit, std::string& err) {
        auto& d = dmtp5;
        const int H = cfg.dim;
        constexpr int dtp_topk = 6;
        // The embedding buffer is also used by the last prefill tile and by
        // LoRA slot setup. Do not overwrite a pinned transfer still in flight.
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        stage_token_embeddings(tok, N, H, cfg.vocab_size, h_emb_stage);
        NC_CUDA_CHECK(cudaMemcpyAsync(d.u1, h_emb_stage, (size_t)N * H * 2, cudaMemcpyHostToDevice, gl.stream));
        nc_rmsnorm_bf16(d.u1, d.norm_e, d.pe, N, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(hidden, d.norm_h, d.ph, N, H, cfg.norm_eps, gl.stream);
        nc_concat_bf16(d.pe, d.ph, d.pair, N, H, gl.stream);
        nc_linear(gl.cublas, d.pair, d.linear, d.u0, N, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
        if (slot_off) nc_add_bf16(d.u0, slot_off, d.u0, (int64_t)N * H, gl.stream);
        nc_rmsnorm_bf16(d.u0, d.attn_norm, gl.d_normed, N, H, cfg.norm_eps, gl.stream);
        run_dsa_mixer(gl, d.dsa, d.cache, cfg, gl.d_normed, gl.d_mixer_out, d.pos, N);
        NC_CUDA_CHECK(cudaGetLastError());
        nc_rmsnorm_bf16(d.u0, d.sc_norm, gl.d_shortcut, N, H, cfg.norm_eps, gl.stream);
        nc_add_bf16(d.u0, gl.d_mixer_out, d.u1, (int64_t)N * H, gl.stream);
        nc_rmsnorm_bf16(d.u1, d.ffn_norm, gl.d_ffn_in, N, H, cfg.norm_eps, gl.stream);
        nc_linear_f32(gl.cublas, gl.d_shortcut, d.gate, gl.d_router_logits, N, gl.d_fp8_deq, gl.stream,
                      nullptr, gl.d_act_q8, gl.fp8_deq_elems);
        nc_moe_router_topk(gl.d_router_logits, d.router_bias, gl.d_topk_ids, gl.d_topk_wts,
                           N, 512, dtp_topk, cfg.routed_scale, cfg.router_bias_in_score_space, gl.stream);
        nc_linear(gl.cublas, gl.d_shortcut, d.down, gl.d_latent_in, N, gl.d_fp8_deq, gl.stream,
                  nullptr, gl.d_act_q8, gl.fp8_deq_elems);
        const int L = cfg.expert_latent_dim;
        {
            // Routed experts on the CPU pool: sync, copy topk+latent out, run, copy z back.
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            std::vector<int32_t> tids((size_t)N * dtp_topk);
            std::vector<float> twts((size_t)N * dtp_topk);
            NC_CUDA_CHECK(cudaMemcpy(tids.data(), gl.d_topk_ids, tids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(twts.data(), gl.d_topk_wts, twts.size() * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> latent_f((size_t)N * L), z_f((size_t)N * L, 0.0f);
            {
                std::vector<__nv_bfloat16> lb((size_t)N * L);
                NC_CUDA_CHECK(cudaMemcpy(lb.data(), gl.d_latent_in, lb.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                for (size_t i2 = 0; i2 < lb.size(); ++i2) {
                    uint16_t b = 0;
                    std::memcpy(&b, &lb[i2], 2);
                    const uint32_t u = (uint32_t)b << 16;
                    std::memcpy(&latent_f[i2], &u, 4);
                }
            }
            std::vector<CpuExpertGroup> groups;
            groups.reserve((size_t)N * dtp_topk);
            for (int e = 0; e < 512; ++e) {
                int rows2[8];
                float wts_[8];
                int cnt = 0;
                auto flush = [&]() {
                    if (cnt == 0) return;
                    CpuExpertGroup cg = d.exp_groups[(size_t)e];
                    cg.count = cnt;
                    for (int j2 = 0; j2 < cnt; ++j2) { cg.token_idx[j2] = rows2[j2]; cg.weight[j2] = wts_[j2]; }
                    groups.push_back(cg);
                    cnt = 0;
                };
                for (int r = 0; r < N; ++r) {
                    for (int k = 0; k < dtp_topk; ++k) {
                        if (tids[(size_t)r * dtp_topk + k] == e) {
                            rows2[cnt] = r;
                            wts_[cnt] = twts[(size_t)r * dtp_topk + k];
                            if (++cnt == 8) flush();
                        }
                    }
                }
                flush();
            }
            if (!groups.empty())
                cpu_pool->run_groups(groups.data(), (int)groups.size(), latent_f.data(), z_f.data(),
                                     N, L, cfg.expert_hidden_dim, cfg.clamp_scale);
            {
                std::vector<__nv_bfloat16> zb(z_f.size());
                for (size_t i2 = 0; i2 < z_f.size(); ++i2) zb[i2] = __float2bfloat16(z_f[i2]);
                NC_CUDA_CHECK(cudaMemcpyAsync(gl.d_latent_normed, zb.data(), zb.size() * sizeof(__nv_bfloat16),
                                              cudaMemcpyHostToDevice, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
            nc_rmsnorm_bf16(gl.d_latent_normed, d.ones_lat, gl.d_latent_in, N, L, cfg.norm_eps, gl.stream);
        }
        nc_linear(gl.cublas, gl.d_latent_in, d.up, gl.d_routed_out, N, gl.d_fp8_deq, gl.stream,
                  nullptr, gl.d_act_q8, gl.fp8_deq_elems);
        nc_linear(gl.cublas, gl.d_ffn_in, d.sh_w1, gl.d_shared_inter, N, gl.d_fp8_deq, gl.stream,
                  nullptr, gl.d_act_q8, gl.fp8_deq_elems);
        nc_clamped_relu2_inplace(gl.d_shared_inter, (int64_t)N * cfg.expert_hidden_dim, cfg.clamp_scale,
                                 gl.stream, nullptr, cfg.expert_hidden_dim);
        nc_linear(gl.cublas, gl.d_shared_inter, d.sh_w2, gl.d_shared_out, N, gl.d_fp8_deq, gl.stream,
                  nullptr, gl.d_act_q8, gl.fp8_deq_elems);
        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)N * H, gl.stream);
        nc_add_bf16(d.u1, gl.d_ffn_out, d.u0, (int64_t)N * H, gl.stream);
        nc_rmsnorm_bf16(d.u0, d.norm_out, d.out, N, H, cfg.norm_eps, gl.stream);
        if (commit) d.pos += N;
        NC_CUDA_CHECK(cudaGetLastError());
        return true;
    }
