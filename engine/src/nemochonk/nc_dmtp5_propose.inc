// Build proposals only. The target's step_mtp_impl owns verification and rollback.
bool NcEngine::draft_dmtp5(int last_token, int max_chain, std::vector<int>& chain, std::string& err) {
    auto& gl = impl_->gpus.back();
    auto& d = impl_->dmtp5;
    const int H = cfg_.dim;
    const int EOS = 2;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    // Pass 1: draft d0 from (last_token, saved_last_h); commit advances the drafter cache by 1.
    impl_->dmtp5_forward(gl, cfg_, &last_token, gl.d_saved_last_h, 1, nullptr, true);
    NC_CUDA_CHECK(cudaGetLastError());
    nc_linear_f32(gl.cublas, d.out, d.head_lin, d.d_lg, 1, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
    nc_top8_softmax(d.d_lg, 1, 32768, d.d_tp, d.d_tv, d.d_pm, gl.stream);
    int32_t tp1[8] = {};
    float pm1 = 0.0f;
    NC_CUDA_CHECK(cudaMemcpyAsync(tp1, d.d_tp, sizeof(tp1), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(&pm1, d.d_pm, sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
    if (unsigned(tp1[0]) >= d.ids32k.size()) { err = "DMTP-5: invalid first row"; return false; }
    const int d0 = d.ids32k[(size_t)tp1[0]];
    chain.push_back(d0);
    if (pm1 >= d.dcut && d0 != EOS && max_chain > 1 && opts_.max_ctx - d.pos >= 4) {
        // Pass 2: 4 parallel LoRA slots on (d0, h_prev).
        int d0x4[4] = {d0, d0, d0, d0};
        impl_->stage_token_embeddings(&d0, 1, H, cfg_.vocab_size, impl_->h_emb_stage);
        NC_CUDA_CHECK(cudaMemcpyAsync(d.u1, impl_->h_emb_stage, (size_t)H * 2, cudaMemcpyHostToDevice, gl.stream));
        nc_rmsnorm_bf16(d.u1, d.norm_e, d.pe, 1, H, cfg_.norm_eps, gl.stream);
        nc_rmsnorm_bf16(gl.d_saved_last_h, d.norm_h, d.ph, 1, H, cfg_.norm_eps, gl.stream);
        nc_concat_bf16(d.pe, d.ph, d.pair1, 1, H, gl.stream);
        nc_bf16_linear(gl.cublas, d.pair1, d.lora_A, d.hlow, 1, 256, 2 * H, gl.stream, nullptr);
        for (int s = 0; s < 4; ++s)
            nc_bf16_linear(gl.cublas, d.hlow + s * 64, d.lora_B + (size_t)s * H * 64, d.delta + (size_t)s * H, 1, H, 64, gl.stream, nullptr);
        nc_add_bf16(d.delta, d.slot_pos, d.slot_off, (int64_t)4 * H, gl.stream);
        for (int s = 0; s < 4; ++s)
            NC_CUDA_CHECK(cudaMemcpyAsync(d.hid4 + (size_t)s * H, gl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream));
        impl_->dmtp5_forward(gl, cfg_, d0x4, d.hid4, 4, d.slot_off, false);
        NC_CUDA_CHECK(cudaGetLastError());
        nc_linear_f32(gl.cublas, d.out, d.head_lin, d.d_lg, 4, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
        nc_top8_softmax(d.d_lg, 4, 32768, d.d_tp, d.d_tv, d.d_pm, gl.stream);
        int32_t tp4[32] = {};
        float tv4[32] = {}, pm4[4] = {};
        std::vector<uint16_t> hs((size_t)4 * H);
        NC_CUDA_CHECK(cudaMemcpyAsync(tp4, d.d_tp, sizeof(tp4), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(tv4, d.d_tv, sizeof(tv4), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(pm4, d.d_pm, sizeof(pm4), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(hs.data(), d.out, hs.size() * 2, cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        const int max_extra = std::min(4, max_chain - 1);
        int cand[4][8];
        float cval[4][8], p_top[4] = {};
        for (int s = 0; s < 4; ++s) {
            p_top[s] = pm4[s];
            for (int k = 0; k < 8; ++k) {
                // top_val carries raw logits (kernel contract); LiteTree adds its bilinear correction to them.
                cval[s][k] = tv4[s * 8 + k];
                if (unsigned(tp4[s * 8 + k]) >= d.ids32k.size()) { err = "DMTP-5: invalid slot row"; return false; }
                cand[s][k] = d.ids32k[(size_t)tp4[s * 8 + k]];
            }
        }
        int ids33[33];
        ids33[0] = d0;
        for (int s = 0; s < 4; ++s) for (int k = 0; k < 8; ++k) ids33[1 + 8 * s + k] = (s < max_extra) ? cand[s][k] : d0;
        impl_->stage_token_embeddings(ids33, 33, H, cfg_.vocab_size, impl_->h_emb_stage);
        NC_CUDA_CHECK(cudaMemcpyAsync(d.u1, impl_->h_emb_stage, (size_t)33 * H * 2, cudaMemcpyHostToDevice, gl.stream));
        nc_bf16_linear(gl.cublas, d.u1, d.w_tree, d.cproj, 33, 64, H, gl.stream, nullptr);
        for (int s = 0; s < 4; ++s) {
            nc_bf16_linear(gl.cublas, d.out + (size_t)s * H, d.w_tree + (size_t)s * 64 * H, d.qbuf + s * 64, 1, 64, H, gl.stream, nullptr);
            nc_bf16_linear(gl.cublas, d.u1, d.w_tree + (size_t)((s + 1) % 4) * 64 * H, d.pall + (size_t)s * 33 * 64, 33, 64, H, gl.stream, nullptr);
        }
        std::vector<uint16_t> cp(33 * 64), qb(4 * 64), pa((size_t)4 * 33 * 64);
        NC_CUDA_CHECK(cudaMemcpyAsync(cp.data(), d.cproj, cp.size() * 2, cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(qb.data(), d.qbuf, qb.size() * 2, cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(pa.data(), d.pall, pa.size() * 2, cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        auto bf2f = [](uint16_t b) {
            const uint32_t u = (uint32_t)b << 16;
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        };
        const float rs = 1.0f / std::sqrt(64.0f);
        float cum_conf = std::max(pm1, 0.5f);
        int prev_row = 0;
        for (int s = 0; s < max_extra; ++s) {
            float cl = d.conf_b;
            for (int i = 0; i < H; ++i) cl += d.conf_w[(size_t)i] * bf2f(hs[(size_t)s * H + i]);
            const float conf_s = 1.0f / (1.0f + std::exp(-cl));
            int best_k = 0;
            float best_v = -1e30f;
            for (int k = 0; k < 8; ++k) {
                float sc = 0.0f;
                for (int r = 0; r < 64; ++r) {
                    const float q = bf2f(qb[(size_t)s * 64 + r]);
                    const float pp = bf2f(pa[((size_t)s * 33 + prev_row) * 64 + r]);
                    const float silu_q = q / (1.0f + std::exp(-q));
                    sc += silu_q * (pp * rs) * bf2f(cp[(size_t)(1 + 8 * s + k) * 64 + r]);
                }
                sc *= rs;
                const float tot = cval[s][k] + sc;
                if (tot > best_v) { best_v = tot; best_k = k; }
            }
            const int best_c = cand[s][best_k];
            const float step_conf = 0.5f * conf_s + 0.5f * p_top[s];
            cum_conf *= std::max(step_conf, 0.35f);
            if (cum_conf < d.dcut && s > 0) break;
            chain.push_back(best_c);
            prev_row = 1 + 8 * s + best_k;
            if (best_c == EOS) break;
        }
    }
    return true;
}
