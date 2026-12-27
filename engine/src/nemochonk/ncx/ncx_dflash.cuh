#pragma once
// Included once, after CK. Keep the existing DF15 kernels, loader and selector;
// NCX supplies target embeddings, normalized taps, output head and verification.
#include "ncx_dflash.hpp"
#include "../nc_dflash2.cuh"

namespace ncx::df {

struct Snapshot {
    int end = 0; // byte count stops distinguishing positions once both rings wrap
    std::vector<uint8_t> bytes;
};

struct Runtime {
    using T = __nv_bfloat16;
    strata::nemochonk::NcDFlash2 model;
    History history;
    std::array<int, 4> layers{};
    int skip_to = 0;
    int committed = 0;

    bool load(const std::string& path, std::string& err) {
        namespace q4 = strata::nemochonk::df15_q4;
        const char* legacy = std::getenv("STRATA_NC_DF2_Q8");
        const auto mode = q4::parse(std::getenv("DF15_Q4"), std::getenv("DF14_Q8"), legacy);
        if (!mode.ok || mode.mode != q4::Mode::Q4Body || (legacy && std::strcmp(legacy, "0")) ||
            (std::getenv("STRATA_NC_DF2_GLOBAL") && std::strcmp(std::getenv("STRATA_NC_DF2_GLOBAL"), "1")) ||
            (std::getenv("STRATA_NC_DF2_SEL") && std::strcmp(std::getenv("STRATA_NC_DF2_SEL"), "1"))) {
            err = "requires DF15 Q4 body, global attention and the candidate selector";
            return false;
        }
        model.checked_host = true;
        if (!validate_dir(path, err) || !model.load(path, 0, err, global_window)) return false;
        CK(cudaStreamSynchronize(nullptr)); // loader uploads precede any nonblocking target stream
        if (model.release_failed || model.df15_q4_count != 35 || !model.has_selector || model.max_ingest_chunk != global_window ||
            model.layers.size() != 5 || model.layers.back().window != global_window) {
            err = "unexpected DFlash2 coverage or window";
            return false;
        }
        return true;
    }

    void reset() {
        history.clear(0);
        model.reset();
        skip_to = 0;
    }

    void begin(int reused, int prompt, bool text) {
        if (!text) history.clear(reused);
        else history.rewind(reused);
        model.kv_len = history.ready(reused) ? reused : 0;
        skip_to = text ? std::max(0, prompt - global_window) : max_context;
        committed = 0;
    }

    bool ready(int pos) const {
        return model.loaded && model.kv_len == pos && history.ready(pos);
    }

    // The block readout is the normalized input of the NEXT mixer. NCX
    // tracks sublayer ids, not mixer ordinals; the fifth tap is final_norm.
    int column(int lid) const {
        for (int i = 0; i < 4; ++i) if (layers[i] == lid) return i;
        return -1;
    }

    // Drop only a prefix of this batch. Small-T graph nodes always use
    // off=drop=0, with a fixed address independent of request and position.
    bool valid_capture(int off, int n, int drop) const {
        return off >= 0 && n > 0 && n <= max_context - off && drop >= 0 && drop <= max_context &&
               off + n - drop <= model.max_ingest_chunk;
    }
    void capture(int col, const T* rows, int off, int n, int drop, cudaStream_t stream) {
        if (col < 0) return;
        if (col >= 5 || !valid_capture(off, n, drop)) {
            std::fprintf(stderr, "[ncx] DFlash2: out-of-bounds tap batch\n");
            std::exit(5);
        }
        if (off + n <= drop) return;
        const int first = std::max(off, drop);
        const size_t width = size_t(model.H) * sizeof(T);
        T* dst = model.d_taps_chunk + (size_t(first - drop) * 5 + col) * model.H;
        CK(cudaMemcpy2DAsync(dst, 5 * width, rows + size_t(first - off) * model.H, width,
                             width, off + n - first, cudaMemcpyDeviceToDevice, stream));
    }

    // Called after a successful prefill batch or AFTER target rollback.
    // Forward's unaccepted rows can never evict a committed ring entry.
    void commit(int pos, int count, int drop, cudaStream_t stream) {
        const int end = pos + count;
        if (end <= skip_to) {
            history.clear(end);
            model.reset();
            return;
        }
        const int from = std::max(pos, skip_to);
        if (from > pos) history.clear(from);
        const int offset = from - pos - drop;
        if (offset < 0 || count - drop > model.max_ingest_chunk || !history.append(from, end - from)) {
            std::fprintf(stderr, "[ncx] DFlash2: noncontiguous committed taps at %d (%d rows)\n", pos, count);
            std::exit(5);
        }
        model.ingest(end - from, from, stream, model.d_taps_chunk + size_t(offset) * 5 * model.H);
        CK(cudaGetLastError());
        committed += end - from;
    }

    // A single optional raw ring image per parked conversation. Saving and
    // restoring in physical slot order also preserves wrapped rings. Do not
    // copy unwritten slots from short sequences.
    void save(Snapshot& image, int pos, cudaStream_t stream) const {
        image.end = 0;
        auto& bytes = image.bytes;
        bytes.clear();
        if (!ready(pos)) return;
        bytes.resize(snapshot_bytes(pos));
        size_t offset = 0;
        for (const auto& layer : model.layers) {
            const size_t n = size_t(std::min(pos, layer.window)) * model.kv_dim * sizeof(T);
            for (auto p : {layer.k_ring, layer.v_ring}) {
                CK(cudaMemcpyAsync(bytes.data() + offset, p, n, cudaMemcpyDeviceToHost, stream));
                offset += n;
            }
        }
        CK(cudaStreamSynchronize(stream));
        image.end = pos;
    }

    bool restore(const Snapshot& image, int pos, cudaStream_t stream) {
        reset();
        const auto& bytes = image.bytes;
        if (pos < 1 || pos > max_context || image.end != pos || bytes.size() != snapshot_bytes(pos)) return false;
        size_t offset = 0;
        for (auto& layer : model.layers) {
            const size_t n = size_t(std::min(pos, layer.window)) * model.kv_dim * sizeof(T);
            for (auto p : {layer.k_ring, layer.v_ring}) {
                CK(cudaMemcpyAsync(p, bytes.data() + offset, n, cudaMemcpyHostToDevice, stream));
                offset += n;
            }
        }
        CK(cudaStreamSynchronize(stream));
        model.kv_len = pos;
        return history.append(0, pos);
    }

    // Original NcEngine::draft_dflash2 proposal, with NCX target callbacks.
    // Neither callback advances target state. Never use selector confidence
    // to sample, accept or emit a token.
    template<class Embed, class Head>
    bool propose(int pos, int pending, int depth, Embed embed, Head head, int32_t* out,
                 std::vector<int>& ids, cudaStream_t stream) {
        using namespace strata::nemochonk;
        constexpr int vocab = 262144;
        ids.clear();
        if (!ready(pos) || pending < 0 || pending >= vocab || pending == 2 || pending == model.mask_token_id ||
            depth < 1 || depth > max_depth || depth >= max_context - pos) return false;
        int block[16];
        block[0] = pending;
        std::fill(block + 1, block + 16, model.mask_token_id);
        CK(cudaMemcpyAsync(model.d_x, embed(block), size_t(16) * model.H * sizeof(T), cudaMemcpyDeviceToDevice, stream));
        model.set_pos(pos, stream);
        model.draft_body(stream);
        auto* h = model.d_h_out + model.H;
        const float* logits = head(h, depth);
        model.gemm_bf16(model.sel_hproj, h, model.d_sel_g, model.selector_rank, depth, model.H, stream);
        k_df2_top32_tail<<<depth, 1024, 0, stream>>>(logits, vocab, model.d_cand_ids, model.d_cand_vals, model.d_tail_ml);
        k_df2_bilinear_select<<<1, 1024, 0, stream>>>(pending, depth, vocab, model.selector_rank,
            model.d_cand_ids, model.d_cand_vals, model.d_tail_ml, model.d_sel_g, model.sel_pred, model.sel_succ, out, model.d_prob);
        CK(cudaGetLastError());
        ids.resize(depth);
        CK(cudaMemcpyAsync(ids.data(), out, depth * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        if (std::any_of(ids.begin(), ids.end(), [](int id) { return id < 0 || id >= 262144; })) {
            std::fprintf(stderr, "[ncx] DFlash2: invalid draft id\n");
            std::exit(5);
        }
        return true;
    }
};
}  // namespace ncx::df
