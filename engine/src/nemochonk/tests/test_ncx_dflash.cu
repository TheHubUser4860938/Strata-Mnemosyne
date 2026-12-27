// Focused CUDA check. Supply a locally installed, packed Nano Code DF15 directory.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cuda_runtime.h>
#define CK(x) assert((x) == cudaSuccess)
#include "ncx/ncx_dflash.cuh"

int main(int argc, char** argv) {
    if (argc != 2) return 77;
    CK(cudaSetDevice(0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    ncx::df::Runtime d;
    std::string err;
    if (!d.load(argv[1], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    // A failed library call must not silently feed an old scratch buffer
    // into the proposal. Exercise the parked branch's status adapter.
    bool refused = false;
    try { d.model.host_status(CUBLAS_STATUS_INVALID_VALUE, "fixture"); }
    catch (const std::runtime_error&) { refused = true; }
    assert(refused && !d.model.release_failed);
    constexpr int H = 3072, V = 262144;
    using T = __nv_bfloat16;
    std::vector<T> input(16 * H), staged(6 * 5 * H);
    for (size_t i = 0; i < input.size(); ++i) input[i] = __float2bfloat16(float(1 + (i / H)) / 32);
    T* dev;
    CK(cudaMalloc(&dev, input.size() * sizeof(T)));
    CK(cudaMemcpyAsync(dev, input.data(), input.size() * sizeof(T), cudaMemcpyHostToDevice, st));

    // Two discontiguous chunks arrive layer-major. Drop the first two rows.
    for (int col = 0; col < 5; ++col) {
        d.capture(col, dev + col * H, 0, 3, 2, st);
        d.capture(col, dev + (col + 3) * H, 3, 5, 2, st);
    }
    CK(cudaMemcpyAsync(staged.data(), d.model.d_taps_chunk, staged.size() * sizeof(T), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    for (int r = 0; r < 6; ++r)
        for (int col = 0; col < 5; ++col)
            assert(!std::memcmp(staged.data() + (5 * r + col) * H, input.data() + (r + col + 2) * H, H * sizeof(T)));
    d.begin(0, 6, true);
    d.commit(0, 6, 0, st);
    assert(d.ready(6) && !d.ready(5));
    ncx::df::Snapshot saved, again;
    d.save(saved, 6, st);
    assert(saved.bytes.size() == 6 * 5 * 4096 && saved.end == 6);

    // Ordinary small-T captures replay to fixed addresses. The commit length is
    // a host decision *after* graph replay, not embedded in the graph.
    cudaGraph_t graph;
    cudaGraphExec_t instance;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int col = 0; col < 5; ++col) d.capture(col, dev + col * H, 0, 6, 0, st);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&instance, graph, 0));
    for (int n = 1; n <= 6; ++n) {
        std::rotate(input.begin(), input.begin() + H, input.end());
        CK(cudaMemcpyAsync(dev, input.data(), input.size() * sizeof(T), cudaMemcpyHostToDevice, st));
        CK(cudaGraphLaunch(instance, st));
        d.commit(6, n, 0, st);
        assert(d.ready(6 + n) && !d.ready(7 + n));
        ncx::df::Snapshot replay;
        d.save(replay, 6 + n, st);
        d.reset();
        assert(!d.ready(6));
        assert(d.restore(saved, 6, st));
        for (int col = 0; col < 5; ++col) d.capture(col, dev + col * H, 0, n, 0, st);
        d.commit(6, n, 0, st);
        d.save(again, 6 + n, st);
        assert(again.bytes == replay.bytes);
        assert(d.restore(saved, 6, st));
        d.save(again, 6, st);
        assert(saved.bytes == again.bytes);
    }
    CK(cudaGraphExecDestroy(instance));
    CK(cudaGraphDestroy(graph));
    auto invalid = saved;
    invalid.bytes.pop_back();
    assert(!d.restore(invalid, 6, st) && !d.ready(6));
    assert(d.restore(saved, 6, st));
    d.begin(5, 7, true);
    assert(d.ready(5));
    d.commit(5, 2, 0, st);

    // Fixed logits stand in for the target's own head. Verify all five depths
    // including the 1-row tail and that row zero is the pending token, not a draft.
    int32_t* out;
    float* logits;
    CK(cudaMalloc(&out, 8 * sizeof(int32_t)));
    CK(cudaMalloc(&logits, 5 * V * sizeof(float)));
    std::vector<float> host(5 * V);
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < V; ++j) host[i * V + j] = -float(j) * 1e-4f;
        host[i * V + 100 + i] = 10000.f;
    }
    CK(cudaMemcpyAsync(logits, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    auto embed = [&](const int* block) {
        assert(block[0] == 55);
        for (int j = 1; j < 16; ++j) assert(block[j] == 999);
        return dev;
    };
    auto head = [&](const T* rows, int depth) {
        assert(rows == d.model.d_h_out + H && depth > 0 && depth <= 5);
        return logits;
    };
    std::vector<int> ids;
    for (int depth = 1; depth <= 5; ++depth) {
        assert(d.propose(7, 55, depth, embed, head, out, ids, st));
        assert(ids.size() == size_t(depth));
        for (int i = 0; i < depth; ++i) assert(ids[i] == 100 + i);
    }
    assert(!d.propose(6, 55, 2, embed, head, out, ids, st) && ids.empty());
    assert(!d.propose(7, 55, 6, embed, head, out, ids, st));
    assert(!d.propose(7, 999, 1, embed, head, out, ids, st));
    d.begin(7, 10, false);
    d.commit(7, 3, 0, st);
    assert(!d.ready(10));

    // Layer-major 32K super-batch. Retain only its last 16K, in four
    // 4096-row chunks larger than the 2048-row ingest tile. Check real
    // physical wraps, including a rejected suffix, without a target model.
    constexpr int W = ncx::df::global_window;
    assert(!d.valid_capture(0, W + 1, 0) && d.valid_capture(0, W + 1, 1));
    assert(!d.valid_capture(2 * W - 1, 2, W));
    T* chunk;
    CK(cudaMalloc(&chunk, size_t(4096) * H * sizeof(T)));
    d.reset();
    d.begin(0, 2 * W, true);
    for (int off = 0; off < 2 * W; off += 4096) {
        CK(cudaMemsetAsync(chunk, 0x3b + off / W, size_t(4096) * H * sizeof(T), st));
        for (int col = 0; col < 5; ++col) d.capture(col, chunk, off, 4096, W, st);
    }
    d.commit(0, 2 * W, W, st);
    assert(d.ready(2 * W) && d.committed == W);
    d.save(saved, 2 * W, st);
    d.reset();
    d.begin(0, 2 * W, true);
    d.commit(0, W, W, st);
    for (int pos = W; pos < 2 * W; pos += 2048) d.commit(pos, 2048, 0, st);
    d.save(again, 2 * W, st);
    assert(saved.bytes == again.bytes && saved.bytes.size() == (128u << 20));
    for (int col = 0; col < 5; ++col) d.capture(col, dev + col * H, 0, 6, 0, st);
    d.commit(2 * W, 1, 0, st);
    d.save(again, 2 * W + 1, st);
    assert(again.bytes != saved.bytes && again.bytes.size() == saved.bytes.size());
    size_t at = 0;
    for (int layer = 0; layer < 5; ++layer) for (int plane = 0; plane < 2; ++plane) {
        const size_t bytes = size_t(layer == 4 ? W : 4096) * 2048;
        assert(std::memcmp(saved.bytes.data() + at, again.bytes.data() + at, 2048));
        assert(!std::memcmp(saved.bytes.data() + at + 2048, again.bytes.data() + at + 2048, bytes - 2048));
        at += bytes;
    }
    assert(!d.restore(again, 2 * W, st)); // identical byte count, wrong end
    assert(d.restore(again, 2 * W + 1, st));
    d.begin(2 * W, 2 * W + 1, true);
    assert(!d.ready(2 * W));
    d.commit(2 * W, 1, 0, st);
    assert(d.ready(2 * W + 1));
    assert(d.propose(2 * W + 1, 55, 1, embed, head, out, ids, st) && ids[0] == 100);
    CK(cudaFree(chunk));
    CK(cudaStreamSynchronize(st));
    CK(cudaFree(out));
    CK(cudaFree(logits));
    CK(cudaFree(dev));
    CK(cudaStreamDestroy(st));
    std::printf("DF15: layout, 32K layer-major taps, graph replay, 6 commit lengths, 5 proposal depths, wrapped restore and stale rejection passed\n");
}
