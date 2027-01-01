// engine/src/nemochonk/nc_main.cpp - `strata-nemochonk` native Strata CLI, benchmark runner, and --serve protocol.
#include "nc_config.hpp"
#include "nc_engine.hpp"
#include "nc_ram_cache.hpp"
#ifdef NC_HAVE_ZSTD
#include "ncx_pack.hpp"
#include "nc_dmtp5_codecs.hpp"
#include "nc_cpu_mxfp4.hpp"
#include <random>
#endif
#include "nc_tekken.hpp"
#include "nc_http_server.hpp"
#include "nc_sampling.hpp"
#ifdef NEMOCHONK_FULL
#include "nc_snapshot_store.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef NEMOCHONK_VERSION
#define NEMOCHONK_VERSION "0.1.83"
#endif

using namespace strata::nemochonk;

namespace {

bool parse_i32_safe(const std::string& s, int& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX) return false;
    out = (int)v;
    return true;
}

bool parse_u64_safe(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE) return false;
    out = (uint64_t)v;
    return true;
}

bool parse_f32_safe(const std::string& s, float& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    float v = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
    out = v;
    return true;
}

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        int v = 0;
        if (!item.empty() && parse_i32_safe(item, v)) out.push_back(v);
    }
    return out;
}

bool parse_csv_ints_strict(const std::string& s, std::vector<int>& out) {
    out.clear();
    if (s.empty()) return false;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        int v = 0;
        if (!parse_i32_safe(item, v)) return false;
        out.push_back(v);
    }
    return !out.empty();
}

// Shared with MTP speculative sampling (nc_sampling.hpp), so both draw from exactly the same distribution.
int sample_logits(const std::vector<float>& logits, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    return nc_sample_logits(logits.data(), (int)logits.size(), NcSamplingParams{temp, top_p, min_p, top_k}, rng);
}

void print_usage() {
    std::fprintf(stderr,
        "strata-nemochonk %s - Native Strata engine for Mistral 5 NemoChonk (Nano-95B & Flash-422B)\n\n"
        "Usage:\n"
        "  strata-nemochonk --info --model DIR\n"
        "  strata-nemochonk --model DIR (--chat TEXT | --prompt TEXT | --ids 1,2,3) [--gen N] [options]\n"
        "  strata-nemochonk --model DIR --bench [--pp 512,2048,4096] [--tg 128] [--repeats 1] [options]\n"
        "  strata-nemochonk --model DIR --serve [options]\n"
        "  strata-nemochonk --model DIR --port 8080 [--host 127.0.0.1] [options]\n\n"
        "Options:\n"
        "  --model PATH           HF safetensors directory OR GGUF file/directory (auto-detected, native Strata)\n"
        "  --chat TEXT            User message formatted with Mistral v15 chat + reasoning template\n"
        "  --system TEXT          Optional system prompt for --chat\n"
        "  --reasoning EFFORT     low | high | max | none (default: low)\n"
        "  --prompt TEXT          Raw text prompt (BOS + BPE, no chat tags)\n"
        "  --ids CSV              Comma-separated token IDs\n"
        "  --gen N                Max tokens to generate (default: 128)\n"
        "  --gpus N               Number of GPUs (1 or 2, default: 1)\n"
        "  --gpu-ids CSV          Explicit CUDA device IDs (e.g. 0 or 0,1)\n"
        "  --peer-device ID       Asymmetric Peer Experts GPU (requires --gpus 1)\n"
        "  --peer-direct 0|1      Direct hardware PCIe flag signaling for --peer-device (or STRATA_PEER_DIRECT_SIGNAL=1)\n"
        "  --peer-auto 0|1        Peer-Direct: measure both host links at start and make the card on the faster link the\n"
        "                         primary when both cards are alike (default 0: the order given is used)\n"
        "  --split B              Block split index for 2-GPU pipeline (default: auto=21)\n"
        "  --ctx N                Max KV context length (default: 8192)\n"
        "  --chunk N              Prefill chunk size (default: 0 = auto 256..4096)\n"
        "  --vram-experts-gb F    Cap VRAM expert cache per GPU in GiB (-1 = auto fill)\n"
        "  --vram-reserve-gb F    VRAM headroom per GPU in GiB (default: 0.375)\n"
        "  --elastic 0|1          Enable CUDA VMM elastic KV <-> experts VRAM borrowing (default: 0)\n"
        "  --kv-init N            Initial mapped KV tokens when --elastic 1 (default: 4096)\n"
        "  --kv-resident N        KV streaming: first N tokens K/V stay device-resident, beyond N host-backed pinned RAM; combine with --elastic 1 to also borrow expert VRAM for the resident slice (default: 0 = all device)\n"
        "  --conversation-cache-mib N   RAM parking budget (eligible Ada Nano: 512, otherwise 0; 0 disables)\n"
        "  --conversation-cache-slots N  Maximum parked snapshots (Ada Nano: 2, otherwise 4)\n"
        "  --conversation-cache-min-tokens N  Minimum length to park (Ada Nano: 16, otherwise 1024)\n"
        "  --conversation-cache-spill-mib N  Disk budget for evicted snapshots beside the model (0 = none)\n"
        "  --kv bf16|q8_0|q4_0    DSA K/V cache quantization format (default: bf16)\n"
        "  --promote N            Dynamic LRU expert promotion threshold in decode (default: 3, 0 = off)\n"
        "  --expert-profile P     Hot-expert preload profile: auto | off | PATH (default: auto)\n"
        "  --overlap 0|1          Shortcut MoE CPU/GPU overlap (default: 1)\n"
        "  --cpu-threads N        AVX2 CPU cold-expert threads (default: auto)\n"
        "  --temp F               Sampling temperature (default: 0.0 greedy; recommended: 1.0)\n"
        "  --top-p F              Top-p nucleus sampling (default: 1.0)\n"
        "  --min-p F              Min-p threshold (default: 0.005)\n"
        "  --top-k N              Top-k cutoff (default: 0 = off)\n"
        "  --seed N               RNG seed (default: 42)\n"
        "  --mtp 0|1              Enable MTP speculative head (default: 0)\n"
        "  --mtp-dir PATH         External Safetensors dir or GGUF file supplying MTP head\n"
        "  --mtp-gguf PATH        Alias for --mtp-dir when supplying an MTP GGUF file\n"
        "  --mtp-depth K          MTP draft depth 1..5 (default: 3)\n"
#ifdef NEMOCHONK_FULL
        "  --dflash2 DIR|off      Local Nano Code drafter (default: auto, Q4 body; off disables discovery)\n"
        "  --df-adaptive          Pick DFlash2 depth using measured draft and verify times\n"
        "  --df-copy-first        Try an unambiguous 8-token prompt match first (depth 5)\n"
        "  --dmtp5 PACK           Native DMTP-5 .strata drafter; --dmtp5-head DIR for the 32K sidecars\n"
        "                         Neural proposals are greedy-only. Use --chunk 2048 --mtp-depth 5 --cuda-graph 0.\n"
        "  --snapshot-dir DIR --snapshot-mib N  Private 0700 directory for --serve SAVE/RESTORE/ERASE slots\n"
#endif
        "  --mtp-adaptive 0|1     Dynamically adapt MTP depth to acceptance EMA (default: 1)\n"
        "  --cuda-graph 0|1       Decode / verify (T <= 6): replay each GDP block's segment as one CUDA graph instead of\n"
        "                         ~20 kernel launches (default 0, or STRATA_NC_CUDA_GRAPH=1); a segment that cannot be\n"
        "                         captured runs as before\n"
        "  --mtp-sample 0|1       Use MTP drafts for --temp > 0 too, via exact speculative sampling (default: 1)\n"
        "  --mmproj PATH          Pixtral GGUF vision projector (mmproj-q8_0.gguf)\n"
        "  --image PATH           Image file to attach to --chat (requires --mmproj)\n"
        "  --lookup N             N-gram / suffix lookup min match (0 = off, 3 = recommended)\n"
        "  --lookup-max-t N       Max suffix lookup draft tokens 1..5 (default: 5)\n"
        "  --dump-taps DIR        Dump FP32 layer taps & top-32 logits for parity verification\n"
        "  --bench                Run official pp/tg benchmark sweep\n"
        "  --pp CSV               Prefill lengths for --bench (default: 512,2048)\n"
        "  --tg N                 Decode tokens for --bench (default: 128)\n"
        "  --repeats N            Benchmark repeats (default: 1)\n"
        "  --serve                Run Strata engine line protocol (stdin/stdout)\n"
        "  --port N               Run OpenAI-compatible HTTP+SSE server on port N (Strata Web UI & bench)\n"
        "  --host ADDR            Bind address for --port server (default: 127.0.0.1)\n"
        "  --served-model-name S  Model ID advertised by /v1/models (default: basename of --model)\n"
        "  --version              Print version\n",
        NEMOCHONK_VERSION);
}

int run_info(const std::string& model_dir) {
    NcConfig cfg;
    std::string err;
    size_t n_shards = 0, n_tensors = 0;
    const bool is_gguf = NcGgufDir::is_gguf_path(model_dir);
    if (is_gguf) {
        NcGgufDir gguf;
        if (!gguf.open(model_dir, err) || !parse_nc_config_from_gguf(gguf, cfg, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        n_shards = gguf.shard_paths().size();
        n_tensors = gguf.tensors().size();
    } else {
        if (!parse_nc_config(model_dir + "/params.json", cfg, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        SafetensorsDir st;
        if (!st.open(model_dir, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        n_shards = st.shard_paths.size();
        n_tensors = st.tensors.size();
    }
    std::printf("architecture:       MistralLarge5 / NemoChonk\n");
    std::printf("format:             %s (%zu shard(s), %zu tensors)\n",
                is_gguf ? "Native GGUF (native Strata)" : "Safetensors", n_shards, n_tensors);
    std::printf("sublayers:          %d -> %d fused blocks (%d GDP, %d DSA, %d MoE, %d Dense)\n",
                cfg.n_sublayers, cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_dsa_layers,
                cfg.num_moe_layers, cfg.num_dense_layers);
    std::printf("hidden_dim:         %d (dense_ffn=%d, vocab=%d)\n", cfg.dim, cfg.hidden_dim, cfg.vocab_size);
    std::printf("wide_residual:      %d streams (max_forget=%.3f)\n", cfg.num_residuals, cfg.wide_max_forget);
    std::printf("gdp:                heads=%d, qk_dim=%d, v_dim=%d, conv_k=%d, householder=%d\n",
                cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim, cfg.gdp_conv_kernel, cfg.gdp_num_householder);
    std::printf("dsa_mqa:            q_heads=%d, kv_heads=%d, head_dim=%d, NoPE, topk=%d, idx_heads=%d, idx_dim=%d\n",
                cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.dsa_topk, cfg.dsa_n_heads, cfg.dsa_head_dim);
    std::printf("latent_shortcut_moe: experts=%d, topk=%d, latent=%d, inter=%d, scale=%.2f, clamp=%.1f\n",
                cfg.num_experts, cfg.num_experts_per_tok, cfg.expert_latent_dim, cfg.expert_hidden_dim,
                cfg.routed_scale, cfg.clamp_scale);
    std::printf("mtp:                %s (depth=%d, layers=%d, is_moe=%d, shortcut=%d)\n",
                cfg.has_mtp ? "present" : "none", cfg.mtp_depth, cfg.mtp_n_layers, (int)cfg.mtp_is_moe, (int)cfg.mtp_shortcut_moe);
    return 0;
}

int run_serve(NcEngine& eng, const NcEngineOpts& opts) {
#ifdef NEMOCHONK_FULL
    nc_full::SnapshotStore disk;
    if (opts.snapshot_budget) {
        std::string reason;
        if (!disk.open(opts.snapshot_dir, opts.snapshot_budget, reason)) {
            std::fprintf(stderr, "ERROR: %s\n", reason.c_str());
            return 1;
        }
    }
#endif
    const auto& cfg = eng.config();
    const auto& pl  = eng.placement();
    const int total_gpu_experts = pl.total_vram_experts + pl.total_peer_experts;
    double total_expert_vram_gib = pl.peer_expert_vram_gib;
    for (double g : pl.expert_vram_gib) total_expert_vram_gib += g;
    const int expert_cache_mib = (int)std::llround(total_expert_vram_gib * 1024.0);
    std::printf("INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus=%d blocks=%d vocab=%d chunk=%d "
                "vram_experts=%d/%d expert_slots=%d experts=%d expert_cache_mib=%d mtp=%d images=%d "
                "conversation_cache_mib=%lld conversation_cache_slots=%d\n",
                pl.num_gpus, cfg.num_blocks(), cfg.vocab_size, eng.max_chunk(),
                total_gpu_experts, pl.total_moe_experts,
                total_gpu_experts, pl.total_moe_experts, expert_cache_mib,
                (int)pl.mtp_loaded, (int)eng.has_mmproj(),
                (long long)opts.conv_cache_mib, opts.conv_cache_slots);
    std::printf("READY %d stop hold\n", eng.max_ctx());
    std::fflush(stdout);

    struct ServeCmd {
        uint64_t seq = 0;
        std::string line;
    };
    struct ServeStdinQueue {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<ServeCmd> cmds;
        bool eof = false;
        std::atomic<uint64_t> gen_seq{0};
        std::atomic<uint64_t> stop_seq{0};
        std::atomic<bool> stop_requested{false};
        std::atomic<bool> quit_requested{false};
    } sq;

    std::thread stdin_thread([&sq]() {
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") {
                const uint64_t cur = sq.gen_seq.load(std::memory_order_acquire);
                sq.stop_seq.store(cur, std::memory_order_release);
                sq.stop_requested.store(true, std::memory_order_release);
                continue;
            }
            if (ln == "QUIT" || ln == "EXIT") {
                const uint64_t cur = sq.gen_seq.load(std::memory_order_acquire);
                sq.stop_seq.store(cur, std::memory_order_release);
                sq.stop_requested.store(true, std::memory_order_release);
                sq.quit_requested.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(sq.mu);
                    sq.cmds.push_back({0, std::move(ln)});
                }
                sq.cv.notify_one();
                break;
            }
            uint64_t seq = 0;
            if (ln.rfind("GEN ", 0) == 0) {
                seq = sq.gen_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
            }
            {
                std::lock_guard<std::mutex> lk(sq.mu);
                sq.cmds.push_back({seq, std::move(ln)});
            }
            sq.cv.notify_one();
        }
        {
            std::lock_guard<std::mutex> lk(sq.mu);
            sq.eof = true;
        }
        sq.cv.notify_all();
    });

    // Conversation cache: parked full-state snapshots (RAM ring + optional disk spill), restored
    // when a later GEN's prompt starts with a parked conversation's tokens. SAVE/RESTORE (the serve
    // slot commands) serialize the same bytes to/from a file.
    struct ParkedSnap { std::vector<int> tokens; std::vector<uint8_t> bytes; };
    struct SpillEntry { std::filesystem::path path; std::vector<int> tokens; size_t bytes = 0; };
    std::deque<ParkedSnap> conv_ring;
    size_t conv_ring_bytes = 0;
    std::deque<SpillEntry> spill_index;
    size_t spill_bytes = 0;
    const size_t conv_budget = (size_t)std::max<int64_t>(0, opts.conv_cache_mib) * 1024 * 1024;
    const size_t spill_budget = (size_t)std::max<int64_t>(0, opts.conv_cache_spill_mib) * 1024 * 1024;
    const bool ram_only = pl.ram_cache;
    const char* profile = std::getenv("STRATA_NC_PROFILE");
    const bool report_dispatch = profile && std::strcmp(profile, "1") == 0;
    ram_cache::Ring ram(conv_budget, opts.conv_cache_slots);
    std::filesystem::path spill_dir;
    if (spill_budget > 0) {
        std::error_code ec;
        std::filesystem::path base = std::filesystem::path(opts.model_dir).parent_path();
        spill_dir = (base.empty() ? std::filesystem::path(".") : base) / ".nc-conv-spill";
        std::filesystem::create_directories(spill_dir, ec);
    }
    auto serr_line = [&](const char* kind, const std::string& msg) {
        std::string m = msg;
        for (char& ch : m) if (ch == '\n' || ch == '\r') ch = ' ';
        std::printf("SERR %s 0 %s\n", kind, m.c_str());
        std::fflush(stdout);
    };
    auto write_spill = [&](ParkedSnap& snap) {
        if (spill_budget == 0 || spill_dir.empty() || snap.bytes.size() > spill_budget) return;
        uint64_t h = 1469598103934665603ull;
        for (int t : snap.tokens) { h ^= (uint64_t)(uint32_t)t + 0x9e3779b97f4a7c15ull; h *= 1099511628211ull; }
        char name[64];
        std::snprintf(name, sizeof(name), "spill-%llu-%zu.bin", (unsigned long long)h, snap.bytes.size());
        std::filesystem::path fp = spill_dir / name;
        FILE* f = std::fopen(fp.c_str(), "wb");
        if (!f) return;
        const bool ok = std::fwrite(snap.bytes.data(), 1, snap.bytes.size(), f) == snap.bytes.size();
        std::fclose(f);
        if (!ok) { std::error_code ec; std::filesystem::remove(fp, ec); return; }
        spill_index.push_back({fp, snap.tokens, snap.bytes.size()});
        spill_bytes += snap.bytes.size();
        while (spill_bytes > spill_budget && !spill_index.empty()) {
            auto old = spill_index.front();
            spill_index.pop_front();
            std::error_code ec;
            std::filesystem::remove(old.path, ec);
            spill_bytes -= old.bytes;
        }
    };
    // Park/restore are reported on stderr in the format terminal/serve's
    // ConversationCacheView parses ("strata serve: conversation cache: ...");
    // previously this was silent, so the Monitor always showed 0 parked.
    auto switch_ram = [&](const std::vector<int>& ids) {
        std::string why;
        ram_cache::Snapshot outgoing;
        const int pos = eng.cur_pos();
        bool captured = false;
        if (pos > 0 && pos >= opts.conv_cache_min_tokens) {
            captured = eng.capture_ram(outgoing, conv_budget, why);
            if (captured && report_dispatch)
                std::fprintf(stderr, "[nc] ram capture tokens=%d shared_checkpoints=%zu\n", pos, outgoing.ref_count());
            if (!captured) std::fprintf(stderr, "strata serve: conversation cache: skip parking (%s)\n", why.c_str());
        }
        const size_t hit = ram.restore(ids, [&](const ram_cache::Snapshot& s) {
            return eng.restore_ram(s, why);
        });
        auto report = [&](const char* operation, size_t tokens) {
            std::fprintf(stderr, "strata serve: conversation cache: %s %zu tokens parked=%zu bytes=%zu evictions=%zu\n",
                         operation, tokens, ram.size(), ram.used(), ram.evictions());
        };
        if (hit) report("restored", hit);
        if (captured) {
            if (ram.park(std::move(outgoing))) report("parked", pos);
            else std::fprintf(stderr, "strata serve: conversation cache: skip parking (snapshot larger than cache budget)\n");
        }
        std::fflush(stderr);
    };
    auto park_current = [&]() {
        auto skip = [&](const char* why) {
            std::fprintf(stderr, "strata serve: conversation cache: skip parking (%s)\n", why);
            std::fflush(stderr);
        };
        if (conv_budget == 0 || opts.conv_cache_slots <= 0) return;
        if (eng.cur_pos() < opts.conv_cache_min_tokens || eng.cur_pos() <= 0) return;
        std::vector<uint8_t> bytes;
        std::string perr;
        if (!eng.serialize_state(bytes, perr)) { skip(perr.c_str()); return; }
        if (bytes.size() > conv_budget) { skip("snapshot larger than cache budget"); return; }
        while (!conv_ring.empty() &&
               ((int)conv_ring.size() >= opts.conv_cache_slots || conv_ring_bytes + bytes.size() > conv_budget)) {
            auto& old = conv_ring.front();
            conv_ring_bytes -= old.bytes.size();
            write_spill(old);
            conv_ring.pop_front();
        }
        if ((int)conv_ring.size() >= opts.conv_cache_slots || conv_ring_bytes + bytes.size() > conv_budget) {
            skip("cache full");
            return;
        }
        const int parked_pos = eng.cur_pos();
        conv_ring_bytes += bytes.size();
        conv_ring.push_back({eng.active_tokens(), std::move(bytes)});
        std::fprintf(stderr,
                     "strata serve: conversation cache: parked %d tokens parked=%zu bytes=%zu evictions=0\n",
                     parked_pos, conv_ring.size(), conv_ring_bytes);
        std::fflush(stderr);
    };
    auto tokens_prefix_of = [](const std::vector<int>& pre, const std::vector<int>& ids) -> bool {
        return pre.size() <= ids.size() && std::equal(pre.begin(), pre.end(), ids.begin());
    };
    auto restore_for = [&](const std::vector<int>& ids) -> bool {
        std::string rerr;
        for (size_t i = conv_ring.size(); i-- > 0;) {
            if (!tokens_prefix_of(conv_ring[i].tokens, ids)) continue;
            if (eng.deserialize_state(conv_ring[i].bytes.data(), conv_ring[i].bytes.size(), rerr)) {
                const int restored_pos = (int)conv_ring[i].tokens.size();
                conv_ring_bytes -= conv_ring[i].bytes.size();
                conv_ring.erase(conv_ring.begin() + (long)i);
                std::fprintf(stderr,
                             "strata serve: conversation cache: restored %d tokens parked=%zu bytes=%zu evictions=0\n",
                             restored_pos, conv_ring.size(), conv_ring_bytes);
                std::fflush(stderr);
                return true;
            }
        }
        for (size_t i = spill_index.size(); i-- > 0;) {
            auto& e = spill_index[i];
            if (!tokens_prefix_of(e.tokens, ids)) continue;
            std::ifstream in(e.path, std::ios::binary | std::ios::ate);
            if (!in) continue;
            std::streamsize sz = in.tellg();
            std::vector<uint8_t> bytes((size_t)std::max<std::streamsize>(0, sz));
            in.seekg(0);
            if (sz > 0 && !in.read((char*)bytes.data(), sz)) continue;
            if (eng.deserialize_state(bytes.data(), bytes.size(), rerr)) {
                std::error_code ec;
                std::filesystem::remove(e.path, ec);
                spill_bytes -= e.bytes;
                spill_index.erase(spill_index.begin() + (long)i);
                return true;
            }
        }
        return false;
    };

    for (;;) {
        ServeCmd cmd;
        {
            std::unique_lock<std::mutex> lk(sq.mu);
            sq.cv.wait(lk, [&]() { return !sq.cmds.empty() || sq.eof; });
            if (sq.cmds.empty()) break;
            cmd = std::move(sq.cmds.front());
            sq.cmds.pop_front();
        }

        const std::string& line = cmd.line;
        if (line.empty()) continue;
        if (line == "QUIT" || line == "EXIT") break;

#ifdef NEMOCHONK_FULL
        const auto sep = line.find(' ');
        const std::string action = line.substr(0, sep);
        if (opts.snapshot_budget && (action == "SAVE" || action == "RESTORE" || action == "ERASE")) {
            const auto start = std::chrono::steady_clock::now();
            const auto slot = sep == std::string::npos ? "" : line.substr(sep + 1);
            std::string reason;
            std::vector<uint8_t> bytes;
            bool ok = false;
            try {
                if (action == "SAVE") ok = eng.save_session(bytes, reason) && disk.save(slot, bytes, reason);
                else if (action == "RESTORE") ok = disk.load(slot, bytes, reason) && eng.restore_session(bytes, reason);
                else ok = disk.erase(slot, reason);
            } catch (const std::bad_alloc&) {
                reason = "snapshot allocation failed";
            }
            if (!ok) std::printf("SERR storage 0 %s\n", reason.c_str());
            else {
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                std::printf("%sD %d %zu %.2f\n", action.c_str(), eng.cur_pos(), bytes.size(), ms);
            }
            std::fflush(stdout);
            continue;
        }
#endif
        if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0) {
            const bool is_save = line.rfind("SAVE ", 0) == 0;
            std::string path = line.substr(is_save ? 5 : 8);
            while (!path.empty() && (path.front() == ' ' || path.front() == '\t')) path.erase(path.begin());
            while (!path.empty() && (path.back() == ' ' || path.back() == '\t' || path.back() == '\r')) path.pop_back();
            const auto t0 = std::chrono::steady_clock::now();
            std::string serr;
            if (path.empty()) {
                serr_line("invalid", "empty session path");
            } else if (is_save) {
                std::vector<uint8_t> bytes;
                if (!eng.serialize_state(bytes, serr)) {
                    serr_line("io", serr);
                } else {
                    FILE* f = std::fopen(path.c_str(), "wb");
                    if (!f) {
                        serr_line("storage", "cannot open session file for writing");
                    } else {
                        bool wok = true;
                        size_t done_b = 0;
                        while (done_b < bytes.size()) {
                            const size_t chunk = std::min<size_t>(bytes.size() - done_b, 64ull << 20);
                            if (std::fwrite(bytes.data() + done_b, 1, chunk, f) != chunk) { wok = false; break; }
                            done_b += chunk;
                            if (done_b < bytes.size()) { std::printf("SESSION %zu %zu\n", done_b, bytes.size()); std::fflush(stdout); }
                        }
                        if (std::fclose(f) != 0) wok = false;
                        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        if (wok) { std::printf("SAVED %d %zu %.2f\n", eng.cur_pos(), bytes.size(), ms); std::fflush(stdout); }
                        else serr_line("io", "session write failed");
                    }
                }
            } else {
                std::ifstream in(path, std::ios::binary | std::ios::ate);
                if (!in) {
                    serr_line("invalid", "session file not found");
                } else {
                    std::streamsize sz = in.tellg();
                    std::vector<uint8_t> bytes((size_t)std::max<std::streamsize>(0, sz));
                    in.seekg(0);
                    const bool rok = sz == 0 || (bool)in.read((char*)bytes.data(), sz);
                    if (!rok) {
                        serr_line("io", "session read failed");
                    } else if (!eng.deserialize_state(bytes.data(), bytes.size(), serr)) {
                        serr_line("invalid", serr);
                    } else {
                        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        std::printf("RESTORED %d %zu %.2f\n", eng.cur_pos(), bytes.size(), ms);
                        std::fflush(stdout);
                    }
                }
            }
            continue;
        }

        if (line.rfind("GEN ", 0) == 0) {
            const uint64_t my_seq = cmd.seq;
            sq.stop_requested.store(sq.stop_seq.load(std::memory_order_acquire) >= my_seq,
                                    std::memory_order_release);
            auto is_stopped = [&]() -> bool {
                return sq.quit_requested.load(std::memory_order_acquire) ||
                       sq.stop_seq.load(std::memory_order_acquire) >= my_seq ||
                       sq.stop_requested.load(std::memory_order_acquire);
            };

            std::istringstream iss(line.substr(4));
            std::string max_new_str;
            int max_new = 128;
            if (!(iss >> max_new_str) || !parse_i32_safe(max_new_str, max_new)) {
                std::printf("ERR invalid_max_new\n");
                std::fflush(stdout);
                continue;
            }
            if (max_new < 0) max_new = 0;

            float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
            int top_k = 0;
            int hold_n = -1, hold_id = -1;
            uint64_t seed = 0;
            bool has_seed = false;
            bool prefill_only = false;
            std::vector<std::string> image_paths;
            std::string tok_csv;
            std::string tok;
            while (iss >> tok) {
                const size_t eq = tok.find('=');
                if (eq != std::string::npos) {
                    const std::string k = tok.substr(0, eq);
                    const std::string v = tok.substr(eq + 1);
                    if (k == "temperature" || k == "temp") {
                        float fv = temp;
                        if (parse_f32_safe(v, fv)) temp = fv;
                    } else if (k == "top_p") {
                        float fv = top_p;
                        if (parse_f32_safe(v, fv)) top_p = fv;
                    } else if (k == "min_p") {
                        float fv = min_p;
                        if (parse_f32_safe(v, fv)) min_p = fv;
                    } else if (k == "top_k") {
                        int iv = top_k;
                        if (parse_i32_safe(v, iv)) top_k = iv;
                    } else if (k == "seed") {
                        uint64_t uv = 0;
                        if (parse_u64_safe(v, uv)) { seed = uv; has_seed = true; }
                    } else if (k == "prefill") {
                        int iv = 0;
                        if (parse_i32_safe(v, iv) && iv != 0) prefill_only = true;
                    } else if (k == "image") {
                        image_paths.push_back(nc_decode_serve_path(v));
                    } else if (k == "hold") {
                        nc_parse_serve_hold(v, hold_n, hold_id);
                    }
                    // Ignore unknown key=val gracefully
                } else {
                    tok_csv = tok;
                }
            }
            if (prefill_only) max_new = 0;

            std::vector<int> ids;
            if (!parse_csv_ints_strict(tok_csv, ids)) {
                std::printf("ERR empty_prompt\n");
                std::fflush(stdout);
                continue;
            }
            if ((int)ids.size() > opts.max_ctx) {
                std::printf("ERR prompt_exceeds_ctx\n");
                std::fflush(stdout);
                continue;
            }

            if (is_stopped()) {
                std::printf("DONE 0 %zu 0.00 0.00 stopped 0 0 0 0 0\n", ids.size());
                std::fflush(stdout);
                continue;
            }

            std::string err;
            std::mt19937_64 rng(has_seed ? seed : nc_random_seed());
            std::vector<float> logits;
            int next_id = 0;
            const int step_chunk = std::max(1, eng.max_chunk());
            bool prefill_err = false;
            bool stopped_prefill = false;
            int reused = 0;
            size_t effective_prompt_tokens = ids.size();
            double pp_ms = 0.0;

            if (!image_paths.empty()) {
                if (!eng.has_mmproj()) {
                    std::printf("ERR no_mmproj\n");
                    std::fflush(stdout);
                    continue;
                }
                std::vector<int> img_pos;
                for (size_t i = 0; i < ids.size(); ++i) {
                    if (ids[i] == TekkenTokenizer::ID_IMG) img_pos.push_back((int)i);
                }
                const bool replace_placeholders = (img_pos.size() == image_paths.size());
                if (!replace_placeholders && !img_pos.empty()) {
                    std::printf("ERR image_count_mismatch\n");
                    std::fflush(stdout);
                    continue;
                }
                int fallback_pos = std::min<int>(1, (int)ids.size());
                if (!replace_placeholders) {
                    for (int i = (int)ids.size() - 1; i >= 0; --i) {
                        if (ids[(size_t)i] == TekkenTokenizer::ID_INST) {
                            fallback_pos = i + 1;
                            break;
                        }
                    }
                }

                struct EncodedImg {
                    std::vector<uint16_t> bf16;
                    int tokens = 0;
                };
                std::vector<EncodedImg> enc_imgs(image_paths.size());
                size_t img_total_tokens = 0;
                bool img_encode_err = false;
                auto t0 = std::chrono::steady_clock::now();
                for (size_t k = 0; k < image_paths.size(); ++k) {
                    if (is_stopped()) {
                        stopped_prefill = true;
                        break;
                    }
                    if (!eng.encode_image_file(image_paths[k], enc_imgs[k].bf16, enc_imgs[k].tokens, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        img_encode_err = true;
                        break;
                    }
                    img_total_tokens += (size_t)enc_imgs[k].tokens + 1; // vision tokens + [IMG_END]
                }
                if (img_encode_err) continue;
                if (stopped_prefill) {
                    pp_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    std::printf("DONE 0 %zu %.2f 0.00 stopped 0 0 0 0 0\n", ids.size(), pp_ms);
                    std::fflush(stdout);
                    continue;
                }

                effective_prompt_tokens = replace_placeholders
                    ? (ids.size() - img_pos.size() + img_total_tokens)
                    : (ids.size() + img_total_tokens);
                if ((int)effective_prompt_tokens > opts.max_ctx) {
                    std::printf("ERR prompt_exceeds_ctx\n");
                    std::fflush(stdout);
                    continue;
                }

                const int first_img_pos = replace_placeholders ? img_pos[0] : fallback_pos;
                if (first_img_pos > 0) {
                    const int reuse_lim = std::min<int>(first_img_pos + 1, (int)ids.size());
                    reused = eng.reuse_prefix(ids.data(), reuse_lim, err);
                    if (reused < 0) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        continue;
                    }
                    if (reused > first_img_pos) {
                        eng.reset_state();
                        reused = 0;
                    }
                } else {
                    eng.reset_state();
                    reused = 0;
                }
                if (reused > 0) {
                    std::printf("RESUME %d\n", reused);
                    std::fflush(stdout);
                }

                static const int kImgEndTok = TekkenTokenizer::ID_IMG_END;
                struct PrefillOp {
                    bool is_image = false;
                    const int* ids_ptr = nullptr;
                    const uint16_t* emb_ptr = nullptr;
                    int len = 0;
                };
                std::vector<PrefillOp> ops;
                int cur = reused;
                if (replace_placeholders) {
                    for (size_t k = 0; k < image_paths.size(); ++k) {
                        if (img_pos[k] > cur) {
                            ops.push_back({false, ids.data() + cur, nullptr, img_pos[k] - cur});
                        }
                        if (enc_imgs[k].tokens > 0) {
                            ops.push_back({true, nullptr, enc_imgs[k].bf16.data(), enc_imgs[k].tokens});
                        }
                        ops.push_back({false, &kImgEndTok, nullptr, 1});
                        cur = img_pos[k] + 1;
                    }
                    if (cur < (int)ids.size()) {
                        ops.push_back({false, ids.data() + cur, nullptr, (int)ids.size() - cur});
                    }
                } else {
                    if (fallback_pos > cur) {
                        ops.push_back({false, ids.data() + cur, nullptr, fallback_pos - cur});
                    }
                    for (size_t k = 0; k < image_paths.size(); ++k) {
                        if (enc_imgs[k].tokens > 0) {
                            ops.push_back({true, nullptr, enc_imgs[k].bf16.data(), enc_imgs[k].tokens});
                        }
                        ops.push_back({false, &kImgEndTok, nullptr, 1});
                    }
                    cur = fallback_pos;
                    if (cur < (int)ids.size()) {
                        ops.push_back({false, ids.data() + cur, nullptr, (int)ids.size() - cur});
                    }
                }

                eng.reset_stats();
                int forwarded = 0;
                for (size_t oi = 0; oi < ops.size(); ++oi) {
                    const auto& op = ops[oi];
                    int op_off = 0;
                    while (op_off < op.len) {
                        if (is_stopped()) {
                            stopped_prefill = true;
                            break;
                        }
                        const int chunk = std::min(op.len - op_off, step_chunk);
                        const bool is_last = (oi + 1 == ops.size()) && (op_off + chunk == op.len);
                        const bool want_logits = is_last && (max_new > 0) && (temp > 0.0f);
                        int* greedy_ptr = (is_last && max_new > 0) ? &next_id : nullptr;
                        bool fwd_ok = op.is_image
                            ? eng.forward_embeddings_bf16(op.emb_ptr + (size_t)op_off * (size_t)cfg.dim,
                                                          chunk, want_logits,
                                                          want_logits ? &logits : nullptr, greedy_ptr, err)
                            : eng.forward_tokens(op.ids_ptr + op_off, chunk, want_logits,
                                                 want_logits ? &logits : nullptr, greedy_ptr, err);
                        if (!fwd_ok) {
                            std::printf("ERR %s\n", err.c_str());
                            std::fflush(stdout);
                            prefill_err = true;
                            break;
                        }
                        op_off += chunk;
                        forwarded += chunk;
                        const double cur_pp_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
                        const double pp_tps = (cur_pp_ms > 1e-6) ? ((double)forwarded * 1000.0 / cur_pp_ms) : 0.0;
                        std::printf("PP %d %zu %.2f %.2f\n", reused + forwarded, effective_prompt_tokens, cur_pp_ms, pp_tps);
                        std::fflush(stdout);
                    }
                    if (prefill_err || stopped_prefill) break;
                }
                if (prefill_err) continue;
                pp_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
            } else {
                {
                    const auto& at = eng.active_tokens();
                    const bool live_matches = eng.cur_pos() > 0 && at.size() == (size_t)eng.cur_pos() &&
                                              ids.size() >= at.size() && std::equal(at.begin(), at.end(), ids.begin());
                    if (!live_matches && !ids.empty()) {
                        if (ram_only) switch_ram(ids);
                        else {
                            park_current();
                            restore_for(ids);
                        }
                    }
                }
                reused = eng.reuse_prefix(ids.data(), (int)ids.size(), err);
                if (reused < 0) {
                    std::printf("ERR %s\n", err.c_str());
                    std::fflush(stdout);
                    continue;
                }
                if (reused > 0) {
                    std::printf("RESUME %d\n", reused);
                    std::fflush(stdout);
                }

                const int delta = (int)ids.size() - reused;
                const int split_pos = nc_prefix_split_pos(
                    ids.data(), (int)ids.size(), reused,
                    TekkenTokenizer::ID_EOS, TekkenTokenizer::ID_INST_END);
                // Standing-prefix boundary: state just before the first [INST] (system + standing
                // cartridge text). Checkpointing there lets later conversations reuse the standing
                // prefix even though their user turns differ (the cartridge ride).
                int inst_pos = 0;
                for (int i = reused; i < (int)ids.size(); ++i) {
                    if (ids[(size_t)i] == TekkenTokenizer::ID_INST) { inst_pos = i; break; }
                }
                // Standing-text boundary: just after [/SYSTEM_PROMPT] (system + standing cartridge
                // text, before MODEL_SETTINGS/tools diverge between seed and served prompts).
                // Checkpointing there is what lets a restored cartridge reuse its standing KV.
                int sys_end_pos = 0;
                for (int i = reused; i < (int)ids.size(); ++i) {
                    if (ids[(size_t)i] == TekkenTokenizer::ID_SYS_END) { sys_end_pos = i + 1; break; }
                }

                eng.reset_stats();
                auto t0 = std::chrono::steady_clock::now();
                eng.edit_pp8_begin(reused, delta);
                int off = 0;
                while (off < delta) {
                    if (is_stopped()) {
                        stopped_prefill = true;
                        break;
                    }
                    int chunk = std::min(delta - off, step_chunk);
                    if (split_pos > reused + off && reused + off + chunk > split_pos) {
                        chunk = split_pos - (reused + off);
                    }
                    if (inst_pos > reused + off && reused + off + chunk > inst_pos) {
                        chunk = inst_pos - (reused + off);
                    }
                    if (sys_end_pos > reused + off && reused + off + chunk > sys_end_pos) {
                        chunk = sys_end_pos - (reused + off);
                    }
                    const bool is_last = (off + chunk == delta);
                    const bool want_logits = is_last && (max_new > 0) && (temp > 0.0f);
                    int* greedy_ptr = (is_last && max_new > 0) ? &next_id : nullptr;
                    if (!eng.forward_tokens(ids.data() + reused + off, chunk, want_logits,
                                            want_logits ? &logits : nullptr, greedy_ptr, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        prefill_err = true;
                        break;
                    }
                    off += chunk;
                    if (split_pos > 0 && reused + off == split_pos && eng.cur_pos() >= 16) {
                        eng.save_prefix_checkpoint();
                    }
                    if (inst_pos > 16 && reused + off == inst_pos && eng.cur_pos() >= 16) {
                        eng.save_prefix_checkpoint();
                    }
                    if (sys_end_pos > 16 && reused + off == sys_end_pos && eng.cur_pos() >= 16) {
                        eng.save_prefix_checkpoint();
                    }
                    // Chunk-boundary checkpoints: a later prompt whose prefix diverges from this
                    // one (tools/recall sections differ between seed and served chats) can still
                    // reuse everything before the divergence point.
                    if (eng.cur_pos() >= 8192 && eng.cur_pos() % 8192 == 0) {
                        eng.save_prefix_checkpoint();
                    }
                    const double cur_pp_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    const double pp_tps = (cur_pp_ms > 1e-6) ? ((double)off * 1000.0 / cur_pp_ms) : 0.0;
                    std::printf("PP %d %zu %.2f %.2f\n", reused + off, ids.size(), cur_pp_ms, pp_tps);
                    std::fflush(stdout);
                }
                // Complete fresh prefill only: an interrupted prefill keeps
                // its partial profile counts and must never swap.
                if (prefill_err || stopped_prefill) eng.edit_pp8_cancel();
                else eng.edit_pp8_finish(delta);
                if (prefill_err) continue;
                if (report_dispatch && eng.stats().k23_tiles)
                    std::fprintf(stderr, "[nc] k23 phase=prefill tiles=%llu rows=%llu\n",
                                 (unsigned long long)eng.stats().k23_tiles, (unsigned long long)eng.stats().k23_rows);

                pp_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
            }

            if (!stopped_prefill && image_paths.empty() && eng.cur_pos() >= 16) {
                eng.save_prefix_checkpoint();
            }
            if (stopped_prefill) {
                const auto& pst = eng.stats();
                std::printf("DONE 0 %zu %.2f 0.00 stopped 0 0 %d %llu %llu\n",
                            effective_prompt_tokens, pp_ms, reused,
                            (unsigned long long)(pst.vram_expert_hits + pst.peer_expert_hits),
                            (unsigned long long)pst.total_expert_lookups);
                std::fflush(stdout);
                continue;
            }
            if (max_new == 0) {
                const auto& pst = eng.stats();
                std::printf("DONE 0 %zu %.2f 0.00 length 0 0 %d %llu %llu\n",
                            effective_prompt_tokens, pp_ms, reused,
                            (unsigned long long)(pst.vram_expert_hits + pst.peer_expert_hits),
                            (unsigned long long)pst.total_expert_lookups);
                std::fflush(stdout);
                continue;
            }
            if (temp > 0.0f) {
                next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);
            }
            const NcSamplingParams sp{temp, top_p, min_p, top_k};

            auto hold = strata::core::slot_hold_from(hold_n, hold_id, hold_n > 0 && hold_id >= 0);
            eng.reset_stats();
            int gen_cnt = 0;
            const char* finish = "length";
            bool decode_err = false;
            auto emit = [&](int tid) {
                std::printf("T %d\n", tid);
                std::fflush(stdout);
                ++gen_cnt;
                strata::core::slot_hold_emitted(hold, tid);
            };
            // The verifier rolls back to exactly the drafts we publish.
            // Leave the last token to the ordinary loop, including EOS.
            const NcDraftConsumer consume = [&](int tid) {
                if (is_stopped() || tid == TekkenTokenizer::ID_EOS || gen_cnt >= max_new - 1) return false;
                emit(tid);
                return true;
            };
            auto tg0 = std::chrono::steady_clock::now();
            while (gen_cnt < max_new) {
                if (is_stopped()) {
                    finish = "stopped";
                    break;
                }
                emit(next_id);
                if (next_id == TekkenTokenizer::ID_EOS) {
                    finish = "stop";
                    break;
                }
                if (gen_cnt >= max_new || eng.cur_pos() >= opts.max_ctx) {
                    finish = "length";
                    break;
                }
                if (strata::core::slot_hold_reached(hold, gen_cnt, max_new)) {
                    finish = "hold";
                    break;
                }
                if (is_stopped()) {
                    finish = "stopped";
                    break;
                }
                if ((eng.dmtp5_loaded() && temp <= 0.0f) || opts.draft_enabled(pl.mtp_loaded, temp)) {
                    const int step_max_drafts = hold.on
                        ? nc_serve_max_drafts(gen_cnt, strata::core::slot_cap(max_new, hold))
                        : -1;
                    std::vector<int> step_toks;
                    const bool step_ok = (eng.dmtp5_loaded() && temp <= 0.0f)
                        ? eng.step_dmtp5_greedy(next_id, step_toks, err, consume, step_max_drafts)
                        : temp <= 0.0f
                            ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err, consume, step_max_drafts)
                            : eng.step_mtp_sample(next_id, opts.mtp_depth, sp, rng, step_toks, err, consume, step_max_drafts);
                    if (!step_ok) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        decode_err = true;
                        break;
                    }
                    next_id = step_toks.back();
                } else {
                    if (!eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        decode_err = true;
                        break;
                    }
                }
            }
            if (decode_err) continue;

            const double tg_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tg0).count();
            if (gen_cnt > 0 && image_paths.empty() && eng.cur_pos() >= 16 &&
                std::strcmp(finish, "hold") != 0 && std::strcmp(finish, "stopped") != 0) {
                eng.save_prefix_checkpoint();
            }
            const auto& st = eng.stats();
#ifdef NEMOCHONK_FULL
            if (opts.neural_draft()) {
                std::fprintf(stderr, "[nc] draft=%s steps=%llu copy_first=%llu accepted=%llu proposed=%llu\n",
                             temp > 0 ? "target-only" : (!opts.dflash2_dir.empty() ? "dflash2" : "dmtp5"),
                             (unsigned long long)st.mtp_steps, (unsigned long long)st.copy_first_steps,
                             (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted);
            }
#endif
            std::printf("DONE %d %zu %.2f %.2f %s %llu %llu %d %llu %llu\n",
                        gen_cnt, effective_prompt_tokens, pp_ms, tg_ms, finish,
                        (unsigned long long)st.mtp_accepted,
                        (unsigned long long)st.mtp_drafted,
                        reused,
                        (unsigned long long)(st.vram_expert_hits + st.peer_expert_hits),
                        (unsigned long long)st.total_expert_lookups);
            std::fflush(stdout);
        }
    }

    if (stdin_thread.joinable()) stdin_thread.join();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    NcEngineOpts opts;
    std::string chat_msg, system_msg, prompt_txt, ids_csv, image_path;
    std::string dmtp5_info_path;
    std::string dmtp5_selftest_path;
    std::string dump_prompt_ids_path; // Phase 6: --dump-prompt-ids
    std::string reasoning_effort = "low";
    std::string pp_csv = "512,2048";
    int gen_n = 128;
    int bench_tg = 128;
    int bench_repeats = 1;
    bool explicit_gpu_ids = false;
    bool peer_auto = false;
    int num_gpus_flag = -1;
    float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
    int top_k = 0;
    uint64_t seed = 42;
    bool seed_explicit = false;
    bool do_info = false, do_bench = false, do_serve = false;
    NcHttpServerConfig http_cfg;
    int http_port = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--version") { std::printf("strata-nemochonk %s\n", NEMOCHONK_VERSION); return 0; }
        else if (a == "--info") do_info = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--serve") do_serve = true;
        else if (a == "--port") http_port = std::atoi(nx().c_str());
        else if (a == "--host") http_cfg.host = nx();
        else if (a == "--served-model-name") http_cfg.served_model_name = nx();
        else if (a == "--model") opts.model_dir = nx();
        else if (a == "--chat") chat_msg = nx();
        else if (a == "--system") system_msg = nx();
        else if (a == "--reasoning") reasoning_effort = nx();
        else if (a == "--prompt") prompt_txt = nx();
        else if (a == "--ids") ids_csv = nx();
        else if (a == "--prompt-file" || a == "--ids-file") { // Phase 6: long-context tests (arg size limits)
            const std::string path = nx();
            std::ifstream in(path, std::ios::binary);
            if (!in) { std::fprintf(stderr, "%s: cannot open %s\n", a.c_str(), path.c_str()); return 2; }
            std::string& dst = (a == "--prompt-file") ? prompt_txt : ids_csv;
            dst.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        else if (a == "--gen") gen_n = std::atoi(nx().c_str());
        else if (a == "--gpus") num_gpus_flag = std::atoi(nx().c_str());
        else if (a == "--gpu-ids") { opts.gpu_ids = parse_csv_ints(nx()); explicit_gpu_ids = true; }
        else if (a == "--peer-device") opts.peer_device = std::atoi(nx().c_str());
        else if (a == "--peer-direct") opts.peer_direct_signal = std::atoi(nx().c_str());
        else if (a == "--peer-auto") peer_auto = std::atoi(nx().c_str()) != 0;
        else if (a == "--split") opts.split_block = std::atoi(nx().c_str());
        else if (a == "--ctx") opts.max_ctx = std::atoi(nx().c_str());
        else if (a == "--chunk") opts.max_chunk = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--vram-experts-gb") opts.vram_experts_cap_gib = std::atof(nx().c_str());
        else if (a == "--vram-reserve-gb") opts.vram_reserve_gib = std::atof(nx().c_str());
        else if (a == "--elastic") {
            const std::string v = nx();
            opts.elastic = (v == "1" || v == "on" || v == "true");
        }
        else if (a == "--kv-init") opts.kv_init_tokens = std::max(256, std::atoi(nx().c_str()));
        else if (a == "--kv-resident") opts.kv_resident_tokens = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--conversation-cache-mib") opts.conv_cache_mib = std::max<int64_t>(0, std::atoll(nx().c_str()));
        else if (a == "--conversation-cache-slots") opts.conv_cache_slots = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--conversation-cache-min-tokens") opts.conv_cache_min_tokens = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--conversation-cache-spill-mib") opts.conv_cache_spill_mib = std::max<int64_t>(0, std::atoll(nx().c_str()));
        else if (a == "--kv") {
            std::string v = nx();
            for (char& ch : v) ch = (char)std::tolower((unsigned char)ch);
            if (v == "bf16" || v == "f16" || v == "fp16") opts.kv_type = strata::nemochonk::NcKvType::BF16;
            else if (v == "q8_0" || v == "q8") opts.kv_type = strata::nemochonk::NcKvType::Q8_0;
            else if (v == "q4_0" || v == "q4") opts.kv_type = strata::nemochonk::NcKvType::Q4_0;
            else {
                std::fprintf(stderr, "Unknown --kv format '%s' (expected bf16, q8_0, or q4_0)\n", v.c_str());
                return 2;
            }
        }
        else if (a == "--promote") opts.promote_thresh = std::atoi(nx().c_str());
        else if (a == "--expert-profile") opts.expert_profile = nx();
        else if (a == "--overlap") opts.shortcut_overlap = (std::atoi(nx().c_str()) != 0);
        else if (a == "--cpu-threads") opts.cpu_threads = std::atoi(nx().c_str());
        else if (a == "--temp") temp = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-p") top_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--min-p") min_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-k") top_k = std::atoi(nx().c_str());
        else if (a == "--seed") { uint64_t uv = seed; if (parse_u64_safe(nx(), uv)) { seed = uv; seed_explicit = true; } }
        else if (a == "--mtp") opts.load_mtp = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mtp-dir" || a == "--mtp-gguf") { opts.mtp_dir = nx(); opts.load_mtp = true; }
        else if (a == "--dmtp5") opts.dmtp5_path = nx();
        else if (a == "--dmtp5-head" || a == "--dmtp5-head-dir") opts.dmtp5_head_dir = nx();
        else if (a == "--dmtp5-info") dmtp5_info_path = nx();
        else if (a == "--dmtp5-selftest") dmtp5_selftest_path = nx();
        else if (a == "--mtp-depth") opts.mtp_depth = std::atoi(nx().c_str());
#ifdef NEMOCHONK_FULL
        else if (a == "--dflash2") opts.dflash2_dir = nx();
        else if (a == "--df-adaptive") opts.df_adaptive = true;
        else if (a == "--df-copy-first") opts.df_copy_first = true;
        else if (a == "--snapshot-dir") opts.snapshot_dir = nx();
        else if (a == "--snapshot-mib") {
            const auto text = nx();
            size_t mib = 0;
            const auto end = text.data() + text.size();
            const auto parsed = std::from_chars(text.data(), end, mib);
            if (parsed.ec != std::errc{} || parsed.ptr != end || !mib || mib > (SIZE_MAX >> 20)) {
                std::fprintf(stderr, "--snapshot-mib needs a positive integer\n");
                return 2;
            }
            opts.snapshot_budget = mib << 20;
        }
#endif
        else if (a == "--mtp-adaptive") opts.mtp_adaptive = (std::atoi(nx().c_str()) != 0);
        else if (a == "--cuda-graph") opts.cuda_graph = (std::atoi(nx().c_str()) != 0) ? 1 : 0;
        else if (a == "--mtp-sample") opts.mtp_sample = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mmproj") opts.mmproj_path = nx();
        else if (a == "--image") image_path = nx();
        else if (a == "--lookup") opts.lookup_min_match = std::atoi(nx().c_str());
        else if (a == "--lookup-max-t") opts.lookup_max_t = std::atoi(nx().c_str());
        else if (a == "--dump-taps") opts.dump_taps_dir = nx();
        else if (a == "--dump-prompt-ids") dump_prompt_ids_path = nx(); // Phase 6
        else if (a == "--pp") pp_csv = nx();
        else if (a == "--tg") bench_tg = std::atoi(nx().c_str());
        else if (a == "--repeats") bench_repeats = std::atoi(nx().c_str());
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); print_usage(); return 2; }
    }

    if (!dmtp5_info_path.empty()) {
        // Inventory a .strata pack (DMTP-5 shard) without touching the GPU: sections,
        // manifest keys, sec1 tensor codecs/shapes, expert directory codecs.
#ifdef NC_HAVE_ZSTD
        ncx::Pack pk;
        std::string perr;
        if (!pk.open(dmtp5_info_path, perr)) { std::fprintf(stderr, "dmtp5-info open: %s\n", perr.c_str()); return 1; }
        if (!pk.read_sec1(perr)) { std::fprintf(stderr, "dmtp5-info read_sec1: %s\n", perr.c_str()); return 1; }
        std::printf("profile=%u size=%llu\n", pk.profile, (unsigned long long)pk.size);
        for (int i = 0; i < 6; ++i)
            std::printf("sec%d off=%llu len=%llu\n", i, (unsigned long long)pk.sec_off[i], (unsigned long long)pk.sec_len[i]);
        std::printf("manifest keys:");
        for (auto& kv : pk.manifest.obj) std::printf(" %s", kv.first.c_str());
        std::printf("\nn_experts=%d moe_ids=%zu experts=%zu tensors=%zu\n", pk.n_experts,
                    pk.moe_ids.size(), pk.experts.size(), pk.tensors.size());
        if (const ncx::Json* s2 = pk.manifest.get("section2_layout")) {
            std::printf("section2_layout keys:");
            if (s2->type == ncx::Json::Obj) for (auto& kv : s2->obj) std::printf(" %s", kv.first.c_str());
            std::printf("\n");
            auto jnum = [](const ncx::Json* j, const char* k) -> long long {
                const ncx::Json* v = j ? j->get(k) : nullptr;
                return v ? (long long)v->i64() : -1;
            };
            if (const ncx::Json* ji = s2->get("draft32k_ids_i32"))
                std::printf("draft32k_ids_i32 offset=%lld bytes=%lld\n", jnum(ji, "offset"), jnum(ji, "bytes"));
            if (const ncx::Json* js = s2->get("draft32k_mxfp4_slab"))
                std::printf("draft32k_mxfp4_slab offset=%lld bytes=%lld\n", jnum(js, "offset"), jnum(js, "bytes"));
        } else {
            std::printf("section2_layout: ABSENT\n");
        }
        int hist[256] = {};
        for (auto& x : pk.experts) { hist[x.c1]++; hist[x.c2]++; }
        std::printf("expert codec histogram (c1+c2):");
        for (int i = 0; i < 256; ++i) if (hist[i]) std::printf(" %d:%d", i, hist[i]);
        std::printf("\nsec1 tensors (mtp/dmtp5 + first 12):\n");
        int shown = 0;
        for (auto& t : pk.tensors) {
            const bool rel = t.name.find("mtp") != std::string::npos || t.name.find("dmtp5") != std::string::npos;
            if (!rel && shown >= 12) continue;
            if (rel) ++shown;
            std::printf("  %-52s fmt=%-8s code=%2d shape=[", t.name.c_str(), t.fmt.c_str(), t.code);
            for (size_t i = 0; i < t.shape.size(); ++i) std::printf("%s%lld", i ? "x" : "", (long long)t.shape[i]);
            std::printf("] bytes=%llu fwht=%d\n", (unsigned long long)t.bytes, (int)t.fwht);
        }
        return 0;
#else
        std::fprintf(stderr, "dmtp5-info: built without zstd\n");
        return 1;
#endif
    }


    if (!dmtp5_selftest_path.empty()) {
        // Verify host dequantizers against the pack's Section-5 golden vectors (fp16 refs + dots).
#ifdef NC_HAVE_ZSTD
        ncx::Pack pk;
        std::string err;
        if (!pk.open(dmtp5_selftest_path, err)) { std::fprintf(stderr, "dmtp5-selftest open: %s\n", err.c_str()); return 1; }
        if (!pk.s5_blob || pk.s5.empty()) { std::fprintf(stderr, "dmtp5-selftest: no Section 5 records\n"); return 1; }
        // File-provided E8P table (head dir derived from shard path, or --dmtp5-head-dir).
        std::string head_dir = opts.dmtp5_head_dir;
        if (head_dir.empty()) {
            std::filesystem::path sp(dmtp5_selftest_path);
            head_dir = (sp.parent_path() / "dmtp5-head").string();
        }
        uint8_t file_tab[256][8] = {};
        bool have_file_tab = false;
        {
            std::ifstream f(head_dir + "/sq_e8p_tables.bin", std::ios::binary);
            if (f && f.read(reinterpret_cast<char*>(file_tab), sizeof(file_tab))) have_file_tab = true;
        }
        const uint8_t (*def_tab)[8] = dmtp5::default_e8p_table();
        if (have_file_tab)
            std::printf("e8p file tab == default tab: %s\n", std::memcmp(file_tab, def_tab, sizeof(file_tab)) == 0 ? "yes" : "NO (using file tab)");
        bool all_ok = true;
        for (const auto& rec : pk.s5) {
            const int code = rec.code_id;
            const size_t n = (size_t)rec.n_elems;
            std::vector<float> got(n, 0.0f);
            const uint8_t* enc = pk.s5_blob + rec.enc_off;
            const uint8_t (*tab)[8] = have_file_tab ? file_tab : def_tab;
            const bool dec_ok = dmtp5::dequant_matrix(enc, 1, n, (uint8_t)code, got.data(), tab);
            double maxdiff = 0.0;
            if (dec_ok) {
                for (size_t i = 0; i < n; ++i) {
                    uint16_t h = 0;
                    std::memcpy(&h, pk.s5_blob + rec.dec_off + 2 * i, 2);
                    const double ref = (double)dmtp5::fp16_to_fp32(h);
                    maxdiff = std::max(maxdiff, std::fabs((double)got[i] - ref));
                }
            }
            bool ok = dec_ok && maxdiff <= 1e-3 * 1.0 + 1e-7 * (double)n;  // loose abs bound; per-elem rel check below
            if (dec_ok) {
                ok = true;
                for (size_t i = 0; i < n; ++i) {
                    uint16_t h = 0;
                    std::memcpy(&h, pk.s5_blob + rec.dec_off + 2 * i, 2);
                    const double ref = (double)dmtp5::fp16_to_fp32(h);
                    if (std::fabs((double)got[i] - ref) > 1e-3 * std::fabs(ref) + 1e-7) { ok = false; break; }
                }
            }
            std::printf("[%s] sec5 %s (code %d, n=%zu): dequant_ok=%d maxdiff=%.3e\n",
                        ok ? "PASS" : "FAIL", rec.code.c_str(), code, n, (int)dec_ok, maxdiff);
            all_ok &= ok;
            if (rec.dot_f32 != 0.0 || rec.dot_fwht != 0.0) {
                std::vector<float> x(n), xf(n);
                std::memcpy(x.data(), pk.s5_blob + pk.s5_x_off, n * 4);
                xf = x;
                dmtp5::fwht128_inplace(xf.data(), xf.size());
                double dot = 0.0, dotw = 0.0;
                for (size_t i = 0; i < n; ++i) { dot += (double)got[i] * x[i]; dotw += (double)got[i] * xf[i]; }
                std::printf("  dots: f32 got=%.6g ref=%.6g | fwht got=%.6g ref=%.6g\n", dot, rec.dot_f32, dotw, rec.dot_fwht);
            }
        }
        // --- Expert slab round-trip: pack dequant -> MXFP4 planar encode -> CPU pool vs f32 ref.
        {
            const int L = 768, I = 4096;
            CpuMxfp4Pool pool(4);
            auto clamp_relu2_ref = [](float x, float clamp_scale) {
                if (x <= 0.0f) return 0.0f;
                float c = clamp_scale * std::tanh(x / clamp_scale);
                auto bf = [](float v) { uint32_t u; std::memcpy(&u, &v, 4); u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u; float r; std::memcpy(&r, &u, 4); return r; };
                c = bf(c);
                return c > 0.0f ? bf(c * c) : 0.0f;
            };
            const uint8_t (*tab)[8] = have_file_tab ? file_tab : def_tab;
            for (int ei : {0, 1, 100}) {
                if (ei >= (int)pk.experts.size() || !pk.read_sec1(err)) continue;
                const auto& x = pk.experts[(size_t)ei];
                std::vector<float> W1((size_t)I * L), W2((size_t)L * I);
                bool ok1 = dmtp5::dequant_matrix(pk.map + x.off, 1, (size_t)I * L, x.c1, W1.data(), tab);
                bool ok2 = dmtp5::dequant_matrix(pk.map + x.off + x.w2off, 1, (size_t)L * I, x.c2, W2.data(), tab);
                if (!ok1 || !ok2) { std::printf("[FAIL] expert %d dequant\n", ei); all_ok = false; continue; }
                if (x.flags & 1u) dmtp5::fwht128_inplace(W1.data(), W1.size());
                if (x.flags & 2u) dmtp5::fwht128_inplace(W2.data(), W2.size());
                // planar slab
                std::vector<uint8_t> slab((size_t)I * L / 2 + (size_t)I * L / 32 + (size_t)L * I / 2 + (size_t)L * I / 32);
                uint8_t* w1p = slab.data();
                uint8_t* w1s = w1p + (size_t)I * L / 2;
                uint8_t* w2p = w1s + (size_t)I * L / 32;
                uint8_t* w2s = w2p + (size_t)L * I / 2;
                dmtp5::detail::encode_mxfp4_planar(W1.data(), (size_t)I, (size_t)L, w1p);
                dmtp5::detail::encode_mxfp4_planar(W2.data(), (size_t)L, (size_t)I, w2p);
                // random latent (seeded, moderate scale like real latents rms~2)
                std::mt19937_64 rng(777 + ei);
                std::normal_distribution<float> nd(0.0f, 2.0f);
                std::vector<float> lat((size_t)L);
                for (auto& v : lat) v = nd(rng);
                // f32 ref
                std::vector<float> inter((size_t)I), ref((size_t)L, 0.0f);
                for (int r = 0; r < I; ++r) {
                    double s = 0.0;
                    for (int c = 0; c < L; ++c) s += (double)W1[(size_t)r * L + c] * lat[(size_t)c];
                    inter[(size_t)r] = clamp_relu2_ref((float)s, 16.0f);
                }
                for (int r = 0; r < L; ++r) {
                    double s = 0.0;
                    for (int c = 0; c < I; ++c) s += (double)W2[(size_t)r * I + c] * inter[(size_t)c];
                    ref[(size_t)r] = (float)s;
                }
                // pool
                CpuExpertGroup cg;
                cg.fmt = ExpertFmt::MXFP4;
                cg.w1_qtype = NcQuantType::MXFP4_OCP;
                cg.w2_qtype = NcQuantType::MXFP4_OCP;
                cg.w1_packed = w1p; cg.w1_scale = w1s; cg.w2_packed = w2p; cg.w2_scale = w2s;
                cg.count = 1; cg.token_idx[0] = 0; cg.weight[0] = 1.0f;
                std::vector<float> got((size_t)L, 0.0f);
                pool.run_groups(&cg, 1, lat.data(), got.data(), 1, L, I, 16.0f);
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (size_t i = 0; i < (size_t)L; ++i) { dot += (double)got[i] * ref[i]; na += (double)got[i] * got[i]; nb += (double)ref[i] * ref[i]; }
                const double cos = dot / (std::sqrt(na * nb) + 1e-30);
                const bool ok = cos > 0.97;
                std::printf("[%s] expert %d (c1=%d c2=%d flags=%u) pool-vs-f32 cos=%.5f ref_rms=%.3f got_rms=%.3f\n",
                            ok ? "PASS" : "FAIL", ei, (int)x.c1, (int)x.c2, (unsigned)x.flags, cos,
                            std::sqrt(nb / L), std::sqrt(na / L));
                all_ok &= ok;
            }
        }
        std::printf("dmtp5-selftest: %s\n", all_ok ? "PASS" : "FAIL");
        return all_ok ? 0 : 1;
#else
        std::fprintf(stderr, "dmtp5-selftest: built without zstd\n");
        return 1;
#endif
    }

    if (opts.model_dir.empty()) {
        std::fprintf(stderr, "ERROR: --model DIR is required\n");
        print_usage();
        return 2;
    }
    if (do_info) return run_info(opts.model_dir);
#ifdef NEMOCHONK_FULL
    if ((!opts.snapshot_dir.empty() || opts.snapshot_budget) &&
        (opts.snapshot_dir.empty() || !opts.snapshot_budget || !do_serve || http_port > 0)) {
        std::fprintf(stderr, "disk snapshots require --serve --snapshot-dir DIR --snapshot-mib N\n");
        return 2;
    }
#endif

    if (num_gpus_flag > 0 && !explicit_gpu_ids) {
        opts.gpu_ids.clear();
        for (int g = 0; g < num_gpus_flag; ++g) opts.gpu_ids.push_back(g);
    }

    // --peer-auto (opt-in): Peer-Direct puts every dense layer, the KV cache, the LRU promotions and the per-layer
    // routing reads on the primary card, while the peer only holds a static expert tier, so the primary should be the
    // card on the faster host link (docs/NEMOCHONK.md, "Choosing the primary GPU"). Measure both links; swap the
    // cards when the peer's is clearly faster (twice in a row) and either card can hold the primary's share.
    if (peer_auto && opts.peer_device >= 0 && opts.gpu_ids.size() == 1 && opts.peer_device != opts.gpu_ids[0]) {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        const bool direct = opts.peer_direct_signal >= 0 ? opts.peer_direct_signal != 0
                                                         : (env_ds != nullptr && std::atoi(env_ds) != 0);
        if (!direct) {
            std::fprintf(stderr, "[nc] --peer-auto: needs Peer-Direct (--peer-direct 1); the GPU order is kept\n");
        } else {
            const int prim = opts.gpu_ids[0], peer = opts.peer_device;
            const NcHostLink lp = nc_probe_host_link(prim);
            const NcHostLink lq = nc_probe_host_link(peer);
            if (!lp.ok || !lq.ok) {
                std::fprintf(stderr, "[nc] --peer-auto: the host link measurement failed; the GPU order is kept\n");
            } else {
                std::fprintf(stderr, "[nc] --peer-auto: primary GPU %d %.1f GB/s H2D, %.0f us 4 KiB D2H | "
                             "peer GPU %d %.1f GB/s H2D, %.0f us 4 KiB D2H\n",
                             prim, lp.h2d_gbs, lp.d2h_small_us, peer, lq.h2d_gbs, lq.d2h_small_us);
                bool better = nc_peer_link_better(lp, lq);
                if (better) better = nc_peer_link_better(nc_probe_host_link(prim), nc_probe_host_link(peer));
                if (!better) {
                    std::fprintf(stderr, "[nc] --peer-auto: the primary GPU %d keeps its role\n", prim);
                } else if (!nc_peer_swap_safe(lp, lq)) {
                    std::fprintf(stderr, "[nc] --peer-auto: the peer GPU %d has the faster link but differs in SM or VRAM; "
                                 "the GPU order is kept (swap --gpu-ids / --peer-device by hand if it fits)\n", peer);
                } else {
                    opts.gpu_ids[0] = peer;
                    opts.peer_device = prim;
                    std::fprintf(stderr, "[nc] --peer-auto: GPU %d (faster host link) is now the primary, GPU %d the peer\n",
                                 peer, prim);
                }
            }
        }
    }

    // Load tokenizer when needed
    TekkenTokenizer tok;
    std::string err;
    if (!do_serve && (http_port > 0 || do_bench || !chat_msg.empty() || !prompt_txt.empty() || gen_n > 0)) {
        auto tt0 = std::chrono::steady_clock::now();
        if (!tok.load_auto(opts.model_dir, err)) {
            std::fprintf(stderr, "ERROR loading tokenizer: %s\n", err.c_str());
            return 1;
        }
        double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
        std::fprintf(stderr, "[nc] Tekken v15 tokenizer loaded (%d vocab) in %.2fs\n", tok.vocab_size, ts);
    }

    NcEngine eng;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "ERROR loading engine: %s\n", err.c_str());
        return 1;
    }

    opts = eng.options(); // Use the resolved drafter and cache on every front end.
    if (do_serve) return run_serve(eng, opts);
    if (http_port > 0) {
        http_cfg.port = http_port;
        http_cfg.default_reasoning_effort = reasoning_effort;
        http_cfg.default_temp = temp;
        http_cfg.default_top_p = top_p;
        http_cfg.default_min_p = min_p;
        http_cfg.default_top_k = top_k;
        http_cfg.default_seed = seed;
        http_cfg.has_default_seed = seed_explicit;
        http_cfg.default_max_tokens = (gen_n > 128) ? gen_n : 2048;
        return run_openai_http_server(eng, tok, opts, http_cfg, sample_logits);
    }

    if (do_bench) {
        auto pp_lens = parse_csv_ints(pp_csv);
        std::printf("\n| Mode | GPUs | Prompt (tok) | Gen (tok) | pp (tok/s) | tg (tok/s) | VRAM Hit%% | Promotes |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

        // Build deterministic realistic English+code token sequence so MoE routing & MTP acceptance match real workloads
                std::string seed_text =
            "A hybrid Mixture-of-Experts language model combines linear-time Gated Delta Product recurrence layers "
            "with periodic DeepSeek Sparse Attention layers and latent routed experts quantized in OCP MXFP4. "
            "During inference on multi-GPU workstations, hot experts stay pinned in GPU VRAM while cold experts "
            "execute on multi-threaded AVX2 CPU cores overlapped with the mixer block. "
            "def fibonacci(n: int) -> int:\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n\n";
        std::vector<int> unit = tok.encode_plain(seed_text);
        if (unit.empty()) unit = {1500, 1600, 1700, 1800};
        std::vector<int> tail = tok.encode_plain(
            "Summarize the architecture and write a concise Python implementation of binary search.");
        auto make_prompt = [&](int pp_n) {
            std::vector<int> pr;
            pr.reserve((size_t)pp_n + 64);
            pr.push_back(TekkenTokenizer::ID_BOS);
            pr.push_back(TekkenTokenizer::ID_INST);
            while ((int)pr.size() + (int)tail.size() + 1 < pp_n) {
                pr.insert(pr.end(), unit.begin(), unit.end());
            }
            pr.resize((size_t)std::max(2, pp_n - (int)tail.size() - 1));
            pr.insert(pr.end(), tail.begin(), tail.end());
            pr.push_back(TekkenTokenizer::ID_INST_END);
            if ((int)pr.size() > pp_n) pr.resize((size_t)pp_n);
            return pr;
        };

        for (int pp_n : pp_lens) {
            if (pp_n + bench_tg > opts.max_ctx) {
                std::fprintf(stderr, "[bench] skipping pp=%d + tg=%d > ctx=%d\n", pp_n, bench_tg, opts.max_ctx);
                continue;
            }
            auto cur_prompt = make_prompt(pp_n);
            for (int rep = 0; rep < bench_repeats; ++rep) {
                eng.reset_state();
                eng.reset_stats();
                int next_id = 0;
                auto t0 = std::chrono::steady_clock::now();
                if (!eng.forward_tokens(cur_prompt.data(), pp_n, false, nullptr, &next_id, err)) {
                    std::fprintf(stderr, "BENCH ERROR (pp): %s\n", err.c_str());
                    return 1;
                }
                auto t1 = std::chrono::steady_clock::now();
                double pp_s = std::chrono::duration<double>(t1 - t0).count();
                double pp_tps = (double)pp_n / pp_s;
                // Part C-measure: prefill-phase dispatch readout (stats reset for tg next).
                {
                    const auto& pst = eng.stats();
                    if (pst.total_expert_lookups > 0) {
                        const double pcie_gbs = pst.pcie_wall_ms > 1e-9
                            ? (double)pst.pcie_cold_bytes / (pst.pcie_wall_ms / 1000.0) / 1e9 : 0.0;
                        std::fprintf(stderr,
                            "[nc] pp-dispatch: VRAM %llu/%llu (%.1f%%) | PCIe cold %llu experts %llu toks %.2f GiB @ %.2f GB/s (%.1f ms) | CPU misses %llu | waits router %.1fms bucket %.1fms cold %.1fms h2d %.1fms routerlat %.1fms cpuwait %.1fms predisp %.1fms finsync %.1fms gpu[gdp%.0f dsa%.0f dens%.0f hot%.0f coldH2D%.0f coldK%.0f] | cold hist [1:%llu 2-4:%llu 5-16:%llu 17-32:%llu 33-64:%llu 65+:%llu]\n",
                            (unsigned long long)pst.vram_expert_hits, (unsigned long long)pst.total_expert_lookups,
                            100.0 * (double)pst.vram_expert_hits / (double)std::max<uint64_t>(1, pst.total_expert_lookups),
                            (unsigned long long)pst.cold_experts, (unsigned long long)pst.pcie_expert_lookups,
                            (double)pst.pcie_cold_bytes / (1024.0 * 1024.0 * 1024.0), pcie_gbs, pst.pcie_wall_ms,
                            (unsigned long long)pst.cpu_expert_misses,
                            pst.t_router_wait_ms, pst.t_bucket_ms, pst.t_cold_ms, pst.t_h2d_groups_ms, pst.t_router_lat_ms, pst.t_cpu_wait_ms, pst.t_pre_dispatch_ms, pst.t_final_sync_ms, pst.t_gpu_gdp_ms, pst.t_gpu_dsa_ms, pst.t_gpu_dense_shared_ms, pst.t_gpu_hotmoe_ms, pst.t_gpu_cold_h2d_ms, pst.t_gpu_cold_kernel_ms,
                            (unsigned long long)pst.cold_hist[0], (unsigned long long)pst.cold_hist[1],
                            (unsigned long long)pst.cold_hist[2], (unsigned long long)pst.cold_hist[3],
                            (unsigned long long)pst.cold_hist[4], (unsigned long long)pst.cold_hist[5]);
                    }
                }

                eng.reset_stats();
                auto tg0 = std::chrono::steady_clock::now();
                int generated = 0;
                while (generated < bench_tg) {
                    if (next_id == TekkenTokenizer::ID_EOS) next_id = 1500 + (generated % 5000);
                    if (eng.dmtp5_loaded()) {
                        std::vector<int> step_toks;
                        if (!eng.step_dmtp5_greedy(next_id, step_toks, err)) {
                            std::fprintf(stderr, "BENCH ERROR (dmtp5): %s\n", err.c_str());
                            return 1;
                        }
                        generated += (int)step_toks.size();
                        next_id = step_toks.back();
                    } else if (opts.draft_enabled(opts.load_mtp, 0)) {
                        std::vector<int> step_toks;
                        if (!eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)) {
                            std::fprintf(stderr, "BENCH ERROR (mtp): %s\n", err.c_str());
                            return 1;
                        }
                        generated += (int)step_toks.size();
                        next_id = step_toks.back();
                    } else {
                        if (!eng.forward_tokens(&next_id, 1, false, nullptr, &next_id, err)) {
                            std::fprintf(stderr, "BENCH ERROR (tg): %s\n", err.c_str());
                            return 1;
                        }
                        generated++;
                    }
                }
                auto tg1 = std::chrono::steady_clock::now();
                double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
                double tg_tps = (double)generated / tg_s;

                const auto& st = eng.stats();
                double hit_pct = st.total_expert_lookups > 0
                    ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
                const char* mode_lbl =
#ifdef NEMOCHONK_FULL
                                     !opts.dflash2_dir.empty() ? "DFlash2" :
#endif
                                     eng.dmtp5_loaded() ? "DMTP5" :
                                     (opts.load_mtp && opts.lookup_min_match > 0) ? "MTP+Lookup"
                                     : (opts.load_mtp ? "MTP" : (opts.lookup_min_match > 0 ? "Lookup" : "Base"));
                std::printf("| %s | %d | %d | %d | %.2f | %.2f | %.1f%% | %llu |\n",
                            mode_lbl,
                            eng.placement().num_gpus, pp_n, generated, pp_tps, tg_tps, hit_pct,
                            (unsigned long long)st.lru_promotions);
    if (st.mtp_steps > 0 && !eng.dmtp5_loaded()) {
        std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
    if (eng.dmtp5_loaded() && st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] DMTP-5: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
    if (st.lookup_steps > 0) {
        std::fprintf(stderr, "[nc] Lookup: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted,
                     100.0 * (double)st.lookup_accepted / std::max<double>(1.0, (double)st.lookup_drafted),
                     (double)(st.lookup_accepted + st.lookup_steps) / (double)st.lookup_steps);
    }
    if (st.elastic_borrows > 0 || st.elastic_returns > 0) {
        std::fprintf(stderr, "[nc] Elastic VMM: borrowed=%llu chunks, returned=%llu chunks\n",
                     (unsigned long long)st.elastic_borrows, (unsigned long long)st.elastic_returns);
    }
    // Part C-measure: expert-dispatch split readout (VRAM | PCIe | CPU).
    if (st.total_expert_lookups > 0) {
        const double pcie_gbs = st.pcie_wall_ms > 1e-9
            ? (double)st.pcie_cold_bytes / (st.pcie_wall_ms / 1000.0) / 1e9 : 0.0;
        std::fprintf(stderr,
            "[nc] dispatch: VRAM %llu/%llu (%.1f%%) | PCIe cold %llu experts %llu toks %.2f GiB @ %.1f GB/s (%.1f ms) | CPU misses %llu | waits router %.1fms bucket %.1fms cold %.1fms h2d %.1fms routerlat %.1fms cpuwait %.1fms predisp %.1fms finsync %.1fms gpu[gdp%.0f dsa%.0f dens%.0f hot%.0f coldH2D%.0f coldK%.0f] | cold hist [1:%llu 2-4:%llu 5-16:%llu 17-32:%llu 33-64:%llu 65+:%llu]\n",
            (unsigned long long)st.vram_expert_hits, (unsigned long long)st.total_expert_lookups,
            100.0 * (double)st.vram_expert_hits / (double)std::max<uint64_t>(1, st.total_expert_lookups),
            (unsigned long long)st.cold_experts, (unsigned long long)st.pcie_expert_lookups,
            (double)st.pcie_cold_bytes / (1024.0 * 1024.0 * 1024.0), pcie_gbs, st.pcie_wall_ms,
            (unsigned long long)st.cpu_expert_misses,
            st.t_router_wait_ms, st.t_bucket_ms, st.t_cold_ms, st.t_h2d_groups_ms, st.t_router_lat_ms, st.t_cpu_wait_ms, st.t_pre_dispatch_ms, st.t_final_sync_ms, st.t_gpu_gdp_ms, st.t_gpu_dsa_ms, st.t_gpu_dense_shared_ms, st.t_gpu_hotmoe_ms, st.t_gpu_cold_h2d_ms, st.t_gpu_cold_kernel_ms,
            (unsigned long long)st.cold_hist[0], (unsigned long long)st.cold_hist[1],
            (unsigned long long)st.cold_hist[2], (unsigned long long)st.cold_hist[3],
            (unsigned long long)st.cold_hist[4], (unsigned long long)st.cold_hist[5]);
    }
                std::fflush(stdout);
            }
        }
        return 0;
    }

    // Build prompt token IDs
    std::vector<int> prompt_ids;
    if (!ids_csv.empty()) {
        prompt_ids = parse_csv_ints(ids_csv);
    } else if (!chat_msg.empty()) {
        prompt_ids = tok.encode_chat_v15(chat_msg, system_msg, reasoning_effort);
    } else if (!prompt_txt.empty()) {
        prompt_ids.push_back(TekkenTokenizer::ID_BOS);
        auto e = tok.encode_plain(prompt_txt);
        prompt_ids.insert(prompt_ids.end(), e.begin(), e.end());
    } else {
        std::fprintf(stderr, "ERROR: provide --chat, --prompt, --ids, --bench, or --serve\n");
        return 2;
    }

    if (!dump_prompt_ids_path.empty()) {
        std::ofstream out(dump_prompt_ids_path, std::ios::binary);
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (i) out << ',';
            out << prompt_ids[i];
        }
        std::fprintf(stderr, "[nc] dumped %zu prompt ids to %s\n",
                     prompt_ids.size(), dump_prompt_ids_path.c_str());
        return 0;
    }
    std::fprintf(stderr, "[nc] Prompt tokens (%zu):", prompt_ids.size());
    for (size_t i = 0; i < std::min<size_t>(24, prompt_ids.size()); ++i) std::fprintf(stderr, " %d", prompt_ids[i]);
    if (prompt_ids.size() > 24) std::fprintf(stderr, " ...");
    std::fprintf(stderr, "\n");

    std::mt19937_64 rng(seed);
    std::vector<float> logits;
    int next_id = 0;
    bool need_logits = (temp > 0.0f) || !opts.dump_taps_dir.empty();

    auto t_pp0 = std::chrono::steady_clock::now();
    if (!image_path.empty()) {
        if (!eng.has_mmproj()) {
            std::fprintf(stderr, "ERROR: --image requires --mmproj PATH\n");
            return 2;
        }
        std::vector<uint16_t> img_bf16;
        int img_toks = 0;
        if (!eng.encode_image_file(image_path, img_bf16, img_toks, err)) {
            std::fprintf(stderr, "ERROR encoding image: %s\n", err.c_str());
            return 1;
        }
        // Inject image embeddings right after [INST] (or BOS if --prompt)
        int split_idx = 1;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (prompt_ids[i] == TekkenTokenizer::ID_INST) { split_idx = (int)i + 1; break; }
        }
        if (!eng.forward_tokens(prompt_ids.data(), split_idx, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in prefill prefix: %s\n", err.c_str());
            return 1;
        }
        if (!eng.forward_embeddings_bf16(img_bf16.data(), img_toks, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in image prefill: %s\n", err.c_str());
            return 1;
        }
        const int img_end_id = 13; // [IMG_END]
        if (!eng.forward_tokens(&img_end_id, 1, false, nullptr, nullptr, err)) {
            std::fprintf(stderr, "ERROR in image_end prefill: %s\n", err.c_str());
            return 1;
        }
        if (!eng.forward_tokens(prompt_ids.data() + split_idx, (int)prompt_ids.size() - split_idx,
                                need_logits, need_logits ? &logits : nullptr, &next_id, err)) {
            std::fprintf(stderr, "ERROR in prefill suffix: %s\n", err.c_str());
            return 1;
        }
    } else if (!eng.forward_tokens(prompt_ids.data(), (int)prompt_ids.size(), need_logits,
                            need_logits ? &logits : nullptr, &next_id, err)) {
        std::fprintf(stderr, "ERROR in prefill: %s\n", err.c_str());
        return 1;
    }
    auto t_pp1 = std::chrono::steady_clock::now();
    double pp_s = std::chrono::duration<double>(t_pp1 - t_pp0).count();

    if (!opts.dump_taps_dir.empty() && !logits.empty()) {
        std::vector<std::pair<float, int>> top;
        top.reserve(logits.size());
        for (int i = 0; i < (int)logits.size(); ++i) top.push_back({logits[(size_t)i], i});
        std::partial_sort(top.begin(), top.begin() + 32, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::ofstream ofs(opts.dump_taps_dir + "/logits_top32.txt");
        for (int i = 0; i < 32; ++i) {
            ofs << i << "\t" << top[(size_t)i].second << "\t" << top[(size_t)i].first
                << "\t" << tok.decode_token(top[(size_t)i].second, true) << "\n";
        }
        std::ofstream lbin(opts.dump_taps_dir + "/last_logits.bin", std::ios::binary);
        lbin.write(reinterpret_cast<const char*>(logits.data()), (std::streamsize)(logits.size() * sizeof(float)));
        std::fprintf(stderr, "[nc] Dumped parity taps + top-32 logits to %s\n", opts.dump_taps_dir.c_str());
    }

    if (temp > 0.0f) next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);

    eng.reset_stats();
    auto t_tg0 = std::chrono::steady_clock::now();
    int gen_cnt = 0;
    std::vector<int> gen_ids;
    while (gen_cnt < gen_n) {
        gen_ids.push_back(next_id);
        std::string piece = tok.decode_token(next_id, false);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        gen_cnt++;
        if (next_id == TekkenTokenizer::ID_EOS) break;
        if (gen_cnt >= gen_n) break;

        if ((eng.dmtp5_loaded() && temp <= 0.0f) || opts.draft_enabled(opts.load_mtp, temp)) {
            std::vector<int> step_toks;
            const bool step_ok = (eng.dmtp5_loaded() && temp <= 0.0f)
                ? eng.step_dmtp5_greedy(next_id, step_toks, err)
                : temp <= 0.0f
                    ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)
                    : eng.step_mtp_sample(next_id, opts.mtp_depth, NcSamplingParams{temp, top_p, min_p, top_k}, rng,
                                          step_toks, err);
            if (!step_ok) {
                std::fprintf(stderr, "\nERROR in MTP decode: %s\n", err.c_str());
                return 1;
            }
            for (size_t si = 0; si + 1 < step_toks.size() && gen_cnt < gen_n; ++si) {
                int tid = step_toks[si];
                gen_ids.push_back(tid);
                std::string sp = tok.decode_token(tid, false);
                std::fwrite(sp.data(), 1, sp.size(), stdout);
                std::fflush(stdout);
                gen_cnt++;
                if (tid == TekkenTokenizer::ID_EOS) { next_id = tid; break; }
            }
            if (next_id == TekkenTokenizer::ID_EOS || gen_cnt >= gen_n) break;
            next_id = step_toks.back();
        } else {
            if (!eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                std::fprintf(stderr, "\nERROR in decode: %s\n", err.c_str());
                return 1;
            }
        }
    }
    auto t_tg1 = std::chrono::steady_clock::now();
    double tg_s = std::chrono::duration<double>(t_tg1 - t_tg0).count();

    const auto& st = eng.stats();
    double hit_pct = st.total_expert_lookups > 0
        ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
    std::fprintf(stderr, "\n[nc] pp: %zu tok in %.3fs (%.2f tok/s) | tg: %d tok in %.3fs (%.2f tok/s) | VRAM expert hits: %.1f%% (%llu/%llu, promos=%llu)\n",
                 prompt_ids.size(), pp_s, (double)prompt_ids.size() / std::max(pp_s, 1e-9),
                 gen_cnt, tg_s, (double)std::max(0, gen_cnt - 1) / std::max(tg_s, 1e-9),
                 hit_pct, (unsigned long long)(st.vram_expert_hits + st.peer_expert_hits),
                 (unsigned long long)st.total_expert_lookups,
                 (unsigned long long)st.lru_promotions);
    if (st.mtp_steps > 0 && !eng.dmtp5_loaded()) {
        std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
    if (eng.dmtp5_loaded() && st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] DMTP-5: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
    if (st.lookup_steps > 0) {
        std::fprintf(stderr, "[nc] Lookup: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted,
                     100.0 * (double)st.lookup_accepted / std::max<double>(1.0, (double)st.lookup_drafted),
                     (double)(st.lookup_accepted + st.lookup_steps) / (double)st.lookup_steps);
    }
    if (st.elastic_borrows > 0 || st.elastic_returns > 0) {
        std::fprintf(stderr, "[nc] Elastic VMM: borrowed=%llu chunks, returned=%llu chunks\n",
                     (unsigned long long)st.elastic_borrows, (unsigned long long)st.elastic_returns);
    }
    // Part C-measure: expert-dispatch split readout (VRAM | PCIe | CPU).
    if (st.total_expert_lookups > 0) {
        const double pcie_gbs = st.pcie_wall_ms > 1e-9
            ? (double)st.pcie_cold_bytes / (st.pcie_wall_ms / 1000.0) / 1e9 : 0.0;
        std::fprintf(stderr,
            "[nc] dispatch: VRAM %llu/%llu (%.1f%%) | PCIe cold %llu experts %llu toks %.2f GiB @ %.1f GB/s (%.1f ms) | CPU misses %llu | waits router %.1fms bucket %.1fms cold %.1fms h2d %.1fms routerlat %.1fms cpuwait %.1fms predisp %.1fms finsync %.1fms gpu[gdp%.0f dsa%.0f dens%.0f hot%.0f coldH2D%.0f coldK%.0f] | cold hist [1:%llu 2-4:%llu 5-16:%llu 17-32:%llu 33-64:%llu 65+:%llu]\n",
            (unsigned long long)st.vram_expert_hits, (unsigned long long)st.total_expert_lookups,
            100.0 * (double)st.vram_expert_hits / (double)std::max<uint64_t>(1, st.total_expert_lookups),
            (unsigned long long)st.cold_experts, (unsigned long long)st.pcie_expert_lookups,
            (double)st.pcie_cold_bytes / (1024.0 * 1024.0 * 1024.0), pcie_gbs, st.pcie_wall_ms,
            (unsigned long long)st.cpu_expert_misses,
            st.t_router_wait_ms, st.t_bucket_ms, st.t_cold_ms, st.t_h2d_groups_ms, st.t_router_lat_ms, st.t_cpu_wait_ms, st.t_pre_dispatch_ms, st.t_final_sync_ms, st.t_gpu_gdp_ms, st.t_gpu_dsa_ms, st.t_gpu_dense_shared_ms, st.t_gpu_hotmoe_ms, st.t_gpu_cold_h2d_ms, st.t_gpu_cold_kernel_ms,
            (unsigned long long)st.cold_hist[0], (unsigned long long)st.cold_hist[1],
            (unsigned long long)st.cold_hist[2], (unsigned long long)st.cold_hist[3],
            (unsigned long long)st.cold_hist[4], (unsigned long long)st.cold_hist[5]);
    }
    return 0;
}
