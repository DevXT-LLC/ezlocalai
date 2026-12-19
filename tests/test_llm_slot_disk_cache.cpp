#include "ezlocalai/llm_slot_disk_cache.hpp"
#include "ezlocalai/environment_defaults.hpp"
#include "ezlocalai/native_server.hpp"
#include "ezlocalai/process.hpp"
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;
using Json = nlohmann::json;

namespace {

int g_passed = 0;

void expect(bool condition, const std::string &message) {
    if (!condition) {
        throw std::runtime_error("FAIL: " + message);
    }
    ++g_passed;
}

std::string read_text(const fs::path &path) {
    std::ifstream in(path);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_bytes(const fs::path &path, size_t count, char fill = 'S') {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << std::string(count, fill);
    out.flush();
    expect(out.good(), "write_bytes succeeded: " + path.string());
}

int available_port() {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    expect(fd >= 0, "socket");
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    expect(::bind(fd, reinterpret_cast<sockaddr *>(&a), sizeof(a)) == 0, "bind port");
    socklen_t n = sizeof(a);
    getsockname(fd, reinterpret_cast<sockaddr *>(&a), &n);
    close(fd);
    return ntohs(a.sin_port);
}

size_t count_substring(const std::string &haystack, const std::string &needle) {
    if (needle.empty()) return 0;
    size_t count = 0;
    for (size_t pos = 0; (pos = haystack.find(needle, pos)) != std::string::npos; pos += needle.size()) {
        ++count;
    }
    return count;
}

ezlocalai::LlmCacheEnvironment make_env(const std::map<std::string, std::string> &vars) {
    return [vars](const std::string &key, const std::string &fallback) {
        const auto it = vars.find(key);
        return it == vars.end() ? fallback : it->second;
    };
}

// Lightweight HTTP capture server for verifying NativeServer registration & heartbeat payloads.
class HeartbeatCapture {
public:
    HeartbeatCapture() {
        fd_ = socket(AF_INET, SOCK_STREAM, 0);
        expect(fd_ >= 0, "capture socket");
        int reuse = 1;
        setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        expect(::bind(fd_, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0, "capture bind");
        expect(listen(fd_, 16) == 0, "capture listen");
        socklen_t len = sizeof(addr);
        getsockname(fd_, reinterpret_cast<sockaddr *>(&addr), &len);
        port_ = ntohs(addr.sin_port);
        thread_ = std::thread(&HeartbeatCapture::run, this);
    }

    ~HeartbeatCapture() {
        stop_ = true;
        if (fd_ >= 0) close(fd_);
        if (thread_.joinable()) thread_.join();
    }

    std::string url() const { return "http://127.0.0.1:" + std::to_string(port_); }

    std::vector<Json> wait_for_messages(size_t min_count, int timeout_ms = 10000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (messages_.size() >= min_count) return messages_;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        std::lock_guard<std::mutex> lock(mutex_);
        return messages_;
    }

private:
    void run() {
        while (!stop_) {
            pollfd pfd{fd_, POLLIN, 0};
            if (poll(&pfd, 1, 50) <= 0) continue;
            const int peer = accept(fd_, nullptr, nullptr);
            if (peer < 0) continue;
            timeval tv{2, 0};
            setsockopt(peer, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            std::string req;
            char buf[4096];
            size_t expected = std::string::npos;
            while (req.size() < expected) {
                const auto n = recv(peer, buf, sizeof(buf), 0);
                if (n <= 0) break;
                req.append(buf, static_cast<size_t>(n));
                const auto hdr = req.find("\r\n\r\n");
                if (hdr != std::string::npos) {
                    const auto cl = req.find("Content-Length: ");
                    expected = hdr + 4 + (cl == std::string::npos ? 0 : std::stoul(req.substr(cl + 16)));
                }
            }
            const auto hdr = req.find("\r\n\r\n");
            if (hdr != std::string::npos) {
                const std::string body = req.substr(hdr + 4);
                try {
                    auto parsed = Json::parse(body);
                    if (req.find("POST /v1/router/register ") == 0 || req.find("POST /v1/router/heartbeat ") == 0) {
                        std::lock_guard<std::mutex> lock(mutex_);
                        messages_.push_back(std::move(parsed));
                    }
                } catch (...) {}
            }
            const std::string reply = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}";
            send(peer, reply.data(), reply.size(), MSG_NOSIGNAL);
            close(peer);
        }
    }

    int fd_ = -1;
    int port_ = 0;
    std::atomic<bool> stop_{false};
    std::mutex mutex_;
    std::vector<Json> messages_;
    std::thread thread_;
};

void test_config_parsing(const fs::path &root) {
    // 1. Defaults with EZLOCALAI_DATA_DIR / MODELS_PATH / fallback
    {
        const auto cfg = ezlocalai::resolve_llm_slot_disk_cache_config(make_env({{"EZLOCALAI_DATA_DIR", "/var/ezdata"}}));
        expect(cfg.enabled, "default config enabled");
        expect(cfg.directory == fs::path("/var/ezdata/slot_cache"), "uses EZLOCALAI_DATA_DIR/slot_cache");
        expect(cfg.configured_max_mib == 32768, "default max_mib is 32768");
        expect(cfg.disk_margin_mib == 8192, "default disk_margin_mib is 8192");
        expect(cfg.min_tokens == 4096, "default min_tokens is 4096");
        expect(cfg.always_spill_tokens == 16384, "default always_spill_tokens is 16384");
        expect(cfg.delta_tokens == 8192, "default delta_tokens is 8192");
    }
    {
        const auto cfg = ezlocalai::resolve_llm_slot_disk_cache_config(make_env({{"MODELS_PATH", "/app/models"}}));
        expect(cfg.enabled && cfg.directory == fs::path("/app/models/slot_cache"), "falls back to MODELS_PATH/slot_cache");
    }
    {
        const auto cfg = ezlocalai::resolve_llm_slot_disk_cache_config(make_env({}));
        expect(cfg.enabled && cfg.directory == fs::path("data/slot_cache"), "falls back to data/slot_cache when env unset");
    }

    // 2. Explicit disable tokens on LLM_SLOT_CACHE_DIR
    for (const char *val : {"", "  ", "off", "OFF", "none", "None", "false", "no", "disabled", "0"}) {
        const auto cfg = ezlocalai::resolve_llm_slot_disk_cache_config(make_env({{"LLM_SLOT_CACHE_DIR", val}}));
        expect(!cfg.enabled, std::string("LLM_SLOT_CACHE_DIR='") + val + "' disables cache");
    }

    // 3. Explicit disable tokens on LLM_SLOT_CACHE_MAX_MIB
    for (const char *val : {"0", "-10", "off", "false", "no", "disabled", "none"}) {
        const auto cfg = ezlocalai::resolve_llm_slot_disk_cache_config(make_env({
            {"LLM_SLOT_CACHE_DIR", (root / "cfg-dir").string()},
            {"LLM_SLOT_CACHE_MAX_MIB", val},
        }));
        expect(!cfg.enabled && cfg.effective_max_mib == 0, std::string("LLM_SLOT_CACHE_MAX_MIB='") + val + "' disables cache");
    }

    // 4. Custom numeric settings + invalid fallbacks + clamping
    {
        const auto cfg = ezlocalai::resolve_llm_slot_disk_cache_config(make_env({
            {"LLM_SLOT_CACHE_DIR", (root / "custom-dir").string()},
            {"LLM_SLOT_CACHE_MAX_MIB", "16384"},
            {"LLM_SLOT_CACHE_DISK_MARGIN_MIB", "4096"},
            {"LLM_SLOT_CACHE_MIN_TOKENS", "2048"},
            {"LLM_SLOT_CACHE_ALWAYS_SPILL_TOKENS", "8192"},
            {"LLM_SLOT_CACHE_DELTA_TOKENS", "4096"},
            {"LLM_SLOT_CACHE_TIMEOUT_SECONDS", "999"},
        }));
        expect(cfg.enabled, "custom config enabled");
        expect(cfg.configured_max_mib == 16384, "custom max_mib");
        expect(cfg.disk_margin_mib == 4096, "custom disk_margin_mib");
        expect(cfg.min_tokens == 2048, "custom min_tokens");
        expect(cfg.always_spill_tokens == 8192, "custom always_spill_tokens");
        expect(cfg.delta_tokens == 4096, "custom delta_tokens");
        expect(cfg.timeout_seconds == 120, "timeout clamped to 120s");
    }
    {
        const auto cfg = ezlocalai::resolve_llm_slot_disk_cache_config(make_env({
            {"LLM_SLOT_CACHE_DIR", (root / "invalid-num").string()},
            {"LLM_SLOT_CACHE_MAX_MIB", "not-a-number"},
            {"LLM_SLOT_CACHE_DISK_MARGIN_MIB", "-50"},
            {"LLM_SLOT_CACHE_MIN_TOKENS", "-1"},
            {"LLM_SLOT_CACHE_DELTA_TOKENS", "-5"},
            {"LLM_SLOT_CACHE_TIMEOUT_SECONDS", "0"},
        }));
        expect(cfg.enabled && cfg.configured_max_mib == 32768, "invalid max_mib falls back to 32768");
        expect(cfg.disk_margin_mib == 0 && cfg.min_tokens == 0 && cfg.delta_tokens == 0, "negative thresholds clamp to 0");
        expect(cfg.timeout_seconds == 1, "timeout clamps to min 1s");
    }

    // 5. Unwritable path disables gracefully (cannot create directory when parent is a regular file)
    {
        const fs::path blocker = root / "not-a-dir";
        write_bytes(blocker, 16);
        auto cfg = ezlocalai::resolve_llm_slot_disk_cache_config(make_env({
            {"LLM_SLOT_CACHE_DIR", (blocker / "slot_cache").string()},
        }));
        ezlocalai::LlmSlotDiskCache cache(cfg);
        expect(!cache.enabled(), "unwritable directory disables gracefully");
        expect(!cache.disable_reason().empty(), "disable reason populated");
    }
}

void test_disk_margin_clamping(const fs::path &root) {
    constexpr uint64_t MiB = 1024ULL * 1024ULL;

    // 1. Free disk clamps effective_max_mib below configured_max_mib
    {
        ezlocalai::LlmSlotDiskCacheConfig cfg;
        cfg.enabled = true;
        cfg.directory = root / "clamp-1";
        cfg.configured_max_mib = 32768;
        cfg.disk_margin_mib = 8192;
        ezlocalai::LlmSlotDiskCache cache(cfg, [](const fs::path &) {
            return ezlocalai::SlotDiskSpace{20480ULL * MiB, 100000ULL * MiB, true};
        });
        expect(cache.enabled(), "enabled with headroom above margin");
        expect(cache.telemetry().max_mib == 12288, "effective_max_mib clamped to 20480 - 8192 = 12288");
    }

    // 2. Insufficient disk space below margin disables gracefully
    {
        ezlocalai::LlmSlotDiskCacheConfig cfg;
        cfg.enabled = true;
        cfg.directory = root / "clamp-low";
        cfg.configured_max_mib = 32768;
        cfg.disk_margin_mib = 8192;
        ezlocalai::LlmSlotDiskCache cache(cfg, [](const fs::path &) {
            return ezlocalai::SlotDiskSpace{6000ULL * MiB, 100000ULL * MiB, true};
        });
        expect(!cache.enabled() && cache.telemetry().max_mib == 0, "disabled when free space < disk_margin_mib");
    }

    // 3. Space probe failure disables gracefully
    {
        ezlocalai::LlmSlotDiskCacheConfig cfg;
        cfg.enabled = true;
        cfg.directory = root / "clamp-fail";
        cfg.configured_max_mib = 32768;
        cfg.disk_margin_mib = 8192;
        ezlocalai::LlmSlotDiskCache cache(cfg, [](const fs::path &) {
            return ezlocalai::SlotDiskSpace{0, 0, false};
        });
        expect(!cache.enabled(), "disabled when disk space probe fails");
    }

    // 4. Dynamic margin eviction on save when external process eats free space
    {
        ezlocalai::LlmSlotDiskCacheConfig cfg;
        cfg.enabled = true;
        cfg.directory = root / "clamp-evict";
        cfg.configured_max_mib = 100;
        cfg.disk_margin_mib = 10;
        cfg.min_tokens = 100;
        cfg.always_spill_tokens = 100;
        uint64_t avail_mib = 50;
        int64_t now = 1000;
        ezlocalai::LlmSlotDiskCache cache(
            cfg,
            [&](const fs::path &) { return ezlocalai::SlotDiskSpace{avail_mib * MiB, 100ULL * MiB, true}; },
            [&]() { return now; });

        const auto fn1 = ezlocalai::slot_cache_filename("m", "Q4_K_XL", 65536, "q4_0", "k1");
        write_bytes(cfg.directory / fn1, 3ULL * MiB);
        expect(cache.note_save_success("m", "Q4_K_XL", 65536, "q4_0", "k1", 5000), "save k1 ok");
        now += 10;

        // Now free disk drops to 8 MiB (< 10 MiB margin) right when k2 (2 MiB) is saved
        avail_mib = 8;
        const auto fn2 = ezlocalai::slot_cache_filename("m", "Q4_K_XL", 65536, "q4_0", "k2");
        write_bytes(cfg.directory / fn2, 2ULL * MiB);
        expect(cache.note_save_success("m", "Q4_K_XL", 65536, "q4_0", "k2", 5000), "save k2 evicts k1 to restore 10 MiB margin");
        expect(!fs::exists(cfg.directory / fn1), "k1 deleted to reclaim margin");
        expect(fs::exists(cfg.directory / fn2), "k2 retained after k1 reclaimed margin");
    }
}

void test_hashing_and_invalidation(const fs::path &root) {
    // 1. Safe hex filename & path traversal immunity
    const std::string hostile = "../../../etc/passwd\0;rm -rf /";
    const auto fn = ezlocalai::slot_cache_filename("org/model", "Q4_K_XL", 131072, "q4_0", hostile);
    expect(ezlocalai::is_valid_slot_cache_filename(fn), "hostile key yields strict 64-hex .bin filename");
    expect(fn.find('/') == std::string::npos && fn.find("..") == std::string::npos, "zero path traversal characters");

    // 2. Trimming & WorkerRouter digest contract (lowercase 64-hex sha256(trimmed_key))
    const auto d1 = ezlocalai::slot_cache_key_digest("  subagent-42 \n");
    const auto d2 = ezlocalai::slot_cache_key_digest("subagent-42");
    expect(d1 == d2 && ezlocalai::is_valid_sha256_hex(d1), "key digest trims whitespace and emits 64 lowercase hex");
    expect(d1 == ezlocalai::slot_cache_sha256_hex("subagent-42"), "key digest matches raw sha256(trimmed_key)");
    expect(ezlocalai::slot_cache_key_digest("   \t\r\n ").empty(), "whitespace-only key yields empty digest");

    // 3. Filename validation rejects malformed inputs
    expect(!ezlocalai::is_valid_slot_cache_filename("../" + fn), "rejects ../ prefix");
    expect(!ezlocalai::is_valid_slot_cache_filename(fn + ".extra"), "rejects extra suffix");
    std::string upper = fn;
    upper[0] = 'A';
    expect(!ezlocalai::is_valid_slot_cache_filename(upper), "rejects uppercase hex");

    // 4. Changing model, quant, ctx_size, or kv_cache_type changes both filename and model_fingerprint
    const auto base_fn = ezlocalai::slot_cache_filename("modelA", "Q4_K_XL", 65536, "q4_0", "conv-1");
    expect(base_fn != ezlocalai::slot_cache_filename("modelB", "Q4_K_XL", 65536, "q4_0", "conv-1"), "model_id invalidates");
    expect(base_fn != ezlocalai::slot_cache_filename("modelA", "Q8_0", 65536, "q4_0", "conv-1"), "quant invalidates");
    expect(base_fn != ezlocalai::slot_cache_filename("modelA", "Q4_K_XL", 131072, "q4_0", "conv-1"), "ctx_size invalidates");
    expect(base_fn != ezlocalai::slot_cache_filename("modelA", "Q4_K_XL", 65536, "f16", "conv-1"), "kv_cache_type invalidates");

    // 5. Stale model pruning
    constexpr uint64_t MiB = 1024ULL * 1024ULL;
    ezlocalai::LlmSlotDiskCacheConfig cfg;
    cfg.enabled = true;
    cfg.directory = root / "prune-stale";
    cfg.configured_max_mib = 1024;
    cfg.disk_margin_mib = 0;
    ezlocalai::LlmSlotDiskCache cache(cfg, [](const fs::path &) {
        return ezlocalai::SlotDiskSpace{10000ULL * MiB, 20000ULL * MiB, true};
    });

    const auto old_fn = ezlocalai::slot_cache_filename("old-model", "Q4_K_XL", 65536, "q4_0", "conv-1");
    const auto new_fn = ezlocalai::slot_cache_filename("new-model", "Q4_K_XL", 65536, "q4_0", "conv-1");
    write_bytes(cfg.directory / old_fn, 4096);
    write_bytes(cfg.directory / new_fn, 4096);
    expect(cache.note_save_success("old-model", "Q4_K_XL", 65536, "q4_0", "conv-1", 8000), "save old model");
    expect(cache.note_save_success("new-model", "Q4_K_XL", 65536, "q4_0", "conv-1", 8000), "save new model");

    const auto new_fp = ezlocalai::slot_cache_model_fingerprint("new-model", "Q4_K_XL", 65536, "q4_0");
    const size_t pruned = cache.prune_stale_fingerprints({new_fp});
    expect(pruned == 1, "pruned exactly 1 stale model entry");
    expect(!fs::exists(cfg.directory / old_fn), "stale model .bin deleted");
    expect(fs::exists(cfg.directory / new_fn), "active model .bin preserved");
    expect(cache.telemetry().entries == 1, "index has 1 active entry after prune");
}

void test_lru_eviction_and_restart_persistence(const fs::path &root) {
    constexpr uint64_t MiB = 1024ULL * 1024ULL;
    const fs::path dir = root / "lru-persist";
    int64_t now = 5000;
    auto make_cfg = [&]() {
        ezlocalai::LlmSlotDiskCacheConfig cfg;
        cfg.enabled = true;
        cfg.directory = dir;
        cfg.configured_max_mib = 4; // 4 MiB cap
        cfg.disk_margin_mib = 0;
        cfg.min_tokens = 100;
        cfg.always_spill_tokens = 100;
        return cfg;
    };
    auto big_disk = [](const fs::path &) {
        return ezlocalai::SlotDiskSpace{1024ULL * MiB, 2048ULL * MiB, true};
    };

    const auto fn1 = ezlocalai::slot_cache_filename("m", "Q4", 65536, "q4_0", "k1");
    const auto fn2 = ezlocalai::slot_cache_filename("m", "Q4", 65536, "q4_0", "k2");
    const auto fn3 = ezlocalai::slot_cache_filename("m", "Q4", 65536, "q4_0", "k3");

    {
        ezlocalai::LlmSlotDiskCache cache(make_cfg(), big_disk, [&]() { return now; });
        write_bytes(dir / fn1, 2ULL * MiB);
        expect(cache.note_save_success("m", "Q4", 65536, "q4_0", "k1", 5000), "save k1 (2 MiB)");
        now += 10;
        write_bytes(dir / fn2, 2ULL * MiB);
        expect(cache.note_save_success("m", "Q4", 65536, "q4_0", "k2", 5000), "save k2 (2 MiB)");
        now += 10;

        // Touch k1 via restore so k2 becomes the LRU victim!
        cache.note_restore_success("m", "Q4", 65536, "q4_0", "k1");
        now += 10;

        // Save k3 (2 MiB) -> total would be 6 MiB > 4 MiB cap -> must evict k2 (LRU), keeping k1 & k3!
        write_bytes(dir / fn3, 2ULL * MiB);
        expect(cache.note_save_success("m", "Q4", 65536, "q4_0", "k3", 5000), "save k3 (2 MiB)");
        expect(fs::exists(dir / fn1), "promoted MRU entry k1 survived LRU eviction");
        expect(!fs::exists(dir / fn2), "oldest LRU entry k2 evicted from disk");
        expect(fs::exists(dir / fn3), "newest entry k3 retained");
        expect(cache.telemetry().entries == 2 && cache.telemetry().used_mib == 4, "4 MiB used across 2 entries");
    }

    // Plant an orphan .bin file and a stale .tmp file, then restart cache!
    const fs::path orphan = dir / (ezlocalai::slot_cache_sha256_hex("orphan") + ".bin");
    const fs::path stale_tmp = dir / "index.json.tmp.99999.1";
    write_bytes(orphan, 1024);
    write_bytes(stale_tmp, 64);

    {
        ezlocalai::LlmSlotDiskCache recovered(make_cfg(), big_disk, [&]() { return now; });
        expect(recovered.enabled(), "recovered cache enabled");
        expect(recovered.telemetry().entries == 2, "recovered 2 valid entries from index.json");
        expect(recovered.telemetry().used_mib == 4, "recovered used_mib == 4");
        expect(!fs::exists(orphan), "orphaned .bin cleaned on restart");
        expect(!fs::exists(stale_tmp), "stale .tmp cleaned on restart");

        // After restart, RAM-hot LRU is empty, so both k1 and k3 are restorable from SSD!
        const auto r1 = recovered.lookup_restore_filename("m", "Q4", 65536, "q4_0", "k1");
        const auto r3 = recovered.lookup_restore_filename("m", "Q4", 65536, "q4_0", "k3");
        const auto r2 = recovered.lookup_restore_filename("m", "Q4", 65536, "q4_0", "k2");
        expect(r1 && *r1 == fn1, "k1 recoverable immediately after restart");
        expect(r3 && *r3 == fn3, "k3 recoverable immediately after restart");
        expect(!r2.has_value(), "evicted k2 absent after restart");

        // Warm digests advertise k3 (most recent) before k1!
        const auto digests = recovered.telemetry().warm_prompt_cache_digests;
        expect(digests.size() == 2, "2 warm digests recovered");
        expect(digests[0] == ezlocalai::slot_cache_key_digest("k3"), "k3 is MRU digest");
        expect(digests[1] == ezlocalai::slot_cache_key_digest("k1"), "k1 is second digest");
    }

    // Corrupted index.json recovers cleanly without throwing
    {
        std::ofstream(dir / "index.json", std::ios::trunc) << "{not valid json!!!";
        ezlocalai::LlmSlotDiskCache rebuilt(make_cfg(), big_disk, [&]() { return now; });
        expect(rebuilt.enabled() && rebuilt.telemetry().entries == 0, "corrupted index.json rebuilds cleanly");
    }
}

void test_ram_hot_fast_path_and_spill_policy(const fs::path &root) {
    constexpr uint64_t MiB = 1024ULL * 1024ULL;
    ezlocalai::LlmSlotDiskCacheConfig cfg;
    cfg.enabled = true;
    cfg.directory = root / "ram-policy";
    cfg.configured_max_mib = 1024;
    cfg.disk_margin_mib = 0;
    cfg.min_tokens = 4096;
    cfg.always_spill_tokens = 16384;

    int64_t now = 10000;
    ezlocalai::LlmSlotDiskCache cache(
        cfg,
        [](const fs::path &) { return ezlocalai::SlotDiskSpace{4096ULL * MiB, 8192ULL * MiB, true}; },
        [&]() { return now; });

    const std::string fp = ezlocalai::slot_cache_model_fingerprint("m", "Q4_K_XL", 65536, "q4_0");
    // Configure 1024 MiB RAM cache with q4_0 (48 KiB/token -> 8192 tokens ≈ 384 MiB, 4096 tokens ≈ 192 MiB)
    cache.configure_ram_cache(fp, 1024, "q4_0");

    // 1. Tiny prompt (< min_tokens = 4096) never spills even if pressure were high
    expect(!cache.record_completion_and_should_save("m", "Q4_K_XL", 65536, "q4_0", "tiny", 2048).has_value(),
        "tiny prompt below min_tokens does not spill");
    expect(cache.is_ram_hot(fp, ezlocalai::slot_cache_key_digest("tiny")), "tiny prompt is still marked RAM-hot");

    // 2. Medium prompt (8192 tokens) under low RAM pressure (< 70%) does NOT spill
    cache.clear_ram_cache(fp);
    expect(!cache.record_completion_and_should_save("m", "Q4_K_XL", 65536, "q4_0", "med1", 8192).has_value(),
        "medium prompt under low RAM pressure (< 70%) skips SSD write");
    expect(cache.ram_pressure(fp) < 0.70, "RAM pressure < 70% with single 8k prompt in 1 GiB");

    // 3. Long prompt (>= always_spill_tokens = 16384) ALWAYS spills even when RAM is nearly empty
    cache.clear_ram_cache(fp);
    cache.configure_ram_cache(fp, 65536, "q4_0"); // huge 64 GiB RAM cache -> tiny pressure (~1.2%)
    const auto long_fn = cache.record_completion_and_should_save("m", "Q4_K_XL", 65536, "q4_0", "long1", 16384);
    expect(long_fn.has_value(), "long prompt >= always_spill_tokens spills even at low RAM pressure");
    write_bytes(cfg.directory / *long_fn, 4096);
    expect(cache.note_save_success("m", "Q4_K_XL", 65536, "q4_0", "long1", 16384), "long1 saved");

    // 4. RAM-hot fast-path skip: long1 is currently RAM-hot -> lookup_restore_filename MUST return nullopt!
    expect(!cache.lookup_restore_filename("m", "Q4_K_XL", 65536, "q4_0", "long1").has_value(),
        "RAM-hot hit skips SSD restore completely (zero overhead)");

    // 5. High RAM pressure (>= 70%) triggers spilling of medium prompts (min_tokens..always_spill_tokens)
    //    AND evicts older keys from RAM-hot LRU -> evicted key restores from SSD!
    cache.configure_ram_cache(fp, 1024, "q4_0"); // 1024 MiB RAM; 8192 tokens ≈ 384 MiB
    // Insert sub1 (384 MiB -> 37.5% pressure -> no spill)
    expect(!cache.record_completion_and_should_save("m", "Q4_K_XL", 65536, "q4_0", "sub1", 8192).has_value(), "sub1 37.5% no spill");
    now += 1;
    // Insert sub2 (768 MiB -> 75% pressure >= 70% -> SPILLS!)
    const auto sub2_fn = cache.record_completion_and_should_save("m", "Q4_K_XL", 65536, "q4_0", "sub2", 8192);
    expect(sub2_fn.has_value(), "sub2 crosses 70% RAM pressure and triggers SSD spill");
    write_bytes(cfg.directory / *sub2_fn, 4096);
    expect(cache.note_save_success("m", "Q4_K_XL", 65536, "q4_0", "sub2", 8192), "sub2 saved to SSD");
    now += 1;

    // Push 3 more 8k conversations to evict sub2 from 1024 MiB RAM-hot LRU!
    for (const char *k : {"sub3", "sub4", "sub5"}) {
        now += 1;
        cache.record_completion_and_should_save("m", "Q4_K_XL", 65536, "q4_0", k, 8192);
    }
    expect(!cache.is_ram_hot(fp, ezlocalai::slot_cache_key_digest("sub2")), "sub2 evicted from RAM-hot LRU");

    // Now sub2 returns -> NOT RAM-hot, IS on SSD -> lookup returns sub2_fn!
    const auto restore_sub2 = cache.lookup_restore_filename("m", "Q4_K_XL", 65536, "q4_0", "sub2");
    expect(restore_sub2 && *restore_sub2 == *sub2_fn, "evicted sub2 triggers SSD restore");
    cache.note_restore_success("m", "Q4_K_XL", 65536, "q4_0", "sub2");
    expect(cache.telemetry().hits == 1, "restore increments hits");
    expect(cache.is_ram_hot(fp, ezlocalai::slot_cache_key_digest("sub2")), "restored sub2 promoted back to RAM-hot");
    expect(!cache.lookup_restore_filename("m", "Q4_K_XL", 65536, "q4_0", "sub2").has_value(), "next turn skips SSD restore");

    // 6. Zero RAM budget (--cache-ram 0) -> pressure is 1.0, spills every qualifying prompt
    cache.configure_ram_cache(fp, 0, "q4_0");
    expect(cache.ram_pressure(fp) == 1.0, "zero RAM cache has pressure 1.0");
    expect(cache.record_completion_and_should_save("m", "Q4_K_XL", 65536, "q4_0", "zero-ram", 4096).has_value(),
        "zero RAM cache spills prompts >= min_tokens");
}

void test_delta_token_spill_throttle(const fs::path &root) {
    constexpr uint64_t MiB = 1024ULL * 1024ULL;
    ezlocalai::LlmSlotDiskCacheConfig cfg;
    cfg.enabled = true;
    cfg.directory = root / "delta-throttle";
    cfg.configured_max_mib = 1024;
    cfg.disk_margin_mib = 0;
    cfg.min_tokens = 4096;
    cfg.always_spill_tokens = 16384;
    cfg.delta_tokens = 8192;

    int64_t now = 15000;
    ezlocalai::LlmSlotDiskCache cache(
        cfg,
        [](const fs::path &) { return ezlocalai::SlotDiskSpace{4096ULL * MiB, 8192ULL * MiB, true}; },
        [&]() { return now; });

    const std::string fp = ezlocalai::slot_cache_model_fingerprint("m", "Q4_K_XL", 65536, "q4_0");
    cache.configure_ram_cache(fp, 65536, "q4_0");

    // First turn >= 16384 saves immediately (unsaved key).
    const auto fn1 = cache.record_completion_and_should_save("m", "Q4_K_XL", 65536, "q4_0", "agent-delta", 20000);
    expect(fn1.has_value(), "first turn >= always_spill_tokens saves to SSD");
    write_bytes(cfg.directory / *fn1, 4096);
    expect(cache.note_save_success("m", "Q4_K_XL", 65536, "q4_0", "agent-delta", 20000), "recorded initial 20k save");

    // Subsequent turns below 20000 + 8192 skip redundant SSD writes at low RAM pressure.
    now += 10;
    expect(!cache.record_completion_and_should_save("m", "Q4_K_XL", 65536, "q4_0", "agent-delta", 20000).has_value(),
        "identical token count skips re-save");
    now += 10;
    expect(!cache.record_completion_and_should_save("m", "Q4_K_XL", 65536, "q4_0", "agent-delta", 20500).has_value(),
        "+500 token turn skips re-save");
    now += 10;
    expect(!cache.record_completion_and_should_save("m", "Q4_K_XL", 65536, "q4_0", "agent-delta", 28191).has_value(),
        "+8191 token turn (< delta_tokens=8192) still skips re-save");

    // Reaching saved_prompt_tokens + delta_tokens (28192) triggers re-save!
    now += 10;
    const auto fn2 = cache.record_completion_and_should_save("m", "Q4_K_XL", 65536, "q4_0", "agent-delta", 28192);
    expect(fn2 && *fn2 == *fn1, "+8192 token turn triggers SSD re-save");
    write_bytes(cfg.directory / *fn2, 4096);
    expect(cache.note_save_success("m", "Q4_K_XL", 65536, "q4_0", "agent-delta", 28192), "recorded 28192 save");

    // High RAM pressure (>= 0.70): fresh (< 60s) or unchanged token count still throttled;
    // stale (> 60s) AND grown (> saved_prompt_tokens) spills to protect against imminent RAM eviction.
    cache.configure_ram_cache(fp, 0, "q4_0"); // pressure == 1.0
    now += 20;
    expect(!cache.record_completion_and_should_save("m", "Q4_K_XL", 65536, "q4_0", "agent-delta", 29000).has_value(),
        "fresh saved key (age=20s <= 60s) skips re-save even under RAM pressure");
    now += 45; // age = 65s > 60s
    expect(!cache.record_completion_and_should_save("m", "Q4_K_XL", 65536, "q4_0", "agent-delta", 28192).has_value(),
        "stale saved key with unchanged prompt_tokens skips re-save");
    expect(cache.record_completion_and_should_save("m", "Q4_K_XL", 65536, "q4_0", "agent-delta", 29000).has_value(),
        "stale saved key (age > 60s) with grown prompt_tokens spills under RAM pressure");

    // delta_tokens == 0 disables delta throttling.
    cfg.directory = root / "delta-zero";
    cfg.delta_tokens = 0;
    ezlocalai::LlmSlotDiskCache unthrottled(
        cfg,
        [](const fs::path &) { return ezlocalai::SlotDiskSpace{4096ULL * MiB, 8192ULL * MiB, true}; },
        [&]() { return now; });
    unthrottled.configure_ram_cache(fp, 65536, "q4_0");
    const auto ufn = unthrottled.record_completion_and_should_save("m", "Q4_K_XL", 65536, "q4_0", "k0", 20000);
    expect(ufn.has_value(), "delta=0 first save");
    write_bytes(cfg.directory / *ufn, 4096);
    expect(unthrottled.note_save_success("m", "Q4_K_XL", 65536, "q4_0", "k0", 20000), "delta=0 note_save_success");
    expect(unthrottled.record_completion_and_should_save("m", "Q4_K_XL", 65536, "q4_0", "k0", 20000).has_value(),
        "delta=0 allows immediate re-save");
}

void test_hybrid_qwen4_kv_estimation(const fs::path &root) {
    constexpr uint64_t MiB = 1024ULL * 1024ULL;
    constexpr uint64_t KiB = 1024ULL;
    const std::string qwen4 = "unsloth/Qwen4-35B-A3B-GGUF";

    // Direct estimator checks: hybrid Qwen4-35B-A3B scales ~8/16/32/64 KiB/tok + 150 MiB base.
    expect(ezlocalai::estimate_slot_ram_bytes(50000, "q4_0", 0, qwen4) == 150ULL * MiB + 50000ULL * 8ULL * KiB,
        "Qwen4 q4_0 estimate = 150 MiB + 8 KiB/tok");
    expect(ezlocalai::estimate_slot_ram_bytes(50000, "q8_0", 0, qwen4) == 150ULL * MiB + 50000ULL * 16ULL * KiB,
        "Qwen4 q8_0 estimate = 150 MiB + 16 KiB/tok (~931 MiB, not 4.8 GiB)");
    expect(ezlocalai::estimate_slot_ram_bytes(50000, "f16", 0, qwen4) == 150ULL * MiB + 50000ULL * 32ULL * KiB,
        "Qwen4 f16 estimate = 150 MiB + 32 KiB/tok");
    expect(ezlocalai::estimate_slot_ram_bytes(50000, "f32", 0, qwen4) == 150ULL * MiB + 50000ULL * 64ULL * KiB,
        "Qwen4 f32 estimate = 150 MiB + 64 KiB/tok");
    // Dense attention model retains 96 KiB/tok for q8_0.
    expect(ezlocalai::estimate_slot_ram_bytes(50000, "q8_0", 0, "Qwen3-32B") == 50000ULL * 96ULL * KiB,
        "dense model q8_0 retains 96 KiB/tok estimate");
    // Observed bytes-per-token overrides initial heuristic without double-adding base bytes.
    expect(ezlocalai::estimate_slot_ram_bytes(50000, "q8_0", 14000ULL, qwen4) == 50000ULL * 14000ULL,
        "calibrated observed_bytes_per_token overrides initial hybrid heuristic");

    // Realistic 12 GiB RAM worker (DevXT3090V) with Qwen4-35B-A3B q8_0:
    // 6 concurrent 50K-token subagents consume ~5.45 GiB (< 50% of 12 GiB), so NONE are
    // prematurely evicted from RAM-hot LRU and ZERO redundant SSD restores are triggered!
    ezlocalai::LlmSlotDiskCacheConfig cfg;
    cfg.enabled = true;
    cfg.directory = root / "hybrid-qwen4";
    cfg.configured_max_mib = 4096;
    cfg.disk_margin_mib = 0;
    cfg.min_tokens = 4096;
    cfg.always_spill_tokens = 16384;
    cfg.delta_tokens = 8192;

    int64_t now = 18000;
    ezlocalai::LlmSlotDiskCache cache(
        cfg,
        [](const fs::path &) { return ezlocalai::SlotDiskSpace{8192ULL * MiB, 16384ULL * MiB, true}; },
        [&]() { return now; });

    const std::string fp = ezlocalai::slot_cache_model_fingerprint(qwen4, "UD-Q4_K_XL", 230000, "q8_0");
    cache.configure_ram_cache(fp, 12288, "q8_0", qwen4);

    for (int i = 0; i < 6; ++i) {
        now += 1;
        const std::string key = "qwen4-subagent-" + std::to_string(i);
        const auto fn = cache.record_completion_and_should_save(qwen4, "UD-Q4_K_XL", 230000, "q8_0", key, 50000);
        expect(fn.has_value(), "50k prompt spills initial checkpoint to SSD");
        write_bytes(cfg.directory / *fn, 4096);
        expect(cache.note_save_success(qwen4, "UD-Q4_K_XL", 230000, "q8_0", key, 50000), "saved qwen4 checkpoint");
    }
    expect(cache.ram_pressure(fp) < 0.70, "6x 50K Qwen4 q8_0 subagents stay below 70% RAM pressure on 12 GiB");
    for (int i = 0; i < 6; ++i) {
        const std::string key = "qwen4-subagent-" + std::to_string(i);
        expect(cache.is_ram_hot(fp, ezlocalai::slot_cache_key_digest(key)),
            "Qwen4 subagent " + std::to_string(i) + " stays RAM-hot (no premature eviction)");
        expect(!cache.lookup_restore_filename(qwen4, "UD-Q4_K_XL", 230000, "q8_0", key).has_value(),
            "Qwen4 subagent " + std::to_string(i) + " skips redundant SSD restore");
    }
}

void test_fail_open_backoff_and_warm_digest_bound(const fs::path &root) {
    constexpr uint64_t MiB = 1024ULL * 1024ULL;
    ezlocalai::LlmSlotDiskCacheConfig cfg;
    cfg.enabled = true;
    cfg.directory = root / "fail-open";
    cfg.configured_max_mib = 1024;
    cfg.disk_margin_mib = 0;
    cfg.min_tokens = 100;
    cfg.always_spill_tokens = 100;

    int64_t now = 20000;
    ezlocalai::LlmSlotDiskCache cache(
        cfg,
        [](const fs::path &) { return ezlocalai::SlotDiskSpace{4096ULL * MiB, 8192ULL * MiB, true}; },
        [&]() { return now; });

    const auto fp_transient = ezlocalai::slot_cache_model_fingerprint("m-trans", "Q4", 65536, "q4_0");
    const auto fp_unsup = ezlocalai::slot_cache_model_fingerprint("m-unsup", "Q4", 65536, "q4_0");
    cache.configure_ram_cache(fp_transient, 0, "q4_0");
    cache.configure_ram_cache(fp_unsup, 0, "q4_0");

    // 1. Transient save error -> exponential backoff, logs once
    expect(cache.note_save_failure("m-trans", "Q4", 65536, "q4_0", 500, "internal error"), "first transient failure logs");
    expect(cache.is_model_suppressed(fp_transient), "model suppressed during 30s backoff");
    expect(!cache.record_completion_and_should_save("m-trans", "Q4", 65536, "q4_0", "k1", 5000).has_value(), "save skipped during backoff");
    now += 31;
    expect(!cache.is_model_suppressed(fp_transient), "backoff expires after 30s");
    expect(cache.record_completion_and_should_save("m-trans", "Q4", 65536, "q4_0", "k1", 5000).has_value(), "save allowed after backoff");
    // Second consecutive failure doubles backoff to 60s and suppresses duplicate log
    expect(!cache.note_save_failure("m-trans", "Q4", 65536, "q4_0", 503, "busy"), "second failure suppresses log spam");
    now += 40;
    expect(cache.is_model_suppressed(fp_transient), "60s backoff still active at +40s");
    now += 25;
    expect(!cache.is_model_suppressed(fp_transient), "60s backoff expired at +65s");

    // 2. Permanent unsupported model -> stays suppressed indefinitely without affecting other models
    expect(cache.note_save_failure("m-unsup", "Q4", 65536, "q4_0", 501, "slot save path is not set"), "unsupported failure logs once");
    now += 1000000;
    expect(cache.is_model_suppressed(fp_unsup), "permanently unsupported model stays suppressed");
    expect(!cache.is_model_suppressed(fp_transient), "other model unaffected");

    // 3. Restore failure evicts corrupted file and logs once
    const auto bad_fn = ezlocalai::slot_cache_filename("m-trans", "Q4", 65536, "q4_0", "corrupt-key");
    write_bytes(cfg.directory / bad_fn, 1024);
    expect(cache.note_save_success("m-trans", "Q4", 65536, "q4_0", "corrupt-key", 5000), "saved corrupt-key");
    expect(fs::exists(cfg.directory / bad_fn), "corrupt-key exists before failure");
    cache.note_restore_failure("m-trans", "Q4", 65536, "q4_0", "corrupt-key", 400, "corrupted state header");
    expect(!fs::exists(cfg.directory / bad_fn), "corrupted .bin deleted on restore failure");
    expect(!cache.lookup_restore_filename("m-trans", "Q4", 65536, "q4_0", "corrupt-key").has_value(), "corrupted key evicted from index");

    // 4. Warm prompt cache digests strictly bounded to 1024 & zero raw keys
    expect(ezlocalai::LlmSlotDiskCache::kMaxWarmDigests == 1024, "kMaxWarmDigests bumped to 1024");
    const auto fp_many = ezlocalai::slot_cache_model_fingerprint("m-many", "Q4", 65536, "q4_0");
    cache.configure_ram_cache(fp_many, 262144, "q4_0"); // big enough for 2048 entries
    for (int i = 0; i < 1100; ++i) {
        now += 1;
        cache.record_completion_and_should_save("m-many", "Q4", 65536, "q4_0", "secret-raw-key-" + std::to_string(i), 500);
    }
    const auto extra_str = cache.heartbeat_extra_json();
    expect(extra_str.find("secret-raw-key") == std::string::npos, "heartbeat extra never leaks raw prompt_cache_key");
    const auto extra_json = Json::parse(extra_str);
    const auto &digests = extra_json.at("warm_prompt_cache_digests");
    expect(digests.is_array() && digests.size() == 1024, "warm_prompt_cache_digests strictly capped at 1024");
    expect(digests[0].get<std::string>() == ezlocalai::slot_cache_key_digest("secret-raw-key-1099"), "most recent key is first");
    for (const auto &d : digests) {
        expect(ezlocalai::is_valid_sha256_hex(d.get<std::string>()), "every warm digest is 64 lowercase hex");
    }

    // 5. extract_slot_cache_prompt_tokens SSE fast-path + usage.prompt_tokens + timings fallback
    expect(ezlocalai::extract_slot_cache_prompt_tokens(R"({"choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}]})") == 0,
        "SSE fast-path skips normal delta chunks without usage/timings");
    expect(ezlocalai::extract_slot_cache_prompt_tokens("{truncated-without-usage-or-timings") == 0,
        "SSE fast-path short-circuits before JSON parse when neither usage nor timings appears");
    expect(ezlocalai::extract_slot_cache_prompt_tokens(R"({"usage":{"prompt_tokens":12345,"completion_tokens":10}})") == 12345,
        "extracts usage.prompt_tokens");
    expect(ezlocalai::extract_slot_cache_prompt_tokens(R"({"timings":{"cache_n":10000,"prompt_n":2345}})") == 12345,
        "extracts timings.cache_n + timings.prompt_n");
    expect(ezlocalai::extract_slot_cache_prompt_tokens("not json with \"usage\"") == 0, "invalid JSON with usage still returns 0");
}

void reset_test_env() {
    for (const auto &setting : ezlocalai::environment_defaults) {
        unsetenv(setting.first.data());
    }
    for (const char *var : {
        "LLM_SLOT_CACHE_DIR", "LLM_SLOT_CACHE_MAX_MIB", "LLM_SLOT_CACHE_DISK_MARGIN_MIB",
        "LLM_SLOT_CACHE_MIN_TOKENS", "LLM_SLOT_CACHE_ALWAYS_SPILL_TOKENS", "LLM_SLOT_CACHE_DELTA_TOKENS",
        "LLM_SLOT_CACHE_TIMEOUT_SECONDS", "N_PARALLEL",
        "LLAMA_CPP_EXTRA_ARGS", "LLM_FIXTURE_CHAT_PROMPT_TOKENS", "LLM_FIXTURE_STREAM_SSE",
        "LLM_FIXTURE_SLOT_SAVE_STATUS", "LLM_FIXTURE_SLOT_SAVE_BODY", "LLM_FIXTURE_SLOT_SAVE_BYTES",
        "LLM_FIXTURE_SLOT_SAVE_DELAY_MS",
        "LLM_FIXTURE_SLOT_RESTORE_STATUS", "LLM_FIXTURE_SLOT_RESTORE_BODY",
        "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "EZLOCALAI_TEST_CUDA_FAIL"
    }) {
        unsetenv(var);
    }
    setenv("EZLOCALAI_DOTENV_PATH", "", 1);
    setenv("GPU_LAYERS", "0", 1);
    setenv("LLAMA_CPP_SERVER_BIN", TEST_EMBEDDING_FIXTURE_BIN, 1);
    setenv("LLAMA_CPP_START_TIMEOUT", "3", 1);
    setenv("LLM_PROMPT_CACHE_ALLOW_UNSAFE", "true", 1);
    setenv("LLM_PROMPT_CACHE_MIB", "8192", 1);
    setenv("LLM_SLOT_CACHE_DISK_MARGIN_MIB", "0", 1);
}

void test_end_to_end_backend_and_heartbeat(const fs::path &root) {
    reset_test_env();
    const fs::path work = root / "e2e";
    const fs::path slot_dir = work / "slot_cache";
    fs::create_directories(work);
    const fs::path model = work / "model-Q4_K_XL.gguf";
    write_bytes(model, 64);

    const int port = available_port();
    const std::string port_s = std::to_string(port);
    setenv("LLAMA_CPP_MODEL_PATH", model.c_str(), 1);
    setenv("EMBEDDING_FIXTURE_DIR", work.c_str(), 1);
    setenv("LLAMA_CPP_SERVER_PORT", port_s.c_str(), 1);
    setenv("LLAMA_CPP_CONTEXT", "65536", 1);
    setenv("LLM_SLOT_CACHE_DIR", slot_dir.c_str(), 1);
    setenv("LLM_SLOT_CACHE_MAX_MIB", "512", 1);
    setenv("LLM_SLOT_CACHE_MIN_TOKENS", "4096", 1);
    setenv("LLM_SLOT_CACHE_ALWAYS_SPILL_TOKENS", "16384", 1);
    setenv("LLM_FIXTURE_CHAT_PROMPT_TOKENS", "20000", 1);

    const std::string key = "subagent-e2e-alpha";
    const std::string expected_digest = ezlocalai::slot_cache_key_digest(key);
    const auto args_path = work / ("args-" + port_s);
    const auto slots_path = work / ("slots-" + port_s);
    const auto tokens_path = work / ("tokens-" + port_s);

    // Phase 1: Cold request saves to SSD; second RAM-hot request skips restore & delta-throttled re-save!
    {
        std::ofstream(tokens_path, std::ios::trunc) << "20000\n";
        ezlocalai::LlamaCppInferenceBackend backend("ordinary");
        const auto r1 = backend.chat(R"({"messages":[{"role":"user","content":"hello"}],"prompt_cache_key":")" + key + R"("})");
        expect(r1.find("fixture") != std::string::npos, "e2e chat 1 succeeded");

        const auto args = read_text(args_path);
        expect(args.find("--slot-save-path\n" + slot_dir.string() + "\n") != std::string::npos,
            "llama-server launched with --slot-save-path");

        const auto slots_log_1 = read_text(slots_path);
        expect(count_substring(slots_log_1, "action=restore") == 0, "cold miss issues 0 restores");
        expect(count_substring(slots_log_1, "action=save") == 1, "long prompt (>= always_spill_tokens) issues 1 save");

        // Second request with same key (+500 tokens < delta=8192) is RAM-hot -> skips restore AND skips redundant re-save!
        std::ofstream(tokens_path, std::ios::trunc) << "20500\n";
        const auto r2 = backend.chat(R"({"messages":[{"role":"user","content":"turn 2"}],"prompt_cache_key":")" + key + R"("})");
        expect(r2.find("fixture") != std::string::npos, "e2e chat 2 succeeded");
        const auto slots_log_2 = read_text(slots_path);
        expect(count_substring(slots_log_2, "action=restore") == 0, "RAM-hot turn 2 skips SSD restore");
        expect(count_substring(slots_log_2, "action=save") == 1, "delta-token throttle skips redundant re-save (+500 < 8192)");

        // Third request grows by +9000 tokens (>= delta=8192) -> triggers updated SSD checkpoint!
        std::ofstream(tokens_path, std::ios::trunc) << "29000\n";
        const auto r2b = backend.chat(R"({"messages":[{"role":"user","content":"turn 3"}],"prompt_cache_key":")" + key + R"("})");
        expect(r2b.find("fixture") != std::string::npos, "e2e chat 3 succeeded");
        const auto slots_log_2b = read_text(slots_path);
        expect(count_substring(slots_log_2b, "action=restore") == 0, "RAM-hot turn 3 skips SSD restore");
        expect(count_substring(slots_log_2b, "action=save") == 2, "growth >= delta_tokens triggers updated SSD save");

        // Check runtime lifecycle stats include live slot cache telemetry
        const auto life = Json::parse(backend.model_lifecycle_json());
        const auto &rt = life.at("loaded_llm_runtime").at(0);
        expect(rt.at("slot_disk_cache_enabled") == true, "runtime reports slot_disk_cache_enabled");
        expect(rt.at("slot_disk_cache_entries").get<int>() == 1, "runtime reports 1 entry");
        expect(rt.at("slot_disk_cache_saves").get<int>() == 2, "runtime reports saves == 2");

        // Streaming chat with a new key saves cleanly after stream finishes!
        std::ofstream(tokens_path, std::ios::trunc) << "20000\n";
        setenv("LLM_FIXTURE_STREAM_SSE", "1", 1);
        const std::string stream_key = "subagent-e2e-stream";
        auto stream_res = backend.lazy_text_result(
            R"({"messages":[{"role":"user","content":"stream hello"}],"stream":true,"prompt_cache_key":")" + stream_key + R"("})",
            "", true);
        expect(stream_res.stream != nullptr, "streaming request returned LlmInferenceStream");
        std::string chunk;
        size_t chunks = 0;
        while (stream_res.stream->next(&chunk)) ++chunks;
        expect(chunks > 0, "stream emitted chunks");
        const auto extra_after_stream = Json::parse(backend.slot_disk_cache_extra_json());
        expect(extra_after_stream.at("slot_disk_cache_entries").get<int>() == 2, "streaming request saved entry to SSD");
        unsetenv("LLM_FIXTURE_STREAM_SSE");
    }

    // Phase 2: Simulate full restart (new LlamaCppInferenceBackend + NativeServer heartbeat!)
    // Verify SSD checkpoint recovery, automatic restore on first returning request, and heartbeat extra schema!
    {
        fs::remove(slots_path);
        std::ofstream(tokens_path, std::ios::trunc) << "38000\n"; // +9000 over saved 29000 -> saves after restore
        HeartbeatCapture capture;
        setenv("ROUTER_URL", capture.url().c_str(), 1);
        setenv("ROUTER_API_KEY", "test-router-key", 1);
        setenv("EZLOCALAI_API_KEY", "", 1);
        setenv("WORKER_LABEL", "slot-cache-worker", 1);
        setenv("WORKER_HEARTBEAT_INTERVAL", "2", 1);
        setenv("WORKER_TUNNEL", "false", 1);
        setenv("TTS_ENABLED", "false", 1);
        setenv("STT_ENABLED", "false", 1);
        setenv("EMBEDDING_ENABLED", "false", 1);
        setenv("IMAGE_ENABLED", "false", 1);
        setenv("VIDEO_ENABLED", "false", 1);
        setenv("MUSIC_ENABLED", "false", 1);
        setenv("DEFAULT_MODEL", "ordinary", 1);

        auto backend = std::make_unique<ezlocalai::LlamaCppInferenceBackend>("ordinary");
        auto *raw_backend = backend.get();

        // Returning request after restart -> NOT RAM-hot, IS on SSD -> MUST restore!
        const auto r3 = raw_backend->chat(R"({"messages":[{"role":"user","content":"welcome back"}],"prompt_cache_key":")" + key + R"("})");
        expect(r3.find("fixture") != std::string::npos, "post-restart chat succeeded");
        const auto slots_log_3 = read_text(slots_path);
        expect(count_substring(slots_log_3, "action=restore") == 1, "post-restart returning key triggered SSD restore");

        // Start NativeServer and verify worker registration & heartbeat extra JSON!
        ezl_env_config config{};
        ezl_load_config(&config);
        ezlocalai::NativeServer server(config, std::move(backend));
        std::string err;
        expect(server.start("127.0.0.1", 0, &err), "NativeServer started: " + err);
        const auto messages = capture.wait_for_messages(2);
        server.stop();
        expect(messages.size() >= 2, "captured registration and heartbeat");

        for (size_t i = 0; i < 2; ++i) {
            const auto &extra = messages[i].at("extra");
            expect(extra.at("slot_disk_cache_enabled") == true, "heartbeat extra slot_disk_cache_enabled");
            expect(extra.at("slot_disk_cache_mib").get<int64_t>() >= 1, "heartbeat extra slot_disk_cache_mib");
            expect(extra.at("slot_disk_cache_max_mib").get<int64_t>() == 512, "heartbeat extra slot_disk_cache_max_mib");
            expect(extra.at("slot_disk_cache_entries").get<size_t>() == 2, "heartbeat extra slot_disk_cache_entries");
            expect(extra.at("slot_disk_cache_hits").get<uint64_t>() == 1, "heartbeat extra slot_disk_cache_hits");
            expect(extra.at("slot_disk_cache_saves").get<uint64_t>() >= 1, "heartbeat extra slot_disk_cache_saves");
            const auto &digests = extra.at("warm_prompt_cache_digests");
            expect(digests.is_array() && digests.size() == 2, "heartbeat extra warm_prompt_cache_digests has 2 digests");
            expect(digests[0].get<std::string>() == expected_digest, "restored key digest is MRU in heartbeat");
            expect(extra.dump().find(key) == std::string::npos, "raw prompt_cache_key never appears in heartbeat");
        }
    }

    // Phase 3: Fail-open end-to-end when llama-server rejects restore & save
    {
        fs::remove(slots_path);
        setenv("LLM_FIXTURE_SLOT_RESTORE_STATUS", "500", 1);
        setenv("LLM_FIXTURE_SLOT_RESTORE_BODY", R"({"error":{"message":"corrupted slot file"}})", 1);
        setenv("LLM_FIXTURE_SLOT_SAVE_STATUS", "501", 1);
        setenv("LLM_FIXTURE_SLOT_SAVE_BODY", R"({"error":{"message":"model arch not supported for slot save"}})", 1);

        ezlocalai::LlamaCppInferenceBackend backend("ordinary");
        const auto resp = backend.chat(R"({"messages":[{"role":"user","content":"still works"}],"prompt_cache_key":")" + key + R"("})");
        expect(resp.find("fixture") != std::string::npos, "fail-open: completion still succeeds despite restore 500 + save 501");

        // Second request must not spam save/restore retries because model was marked unsupported!
        const auto log_before = read_text(slots_path);
        const auto resp2 = backend.chat(R"({"messages":[{"role":"user","content":"still works 2"}],"prompt_cache_key":"another-key"})");
        expect(resp2.find("fixture") != std::string::npos, "fail-open turn 2 succeeds");
        const auto log_after = read_text(slots_path);
        expect(log_after == log_before, "unsupported model suppresses further slot HTTP calls");
    }

    // Phase 4: Disabled slot cache omits --slot-save-path, and explicit LLAMA_CPP_EXTRA_ARGS is not duplicated
    {
        reset_test_env();
        const int p2 = available_port();
        const std::string p2_s = std::to_string(p2);
        setenv("LLAMA_CPP_MODEL_PATH", model.c_str(), 1);
        setenv("EMBEDDING_FIXTURE_DIR", work.c_str(), 1);
        setenv("LLAMA_CPP_SERVER_PORT", p2_s.c_str(), 1);
        setenv("LLAMA_CPP_CONTEXT", "65536", 1);
        setenv("LLM_SLOT_CACHE_DIR", "off", 1);

        ezlocalai::LlamaCppInferenceBackend backend("ordinary");
        expect(backend.chat(R"({"messages":[]})").find("fixture") != std::string::npos, "disabled cache chat works");
        expect(read_text(work / ("args-" + p2_s)).find("--slot-save-path") == std::string::npos,
            "disabled slot cache does not pass --slot-save-path");
        const auto extra = Json::parse(backend.slot_disk_cache_extra_json());
        expect(extra.at("slot_disk_cache_enabled") == false && extra.at("slot_disk_cache_max_mib") == 0,
            "disabled cache reports enabled=false, max_mib=0");
    }
    {
        reset_test_env();
        const int p3 = available_port();
        const std::string p3_s = std::to_string(p3);
        const fs::path custom_slot = work / "extra_arg_slot";
        fs::create_directories(custom_slot);
        setenv("LLAMA_CPP_MODEL_PATH", model.c_str(), 1);
        setenv("EMBEDDING_FIXTURE_DIR", work.c_str(), 1);
        setenv("LLAMA_CPP_SERVER_PORT", p3_s.c_str(), 1);
        setenv("LLAMA_CPP_CONTEXT", "65536", 1);
        setenv("LLM_SLOT_CACHE_DIR", slot_dir.c_str(), 1);
        setenv("LLAMA_CPP_EXTRA_ARGS", ("--slot-save-path " + custom_slot.string()).c_str(), 1);

        ezlocalai::LlamaCppInferenceBackend backend("ordinary");
        expect(backend.chat(R"({"messages":[]})").find("fixture") != std::string::npos, "extra args override chat works");
        const auto args = read_text(work / ("args-" + p3_s));
        expect(count_substring(args, "--slot-save-path\n") == 1, "does not duplicate --slot-save-path from LLAMA_CPP_EXTRA_ARGS");
    }

    // Phase 5: Embedding server NEVER receives --slot-save-path even when SSD slot cache is enabled
    {
        reset_test_env();
        const int p_llm = available_port();
        const int p_emb = available_port();
        const std::string p_emb_s = std::to_string(p_emb);
        setenv("LLAMA_CPP_MODEL_PATH", model.c_str(), 1);
        setenv("LLAMA_CPP_EMBEDDING_MODEL_PATH", model.c_str(), 1);
        setenv("EMBEDDING_FIXTURE_DIR", work.c_str(), 1);
        setenv("LLAMA_CPP_SERVER_PORT", std::to_string(p_llm).c_str(), 1);
        setenv("LLAMA_CPP_EMBEDDING_SERVER_PORT", p_emb_s.c_str(), 1);
        setenv("EMBEDDING_ENABLED", "true", 1);
        setenv("EMBEDDING_GPU_LAYERS", "0", 1);
        setenv("LLM_SLOT_CACHE_DIR", slot_dir.c_str(), 1);

        ezlocalai::LlamaCppInferenceBackend backend("ordinary");
        expect(backend.embedding(R"({"input":"hello"})").find("embedding") != std::string::npos, "embedding call succeeded");
        const auto emb_args = read_text(work / ("args-" + p_emb_s));
        expect(emb_args.find("--embedding\n") != std::string::npos, "embedding server launched in embedding mode");
        expect(emb_args.find("--slot-save-path") == std::string::npos, "embedding server omits --slot-save-path");
    }

    // Phase 6: Multi-slot (parallel > 1) corruption guard skips --slot-save-path and /slots/0 save/restore,
    // and clearly reports disabled reason in runtime and heartbeat metadata!
    for (bool via_extra_args : {false, true}) {
        reset_test_env();
        const int p_multi = available_port();
        const std::string p_multi_s = std::to_string(p_multi);
        const fs::path multi_slot_dir = work / (via_extra_args ? "multi_extra_slot" : "multi_np_slot");
        fs::create_directories(multi_slot_dir);
        setenv("LLAMA_CPP_MODEL_PATH", model.c_str(), 1);
        setenv("EMBEDDING_FIXTURE_DIR", work.c_str(), 1);
        setenv("LLAMA_CPP_SERVER_PORT", p_multi_s.c_str(), 1);
        setenv("LLAMA_CPP_CONTEXT", "65536", 1);
        setenv("LLM_SPECULATIVE_TYPE", "none", 1);
        setenv("LLM_SLOT_CACHE_DIR", multi_slot_dir.c_str(), 1);
        setenv("LLM_SLOT_CACHE_MAX_MIB", "512", 1);
        setenv("LLM_FIXTURE_CHAT_PROMPT_TOKENS", "24000", 1);
        if (via_extra_args) {
            setenv("LLAMA_CPP_EXTRA_ARGS", "-np 4", 1);
        } else {
            setenv("N_PARALLEL", "4", 1);
        }

        // Plant a pre-existing SSD entry to verify multi-slot mode NEVER restores from /slots/0 either!
        {
            ezlocalai::LlmSlotDiskCacheConfig seed_cfg;
            seed_cfg.enabled = true;
            seed_cfg.directory = multi_slot_dir;
            seed_cfg.configured_max_mib = 512;
            seed_cfg.disk_margin_mib = 0;
            ezlocalai::LlmSlotDiskCache seed(seed_cfg);
            const auto seed_fn = ezlocalai::slot_cache_filename("ordinary", "Q4_K_XL", 65536, "q4_0", "multi-key");
            write_bytes(multi_slot_dir / seed_fn, 4096);
            expect(seed.note_save_success("ordinary", "Q4_K_XL", 65536, "q4_0", "multi-key", 20000), "seeded multi-slot entry");
        }

        ezlocalai::LlamaCppInferenceBackend backend("ordinary");
        // Even pre-load, heartbeat extra reports multi-slot disabled!
        const auto pre_extra = Json::parse(backend.slot_disk_cache_extra_json());
        expect(pre_extra.at("slot_disk_cache_enabled") == false && pre_extra.at("slot_disk_cache_max_mib") == 0,
            "multi-slot pre-load heartbeat reports slot_disk_cache_enabled=false");
        expect(pre_extra.at("slot_disk_cache_disabled_reason").get<std::string>().find("multi-slot") != std::string::npos
            && pre_extra.at("slot_disk_cache_disabled_reason").get<std::string>().find("n_parallel=4") != std::string::npos,
            "multi-slot pre-load heartbeat reports clear multi-slot reason");

        expect(backend.chat(R"({"messages":[{"role":"user","content":"hello"}],"prompt_cache_key":"multi-key"})").find("fixture") != std::string::npos,
            "multi-slot non-streaming chat succeeded");
        setenv("LLM_FIXTURE_STREAM_SSE", "1", 1);
        auto multi_stream = backend.lazy_text_result(
            R"({"messages":[{"role":"user","content":"stream"}],"stream":true,"prompt_cache_key":"multi-stream-key"})",
            "", true);
        expect(multi_stream.stream != nullptr, "multi-slot streaming chat returned stream");
        std::string chunk;
        while (multi_stream.stream->next(&chunk)) {}
        unsetenv("LLM_FIXTURE_STREAM_SSE");

        const auto multi_args = read_text(work / ("args-" + p_multi_s));
        expect(multi_args.find("--slot-save-path") == std::string::npos,
            "multi-slot launch MUST NOT pass --slot-save-path");
        expect(!fs::exists(work / ("slots-" + p_multi_s)),
            "multi-slot mode MUST NEVER invoke /slots/0 save or restore");

        const auto life = Json::parse(backend.model_lifecycle_json());
        const auto &rt = life.at("loaded_llm_runtime").at(0);
        expect(rt.at("slot_disk_cache_enabled") == false && rt.at("slot_disk_cache_max_mib") == 0,
            "multi-slot runtime reports slot_disk_cache_enabled=false");
        expect(rt.at("slot_disk_cache_disabled_reason").get<std::string>().find("multi-slot") != std::string::npos
            && rt.at("slot_disk_cache_disabled_reason").get<std::string>().find("n_parallel=4") != std::string::npos,
            "multi-slot runtime reports clear multi-slot reason");

        const auto post_extra = Json::parse(backend.slot_disk_cache_extra_json());
        expect(post_extra.at("slot_disk_cache_enabled") == false && post_extra.at("slot_disk_cache_entries") == 0,
            "multi-slot heartbeat reports SSD disabled");
        expect(post_extra.at("slot_disk_cache_disabled_reason").get<std::string>().find("n_parallel=4") != std::string::npos,
            "multi-slot heartbeat reports n_parallel=4 reason");
        // RAM-hot keys are STILL tracked and advertised for WorkerRouter routing!
        const auto &multi_digests = post_extra.at("warm_prompt_cache_digests");
        bool saw_multi_key = false;
        const std::string multi_digest = ezlocalai::slot_cache_key_digest("multi-key");
        for (const auto &d : multi_digests) {
            if (d.get<std::string>() == multi_digest) saw_multi_key = true;
        }
        expect(saw_multi_key, "multi-slot mode still tracks RAM-hot warm digests for router affinity");
    }

    // Phase 7: Streaming completion flushes [DONE] + chunked EOF BEFORE running /slots/0?action=save
    // while keeping the slot lease held until the SSD save finishes!
    {
        reset_test_env();
        const int p_nb = available_port();
        const std::string p_nb_s = std::to_string(p_nb);
        const fs::path nb_slot_dir = work / "async_done_slot";
        fs::create_directories(nb_slot_dir);
        setenv("LLAMA_CPP_MODEL_PATH", model.c_str(), 1);
        setenv("EMBEDDING_FIXTURE_DIR", work.c_str(), 1);
        setenv("LLAMA_CPP_SERVER_PORT", p_nb_s.c_str(), 1);
        setenv("LLAMA_CPP_CONTEXT", "65536", 1);
        setenv("LLM_SLOT_CACHE_DIR", nb_slot_dir.c_str(), 1);
        setenv("LLM_SLOT_CACHE_MAX_MIB", "512", 1);
        setenv("LLM_SLOT_CACHE_MIN_TOKENS", "4096", 1);
        setenv("LLM_SLOT_CACHE_ALWAYS_SPILL_TOKENS", "16384", 1);
        setenv("LLM_FIXTURE_CHAT_PROMPT_TOKENS", "24000", 1);
        setenv("LLM_FIXTURE_STREAM_SSE", "1", 1);
        setenv("LLM_FIXTURE_SLOT_SAVE_DELAY_MS", "450", 1);
        setenv("EZLOCALAI_API_KEY", "none", 1);
        setenv("DEFAULT_MODEL", "ordinary", 1);
        setenv("TTS_ENABLED", "false", 1);
        setenv("STT_ENABLED", "false", 1);
        setenv("EMBEDDING_ENABLED", "false", 1);
        setenv("IMAGE_ENABLED", "false", 1);
        setenv("VIDEO_ENABLED", "false", 1);
        setenv("MUSIC_ENABLED", "false", 1);

        auto backend = std::make_unique<ezlocalai::LlamaCppInferenceBackend>("ordinary");
        auto *raw_backend = backend.get();
        // Warm up the fixture llama-server before timing the streaming request.
        expect(raw_backend->chat(R"({"messages":[{"role":"user","content":"warmup"}]})").find("fixture") != std::string::npos,
            "warmup chat before non-blocking DONE test");

        ezl_env_config config{};
        ezl_load_config(&config);
        config.max_concurrent_requests = 4;
        config.request_timeout_ms = 15000;
        ezlocalai::NativeServer server(config, std::move(backend));
        const int http_port = available_port();
        std::string err;
        expect(server.start("127.0.0.1", http_port, &err), "NativeServer started for non-blocking DONE test: " + err);

        const int client = socket(AF_INET, SOCK_STREAM, 0);
        expect(client >= 0, "client socket");
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(static_cast<uint16_t>(http_port));
        expect(connect(client, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0, "client connect");
        timeval tv{5, 0};
        setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        const std::string req_body = R"({"messages":[{"role":"user","content":"go"}],"stream":true,"disable_fallback":true,"prompt_cache_key":"async-done-key"})";
        const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: "
            + std::to_string(req_body.size()) + "\r\n\r\n" + req_body;
        const auto start = std::chrono::steady_clock::now();
        expect(send(client, req.data(), req.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(req.size()), "send stream request");

        std::string wire;
        char buf[4096];
        while (wire.find("0\r\n\r\n") == std::string::npos) {
            const auto n = recv(client, buf, sizeof(buf), 0);
            expect(n > 0, "recv stream chunk before EOF: " + wire);
            wire.append(buf, static_cast<size_t>(n));
        }
        const auto done_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start).count();
        close(client);

        expect(wire.find("data: [DONE]\n\n") != std::string::npos, "client received data: [DONE]");
        expect(done_ms < 350, "client received [DONE] + chunked EOF BEFORE 450ms SSD slot save finished (took "
            + std::to_string(done_ms) + "ms)");

        // Immediately after [DONE], the slot lease MUST still be held while the 450ms SSD save is in progress!
        const auto res_during = server.handle_request("GET", "/v1/resources", "", "").body;
        expect(res_during.find("\"in_flight\":1") != std::string::npos,
            "slot lease remains held during post-[DONE] SSD save: " + res_during);

        // Wait for the post-[DONE] SSD save to finish and release the slot lease.
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        bool released = false;
        while (std::chrono::steady_clock::now() < wait_deadline) {
            if (server.handle_request("GET", "/v1/resources", "", "").body.find("\"in_flight\":0") != std::string::npos) {
                released = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        expect(released, "slot lease released after post-[DONE] SSD save completed");

        const auto nb_extra = Json::parse(raw_backend->slot_disk_cache_extra_json());
        expect(nb_extra.at("slot_disk_cache_entries").get<int>() == 1 && nb_extra.at("slot_disk_cache_saves").get<int>() == 1,
            "post-[DONE] SSD save completed cleanly and recorded entry");
        server.stop();
    }
}

} // namespace

int main() {
    try {
        const fs::path root = fs::temp_directory_path() / ("ezl-slot-disk-cache-" + std::to_string(getpid()));
        fs::create_directories(root);
        struct Cleanup {
            fs::path path;
            ~Cleanup() {
                std::error_code ec;
                fs::remove_all(path, ec);
            }
        } cleanup{root};

        test_config_parsing(root);
        test_disk_margin_clamping(root);
        test_hashing_and_invalidation(root);
        test_lru_eviction_and_restart_persistence(root);
        test_ram_hot_fast_path_and_spill_policy(root);
        test_delta_token_spill_throttle(root);
        test_hybrid_qwen4_kv_estimation(root);
        test_fail_open_backoff_and_warm_digest_bound(root);
        test_end_to_end_backend_and_heartbeat(root);

        std::cout << "PASS: test_llm_slot_disk_cache (" << g_passed << " assertions passed)\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
