#pragma once

#include "ezlocalai/llm_cache.hpp"
#include <cstdint>
#include <filesystem>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace ezlocalai {

struct SlotDiskSpace {
    uint64_t available_bytes = 0;
    uint64_t capacity_bytes = 0;
    bool ok = false;
};

using SlotDiskSpaceProbe = std::function<SlotDiskSpace(const std::filesystem::path &)>;
using SlotClock = std::function<int64_t()>;

struct LlmSlotDiskCacheConfig {
    bool enabled = false;
    std::string disable_reason;
    std::filesystem::path directory;
    int64_t configured_max_mib = 32768;
    int64_t effective_max_mib = 0;
    int64_t disk_margin_mib = 8192;
    int64_t min_tokens = 4096;
    int64_t always_spill_tokens = 16384;
    int64_t delta_tokens = 8192;
    int timeout_seconds = 15;
};

struct SlotCacheEntry {
    std::string filename;          // "<64-hex>.bin"
    std::string key_digest;        // lowercase 64-hex sha256(trimmed prompt_cache_key)
    std::string model_fingerprint; // lowercase 64-hex sha256(model_id\0quant\0ctx\0kv_cache_type)
    uint64_t size_bytes = 0;
    int64_t prompt_tokens = 0;
    int64_t last_used_epoch = 0;
};

struct SlotDiskCacheTelemetry {
    bool enabled = false;
    int64_t used_mib = 0;
    int64_t max_mib = 0;
    size_t entries = 0;
    uint64_t hits = 0;
    uint64_t saves = 0;
    // Top 1024 most recent lowercase 64-hex sha256(trimmed prompt_cache_key) digests
    // across RAM-hot and SSD-cached entries (strictly hashed, zero raw prompt/user text).
    std::vector<std::string> warm_prompt_cache_digests;
};

std::string slot_cache_sha256_hex(const std::string &input);
std::string slot_cache_trim_key(const std::string &raw_key);
std::string slot_cache_key_digest(const std::string &prompt_cache_key);
std::string slot_cache_model_fingerprint(
    const std::string &model_id,
    const std::string &quant,
    int64_t ctx_size,
    const std::string &kv_cache_type);
std::string slot_cache_filename(
    const std::string &model_id,
    const std::string &quant,
    int64_t ctx_size,
    const std::string &kv_cache_type,
    const std::string &prompt_cache_key);
bool is_valid_sha256_hex(const std::string &value);
bool is_valid_slot_cache_filename(const std::string &filename);

LlmSlotDiskCacheConfig resolve_llm_slot_disk_cache_config(
    const LlmCacheEnvironment &environment = native_llm_cache_environment());

SlotDiskSpace native_slot_disk_space(const std::filesystem::path &directory);

// Extracts prompt token count from a llama-server JSON response or SSE chunk.
// Prefers usage.prompt_tokens, falling back to timings.cache_n + timings.prompt_n.
int64_t extract_slot_cache_prompt_tokens(const std::string &json_body);

// Estimates KV state bytes for RAM working-set pressure tracking.
uint64_t estimate_slot_ram_bytes(
    int64_t prompt_tokens,
    const std::string &kv_cache_type,
    uint64_t observed_bytes_per_token = 0,
    const std::string &model_id = "");

class LlmSlotDiskCache {
public:
    static constexpr size_t kMaxWarmDigests = 1024;
    static constexpr double kSpillPressureThreshold = 0.70;
    static constexpr int64_t kStaleSpillAgeSeconds = 60;

    explicit LlmSlotDiskCache(
        LlmSlotDiskCacheConfig config,
        SlotDiskSpaceProbe space_probe = native_slot_disk_space,
        SlotClock clock = {});

    static std::shared_ptr<LlmSlotDiskCache> from_environment(
        const LlmCacheEnvironment &environment = native_llm_cache_environment(),
        SlotDiskSpaceProbe space_probe = native_slot_disk_space,
        SlotClock clock = {});

    bool enabled() const;
    std::string disable_reason() const;
    std::filesystem::path directory() const;
    int timeout_seconds() const;
    LlmSlotDiskCacheConfig config() const;

    // Configures or resets the RAM-hot LRU budget for a loaded model instance.
    void configure_ram_cache(
        const std::string &model_fingerprint,
        int64_t effective_ram_mib,
        const std::string &kv_cache_type,
        const std::string &model_id = "");
    void clear_ram_cache(const std::string &model_fingerprint = "");

    // Removes on-disk entries whose model_fingerprint is not in valid_fingerprints.
    size_t prune_stale_fingerprints(const std::set<std::string> &valid_fingerprints);

    // Hot-path pre-inference lookup:
    // Returns filename to restore ONLY when SSD cache is enabled, model is not suppressed,
    // key is NOT in RAM-hot LRU, and a valid SSD entry exists on disk.
    std::optional<std::string> lookup_restore_filename(
        const std::string &model_id,
        const std::string &quant,
        int64_t ctx_size,
        const std::string &kv_cache_type,
        const std::string &prompt_cache_key);

    void note_restore_success(
        const std::string &model_id,
        const std::string &quant,
        int64_t ctx_size,
        const std::string &kv_cache_type,
        const std::string &prompt_cache_key);

    // Evicts broken SSD entry and updates suppression state. Returns true if caller should log.
    bool note_restore_failure(
        const std::string &model_id,
        const std::string &quant,
        int64_t ctx_size,
        const std::string &kv_cache_type,
        const std::string &prompt_cache_key,
        int http_status,
        const std::string &error_body);

    // Post-inference update & spill trigger:
    // Always updates RAM-hot LRU. Returns filename to save when SSD spill policy triggers.
    std::optional<std::string> record_completion_and_should_save(
        const std::string &model_id,
        const std::string &quant,
        int64_t ctx_size,
        const std::string &kv_cache_type,
        const std::string &prompt_cache_key,
        int64_t prompt_tokens);

    // Records saved file in index.json (atomic rename) and enforces max_mib + disk_margin_mib.
    bool note_save_success(
        const std::string &model_id,
        const std::string &quant,
        int64_t ctx_size,
        const std::string &kv_cache_type,
        const std::string &prompt_cache_key,
        int64_t prompt_tokens);

    // Records per-model backoff / unsupported flag. Returns true if caller should log.
    bool note_save_failure(
        const std::string &model_id,
        const std::string &quant,
        int64_t ctx_size,
        const std::string &kv_cache_type,
        int http_status,
        const std::string &error_body);

    bool is_ram_hot(const std::string &model_fingerprint, const std::string &key_digest) const;
    double ram_pressure(const std::string &model_fingerprint) const;
    bool is_model_suppressed(const std::string &model_fingerprint) const;

    SlotDiskCacheTelemetry telemetry(bool include_ssd = true) const;
    std::string heartbeat_extra_json(const std::string &disabled_override_reason = "") const;
    std::string runtime_stats_json(const std::string &disabled_override_reason = "") const;

private:
    struct SsdNode {
        SlotCacheEntry entry;
        uint64_t access_seq = 0;
    };

    struct RamNode {
        std::string key_digest;
        uint64_t estimated_bytes = 0;
        int64_t prompt_tokens = 0;
        int64_t last_used_epoch = 0;
        uint64_t access_seq = 0;
    };

    struct ModelRamState {
        int64_t budget_mib = 0;
        uint64_t budget_bytes = 0;
        uint64_t used_bytes = 0;
        size_t max_entries = 0;
        std::string kv_cache_type = "q4_0";
        std::string model_id;
        uint64_t observed_bytes_per_token = 0;
        std::list<RamNode> lru; // front = MRU, back = LRU
        std::unordered_map<std::string, std::list<RamNode>::iterator> index;
    };

    struct ModelFailureState {
        bool permanently_unsupported = false;
        bool logged_restore_failure = false;
        bool logged_save_failure = false;
        bool logged_unsupported = false;
        int consecutive_failures = 0;
        int64_t backoff_until_epoch = 0;
    };

    int64_t now_epoch_locked() const;
    bool initialize_directory_locked();
    void load_index_locked();
    bool save_index_locked();
    void remove_entry_locked(std::list<SsdNode>::iterator it, bool delete_file);
    bool enforce_budget_locked(const std::string &protected_filename = "");
    void mark_ram_hot_locked(
        const std::string &model_fingerprint,
        const std::string &key_digest,
        const std::string &kv_cache_type,
        const std::string &model_id,
        int64_t prompt_tokens,
        uint64_t known_bytes);
    bool is_model_suppressed_locked(const std::string &model_fingerprint, int64_t now) const;
    double ram_pressure_locked(const std::string &model_fingerprint) const;
    bool is_permanent_unsupported_error(int http_status, const std::string &error_body) const;

    mutable std::mutex mutex_;
    LlmSlotDiskCacheConfig config_;
    SlotDiskSpaceProbe space_probe_;
    SlotClock clock_;

    // SSD LRU (front = MRU, back = LRU)
    std::list<SsdNode> ssd_lru_;
    std::unordered_map<std::string, std::list<SsdNode>::iterator> ssd_index_;
    uint64_t total_ssd_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t saves_ = 0;
    uint64_t access_seq_ = 0;
    uint64_t tmp_seq_ = 0;

    // Per-model RAM-hot LRU & failure suppression
    std::unordered_map<std::string, ModelRamState> ram_models_;
    std::unordered_map<std::string, ModelFailureState> failure_states_;
};

} // namespace ezlocalai
