#include "ezlocalai/llm_slot_disk_cache.hpp"
#include "ezlocalai/configuration.hpp"
#include "ezlocalai/qwen4_model.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <openssl/sha.h>
#include <sstream>
#include <unistd.h>

namespace ezlocalai {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;

constexpr uint64_t kBytesPerMiB = 1024ULL * 1024ULL;
constexpr const char *kUnsetSentinel = "__EZLOCALAI_SLOT_CACHE_UNSET__";

std::string ascii_lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    });
    return value;
}

bool is_disabled_token(const std::string &lowered) {
    return lowered.empty() || lowered == "0" || lowered == "off" || lowered == "none"
        || lowered == "false" || lowered == "no" || lowered == "disabled";
}

int64_t parse_nonnegative_int(const std::string &raw, int64_t fallback) {
    const auto trimmed = strip_config_value(raw);
    if (trimmed.empty()) return fallback;
    const auto parsed = parse_configuration_integer(trimmed);
    if (!parsed) return fallback;
    if (configuration_integer_less(*parsed, "0")) return 0;
    if (configuration_integer_less(std::to_string(std::numeric_limits<int64_t>::max()), *parsed)) {
        return std::numeric_limits<int64_t>::max();
    }
    try {
        return std::stoll(*parsed);
    } catch (...) {
        return fallback;
    }
}

int64_t bytes_to_used_mib(uint64_t bytes) {
    if (bytes == 0) return 0;
    return static_cast<int64_t>((bytes + (kBytesPerMiB - 1)) / kBytesPerMiB);
}

int64_t system_now_epoch() {
    return static_cast<int64_t>(std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
}

bool is_hybrid_recurrent_kv_model(const std::string &model_id) {
    if (model_id.empty()) return false;
    if (qwen4_35b_a3b(model_id)) return true;
    std::string stripped = model_id;
    const auto colon = stripped.find(':');
    if (colon != std::string::npos) {
        stripped = stripped.substr(0, colon);
        if (qwen4_35b_a3b(stripped)) return true;
    }
    const std::string lower = ascii_lower(stripped);
    return lower.find("qwen4-35b-a3b") != std::string::npos
        || lower.find("qwen4_35b_a3b") != std::string::npos
        || lower.find("qwen3.5-") != std::string::npos
        || lower.find("jamba") != std::string::npos
        || lower.find("bamba") != std::string::npos
        || lower.find("mamba") != std::string::npos
        || lower.find("nemotron-h") != std::string::npos
        || lower.find("falcon-h1") != std::string::npos
        || lower.find("granite-4.0-h") != std::string::npos;
}

} // namespace

std::string slot_cache_sha256_hex(const std::string &input) {
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char *>(input.data()), input.size(), digest);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(SHA256_DIGEST_LENGTH * 2, '\0');
    for (size_t i = 0; i < SHA256_DIGEST_LENGTH; ++i) {
        out[i * 2] = kHex[(digest[i] >> 4) & 0x0F];
        out[i * 2 + 1] = kHex[digest[i] & 0x0F];
    }
    return out;
}

std::string slot_cache_trim_key(const std::string &raw_key) {
    size_t start = 0;
    while (start < raw_key.size() && (raw_key[start] == ' ' || raw_key[start] == '\t'
        || raw_key[start] == '\r' || raw_key[start] == '\n' || raw_key[start] == '\v' || raw_key[start] == '\f')) {
        ++start;
    }
    size_t end = raw_key.size();
    while (end > start && (raw_key[end - 1] == ' ' || raw_key[end - 1] == '\t'
        || raw_key[end - 1] == '\r' || raw_key[end - 1] == '\n' || raw_key[end - 1] == '\v' || raw_key[end - 1] == '\f')) {
        --end;
    }
    return raw_key.substr(start, end - start);
}

std::string slot_cache_key_digest(const std::string &prompt_cache_key) {
    const std::string trimmed = slot_cache_trim_key(prompt_cache_key);
    if (trimmed.empty()) return {};
    return slot_cache_sha256_hex(trimmed);
}

std::string slot_cache_model_fingerprint(
    const std::string &model_id,
    const std::string &quant,
    int64_t ctx_size,
    const std::string &kv_cache_type) {
    std::string payload;
    payload.reserve(model_id.size() + quant.size() + kv_cache_type.size() + 32);
    payload.append(model_id);
    payload.push_back('\0');
    payload.append(quant);
    payload.push_back('\0');
    payload.append(std::to_string(ctx_size));
    payload.push_back('\0');
    payload.append(kv_cache_type);
    return slot_cache_sha256_hex(payload);
}

std::string slot_cache_filename(
    const std::string &model_id,
    const std::string &quant,
    int64_t ctx_size,
    const std::string &kv_cache_type,
    const std::string &prompt_cache_key) {
    const std::string trimmed = slot_cache_trim_key(prompt_cache_key);
    if (trimmed.empty()) return {};
    std::string payload;
    payload.reserve(model_id.size() + quant.size() + kv_cache_type.size() + trimmed.size() + 32);
    payload.append(model_id);
    payload.push_back('\0');
    payload.append(quant);
    payload.push_back('\0');
    payload.append(std::to_string(ctx_size));
    payload.push_back('\0');
    payload.append(kv_cache_type);
    payload.push_back('\0');
    payload.append(trimmed);
    return slot_cache_sha256_hex(payload) + ".bin";
}

bool is_valid_sha256_hex(const std::string &value) {
    if (value.size() != 64) return false;
    for (unsigned char c : value) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

bool is_valid_slot_cache_filename(const std::string &filename) {
    if (filename.size() != 68) return false;
    if (filename.compare(64, 4, ".bin") != 0) return false;
    return is_valid_sha256_hex(filename.substr(0, 64));
}

LlmSlotDiskCacheConfig resolve_llm_slot_disk_cache_config(const LlmCacheEnvironment &environment) {
    LlmSlotDiskCacheConfig config;
    const auto env = environment ? environment : native_llm_cache_environment();

    const std::string raw_dir = env("LLM_SLOT_CACHE_DIR", kUnsetSentinel);
    if (raw_dir != kUnsetSentinel) {
        const std::string stripped = strip_config_value(raw_dir);
        const std::string lowered = ascii_lower(stripped);
        if (is_disabled_token(lowered)) {
            config.enabled = false;
            config.disable_reason = "disabled by LLM_SLOT_CACHE_DIR";
            return config;
        }
        config.directory = fs::path(stripped);
    } else {
        std::string data_dir;
        for (const char *var : {"EZLOCALAI_DATA_DIR", "DATA_DIR", "MODELS_PATH", "LLAMA_CACHE"}) {
            const std::string candidate = strip_config_value(env(var, ""));
            if (!candidate.empty()) {
                data_dir = candidate;
                break;
            }
        }
        if (data_dir.empty()) {
            data_dir = "data";
        }
        config.directory = fs::path(data_dir) / "slot_cache";
    }

    const std::string raw_max = strip_config_value(env("LLM_SLOT_CACHE_MAX_MIB", "32768"));
    const std::string lowered_max = ascii_lower(raw_max);
    if (!raw_max.empty() && is_disabled_token(lowered_max)) {
        config.enabled = false;
        config.configured_max_mib = 0;
        config.effective_max_mib = 0;
        config.disable_reason = "disabled by LLM_SLOT_CACHE_MAX_MIB";
        return config;
    }
    if (!raw_max.empty()) {
        const auto parsed = parse_configuration_integer(raw_max);
        if (parsed) {
            if (!configuration_integer_less("0", *parsed)) {
                config.enabled = false;
                config.configured_max_mib = 0;
                config.effective_max_mib = 0;
                config.disable_reason = "disabled by non-positive LLM_SLOT_CACHE_MAX_MIB";
                return config;
            }
            config.configured_max_mib = parse_nonnegative_int(*parsed, 32768);
        } else {
            config.configured_max_mib = 32768;
        }
    }

    config.disk_margin_mib = parse_nonnegative_int(env("LLM_SLOT_CACHE_DISK_MARGIN_MIB", "8192"), 8192);
    config.min_tokens = parse_nonnegative_int(env("LLM_SLOT_CACHE_MIN_TOKENS", "4096"), 4096);
    config.always_spill_tokens = parse_nonnegative_int(env("LLM_SLOT_CACHE_ALWAYS_SPILL_TOKENS", "16384"), 16384);
    config.delta_tokens = parse_nonnegative_int(env("LLM_SLOT_CACHE_DELTA_TOKENS", "8192"), 8192);
    const int64_t timeout = parse_nonnegative_int(env("LLM_SLOT_CACHE_TIMEOUT_SECONDS", "15"), 15);
    config.timeout_seconds = static_cast<int>(std::clamp<int64_t>(timeout, 1, 120));
    config.enabled = true;
    config.effective_max_mib = config.configured_max_mib;
    return config;
}

SlotDiskSpace native_slot_disk_space(const fs::path &directory) {
    std::error_code ec;
    const auto info = fs::space(directory, ec);
    if (ec) {
        return {0, 0, false};
    }
    return {static_cast<uint64_t>(info.available), static_cast<uint64_t>(info.capacity), true};
}

int64_t extract_slot_cache_prompt_tokens(const std::string &json_body) {
    if (json_body.empty()) return 0;
    // Fast path: >99% of streamed SSE delta chunks contain neither "usage" nor "timings".
    if (json_body.find("\"usage\"") == std::string::npos
        && json_body.find("\"timings\"") == std::string::npos) {
        return 0;
    }
    try {
        const auto parsed = Json::parse(json_body);
        if (!parsed.is_object()) return 0;
        if (parsed.contains("usage") && parsed["usage"].is_object()) {
            const auto &usage = parsed["usage"];
            if (usage.contains("prompt_tokens") && usage["prompt_tokens"].is_number()) {
                const int64_t tokens = usage["prompt_tokens"].get<int64_t>();
                if (tokens > 0) return tokens;
            }
        }
        if (parsed.contains("timings") && parsed["timings"].is_object()) {
            const auto &timings = parsed["timings"];
            int64_t cached = 0;
            int64_t evaluated = 0;
            if (timings.contains("cache_n") && timings["cache_n"].is_number()) {
                cached = std::max<int64_t>(0, timings["cache_n"].get<int64_t>());
            }
            if (timings.contains("prompt_n") && timings["prompt_n"].is_number()) {
                evaluated = std::max<int64_t>(0, timings["prompt_n"].get<int64_t>());
            }
            const int64_t total = cached + evaluated;
            if (total > 0) return total;
        }
    } catch (...) {
        return 0;
    }
    return 0;
}

uint64_t estimate_slot_ram_bytes(
    int64_t prompt_tokens,
    const std::string &kv_cache_type,
    uint64_t observed_bytes_per_token,
    const std::string &model_id) {
    const uint64_t tokens = static_cast<uint64_t>(std::max<int64_t>(0, prompt_tokens));
    const bool hybrid = is_hybrid_recurrent_kv_model(model_id);
    uint64_t bytes_per_token = observed_bytes_per_token;
    uint64_t base_bytes = 0;
    if (bytes_per_token == 0) {
        const std::string lowered = ascii_lower(strip_config_value(kv_cache_type));
        if (hybrid) {
            // Hybrid GDN/Mamba + sparse full-attention models (e.g., Qwen4-35B-A3B:
            // fixed recurrent state ~150 MiB + ~12-16 KiB/tok attention KV at q8_0).
            base_bytes = 150ULL * kBytesPerMiB;
            if (lowered == "f32") {
                bytes_per_token = 65536ULL; // 64 KiB/tok
            } else if (lowered == "f16") {
                bytes_per_token = 32768ULL; // 32 KiB/tok
            } else if (lowered == "q8_0") {
                bytes_per_token = 16384ULL; // 16 KiB/tok
            } else {
                bytes_per_token = 8192ULL;  // 8 KiB/tok (q4_0 / default)
            }
        } else {
            if (lowered == "f32") {
                bytes_per_token = 393216ULL; // 384 KiB/tok
            } else if (lowered == "f16") {
                bytes_per_token = 196608ULL; // 192 KiB/tok
            } else if (lowered == "q8_0") {
                bytes_per_token = 98304ULL;  // 96 KiB/tok
            } else {
                bytes_per_token = 49152ULL;  // 48 KiB/tok (q4_0 / default)
            }
        }
    }
    if (tokens == 0) {
        return base_bytes > 0 ? base_bytes : (64ULL * kBytesPerMiB);
    }
    const uint64_t token_bytes = tokens > (std::numeric_limits<uint64_t>::max() / bytes_per_token)
        ? std::numeric_limits<uint64_t>::max()
        : tokens * bytes_per_token;
    const uint64_t estimated = token_bytes > (std::numeric_limits<uint64_t>::max() - base_bytes)
        ? std::numeric_limits<uint64_t>::max()
        : (token_bytes + base_bytes);
    return std::max<uint64_t>(kBytesPerMiB, estimated);
}

LlmSlotDiskCache::LlmSlotDiskCache(
    LlmSlotDiskCacheConfig config,
    SlotDiskSpaceProbe space_probe,
    SlotClock clock)
    : config_(std::move(config)),
      space_probe_(space_probe ? std::move(space_probe) : SlotDiskSpaceProbe(native_slot_disk_space)),
      clock_(clock ? std::move(clock) : SlotClock(system_now_epoch)) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!config_.enabled) {
        config_.effective_max_mib = 0;
        return;
    }
    if (!initialize_directory_locked()) {
        config_.enabled = false;
        config_.effective_max_mib = 0;
        std::cerr << "[SlotDiskCache] Disabled: " << config_.disable_reason << "\n";
        return;
    }
    load_index_locked();

    const SlotDiskSpace space = space_probe_(config_.directory);
    if (!space.ok) {
        config_.enabled = false;
        config_.effective_max_mib = 0;
        config_.disable_reason = "disk space probe unavailable for " + config_.directory.string();
        std::cerr << "[SlotDiskCache] Disabled: " << config_.disable_reason << "\n";
        return;
    }

    const uint64_t margin_bytes = static_cast<uint64_t>(std::max<int64_t>(0, config_.disk_margin_mib)) * kBytesPerMiB;
    const uint64_t configured_max_bytes = static_cast<uint64_t>(std::max<int64_t>(0, config_.configured_max_mib)) * kBytesPerMiB;
    const uint64_t total_disk_for_cache = (space.available_bytes + total_ssd_bytes_ > margin_bytes)
        ? (space.available_bytes + total_ssd_bytes_ - margin_bytes)
        : 0;
    const uint64_t effective_bytes = std::min(configured_max_bytes, total_disk_for_cache);
    config_.effective_max_mib = static_cast<int64_t>(effective_bytes / kBytesPerMiB);

    if (config_.effective_max_mib <= 0) {
        // Reclaim any pre-existing cache files if disk is below margin, then disable cleanly.
        enforce_budget_locked();
        config_.enabled = false;
        config_.effective_max_mib = 0;
        config_.disable_reason = "insufficient free disk space (available="
            + std::to_string(space.available_bytes / kBytesPerMiB) + " MiB, margin="
            + std::to_string(config_.disk_margin_mib) + " MiB)";
        std::cerr << "[SlotDiskCache] Disabled: " << config_.disable_reason << "\n";
        return;
    }

    enforce_budget_locked();
}

std::shared_ptr<LlmSlotDiskCache> LlmSlotDiskCache::from_environment(
    const LlmCacheEnvironment &environment,
    SlotDiskSpaceProbe space_probe,
    SlotClock clock) {
    return std::make_shared<LlmSlotDiskCache>(
        resolve_llm_slot_disk_cache_config(environment),
        std::move(space_probe),
        std::move(clock));
}

bool LlmSlotDiskCache::enabled() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_.enabled;
}

std::string LlmSlotDiskCache::disable_reason() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_.disable_reason;
}

fs::path LlmSlotDiskCache::directory() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_.directory;
}

int LlmSlotDiskCache::timeout_seconds() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_.timeout_seconds;
}

LlmSlotDiskCacheConfig LlmSlotDiskCache::config() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_;
}

int64_t LlmSlotDiskCache::now_epoch_locked() const {
    return clock_ ? clock_() : system_now_epoch();
}

bool LlmSlotDiskCache::initialize_directory_locked() {
    if (config_.directory.empty()) {
        config_.disable_reason = "empty slot cache directory";
        return false;
    }
    std::error_code ec;
    fs::create_directories(config_.directory, ec);
    if (ec || !fs::is_directory(config_.directory, ec)) {
        config_.disable_reason = "cannot create directory '" + config_.directory.string() + "'"
            + (ec ? (": " + ec.message()) : "");
        return false;
    }
    const fs::path probe = config_.directory / (".write_probe." + std::to_string(getpid()) + "." + std::to_string(++tmp_seq_));
    {
        std::ofstream out(probe, std::ios::binary | std::ios::trunc);
        out << "ok";
        out.flush();
        if (!out.good()) {
            fs::remove(probe, ec);
            config_.disable_reason = "directory is not writable: " + config_.directory.string();
            return false;
        }
    }
    fs::remove(probe, ec);
    return true;
}

void LlmSlotDiskCache::load_index_locked() {
    ssd_lru_.clear();
    ssd_index_.clear();
    total_ssd_bytes_ = 0;

    bool index_dirty = false;
    const fs::path index_path = config_.directory / "index.json";
    std::vector<SlotCacheEntry> loaded;
    std::unordered_map<std::string, size_t> seen_filename;

    std::error_code ec;
    if (fs::is_regular_file(index_path, ec)) {
        try {
            std::ifstream in(index_path);
            const auto doc = Json::parse(in);
            if (doc.is_object() && doc.contains("entries") && doc["entries"].is_array()) {
                for (const auto &item : doc["entries"]) {
                    if (!item.is_object()) {
                        index_dirty = true;
                        continue;
                    }
                    const std::string filename = item.value("filename", std::string{});
                    const std::string key_digest = item.value("key_digest", std::string{});
                    const std::string model_fp = item.value("model_fingerprint", std::string{});
                    if (!is_valid_slot_cache_filename(filename) || !is_valid_sha256_hex(key_digest) || !is_valid_sha256_hex(model_fp)) {
                        index_dirty = true;
                        continue;
                    }
                    const fs::path file_path = config_.directory / filename;
                    std::error_code file_ec;
                    const auto status = fs::symlink_status(file_path, file_ec);
                    if (file_ec || !fs::is_regular_file(status)) {
                        index_dirty = true;
                        continue;
                    }
                    const uint64_t actual_size = fs::file_size(file_path, file_ec);
                    if (file_ec || actual_size == 0) {
                        fs::remove(file_path, file_ec);
                        index_dirty = true;
                        continue;
                    }
                    SlotCacheEntry entry;
                    entry.filename = filename;
                    entry.key_digest = key_digest;
                    entry.model_fingerprint = model_fp;
                    entry.size_bytes = actual_size;
                    entry.prompt_tokens = std::max<int64_t>(0, item.value("prompt_tokens", int64_t(0)));
                    entry.last_used_epoch = std::max<int64_t>(0, item.value("last_used_epoch", int64_t(0)));
                    if (actual_size != item.value("size_bytes", uint64_t(0))) {
                        index_dirty = true;
                    }
                    const auto prev = seen_filename.find(filename);
                    if (prev != seen_filename.end()) {
                        if (entry.last_used_epoch >= loaded[prev->second].last_used_epoch) {
                            loaded[prev->second] = std::move(entry);
                        }
                        index_dirty = true;
                    } else {
                        seen_filename[filename] = loaded.size();
                        loaded.push_back(std::move(entry));
                    }
                }
            } else {
                index_dirty = true;
            }
        } catch (const std::exception &error) {
            std::cerr << "[SlotDiskCache] Failed to parse " << index_path.string() << " (" << error.what() << "); rebuilding clean index\n";
            index_dirty = true;
        }
    }

    // Order MRU first (newest last_used_epoch at front of ssd_lru_).
    std::stable_sort(loaded.begin(), loaded.end(), [](const SlotCacheEntry &a, const SlotCacheEntry &b) {
        return a.last_used_epoch > b.last_used_epoch;
    });
    const uint64_t base_seq = access_seq_ + loaded.size();
    for (size_t i = 0; i < loaded.size(); ++i) {
        total_ssd_bytes_ += loaded[i].size_bytes;
        ssd_lru_.push_back(SsdNode{std::move(loaded[i]), base_seq - i});
        auto it = std::prev(ssd_lru_.end());
        ssd_index_[it->entry.filename] = it;
    }
    access_seq_ = base_seq;

    // Sweep orphaned .bin / stale .tmp / .write_probe files not tracked in index.
    for (const auto &dir_entry : fs::directory_iterator(config_.directory, ec)) {
        if (ec) break;
        const std::string name = dir_entry.path().filename().string();
        if (name == "index.json") continue;
        const bool is_bin = name.size() > 4 && name.compare(name.size() - 4, 4, ".bin") == 0;
        const bool is_tmp = name.rfind("index.json.tmp.", 0) == 0 || name.rfind(".write_probe.", 0) == 0;
        if ((is_bin && ssd_index_.find(name) == ssd_index_.end()) || is_tmp) {
            std::error_code rm_ec;
            fs::remove(dir_entry.path(), rm_ec);
            index_dirty = true;
        }
    }

    if (index_dirty) {
        save_index_locked();
    }
}

bool LlmSlotDiskCache::save_index_locked() {
    if (!config_.enabled || config_.directory.empty()) return false;
    Json entries = Json::array();
    for (const auto &node : ssd_lru_) {
        entries.push_back(Json{
            {"filename", node.entry.filename},
            {"key_digest", node.entry.key_digest},
            {"model_fingerprint", node.entry.model_fingerprint},
            {"size_bytes", node.entry.size_bytes},
            {"prompt_tokens", node.entry.prompt_tokens},
            {"last_used_epoch", node.entry.last_used_epoch},
        });
    }
    const Json doc{
        {"version", 1},
        {"entries", std::move(entries)},
    };

    const fs::path index_path = config_.directory / "index.json";
    const fs::path tmp_path = config_.directory / ("index.json.tmp." + std::to_string(getpid()) + "." + std::to_string(++tmp_seq_));
    std::error_code ec;
    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        out << doc.dump();
        out.flush();
        if (!out.good()) {
            fs::remove(tmp_path, ec);
            return false;
        }
    }
    fs::rename(tmp_path, index_path, ec);
    if (ec) {
        fs::remove(tmp_path, ec);
        return false;
    }
    return true;
}

void LlmSlotDiskCache::remove_entry_locked(std::list<SsdNode>::iterator it, bool delete_file) {
    const std::string filename = it->entry.filename;
    const uint64_t bytes = it->entry.size_bytes;
    ssd_index_.erase(filename);
    ssd_lru_.erase(it);
    total_ssd_bytes_ = total_ssd_bytes_ >= bytes ? (total_ssd_bytes_ - bytes) : 0;
    if (delete_file && !config_.directory.empty() && is_valid_slot_cache_filename(filename)) {
        std::error_code ec;
        fs::remove(config_.directory / filename, ec);
    }
}

bool LlmSlotDiskCache::enforce_budget_locked(const std::string &protected_filename) {
    const SlotDiskSpace space = space_probe_(config_.directory);
    const uint64_t margin_bytes = static_cast<uint64_t>(std::max<int64_t>(0, config_.disk_margin_mib)) * kBytesPerMiB;
    const uint64_t configured_max_bytes = static_cast<uint64_t>(std::max<int64_t>(0, config_.configured_max_mib)) * kBytesPerMiB;

    uint64_t reclaimed_bytes = 0;
    const auto effective_available = [&]() -> uint64_t {
        if (!space.ok) return 0;
        return space.available_bytes + reclaimed_bytes;
    };
    const auto compute_effective_max_bytes = [&]() -> uint64_t {
        if (!space.ok) return 0;
        const uint64_t avail = effective_available();
        const uint64_t disk_for_cache = (avail + total_ssd_bytes_ > margin_bytes)
            ? (avail + total_ssd_bytes_ - margin_bytes)
            : 0;
        return std::min(configured_max_bytes, disk_for_cache);
    };
    const auto violates_limits = [&]() -> bool {
        if (total_ssd_bytes_ > configured_max_bytes) return true;
        if (space.ok && effective_available() < margin_bytes) return true;
        if (space.ok && total_ssd_bytes_ > compute_effective_max_bytes()) return true;
        return false;
    };

    bool evicted_any = false;
    // Pass 1: Evict oldest LRU entries other than protected_filename.
    while (!ssd_lru_.empty() && violates_limits()) {
        auto victim = ssd_lru_.end();
        for (auto it = ssd_lru_.end(); it != ssd_lru_.begin();) {
            --it;
            if (it->entry.filename != protected_filename) {
                victim = it;
                break;
            }
        }
        if (victim == ssd_lru_.end()) {
            break;
        }
        reclaimed_bytes += victim->entry.size_bytes;
        remove_entry_locked(victim, true);
        evicted_any = true;
    }

    // Pass 2: If even the protected entry alone violates max_mib or free-disk margin, evict it too.
    bool protected_survived = true;
    if (!protected_filename.empty() && violates_limits()) {
        const auto found = ssd_index_.find(protected_filename);
        if (found != ssd_index_.end()) {
            reclaimed_bytes += found->second->entry.size_bytes;
            remove_entry_locked(found->second, true);
            evicted_any = true;
            protected_survived = false;
        }
    }

    if (space.ok) {
        config_.effective_max_mib = static_cast<int64_t>(compute_effective_max_bytes() / kBytesPerMiB);
    }
    if (evicted_any) {
        save_index_locked();
    }
    return protected_survived;
}

void LlmSlotDiskCache::configure_ram_cache(
    const std::string &model_fingerprint,
    int64_t effective_ram_mib,
    const std::string &kv_cache_type,
    const std::string &model_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    ModelRamState state;
    state.budget_mib = std::max<int64_t>(0, effective_ram_mib);
    state.budget_bytes = static_cast<uint64_t>(state.budget_mib) * kBytesPerMiB;
    state.max_entries = state.budget_mib <= 0
        ? 0
        : static_cast<size_t>(std::max<int64_t>(1, state.budget_mib / 128));
    state.kv_cache_type = kv_cache_type.empty() ? "q4_0" : kv_cache_type;
    state.model_id = model_id;
    // Preserve any previously observed bytes-per-token and model_id for this fingerprint if known.
    const auto existing = ram_models_.find(model_fingerprint);
    if (existing != ram_models_.end()) {
        state.observed_bytes_per_token = existing->second.observed_bytes_per_token;
        if (state.model_id.empty()) {
            state.model_id = existing->second.model_id;
        }
    }
    ram_models_[model_fingerprint] = std::move(state);
    // Reset transient backoff on server restart (keep nothing stale from previous process).
    failure_states_.erase(model_fingerprint);
}

void LlmSlotDiskCache::clear_ram_cache(const std::string &model_fingerprint) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (model_fingerprint.empty()) {
        for (auto &kv : ram_models_) {
            kv.second.lru.clear();
            kv.second.index.clear();
            kv.second.used_bytes = 0;
        }
        return;
    }
    const auto found = ram_models_.find(model_fingerprint);
    if (found != ram_models_.end()) {
        found->second.lru.clear();
        found->second.index.clear();
        found->second.used_bytes = 0;
    }
}

size_t LlmSlotDiskCache::prune_stale_fingerprints(const std::set<std::string> &valid_fingerprints) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!config_.enabled || valid_fingerprints.empty()) return 0;
    size_t removed = 0;
    for (auto it = ssd_lru_.begin(); it != ssd_lru_.end();) {
        auto current = it++;
        if (valid_fingerprints.find(current->entry.model_fingerprint) == valid_fingerprints.end()) {
            remove_entry_locked(current, true);
            ++removed;
        }
    }
    if (removed > 0) {
        save_index_locked();
        enforce_budget_locked();
    }
    return removed;
}

void LlmSlotDiskCache::mark_ram_hot_locked(
    const std::string &model_fingerprint,
    const std::string &key_digest,
    const std::string &kv_cache_type,
    const std::string &model_id,
    int64_t prompt_tokens,
    uint64_t known_bytes) {
    if (model_fingerprint.empty() || key_digest.empty()) return;
    auto &state = ram_models_[model_fingerprint];
    if (state.kv_cache_type.empty() && !kv_cache_type.empty()) {
        state.kv_cache_type = kv_cache_type;
    }
    if (state.model_id.empty() && !model_id.empty()) {
        state.model_id = model_id;
    }
    if (state.budget_bytes == 0 || state.max_entries == 0) {
        return;
    }

    uint64_t estimated = estimate_slot_ram_bytes(
        prompt_tokens, state.kv_cache_type, state.observed_bytes_per_token, state.model_id);
    if (known_bytes > 0) {
        estimated = std::max(estimated, known_bytes);
    }

    const int64_t now = now_epoch_locked();
    const auto existing = state.index.find(key_digest);
    if (existing != state.index.end()) {
        const uint64_t old_bytes = existing->second->estimated_bytes;
        state.used_bytes = state.used_bytes >= old_bytes ? (state.used_bytes - old_bytes) : 0;
        existing->second->estimated_bytes = estimated;
        existing->second->prompt_tokens = std::max(existing->second->prompt_tokens, prompt_tokens);
        existing->second->last_used_epoch = now;
        existing->second->access_seq = ++access_seq_;
        state.used_bytes += estimated;
        state.lru.splice(state.lru.begin(), state.lru, existing->second);
    } else {
        state.lru.push_front(RamNode{key_digest, estimated, std::max<int64_t>(0, prompt_tokens), now, ++access_seq_});
        state.index[key_digest] = state.lru.begin();
        state.used_bytes += estimated;
    }

    // Evict LRU entries while over RAM budget or entry cap.
    // Keep at least the newly active MRU entry if it fits within budget; if a single entry
    // alone exceeds budget_bytes, evict it too (llama-server won't retain an oversize state in RAM).
    while (!state.lru.empty() && (state.used_bytes > state.budget_bytes || state.lru.size() > state.max_entries)) {
        const auto &victim = state.lru.back();
        state.used_bytes = state.used_bytes >= victim.estimated_bytes ? (state.used_bytes - victim.estimated_bytes) : 0;
        state.index.erase(victim.key_digest);
        state.lru.pop_back();
    }
}

bool LlmSlotDiskCache::is_model_suppressed_locked(const std::string &model_fingerprint, int64_t now) const {
    const auto found = failure_states_.find(model_fingerprint);
    if (found == failure_states_.end()) return false;
    if (found->second.permanently_unsupported) return true;
    return found->second.backoff_until_epoch > now;
}

double LlmSlotDiskCache::ram_pressure_locked(const std::string &model_fingerprint) const {
    const auto found = ram_models_.find(model_fingerprint);
    if (found == ram_models_.end()) return 1.0;
    if (found->second.budget_bytes == 0 || found->second.max_entries == 0) return 1.0;
    const double byte_pressure = static_cast<double>(found->second.used_bytes) / static_cast<double>(found->second.budget_bytes);
    const double entry_pressure = static_cast<double>(found->second.lru.size()) / static_cast<double>(found->second.max_entries);
    return std::clamp(std::max(byte_pressure, entry_pressure), 0.0, 1.0);
}

bool LlmSlotDiskCache::is_permanent_unsupported_error(int http_status, const std::string &error_body) const {
    if (http_status == 404 || http_status == 405 || http_status == 501) return true;
    const std::string lower = ascii_lower(error_body);
    return lower.find("not supported") != std::string::npos
        || lower.find("unsupported") != std::string::npos
        || lower.find("slot save path") != std::string::npos
        || lower.find("slot_save_path") != std::string::npos
        || lower.find("save_path is not set") != std::string::npos
        || lower.find("state saving") != std::string::npos;
}

std::optional<std::string> LlmSlotDiskCache::lookup_restore_filename(
    const std::string &model_id,
    const std::string &quant,
    int64_t ctx_size,
    const std::string &kv_cache_type,
    const std::string &prompt_cache_key) {
    const std::string key_digest = slot_cache_key_digest(prompt_cache_key);
    if (key_digest.empty()) return std::nullopt;
    const std::string model_fp = slot_cache_model_fingerprint(model_id, quant, ctx_size, kv_cache_type);

    std::lock_guard<std::mutex> lock(mutex_);
    if (!config_.enabled) return std::nullopt;

    // Fast path: RAM-hot hit -> zero filesystem I/O, zero HTTP overhead!
    const auto ram_it = ram_models_.find(model_fp);
    if (ram_it != ram_models_.end() && ram_it->second.index.find(key_digest) != ram_it->second.index.end()) {
        return std::nullopt;
    }

    if (is_model_suppressed_locked(model_fp, now_epoch_locked())) {
        return std::nullopt;
    }

    const std::string filename = slot_cache_filename(model_id, quant, ctx_size, kv_cache_type, prompt_cache_key);
    if (!is_valid_slot_cache_filename(filename)) return std::nullopt;

    const auto ssd_it = ssd_index_.find(filename);
    if (ssd_it == ssd_index_.end()) return std::nullopt;
    if (ssd_it->second->entry.model_fingerprint != model_fp) return std::nullopt;

    std::error_code ec;
    const fs::path full_path = config_.directory / filename;
    if (!fs::is_regular_file(full_path, ec) || fs::file_size(full_path, ec) == 0 || ec) {
        remove_entry_locked(ssd_it->second, true);
        save_index_locked();
        return std::nullopt;
    }
    return filename;
}

void LlmSlotDiskCache::note_restore_success(
    const std::string &model_id,
    const std::string &quant,
    int64_t ctx_size,
    const std::string &kv_cache_type,
    const std::string &prompt_cache_key) {
    const std::string key_digest = slot_cache_key_digest(prompt_cache_key);
    if (key_digest.empty()) return;
    const std::string model_fp = slot_cache_model_fingerprint(model_id, quant, ctx_size, kv_cache_type);
    const std::string filename = slot_cache_filename(model_id, quant, ctx_size, kv_cache_type, prompt_cache_key);

    std::lock_guard<std::mutex> lock(mutex_);
    int64_t prompt_tokens = 0;
    uint64_t known_bytes = 0;
    const auto ssd_it = ssd_index_.find(filename);
    if (ssd_it != ssd_index_.end()) {
        ssd_it->second->entry.last_used_epoch = now_epoch_locked();
        ssd_it->second->access_seq = ++access_seq_;
        prompt_tokens = ssd_it->second->entry.prompt_tokens;
        known_bytes = ssd_it->second->entry.size_bytes;
        ssd_lru_.splice(ssd_lru_.begin(), ssd_lru_, ssd_it->second);
        save_index_locked();
    }
    ++hits_;
    mark_ram_hot_locked(model_fp, key_digest, kv_cache_type, model_id, prompt_tokens, known_bytes);
}

bool LlmSlotDiskCache::note_restore_failure(
    const std::string &model_id,
    const std::string &quant,
    int64_t ctx_size,
    const std::string &kv_cache_type,
    const std::string &prompt_cache_key,
    int http_status,
    const std::string &error_body) {
    const std::string model_fp = slot_cache_model_fingerprint(model_id, quant, ctx_size, kv_cache_type);
    const std::string filename = slot_cache_filename(model_id, quant, ctx_size, kv_cache_type, prompt_cache_key);

    std::lock_guard<std::mutex> lock(mutex_);
    // Evict broken SSD entry so we never retry a corrupted checkpoint.
    const auto ssd_it = ssd_index_.find(filename);
    if (ssd_it != ssd_index_.end()) {
        remove_entry_locked(ssd_it->second, true);
        save_index_locked();
    }

    auto &state = failure_states_[model_fp];
    bool should_log = false;
    if (is_permanent_unsupported_error(http_status, error_body)) {
        state.permanently_unsupported = true;
        should_log = !state.logged_unsupported;
        state.logged_unsupported = true;
    } else {
        should_log = !state.logged_restore_failure;
        state.logged_restore_failure = true;
    }
    return should_log;
}

std::optional<std::string> LlmSlotDiskCache::record_completion_and_should_save(
    const std::string &model_id,
    const std::string &quant,
    int64_t ctx_size,
    const std::string &kv_cache_type,
    const std::string &prompt_cache_key,
    int64_t prompt_tokens) {
    const std::string key_digest = slot_cache_key_digest(prompt_cache_key);
    if (key_digest.empty()) return std::nullopt;
    const std::string model_fp = slot_cache_model_fingerprint(model_id, quant, ctx_size, kv_cache_type);
    const std::string filename = slot_cache_filename(model_id, quant, ctx_size, kv_cache_type, prompt_cache_key);

    std::lock_guard<std::mutex> lock(mutex_);
    uint64_t known_bytes = 0;
    const auto ssd_it = ssd_index_.find(filename);
    const bool already_on_ssd = (ssd_it != ssd_index_.end() && ssd_it->second->entry.model_fingerprint == model_fp);
    int64_t saved_prompt_tokens = 0;
    int64_t saved_epoch = 0;
    if (already_on_ssd) {
        known_bytes = ssd_it->second->entry.size_bytes;
        saved_prompt_tokens = ssd_it->second->entry.prompt_tokens;
        saved_epoch = ssd_it->second->entry.last_used_epoch;
    }

    // Always mark key RAM-hot (also updates warm_prompt_cache_digests).
    mark_ram_hot_locked(model_fp, key_digest, kv_cache_type, model_id, prompt_tokens, known_bytes);

    if (!config_.enabled) return std::nullopt;
    if (prompt_tokens < config_.min_tokens) return std::nullopt;
    const int64_t now = now_epoch_locked();
    if (is_model_suppressed_locked(model_fp, now)) return std::nullopt;

    const double pressure = ram_pressure_locked(model_fp);
    const bool should_spill = (pressure >= kSpillPressureThreshold) || (prompt_tokens >= config_.always_spill_tokens);
    if (!should_spill) return std::nullopt;

    if (already_on_ssd && config_.delta_tokens > 0) {
        // Avoid re-saving an already-persisted checkpoint on every turn >= always_spill_tokens
        // until prompt_tokens grows by at least delta_tokens, or RAM pressure is high and the
        // saved checkpoint is stale (> kStaleSpillAgeSeconds old with additional tokens).
        const bool grew_enough = prompt_tokens >= saved_prompt_tokens
            && (prompt_tokens - saved_prompt_tokens) >= config_.delta_tokens;
        const int64_t saved_age = now >= saved_epoch ? (now - saved_epoch) : 0;
        const bool stale_under_pressure = (pressure >= kSpillPressureThreshold)
            && (prompt_tokens > saved_prompt_tokens)
            && (saved_age > kStaleSpillAgeSeconds);
        if (!grew_enough && !stale_under_pressure) {
            return std::nullopt;
        }
    }

    if (!is_valid_slot_cache_filename(filename)) return std::nullopt;
    return filename;
}

bool LlmSlotDiskCache::note_save_success(
    const std::string &model_id,
    const std::string &quant,
    int64_t ctx_size,
    const std::string &kv_cache_type,
    const std::string &prompt_cache_key,
    int64_t prompt_tokens) {
    const std::string key_digest = slot_cache_key_digest(prompt_cache_key);
    if (key_digest.empty()) return false;
    const std::string model_fp = slot_cache_model_fingerprint(model_id, quant, ctx_size, kv_cache_type);
    const std::string filename = slot_cache_filename(model_id, quant, ctx_size, kv_cache_type, prompt_cache_key);
    if (!is_valid_slot_cache_filename(filename)) return false;

    std::lock_guard<std::mutex> lock(mutex_);
    if (!config_.enabled) return false;

    std::error_code ec;
    const fs::path full_path = config_.directory / filename;
    const auto status = fs::symlink_status(full_path, ec);
    if (ec || !fs::is_regular_file(status)) return false;
    const uint64_t actual_size = fs::file_size(full_path, ec);
    if (ec || actual_size == 0) {
        fs::remove(full_path, ec);
        return false;
    }

    // Reset transient backoff on success.
    const auto fail_it = failure_states_.find(model_fp);
    if (fail_it != failure_states_.end() && !fail_it->second.permanently_unsupported) {
        fail_it->second.consecutive_failures = 0;
        fail_it->second.backoff_until_epoch = 0;
    }

    const int64_t now = now_epoch_locked();
    const auto existing = ssd_index_.find(filename);
    if (existing != ssd_index_.end()) {
        const uint64_t old_size = existing->second->entry.size_bytes;
        total_ssd_bytes_ = total_ssd_bytes_ >= old_size ? (total_ssd_bytes_ - old_size) : 0;
        existing->second->entry.size_bytes = actual_size;
        existing->second->entry.prompt_tokens = std::max<int64_t>(0, prompt_tokens);
        existing->second->entry.last_used_epoch = now;
        existing->second->access_seq = ++access_seq_;
        total_ssd_bytes_ += actual_size;
        ssd_lru_.splice(ssd_lru_.begin(), ssd_lru_, existing->second);
    } else {
        SlotCacheEntry entry;
        entry.filename = filename;
        entry.key_digest = key_digest;
        entry.model_fingerprint = model_fp;
        entry.size_bytes = actual_size;
        entry.prompt_tokens = std::max<int64_t>(0, prompt_tokens);
        entry.last_used_epoch = now;
        ssd_lru_.push_front(SsdNode{std::move(entry), ++access_seq_});
        ssd_index_[filename] = ssd_lru_.begin();
        total_ssd_bytes_ += actual_size;
    }

    // Refine bytes-per-token estimate for this model's RAM pressure tracking
    // when the saved file size is consistent with a real serialized KV state (>= 1 KiB/token).
    if (prompt_tokens > 0 && actual_size >= static_cast<uint64_t>(prompt_tokens) * 1024ULL) {
        auto &ram = ram_models_[model_fp];
        const uint64_t measured_bpt = actual_size / static_cast<uint64_t>(prompt_tokens);
        ram.observed_bytes_per_token = ram.observed_bytes_per_token == 0
            ? measured_bpt
            : (ram.observed_bytes_per_token + measured_bpt) / 2;
    }

    const bool survived = enforce_budget_locked(filename);
    save_index_locked();
    if (survived) {
        ++saves_;
    }
    return survived;
}

bool LlmSlotDiskCache::note_save_failure(
    const std::string &model_id,
    const std::string &quant,
    int64_t ctx_size,
    const std::string &kv_cache_type,
    int http_status,
    const std::string &error_body) {
    const std::string model_fp = slot_cache_model_fingerprint(model_id, quant, ctx_size, kv_cache_type);

    std::lock_guard<std::mutex> lock(mutex_);
    auto &state = failure_states_[model_fp];
    const int64_t now = now_epoch_locked();
    bool should_log = false;
    if (is_permanent_unsupported_error(http_status, error_body)) {
        state.permanently_unsupported = true;
        should_log = !state.logged_unsupported;
        state.logged_unsupported = true;
    } else {
        ++state.consecutive_failures;
        const int shift = std::min(state.consecutive_failures - 1, 4);
        const int64_t backoff_seconds = 30LL << shift; // 30s, 60s, 120s, 240s, 480s
        state.backoff_until_epoch = now + backoff_seconds;
        should_log = !state.logged_save_failure;
        state.logged_save_failure = true;
    }
    return should_log;
}

bool LlmSlotDiskCache::is_ram_hot(const std::string &model_fingerprint, const std::string &key_digest) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto ram_it = ram_models_.find(model_fingerprint);
    if (ram_it == ram_models_.end()) return false;
    return ram_it->second.index.find(key_digest) != ram_it->second.index.end();
}

double LlmSlotDiskCache::ram_pressure(const std::string &model_fingerprint) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return ram_pressure_locked(model_fingerprint);
}

bool LlmSlotDiskCache::is_model_suppressed(const std::string &model_fingerprint) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return is_model_suppressed_locked(model_fingerprint, now_epoch_locked());
}

SlotDiskCacheTelemetry LlmSlotDiskCache::telemetry(bool include_ssd) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const bool ssd_active = config_.enabled && include_ssd;
    SlotDiskCacheTelemetry out;
    out.enabled = ssd_active;
    out.used_mib = ssd_active ? bytes_to_used_mib(total_ssd_bytes_) : 0;
    out.max_mib = ssd_active ? config_.effective_max_mib : 0;
    out.entries = ssd_active ? ssd_lru_.size() : 0;
    out.hits = hits_;
    out.saves = saves_;

    // Deduplicate warm key_digests across RAM-hot and SSD-cached entries,
    // ordered most-recently-used first, capped at kMaxWarmDigests (1024).
    struct Candidate {
        std::string digest;
        int64_t last_used_epoch = 0;
        uint64_t access_seq = 0;
        bool ram_hot = false;
    };
    std::unordered_map<std::string, Candidate> best;

    for (const auto &ram_kv : ram_models_) {
        for (const auto &node : ram_kv.second.lru) {
            if (!is_valid_sha256_hex(node.key_digest)) continue;
            auto it = best.find(node.key_digest);
            if (it == best.end()
                || node.last_used_epoch > it->second.last_used_epoch
                || (node.last_used_epoch == it->second.last_used_epoch && node.access_seq > it->second.access_seq)) {
                best[node.key_digest] = Candidate{node.key_digest, node.last_used_epoch, node.access_seq, true};
            }
        }
    }
    if (ssd_active) {
        for (const auto &node : ssd_lru_) {
            if (!is_valid_sha256_hex(node.entry.key_digest)) continue;
            auto it = best.find(node.entry.key_digest);
            if (it == best.end()
                || node.entry.last_used_epoch > it->second.last_used_epoch
                || (node.entry.last_used_epoch == it->second.last_used_epoch && !it->second.ram_hot && node.access_seq > it->second.access_seq)) {
                best[node.entry.key_digest] = Candidate{node.entry.key_digest, node.entry.last_used_epoch, node.access_seq, false};
            }
        }
    }

    std::vector<Candidate> ranked;
    ranked.reserve(best.size());
    for (auto &kv : best) {
        ranked.push_back(std::move(kv.second));
    }
    std::sort(ranked.begin(), ranked.end(), [](const Candidate &a, const Candidate &b) {
        if (a.last_used_epoch != b.last_used_epoch) return a.last_used_epoch > b.last_used_epoch;
        if (a.ram_hot != b.ram_hot) return a.ram_hot > b.ram_hot;
        if (a.access_seq != b.access_seq) return a.access_seq > b.access_seq;
        return a.digest < b.digest;
    });
    if (ranked.size() > kMaxWarmDigests) {
        ranked.resize(kMaxWarmDigests);
    }
    out.warm_prompt_cache_digests.reserve(ranked.size());
    for (auto &item : ranked) {
        out.warm_prompt_cache_digests.push_back(std::move(item.digest));
    }
    return out;
}

std::string LlmSlotDiskCache::heartbeat_extra_json(const std::string &disabled_override_reason) const {
    const bool override_disabled = !disabled_override_reason.empty();
    const auto stats = telemetry(!override_disabled);
    Json digests = Json::array();
    for (const auto &digest : stats.warm_prompt_cache_digests) {
        digests.push_back(digest);
    }
    Json payload{
        {"slot_disk_cache_enabled", stats.enabled},
        {"slot_disk_cache_mib", stats.used_mib},
        {"slot_disk_cache_max_mib", stats.max_mib},
        {"slot_disk_cache_entries", stats.entries},
        {"slot_disk_cache_hits", stats.hits},
        {"slot_disk_cache_saves", stats.saves},
        {"warm_prompt_cache_digests", std::move(digests)},
    };
    if (override_disabled) {
        payload["slot_disk_cache_disabled_reason"] = disabled_override_reason;
    } else if (!stats.enabled) {
        const std::string reason = disable_reason();
        if (!reason.empty()) {
            payload["slot_disk_cache_disabled_reason"] = reason;
        }
    }
    return payload.dump();
}

std::string LlmSlotDiskCache::runtime_stats_json(const std::string &disabled_override_reason) const {
    const bool override_disabled = !disabled_override_reason.empty();
    const auto stats = telemetry(!override_disabled);
    Json payload{
        {"slot_disk_cache_enabled", stats.enabled},
        {"slot_disk_cache_mib", stats.used_mib},
        {"slot_disk_cache_max_mib", stats.max_mib},
        {"slot_disk_cache_entries", stats.entries},
        {"slot_disk_cache_hits", stats.hits},
        {"slot_disk_cache_saves", stats.saves},
    };
    if (override_disabled) {
        payload["slot_disk_cache_disabled_reason"] = disabled_override_reason;
    } else if (!stats.enabled) {
        const std::string reason = disable_reason();
        if (!reason.empty()) {
            payload["slot_disk_cache_disabled_reason"] = reason;
        }
    }
    return payload.dump();
}

} // namespace ezlocalai
