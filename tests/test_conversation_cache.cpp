#include "ezlocalai/llm_request.hpp"
#include "ezlocalai/process.hpp"
#include "server-slot-sched.h"
#include <arpa/inet.h>
#include <openssl/sha.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <sys/socket.h>

static auto find_best(const server_prompt_cache & cache, const server_prompt & prompt, const server_tokens & tokens) {
    int lcp = 0;
    float f_keep_best = -1.0f;
    return cache.find_better(prompt, tokens, {}, lcp, f_keep_best);
}

static void check(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}
static server_prompt prompt(int branch, int count = 128) {
    llama_tokens tokens;
    for (int i = 0; i < count; ++i) tokens.push_back(i < 64 ? i : branch * 1000 + i);
    return {server_tokens(tokens, false), {}};
}
static server_prompt long_prompt(int branch, int shared_prefix, int total_len,
                                 const std::vector<int> & checkpoint_positions = {}) {
    llama_tokens tokens;
    tokens.reserve(total_len);
    for (int i = 0; i < total_len; ++i) {
        tokens.push_back(i < shared_prefix ? (i + 1) : (branch * 1000000 + i));
    }
    server_prompt result{server_tokens(tokens, false), {}};
    for (int pos : checkpoint_positions) {
        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        ckpt->n_tokens = pos;
        ckpt->pos_min = 0;
        ckpt->pos_max = pos > 0 ? pos - 1 : 0;
        ckpt->data_tgt = {1, 2, 3};
        result.checkpoints.push_back(std::move(ckpt));
    }
    return result;
}
static void policy() {
    auto a = prompt(1), b = prompt(2), c = prompt(3);
    server_prompt_cache cache(2, 4096);
    auto *saved_a = cache.alloc(a, 768 * 1024, 0);
    check(saved_a != nullptr, "save conversation A");
    check(cache.alloc(b, 768 * 1024, 0) != nullptr, "save conversation B");
    server_task request;
    request.tokens = a.tokens.clone();
    check(cache.alloc(c, 768 * 1024, 0, &request) != nullptr, "save C without evicting requested A");
    auto best = find_best(cache, c, a.tokens);
    check(best != cache.states.end() && &*best == saved_a, "requested cache survives eviction");
    check(cache.states.size() == 2 && cache.size() <= 2 * 1024 * 1024, "cache remains bounded");
    auto short_resident = prompt(0, 8);
    check(find_best(cache, short_resident, a.tokens) == best, "a short resident prefix cannot hide a longer cache hit");
    check(find_best(cache, a, a.tokens) == cache.states.end(), "resident continuation avoids a redundant restore");
    server_prompt_cache tight(1, 4096);
    check(tight.alloc(a, 400 * 1024, 200 * 1024) != nullptr, "cache includes target and draft state");
    check(tight.alloc(b, 400 * 1024, 200 * 1024, &request) == nullptr, "skip outgoing snapshot when both states exceed budget");
    check(find_best(tight, b, a.tokens) != tight.states.end(), "tight budget preserves requested state");
    check(tight.size() == 600 * 1024, "no transient cache-budget overrun");
    check(tight.alloc(c, 2 * 1024 * 1024, 0, &request) == nullptr, "oversize snapshot is rejected");
    check(tight.states.size() == 1, "oversize snapshot does not disturb requested cache");

    // Bug A: unnamed incoming request displacing a named resident conversation
    // must still trigger update_cache so slot 0's named state is not clobbered.
    {
        server_slot_sched sched;
        sched.slot_prompt_similarity = 0.1f;
        auto resident_prompt = prompt(1, 128);
        server_task prev_named;
        prev_named.params.prompt_cache_key = "conv-A";
        server_slot_info slot0;
        slot0.id = 0;
        slot0.prompt = &resident_prompt;
        slot0.task_prev = &prev_named;

        server_task incoming_unnamed;
        incoming_unnamed.tokens = prompt(1, 128).tokens.clone(); // high overlap (f_keep >= 0.5)
        const auto plan_unnamed = sched.select({slot0}, incoming_unnamed, {}, &cache);
        check(plan_unnamed.id_slot == 0 && plan_unnamed.update_cache,
              "unnamed incoming request must save named resident conversation before switching");

        server_task incoming_same;
        incoming_same.params.prompt_cache_key = "conv-A";
        incoming_same.tokens = prompt(1, 128).tokens.clone();
        const auto plan_same = sched.select({slot0}, incoming_same, {}, &cache);
        check(plan_same.id_slot == 0 && !plan_same.update_cache,
              "same prompt_cache_key continuation avoids redundant save");

        server_task prev_unnamed;
        slot0.task_prev = &prev_unnamed;
        server_task incoming_named;
        incoming_named.params.prompt_cache_key = "conv-B";
        incoming_named.tokens = prompt(1, 128).tokens.clone();
        const auto plan_named = sched.select({slot0}, incoming_named, {}, &cache);
        check(plan_named.id_slot == 0 && plan_named.update_cache,
              "named incoming request saves unnamed resident conversation");

        const auto plan_both_unnamed = sched.select({slot0}, incoming_unnamed, {}, &cache);
        check(plan_both_unnamed.id_slot == 0 && !plan_both_unnamed.update_cache,
              "two unnamed requests with high overlap retain legacy behavior");
    }

    // Bug B: LRU eviction refreshes recency on hit instead of blind FIFO.
    {
        server_prompt_cache lru(2, 4096);
        auto *state_a = lru.alloc(a, 768 * 1024, 0);
        auto *state_b = lru.alloc(b, 768 * 1024, 0);
        check(state_a != nullptr && state_b != nullptr, "LRU setup");
        // Duplicate hit refreshes A's recency above B.
        check(lru.alloc(a, 768 * 1024, 0) == nullptr, "duplicate hit skips re-alloc");
        // Saving C without protected request must evict LRU (B), keeping A.
        check(lru.alloc(c, 768 * 1024, 0) != nullptr, "LRU alloc C");
        auto hit_a = find_best(lru, c, a.tokens);
        auto hit_b = find_best(lru, c, b.tokens);
        check(hit_a != lru.states.end() && &*hit_a == state_a, "recently-touched A survives LRU eviction");
        check(hit_b == lru.states.end(), "least-recently-used B is evicted");

        // find_better hit refreshes recency for update() eviction as well.
        server_prompt_cache lru_update(2, 4096);
        auto *u_a = lru_update.alloc(a, 512 * 1024, 0);
        auto *u_b = lru_update.alloc(b, 512 * 1024, 0);
        check(u_a != nullptr && u_b != nullptr, "LRU update setup");
        check(find_best(lru_update, c, a.tokens) != lru_update.states.end(), "touch A via find_better");
        lru_update.limit_size = 600 * 1024;
        lru_update.update();
        check(lru_update.states.size() == 1 && &lru_update.states.front() == u_a,
              "update() evicts least-recently-used B and retains recently-hit A");
    }

    // Bug C: checkpoint-aware ranking and 2048-token prefix sharing threshold.
    {
        server_prompt_cache prefix_cache(16, 4096);
        // 160K cached conversation sharing a 20K system prefix (ratio 0.125 < 0.25,
        // but lcp = 20000 >= 2048) with a prefix anchor checkpoint at 16384.
        auto long_cached = long_prompt(1, 20000, 160000, {16384, 140000});
        auto *saved_long = prefix_cache.alloc(long_cached, 1024, 0);
        check(saved_long != nullptr, "cache 160K conversation");
        auto new_conv = long_prompt(2, 20000, 22000);
        server_prompt empty_slot;
        int lcp = 0;
        float f_keep_best = -1.0f;
        auto found = prefix_cache.find_better(empty_slot, new_conv.tokens, {}, lcp, f_keep_best);
        check(found != prefix_cache.states.end() && &*found == saved_long && lcp == 20000 &&
              f_keep_best > 0.12f && f_keep_best < 0.13f,
              "new conversation reuses 20K system prefix from 160K cached conversation");

        // Short irrelevant prefix (< 2048 and < 25%) is still ignored.
        server_prompt_cache short_prefix_cache(4, 4096);
        auto big_cached = long_prompt(1, 500, 10000);
        check(short_prefix_cache.alloc(big_cached, 1024, 0) != nullptr, "cache 10K conversation");
        auto unrelated = long_prompt(2, 500, 3000);
        check(find_best(short_prefix_cache, empty_slot, unrelated.tokens) == short_prefix_cache.states.end(),
              "short shared prefix below both 2048 tokens and 25% is skipped");

        // Checkpoint-aware ranking: candidate with higher raw LCP (25K) but no
        // checkpoint <= 25K (effective reuse = 0) must lose to candidate with
        // lower raw LCP (20K) and a checkpoint at 18K (effective reuse = 18K).
        server_prompt_cache ckpt_cache(16, 4096);
        auto high_lcp_no_ckpt = long_prompt(1, 25000, 40000, {30000, 38000});
        auto lower_lcp_with_ckpt = long_prompt(2, 20000, 40000, {18000, 35000});
        auto *saved_no_ckpt = ckpt_cache.alloc(high_lcp_no_ckpt, 1024, 0);
        auto *saved_with_ckpt = ckpt_cache.alloc(lower_lcp_with_ckpt, 1024, 0);
        check(saved_no_ckpt != nullptr && saved_with_ckpt != nullptr, "cache checkpoint candidates");
        auto target = long_prompt(3, 25000, 26000);
        // Make target share 20000 with lower_lcp_with_ckpt and 25000 with high_lcp_no_ckpt
        // (both share tokens [0, 20000), and high_lcp_no_ckpt + target also share [20000, 25000)).
        auto best_ckpt = ckpt_cache.find_better(empty_slot, target.tokens, {}, lcp, f_keep_best);
        check(best_ckpt != ckpt_cache.states.end() && &*best_ckpt == saved_with_ckpt &&
              f_keep_best > 0.49f && f_keep_best < 0.51f,
              "checkpoint-aware find_better prefers 18K reusable checkpoint over 0-reuse 25K raw LCP");
        // Even if the resident slot has raw LCP 25K with no usable checkpoint,
        // find_better must still prefer the cached 18K checkpoint candidate.
        auto beat_resident = ckpt_cache.find_better(high_lcp_no_ckpt, target.tokens, {}, lcp, f_keep_best);
        check(beat_resident != ckpt_cache.states.end() && &*beat_resident == saved_with_ckpt &&
              f_keep_best > 0.49f && f_keep_best < 0.51f,
              "cached checkpoint candidate beats unrewindable resident slot");
    }

    // Qwen3.8 sampling overrides, non-thinking presence_penalty default, and
    // standard OpenAI/llama.cpp request field forwarding.
    {
        const auto qwen_defaults = ezlocalai::llm_model_request_settings(
            R"({"messages":[{"role":"user","content":"hi"}]})", "unsloth/Qwen3.8-27B-GGUF");
        check(qwen_defaults.find(R"("temperature":0.6)") != std::string::npos &&
              qwen_defaults.find(R"("top_p":0.95)") != std::string::npos &&
              qwen_defaults.find(R"("top_k":20)") != std::string::npos &&
              qwen_defaults.find(R"("min_p":0.0)") != std::string::npos &&
              qwen_defaults.find(R"("presence_penalty":0.0)") != std::string::npos &&
              qwen_defaults.find(R"("enable_thinking":true)") != std::string::npos &&
              qwen_defaults.find(R"("reasoning_effort":"medium")") != std::string::npos,
              "Qwen3.8 thinking defaults");

        const auto qwen_override = ezlocalai::llm_model_request_settings(
            R"({"messages":[{"role":"user","content":"hi"}],"temperature":0.2,"top_p":0.85,"top_k":40,"min_p":0.05,"presence_penalty":0.1,"repeat_penalty":1.05,"reasoning_effort":"low"})",
            "unsloth/Qwen3.8-27B-GGUF");
        check(qwen_override.find(R"("temperature":0.2)") != std::string::npos &&
              qwen_override.find(R"("top_p":0.85)") != std::string::npos &&
              qwen_override.find(R"("top_k":40)") != std::string::npos &&
              qwen_override.find(R"("min_p":0.05)") != std::string::npos &&
              qwen_override.find(R"("presence_penalty":0.1)") != std::string::npos &&
              qwen_override.find(R"("repeat_penalty":1.05)") != std::string::npos &&
              qwen_override.find(R"("reasoning_effort":"low")") != std::string::npos,
              "Qwen3.8 preserves explicit caller sampling and reasoning overrides");

        const auto qwen_no_think = ezlocalai::llm_model_request_settings(
            R"({"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false}})",
            "unsloth/Qwen3.8-27B-GGUF");
        check(qwen_no_think.find(R"("presence_penalty":0.0)") != std::string::npos &&
              qwen_no_think.find(R"("enable_thinking":false)") != std::string::npos,
              "Qwen3.8 non-thinking defaults presence_penalty to 0.0 instead of 1.5");

        const auto forwarded = ezlocalai::llm_engine_request(
            R"({"messages":[{"role":"user","content":"code"}],"stop":["END"],"response_format":{"type":"json_object"},"seed":42,"stream_options":{"include_usage":true}})",
            true, "1024", "");
        check(forwarded.find(R"("stop":["END"])") != std::string::npos &&
              forwarded.find(R"("response_format":{"type":"json_object"})") != std::string::npos &&
              forwarded.find(R"("seed":42)") != std::string::npos &&
              forwarded.find(R"("stream_options":{"include_usage":true})") != std::string::npos,
              "llm_engine_request forwards stop, response_format, seed and stream_options");
    }

    const std::string base = R"({"messages":[{"role":"user","content":"unchanged"}],"temperature":0,)";
    const auto keyed = ezlocalai::llm_engine_request(base + R"("prompt_cache_key":"workconductor:agent:conversation"})", true, "16", "");
    check(keyed.find(R"("prompt_cache_key":"workconductor:agent:conversation")") != std::string::npos,
          "conversation key reaches the engine");
    check(keyed.find(R"("content":"unchanged")") != std::string::npos, "cache hint does not rewrite messages");
    for (const auto value : {"null", "false", "7", "[]", "{}", "\"\""}) {
        const auto unkeyed = ezlocalai::llm_engine_request(base + "\"prompt_cache_key\":" + value + '}', true, "16", "");
        check(unkeyed.find("prompt_cache_key") == std::string::npos, "invalid/empty cache hints retain legacy behavior");
    }
}
static int port() {
    const int fd = socket(AF_INET, SOCK_STREAM, 0); check(fd >= 0, "listener");
    sockaddr_in address{}; address.sin_family = AF_INET; address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    check(bind(fd, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == 0, "bind");
    socklen_t size = sizeof(address); getsockname(fd, reinterpret_cast<sockaddr *>(&address), &size); close(fd);
    return ntohs(address.sin_port);
}
static void engine(const std::string &binary, const std::string &model) {
    std::ifstream input(model, std::ios::binary);
    const std::string bytes{std::istreambuf_iterator<char>(input), {}};
    unsigned char digest[32]; SHA256(reinterpret_cast<const unsigned char *>(bytes.data()), bytes.size(), digest);
    std::ostringstream hash; for (auto byte : digest) hash << std::hex << std::setw(2) << std::setfill('0') << unsigned(byte);
    check(hash.str() == "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d", "pinned CPU model checksum");
    const auto number = std::to_string(port());
    const auto logfile = "/tmp/ezlocalai-cache-test-" + std::to_string(getpid()) + ".log";
    const pid_t pid = fork(); check(pid >= 0, "fork");
    if (!pid) {
        setsid(); const int fd = open(logfile.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        dup2(fd, STDOUT_FILENO); dup2(fd, STDERR_FILENO); close(fd);
        execl(binary.c_str(), binary.c_str(), "-m", model.c_str(), "-ngl", "0", "-c", "2048", "-np", "1",
              "-b", "512", "-ub", "128", "--cache-ram", "32", "--threads", "2", "--host", "127.0.0.1",
              "--port", number.c_str(), static_cast<char *>(nullptr)); _exit(127);
    }
    struct Child {
        pid_t pid;
        ~Child() {
            kill(-pid, SIGTERM); int status;
            for (int i = 0; i < 100; ++i) {
                if (waitpid(pid, &status, WNOHANG) == pid) return;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            kill(-pid, SIGKILL); waitpid(pid, &status, 0);
        }
    } child{pid};
    const auto base = "http://127.0.0.1:" + number;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    bool ready = false;
    while (std::chrono::steady_clock::now() < deadline) {
        if (ezlocalai::run_process({"curl", "-sf", "--max-time", "1", base + "/health"}, true).status == 0) { ready = true; break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    check(ready, "CPU cache engine health; inspect /tmp/ezlocalai-cache-test-*.log");
    std::string shared = "Reference section: ";
    for (int i = 0; i < 30; ++i) shared += "The forest is green and the river runs beside the village. ";
    std::map<std::string, std::string> answers;
    int turn = 0;
    for (const std::string name : {"A", "B", "A", "B", "A"}) {
        auto text = shared + "\nConversation " + name + ": ";
        for (int i = 0; i < 16; ++i) text += name == "A" ? "cobalt books are on the shelf. " : "violet cups are beside the door. ";
        text += "\nReply briefly.";
        auto messages = json::array();
        messages.push_back(json{{"role", "system"}, {"content", "You read stories."}});
        messages.push_back(json{{"role", "user"}, {"content", text}});
        const json body{{"messages", messages},
            {"prompt_cache_key", "conversation-" + name}, {"max_tokens", 1}, {"temperature", 0},
            {"seed", 42}, {"cache_prompt", true}};
        const auto result = ezlocalai::run_process({"curl", "-sf", "--max-time", "30", base + "/v1/chat/completions",
            "-H", "Content-Type: application/json", "--data-binary", body.dump()}, true);
        check(result.status == 0, "CPU cache engine inference"); const auto response = json::parse(result.output);
        const auto answer = response.at("choices").at(0).at("message").at("content").get<std::string>();
        if (turn < 2) answers[name] = answer;
        else {
            check(response.at("timings").at("prompt_n").get<int>() <= 4, "returning conversation must restore its full cached tail");
            check(answer == answers[name], "restored conversation produces its original greedy answer");
        }
        std::cout << "conversation " << name << ": " << response.at("timings").dump() << '\n'; ++turn;
    }
    std::filesystem::remove(logfile);
}
int main(int argc, char **argv) {
    try {
        policy();
        if (argc == 4 && std::string(argv[1]) == "--engine") engine(argv[2], argv[3]);
        else check(argc == 1, "usage: test_conversation_cache [--engine LLAMA_SERVER PINNED_MODEL]");
        std::cout << "Conversation cache metadata, prefix selection and bounded eviction passed\n"; return 0;
    } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
