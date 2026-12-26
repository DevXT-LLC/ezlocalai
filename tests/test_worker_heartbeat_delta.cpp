// DeepOpt r5 E4: contract-scoped heartbeat delta selection.
// The resource_manager_reference oracle fixtures and every other recorded
// fixture remain untouched by this change; these are new pure-function cases.
#include "ezlocalai/worker_heartbeat_delta.hpp"

#include <cstdio>
#include <map>
#include <string>

using ezlocalai::worker_state_delta_values;

namespace {
int failures = 0;
void check(bool condition, const char *name) {
    std::printf("%s %s\n", condition ? "PASS" : "FAIL", name);
    if (!condition) ++failures;
}
}

int main() {
    {
        const std::map<std::string,std::string> previous{{"queue_depth","\"1\""},{"gpus","\"stable\""}};
        const std::map<std::string,std::string> current{{"queue_depth","\"2\""},{"gpus","\"stable\""},{"worker_id","\"abc\""}};
        const auto delta = worker_state_delta_values(previous, current);
        check(delta.count("queue_depth") == 1 && delta.at("queue_depth") == "\"2\"", "changed_field_shipped");
        check(delta.count("gpus") == 0, "unchanged_field_omitted");
        check(delta.count("worker_id") == 1, "new_field_shipped");
        check(delta.size() == 2, "delta_size_exact");
    }
    {
        const std::map<std::string,std::string> previous{{"queue_depth","\"1\""}};
        const auto delta = worker_state_delta_values(previous, previous);
        check(delta.empty(), "identical_state_empty_delta");
    }
    {
        const std::map<std::string,std::string> current{{"queue_depth","\"1\""}};
        const auto delta = worker_state_delta_values({}, current);
        check(delta.size() == 1, "cold_baseline_ships_all");
    }
    {
        // Regression guard: delta values must stay opaque JSON fragments —
        // the selection never rewrites or drops the serialized bytes.
        const std::map<std::string,std::string> previous{{"extra","{\"llm_model_residency\":\"resident\",\"a\":1}"}};
        auto current = previous;
        current["extra"] = "{\"llm_model_residency\":\"none\",\"a\":2}";
        const auto delta = worker_state_delta_values(previous, current);
        const std::string expected = "{\"llm_model_residency\":\"none\",\"a\":2}";
        check(delta.at("extra") == expected, "json_fragment_verbatim");
    }
    if (failures) { std::printf("%d failure(s)\n", failures); return 1; }
    std::printf("ALL PASS\n");
    return 0;
}
