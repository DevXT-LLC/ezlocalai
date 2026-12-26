// DeepOpt r5 E4: contract-scoped heartbeat delta selection.
// The resource_manager_reference oracle fixtures and every other recorded
// fixture remain untouched by this change; these are new pure-function cases.
#include "ezlocalai/worker_heartbeat_delta.hpp"

#include <cstdio>
#include <map>
#include <string>

using ezlocalai::pin_worker_heartbeat_elided_extra;
using ezlocalai::pin_worker_heartbeat_identity;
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
    {
        // F1 gate-review control: a delta that elides an UNCHANGED worker_id
        // (the router answers such a beat with 400 and the worker thrashes
        // re-registering) must be corrected by the identity pin. The pin is
        // the exact call worker_heartbeat_body makes after delta selection.
        const std::map<std::string,std::string> baseline{{"worker_id","\"abc\""},{"queue_depth","\"1\""}};
        const std::map<std::string,std::string> current{{"worker_id","\"abc\""},{"queue_depth","\"2\""}};
        auto delta = worker_state_delta_values(baseline, current);
        check(delta.count("worker_id") == 0, "pin_control_delta_elides_unchanged_id");
        pin_worker_heartbeat_identity(&delta, current);
        check(delta.count("worker_id") == 1 && delta.at("worker_id") == "\"abc\"", "pin_restores_worker_id");
        check(delta.size() == 2, "pin_does_not_add_other_fields");
        // Cold baseline (empty previous): delta already carries everything;
        // the pin must not duplicate or drop it.
        auto cold = worker_state_delta_values({}, current);
        pin_worker_heartbeat_identity(&cold, current);
        check(cold.at("worker_id") == "\"abc\"" && cold.size() == 2, "pin_cold_baseline_stable");
        // A state without worker_id must not be fabricated by the pin.
        auto missing = worker_state_delta_values({}, {{"queue_depth","\"1\""}});
        pin_worker_heartbeat_identity(&missing, {{"queue_depth","\"1\""}});
        check(missing.count("worker_id") == 0, "pin_absent_id_not_fabricated");
    }
    {
        // Post-r5 router contract control: apply_heartbeat_payload revokes
        // extra.http_request_encodings on any beat whose extra lacks the key,
        // so a delta that elides an UNCHANGED extra must be corrected by the
        // elided-extra pin (minimal extra carrying the CURRENT encodings;
        // the router merges extra per key so other keys survive).
        const std::map<std::string,std::string> baseline{{"worker_id","\"abc\""},{"extra","{\"http_request_encodings\":[\"gzip\"],\"loaded_llms\":[\"m\"]}"}};
        const std::map<std::string,std::string> current{{"worker_id","\"abc\""},{"extra","{\"http_request_encodings\":[\"gzip\"],\"loaded_llms\":[\"m\"]}"},{"queue_depth","\"2\""}};
        auto delta = worker_state_delta_values(baseline, current);
        check(delta.count("extra") == 0, "pin_control_delta_elides_unchanged_extra");
        // Mirror the beat assembly: identity pin first, then elided-extra pin.
        pin_worker_heartbeat_identity(&delta, current);
        const std::string fragment = "[\"gzip\"]";
        pin_worker_heartbeat_elided_extra(&delta, fragment);
        check(delta.at("extra") == "{\"http_request_encodings\":[\"gzip\"]}", "pin_restores_minimal_encodings_extra");
        check(delta.size() == 3, "pin_adds_only_extra");
        // When the delta DID send extra (it changed), the pin must not
        // overwrite the full object.
        const std::map<std::string,std::string> changed_current{{"worker_id","\"abc\""},{"extra","{\"http_request_encodings\":[],\"x\":1}"}};
        auto changed = worker_state_delta_values({}, changed_current);
        const auto before = changed.at("extra");
        pin_worker_heartbeat_elided_extra(&changed, fragment);
        check(changed.at("extra") == before, "pin_preserves_sent_extra");
        // A cold baseline already carries extra; pin must not duplicate it.
        auto cold = worker_state_delta_values({}, current);
        const auto cold_extra = cold.at("extra");
        pin_worker_heartbeat_elided_extra(&cold, fragment);
        check(cold.at("extra") == cold_extra && cold.count("extra") == 1, "pin_cold_baseline_extra_stable");
        // No encodings member / empty fragment: nothing fabricated.
        auto missing = worker_state_delta_values({}, {{"queue_depth","\"1\""}});
        pin_worker_heartbeat_elided_extra(&missing, "");
        check(missing.count("extra") == 0, "pin_empty_fragment_noop");
    }
    if (failures) { std::printf("%d failure(s)\n", failures); return 1; }
    std::printf("ALL PASS\n");
    return 0;
}
