#include "ezlocalai/worker_heartbeat_delta.hpp"

namespace ezlocalai {

std::map<std::string, std::string> worker_state_delta_values(
    const std::map<std::string, std::string> &previous,
    const std::map<std::string, std::string> &current) {
    std::map<std::string, std::string> delta;
    for (const auto &entry : current) {
        const auto prior = previous.find(entry.first);
        if (prior == previous.end() || prior->second != entry.second) {
            delta.insert(entry);
        }
    }
    return delta;
}

void pin_worker_heartbeat_identity(
    std::map<std::string, std::string> *payload,
    const std::map<std::string, std::string> &state) {
    if (!payload) return;
    const auto identity = state.find("worker_id");
    if (identity != state.end()) payload->insert_or_assign("worker_id", identity->second);
}

void pin_worker_heartbeat_elided_extra(
    std::map<std::string, std::string> *payload,
    const std::string &extra_encodings_fragment) {
    if (!payload || extra_encodings_fragment.empty()) return;
    // Never overwrite a full extra the delta actually sent: the hazard is
    // only the elided case. A non-empty fragment is the machine-generated
    // encodings array the beat assembly extracts from the current state.
    if (payload->find("extra") != payload->end()) return;
    payload->insert_or_assign("extra",
        std::string("{\"http_request_encodings\":") + extra_encodings_fragment + "}");
}

}
