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

}
