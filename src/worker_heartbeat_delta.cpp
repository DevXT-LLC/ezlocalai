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

}
