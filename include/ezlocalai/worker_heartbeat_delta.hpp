#ifndef EZLOCALAI_WORKER_HEARTBEAT_DELTA_HPP
#define EZLOCALAI_WORKER_HEARTBEAT_DELTA_HPP

#include <map>
#include <string>

namespace ezlocalai {

// Contract-scoped heartbeat payload selection (XT-E4, DeepOpt r5).
// The router's registry.heartbeat fills absent fields from the values stored
// at registration, so a heartbeat may carry only what changed. Returns the
// fields of `current` whose value differs from `previous`, plus fields absent
// from `previous`; field values are already-serialized JSON fragments and
// stay opaque here.
std::map<std::string, std::string> worker_state_delta_values(
    const std::map<std::string, std::string> &previous,
    const std::map<std::string, std::string> &current);

}

#endif
