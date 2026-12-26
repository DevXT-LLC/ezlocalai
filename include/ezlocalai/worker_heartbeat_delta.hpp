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

// F1 (r5 gate review): worker_id is a router-contract field that must ship
// on EVERY heartbeat. The delta selection treats it like any other field and
// would elide it when unchanged (the router answers a beat without it with
// 400 and the worker thrashes re-registering), so the beat assembly pins it
// explicitly. Extracted from NativeServer so the pin is unit-testable.
void pin_worker_heartbeat_identity(
    std::map<std::string, std::string> *payload,
    const std::map<std::string, std::string> &state);

}

#endif
