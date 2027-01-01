cmake_minimum_required(VERSION 3.19)
foreach(required SOURCE_DIR HELPER PATCH_DIR TEST_ROOT)
    if(NOT DEFINED ${required} OR NOT EXISTS "${${required}}")
        message(FATAL_ERROR "Missing patch-test input ${required}")
    endif()
endforeach()
string(RANDOM LENGTH 16 ALPHABET 0123456789abcdef nonce)
set(root "${TEST_ROOT}/managed-patch-test-${nonce}")
set(copy "${root}/source")
set(out "${root}/metadata")
set(pin f1abd29bce8675f9c57a8d970e8a520b37f87b2a)
set(v120 7b923e60af99239b876f33c192b736623ab573cf)
set(v111 1579b02545274244eb159d204218d8dfab37baf0)
set(qwen4_snapshot 59b716523f1ba73be12a9f0f51eb4c072b7fa523)
set(v110 171527522610996f5f0acf12334e185156ca8f44)
set(v100 b1b770d90d94cad9e9ea5b993bdbc383a522fb28)
set(stack llama-conversation-cache-v130 llama-cache-restore-atomic-v130 llama-cache-storage-v130
    llama-mtp-resume-v130 llama-checkpoint-coverage-v130 llama-checkpoint-entry-window-v130
    llama-cache-retention-v130 llama-cuda-q4-kv-fusion-v130 llama-prefix-anchor-v130)
get_filename_component(native_root "${PATCH_DIR}/.." ABSOLUTE)
foreach(platform cpu cuda rocm jetson)
    file(READ "${native_root}/${platform}.Dockerfile" dockerfile)
    string(FIND "${dockerfile}" "ARG EZLOCALAI_LLAMA_CPP_REF=${pin}" pin_at)
    if(pin_at LESS 0)
        message(FATAL_ERROR "${platform} Docker engine pin is inconsistent")
    endif()
    foreach(patch IN LISTS stack)
        string(FIND "${dockerfile}" "patches/${patch}.patch" patch_at)
        if(patch_at LESS 0)
            message(FATAL_ERROR "${platform} Docker build does not copy ${patch}")
        endif()
    endforeach()
endforeach()
foreach(profile "" -cuda -gb10 -rocm -rpi)
    file(READ "${native_root}/docker-compose${profile}.yml" compose)
    string(FIND "${compose}" "\${EZLOCALAI_LLAMA_CPP_REF:-${pin}}" pin_at)
    if(pin_at LESS 0)
        message(FATAL_ERROR "Compose${profile} engine pin is inconsistent")
    endif()
endforeach()
set(first "${PATCH_DIR}/llama-conversation-cache-v130.patch")
file(MAKE_DIRECTORY "${root}" "${out}")
execute_process(COMMAND git clone --shared --no-checkout --quiet "${SOURCE_DIR}" "${copy}"
    COMMAND_ERROR_IS_FATAL ANY)
# Shallow release checkouts do not propagate unreferenced old-pin objects when
# cloned; fetch them explicitly from the local source, never from the network.
execute_process(COMMAND git -C "${copy}" fetch --quiet --update-shallow "${SOURCE_DIR}"
    "${pin}" "${v120}" "${v111}" "${qwen4_snapshot}" "${v110}" "${v100}"
    620d2225cc436ab0b001e3200e590e3b286ef9ab
    8642541b255bfb5dc39cd351a178be09013a55d6
    cd959bae99ff4bed22bef2604f45241c09bbb8c8 COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND git -C "${copy}" checkout --quiet --detach "${pin}"
    COMMAND_ERROR_IS_FATAL ANY)

function(run_helper)
    execute_process(COMMAND "${CMAKE_COMMAND}" "-DSOURCE_DIR=${copy}" "-DBUILD_DIR=${out}"
        "-DPATCH_FILE=${first}" ${ARGN} -P "${HELPER}"
        OUTPUT_VARIABLE output ERROR_VARIABLE error RESULT_VARIABLE status)
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "Managed patch helper failed: ${output}\n${error}")
    endif()
endfunction()
function(check_clean)
    execute_process(COMMAND git -C "${copy}" status --porcelain
        OUTPUT_VARIABLE dirty OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    if(NOT dirty STREQUAL "")
        message(FATAL_ERROR "Patch removal did not restore a pristine tree: ${dirty}")
    endif()
endfunction()
function(check_metadata)
    set(path "${out}/ezlocalai-llama-cpp-patches.txt")
    if(NOT EXISTS "${path}")
        message(FATAL_ERROR "Managed patch metadata missing")
    endif()
    file(STRINGS "${path}" rows)
    list(LENGTH rows count)
    if(NOT count EQUAL 9)
        message(FATAL_ERROR "The managed stack did not record all engine fixes")
    endif()
    set(seen "")
    foreach(row IN LISTS rows)
        if(NOT row MATCHES "^patch\\.([^=]+)=([0-9a-f]+)$")
            message(FATAL_ERROR "Invalid patch metadata row")
        endif()
        set(name "${CMAKE_MATCH_1}")
        set(recorded "${CMAKE_MATCH_2}")
        if(name IN_LIST seen OR NOT name IN_LIST stack)
            message(FATAL_ERROR "Unknown/duplicate patch metadata: ${name}")
        endif()
        list(APPEND seen "${name}")
        file(SHA256 "${PATCH_DIR}/${name}.patch" actual)
        if(NOT actual STREQUAL recorded)
            message(FATAL_ERROR "Incorrect patch fingerprint: ${name}")
        endif()
    endforeach()
endfunction()

# Pristine installation, then the overlapping stack must be idempotent without
# updating source mtimes and recompiling the engine on every configure.
run_helper()
check_metadata()
file(SHA256 "${copy}/tools/server/server-slot-sched.cpp" first_hash)
file(TIMESTAMP "${copy}/tools/server/server-slot-sched.cpp" first_time "%s" UTC)
file(READ "${out}/ezlocalai-llama-cpp-patches.txt" first_metadata)
execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep 1.1 COMMAND_ERROR_IS_FATAL ANY)
run_helper()
file(SHA256 "${copy}/tools/server/server-slot-sched.cpp" second_hash)
file(TIMESTAMP "${copy}/tools/server/server-slot-sched.cpp" second_time "%s" UTC)
file(READ "${out}/ezlocalai-llama-cpp-patches.txt" second_metadata)
if(NOT first_hash STREQUAL second_hash OR NOT first_time STREQUAL second_time OR
        NOT first_metadata STREQUAL second_metadata)
    message(FATAL_ERROR "Reapplying the stack modified source or metadata")
endif()
run_helper(-DREMOVE_MANAGED_PATCH=ON)
check_clean()
if(EXISTS "${out}/ezlocalai-llama-cpp-patches.txt")
    message(FATAL_ERROR "Removed patches left stale metadata")
endif()

# Complete and remove partial installs, including overlapping patches.
run_helper(-DREMOVE_MANAGED_PATCH=ON)
check_clean()
foreach(count 1 5 6 8)
    list(SUBLIST stack 0 ${count} prefix)
    foreach(action complete remove)
        foreach(name IN LISTS prefix)
            execute_process(COMMAND git -C "${copy}" apply "${PATCH_DIR}/${name}.patch"
                COMMAND_ERROR_IS_FATAL ANY)
        endforeach()
        if(action STREQUAL "complete")
            run_helper()
            check_metadata()
        endif()
        run_helper(-DREMOVE_MANAGED_PATCH=ON)
        check_clean()
        if(EXISTS "${out}/ezlocalai-llama-cpp-patches.txt")
            message(FATAL_ERROR "Removing a patch prefix left stale metadata")
        endif()
    endforeach()
endforeach()

# Previous pins must be removable before the updater checks out the current release.
set(qwen4_pins "${qwen4_snapshot}" "${v111}" "${v120}")
foreach(old_pin 620d2225cc436ab0b001e3200e590e3b286ef9ab
                8642541b255bfb5dc39cd351a178be09013a55d6
                cd959bae99ff4bed22bef2604f45241c09bbb8c8 "${v100}" "${v110}" ${qwen4_pins})
    execute_process(COMMAND git -C "${copy}" checkout --quiet --detach
        ${old_pin} COMMAND_ERROR_IS_FATAL ANY)
    foreach(name llama-conversation-cache llama-cache-restore-atomic llama-cache-storage
            llama-mtp-resume llama-checkpoint-coverage llama-checkpoint-entry-window
            llama-cache-retention llama-cuda-q4-kv-fusion)
        if(old_pin STREQUAL v120 AND name MATCHES "^llama-(cache-retention|cuda-q4-kv-fusion)$")
            string(APPEND name "-v120")
        elseif(old_pin IN_LIST qwen4_pins AND name MATCHES "^llama-(checkpoint-coverage|cache-retention|cuda-q4-kv-fusion)$")
            string(APPEND name "-qwen4")
        elseif((old_pin IN_LIST qwen4_pins OR old_pin STREQUAL v110) AND NOT name STREQUAL "llama-checkpoint-entry-window")
            string(APPEND name "-v110")
        elseif(old_pin STREQUAL v100 AND
                name MATCHES "^llama-(conversation-cache|cache-storage|mtp-resume|cache-retention|cuda-q4-kv-fusion)$")
            string(APPEND name "-v100")
        elseif(old_pin STREQUAL "cd959bae99ff4bed22bef2604f45241c09bbb8c8" AND
                name MATCHES "^llama-(mtp-resume|cuda-q4-kv-fusion)$")
            string(APPEND name "-v090")
        endif()
        execute_process(COMMAND git -C "${copy}" apply "${PATCH_DIR}/${name}.patch"
            COMMAND_ERROR_IS_FATAL ANY)
    endforeach()
    if(NOT old_pin STREQUAL "620d2225cc436ab0b001e3200e590e3b286ef9ab")
        set(anchor llama-prefix-anchor)
        if(old_pin IN_LIST qwen4_pins OR old_pin STREQUAL v110)
            string(APPEND anchor "-v110")
        elseif(old_pin STREQUAL v100)
            string(APPEND anchor "-v100")
        endif()
        execute_process(COMMAND git -C "${copy}" apply "${PATCH_DIR}/${anchor}.patch"
            COMMAND_ERROR_IS_FATAL ANY)
    endif()
    run_helper(-DREMOVE_MANAGED_PATCH=ON)
    check_clean()
    if(EXISTS "${out}/ezlocalai-llama-cpp-patches.txt")
        message(FATAL_ERROR "Previous-pin removal left stale metadata")
    endif()
    run_helper()
    check_clean()
    execute_process(COMMAND git -C "${copy}" checkout --quiet --detach "${pin}"
        COMMAND_ERROR_IS_FATAL ANY)
    run_helper()
    check_metadata()
    run_helper(-DREMOVE_MANAGED_PATCH=ON)
    check_clean()

endforeach()

# Missing and malformed inputs must fail explicitly, not ship a partial worker.
execute_process(COMMAND "${CMAKE_COMMAND}" "-DSOURCE_DIR=${copy}" "-DBUILD_DIR=${out}"
    "-DPATCH_FILES=${root}/missing.patch" -P "${HELPER}"
    RESULT_VARIABLE missing OUTPUT_QUIET ERROR_QUIET)
if(missing EQUAL 0)
    message(FATAL_ERROR "A missing managed patch was silently accepted")
endif()
file(WRITE "${root}/invalid.patch" "not a unified patch\n")
execute_process(COMMAND "${CMAKE_COMMAND}" "-DSOURCE_DIR=${copy}" "-DBUILD_DIR=${out}"
    "-DPATCH_FILES=${root}/invalid.patch" -P "${HELPER}"
    RESULT_VARIABLE invalid OUTPUT_QUIET ERROR_QUIET)
if(invalid EQUAL 0)
    message(FATAL_ERROR "An invalid managed patch was silently accepted")
endif()
check_clean()

# Custom revisions must keep their own behavior and lose stale qualification
# metadata, even when the caller supplies the ordinary managed stack.
execute_process(COMMAND git -C "${copy}" -c user.name=PatchTest
    -c user.email=patch-test@example.invalid commit --quiet --allow-empty --no-verify
    -m "custom engine revision" COMMAND_ERROR_IS_FATAL ANY)
file(WRITE "${out}/ezlocalai-llama-cpp-patches.txt" "stale\n")
run_helper()
check_clean()
if(EXISTS "${out}/ezlocalai-llama-cpp-patches.txt")
    message(FATAL_ERROR "Custom revision retained managed qualification metadata")
endif()
file(REMOVE_RECURSE "${root}")
message(STATUS "Managed engine stack: pristine/prefix, idempotence, removal, metadata and failure checks passed")
