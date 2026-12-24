# Real queue submission with an injected unknown completion in a child.
string(RANDOM LENGTH 12 suffix)
set(out "${CMAKE_CURRENT_BINARY_DIR}/unconfirmed-${suffix}")
execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env "LUMEN_COMPARE_DIR=${out}"
        "${BINARY}" --probe-unconfirmed-drain
    RESULT_VARIABLE code OUTPUT_VARIABLE output ERROR_VARIABLE errors TIMEOUT 40)
if(NOT "${code}" STREQUAL "7" OR NOT "${output}${errors}" MATCHES
   "injected unknown completion after submit" OR "${output}${errors}" MATCHES "VUID-|VK_ERROR_"
   OR EXISTS "${out}/frame-0/capture.json")
    message(FATAL_ERROR "Capture must stop with staging still pending. rc=${code} ${output} ${errors}")
endif()
