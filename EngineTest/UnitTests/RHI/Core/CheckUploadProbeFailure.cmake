# This child only injects a status into the CPU-side diagnostic collector.
execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env "PRIMAL_VK_UPLOAD_AUDIT=failed_wait_control"
        "PRIMAL_VK_HANG_DIAG=0" "${BINARY}" --probe-failed-wait
    RESULT_VARIABLE code OUTPUT_VARIABLE output ERROR_VARIABLE errors TIMEOUT 20)
if(NOT "${code}" STREQUAL "7" OR NOT "${output}${errors}" MATCHES
    "failed_wait_control aborted: audited Vulkan operation result=2")
    message(FATAL_ERROR "Upload guard did not terminate at the failed wait. rc=${code} ${output} ${errors}")
endif()
