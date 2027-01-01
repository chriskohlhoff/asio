set(target_prefix asio_cpp20_)

set(noinst_PROGRAMS
    # FIXME(CK) deprecated interfaces used?
    # operations/composed_1.cpp
    # operations/composed_2.cpp
    # operations/composed_3.cpp
    # operations/composed_4.cpp
    # operations/composed_5.cpp
    # operations/composed_6.cpp
    # operations/composed_7.cpp
    # operations/composed_8.cpp
    # XXX operations/c_callback_wrapper.cpp
    # operations/callback_wrapper.cpp
    channels/mutual_exclusion_1.cpp
    channels/mutual_exclusion_2.cpp
    channels/throttling_proxy.cpp
    coroutines/chat_server.cpp
    coroutines/echo_server_with_as_single_default.cpp
    coroutines/echo_server_with_as_tuple_default.cpp
    coroutines/echo_server_with_default.cpp
    coroutines/echo_server_with_deferred_default.cpp
    coroutines/echo_server_with_deferred.cpp
    coroutines/echo_server.cpp
    coroutines/refactored_echo_server.cpp
    coroutines/timeout_cancel_after.cpp
    coroutines/timeout_watchdog.cpp
    eager/pipeline.cpp
    invocation/completion_executor.cpp
    services/sort_server.cpp
    tutorial/daytime10/client.cpp
    tutorial/daytime8/server.cpp
    tutorial/daytime9/client.cpp
    tutorial/timer7/timer.cpp
    tutorial/timer8/timer.cpp
)

# TODO(CK):
# add_executable(${target_prefix}_type_erasure
#     type_erasure/main.cpp
#     type_erasure/stdin_line_reader.cpp
#     type_erasure/sleep.cpp
# )
# target_link_libraries(${target_prefix}_type_erasure asio::asio)

foreach(source ${noinst_PROGRAMS})
    string(REGEX REPLACE "\.cpp$" "" program ${source})
    string(REPLACE "/" "_" target ${target_prefix}${program})

    add_executable(${target} ${program}.cpp)
    target_link_libraries(${target} asio::asio_header)
    set_target_properties(${target} PROPERTIES CXX_SCAN_FOR_MODULES OFF)
    if(NOT ${source} MATCHES "(server|timeout|mutual|proxy|daytime)")
        add_test(NAME ${target} COMMAND ${target})
    endif()
endforeach()
