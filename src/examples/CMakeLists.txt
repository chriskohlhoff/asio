cmake_minimum_required(VERSION 4.5)

project(asio_examples DESCRIPTION "Examples for Asio" LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL)
    find_package(asio 1.40.0.24 EXACT REQUIRED)

    include(../../cmake/enable_import_std.cmake)

    enable_testing()
elseif(UNIX)
    add_subdirectory(cpp20)
endif()

add_executable(example.completion_executor cpp20/invocation/completion_executor.cpp)
target_link_libraries(example.completion_executor PRIVATE asio::asio)
target_compile_features(example.completion_executor PRIVATE cxx_std_23)
set_target_properties(example.completion_executor PROPERTIES CXX_SCAN_FOR_MODULES ON)

if(ASIO_IMPORT_STD AND CMAKE_CXX_STDLIB_MODULES_JSON)
    message(STATUS "ASIO: examples build with -D ASIO_USE_IMPORT_STD")
    target_compile_definitions(example.completion_executor PRIVATE ASIO_USE_IMPORT_STD)

    if(ASIO_ATTACH_TO_GLOBAL_MODULE)
        message(STATUS "ASIO: examples build with -D ASIO_TEST_GLOBAL_MODULE")
        target_compile_definitions(example.completion_executor PRIVATE ASIO_TEST_GLOBAL_MODULE)
    endif()
endif()

add_test(NAME example.completion_executor COMMAND example.completion_executor)
