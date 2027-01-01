#
# USAGE: CXX=clang++-23 cmake -S . -B build --fresh -D CMAKE_CXX_STANDARD=23
#            CXX=g++-16 cmake -S . -B build --fresh -D CMAKE_CXX_STANDARD=23
#
cmake_minimum_required(VERSION 4.5)

if(CMAKE_CXX_STANDARD LESS 20)
    message(FATAL_ERROR "At least C++20 required but have ${CMAKE_CXX_STANDARD}")
endif()

project(
    asio
    DESCRIPTION "Modularized asio for C++20"
    HOMEPAGE_URL "https://github.com/DanielaE/asio/tree/module"
    LANGUAGES CXX
    VERSION 1.40.0.24
)

include(cmake/enable_import_std.cmake)

file(GLOB_RECURSE _public_headers "include/asio/*.hpp" "include/asio/*.ipp")
# XXX list(FILTER _public_headers EXCLUDE REGEX [=[.*/experimental/.*]=])

set(ASIO_PUBLIC_DEFINITIONS ASIO_DISABLE_BOOST_CONTEXT_FIBER ASIO_NO_DEPRECATED ASIO_STANDALONE)

# ---- Declare module (standalone) library ----

add_library(asio STATIC)
add_library(asio::asio ALIAS asio)
set_target_properties(asio PROPERTIES CXX_SCAN_FOR_MODULES ON)

option(ASIO_ATTACH_TO_GLOBAL_MODULE "Enable 'extern \"C++\" block for ASIO module" OFF)
if(ASIO_ATTACH_TO_GLOBAL_MODULE)
    target_compile_definitions(asio PRIVATE ASIO_ATTACH_TO_GLOBAL_MODULE)
else()
    message(
        WARNING
        "ASIO: supports import fmt; only!"
        " (use -D ASIO_ATTACH_TO_GLOBAL_MODULE=ON to enable #include <asio>)"
    )
endif()

option(ASIO_IMPORT_STD "Enable 'import std;' support for ASIO module" ${PROJECT_IS_TOP_LEVEL})
if(ASIO_IMPORT_STD AND CMAKE_CXX_STDLIB_MODULES_JSON)
    target_compile_definitions(asio PRIVATE ASIO_HAS_IMPORT_STD)
else()
    message(WARNING "ASIO: import std; is disabled (use -D ASIO_IMPORT_STD=ON to enable)")
endif()

option(ASIO_ENABLE_SSL "Enable SSL support for ASIO module" ON)
if(ASIO_ENABLE_SSL)
    find_package(OpenSSL REQUIRED)
    list(APPEND ASIO_PUBLIC_DEFINITIONS ASIO_USE_SSL)
    # Add OpenSSL include directories for module compilation
    target_link_libraries(asio PUBLIC OpenSSL::SSL OpenSSL::Crypto)
    message(STATUS "ASIO: SSL support enabled with OpenSSL at ${OPENSSL_INCLUDE_DIR}")
    set(_dependencies DEPENDENCIES OpenSSL)
    set(_SSL_IMPL include/asio/ssl/impl/src.hpp)
else()
    message(WARNING "ASIO: SSL support is disabled! (use -D ASIO_ENABLE_SSL=ON to enable)")
    set(_dependencies)
    set(_SSL_IMPL)
endif()

target_sources(
    asio
    # NO! PRIVATE include/asio/impl/src.hpp ${_SSL_IMPL}
    PUBLIC
        FILE_SET modules TYPE CXX_MODULES BASE_DIRS module FILES module/asio.ixx
        FILE_SET HEADERS
            BASE_DIRS include module
            FILES ${_public_headers} include/asio.hpp module/asio-gmf.h module/asio-std_all.h
)

target_compile_features(asio PUBLIC cxx_std_23)
target_compile_definitions(
    asio
    PUBLIC #
        ${ASIO_PUBLIC_DEFINITIONS}
    PRIVATE #
        ASIO_SEPARATE_COMPILATION
    # see include/asio/detail/config.hpp
    # and module/asio-gmf.h
)

if(MSVC)
    # right, but please don't complain about #includes in the module purview
    target_compile_options(asio PRIVATE /wd5244)
    # Note from DanielaE: I do mean C++23
    target_compile_options(
        asio
        PRIVATE
            /utf-8
            /Zc:__cplusplus
            /Zc:throwingNew
            /Zc:inline
            /Zc:externConstexpr
            /Zc:templateScope
            /Zc:checkGwOdr
            /Zc:enumTypes
    )

elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(
        asio
        PRIVATE -Wno-include-angled-in-module-purview -Wall -Wextra -Wpedantic
    )
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
    target_compile_options(
        asio
        PRIVATE -Wall -Wextra -Wpedantic -Wextra-semi -Wshadow
    )

    # FIXME(CK): https://gcc.gnu.org/bugzilla/show_bug.cgi?id=129894
    # Carry over the targeted inline const edits from feature/module branch
    # for resolver_errc::try_again and the eight constants reported in
    # include/asio/detail/socket_types.hpp. Then apply the same change in
    # include/asio/ssl/verify_mode.hpp and include/asio/error.hpp
endif()

if(MINGW)
    target_link_libraries(asio PUBLIC bcrypt mswsock ws2_32)
elseif(UNIX)
    find_package(Threads REQUIRED)
    target_link_libraries(asio PUBLIC Threads::Threads)
    list(APPEND _dependencies Threads)
endif()

# ---- Declare interface (header only) library ----

add_library(asio_header INTERFACE)
add_library(asio::asio_header ALIAS asio_header)
target_sources(asio_header INTERFACE FILE_SET HEADERS BASE_DIRS include FILES ${_public_headers})
if(ASIO_ENABLE_SSL)
    target_link_libraries(asio_header INTERFACE OpenSSL::SSL OpenSSL::Crypto)
endif()

target_compile_definitions(asio_header INTERFACE ${ASIO_PUBLIC_DEFINITIONS})
target_compile_features(asio_header INTERFACE cxx_std_20)
if(MINGW)
    target_link_libraries(asio_header INTERFACE bcrypt mswsock ws2_32)
elseif(UNIX)
    target_link_libraries(asio_header INTERFACE Threads::Threads)
endif()

#
# Install the libraries and its FILE_SET's.
#
include(cmake/asio-install-library.cmake)

asio_install_library(asio TARGETS asio asio_header
    ${_dependencies}
)

enable_testing()

option(ASIO_BUILD_EXAMPLES "Build ASIO module usage example" ${PROJECT_IS_TOP_LEVEL})
if(ASIO_BUILD_EXAMPLES)
    add_subdirectory(src/examples)
endif()
