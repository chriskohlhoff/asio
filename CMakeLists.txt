#
# USAGE: CXX=clang++-23 cmake -S . -B build --fresh -D CMAKE_CXX_STANDARD=23
# TODO(CK):  CXX=g++-16 cmake -S . -B build --fresh -D CMAKE_CXX_STANDARD=23
#
cmake_minimum_required(VERSION 4.5)

if(CMAKE_CXX_STANDARD LESS 20)
    message(
        FATAL_ERROR
        "At least C++20 required but have ${CMAKE_CXX_STANDARD}"
    )
endif()

project(
    asio
    DESCRIPTION "Modularized Asio for C++20"
    HOMEPAGE_URL "https://github.com/DanielaE/asio/tree/module"
    LANGUAGES CXX
    VERSION 1.38.0.62
)

set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(asio STATIC)
add_library(asio::asio ALIAS asio)

option(ASIO_IMPORT_STD "Enable 'import std;' support for ASIO module" OFF)
option(
    ASIO_ATTACH_TO_GLOBAL_MODULE
    "Enable 'extern \"C++\" block for ASIO module"
    OFF
)
if(ASIO_IMPORT_STD AND CMAKE_CXX_STDLIB_MODULES_JSON)
    target_compile_definitions(asio PRIVATE ASIO_HAS_IMPORT_STD)
    if(ASIO_ATTACH_TO_GLOBAL_MODULE)
        target_compile_definitions(asio PRIVATE ASIO_ATTACH_TO_GLOBAL_MODULE)
    endif()
endif()

option(ASIO_ENABLE_SSL "Enable SSL support for ASIO module" ON)
if(ASIO_ENABLE_SSL)
    find_package(OpenSSL REQUIRED)
    target_compile_definitions(asio PUBLIC ASIO_USE_SSL)
    # Add OpenSSL include directories for module compilation
    target_link_libraries(asio PUBLIC OpenSSL::SSL OpenSSL::Crypto)
    message(
        STATUS
        "ASIO: SSL support enabled with OpenSSL at ${OPENSSL_INCLUDE_DIR}"
    )
    set(_dependencies DEPENDENCIES OpenSSL)
    set(_SSL_IMPL include/asio/ssl/impl/src.hpp)
else()
    message(
        WARNING
        "ASIO: SSL support disabled (use -D ASIO_ENABLE_SSL=ON to enable)"
    )
    set(_dependencies)
    set(_SSL_IMPL)
endif()

target_sources(
    asio
    PRIVATE include/asio/impl/src.hpp ${_SSL_IMPL}
    PUBLIC
        FILE_SET modules TYPE CXX_MODULES BASE_DIRS module FILES module/asio.ixx
)

target_compile_features(asio PUBLIC cxx_std_23)
# TODO(CK): use FILE_SET HEADERS!
target_include_directories(asio PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(
    asio
    PUBLIC #
        ASIO_DISABLE_BOOST_CONTEXT_FIBER
    # see include/asio/detail/config.hpp
    # and module/asio-gmf.h
)

if(MSVC)
    # right, but please don't complain about #includes in the module purview
    target_compile_options(asio PRIVATE /wd5244)
    # DanielaE do mean C++23
    target_compile_options(
        asio
        PUBLIC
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
    # TODO(CK): Why do DanielaE mean C++20?
    target_compile_options(
        asio
        PUBLIC
            -fsized-deallocation
            -faligned-allocation
            -Wno-include-angled-in-module-purview
            -Wall
            -Wextra
            -Wpedantic
    )
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
    # NOTE: To prevent compile errors with `friend void* (detail_posix_thread_function)`
    # see include/asio/detail/posix_thread.hpp

    target_compile_definitions(asio PRIVATE ASIO_ATTACH_TO_GLOBAL_MODULE)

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

# TODO(CK): install ... and test
