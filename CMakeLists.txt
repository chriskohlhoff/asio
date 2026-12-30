#
# USAGE: CXX=clang++-23 cmake -S . -B build --fresh -D CMAKE_CXX_STANDARD=23
# TODO(CK):  CXX=g++-16 cmake -S . -B build --fresh -D CMAKE_CXX_STANDARD=23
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

set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_INSTALL_MESSAGE LAZY)
set(CMAKE_SKIP_TEST_ALL_DEPENDENCY OFF)

# ---------------------------------------------------------------------------
# Ensure binaries find the correct libstdc++ at runtime when using a
# non-system GCC (e.g. /opt/gcc-16). Without this, CTest fails because the
# dynamic linker finds the system's older libstdc++ which lacks required
# GLIBCXX symbols.
# ---------------------------------------------------------------------------
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(_suffix .so)
    if(APPLE)
        set(_suffix .dylib)
    endif()
    execute_process(
        COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libstdc++${_suffix}
        OUTPUT_VARIABLE _gcc_stdcxx_path
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(_gcc_stdcxx_path)
        cmake_path(GET _gcc_stdcxx_path PARENT_PATH _gcc_lib_dir)
        get_filename_component(_gcc_lib_dir "${_gcc_lib_dir}" REALPATH)
        list(APPEND CMAKE_BUILD_RPATH "${_gcc_lib_dir}")
        message(STATUS "GCC libstdc++ rpath: ${_gcc_lib_dir}")
    endif()
endif()

message(STATUS "CMake is: ${CMAKE_VERSION} modules scan: ${CMAKE_CXX_SCAN_FOR_MODULES}")

file(GLOB_RECURSE _public_headers "include/asio/*.hpp" "include/asio/*.ipp")

add_library(asio STATIC)
add_library(asio::asio ALIAS asio)

option(ASIO_ATTACH_TO_GLOBAL_MODULE "Enable 'extern \"C++\" block for ASIO module" OFF)
if(ASIO_ATTACH_TO_GLOBAL_MODULE)
    target_compile_definitions(asio PRIVATE ASIO_ATTACH_TO_GLOBAL_MODULE)
endif()

option(ASIO_IMPORT_STD "Enable 'import std;' support for ASIO module" OFF)
if(ASIO_IMPORT_STD AND CMAKE_CXX_STDLIB_MODULES_JSON)
    target_compile_definitions(asio PRIVATE ASIO_HAS_IMPORT_STD)
else()
    message(WARNING "ASIO: import std; is disabled (use -D ASIO_IMPORT_STD=ON to enable)")
endif()

option(ASIO_ENABLE_SSL "Enable SSL support for ASIO module" ON)
if(ASIO_ENABLE_SSL)
    find_package(OpenSSL REQUIRED)
    target_compile_definitions(asio PUBLIC ASIO_USE_SSL)
    # Add OpenSSL include directories for module compilation
    target_link_libraries(asio PUBLIC OpenSSL::SSL OpenSSL::Crypto)
    message(STATUS "ASIO: SSL support enabled with OpenSSL at ${OPENSSL_INCLUDE_DIR}")
    set(_dependencies DEPENDENCIES OpenSSL)
    set(_SSL_IMPL include/asio/ssl/impl/src.hpp)
else()
    message(WARNING "ASIO: SSL support disabled (use -D ASIO_ENABLE_SSL=ON to enable)")
    set(_dependencies)
    set(_SSL_IMPL)
endif()

target_sources(
    asio
    PRIVATE include/asio/impl/src.hpp ${_SSL_IMPL}
    PUBLIC
        FILE_SET modules TYPE CXX_MODULES BASE_DIRS module FILES module/asio.ixx
        FILE_SET HEADERS
            BASE_DIRS include module
            FILES ${_public_headers} include/asio.hpp module/asio-gmf.h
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
    # TODO(CK): Why do DanielaE mean C++20?
    target_compile_options(
        asio
        PRIVATE
            -fsized-deallocation
            -faligned-allocation
            -Wno-include-angled-in-module-purview
            -Wall
            -Wextra
            -Wpedantic
    )
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
    target_compile_options(
        asio
        PRIVATE -Wall -Wextra -Wpedantic -Wextra-semi -Wshadow
    )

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

#
# Install the libraries and its FILE_SET's.
#
include(cmake/asio-install-library.cmake)

asio_install_library(asio TARGETS asio # asio_header
    ${_dependencies}
)

enable_testing()

option(ASIO_BUILD_EXAMPLES "Build ASIO module usage example" ${PROJECT_IS_TOP_LEVEL})
if(ASIO_BUILD_EXAMPLES)
    add_subdirectory(src/examples)
endif()
