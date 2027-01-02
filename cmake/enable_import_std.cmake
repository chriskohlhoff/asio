# ---- The include guard applies globally to the whole build ----
include_guard(GLOBAL)

if(NOT DEFINED CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 23)
endif()

if(CMAKE_CXX_STANDARD LESS 20)
    message(FATAL_ERROR "At least C++20 required but have ${CMAKE_CXX_STANDARD}")
endif()

if(CMAKE_CXX_STDLIB_MODULES_JSON)
    message(STATUS "CMAKE_CXX_STDLIB_MODULES_JSON: ${CMAKE_CXX_STDLIB_MODULES_JSON}")
endif()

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

    if(CMAKE_EXPORT_COMPILE_COMMANDS)
        set(CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
    endif()
endif()

message(STATUS "CMake is: ${CMAKE_VERSION} modules scan: ${CMAKE_CXX_SCAN_FOR_MODULES}")
