# Standard stuff

MAKEFLAGS+= --no-builtin-rules          # Disable the built-in implicit rules.
MAKEFLAGS+= --no-builtin-variables      # Disable the built-in variable settings.
MAKEFLAGS+= --warn-undefined-variables  # Warn when an undefined variable is referenced.
.SUFFIXES:                              # Disable all suffix rules.
########################################################################################

# TODO: export CMAKE_CXX_COMPILER_LAUNCHER=ccache
# TODO: export CMAKE_C_COMPILER_LAUNCHER=ccache
export CMAKE_BUILD_TYPE?=Release
export CMAKE_CONFIG_TYPE?=Release
export CMAKE_CONFIGURATION_TYPES="Release;Debug"
export CMAKE_EXPORT_COMPILE_COMMANDS=YES
export CMAKE_GENERATOR=Ninja

export CTEST_OUTPUT_ON_FAILURE=YES

export CMAKE_INSTALL_PREFIX:=$(CURDIR)/stagedir
export CMAKE_PREFIX_PATH:=$(CURDIR)/stagedir:${CMAKE_PREFIX_PATH}

export hostSystemName:=$(shell uname)

ifeq (${hostSystemName},Darwin)

  ### NOTE: to test clang++-23:
  ifeq (${CXX},clang++)
    STDLIB:=libc++
    PRESET:=clang
    SYSROOT:=$(shell xcrun --show-sdk-path)
    export LLVM_PREFIX:=$(shell brew --prefix llvm)
    export LLVM_DIR:=$(shell realpath ${LLVM_PREFIX})
    export PATH:=${LLVM_DIR}/bin:${PATH}
    export CMAKE_CXX_STDLIB_MODULES_JSON:=${LLVM_DIR}/lib/c++/$(STDLIB).modules.json
    export CXXFLAGS:=-stdlib=$(STDLIB) --sysroot=$(SYSROOT)
    export LDFLAGS:=-L$(LLVM_DIR)/lib/c++ # XXX -lc++abi
    # XXX export CXX:=clang++
    # XXX export GCOV:="llvm-cov gcov"
  endif

  ### NOTE: to test g++-16:
  ifeq (${CXX},g++-16)
    STDLIB:=libstdc++
    PRESET:=gcc
    export GCC_PREFIX:=$(shell brew --prefix gcc)
    export GCC_DIR:=$(shell realpath ${GCC_PREFIX})
    export CMAKE_CXX_STDLIB_MODULES_JSON:=${GCC_DIR}/lib/gcc/current/$(STDLIB).modules.json
    export CXXFLAGS:=-stdlib=$(STDLIB)
    # XXX export CXX:=g++-16
    # XXX export GCOV:="gcov"
  endif

else ifeq (${hostSystemName},Linux)
  ifeq (${CXX},clang++)
    STDLIB:=libstdc++
    PRESET:=clang
    export LLVM_DIR:=/usr/lib/llvm-23
    export PATH:=${LLVM_DIR}/bin:${PATH}
    export CXX:=clang++-23
  endif
endif

#############################################################
.PHONY: all test check install clean distclean format workflow generate examples revert
#############################################################

all: build/compile_commands.json ## All Default build target
	ninja -C build all # FIXME: all_verify_interface_header_sets

build/compile_commands.json: GNUmakefile CMakeLists.txt ## Default make all
	cmake --version
	-if [ "${hostSystemName}" = "Darwin" ]; then \
		${CXX} -print-file-name=c++/$(STDLIB).modules.json; \
	else \
		${CXX} -print-file-name=$(STDLIB).modules.json; \
	fi
	CXX=${CXX} cmake -G Ninja -S . -B build \
		-D CMAKE_CXX_STANDARD=26 -D CMAKE_CXX_EXTENSIONS=NO -D CMAKE_CXX_STANDARD_REQUIRED=YES \
		-D CMAKE_CXX_STDLIB_MODULES_JSON=${CMAKE_CXX_STDLIB_MODULES_JSON} \
		-D ASIO_IMPORT_STD=ON --fresh --log-level=VERBOSE -Wauthor
	ln -fs build/compile_commands.json .

distclean: ## Remove all build artefacts
	rm -rf build .cache stagedir compile_commands.json
	find . -name .DS_Store -delete
	find . -name '*~' -delete

#############################################################
workflow: CMakePresets.json ## Build with linux workflow release preset
	cmake --preset linux-${PRESET} \
		-D CMAKE_CXX_STANDARD=23 -D CMAKE_CXX_EXTENSIONS=NO -D CMAKE_CXX_STANDARD_REQUIRED=YES \
		-D CMAKE_CXX_STDLIB_MODULES_JSON=${CMAKE_CXX_STDLIB_MODULES_JSON} \
		-D ASIO_IMPORT_STD=OFF --fresh --log-level=VERBOSE -Wauthor
		#
	cmake --workflow --preset linux-${PRESET}-release
#############################################################

examples: install ## Build, test, and Run clang-tidy on examples using installed libraries
	cmake -S src/examples -B build/examples \
		-D CMAKE_CXX_STANDARD=26 -D CMAKE_CXX_EXTENSIONS=NO -D CMAKE_CXX_STANDARD_REQUIRED=YES \
		-D CMAKE_CXX_STDLIB_MODULES_JSON=${CMAKE_CXX_STDLIB_MODULES_JSON} \
		-D CMAKE_SKIP_TEST_ALL_DEPENDENCY=NO \
		-D ASIO_IMPORT_STD=ON
	ninja -C build/examples test
	-run-clang-tidy -p build/examples src/examples

install test: build/compile_commands.json ## install and test
	ninja -C build $(@)

check: ## Scan consumer files for unprotected standard includes
	cmake -DMODE=check -P cmake/module_compat.cmake

generate: ## Combined scan: generate-headers + update-includes
	cmake -DMODE=generate -DDRY_RUN=OFF -P cmake/module_compat.cmake

revert:
	cmake -DMODE=revert -P cmake/module_compat.cmake

format: ## Format all files
	git ls-files ::*.cmake ::*CMakeLists.txt | xargs gersemi -i --line-length 102 \
  --no-warn-about-unknown-commands
	clang-format -i include/asio/detail/std/*.hpp module/asio-std_all.h \
		module/asio.ixx module/asio-gmf.h CMakePresets.json

# Helper targets
.PHONY: env info

env: ## Show build env
	$(foreach v, $(.VARIABLES), $(info $(v) = $($(v))))

info: ## Show this help.
	@awk 'BEGIN {FS = ":.*?## "} /^[.a-zA-Z_-]+:.*?## / {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}' \
		$(MAKEFILE_LIST) | sort


#############################################################
# Anything we don't know how to build will use this rule.
#############################################################
% :: ## ninja targets i.e.: clean, all_verify_interface_header_sets, help, ...
	ninja --version
	ninja -C build $(@)
