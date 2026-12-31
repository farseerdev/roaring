cmake_minimum_required(VERSION 3.27...4.2)

# When this is the top-level project the configurations are the ones psi.build (see below) defines.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(CMAKE_CONFIGURATION_TYPES Debug Release DevRelease)
endif()

project(frsr_roaring LANGUAGES C CXX)

set(FRSR_ROARING_BUILD_TESTS_DEFAULT OFF)
if(PROJECT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    set(FRSR_ROARING_BUILD_TESTS_DEFAULT ON)
endif()

option(FRSR_ROARING_BUILD_TESTS "Build frsr::roaring tests" ${FRSR_ROARING_BUILD_TESTS_DEFAULT})
option(FRSR_ROARING_BUILD_BENCHMARKS "Build frsr::roaring benchmark executable" ${FRSR_ROARING_BUILD_TESTS_DEFAULT})
option(FRSR_ROARING_FETCH_GTEST "Fetch GoogleTest when needed" ON)
option(FRSR_ROARING_BUILD_CROARING_CROSSCHECK "Build CRoaring cross-check tests when target 'roaring' is already available" ON)
option(FRSR_ROARING_ADD_LOCAL_CROARING_TARGET "Add local ../croaring target as 'roaring'" OFF)

# psi::vm SBO/heap-vector support
# Auto-detected when ../psiha is present; can be forced OFF to test the std::vector fallback.
if(EXISTS "${PROJECT_SOURCE_DIR}/../psiha/vm/include/psi/vm/containers/small_vector.hpp")
    option(FRSR_ROARING_USE_PSI_VM "Use psi::vm containers (small_vector / heap_vector) in frsr::roaring" ON)
else()
    option(FRSR_ROARING_USE_PSI_VM "Use psi::vm containers (small_vector / heap_vector) in frsr::roaring" OFF)
endif()

# Build settings.
#
# As the top-level project the library is built the way the rama project is: through the psi.build CMake modules of
# the psiha repository (the sibling ../psiha, as for the psi::vm headers), which set the compiler and linker
# (lld with Clang, the default linker with GCC), section garbage collection and identical code folding, hidden
# visibility, -std=gnu++2c, and the Debug / Release / DevRelease configurations. On top of that, Release and
# DevRelease get -O3 with the vectorizers, link-time optimization (full on non-Windows Release, thin elsewhere; GCC
# gets -flto with fat objects) and, for Release, no RTTI (the sources use none). The same settings reach the tests,
# the benchmarks and the CRoaring comparison arm, so every measured arm is built on equal terms.
#
# Deliberately not applied, although the rama project applies both:
#  - fast-math: the library returns NaN for the Jaccard index of two empty bitmaps and the tests check it. Apart from
#    that the library is integer code, so fast-math would only risk that answer.
#  - -fno-threadsafe-statics: the library has function-local statics whose first-use initialisation can race between
#    threads (for example the word block pool of the bitset containers), and it relies on the compiler guarding them.
#
# As a subproject (add_subdirectory from another project) none of this runs: the parent's settings apply.
set(FRSR_ROARING_PSI_BUILD_DEFAULT OFF)
if(PROJECT_IS_TOP_LEVEL)
    set(FRSR_ROARING_PSI_BUILD_DEFAULT ON)
endif()
option(FRSR_ROARING_USE_PSI_BUILD "Build through the psi.build modules of ../psiha (top-level project only)" ${FRSR_ROARING_PSI_BUILD_DEFAULT})
option(FRSR_ROARING_NO_LTO "Turn link-time optimization off (to bisect a problem)" OFF)
set(_frsr_psiha_root "${PROJECT_SOURCE_DIR}/../psiha")
set(_frsr_psi_build OFF)
set(_frsr_march_set OFF)

# Whether the C++ compiler targets x86-64, decided by compiling a check rather than from
# CMAKE_SYSTEM_PROCESSOR, which names the host or system and not the compiler's target.
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("
#if !( defined( __x86_64__ ) || defined( _M_X64 ) )
#error not x86-64
#endif
int main() { return 0; }" FRSR_ROARING_X64)

if(FRSR_ROARING_USE_PSI_BUILD)
    if(NOT PROJECT_IS_TOP_LEVEL)
        message(FATAL_ERROR "FRSR_ROARING_USE_PSI_BUILD sets global build options and is for the top-level project only; a parent project's settings apply to frsr::roaring.")
    endif()
    if(NOT EXISTS "${_frsr_psiha_root}/build/build_options.cmake")
        message(FATAL_ERROR "frsr::roaring: ${_frsr_psiha_root}/build/build_options.cmake not found. Place the psiha repository's build module at ../psiha/build (see the README), or configure with -DFRSR_ROARING_USE_PSI_BUILD=OFF.")
    endif()
    set(_frsr_psi_build ON)

    # A Clang link goes through lld; GCC's link-time optimization produces GCC's own IR, which lld cannot read.
    # macOS uses the system linker: with clang's -fsanitize=function (part of -fsanitize=undefined) lld's Mach-O port
    # drops the exception handling data of functions, and an exception thrown through one of them ends the program.
    if(APPLE)
        set(PSI_USE_LINKER "default" CACHE STRING "Linker to use")
    elseif(CMAKE_SYSTEM_NAME MATCHES "Linux")
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            set(PSI_USE_LINKER "lld" CACHE STRING "Linker to use")
        elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            set(PSI_USE_LINKER "default" CACHE STRING "Linker to use" FORCE)
        endif()
    endif()
    if(CMAKE_SYSTEM_NAME MATCHES "Linux")
        # the library the consumers link against (and the one Clang uses on a Linux machine with GCC installed)
        set(PSI_CPP_LIBRARY "stdc++" CACHE STRING "C++ library used")
    endif()
    # The allocation policy psi.build derives PSI_MALLOC_OVERCOMMIT and PSI_NOEXCEPT_EXCEPT_BADALLOC from. The rama
    # project assumes allocation does not fail (Full), which makes the allocating operations noexcept and a failed
    # allocation end the program. The tests of this library make allocations fail on purpose and expect std::bad_alloc,
    # which only the other policies allow, so Disabled is chosen (the setting the file-mapped serialization build has
    # always had); pass -DPSI_MALLOC_OVERCOMMIT_POLICY=Full to build the other behaviour.
    set(PSI_MALLOC_OVERCOMMIT_POLICY Disabled CACHE STRING "Assumed OS policy/implementation WRT memory allocation overcommit")

    include(${_frsr_psiha_root}/build/build_options.cmake)
    include(${_frsr_psiha_root}/build/disable_warnings.cmake)

    if(WIN32)
        # psi.build gives DevRelease the debug C runtime; keep it on the release runtime like the other configurations.
        PSI_remove_compile_options_for_config(DevRelease -MDd -D_DEBUG)
        PSI_add_compile_options(DevRelease -MD)
    endif()

    if(NOT FRSR_ROARING_NO_LTO)
        if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
        else()
            # CMake's own switch makes GCC emit objects without native code, which fails without the linker plugin on
            # the compile line. -flto with fat objects keeps both halves, so any GNU ld links them.
            set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE OFF)
            set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_DEVRELEASE OFF)
            PSI_add_compile_options(Release    -ffat-lto-objects)
            PSI_add_compile_options(DevRelease -ffat-lto-objects)
        endif()
        PSI_add_link_options   (Release    ${PSI_linker_LTO})
        PSI_add_link_options   (DevRelease ${PSI_linker_LTO})
        PSI_add_compile_options(Release    ${PSI_compiler_LTO})
        PSI_add_compile_options(DevRelease ${PSI_compiler_LTO})
        # Release gets full link-time optimization, except with the Windows toolchain, where thin is used.
        if(NOT WIN32)
            PSI_add_compile_options(Release -flto)
            PSI_add_link_options   (Release -flto)
        endif()
        if(APPLE)
            PSI_add_compile_options(DevRelease -flto)
            PSI_add_link_options   (DevRelease -flto)
            # The system linker generates code at -O2 unless told otherwise, whatever level the objects were compiled at.
            # (With lld psi.build passes --lto-CGO3.)
            if(PSI_USE_LINKER STREQUAL "default")
                PSI_add_link_options(Release    -Wl,-mllvm,-O3)
                PSI_add_link_options(DevRelease -Wl,-mllvm,-O3)
            endif()
        endif()
    endif()

    PSI_add_compile_options(Release    ${PSI_compiler_optimize_for_speed} ${PSI_compiler_rtti_off})
    PSI_add_compile_options(DevRelease ${PSI_compiler_optimize_for_speed})

    # The target CPUs: the highest instruction level every machine the library is built for runs, tuned for a current
    # server core. Naming the architecture covers the instruction sets the headers select kernels by, so they are not
    # added again below.
    if(FRSR_ROARING_X64)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
            add_compile_options(/clang:-march=skylake /EHsc)
            set(_frsr_march_set ON)
        elseif(CMAKE_SYSTEM_NAME MATCHES "Linux")
            add_compile_options(-march=skylake -mtune=znver5)
            set(_frsr_march_set ON)
        elseif(APPLE)
            add_compile_options(-march=skylake)
            set(_frsr_march_set ON)
        endif()
    endif()
    if(WIN32)
        add_compile_definitions(WIN32_LEAN_AND_MEAN NOMINMAX)
    endif()
endif()

# The language standard: psi.build sets gnu++2c for every target; outside of it each target asks for C++26 itself.
function(frsr_roaring_cxx_standard target)
    if(NOT _frsr_psi_build)
        set_target_properties(${target} PROPERTIES
            CXX_STANDARD 26
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
        )
    endif()
endfunction()

if(FRSR_ROARING_ADD_LOCAL_CROARING_TARGET AND NOT TARGET roaring)
    if(NOT EXISTS "${PROJECT_SOURCE_DIR}/../croaring/CMakeLists.txt")
        message(FATAL_ERROR "FRSR_ROARING_ADD_LOCAL_CROARING_TARGET=ON requires ../croaring with CMakeLists.txt")
    endif()
    # The reference is always linked as a static archive. CRoaring builds a shared library
    # whenever BUILD_SHARED_LIBS is on, and a value left in the cache by a dependency
    # configured later (or by a superproject) would otherwise take effect on a reconfigure.
    block()
        set(BUILD_SHARED_LIBS OFF)
        if(_frsr_psi_build)
            # Configured as the rama project configures it (no exceptions interface, link-time optimization on,
            # no tests of its own), so the comparison arm gets the same compiler options as the library.
            set(ROARING_EXCEPTIONS    OFF)
            set(ROARING_BUILD_LTO     ON)
            set(ENABLE_ROARING_TESTS  OFF)
            set(ROARING_USE_CPM       OFF)
            if(FRSR_ROARING_NO_LTO)
                set(ROARING_BUILD_LTO OFF)
            endif()
        endif()
        add_subdirectory("${PROJECT_SOURCE_DIR}/../croaring" "${PROJECT_BINARY_DIR}/croaring")
    endblock()
    if(_frsr_psi_build)
        psi_silence_all_warnings_on_targets(roaring)
    endif()
endif()

add_library(frsr_roaring STATIC
    src/library_configuration.cpp
    src/chunk_tree.cpp
    src/container_handle.cpp
    src/bitmap_u16_value_eager.cpp
    src/bitmap_u16_value_lazy.cpp
    src/bitmap_u16_atomic_eager.cpp
    src/bitmap_u16_atomic_lazy.cpp
    src/bitmap_u16_unsync_eager.cpp
    src/bitmap_u16_unsync_lazy.cpp
    src/bitmap_u32_value_eager.cpp
    src/bitmap_u32_value_lazy.cpp
    src/bitmap_u32_atomic_eager.cpp
    src/bitmap_u32_atomic_lazy.cpp
    src/bitmap_u32_unsync_eager.cpp
    src/bitmap_u32_unsync_lazy.cpp
    src/bitmap_u64_value_eager.cpp
    src/bitmap_u64_value_lazy.cpp
    src/bitmap_u64_atomic_eager.cpp
    src/bitmap_u64_atomic_lazy.cpp
    src/bitmap_u64_unsync_eager.cpp
    src/bitmap_u64_unsync_lazy.cpp
)
set(_frsr_scope PUBLIC)
add_library(frsr::roaring ALIAS frsr_roaring)

# A test build: every chunk table that copies could share counts as shared at the start of every call that may
# change the bitmap, so the call has to give it a table of its own before it writes anything (see write_scope in
# chunk_store.hpp). Meant for a build with assertions on, running the whole test suite.
option(FRSR_ROARING_TEST_SHARE_EVERY_TABLE "Count every chunk table as shared at the start of each mutating call (a test build)" OFF)
if(FRSR_ROARING_TEST_SHARE_EVERY_TABLE)
    target_compile_definitions(frsr_roaring ${_frsr_scope} FRSR_ROARING_TEST_SHARE_EVERY_TABLE=1)
endif()

# contains_bulk() with a const_bulk_context ends the program when the bitmap has changed since the context was filled,
# or is not the one it was filled from. Bitmaps and contexts are one number larger for it, so it is a usage requirement
# of the library. Empty: on in the configurations that keep assertions, off in Release.
set(FRSR_ROARING_CHECK_BULK_CONTEXTS "" CACHE STRING "Check that a const_bulk_context is used on an unchanged bitmap (ON, OFF; empty: Debug and DevRelease only)")
if(FRSR_ROARING_CHECK_BULK_CONTEXTS STREQUAL "")
    target_compile_definitions(frsr_roaring ${_frsr_scope} $<$<CONFIG:Debug,DevRelease>:FRSR_ROARING_CHECK_BULK_CONTEXTS=1>)
elseif(FRSR_ROARING_CHECK_BULK_CONTEXTS)
    target_compile_definitions(frsr_roaring ${_frsr_scope} FRSR_ROARING_CHECK_BULK_CONTEXTS=1)
endif()

# Whether the payloads come from mimalloc (README, "Compiled library"). Empty: as psi::vm says to the targets that link it.
set(FRSR_ROARING_HAS_MIMALLOC "" CACHE STRING "Allocate the container payloads with mimalloc: 1, 0, or empty to follow psi::vm")
if(NOT "${FRSR_ROARING_HAS_MIMALLOC}" STREQUAL "")
    target_compile_definitions(frsr_roaring ${_frsr_scope} FRSR_ROARING_HAS_MIMALLOC=${FRSR_ROARING_HAS_MIMALLOC})
endif()

# The knobs of chunk-table sharing (include/frsr/roaring/table_sharing_policy.hpp says what each trades). Empty keeps
# the header's default. They change the compiled bitmaps, so they are a usage requirement of the library.
foreach(_knob TABLE_SHARING TABLE_SHARING_SMALL_CAPACITY TABLE_SHARING_UNION_CHECKS_FIRST TABLE_SHARING_SUBTRACT_CHECKS_FIRST
              TABLE_SHARING_KEY_LIST_CHECKS_FIRST TABLE_SHARING_OPTIMIZE_ASIDE TABLE_SHARING_PREFETCH_DISTANCE)
    set(FRSR_ROARING_${_knob} "" CACHE STRING "FRSR_ROARING_${_knob} (table_sharing_policy.hpp; empty: the default)")
    set(_knob_value "${FRSR_ROARING_${_knob}}")
    if(_knob_value MATCHES "^([Oo][Nn]|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss])$")
        set(_knob_value 1)
    elseif(_knob_value MATCHES "^([Oo][Ff][Ff]|[Ff][Aa][Ll][Ss][Ee]|[Nn][Oo])$")
        set(_knob_value 0)
    endif()
    if(NOT "${_knob_value}" STREQUAL "")
        target_compile_definitions(frsr_roaring ${_frsr_scope} FRSR_ROARING_${_knob}=${_knob_value})
    endif()
endforeach()

# The machinery switches (include/frsr/roaring/machinery_switches.hpp lists them): one cache variable of the name
# FRSR_ROARING_ENABLE_<NAME> each. Empty follows FRSR_ROARING_PLAIN (and is OFF for the switches that are off by
# default); ON / OFF decides. They change the compiled bitmaps, so they are a usage requirement of the library.
option(FRSR_ROARING_PLAIN "Turn every machinery switch the reference has no counterpart of off (a switch given a value keeps it)" OFF)
set(_frsr_machinery_switches VP2INTERSECT SMALL_ARRAY_UNION BARREN_STRETCH_SKIP SPARSE_DECODE_STAGING NEON_ARRAY_INTERSECT SPARE_WORD_BLOCKS MIMALLOC_BLOCK_COLOURING PAYLOAD_HEAP PDEP_SELECT GALLOP_VECTOR_BLOCK VPTEST_WORD_TESTS EQUAL_STRETCH_FOLLOW U64_DECODERS RUNS_FROM_SORTED BRANCHLESS_RUN_LOOKUP BULK_ANSWER_RANGE)
set(_frsr_machinery_switches_off_by_default BRANCHLESS_RUN_LOOKUP)
# The value of FRSR_ROARING_ENABLE_<name> (1 or 0): what it is set to, else what FRSR_ROARING_PLAIN says.
function(frsr_roaring_switch_value name result)
    set(FRSR_ROARING_ENABLE_${name} "" CACHE STRING "FRSR_ROARING_ENABLE_${name} (machinery_switches.hpp; empty: the default, or OFF under FRSR_ROARING_PLAIN)")
    set(value "${FRSR_ROARING_ENABLE_${name}}")
    if(value STREQUAL "")
        if(FRSR_ROARING_PLAIN OR name IN_LIST _frsr_machinery_switches_off_by_default)
            set(value 0)
        else()
            set(value 1)
        endif()
    elseif(value MATCHES "^([Oo][Nn]|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss])$")
        set(value 1)
    elseif(value MATCHES "^([Oo][Ff][Ff]|[Ff][Aa][Ll][Ss][Ee]|[Nn][Oo])$")
        set(value 0)
    endif()
    set(${result} ${value} PARENT_SCOPE)
endfunction()

foreach(_switch ${_frsr_machinery_switches})
    frsr_roaring_switch_value(${_switch} _switch_value)
    target_compile_definitions(frsr_roaring ${_frsr_scope} FRSR_ROARING_ENABLE_${_switch}=${_switch_value})
endforeach()

# Two more pieces of machinery have macros of their own (tuning.hpp), with switches of the same kind here: the AVX2 scans
# of the chunk keys (off: FRSR_ROARING_PORTABLE_NODE_SCAN) and the fetching ahead of payload counts (off:
# FRSR_ROARING_COUNT_PREFETCH_DISTANCE=0; on leaves the distance of the target).
frsr_roaring_switch_value(NODE_SCAN _node_scan)
if(NOT _node_scan)
    target_compile_definitions(frsr_roaring ${_frsr_scope} FRSR_ROARING_PORTABLE_NODE_SCAN=1)
endif()
frsr_roaring_switch_value(COUNT_PREFETCH _count_prefetch)
if(NOT _count_prefetch)
    target_compile_definitions(frsr_roaring ${_frsr_scope} FRSR_ROARING_COUNT_PREFETCH_DISTANCE=0)
endif()

target_include_directories(frsr_roaring
    ${_frsr_scope}
        ${PROJECT_SOURCE_DIR}/include
)

if(FRSR_ROARING_USE_PSI_VM)
    # Locate Boost headers (required by psi::vm)
    set(_boost_include_dir "")
    if(DEFINED ENV{Boost_ROOT})
        file(TO_CMAKE_PATH "$ENV{Boost_ROOT}" _env_boost_root)
        if(EXISTS "${_env_boost_root}/boost/version.hpp")
            set(_boost_include_dir "${_env_boost_root}")
        endif()
    endif()
    if(NOT _boost_include_dir AND DEFINED Boost_ROOT)
        if(EXISTS "${Boost_ROOT}/boost/version.hpp")
            set(_boost_include_dir "${Boost_ROOT}")
        endif()
    endif()
    # find_package(Boost) in the parent scope populates these as plain paths — the
    # most reliable source when the superproject already located Boost (e.g. CI, where
    # Boost sits under deps/boost and no shell exports Boost_ROOT).
    foreach(_var Boost_INCLUDE_DIR Boost_INCLUDE_DIRS)
        if(NOT _boost_include_dir AND DEFINED ${_var})
            foreach(_dir IN LISTS ${_var})
                if(EXISTS "${_dir}/boost/version.hpp")
                    set(_boost_include_dir "${_dir}")
                    break()
                endif()
            endforeach()
        endif()
    endforeach()
    if(NOT _boost_include_dir AND EXISTS "C:/Projekti/3rdParty/boost/boost/version.hpp")
        set(_boost_include_dir "C:/Projekti/3rdParty/boost")
    endif()
    if(NOT _boost_include_dir AND TARGET Boost::boost)
        # An imported target's INTERFACE_INCLUDE_DIRECTORIES is a *list* that may hold
        # generator expressions (e.g. $<BUILD_INTERFACE:...>). Those DO expand correctly
        # on the compile line — accept them (find_package vouched for the target); only
        # a plain path can be EXISTS-validated here, so validate those and trust genexes.
        get_target_property(_boost_target_dirs Boost::boost INTERFACE_INCLUDE_DIRECTORIES)
        if(_boost_target_dirs)
            foreach(_dir IN LISTS _boost_target_dirs)
                if(_dir MATCHES "\\$<")
                    set(_boost_include_dir "${_dir}")   # genex: trust, can't check now
                    break()
                elseif(EXISTS "${_dir}/boost/version.hpp")
                    set(_boost_include_dir "${_dir}")
                    break()
                endif()
            endforeach()
        endif()
    endif()

    # Belt-and-braces for the plain-path branches: a resolved non-genex dir must hold the
    # header (a surviving invalid value would be a probing bug). Genex values are trusted
    # (find_package produced them) and cannot be EXISTS-checked at configure time.
    if(_boost_include_dir AND NOT _boost_include_dir MATCHES "\\$<"
                         AND NOT EXISTS "${_boost_include_dir}/boost/version.hpp")
        message(FATAL_ERROR
            "frsr::roaring: internal probe error — resolved Boost include dir "
            "'${_boost_include_dir}' does not contain boost/version.hpp.")
    endif()

    if(_boost_include_dir)
        message(STATUS "frsr::roaring: psi::vm support enabled (Boost @ ${_boost_include_dir})")

        set(_psiha_root "${_frsr_psiha_root}")
        target_include_directories(frsr_roaring
            ${_frsr_scope}
                ${_psiha_root}/vm/include
                ${_psiha_root}/build/include
                ${_psiha_root}/config_ex/include
                ${_psiha_root}/std_fix/include
        )
        # SYSTEM: a consumer that already reaches Boost through an imported target
        # gets it as -isystem; a plain -I on the same directory from here would
        # override that and surface Boost's own warnings under the consumer's
        # -Werror set (seen with Boost 1.92's sort headers).
        target_include_directories(frsr_roaring SYSTEM ${_frsr_scope} ${_boost_include_dir})
        target_compile_definitions(frsr_roaring ${_frsr_scope} FRSR_ROARING_HAS_PSI_VM=1)
        target_compile_definitions(frsr_roaring ${_frsr_scope}
            BOOST_EXCEPTION_DISABLE
            BOOST_ENABLE_ASSERT_DEBUG_HANDLER
            BOOST_CONTAINER_NO_LIB
        )

        # BOOST_ENABLE_ASSERT_DEBUG_HANDLER above is what makes this necessary. It
        # opts into ::boost::assertion_failed[_msg], and Boost 1.92 moved those
        # declarations ABOVE boost/assert.hpp's own `#include <boost/config.hpp>`
        # (1.91: include at 44, first BOOST_NORETURN at 50; 1.92: BOOST_NORETURN at
        # 36, include at 63), so any translation unit reaching <boost/assert.hpp>
        # first dies with "unknown type name 'BOOST_NORETURN'". psi/vm/align.hpp
        # does exactly that, and it is on the include path of every header here.
        # Boost is consumed as an include directory rather than as a Boost:: target
        # so that this library still configures standalone, which also means it
        # cannot inherit a superproject's fix — hence the same force-include here.
        # Remove once upstream orders the include first.
        target_compile_options(frsr_roaring ${_frsr_scope}
            "$<IF:$<STREQUAL:${CMAKE_CXX_COMPILER_FRONTEND_VARIANT},MSVC>,/FIboost/config.hpp,SHELL:-include boost/config.hpp>"
        )

        # File-mapped serialization + persistent_bitmap (vm_vector map_file):
        # needs the COMPILED psi::vm library, not just its container headers,
        # hence a separate opt-in on top of FRSR_ROARING_USE_PSI_VM. Wired at
        # the END of this file: vm.cmake sets directory-scope compile options
        # that must not leak into the other targets (gtest in particular).
        option(FRSR_ROARING_ENABLE_VM_VECTOR_SERIALIZATION "Enable vm_vector serialization + persistent_bitmap (links the psi::vm library)" OFF)
    else()
        # Hard error, not a warning: FRSR_ROARING_USE_PSI_VM=ON is an explicit request for
        # the psi::vm containers, and silently substituting the std::vector fallback
        # produces a binary that differs from the intended one in allocation behaviour —
        # which silently invalidates any A/B measurement taken against it. This bit both a
        # Linux and a macOS host, where a non-login shell simply did not export Boost_ROOT.
        # Building the fallback on purpose is spelled -DFRSR_ROARING_USE_PSI_VM=OFF.
        message(FATAL_ERROR
            "frsr::roaring: FRSR_ROARING_USE_PSI_VM=ON but no Boost headers were found "
            "(looked for boost/version.hpp under $ENV{Boost_ROOT}, the Boost_ROOT cache "
            "variable, and the Boost::boost target). Set Boost_ROOT — note that a "
            "non-login shell may not export it — or pass -DFRSR_ROARING_USE_PSI_VM=OFF "
            "to deliberately build the std::vector fallback.")
    endif()
endif()

frsr_roaring_cxx_standard(frsr_roaring)

# The set operations, the container kernels and the interop engine's container-level members are compiled into the
# library only. The headers still carry the container types and the handle over them, the chunk table, the one-key
# operations, the set-bit count and the walks over an operand, and some of that code is selected by the
# instruction-set macros (__SSE4_2__, __AVX2__, ...). Every translation unit that includes them instantiates its own
# copies, and the linker keeps one arbitrary copy of each inline function or template. A consumer compiled
# with different instruction-set options than the library therefore sees different
# definitions of the same entities (an ODR violation) and may end up running either
# copy. The options that decide those #if paths are thus a usage requirement: PUBLIC,
# and in every configuration, so the tests and benchmarks built in any configuration
# compile the same code as the library. Only additive feature options are used
# (no -march/-mtune), so a consumer's own target selection is not overridden. The top-level build names the target
# CPU itself (above), which covers these, so it does not add them.
# The kernels are written in gnu vector extensions and dispatched through
# per-function target attributes, which Microsoft's compiler provides no form of,
# so it cannot compile the library or these headers at all. Say that here rather than through a
# few hundred syntax errors; on Windows, configure with clang-cl.
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    message(FATAL_ERROR "frsr::roaring needs Clang, clang-cl or GCC. Microsoft's cl.exe is not supported.")
endif()

if(FRSR_ROARING_X64 AND NOT _frsr_march_set)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        target_compile_options(frsr_roaring ${_frsr_scope} "$<$<COMPILE_LANGUAGE:C,CXX>:/clang:-mavx2;/clang:-mpopcnt>")
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_compile_options(frsr_roaring ${_frsr_scope} "$<$<COMPILE_LANGUAGE:C,CXX>:-mavx2;-mpopcnt>")
    endif()
endif()

# Outside the top-level build the optimization level only affects the library's own object code, and link-time
# optimization is not chosen here: the library honours CMAKE_INTERPROCEDURAL_OPTIMIZATION /
# INTERPROCEDURAL_OPTIMIZATION like any other target, so the archiver and the plugin come from the toolchain.
if(_frsr_psi_build)
    # the settings above apply to every target
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    target_compile_options(frsr_roaring PRIVATE "$<$<NOT:$<CONFIG:Debug>>:/O2>")
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(frsr_roaring PRIVATE "$<$<NOT:$<CONFIG:Debug>>:-O3>")
endif()

# Tests and benchmarks exercise instantiations the library does not hold (other key types, container sets and
# policies), so their sources include the internal member definitions (src/bitmap_definitions.hpp) through a
# private include directory. The instantiations the library holds are still declared extern and called, not
# compiled again.
function(frsr_roaring_see_definitions target)
    target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/src)
endfunction()

# A test build: the library and the programs linked to it call mimalloc through hooks the tests install, so that
# allocations can be counted and made to fail when mimalloc is linked in (tests/allocation_hooks.hpp; without
# mimalloc it changes nothing). Off by default when benchmarks are built too: they link the same library and would
# measure the hooks.
set(_frsr_hooks_default OFF)
if(FRSR_ROARING_BUILD_TESTS AND NOT FRSR_ROARING_BUILD_BENCHMARKS)
    set(_frsr_hooks_default ON)
endif()
option(FRSR_ROARING_TEST_ALLOCATION_HOOKS "Route the mimalloc calls through hooks of the tests (a test build)" ${_frsr_hooks_default})
if(FRSR_ROARING_TEST_ALLOCATION_HOOKS)
    target_compile_definitions(frsr_roaring ${_frsr_scope} FRSR_ROARING_TEST_ALLOCATION_HOOKS=1)
    target_compile_options(frsr_roaring ${_frsr_scope}
        "$<IF:$<STREQUAL:${CMAKE_CXX_COMPILER_FRONTEND_VARIANT},MSVC>,/FI${PROJECT_SOURCE_DIR}/tests/allocation_hooks.hpp,SHELL:-include ${PROJECT_SOURCE_DIR}/tests/allocation_hooks.hpp>"
    )
endif()

if(FRSR_ROARING_BUILD_TESTS)
    enable_testing()

    if(NOT TARGET GTest::gtest)
        if(NOT FRSR_ROARING_FETCH_GTEST)
            message(FATAL_ERROR "FRSR_ROARING_BUILD_TESTS requires GTest::gtest or FRSR_ROARING_FETCH_GTEST=ON.")
        endif()

        include(FetchContent)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG        v1.17.0
            GIT_SHALLOW    TRUE
        )
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(googletest)
        if(_frsr_psi_build)
            psi_silence_all_warnings_on_targets(gtest gtest_main)
        endif()
    endif()

    add_executable(frsr_roaring_tests
        tests/bitmap_smoke.cpp
        tests/bitmap_view.cpp
        tests/borrowed_bitmap.cpp
        tests/cow_semantics.cpp
        tests/cow_bitmap.cpp
        tests/bitmap_concurrent_reads.cpp
        tests/kernel_coverage.cpp
        tests/run_add_sorted.cpp
        tests/run_search.cpp
        tests/portable_run_decode.cpp
        tests/andnot_keeps_runs.cpp
        tests/bitset_minus_run_inplace.cpp
        tests/difference_walk.cpp
        tests/optimize_storage.cpp
        tests/remove_many_chunks.cpp
        tests/contains_states.cpp
        tests/lazy_fold_state.cpp
        tests/lazy_union_conversion.cpp
        tests/bitmap_const_concurrency.cpp
        tests/chunk_tree.cpp
        tests/interop.cpp
        tests/view_operands.cpp
        tests/upstream_parity_queries.cpp
        tests/upstream_cases.cpp
        tests/upstream_cases_64.cpp
        tests/upstream_serialization_cases.cpp
        tests/upstream_container_cases.cpp
        tests/symmetric_difference.cpp
        tests/noexcept_policy.cpp
        tests/ranked_view.cpp
        tests/allocation_failure_states.cpp
        tests/bitmap_moves.cpp
        tests/bitmap_bounds.cpp
        tests/image_limits.cpp
        tests/runs_stay_coalesced.cpp
        tests/bitmap_iteration.cpp
        tests/in_place_allocation_failure.cpp
        tests/table_sharing.cpp
        tests/shared_bitmap.cpp
        tests/union_of_many.cpp
    )
    target_link_libraries(frsr_roaring_tests
        PRIVATE
            frsr_roaring
            GTest::gtest_main
    )
    frsr_roaring_see_definitions(frsr_roaring_tests)
    # data files the reference's test suite shares with the Java and Go implementations
    target_compile_definitions(frsr_roaring_tests PRIVATE FRSR_ROARING_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
    # The policy that was asked for, for the test that it is the one in force: under the wrong one the tests that need an
    # allocation to fail would all be skipped.
    target_compile_definitions(frsr_roaring_tests PRIVATE FRSR_TESTS_ALLOCATION_FAILURE_TERMINATES=$<STREQUAL:${PSI_MALLOC_OVERCOMMIT_POLICY},Full>)
    frsr_roaring_cxx_standard(frsr_roaring_tests)

    include(GoogleTest)
    gtest_discover_tests(frsr_roaring_tests)

    # A program that sees only the declarations: it must link against the compiled instantiations
    # and give the same answers.
    add_executable(frsr_roaring_consumer_tests
        tests/compiled_consumer.cpp
    )
    target_link_libraries(frsr_roaring_consumer_tests
        PRIVATE
            frsr_roaring
            GTest::gtest_main
    )
    frsr_roaring_cxx_standard(frsr_roaring_consumer_tests)
    gtest_discover_tests(frsr_roaring_consumer_tests)

    # Programs built with other settings than the library: each has to fail to link, for want of the library's witness
    # (library_configuration.hpp), which the linker has to name. Number 0 changes nothing and links.
    foreach(_mismatch RANGE 0 5)
        add_executable(frsr_roaring_mismatch_${_mismatch} EXCLUDE_FROM_ALL tests/configuration_mismatch.cpp)
        target_link_libraries(frsr_roaring_mismatch_${_mismatch} PRIVATE frsr_roaring)
        frsr_roaring_cxx_standard(frsr_roaring_mismatch_${_mismatch})
        target_compile_definitions(frsr_roaring_mismatch_${_mismatch} PRIVATE FRSR_TESTS_MISMATCH=${_mismatch})
        add_test(NAME frsr_roaring_mismatch_${_mismatch}
            COMMAND ${CMAKE_COMMAND} --build "${CMAKE_BINARY_DIR}" --config $<CONFIG> --target frsr_roaring_mismatch_${_mismatch})
        set_tests_properties(frsr_roaring_mismatch_${_mismatch} PROPERTIES RESOURCE_LOCK frsr_roaring_build)
        if(_mismatch GREATER 0)
            set_tests_properties(frsr_roaring_mismatch_${_mismatch} PROPERTIES PASS_REGULAR_EXPRESSION "([Uu]ndefined|unresolved external).*library_configuration<.*>::witness")
        endif()
    endforeach()

    # The exception specifications under an allocation policy in which a failed allocation cannot be observed as an
    # exception: compiled (the static_asserts are the test), never linked, since the policy changes the
    # specifications of the templates the test binary instantiates.
    add_library(frsr_roaring_noexcept_policy_nothrow OBJECT tests/noexcept_policy_nothrow.cpp)
    target_link_libraries(frsr_roaring_noexcept_policy_nothrow PRIVATE frsr_roaring)
    frsr_roaring_see_definitions(frsr_roaring_noexcept_policy_nothrow)
    frsr_roaring_cxx_standard(frsr_roaring_noexcept_policy_nothrow)
    add_dependencies(frsr_roaring_tests frsr_roaring_noexcept_policy_nothrow)

    if(FRSR_ROARING_BUILD_CROARING_CROSSCHECK AND TARGET roaring)
        add_executable(frsr_roaring_croaring_crosscheck
            tests/bitmap_crosscheck.cpp
            tests/bitmap_full_crosscheck.cpp
            tests/portable_interop.cpp
            tests/kernel_crosscheck.cpp
            tests/interop_crosscheck.cpp
            tests/symmetric_difference_crosscheck.cpp
            tests/ranked_view_crosscheck.cpp
            tests/andnot_runs_crosscheck.cpp
            tests/lazy_union_conversion_crosscheck.cpp
            tests/optimize_crosscheck.cpp
            tests/upstream_reference_crosscheck.cpp
            tests/upstream_reference_crosscheck_64.cpp
        )
        target_link_libraries(frsr_roaring_croaring_crosscheck
            PRIVATE
                frsr_roaring
                GTest::gtest_main
                roaring
        )
        frsr_roaring_see_definitions(frsr_roaring_croaring_crosscheck)
        target_compile_definitions(frsr_roaring_croaring_crosscheck PRIVATE FRSR_ROARING_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
        frsr_roaring_cxx_standard(frsr_roaring_croaring_crosscheck)
        gtest_discover_tests(frsr_roaring_croaring_crosscheck)
    endif()
endif()

if(FRSR_ROARING_BUILD_BENCHMARKS)
    add_executable(frsr_roaring_bench
        bench/bitmap_bench.cpp
    )
    target_link_libraries(frsr_roaring_bench PRIVATE frsr_roaring)
    frsr_roaring_see_definitions(frsr_roaring_bench)
    frsr_roaring_cxx_standard(frsr_roaring_bench)
    if(TARGET roaring)
        target_link_libraries(frsr_roaring_bench PRIVATE roaring)
        target_compile_definitions(frsr_roaring_bench PRIVATE FRSR_ROARING_HAS_CROARING=1)
    endif()

    add_executable(frsr_roaring_wide_key_bench
        bench/wide_key_bench.cpp
    )
    target_link_libraries(frsr_roaring_wide_key_bench PRIVATE frsr_roaring)
    frsr_roaring_cxx_standard(frsr_roaring_wide_key_bench)
    if(TARGET roaring)
        target_link_libraries(frsr_roaring_wide_key_bench PRIVATE roaring)
        target_compile_definitions(frsr_roaring_wide_key_bench PRIVATE FRSR_ROARING_HAS_CROARING=1)
    endif()

    add_executable(frsr_roaring_interop_bench
        bench/interop_bench.cpp
    )
    target_link_libraries(frsr_roaring_interop_bench PRIVATE frsr_roaring)
    frsr_roaring_see_definitions(frsr_roaring_interop_bench)
    frsr_roaring_cxx_standard(frsr_roaring_interop_bench)
    if(TARGET roaring)
        target_link_libraries(frsr_roaring_interop_bench PRIVATE roaring)
        target_compile_definitions(frsr_roaring_interop_bench PRIVATE FRSR_ROARING_HAS_CROARING=1)
    endif()

    add_executable(frsr_roaring_view_bench
        bench/view_bench.cpp
    )
    target_link_libraries(frsr_roaring_view_bench PRIVATE frsr_roaring)
    frsr_roaring_see_definitions(frsr_roaring_view_bench)
    frsr_roaring_cxx_standard(frsr_roaring_view_bench)
    if(TARGET roaring)
        target_link_libraries(frsr_roaring_view_bench PRIVATE roaring)
        target_compile_definitions(frsr_roaring_view_bench PRIVATE FRSR_ROARING_HAS_CROARING=1)
    endif()

    add_executable(frsr_roaring_rank_bench
        bench/rank_bench.cpp
    )
    target_link_libraries(frsr_roaring_rank_bench PRIVATE frsr_roaring)
    frsr_roaring_see_definitions(frsr_roaring_rank_bench)
    frsr_roaring_cxx_standard(frsr_roaring_rank_bench)
    if(TARGET roaring)
        target_link_libraries(frsr_roaring_rank_bench PRIVATE roaring)
        target_compile_definitions(frsr_roaring_rank_bench PRIVATE FRSR_ROARING_HAS_CROARING=1)
    endif()

    add_executable(frsr_roaring_iteration_bench
        bench/iteration_bench.cpp
    )
    target_link_libraries(frsr_roaring_iteration_bench PRIVATE frsr_roaring)
    frsr_roaring_cxx_standard(frsr_roaring_iteration_bench)
    if(TARGET roaring)
        target_link_libraries(frsr_roaring_iteration_bench PRIVATE roaring)
        target_compile_definitions(frsr_roaring_iteration_bench PRIVATE FRSR_ROARING_HAS_CROARING=1)
    endif()

    add_executable(frsr_roaring_view_contention_bench
        bench/view_contention_bench.cpp
    )
    find_package(Threads REQUIRED)
    target_link_libraries(frsr_roaring_view_contention_bench PRIVATE frsr_roaring Threads::Threads)
    frsr_roaring_cxx_standard(frsr_roaring_view_contention_bench)
    if(TARGET roaring)
        target_link_libraries(frsr_roaring_view_contention_bench PRIVATE roaring)
        target_compile_definitions(frsr_roaring_view_contention_bench PRIVATE FRSR_ROARING_HAS_CROARING=1)
    endif()

    if(TARGET roaring)
        add_executable(frsr_roaring_symmetric_difference_bench
            bench/symmetric_difference_bench.cpp
        )
        target_link_libraries(frsr_roaring_symmetric_difference_bench PRIVATE frsr_roaring roaring)
        frsr_roaring_cxx_standard(frsr_roaring_symmetric_difference_bench)

        add_executable(frsr_roaring_union_of_many_bench
            bench/union_of_many_bench.cpp
        )
        target_link_libraries(frsr_roaring_union_of_many_bench PRIVATE frsr_roaring roaring)
        frsr_roaring_cxx_standard(frsr_roaring_union_of_many_bench)
    endif()

    add_executable(frsr_roaring_bulk_membership_bench
        bench/bulk_membership_bench.cpp
    )
    target_link_libraries(frsr_roaring_bulk_membership_bench PRIVATE frsr_roaring)
    frsr_roaring_cxx_standard(frsr_roaring_bulk_membership_bench)
    if(TARGET roaring)
        target_link_libraries(frsr_roaring_bulk_membership_bench PRIVATE roaring)
        target_compile_definitions(frsr_roaring_bulk_membership_bench PRIVATE FRSR_ROARING_HAS_CROARING=1)
    endif()

    add_executable(frsr_roaring_chunk_table_bench
        bench/chunk_table_bench.cpp
    )
    target_link_libraries(frsr_roaring_chunk_table_bench PRIVATE frsr_roaring)
    frsr_roaring_cxx_standard(frsr_roaring_chunk_table_bench)

    add_executable(frsr_roaring_run_lookup_bench
        bench/run_lookup_bench.cpp
    )
    target_link_libraries(frsr_roaring_run_lookup_bench PRIVATE frsr_roaring)
    frsr_roaring_cxx_standard(frsr_roaring_run_lookup_bench)
    if(TARGET roaring)
        target_link_libraries(frsr_roaring_run_lookup_bench PRIVATE roaring)
        target_compile_definitions(frsr_roaring_run_lookup_bench PRIVATE FRSR_ROARING_HAS_CROARING=1)
    endif()
endif()

# Report-only tests: they always pass and print what they find.
#  - header_isa_tokens: instruction-set dependent tokens per public header, i.e. how
#    much of the header code preprocesses differently with different ISA options.
#  - consumer_symbol_census: frsr::roaring symbols each consumer object defines for
#    itself (its own copies of header code), next to the library's own object.
if(FRSR_ROARING_BUILD_TESTS)
    add_test(NAME frsr_roaring_report_header_isa_tokens
        COMMAND ${CMAKE_COMMAND}
            "-DHEADER_DIR=${PROJECT_SOURCE_DIR}/include/frsr/roaring"
            -P "${PROJECT_SOURCE_DIR}/cmake/header_isa_tokens.cmake"
    )

    set(_frsr_roaring_nm "${CMAKE_NM}")
    get_filename_component(_frsr_roaring_compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    find_program(FRSR_ROARING_LLVM_NM NAMES llvm-nm HINTS "${_frsr_roaring_compiler_dir}")
    if(FRSR_ROARING_LLVM_NM)
        set(_frsr_roaring_nm "${FRSR_ROARING_LLVM_NM}")
    endif()
    set(_frsr_roaring_census_objects "$<TARGET_OBJECTS:frsr_roaring_tests>")
    list(PREPEND _frsr_roaring_census_objects "$<TARGET_OBJECTS:frsr_roaring>")
    list(APPEND _frsr_roaring_census_objects "$<TARGET_OBJECTS:frsr_roaring_consumer_tests>")
    if(TARGET frsr_roaring_croaring_crosscheck)
        list(APPEND _frsr_roaring_census_objects "$<TARGET_OBJECTS:frsr_roaring_croaring_crosscheck>")
    endif()
    if(TARGET frsr_roaring_bench)
        list(APPEND _frsr_roaring_census_objects "$<TARGET_OBJECTS:frsr_roaring_bench>")
    endif()
    add_test(NAME frsr_roaring_report_consumer_symbol_census
        COMMAND ${CMAKE_COMMAND}
            "-DNM=${_frsr_roaring_nm}"
            -P "${PROJECT_SOURCE_DIR}/cmake/consumer_symbol_census.cmake"
            ${_frsr_roaring_census_objects}
    )
endif()

# Compiled psi::vm library for file-mapped serialization / persistent_bitmap.
# Kept last: vm.cmake mutates directory-scope compile options (clang-cl
# -std=gnu++2c), which must not apply to the targets declared above.
if(FRSR_ROARING_ENABLE_VM_VECTOR_SERIALIZATION)
    if(NOT FRSR_ROARING_USE_PSI_VM OR NOT _boost_include_dir)
        message(FATAL_ERROR "FRSR_ROARING_ENABLE_VM_VECTOR_SERIALIZATION requires FRSR_ROARING_USE_PSI_VM with Boost headers available")
    endif()
    if(NOT TARGET psi_vm)
        include(${_psiha_root}/vm/vm.cmake)
    endif()
    target_include_directories(psi_vm PUBLIC
        ${_psiha_root}/build/include
        ${_psiha_root}/err/include
        ${_psiha_root}/config_ex/include
        ${_psiha_root}/std_fix/include
    )
    target_include_directories(psi_vm SYSTEM PUBLIC ${_boost_include_dir})
    if(NOT _frsr_psi_build)
        # Exceptions are enabled in this build ⇒ the macro expands to nothing
        # (psiha/build/build_options.cmake is the reference for these). The top-level build gets the
        # same policy from psi.build, for every target.
        target_compile_definitions(psi_vm PUBLIC
            PSI_NOEXCEPT_EXCEPT_BADALLOC=
            PSI_OVERCOMMIT_Disabled=0
            PSI_OVERCOMMIT_Partial=1
            PSI_OVERCOMMIT_Full=2
            PSI_MALLOC_OVERCOMMIT=PSI_OVERCOMMIT_Disabled
        )
    endif()
    if(WIN32 AND NOT _frsr_psi_build)
        target_compile_definitions(psi_vm PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
    target_link_libraries(frsr_roaring ${_frsr_scope} psi_vm)
    target_compile_definitions(frsr_roaring ${_frsr_scope} FRSR_ROARING_ENABLE_VM_VECTOR_SERIALIZATION=1)
endif()
