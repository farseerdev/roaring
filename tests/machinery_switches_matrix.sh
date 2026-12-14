#!/usr/bin/env bash
# Builds and runs the tests with every machinery switch off (FRSR_ROARING_PLAIN, include/frsr/roaring/machinery_switches.hpp)
# and with each switch on alone on top of that, so that neither side of a switch is only ever compiled by the default build.
#
#   tests/machinery_switches_matrix.sh <build root> [extra cmake arguments...]
#
# MATRIX_CONFIGS=<names> limits the run to those configurations (plain, or a switch name as written in the header);
# MATRIX_JOBS sets the build parallelism. Extra arguments go to every configure (a compiler, a sanitizer, the object that
# defines boost::assertion_failed_msg: -DCMAKE_CXX_STANDARD_LIBRARIES=<object>). Exits non-zero when any build or test fails.
set -u

source_dir=$( cd "$( dirname "$0" )/.." && pwd )
build_root=${1:?usage: machinery_switches_matrix.sh <build root> [cmake arguments...]}
shift
mkdir -p "${build_root}"

# the switch names of machinery_switches.hpp, and the two that have macros of their own
switches="$( sed -n 's/^#ifndef FRSR_ROARING_ENABLE_\([A-Z0-9_]*\)$/\1/p' "${source_dir}/include/frsr/roaring/machinery_switches.hpp" ) NODE_SCAN COUNT_PREFETCH"
configs=( "plain|-DFRSR_ROARING_PLAIN=ON" )
for name in ${switches}; do
    configs+=( "${name}|-DFRSR_ROARING_PLAIN=ON -DFRSR_ROARING_ENABLE_${name}=ON" )
done

failed=()
for entry in "${configs[@]}"; do
    name=${entry%%|*}
    knobs=${entry#*|}
    if [ -n "${MATRIX_CONFIGS:-}" ] && [[ " ${MATRIX_CONFIGS} " != *" ${name} "* ]]; then
        continue
    fi
    dir=${build_root}/${name}
    echo "== ${name} ${knobs}"
    # shellcheck disable=SC2086
    if ! cmake --fresh -S "${source_dir}" -B "${dir}" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_FLAGS_RELWITHDEBINFO=-O2 \
            -DFRSR_ROARING_BUILD_TESTS=ON -DFRSR_ROARING_BUILD_BENCHMARKS=OFF ${knobs} "$@" > "${dir}.configure.log" 2>&1; then
        echo "   configure failed: ${dir}.configure.log"; failed+=( "${name}" ); continue
    fi
    if ! cmake --build "${dir}" --target frsr_roaring_tests -j "${MATRIX_JOBS:-8}" > "${dir}.build.log" 2>&1; then
        echo "   build failed: ${dir}.build.log"; failed+=( "${name}" ); continue
    fi
    tests=$( find "${dir}" \( -name 'frsr_roaring_tests' -o -name 'frsr_roaring_tests.exe' \) -type f | head -n 1 )
    if ! "${tests}" --gtest_brief=1 > "${dir}.tests.log" 2>&1; then
        echo "   tests failed: ${dir}.tests.log"; failed+=( "${name}" ); continue
    fi
    tail -n 2 "${dir}.tests.log" | sed 's/^/   /'
done

if [ ${#failed[@]} -ne 0 ]; then
    echo "FAILED: ${failed[*]}"
    exit 1
fi
echo "all configurations passed"
