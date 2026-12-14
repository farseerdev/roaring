#pragma once

// One compile-time switch for each piece of machinery that the reference (CRoaring) has no counterpart of.
//
// A build with every switch off runs the plain forms the reference runs (the scalar merges, a plain allocator call
// for a word block, the decoder loops of bitset_util.c); a switch on adds one piece of machinery back. Each is a
// macro that defaults to 1 (on), set otherwise with -DFRSR_ROARING_ENABLE_<NAME>=0 or with the CMake cache variable of
// the same name; -DFRSR_ROARING_PLAIN=ON (CMake) turns every one off at once, and a switch that is given a value as
// well keeps it.
//
// A switch changes the code of the compiled bitmaps, so a program has to be built with the values of the library it
// links (library_configuration.hpp makes any other combination fail to link).
//
// The switches (the pieces of machinery the library has that the reference lacks):
//
//   VP2INTERSECT               the AVX-512 VP2INTERSECT array intersection and difference kernels and the cpuid probe for them
//                              (x86-64; they run on the CPUs that have the instruction and nowhere else)

#include <cstdint>

#ifndef FRSR_ROARING_ENABLE_VP2INTERSECT
#   define FRSR_ROARING_ENABLE_VP2INTERSECT 1
#endif

namespace frsr::roaring::detail {

// The switches as bits of one number, which library_configuration.hpp folds into the witness a program refers to.
struct machinery_switches {
    static constexpr std::uint32_t signature{
        ( ( FRSR_ROARING_ENABLE_VP2INTERSECT != 0 ? 1U : 0U ) << 0U )
    };
};

} // namespace frsr::roaring::detail
