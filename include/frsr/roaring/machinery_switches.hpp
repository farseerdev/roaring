#pragma once

// One compile-time switch for each piece of machinery that the reference (CRoaring) has no counterpart of.
//
// A build with every switch off runs the plain forms the reference runs (the scalar merges, a plain allocator call
// for a word block, the decoder loops of bitset_util.c); a switch on adds one piece of machinery back. Each is a
// macro that defaults to 1 (on; BRANCHLESS_RUN_LOOKUP defaults to 0), set otherwise with -DFRSR_ROARING_ENABLE_<NAME>=0
// (=1) or with the CMake cache variable of the same name; -DFRSR_ROARING_PLAIN=ON (CMake) turns every one off at once,
// and a switch that is given a value as well keeps it.
//
// A switch changes the code of the compiled bitmaps, so a program has to be built with the values of the library it
// links (library_configuration.hpp makes any other combination fail to link).
//
// The switches (the pieces of machinery the library has that the reference lacks):
//
//   VP2INTERSECT               the AVX-512 VP2INTERSECT array intersection and difference kernels and the cpuid probe for them
//                              (x86-64; they run on the CPUs that have the instruction and nowhere else)
//   SMALL_ARRAY_UNION          the one-merge AVX-512 union of two arrays of up to 32 values (x86-64, CPUs with AVX-512 VBMI2)
//   BARREN_STRETCH_SKIP        the AVX-512 bitset-to-array decoder passing over 64 empty words at a time
//   SPARSE_DECODE_STAGING      the AVX-512 sparse bitset-to-array decoder listing the words that hold a value 64 at a step,
//                              instead of testing eight words at a time as the reference does
//   NEON_ARRAY_INTERSECT       the AArch64 NEON array intersection (the sorted merge, its cardinality and its in-place form)
//   SPARE_WORD_BLOCKS          each thread keeping the 8 KB word blocks of freed bitsets for its next bitsets
//   MIMALLOC_BLOCK_COLOURING   the words of a bitset block starting at an offset chosen from the block's address (a build
//                              with mimalloc, FRSR_ROARING_HAS_MIMALLOC)
//   PAYLOAD_HEAP               container payloads coming from a mimalloc heap of the thread's own (a build that links mimalloc,
//                              FRSR_ROARING_HAS_MIMALLOC)
//   PDEP_SELECT                select_in_word (the ranked view) taking the BMI2 pdep instruction where the build has it
//   GALLOP_VECTOR_BLOCK        the AVX2 compare that settles the last 16 keys of a forward gallop
//   VPTEST_WORD_TESTS          the AVX2 VPTEST that asks whether four bitset words are all empty or all full
//   EQUAL_STRETCH_FOLLOW       the AVX-512 pass that follows a long stretch of equal bitset words a register at a time
//   U64_DECODERS               the AVX-512 decoders of a bitset into 64-bit values (the reference decodes 64-bit bitmaps through a
//                              32-bit scratch)
//   RUNS_FROM_SORTED           the AVX-512 conversion of sorted 16-bit values into runs
//   BRANCHLESS_RUN_LOOKUP      off by default: contains(), contains_bulk() and the frozen view's contains() without an order
//                              argument take their keys to be in random order and search a run container without a branch on a
//                              compare (lookup_order.hpp; a lookup can name its order in any build). The lookups the library makes
//                              itself, those of set operations included, do not change
//   BULK_ANSWER_RANGE          contains_bulk with a const_bulk_context keeping the range of keys its last answer holds for.
//                              Off, the type and the block search it shares with contains() stay; a call keeps the chunk only

#include <cstdint>

#ifndef FRSR_ROARING_ENABLE_VP2INTERSECT
#   define FRSR_ROARING_ENABLE_VP2INTERSECT 1
#endif
#ifndef FRSR_ROARING_ENABLE_SMALL_ARRAY_UNION
#   define FRSR_ROARING_ENABLE_SMALL_ARRAY_UNION 1
#endif
#ifndef FRSR_ROARING_ENABLE_BARREN_STRETCH_SKIP
#   define FRSR_ROARING_ENABLE_BARREN_STRETCH_SKIP 1
#endif
#ifndef FRSR_ROARING_ENABLE_SPARSE_DECODE_STAGING
#   define FRSR_ROARING_ENABLE_SPARSE_DECODE_STAGING 1
#endif
#ifndef FRSR_ROARING_ENABLE_NEON_ARRAY_INTERSECT
#   define FRSR_ROARING_ENABLE_NEON_ARRAY_INTERSECT 1
#endif
#ifndef FRSR_ROARING_ENABLE_SPARE_WORD_BLOCKS
#   define FRSR_ROARING_ENABLE_SPARE_WORD_BLOCKS 1
#endif
#ifndef FRSR_ROARING_ENABLE_MIMALLOC_BLOCK_COLOURING
#   define FRSR_ROARING_ENABLE_MIMALLOC_BLOCK_COLOURING 1
#endif
#ifndef FRSR_ROARING_ENABLE_PAYLOAD_HEAP
#   define FRSR_ROARING_ENABLE_PAYLOAD_HEAP 1
#endif
#ifndef FRSR_ROARING_ENABLE_PDEP_SELECT
#   define FRSR_ROARING_ENABLE_PDEP_SELECT 1
#endif
#ifndef FRSR_ROARING_ENABLE_GALLOP_VECTOR_BLOCK
#   define FRSR_ROARING_ENABLE_GALLOP_VECTOR_BLOCK 1
#endif
#ifndef FRSR_ROARING_ENABLE_VPTEST_WORD_TESTS
#   define FRSR_ROARING_ENABLE_VPTEST_WORD_TESTS 1
#endif
#ifndef FRSR_ROARING_ENABLE_EQUAL_STRETCH_FOLLOW
#   define FRSR_ROARING_ENABLE_EQUAL_STRETCH_FOLLOW 1
#endif
#ifndef FRSR_ROARING_ENABLE_U64_DECODERS
#   define FRSR_ROARING_ENABLE_U64_DECODERS 1
#endif
#ifndef FRSR_ROARING_ENABLE_RUNS_FROM_SORTED
#   define FRSR_ROARING_ENABLE_RUNS_FROM_SORTED 1
#endif
#ifndef FRSR_ROARING_ENABLE_BRANCHLESS_RUN_LOOKUP
#   define FRSR_ROARING_ENABLE_BRANCHLESS_RUN_LOOKUP 0
#endif
#ifndef FRSR_ROARING_ENABLE_BULK_ANSWER_RANGE
#   define FRSR_ROARING_ENABLE_BULK_ANSWER_RANGE 1
#endif

namespace frsr::roaring::detail {

// The switches as bits of one number, which library_configuration.hpp folds into the witness a program refers to.
struct machinery_switches {
    static constexpr std::uint32_t signature{
        ( ( FRSR_ROARING_ENABLE_VP2INTERSECT != 0 ? 1U : 0U ) << 0U ) |
        ( ( FRSR_ROARING_ENABLE_SMALL_ARRAY_UNION != 0 ? 1U : 0U ) << 1U ) |
        ( ( FRSR_ROARING_ENABLE_BARREN_STRETCH_SKIP != 0 ? 1U : 0U ) << 2U ) |
        ( ( FRSR_ROARING_ENABLE_SPARSE_DECODE_STAGING != 0 ? 1U : 0U ) << 3U ) |
        ( ( FRSR_ROARING_ENABLE_NEON_ARRAY_INTERSECT != 0 ? 1U : 0U ) << 4U ) |
        ( ( FRSR_ROARING_ENABLE_SPARE_WORD_BLOCKS != 0 ? 1U : 0U ) << 5U ) |
        ( ( FRSR_ROARING_ENABLE_MIMALLOC_BLOCK_COLOURING != 0 ? 1U : 0U ) << 6U ) |
        ( ( FRSR_ROARING_ENABLE_PAYLOAD_HEAP != 0 ? 1U : 0U ) << 7U ) |
        ( ( FRSR_ROARING_ENABLE_PDEP_SELECT != 0 ? 1U : 0U ) << 8U ) |
        ( ( FRSR_ROARING_ENABLE_GALLOP_VECTOR_BLOCK != 0 ? 1U : 0U ) << 9U ) |
        ( ( FRSR_ROARING_ENABLE_VPTEST_WORD_TESTS != 0 ? 1U : 0U ) << 10U ) |
        ( ( FRSR_ROARING_ENABLE_EQUAL_STRETCH_FOLLOW != 0 ? 1U : 0U ) << 11U ) |
        ( ( FRSR_ROARING_ENABLE_U64_DECODERS != 0 ? 1U : 0U ) << 12U ) |
        ( ( FRSR_ROARING_ENABLE_RUNS_FROM_SORTED != 0 ? 1U : 0U ) << 13U ) |
        ( ( FRSR_ROARING_ENABLE_BRANCHLESS_RUN_LOOKUP != 0 ? 1U : 0U ) << 15U ) |
        ( ( FRSR_ROARING_ENABLE_BULK_ANSWER_RANGE != 0 ? 1U : 0U ) << 16U )
    };
};

} // namespace frsr::roaring::detail
