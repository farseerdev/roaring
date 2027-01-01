#pragma once

// Compile-time configuration knobs for the container kernels.

#include <bit>
#include <cstddef>
#include <cstdint>

#include <frsr/roaring/machinery_switches.hpp>

// Whether the chunk key scans (the nodes of the wide-key tree and the flat table of 16-bit keys) use
// vector compares. FRSR_ROARING_PORTABLE_NODE_SCAN forces the portable scans on a target that has them.
#if defined( __AVX2__ ) && !defined( FRSR_ROARING_PORTABLE_NODE_SCAN )
#   define FRSR_ROARING_NODE_SCAN_AVX2 1
#   include <immintrin.h>
#else
#   define FRSR_ROARING_NODE_SCAN_AVX2 0
#endif

// A C++26 compiler may fill an automatic variable that has no initializer (GCC 16 does, with zeros, unless told otherwise). A block
// that is large or sits on a hot path, and is written before it is read, is declared with this so that it is not filled first.
// (GCC 16 implements [[indeterminate]] but __has_cpp_attribute( indeterminate ) is 0 there, so its version is asked as well.)
#if __has_cpp_attribute( indeterminate ) || ( defined( __GNUC__ ) && !defined( __clang__ ) && __GNUC__ >= 16 )
#   define FRSR_ROARING_INDETERMINATE [[ indeterminate ]]
#else
#   define FRSR_ROARING_INDETERMINATE
#endif

namespace frsr::roaring::detail {

// Inline storage size for small array containers: covers the typical sparse
// chunk size without heap allocation. Arrays beyond this size spill to heap.
// Keep SBO intentionally small: CRoaring keeps array/run payloads heap-backed
// with near-zero default capacity; shrinking SBO reduces container_variant size
// and chunk-vector move/copy cost in sparse binary-op hot paths.
// Equal-terms benchmarking knob (default OFF - never ship it on). The reference
// implementation has no small-buffer optimization at any level, so with this set
// the library gives up its own: container payloads always spill and the combine
// scratch becomes a plain heap vector. Used to measure whether this library beats
// the reference on the reference's own terms, before any SBO advantage is added
// back on top.
#ifndef FRSR_ROARING_NO_SBO
#   define FRSR_ROARING_NO_SBO 0
#endif

inline constexpr std::uint32_t array_sbo_size{ 8 };

// How many handles ahead the walk of a copy of a table of containers (taking a count on each shared payload) and the walk
// that lets a table go (giving the counts back) start fetching the count of a payload, which sits at the head of the
// payload, on a cache line of its own (0: none). A table of a thousand large payloads has its counts spread over a
// thousand lines, which the walk otherwise meets one cache miss at a time; the reference keeps the counts of its shared
// containers together in small records. Where a count is a locked instruction on x86-64 it waits for the fetches issued
// before it, so the fetching ahead gains nothing there and is off; on AArch64 the count is an atomic that does not.
#ifndef FRSR_ROARING_COUNT_PREFETCH_DISTANCE
#   if defined( __aarch64__ ) || defined( _M_ARM64 )
#       define FRSR_ROARING_COUNT_PREFETCH_DISTANCE 8
#   else
#       define FRSR_ROARING_COUNT_PREFETCH_DISTANCE 0
#   endif
#endif
inline constexpr std::uint32_t count_prefetch_distance{ FRSR_ROARING_COUNT_PREFETCH_DISTANCE };

// Lazy in-place K-way union (bulk_or_inplace): an array∪array fold whose summed
// cardinality is at or below this bound merges in place; above it the accumulator
// becomes a bitset and every later operand is scattered into it. The reference's
// in-place lazy union (with bitsetconversion, the way this library's consumer
// always called it) converts on the FIRST fold whatever the size. That is the
// right form as soon as the accumulator actually grows — 16 operands of 32
// elements measured 2.4x the reference when merged as arrays — but it turns a
// chunk whose union stays tiny into an 8 KB bitset for nothing, and a 64-way
// union of 4-element chunks measured 4x slower converted than merged (the
// reference pays the same). The bound keeps the merge only where a fold cannot
// have grown the accumulator past a few cache lines.
#ifndef FRSR_ROARING_LAZY_UNION_ARRAY_BOUND
#   define FRSR_ROARING_LAZY_UNION_ARRAY_BOUND 64
#endif
inline constexpr std::size_t lazy_union_array_bound{ FRSR_ROARING_LAZY_UNION_ARRAY_BOUND };

// Bytes of output a long run of a run container is written at a time (container_decode_into): a block of this length with
// the last block laid over the end of the one before it, every vector of a block being the block's first value broadcast
// plus a constant vector. 512 is sixteen 32-byte vectors, as many as GCC unrolls completely; on x86-64 that is the form
// the reference's loop comes out as under clang, and it saves one instruction in three of the counted loop's. With 0 a run
// is written by the counted loop alone (the vectorised running index vector), which is the form for AArch64: there the
// counted loop already takes the time the reference does, and the blocks took a fifth longer.
#ifndef FRSR_ROARING_RUN_DECODE_BLOCK_BYTES
#   if defined( __x86_64__ ) || defined( _M_X64 )
#       define FRSR_ROARING_RUN_DECODE_BLOCK_BYTES 512
#   else
#       define FRSR_ROARING_RUN_DECODE_BLOCK_BYTES 0
#   endif
#endif
inline constexpr std::size_t run_decode_block_bytes{ FRSR_ROARING_RUN_DECODE_BLOCK_BYTES };

// Lazy in-place K-way exclusive-or (bulk_xor_intermediate): an array against an array whose summed cardinality is
// at or below this bound is merged as arrays; above it the accumulator becomes a bitset, which every later
// operand flips bits in.
// [croaring-ref] deps/croaring/src/containers/perfparameters.h:ARRAY_LAZY_LOWERBOUND
inline constexpr std::size_t lazy_xor_array_bound{ 1024 };

// Two sorted arrays this many times apart in length are crossed by searching the longer one for each value of the
// shorter one instead of walking both in step: the array intersection and the sorted batch removed from an array (a
// batch of adjacent values, the usual removal, loses at a lower ratio).
// [croaring-ref] deps/croaring/src/containers/array.c:array_container_intersection (`const int threshold = 64;`)
inline constexpr std::size_t kSkewedIntersectRatioThreshold{ 64 };

// The scalar array merges (union, difference, symmetric difference from the start; these and the intersection once
// fewer than four values remain on one side) place each value of one side in the other by galloping, instead of
// stepping through both, when that side is this many times shorter (array_ops.hpp, union_sorted_scalar and its
// siblings; a longer pair's intersection is decided earlier, by kSkewedIntersectRatioThreshold); the
// sorted batch added to an array, and with it the scalar in-place array union, likewise.
// [croaring-ref] deps/croaring/include/roaring/array_util.h:CROARING_SKEWED_MERGE_RATIO
inline constexpr std::size_t kSkewedMergeRatio{ 8 };

// The test whether two sorted arrays share a value looks the shorter one up in the longer one when that is more than this
// many times longer. The test has no vector kernel, so the search pays from a lower ratio than in the intersection; in an
// array of up to 16 values a few steps find the place of one value sooner than the call to the search.
inline constexpr std::size_t kSkewedIntersectsRatio{ 16 };

// The vectorized array union and symmetric difference move several values per cycle, so they give way to the
// galloping scalar merge only when the sides differ by more than this.
// [croaring-ref] deps/croaring/include/roaring/array_util.h:CROARING_SKEWED_VECTOR_MERGE_RATIO
inline constexpr std::size_t kSkewedVectorMergeRatio{ 32 };

// The vectorized array difference gives way to the galloping scalar merge when the sides differ by more than this.
// [croaring-ref] deps/croaring/src/containers/array.c:array_container_andnot (`card_min * 128 < card_max`)
inline constexpr std::size_t kSkewedVectorDifferenceRatio{ 128 };

// Whether `shorter` is more than `ratio` times shorter than `longer`.
// [croaring-ref] deps/croaring/include/roaring/array_util.h:croaring_skewed_sizes
[[nodiscard]] constexpr bool shorter_by( std::size_t const ratio, std::size_t const shorter, std::size_t const longer ) noexcept {
    return shorter * ratio < longer;
}

// Whether either of two lengths is more than `ratio` times the other.
[[nodiscard]] constexpr bool lengths_apart( std::size_t const ratio, std::size_t const x, std::size_t const y ) noexcept {
    return shorter_by( ratio, x, y ) || shorter_by( ratio, y, x );
}

// Two arrays of similar sizes that together hold fewer values than this are merged without a test for galloping: what one
// side has left when the other runs out is too little to be worth it.
inline constexpr std::size_t kSkewedMergeMinTotal{ 64 };

// Whether a scalar array merge takes its galloping form. The many merges of small arrays of similar sizes run a form
// compiled without the galloping branches. The first test spares arrays of a few values each the others: unless one of them
// is empty, two arrays with so few values in all cannot be more than kSkewedMergeRatio times apart.
[[nodiscard]] constexpr bool merge_may_gallop( std::size_t const x, std::size_t const y ) noexcept {
    if ( x + y <= kSkewedMergeRatio + 1U ) [[likely]] { return false; }
    return x + y >= kSkewedMergeMinTotal || lengths_apart( kSkewedMergeRatio, x, y );
}

// Whether the scalar array merges take blocks of equal values that follow each other in an inner loop of their own instead
// of going back to the start of the merge loop after each. On Apple cores (the only AArch64 ones measured) two arrays that
// share most of their values merge in a half to two thirds of the time this way. On x86-64 it gains nothing, and with g++ the
// difference of two sparse arrays took 4 % longer.
#if defined( __aarch64__ ) || defined( _M_ARM64 )
inline constexpr bool kEqualBlocksInOwnLoop{ true };
#else
inline constexpr bool kEqualBlocksInOwnLoop{ false };
#endif

// Route array ∩ array through the SSE4.2 cmpestrm vectorized kernel
// (intersect_array_array_sse42, array_ops.hpp) instead of the scalar two-pointer merge.
//
// The kernel is a faithful port of CRoaring's intersect_vector16 — PCMPESTRM/PCMPISTRM
// match-finding + the portable subscript-shuffle compaction (clang lowers it to a single
// pshufb; no _mm_shuffle_epi8 needed). It is correct (covered by the crosscheck) but
// DEFAULT OFF: on a small-operand apples-to-apples bench it produced zero gain,
// because small array set-ops are per-call-overhead-bound, not kernel-bound — at
// that size CRoaring wins via a leaner per-call path (ra + inline result write),
// not its SIMD kernel, so a faster merge is masked by frsr's chunk_entry/variant/
// get_if overhead. x86-only; a NEON twin would be a separate kernel.
//
// An earlier measurement pass found a net loss on a very-large, heavily-sparse
// synthetic set-ops shape and the flag shipped off. A later differential perf
// pass on a downstream workload proved that shape unrepresentative: the real
// workload issues a large volume of array-intersect operations with a mid-size,
// moderately-skewed operand profile (below the binary-search gate, so it rides
// this path), and the scalar merge loop alone was a large fraction of that
// workload's self time. Enabling the kernel gave a large win on x86, closing a
// meaningful chunk of the gap to CRoaring on that path. The MidSkewIntersect
// bench family (bitmap_bench.cpp) pins that shape; the sparse-overlap loss
// remains real but that shape resolves via the skewed binary-search path in
// practice. x86-only gate (__SSE4_2__); AArch64 keeps the scalar merge.
inline constexpr bool kSimdArrayIntersect{ true };

// AArch64 twin of kSimdArrayIntersect: route array ∩ array through the NEON
// block-merge kernel (intersect_array_array_neon, array_ops.hpp) instead of the
// scalar two-pointer merge. CRoaring has NO NEON counterpart (its ARM builds run
// the scalar merge), so unlike the x86 kernel this is not parity-chasing — it is
// a straight attempt to beat the scalar merge on the same downstream-dominant
// mid-skew shape. Match-finding costs more than PCMPESTRM (8x CMEQ
// broadcast-compare + ADDV mask fold per block), so the win margin is
// narrower than on x86; gated separately to allow an Apple-Silicon-measured
// verdict.
// FRSR_ROARING_ENABLE_NEON_ARRAY_INTERSECT (machinery_switches.hpp) switches it, with the cardinality and in-place
// forms that go with it; off, an AArch64 build runs the scalar merge as the reference does.
#if defined( __ARM_NEON ) && defined( __aarch64__ ) && FRSR_ROARING_ENABLE_NEON_ARRAY_INTERSECT
#   define FRSR_ROARING_NEON_ARRAY_INTERSECT 1
#else
#   define FRSR_ROARING_NEON_ARRAY_INTERSECT 0
#endif

// The result of a bitset AND of two bitmaps that holds few values: an array of c values takes 2 c bytes, the bitset 8 KB.
// FRSR_ROARING_AND_DEMOTES_SPARSE_BITSETS is the largest cardinality of a materializing AND (`a & b`) result that is turned
// into an array; 0 keeps the bitset, 1 stands for the array limit (4096, the reference's rule), the default is 256: a result
// of so few values is an array of at most 512 bytes in place of 8 KB, and the bands measured pay nothing for it. The AND is the
// same fused pass either way (AND, store, popcount in one go); only when its result is that small is the bitset, still in
// the cache, read once more and turned into an array, so a dense result pays nothing for the option.
// FRSR_ROARING_AND_INPLACE_DEMOTES_SPARSE_BITSETS is the same limit for the in-place AND (`a &= b`), whose accumulator then
// continues as an array.
#ifndef FRSR_ROARING_AND_DEMOTES_SPARSE_BITSETS
#   define FRSR_ROARING_AND_DEMOTES_SPARSE_BITSETS 256
#endif
#ifndef FRSR_ROARING_AND_INPLACE_DEMOTES_SPARSE_BITSETS
#   define FRSR_ROARING_AND_INPLACE_DEMOTES_SPARSE_BITSETS 0
#endif
inline constexpr std::size_t kAndDemoteLimit       { FRSR_ROARING_AND_DEMOTES_SPARSE_BITSETS         == 1 ? 4096 : FRSR_ROARING_AND_DEMOTES_SPARSE_BITSETS         };
inline constexpr std::size_t kAndInplaceDemoteLimit{ FRSR_ROARING_AND_INPLACE_DEMOTES_SPARSE_BITSETS == 1 ? 4096 : FRSR_ROARING_AND_INPLACE_DEMOTES_SPARSE_BITSETS };

// andnot_many_in_place and and_any_in_place (src/union_of_many.hpp): so many array values and runs that several operands hold
// for one chunk are sorted and applied as one container.
inline constexpr std::size_t union_of_many_gathered_entries{ 32 };
// What the ways to apply more than those cost, in units of the time in which the bit of one array value is set in a block:
inline constexpr std::size_t union_of_many_block_cost { 160 };   // one pass over the words of a block
inline constexpr std::size_t union_of_many_search_cost{  20 };   // finding a value in a container that is not a bitset

// How many of the 8 KB word blocks of bitset containers each thread keeps, instead of freeing them, for the
// bitsets it makes next (spare_word_block, container_handle.hpp). An operation that makes a bitmap of bitset
// containers and drops it again, over and over, then takes its blocks from here and stays out of the
// allocator, whose path for a block of this size is long: mimalloc puts about six blocks of 10 KB on a page, so
// the results of an operation with more chunks than that spill onto a page that the free of the results empties
// and gives back, every time. The blocks are the ones the thread used last, so they are still in its cache.
// They are taken in the order they were kept, so the chunks of an operation that repeats get the same blocks
// as the last time, in the same order: taken the other way round, the blocks swap places with the operands
// every other operation, which cost about a tenth more cache line fills in the difference operations.
// A bitmap of more chunks than this takes the rest from the allocator as before. The price is at most this
// many blocks held back per thread, released when the thread ends. A power of two.
#ifndef FRSR_ROARING_SPARE_WORD_BLOCKS
#   define FRSR_ROARING_SPARE_WORD_BLOCKS 8
#endif
// FRSR_ROARING_ENABLE_SPARE_WORD_BLOCKS=0 (machinery_switches.hpp) removes the ring: every block goes to the allocator.
#if FRSR_ROARING_ENABLE_SPARE_WORD_BLOCKS
inline constexpr std::uint32_t spare_word_blocks{ FRSR_ROARING_SPARE_WORD_BLOCKS };
static_assert( std::has_single_bit( spare_word_blocks ), "a power of two: the blocks wait in a ring" );
#else
inline constexpr std::uint32_t spare_word_blocks{ 0 };
#endif

// The chunk table of a bitmap with wide (64-bit) keys is a B+ tree; once it holds this many chunks and
// the chunk keys are spread evenly enough, a flat directory indexed by the high bits of the key takes
// the place of the inner levels (chunk_tree.hpp, "the leaf directory"). Measured against the tree from
// a few hundred to a few thousand chunks: lookups of ascending keys are 40% faster, scattered inserts
// and erases 20-30% faster from about two thousand chunks on, lookups of random keys within 15% either
// way and building by appends 4-8% slower; below about a thousand chunks the tree is as fast to read
// and faster to build. Overridable so a test can put every table of a few
// dozen chunks on the directory.
#ifndef FRSR_ROARING_CHUNK_DIRECTORY_MIN_ENTRIES
#   define FRSR_ROARING_CHUNK_DIRECTORY_MIN_ENTRIES 1024
#endif
inline constexpr std::uint64_t chunk_directory_min_entries{ FRSR_ROARING_CHUNK_DIRECTORY_MIN_ENTRIES };

// The directory is given up (the tree is rebuilt over the same leaves) when more than this many leaves
// end in one of its buckets, which is what bounds the leaf chain a lookup walks from its bucket. On
// evenly spread keys a limit of 3, 6 or 12 measures the same; the limit only decides how much local
// crowding a directory tolerates before the tree is the better index.
#ifndef FRSR_ROARING_CHUNK_DIRECTORY_PILE_LIMIT
#   define FRSR_ROARING_CHUNK_DIRECTORY_PILE_LIMIT 6
#endif
inline constexpr unsigned chunk_directory_pile_limit{ FRSR_ROARING_CHUNK_DIRECTORY_PILE_LIMIT };

} // namespace frsr::roaring::detail
