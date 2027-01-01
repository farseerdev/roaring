#pragma once

#include <frsr/roaring/containers.hpp>
#include <frsr/roaring/hw_info.hpp>
#include <frsr/roaring/sorted_search.hpp>
#include <frsr/roaring/tuning.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif
#if defined( __ARM_NEON ) && defined( __aarch64__ )
#include <arm_neon.h>
#endif

namespace frsr::roaring::detail {

#if defined( __SSE4_2__ ) || ( defined( __ARM_NEON ) && defined( __aarch64__ ) )
// Lane-compaction table for the SIMD array intersection: table[mask] holds the
// byte-index shuffle control (PSHUFB on x86, TBL on AArch64) compacting the uint16
// lanes named by the set bits of an 8-bit match mask to the front (remaining lanes
// zeroed via the 0x80 high bit — out-of-range for TBL, MSB-set for PSHUFB, both
// yield zero).
// The CRoaring shuffle_mask16 table verbatim — applied with an explicit
// _mm_shuffle_epi8: the earlier portable subscript-shuffle formulation
// (p[k] = va[idx[k]] over a uint16 index table) was NOT pattern-matched to pshufb
// by clang 22 in the LTO build; it lowered to 8 scalar movzwl+vpinsrw per vector
// and dominated the kernel's cycles (measured via profiler annotation on a downstream workload).
// Aligned to a cache line: with a byte alignment a build can place the table so that one 16-byte
// control load in four straddles two lines (the reference's table sits on a 4 KB boundary).
alignas( 64 ) inline constexpr std::array<std::array<std::uint8_t, 16>, 256> array_intersect_compact_table{ []{
    std::array<std::array<std::uint8_t, 16>, 256> table{};
    for ( unsigned mask{ 0 }; mask < 256U; ++mask ) {
        unsigned pos{ 0 };
        for ( unsigned lane{ 0 }; lane < 8U; ++lane ) {
            if ( mask & ( 1U << lane ) ) {
                table[ mask ][ 2 * pos     ] = static_cast<std::uint8_t>( 2 * lane );
                table[ mask ][ 2 * pos + 1 ] = static_cast<std::uint8_t>( 2 * lane + 1 );
                ++pos;
            }
        }
        for ( ; pos < 8U; ++pos ) {
            table[ mask ][ 2 * pos     ] = 0x80;
            table[ mask ][ 2 * pos + 1 ] = 0x80;
        }
    }
    return table;
}() };
#endif  // __SSE4_2__ || AArch64 NEON

#if defined( __SSE4_2__ )
// The shuffle control for the lanes named by the set bits of `row`. GCC folds the plain load into
// the shuffle's memory operand, saving an instruction per block; Clang keeps the lddqu form: with
// the load folded it was slower in the array intersections at some code positions.
[[ gnu::always_inline ]] inline __m128i compact_control( std::uint64_t const row ) noexcept {
    auto const * const control{ reinterpret_cast<__m128i const *>( array_intersect_compact_table[ row ].data() ) };
#if defined( __clang__ )
    return _mm_lddqu_si128( control );
#else
    return _mm_loadu_si128( control );
#endif
}

// SSE4.2 sorted-array intersection — a port of CRoaring's intersect_vector16. Match
// finding uses PCMPESTRM/PCMPISTRM ("equal any" over 8 uint16 vs 8 uint16); the matched
// lanes of A are compacted to the front with the portable subscript-shuffle and stored,
// then the block with the smaller maximum is advanced (a SIMD merge). Each store writes
// a full 8-lane vector, so `out` must have at least min(sa, sb) + 8 slots of capacity.
// [croaring-ref] deps/croaring/src/array_util.c:intersect_vector16
// Both sides must fill at least one 8-lane block or the kernel's vector loop is
// skipped entirely (sta = (sa/vl)*vl == 0) and only its scalar tail runs — while
// the caller has already paid the over-allocation that tail does not need. See
// the dispatch in combine_array_array_into.
inline constexpr std::size_t sse42_intersect_min_side{ 8 };

[[ gnu::hot ]] inline std::size_t intersect_array_array_sse42(
    std::uint16_t const * const a, std::size_t const sa,
    std::uint16_t const * const b, std::size_t const sb,
    std::uint16_t       * const out
) noexcept {
    constexpr std::size_t vl{ 8 };
    std::size_t const sta{ ( sa / vl ) * vl };
    std::size_t const stb{ ( sb / vl ) * vl };
    std::size_t ia{ 0 }, ib{ 0 }, count{ 0 };

    // Compact the matched lanes of `va_raw` (per the 8-bit mask `r`) to the front and
    // store them; advance the running count by the match population.
    // One 64-bit copy of the mask feeds both the table index and the population count, so the
    // mask is moved out of the vector register once.
    auto const compact_store{ [ & ]( __m128i const va_raw, int const r ) {
        std::uint64_t const row{ static_cast<std::uint32_t>( r ) };
        __m128i const p{ _mm_shuffle_epi8( va_raw, compact_control( row ) ) };
        _mm_storeu_si128( reinterpret_cast<__m128i *>( out + count ), p );
        count += static_cast<std::size_t>( std::popcount( row ) );
    } };

    if ( ia < sta && ib < stb ) {
        __m128i va{ _mm_lddqu_si128( reinterpret_cast<__m128i const *>( a + ia ) ) };
        __m128i vb{ _mm_lddqu_si128( reinterpret_cast<__m128i const *>( b + ib ) ) };
        // PCMPISTRM treats a zero element as a string terminator, so while either current
        // block contains a 0 use the explicit-length PCMPESTRM.
        while ( a[ ia ] == 0 || b[ ib ] == 0 ) {
            __m128i const res{ _mm_cmpestrm( vb, vl, va, vl, _SIDD_UWORD_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_BIT_MASK ) };
            compact_store( va, _mm_extract_epi32( res, 0 ) );
            std::uint16_t const amax{ a[ ia + vl - 1 ] };
            std::uint16_t const bmax{ b[ ib + vl - 1 ] };
            if ( amax <= bmax ) {
                ia += vl;
                if ( ia == sta ) { break; }
                va = _mm_lddqu_si128( reinterpret_cast<__m128i const *>( a + ia ) );
            }
            if ( bmax <= amax ) {
                ib += vl;
                if ( ib == stb ) { break; }
                vb = _mm_lddqu_si128( reinterpret_cast<__m128i const *>( b + ib ) );
            }
        }
        // No zeros remain in either current block — use the faster PCMPISTRM.
        if ( ia < sta && ib < stb ) {
            while ( true ) {
                __m128i const res{ _mm_cmpistrm( vb, va, _SIDD_UWORD_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_BIT_MASK ) };
                compact_store( va, _mm_extract_epi32( res, 0 ) );
                std::uint16_t const amax{ a[ ia + vl - 1 ] };
                std::uint16_t const bmax{ b[ ib + vl - 1 ] };
                if ( amax <= bmax ) {
                    ia += vl;
                    if ( ia == sta ) { break; }
                    va = _mm_lddqu_si128( reinterpret_cast<__m128i const *>( a + ia ) );
                }
                if ( bmax <= amax ) {
                    ib += vl;
                    if ( ib == stb ) { break; }
                    vb = _mm_lddqu_si128( reinterpret_cast<__m128i const *>( b + ib ) );
                }
            }
        }
    }
    // Scalar tail for the sub-vector remainders of each array.
    while ( ia < sa && ib < sb ) {
        std::uint16_t const av{ a[ ia ] };
        std::uint16_t const bv{ b[ ib ] };
        if ( av < bv ) {
            ++ia;
        } else if ( bv < av ) {
            ++ib;
        } else {
            out[ count++ ] = av;
            ++ia;
            ++ib;
        }
    }
    return count;
}

// SSE4.2 sorted-array difference a \ b — a port of CRoaring's difference_vector16 in the
// shape of the intersection kernel above. PCMPISTRM ("equal any", 8 uint16 vs 8 uint16)
// marks the lanes of the current A block that occur in the current B block; the marks
// accumulate while B advances under that block, and once no further B value can match it
// (a_max <= b_max) the UNMARKED lanes are compacted to the front and stored. Each store
// writes a full 8-lane vector, but never past sa (see the caller), so `out` needs sa slots.
// Zeros: PCMPISTRM treats a zero lane as a terminator, and sorted input can hold a zero
// only at position 0 — so, as the reference does, that one element is settled up front
// and the loop runs the implicit-length compare throughout. B's sub-vector remainder is
// applied to the last pending A block through a zero-padded, explicit-length compare.
// [croaring-ref] deps/croaring/src/array_util.c:difference_vector16
[[ gnu::hot ]] inline std::size_t difference_array_array_sse42(
    std::uint16_t const * const a, std::size_t const sa,
    std::uint16_t const * const b, std::size_t const sb,
    std::uint16_t       * const out
) noexcept {
    constexpr std::size_t vl{ 8 };
    constexpr int flags{ _SIDD_UWORD_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_BIT_MASK };
    if ( sa == 0 ) { return 0; }
    if ( sb == 0 ) {
        std::memcpy( out, a, sa * sizeof( *a ) );
        return sa;
    }
    std::size_t ia{ 0 }, ib{ 0 }, count{ 0 };
    if ( a[ 0 ] == 0 || b[ 0 ] == 0 ) {
        if      ( a[ 0 ] == 0 && b[ 0 ] == 0 ) { ++ia; ++ib; }
        else if ( a[ 0 ] == 0 )                { out[ count++ ] = 0; ++ia; }
        else                                   { ++ib; }
    }
    std::size_t const sta{ ia + ( ( sa - ia ) / vl ) * vl };
    std::size_t const stb{ ib + ( ( sb - ib ) / vl ) * vl };

    // Keep (compact + store) the lanes of `va_raw` whose bit in `keep` is set.
    auto const compact_store{ [ & ]( __m128i const va_raw, unsigned const keep ) {
        _mm_storeu_si128( reinterpret_cast<__m128i *>( out + count ), _mm_shuffle_epi8( va_raw, compact_control( keep ) ) );
        count += static_cast<std::size_t>( std::popcount( keep ) );
    } };
    auto const unmarked{ []( __m128i const found ) {
        return static_cast<unsigned>( _mm_extract_epi32( found, 0 ) ^ 0xFF ) & 0xFFU;
    } };

    if ( ia < sta && ib < stb ) {
        __m128i found{ _mm_setzero_si128() };
        // The same steps in two shapes, because neither is good with both compilers: with GCC the first one is slower for
        // two arrays of thousands of values that share half of them, and with clang the second one is slower for arrays
        // that share few. Both have one loop with one way back to its top: clang aligns such a loop, and drops the
        // alignment when several branches lead back.
#if defined( __clang__ )
        // B's block stays in registers while A moves on; the end of A is tested at the bottom.
        __m128i vb{ _mm_lddqu_si128( reinterpret_cast<__m128i const *>( b + ib ) ) };
        std::uint16_t bmax{ b[ ib + vl - 1 ] };
        FRSR_ROARING_LOOP_ALIGN do {
            __m128i const va{ _mm_lddqu_si128( reinterpret_cast<__m128i const *>( a + ia ) ) };
            std::uint16_t const amax{ a[ ia + vl - 1 ] };
            found = _mm_or_si128( found, _mm_cmpistrm( vb, va, flags ) );
            if ( amax <= bmax ) {
                compact_store( va, unmarked( found ) );
                ia += vl;
                found = _mm_setzero_si128();
            }
            if ( bmax <= amax ) {
                ib += vl;
                if ( ib == stb ) { break; }
                vb   = _mm_lddqu_si128( reinterpret_cast<__m128i const *>( b + ib ) );
                bmax = b[ ib + vl - 1 ];
            }
        } while ( ia != sta );
#else
        // A's block stays in a register while B moves on; the end of B is tested at the bottom.
        __m128i va{ _mm_lddqu_si128( reinterpret_cast<__m128i const *>( a + ia ) ) };
        do {
            __m128i const vb{ _mm_lddqu_si128( reinterpret_cast<__m128i const *>( b + ib ) ) };
            found = _mm_or_si128( found, _mm_cmpistrm( vb, va, flags ) );
            std::uint16_t const amax{ a[ ia + vl - 1 ] };
            std::uint16_t const bmax{ b[ ib + vl - 1 ] };
            if ( amax <= bmax ) {
                compact_store( va, unmarked( found ) );
                ia += vl;
                if ( ia == sta ) { break; }
                found = _mm_setzero_si128();
                va = _mm_lddqu_si128( reinterpret_cast<__m128i const *>( a + ia ) );
            }
            if ( bmax <= amax ) { ib += vl; }
        } while ( ib != stb );
#endif
        if ( ia < sta ) {
            // B's vector blocks ran out under the current A block: finish that block
            // against B's remainder, zero-padded, with the true length made explicit.
            alignas( 16 ) std::uint16_t tail[ vl ]{};
            std::memcpy( tail, b + ib, ( sb - ib ) * sizeof( *b ) );
            __m128i const va_last{ _mm_lddqu_si128( reinterpret_cast<__m128i const *>( a + ia ) ) };
            __m128i const vb_last{ _mm_load_si128( reinterpret_cast<__m128i const *>( tail ) ) };
            found = _mm_or_si128( found, _mm_cmpestrm( vb_last, static_cast<int>( sb - ib ), va_last, vl, flags ) );
            compact_store( va_last, unmarked( found ) );
            ia += vl;
        }
    }
    // Scalar tail for the sub-vector remainders, then whatever is left of A survives.
    while ( ia < sa && ib < sb ) {
        std::uint16_t const av{ a[ ia ] };
        std::uint16_t const bv{ b[ ib ] };
        if ( av < bv ) {
            out[ count++ ] = av;
            ++ia;
        } else if ( bv < av ) {
            ++ib;
        } else {
            ++ia;
            ++ib;
        }
    }
    if ( ia < sa ) {
        std::memcpy( out + count, a + ia, ( sa - ia ) * sizeof( *a ) );
        count += sa - ia;
    }
    return count;
}

// The SSE4.2 intersection with the result written over the front of `a`: no buffer for the result is needed. A full
// vector stored to a[count] could land on values of `a` that are still to be read, so the matches go to a buffer of two
// vectors first and are written to a[count] once the reading has moved past them.
// [croaring-ref] deps/croaring/src/array_util.c:intersect_vector16_inplace
[[ gnu::hot ]] inline std::size_t intersect_array_array_inplace_sse42(
    std::uint16_t       * const a, std::size_t const sa,
    std::uint16_t const * const b, std::size_t const sb
) noexcept {
    constexpr std::size_t vl{ 8 };
    std::size_t const sta{ ( sa / vl ) * vl };
    std::size_t const stb{ ( sb / vl ) * vl };
    std::size_t ia{ 0 }, ib{ 0 }, count{ 0 };

    if ( ia < sta && ib < stb ) {
        alignas( 16 ) std::uint16_t tmp[ 2 * vl ]{};
        std::size_t tmp_count{ 0 };

        // Stage the matched lanes of `va_raw` (per the 8-bit mask `r`) into the tmp buffer.
        auto const compact_stage{ [ & ]( __m128i const va_raw, int const r ) {
            __m128i const ctrl{ _mm_lddqu_si128( reinterpret_cast<__m128i const *>( array_intersect_compact_table[ static_cast<unsigned>( r ) ].data() ) ) };
            __m128i const p{ _mm_shuffle_epi8( va_raw, ctrl ) };
            _mm_storeu_si128( reinterpret_cast<__m128i *>( tmp + tmp_count ), p );
            tmp_count += static_cast<std::size_t>( std::popcount( static_cast<unsigned>( r ) ) );
        } };
        // Flush the first vector of staged matches to a[count] — only called right
        // after `ia` advanced past a[count + vl), so the store cannot clobber
        // unconsumed input.
        auto const flush{ [ & ] {
            _mm_storeu_si128( reinterpret_cast<__m128i *>( a + count ), _mm_lddqu_si128( reinterpret_cast<__m128i const *>( tmp ) ) );
            _mm_storeu_si128( reinterpret_cast<__m128i *>( tmp ), _mm_setzero_si128() );
            count += tmp_count;
            tmp_count = 0;
        } };

        __m128i va{ _mm_lddqu_si128( reinterpret_cast<__m128i const *>( a + ia ) ) };
        __m128i vb{ _mm_lddqu_si128( reinterpret_cast<__m128i const *>( b + ib ) ) };
        // PCMPISTRM treats a zero element as a string terminator, so while either current
        // block contains a 0 use the explicit-length PCMPESTRM.
        while ( a[ ia ] == 0 || b[ ib ] == 0 ) {
            __m128i const res{ _mm_cmpestrm( vb, vl, va, vl, _SIDD_UWORD_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_BIT_MASK ) };
            compact_stage( va, _mm_extract_epi32( res, 0 ) );
            std::uint16_t const amax{ a[ ia + vl - 1 ] };
            std::uint16_t const bmax{ b[ ib + vl - 1 ] };
            if ( amax <= bmax ) {
                ia += vl;
                flush();
                if ( ia == sta ) { break; }
                va = _mm_lddqu_si128( reinterpret_cast<__m128i const *>( a + ia ) );
            }
            if ( bmax <= amax ) {
                ib += vl;
                if ( ib == stb ) { break; }
                vb = _mm_lddqu_si128( reinterpret_cast<__m128i const *>( b + ib ) );
            }
        }
        // No zeros remain in either current block — use the faster PCMPISTRM.
        if ( ia < sta && ib < stb ) {
            while ( true ) {
                __m128i const res{ _mm_cmpistrm( vb, va, _SIDD_UWORD_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_BIT_MASK ) };
                compact_stage( va, _mm_extract_epi32( res, 0 ) );
                std::uint16_t const amax{ a[ ia + vl - 1 ] };
                std::uint16_t const bmax{ b[ ib + vl - 1 ] };
                if ( amax <= bmax ) {
                    ia += vl;
                    flush();
                    if ( ia == sta ) { break; }
                    va = _mm_lddqu_si128( reinterpret_cast<__m128i const *>( a + ia ) );
                }
                if ( bmax <= amax ) {
                    ib += vl;
                    if ( ib == stb ) { break; }
                    vb = _mm_lddqu_si128( reinterpret_cast<__m128i const *>( b + ib ) );
                }
            }
        }
        // Drain any still-staged matches scalar-wise (tmp_count <= vl) and skip the
        // consumed prefix of the current block: those lanes were already matched
        // against the exhausted region of b. [croaring-ref] same tail handling.
        for ( std::size_t i{ 0 }; i < tmp_count; ++i ) {
            a[ count++ ] = tmp[ i ];
        }
        ia += tmp_count;
    }
    // Scalar tail for the sub-vector remainders of each array.
    while ( ia < sa && ib < sb ) {
        std::uint16_t const av{ a[ ia ] };
        std::uint16_t const bv{ b[ ib ] };
        if ( av < bv ) {
            ++ia;
        } else if ( bv < av ) {
            ++ib;
        } else {
            a[ count++ ] = av;
            ++ia;
            ++ib;
        }
    }
    return count;
}
#endif  // __SSE4_2__

#if FRSR_ROARING_NEON_ARRAY_INTERSECT
// The values one array holds below the other's first value share nothing with it: the blocks of the two start at the
// first value of one at or above the first of the other. The start is that very value, not the block edge below it,
// so that arrays that hold the same values here (the usual overlap of two runs of consecutive values) meet block
// to block, which the kernels below take in one compare (the reference's equal-four-values step).
// [croaring-ref] deps/croaring/src/array_util.c:intersect_uint16
[[ gnu::always_inline ]] inline void skip_below_other_neon(
    std::uint16_t const * const a, std::size_t const sa, std::size_t & ia,
    std::uint16_t const * const b, std::size_t const sb, std::size_t & ib
) noexcept {
    if ( a[ 0 ] < b[ 0 ] ) {
        ia = static_cast<std::size_t>( std::lower_bound( a, a + sa, b[ 0 ] ) - a );
    } else if ( b[ 0 ] < a[ 0 ] ) {
        ib = static_cast<std::size_t>( std::lower_bound( b, b + sb, a[ 0 ] ) - b );
    }
}

// Whether two blocks hold the same eight values. The empty statement keeps the compare behind the test of the ends of the
// blocks that guards it: without it the compiler does the compare for every pair of blocks, ahead of that test.
[[ gnu::always_inline ]] inline bool same_block_neon( uint16x8_t x, uint16x8_t const y ) noexcept {
    asm volatile( "" : "+w"( x ) );
    return vminvq_u16( vceqq_u16( x, y ) ) == 0xFFFFU;
}

// AArch64 NEON sorted-array intersection — the same block-merge structure as the
// SSE4.2 kernel above, with the two ISA-specific pieces reformulated (CRoaring has
// no NEON twin of intersect_vector16; ARM falls back to scalar there):
//  - match finding: NEON has no PCMPESTRM "equal any", so each block of A is
//    compared against all 8 broadcast lanes of B (8x CMEQ + OR tree) and the
//    per-lane 0xFFFF results are folded to an 8-bit scalar mask by ANDing with a
//    {1,2,4,...,128} weight vector and horizontally adding (ADDV);
//  - compaction: TBL (vqtbl1q_u8) with the shared shuffle-control table — an
//    out-of-range 0x80 index yields zero, matching PSHUFB's MSB convention.
// No zero-terminator special-casing is needed (that is a PCMPISTRM artifact), so a
// single loop suffices. Blocks that hold the same eight values (arrays of consecutive values meet this way) are taken
// whole, without the compare of every lane of the one against every lane of the other. Same contract: each store
// writes a full 8-lane vector, so `out` needs min(sa, sb) + 8 slots of capacity.
[[ gnu::hot ]] inline std::size_t intersect_array_array_neon(
    std::uint16_t const * const a, std::size_t const sa,
    std::uint16_t const * const b, std::size_t const sb,
    std::uint16_t       * const out
) noexcept {
    constexpr std::size_t vl{ 8 };
    std::size_t ia{ 0 }, ib{ 0 }, count{ 0 };

    if ( sa >= vl && sb >= vl ) {
        skip_below_other_neon( a, sa, ia, b, sb, ib );
    }
    if ( ia + vl <= sa && ib + vl <= sb ) {
        uint16x8_t const lane_bits{ 1, 2, 4, 8, 16, 32, 64, 128 };
        uint16x8_t va{ vld1q_u16( a + ia ) };
        uint16x8_t vb{ vld1q_u16( b + ib ) };
        while ( true ) {
            // Blocks of the same eight values: all of them are in the intersection and both blocks are done. (The ends of the
            // blocks are compared first, which costs next to nothing where the blocks differ.)
            std::uint16_t const amax{ a[ ia + vl - 1 ] };
            std::uint16_t const bmax{ b[ ib + vl - 1 ] };
            if ( amax == bmax && same_block_neon( va, vb ) ) {
                vst1q_u16( out + count, va );
                count += vl;
                ia += vl;
                ib += vl;
                if ( ia + vl > sa || ib + vl > sb ) { break; }
                va = vld1q_u16( a + ia );
                vb = vld1q_u16( b + ib );
                continue;
            }
            uint16x8_t m{                vceqq_u16( va, vdupq_laneq_u16( vb, 0 ) )   };
            m = vorrq_u16( m, vorrq_u16( vceqq_u16( va, vdupq_laneq_u16( vb, 1 ) ),
                                         vceqq_u16( va, vdupq_laneq_u16( vb, 2 ) ) ) );
            m = vorrq_u16( m, vorrq_u16( vceqq_u16( va, vdupq_laneq_u16( vb, 3 ) ),
                                         vceqq_u16( va, vdupq_laneq_u16( vb, 4 ) ) ) );
            m = vorrq_u16( m, vorrq_u16( vceqq_u16( va, vdupq_laneq_u16( vb, 5 ) ),
                                         vceqq_u16( va, vdupq_laneq_u16( vb, 6 ) ) ) );
            m = vorrq_u16( m,            vceqq_u16( va, vdupq_laneq_u16( vb, 7 ) )   );
            unsigned const r{ vaddvq_u16( vandq_u16( m, lane_bits ) ) };
            uint8x16_t const ctrl{ vld1q_u8( array_intersect_compact_table[ r ].data() ) };
            uint8x16_t const p{ vqtbl1q_u8( vreinterpretq_u8_u16( va ), ctrl ) };
            vst1q_u8( reinterpret_cast<std::uint8_t *>( out + count ), p );
            count += static_cast<std::size_t>( std::popcount( r ) );
            if ( amax <= bmax ) {
                ia += vl;
                if ( ia + vl > sa ) { break; }
                va = vld1q_u16( a + ia );
            }
            if ( bmax <= amax ) {
                ib += vl;
                if ( ib + vl > sb ) { break; }
                vb = vld1q_u16( b + ib );
            }
        }
    }
    // Scalar tail for the sub-vector remainders of each array.
    while ( ia < sa && ib < sb ) {
        std::uint16_t const av{ a[ ia ] };
        std::uint16_t const bv{ b[ ib ] };
        if ( av < bv ) {
            ++ia;
        } else if ( bv < av ) {
            ++ib;
        } else {
            out[ count++ ] = av;
            ++ia;
            ++ib;
        }
    }
    return count;
}

// How many values two sorted arrays share: the kernel above with the stores replaced by a count of the matching
// lanes.
[[ gnu::hot ]] inline std::size_t intersect_cardinality_array_array_neon(
    std::uint16_t const * const a, std::size_t const sa,
    std::uint16_t const * const b, std::size_t const sb
) noexcept {
    constexpr std::size_t vl{ 8 };
    std::size_t ia{ 0 }, ib{ 0 }, count{ 0 };

    if ( sa >= vl && sb >= vl ) {
        skip_below_other_neon( a, sa, ia, b, sb, ib );
    }
    if ( ia + vl <= sa && ib + vl <= sb ) {
        uint16x8_t va{ vld1q_u16( a + ia ) };
        uint16x8_t vb{ vld1q_u16( b + ib ) };
        while ( true ) {
            // Blocks of the same eight values: all of them are in the intersection and both blocks are done. (The ends of the
            // blocks are compared first, which costs next to nothing where the blocks differ.)
            std::uint16_t const amax{ a[ ia + vl - 1 ] };
            std::uint16_t const bmax{ b[ ib + vl - 1 ] };
            if ( amax == bmax && same_block_neon( va, vb ) ) {
                count += vl;
                ia += vl;
                ib += vl;
                if ( ia + vl > sa || ib + vl > sb ) { break; }
                va = vld1q_u16( a + ia );
                vb = vld1q_u16( b + ib );
                continue;
            }
            uint16x8_t m{                vceqq_u16( va, vdupq_laneq_u16( vb, 0 ) )   };
            m = vorrq_u16( m, vorrq_u16( vceqq_u16( va, vdupq_laneq_u16( vb, 1 ) ),
                                         vceqq_u16( va, vdupq_laneq_u16( vb, 2 ) ) ) );
            m = vorrq_u16( m, vorrq_u16( vceqq_u16( va, vdupq_laneq_u16( vb, 3 ) ),
                                         vceqq_u16( va, vdupq_laneq_u16( vb, 4 ) ) ) );
            m = vorrq_u16( m, vorrq_u16( vceqq_u16( va, vdupq_laneq_u16( vb, 5 ) ),
                                         vceqq_u16( va, vdupq_laneq_u16( vb, 6 ) ) ) );
            m = vorrq_u16( m,            vceqq_u16( va, vdupq_laneq_u16( vb, 7 ) )   );
            count += vaddvq_u16( vshrq_n_u16( m, 15 ) );
            if ( amax <= bmax ) {
                ia += vl;
                if ( ia + vl > sa ) { break; }
                va = vld1q_u16( a + ia );
            }
            if ( bmax <= amax ) {
                ib += vl;
                if ( ib + vl > sb ) { break; }
                vb = vld1q_u16( b + ib );
            }
        }
    }
    while ( ia < sa && ib < sb ) {
        std::uint16_t const av{ a[ ia ] };
        std::uint16_t const bv{ b[ ib ] };
        count += av == bv;
        ia += av <= bv;
        ib += bv <= av;
    }
    return count;
}

// In-place NEON intersection — same staged-flush discipline as the SSE4.2
// in-place kernel above (see intersect_array_array_inplace_sse42): matches are
// compacted into a 2-vector on-stack buffer and flushed to a[count] only after
// the read cursor has advanced past the flush window, so the result overwrites
// `a` itself with no separate result buffer.
[[ gnu::hot ]] inline std::size_t intersect_array_array_inplace_neon(
    std::uint16_t       * const a, std::size_t const sa,
    std::uint16_t const * const b, std::size_t const sb
) noexcept {
    constexpr std::size_t vl{ 8 };
    std::size_t ia{ 0 }, ib{ 0 }, count{ 0 };

    if ( sa >= vl && sb >= vl ) {
        skip_below_other_neon( a, sa, ia, b, sb, ib );
    }
    if ( ia + vl <= sa && ib + vl <= sb ) {
        alignas( 16 ) std::uint16_t tmp[ 2 * vl ]{};
        std::size_t tmp_count{ 0 };
        uint16x8_t const lane_bits{ 1, 2, 4, 8, 16, 32, 64, 128 };
        uint16x8_t va{ vld1q_u16( a + ia ) };
        uint16x8_t vb{ vld1q_u16( b + ib ) };
        while ( true ) {
            // Blocks of the same eight values: all of them are in the intersection and both blocks are done. (The ends of the
            // blocks are compared first, which costs next to nothing where the blocks differ.) Nothing is staged: a value of
            // this block of a that matched an earlier block of b would lie below this block of b.
            std::uint16_t const amax{ a[ ia + vl - 1 ] };
            std::uint16_t const bmax{ b[ ib + vl - 1 ] };
            if ( amax == bmax && same_block_neon( va, vb ) ) {
                assert( tmp_count == 0 );
                vst1q_u16( a + count, va );   // count <= ia: the values past this block, not yet read, are not touched
                count += vl;
                ia += vl;
                ib += vl;
                if ( ia + vl > sa || ib + vl > sb ) { break; }
                va = vld1q_u16( a + ia );
                vb = vld1q_u16( b + ib );
                continue;
            }
            uint16x8_t m{                vceqq_u16( va, vdupq_laneq_u16( vb, 0 ) )   };
            m = vorrq_u16( m, vorrq_u16( vceqq_u16( va, vdupq_laneq_u16( vb, 1 ) ),
                                         vceqq_u16( va, vdupq_laneq_u16( vb, 2 ) ) ) );
            m = vorrq_u16( m, vorrq_u16( vceqq_u16( va, vdupq_laneq_u16( vb, 3 ) ),
                                         vceqq_u16( va, vdupq_laneq_u16( vb, 4 ) ) ) );
            m = vorrq_u16( m, vorrq_u16( vceqq_u16( va, vdupq_laneq_u16( vb, 5 ) ),
                                         vceqq_u16( va, vdupq_laneq_u16( vb, 6 ) ) ) );
            m = vorrq_u16( m,            vceqq_u16( va, vdupq_laneq_u16( vb, 7 ) )   );
            unsigned const r{ vaddvq_u16( vandq_u16( m, lane_bits ) ) };
            uint8x16_t const ctrl{ vld1q_u8( array_intersect_compact_table[ r ].data() ) };
            uint8x16_t const p{ vqtbl1q_u8( vreinterpretq_u8_u16( va ), ctrl ) };
            vst1q_u8( reinterpret_cast<std::uint8_t *>( tmp + tmp_count ), p );
            tmp_count += static_cast<std::size_t>( std::popcount( r ) );
            if ( amax <= bmax ) {
                ia += vl;
                vst1q_u16( a + count, vld1q_u16( tmp ) );
                vst1q_u16( tmp, vdupq_n_u16( 0 ) );
                count += tmp_count;
                tmp_count = 0;
                if ( ia + vl > sa ) { break; }
                va = vld1q_u16( a + ia );
            }
            if ( bmax <= amax ) {
                ib += vl;
                if ( ib + vl > sb ) { break; }
                vb = vld1q_u16( b + ib );
            }
        }
        for ( std::size_t i{ 0 }; i < tmp_count; ++i ) {
            a[ count++ ] = tmp[ i ];
        }
        ia += tmp_count;
    }
    // Scalar tail for the sub-vector remainders of each array.
    while ( ia < sa && ib < sb ) {
        std::uint16_t const av{ a[ ia ] };
        std::uint16_t const bv{ b[ ib ] };
        if ( av < bv ) {
            ++ia;
        } else if ( bv < av ) {
            ++ib;
        } else {
            a[ count++ ] = av;
            ++ia;
            ++ib;
        }
    }
    return count;
}
#endif  // AArch64 NEON

// Exponential (galloping) forward search: first index in [lo, hi) whose key is >= limit (Greater == false) or > limit
// (Greater == true). Up to four probes settle a skip of up to three elements with predictable compares; a longer skip
// costs O(log skip).
//
// The elements need not be bare keys: `key_of` projects the compared key out of an element (the run
// lists are searched by their end), so the run kernels share this search rather than carry their own.
struct identity_key {
    template <typename T>
    [[nodiscard]] constexpr T const & operator()( T const & value ) const noexcept { return value; }
};

// The key of a run in a sorted run list: its inclusive end, as `Key`.
template <typename Key>
struct run_end_key {
    template <typename Run>
    [[nodiscard]] constexpr Key operator()( Run const & run ) const noexcept { return static_cast<Key>( run.end ); }
};

// How the window the doubling leaves is settled. `halvings` halves it a fixed number of times with conditional
// moves: no probe is mispredicted, each waits for the one before. `bisection` branches on every probe: probes that
// fall into a pattern (evenly spread runs, an array crossed at a steady pace) are predicted and overlap.
enum class gallop_tail : std::uint8_t { halvings, bisection };

// How the search opens. `linear3` settles a skip of up to three elements with predictable compares before it starts
// doubling (the reference's advanceUntil); `none` doubles from the first probe (the reference's croaring_gallop_uint16),
// for callers whose skips are mostly long, where the three compares are three wasted probes.
enum class gallop_head : std::uint8_t { none, linear3 };

// The head of the skewed array merges' search. The reference doubles from the first probe, which saves the three
// compares on x86-64; on AArch64 the merges of 128 values into 2000 or 3500 ran up to a tenth slower that way, and the
// merge loop of two like-sized arrays, which shares the inlined search, ran by half as long again, so there the
// merges keep the three-probe head.
#if defined( __aarch64__ ) || defined( _M_ARM64 )
inline constexpr gallop_head skewed_merge_gallop_head{ gallop_head::linear3 };
#else
inline constexpr gallop_head skewed_merge_gallop_head{ gallop_head::none };
#endif

template <bool Greater, gallop_tail Tail, gallop_head Head, typename Element, typename Key, typename KeyOf>
[[nodiscard]] [[gnu::always_inline]] inline std::size_t gallop_forward_settling(
    Element const * const keys, std::size_t lo, std::size_t const hi, Key const limit, KeyOf const key_of
) noexcept {
    auto const below{ [ key_of ]( Element const & element, Key const lim ) noexcept {
        auto const key{ key_of( element ) };
        return Greater ? key <= lim : key < lim;
    } };
    if ( lo == hi || !below( keys[ lo ], limit ) ) {
        return lo;
    }
    if constexpr ( Head == gallop_head::linear3 ) {
        // A skip of up to three elements settles with predictable compares and no search: the dominant
        // outcome when the key sequence and the limits interleave closely (short runs against an array).
        // [croaring-ref] deps/croaring/include/roaring/array_util.h:advanceUntil
        for ( std::size_t offset{ 1 }; offset <= 3; ++offset ) {
            if ( lo + offset >= hi || !below( keys[ lo + offset ], limit ) ) {
                return lo + offset;
            }
        }
        lo += 3;
    }
    // [croaring-ref] deps/croaring/src/array_util.c:croaring_gallop_uint16
    std::size_t step{ 1 };
    while ( lo + step < hi && below( keys[ lo + step ], limit ) ) {
        lo += step;
        step <<= 1U;
    }
    // keys[lo] is below the limit; the first key that is not lies in (lo, lo + step], or at hi.
    auto const window_end{ std::min( lo + step, hi ) };
// A portable vector form was measured slower here; clang: llvm/llvm-project#251935.
#if defined( __AVX2__ ) && FRSR_ROARING_ENABLE_GALLOP_VECTOR_BLOCK
    if constexpr ( Tail == gallop_tail::halvings && std::is_same_v<Element, std::uint16_t> && std::is_same_v<Key, std::uint16_t> && std::is_same_v<KeyOf, identity_key> ) {
        // The window halves down to sixteen keys, and one compare of all sixteen counts those below the limit. The
        // sixteen keys after keys[lo] have to exist; the few windows at the very end of the array halve all the way.
        constexpr std::size_t block{ 16 };
        auto len{ window_end - lo };
        while ( len > block ) {
            auto const half{ len >> 1U };
            lo = select_unpredictable( below( keys[ lo + half ], limit ), lo + half, lo );
            len -= half;
        }
        if ( lo + block < hi ) [[likely]] {
            auto const window{ _mm256_loadu_si256( reinterpret_cast<__m256i const *>( keys + lo + 1 ) ) };
            auto const bound{ _mm256_set1_epi16( static_cast<short>( limit ) ) };
            // Two mask bits a key. Greater: set where the key is at or below the limit. Otherwise: set where it is at or above.
            auto const mask{ static_cast<std::uint32_t>( _mm256_movemask_epi8( _mm256_cmpeq_epi16( Greater ? _mm256_min_epu16( window, bound ) : _mm256_max_epu16( window, bound ), window ) ) ) };
            auto const below_count{ static_cast<std::size_t>( std::countr_zero( Greater ? ~mask : mask ) ) / 2 };
            return lo + 1 + below_count;
        }
        return first_not_below_in_window( lo, len, [ = ]( std::size_t const at ) noexcept { return below( keys[ at ], limit ); } );
    } else
#endif
    if constexpr ( Tail == gallop_tail::halvings ) {
        return first_not_below_in_window( lo, window_end - lo, [ = ]( std::size_t const at ) noexcept { return below( keys[ at ], limit ); } );
    } else {
        auto const * const found{ std::partition_point( keys + lo + 1, keys + window_end, [ = ]( Element const & element ) noexcept { return below( element, limit ); } ) };
        return static_cast<std::size_t>( found - keys );
    }
}

template <bool Greater, gallop_head Head = gallop_head::linear3, typename Element, typename Key, typename KeyOf = identity_key>
[[nodiscard]] [[gnu::always_inline]] inline std::size_t gallop_forward(
    Element const * const keys, std::size_t const lo, std::size_t const hi, Key const limit, KeyOf const key_of = {}
) noexcept {
    return gallop_forward_settling<Greater, gallop_tail::halvings, Head>( keys, lo, hi, limit, key_of );
}

template <bool Greater, typename Element, typename Key, typename KeyOf = identity_key>
[[nodiscard]] [[gnu::always_inline]] inline std::size_t gallop_forward_bisecting(
    Element const * const keys, std::size_t const lo, std::size_t const hi, Key const limit, KeyOf const key_of = {}
) noexcept {
    return gallop_forward_settling<Greater, gallop_tail::bisection, gallop_head::linear3>( keys, lo, hi, limit, key_of );
}

// Skewed sorted-array intersection: when one array is far smaller than the other
// (CRoaring's exact gate — small_size * 64 < large_size, see
// array_container_intersection in croaring/src/containers/array.c), binary-search
// each element of the smaller array in the (monotonically shrinking) remaining
// window of the larger array instead of running the linear two-pointer merge to
// completion. That merge is O(small + large) — every element of `large` gets at
// least one comparison even when almost none of it can possibly match — whereas
// this is O(small * log(large)): decisive when `small` is a handful of elements
// and `large` is a near-array_to_bitset_threshold-sized array container, which is
// common in real (non-uniform-random) roaring workloads with wide range-filter /
// narrow-selection intersections.
// [croaring-ref] deps/croaring/src/array_util.c:intersect_skewed_uint16
//
// The probes run four keys per iteration through an interleaved branch-free
// binary search (four independent halving chains in flight, hiding the load
// latency of each other's cache misses) instead of one serial
// std::lower_bound dependence chain per key.
// [croaring-ref] deps/croaring/src/array_util.c:binarySearch4
template <typename T>
[[ gnu::hot ]] inline void binary_search_4way(
    T const * const array, std::size_t const size,
    T const k0, T const k1, T const k2, T const k3,
    std::size_t & r0, std::size_t & r1, std::size_t & r2, std::size_t & r3
) noexcept {
    if ( size == 0 ) {
        r0 = r1 = r2 = r3 = 0;
        return;
    }
    auto const * base0{ array };
    auto const * base1{ array };
    auto const * base2{ array };
    auto const * base3{ array };
    auto n{ size };
    while ( n > 1 ) {
        auto const half{ n >> 1 };
        base0 = select_unpredictable( base0[ half ] < k0, base0 + half, base0 );
        base1 = select_unpredictable( base1[ half ] < k1, base1 + half, base1 );
        base2 = select_unpredictable( base2[ half ] < k2, base2 + half, base2 );
        base3 = select_unpredictable( base3[ half ] < k3, base3 + half, base3 );
        n -= half;
    }
    r0 = static_cast<std::size_t>( base0 - array ) + ( *base0 < k0 );
    r1 = static_cast<std::size_t>( base1 - array ) + ( *base1 < k1 );
    r2 = static_cast<std::size_t>( base2 - array ) + ( *base2 < k2 );
    r3 = static_cast<std::size_t>( base3 - array ) + ( *base3 < k3 );
}

// The same search for two keys.
// [croaring-ref] deps/croaring/src/array_util.c:binarySearch2
template <typename T>
[[ gnu::hot ]] inline void binary_search_2way(
    T const * const array, std::size_t const size,
    T const k0, T const k1,
    std::size_t & r0, std::size_t & r1
) noexcept {
    if ( size == 0 ) {
        r0 = r1 = 0;
        return;
    }
    auto const * base0{ array };
    auto const * base1{ array };
    auto n{ size };
    while ( n > 1 ) {
        auto const half{ n >> 1 };
        base0 = select_unpredictable( base0[ half ] < k0, base0 + half, base0 );
        base1 = select_unpredictable( base1[ half ] < k1, base1 + half, base1 );
        n -= half;
    }
    r0 = static_cast<std::size_t>( base0 - array ) + ( *base0 < k0 );
    r1 = static_cast<std::size_t>( base1 - array ) + ( *base1 < k1 );
}

template <typename T, typename OutVector>
[[ gnu::hot ]] inline std::size_t intersect_array_array_skewed_into(
    T const * const small, std::size_t const size_small,
    T const * const large, std::size_t const size_large,
    OutVector & result
) {
    resize_uninitialized( result, size_small );
    auto * out{ result.data() };
    std::size_t idx_l{ 0 };
    std::size_t idx_s{ 0 };
    while ( idx_s + 4 <= size_small && idx_l < size_large ) {
        auto const k0{ small[ idx_s + 0 ] };
        auto const k1{ small[ idx_s + 1 ] };
        auto const k2{ small[ idx_s + 2 ] };
        auto const k3{ small[ idx_s + 3 ] };
        std::size_t r0, r1, r2, r3;
        auto const * const window{ large + idx_l };
        auto const window_size{ size_large - idx_l };
        binary_search_4way( window, window_size, k0, k1, k2, k3, r0, r1, r2, r3 );
        if ( r0 < window_size && window[ r0 ] == k0 ) { *out++ = k0; }
        if ( r1 < window_size && window[ r1 ] == k1 ) { *out++ = k1; }
        if ( r2 < window_size && window[ r2 ] == k2 ) { *out++ = k2; }
        if ( r3 < window_size && window[ r3 ] == k3 ) { *out++ = k3; }
        idx_l += r3 + ( r3 < window_size && window[ r3 ] == k3 );
        idx_s += 4;
    }
    if ( idx_s + 2 <= size_small && idx_l < size_large ) {
        auto const k0{ small[ idx_s + 0 ] };
        auto const k1{ small[ idx_s + 1 ] };
        std::size_t r0, r1;
        auto const * const window{ large + idx_l };
        auto const window_size{ size_large - idx_l };
        binary_search_2way( window, window_size, k0, k1, r0, r1 );
        if ( r0 < window_size && window[ r0 ] == k0 ) { *out++ = k0; }
        if ( r1 < window_size && window[ r1 ] == k1 ) { *out++ = k1; }
        idx_l += r1 + ( r1 < window_size && window[ r1 ] == k1 );
        idx_s += 2;
    }
    for ( ; idx_s < size_small && idx_l < size_large; ++idx_s ) {
        auto const value{ small[ idx_s ] };
        idx_l = gallop_forward<false>( large, idx_l, size_large, value );
        if ( idx_l < size_large && large[ idx_l ] == value ) {
            *out++ = value;
            ++idx_l;
        }
    }
    auto const count{ static_cast<std::size_t>( out - result.data() ) };
    result.resize( static_cast<std::uint32_t>( count ) );
    return count;
}

#if FRSR_ROARING_VP2
// Sorted-array intersection through AVX-512 VP2INTERSECT. Same merge skeleton as
// intersect_array_array_sse42 — compare the two current blocks, emit the matches,
// advance whichever block has the smaller maximum — with two differences:
//
//   * the block is 16 lanes instead of 8, and
//   * the all-pairs compare is ONE instruction (vp2intersectd) instead of PCMPISTRM,
//     which is what makes the wider block pay. uint16 has no vp2intersect form, so
//     each block is zero-extended to 16 uint32, intersected, compressed, and narrowed
//     back — three cheap shuffles around the one compare.
//
// Store contract, as in the SSE kernel but wider: the compress-store writes a FULL
// 16-lane (32-byte) vector, so `out` needs min(sa, sb) + 16 slots of capacity.
//
// No zero-terminator special case: unlike PCMPISTRM, vp2intersect gives a value 0 no
// special meaning, so the SSE kernel's two-phase PCMPESTRM/PCMPISTRM dance is simply
// absent here.
//
// Measured on Zen 5 against the SSE4.2 kernel it replaces: 2.2-2.5x from 16 elements
// upward, and 2.8x SLOWER at 8 — hence intersect_min_side, mirroring
// x86_v4::union_min_side.
namespace x86_vp2 {

// Both operands must fill at least one 16-lane block, or the kernel is all setup and
// the scalar tail does the work anyway. Measured crossover, not a guess.
inline constexpr std::size_t intersect_min_side{ 16 };

FRSR_ROARING_VP2_KERNEL
inline std::size_t intersect_sorted_uint16(
    std::uint16_t const * const a, std::size_t const sa,
    std::uint16_t const * const b, std::size_t const sb,
    std::uint16_t       * const out
) noexcept {
    constexpr std::size_t vl{ 16 };
    std::size_t const sta{ ( sa / vl ) * vl };
    std::size_t const stb{ ( sb / vl ) * vl };
    std::size_t ia{ 0 }, ib{ 0 }, count{ 0 };

    while ( ia < sta && ib < stb ) {
        __m512i const va{ _mm512_cvtepu16_epi32( _mm256_loadu_si256( reinterpret_cast<__m256i const *>( a + ia ) ) ) };
        __m512i const vb{ _mm512_cvtepu16_epi32( _mm256_loadu_si256( reinterpret_cast<__m256i const *>( b + ib ) ) ) };
        __mmask16 ma, mb;
        _mm512_2intersect_epi32( va, vb, &ma, &mb );
        _mm256_storeu_si256(
            reinterpret_cast<__m256i *>( out + count ),
            _mm512_cvtepi32_epi16( _mm512_maskz_compress_epi32( ma, va ) )
        );
        count += static_cast<std::size_t>( std::popcount( static_cast<unsigned>( ma ) ) );
        std::uint16_t const amax{ a[ ia + vl - 1 ] };
        std::uint16_t const bmax{ b[ ib + vl - 1 ] };
        if ( amax <= bmax ) { ia += vl; }
        if ( bmax <= amax ) { ib += vl; }
    }
    // Scalar tail for the sub-block remainders. Safe to resume at (ia, ib) with no
    // carried state: an intersection emits its matches as it finds them, so unlike a
    // difference there is never a pending block whose marks would be lost here.
    while ( ia < sa && ib < sb ) {
        std::uint16_t const av{ a[ ia ] };
        std::uint16_t const bv{ b[ ib ] };
        if ( av < bv ) {
            ++ia;
        } else if ( bv < av ) {
            ++ib;
        } else {
            out[ count++ ] = av;
            ++ia;
            ++ib;
        }
    }
    return count;
}

// The values of `a` that `b` does not hold, the reference's vector difference at twice its width. A block of 16
// values of `a` meets the blocks of `b` one after another and gathers the lanes that find their value there; once
// no later value of `b` can reach it (its last value is at or below the last of the `b` block) the lanes that
// found none are stored and the next block is taken. The last block of a side is padded with a value above the
// 16-bit range, which finds nothing but padding, so there is no scalar tail. A whole block of `a` is stored as a
// whole vector, which ends at or before the end of that block, and a partial one under a mask: `out` needs sa
// slots and may be `a` itself.
// [croaring-ref] deps/croaring/src/array_util.c:difference_vector16
FRSR_ROARING_VP2_KERNEL
inline std::size_t difference_sorted_uint16(
    std::uint16_t const * const a, std::size_t const sa,
    std::uint16_t const * const b, std::size_t const sb,
    std::uint16_t       * const out
) noexcept {
    constexpr std::size_t vl{ 16 };
    auto const beyond{ _mm512_set1_epi32( 0x1'0000 ) };
    std::size_t ia{ 0 }, ib{ 0 }, count{ 0 };
    auto lanes_a{ static_cast<__mmask16>( _bzhi_u32( 0xFFFFU, static_cast<unsigned>( std::min( sa, vl ) ) ) ) };
    auto lanes_b{ static_cast<__mmask16>( _bzhi_u32( 0xFFFFU, static_cast<unsigned>( std::min( sb, vl ) ) ) ) };
    __m512i va{ _mm512_mask_cvtepu16_epi32( beyond, lanes_a, _mm256_maskz_loadu_epi16( lanes_a, a ) ) };
    __m512i vb{ _mm512_mask_cvtepu16_epi32( beyond, lanes_b, _mm256_maskz_loadu_epi16( lanes_b, b ) ) };
    __mmask16 found{ 0 };
    while ( true ) {
        __mmask16 ma, mb;
        _mm512_2intersect_epi32( va, vb, &ma, &mb );
        found = static_cast<__mmask16>( found | ma );
        std::uint16_t const amax{ a[ std::min( ia + vl, sa ) - 1 ] };
        std::uint16_t const bmax{ b[ std::min( ib + vl, sb ) - 1 ] };
        if ( amax <= bmax ) {
            auto const keep{ static_cast<__mmask16>( ~found & lanes_a ) };
            auto const kept{ _mm512_cvtepi32_epi16( _mm512_maskz_compress_epi32( keep, va ) ) };
            if ( ia + vl <= sa ) [[ likely ]] {
                _mm256_storeu_si256( reinterpret_cast<__m256i *>( out + count ), kept );
            } else {
                _mm256_mask_storeu_epi16( out + count, lanes_a, kept );
            }
            count += static_cast<std::size_t>( std::popcount( static_cast<unsigned>( keep ) ) );
            ia    += vl;
            if ( ia >= sa ) {
                return count;
            }
            found   = 0;
            lanes_a = static_cast<__mmask16>( _bzhi_u32( 0xFFFFU, static_cast<unsigned>( std::min( sa - ia, vl ) ) ) );
            va      = _mm512_mask_cvtepu16_epi32( beyond, lanes_a, _mm256_maskz_loadu_epi16( lanes_a, a + ia ) );
        }
        if ( bmax <= amax ) {
            ib += vl;
            if ( ib >= sb ) {
                break;
            }
            lanes_b = static_cast<__mmask16>( _bzhi_u32( 0xFFFFU, static_cast<unsigned>( std::min( sb - ib, vl ) ) ) );
            vb      = _mm512_mask_cvtepu16_epi32( beyond, lanes_b, _mm256_maskz_loadu_epi16( lanes_b, b + ib ) );
        }
    }
    // `b` is through: the block of `a` it was meeting keeps the lanes that found nothing, and the rest of `a` stays
    auto const keep{ static_cast<__mmask16>( ~found & lanes_a ) };
    _mm256_mask_storeu_epi16( out + count, lanes_a, _mm512_cvtepi32_epi16( _mm512_maskz_compress_epi32( keep, va ) ) );
    count += static_cast<std::size_t>( std::popcount( static_cast<unsigned>( keep ) ) );
    ia    += std::min( sa - ia, vl );
    std::memmove( out + count, a + ia, ( sa - ia ) * sizeof( *a ) );
    return count + ( sa - ia );
}

} // namespace x86_vp2
#endif // FRSR_ROARING_VP2

// A tail copy: both pointers may be null for an empty tail, which memmove does not allow. In an in-place merge the values
// up to the first change are already where they belong.
template <typename T>
[[ gnu::always_inline ]] inline void move_tail( T * const to, T const * const from, std::size_t const count ) noexcept {
    if ( count != 0 && to != from ) { std::memmove( to, from, count * sizeof( T ) ); }
}

template <typename T>
[[ gnu::always_inline ]] inline bool equal_blocks4( T const * const a, T const * const b ) noexcept {
    return std::memcmp( a, b, 4 * sizeof( T ) ) == 0;
}

// Whether four values remain on each side of a merge and the next four are equal.
template <typename T>
[[ gnu::always_inline ]] inline bool equal_block_follows(
    T const * const a, std::size_t const i, std::size_t const sa,
    T const * const b, std::size_t const j, std::size_t const sb
) noexcept {
    return i + 4 <= sa && j + 4 <= sb && equal_blocks4( a + i, b + j );
}

// What a merge that keeps the long side's values does with a value of the short side: the union writes it, the
// symmetric difference writes it when the long side lacks it, the long side minus the short one never writes it.
enum class short_value_kept : std::uint8_t { always, when_absent, never };

// The skewed form of a merge that keeps the long side's values. The long side's values below the next short-side
// value move as one block. Every write lands at out[ k ] with k at most the values read from both sides, so `out`
// may start `ss` or more values before `large`, or `sl` or more values before `small` (the two in-place union
// layouts); it may be `large` itself only when no short-side value is written (short_value_kept::never, the in-place
// difference).
// [croaring-ref] deps/croaring/src/array_util.c:union_skewed_uint16, xor_skewed_uint16, difference_skewed_small_a2_uint16
template <short_value_kept Kept, typename T>
[[ gnu::hot ]] inline std::size_t merge_skewed_keeping_long(
    T const * const small, std::size_t const ss,
    T const * const large, std::size_t const sl,
    T * const out
) noexcept {
    std::size_t j{ 0 };
    std::size_t k{ 0 };
    for ( std::size_t i{ 0 }; i < ss; ++i ) {
        auto const value{ small[ i ] };
        auto const at{ gallop_forward<false, skewed_merge_gallop_head>( large, j, sl, value ) };
        move_tail( out + k, large + j, at - j );
        k += at - j;
        auto const held{ at < sl && large[ at ] == value };
        j = at + held;
        if constexpr ( Kept == short_value_kept::always ) {
            out[ k++ ] = value;
        } else if constexpr ( Kept == short_value_kept::when_absent ) {
            out[ k ] = value;
            k += !held;
        }
    }
    move_tail( out + k, large + j, sl - j );
    return k + ( sl - j );
}

// The skewed form of a merge that keeps only short-side values: those the long side holds (Held, the intersection)
// or lacks (the short side minus the long one). A write lands at or below the short side's read position, so `out`
// may be `small`; a write of a held value also lands at or below the long side's, so the intersection's `out` may
// be `large` instead.
// [croaring-ref] deps/croaring/src/array_util.c:intersect_tail_uint16, difference_skewed_small_a1_uint16
template <bool Held, bool CountOnly = false, typename T>
[[ gnu::hot ]] inline std::size_t filter_skewed_short(
    T const * const small, std::size_t const ss,
    T const * const large, std::size_t const sl,
    T * const out
) noexcept {
    static_assert( Held || !CountOnly );
    std::size_t j{ 0 };
    std::size_t k{ 0 };
    std::size_t i{ 0 };
    for ( ; i < ss && j < sl; ++i ) {
        auto const value{ small[ i ] };
        j = gallop_forward<false, skewed_merge_gallop_head>( large, j, sl, value );
        if ( ( j < sl && large[ j ] == value ) == Held ) {
            if constexpr ( !CountOnly ) { out[ k ] = value; }
            ++k;
        }
    }
    // Past the end of the long side every short-side value is absent from it.
    if constexpr ( !Held ) {
        move_tail( out + k, small + i, ss - i );
        k += ss - i;
    }
    return k;
}

// Whether a short sorted array and a long one share a value: each value of the short one is looked up in the long one
// by galloping on from the last one. A function of its own, so the walk in step beside it stays small.
// [croaring-ref] deps/croaring/src/array_util.c:intersect_skewed_uint16_nonempty
template <typename T>
[[ nodiscard, gnu::noinline ]] inline bool sorted_arrays_intersect_skewed(
    T const * const small, std::size_t const ss,
    T const * const large, std::size_t const sl
) noexcept {
    std::size_t j{ 0 };
    for ( std::size_t i{ 0 }; i < ss && j < sl; ++i ) {
        j = gallop_forward<false>( large, j, sl, small[ i ] );
        if ( j < sl && large[ j ] == small[ i ] ) {
            return true;
        }
    }
    return false;
}

// Whether two sorted arrays share a value. An array kSkewedIntersectsRatio times shorter than the other is looked up in it
// value by value (sorted_arrays_intersect_skewed); otherwise the two are walked in step, each side in a loop of its own that
// tests only its own end.
// [croaring-ref] deps/croaring/src/containers/array.c:array_container_intersect
// [croaring-ref] deps/croaring/src/array_util.c:intersect_uint16_nonempty
template <typename T>
[[ nodiscard, gnu::always_inline ]] inline bool sorted_arrays_intersect(
    T const * a, std::size_t const sa,
    T const * b, std::size_t const sb
) noexcept {
    if ( shorter_by( kSkewedIntersectsRatio, sa, sb ) ) {
        return sorted_arrays_intersect_skewed( a, sa, b, sb );
    }
    if ( shorter_by( kSkewedIntersectsRatio, sb, sa ) ) {
        return sorted_arrays_intersect_skewed( b, sb, a, sa );
    }
    if ( sa == 0 || sb == 0 ) {
        return false;
    }
    auto const * const a_end{ a + sa };
    auto const * const b_end{ b + sb };
    // [croaring-ref] deps/croaring/src/array_util.c:intersect_uint16_nonempty
    for ( ;; ) {
        while ( *a < *b ) {
        advance_a:
            if ( ++a == a_end ) {
                return false;
            }
        }
        while ( *b < *a ) {
            if ( ++b == b_end ) {
                return false;
            }
        }
        if ( *a == *b ) {
            return true;
        }
        // *a is below *b: the test the loop would open with is already decided
        goto advance_a;
    }
}

// Hybrid branchless scalar merges of two sorted arrays. A branch per value mispredicts about once per value
// on sets that interleave unpredictably, so while four values remain on each side the merge first looks for a
// block of four to handle at once (all below the other side's current value, or equal to the other side's next
// four), which is common and well predicted on clustered data; otherwise it takes four branchless steps. With
// kEqualBlocksInOwnLoop, equal blocks that follow each other are taken in an inner loop: the next block is then one
// taken branch away, whether or not the compiler gives each case its own copy of the end of the outer loop.
// The branchless steps carry a dependency from one value to the next, so they cost several cycles per value: when
// one side is kSkewedMergeRatio times shorter than the other, from the start (the intersection only for its tail) or
// once fewer than four values remain on one side, each value of the short side is instead placed in the long one by
// galloping, and the long side's values between two of them are handled as one block. merge_may_gallop() says which
// pairs run the form that can gallop.
// [croaring-ref] deps/croaring/src/array_util.c:intersect_uint16, union_uint16, difference_uint16, xor_uint16
// Every write goes to out[ k.. ] with k <= i, so `out` may be `a`, but not `b`. With CountOnly nothing is written
// (`out` is not read) and the result is the number of common values.
template <bool MayGallop, bool CountOnly = false, typename T>
[[ gnu::always_inline ]] inline std::size_t intersect_sorted_merge(
    T const * const a, std::size_t const sa,
    T const * const b, std::size_t const sb,
    T * const out
) noexcept {
    assert( CountOnly || out != b || a == b );
    std::size_t i{ 0 }, j{ 0 }, k{ 0 };
    // Arrays kSkewedIntersectRatioThreshold times apart take the skewed intersection before they get here, so, as in
    // the reference, only the tail below gallops.
    while ( i + 4 <= sa && j + 4 <= sb ) {
        if ( a[ i + 3 ] < b[ j ] ) {
            i += 4;
        } else if ( b[ j + 3 ] < a[ i ] ) {
            j += 4;
        } else if ( equal_blocks4( a + i, b + j ) ) {
            do {
                if constexpr ( !CountOnly ) { std::memmove( out + k, a + i, 4 * sizeof( T ) ); }
                k += 4;
                i += 4;
                j += 4;
            } while ( kEqualBlocksInOwnLoop && equal_block_follows( a, i, sa, b, j, sb ) );
        } else {
            for ( int step{ 0 }; step < 4; ++step ) {
                T const x{ a[ i ] }, y{ b[ j ] };
                if constexpr ( !CountOnly ) { out[ k ] = x; }
                k += ( x == y );
                i += ( x <= y );
                j += ( x >= y );
            }
        }
    }
    if constexpr ( MayGallop ) {
        if ( shorter_by( kSkewedMergeRatio, sa - i, sb - j ) ) {
            return k + filter_skewed_short<true, CountOnly>( a + i, sa - i, b + j, sb - j, CountOnly ? out : out + k );
        }
        if ( shorter_by( kSkewedMergeRatio, sb - j, sa - i ) ) {
            return k + filter_skewed_short<true, CountOnly>( b + j, sb - j, a + i, sa - i, CountOnly ? out : out + k );
        }
    }
    while ( i < sa && j < sb ) {
        T const x{ a[ i ] }, y{ b[ j ] };
        if constexpr ( !CountOnly ) { out[ k ] = x; }
        k += ( x == y );
        i += ( x <= y );
        j += ( x >= y );
    }
    return k;
}

// The galloping form of the merge above, out of line, for pairs that can take it.
template <typename T>
[[ nodiscard, gnu::noinline ]] inline std::size_t intersect_sorted_scalar_long(
    T const * const a, std::size_t const sa,
    T const * const b, std::size_t const sb,
    T * const out
) noexcept {
    return intersect_sorted_merge<true>( a, sa, b, sb, out );
}

// Small pairs of similar sizes pay only this test, and run the merge compiled without the galloping branches.
template <typename T>
[[ gnu::hot ]] inline std::size_t intersect_sorted_scalar(
    T const * const a, std::size_t const sa,
    T const * const b, std::size_t const sb,
    T * const out
) noexcept {
    if ( merge_may_gallop( sa, sb ) ) [[unlikely]] {
        return intersect_sorted_scalar_long( a, sa, b, sb, out );
    }
    return intersect_sorted_merge<false>( a, sa, b, sb, out );
}

// How many values two sorted arrays share, by the same merge without the stores.
// [croaring-ref] deps/croaring/src/array_util.c:intersect_uint16_cardinality
template <typename T>
[[ nodiscard, gnu::hot ]] inline std::size_t intersect_sorted_scalar_cardinality(
    T const * const a, std::size_t const sa,
    T const * const b, std::size_t const sb
) noexcept {
    return intersect_sorted_merge<true, true>( a, sa, b, sb, static_cast<T *>( nullptr ) );
}

// `out` has sa + sb slots. Every write lands before out + i + j + 1, so `out` may start `sb` or more values before
// `a`, or `sa` or more values before `b` (the in-place union layouts).
template <bool MayGallop, typename T>
[[ gnu::always_inline ]] inline std::size_t union_sorted_merge(
    T const * const a, std::size_t const sa,
    T const * const b, std::size_t const sb,
    T * const out
) noexcept {
    std::size_t i{ 0 }, j{ 0 }, k{ 0 };
    // A side this much shorter than the other goes straight to the galloping form below.
    if ( !MayGallop || !lengths_apart( kSkewedMergeRatio, sa, sb ) ) {
        while ( i + 4 <= sa && j + 4 <= sb ) {
            if ( a[ i + 3 ] < b[ j ] ) {
                std::memmove( out + k, a + i, 4 * sizeof( T ) );
                k += 4;
                i += 4;
            } else if ( b[ j + 3 ] < a[ i ] ) {
                std::memmove( out + k, b + j, 4 * sizeof( T ) );
                k += 4;
                j += 4;
            } else if ( equal_blocks4( a + i, b + j ) ) {
                do {
                    std::memmove( out + k, a + i, 4 * sizeof( T ) );
                    k += 4;
                    i += 4;
                    j += 4;
                } while ( kEqualBlocksInOwnLoop && equal_block_follows( a, i, sa, b, j, sb ) );
            } else {
                for ( int step{ 0 }; step < 4; ++step ) {
                    T const x{ a[ i ] }, y{ b[ j ] };
                    out[ k++ ] = x < y ? x : y;
                    i += ( x <= y );
                    j += ( x >= y );
                }
            }
        }
    }
    if constexpr ( MayGallop ) {
        if ( shorter_by( kSkewedMergeRatio, sa - i, sb - j ) ) {
            return k + merge_skewed_keeping_long<short_value_kept::always>( a + i, sa - i, b + j, sb - j, out + k );
        }
        if ( shorter_by( kSkewedMergeRatio, sb - j, sa - i ) ) {
            return k + merge_skewed_keeping_long<short_value_kept::always>( b + j, sb - j, a + i, sa - i, out + k );
        }
    }
    while ( i < sa && j < sb ) {
        T const x{ a[ i ] }, y{ b[ j ] };
        out[ k++ ] = x < y ? x : y;
        i += ( x <= y );
        j += ( x >= y );
    }
    move_tail( out + k, a + i, sa - i );
    k += sa - i;
    move_tail( out + k, b + j, sb - j );
    return k + ( sb - j );
}

// The galloping form of the merge above, out of line, for pairs that can take it.
template <typename T>
[[ nodiscard, gnu::noinline ]] inline std::size_t union_sorted_scalar_long(
    T const * const a, std::size_t const sa,
    T const * const b, std::size_t const sb,
    T * const out
) noexcept {
    return union_sorted_merge<true>( a, sa, b, sb, out );
}

// Small pairs of similar sizes pay only this test, and run the merge compiled without the galloping branches.
template <typename T>
[[ gnu::hot ]] inline std::size_t union_sorted_scalar(
    T const * const a, std::size_t const sa,
    T const * const b, std::size_t const sb,
    T * const out
) noexcept {
    if ( merge_may_gallop( sa, sb ) ) [[unlikely]] {
        return union_sorted_scalar_long( a, sa, b, sb, out );
    }
    return union_sorted_merge<false>( a, sa, b, sb, out );
}

// Every write goes to out[ k.. ] with k <= i, so `out` may be `a`.
template <bool MayGallop, typename T>
[[ gnu::always_inline ]] inline std::size_t difference_sorted_merge(
    T const * const a, std::size_t const sa,
    T const * const b, std::size_t const sb,
    T * const out
) noexcept {
    std::size_t i{ 0 }, j{ 0 }, k{ 0 };
    // A side this much shorter than the other goes straight to the galloping form below.
    if ( !MayGallop || !lengths_apart( kSkewedMergeRatio, sa, sb ) ) {
        while ( i + 4 <= sa && j + 4 <= sb ) {
            if ( a[ i + 3 ] < b[ j ] ) {
                std::memmove( out + k, a + i, 4 * sizeof( T ) );
                k += 4;
                i += 4;
            } else if ( b[ j + 3 ] < a[ i ] ) {
                j += 4;
            } else if ( equal_blocks4( a + i, b + j ) ) {
                do {
                    i += 4;
                    j += 4;
                } while ( kEqualBlocksInOwnLoop && equal_block_follows( a, i, sa, b, j, sb ) );
            } else {
                for ( int step{ 0 }; step < 4; ++step ) {
                    T const x{ a[ i ] }, y{ b[ j ] };
                    out[ k ] = x;
                    k += ( x < y );
                    i += ( x <= y );
                    j += ( x >= y );
                }
            }
        }
    }
    if constexpr ( MayGallop ) {
        if ( shorter_by( kSkewedMergeRatio, sb - j, sa - i ) ) {
            return k + merge_skewed_keeping_long<short_value_kept::never>( b + j, sb - j, a + i, sa - i, out + k );
        }
        if ( shorter_by( kSkewedMergeRatio, sa - i, sb - j ) ) {
            return k + filter_skewed_short<false>( a + i, sa - i, b + j, sb - j, out + k );
        }
    }
    while ( i < sa && j < sb ) {
        T const x{ a[ i ] }, y{ b[ j ] };
        out[ k ] = x;
        k += ( x < y );
        i += ( x <= y );
        j += ( x >= y );
    }
    move_tail( out + k, a + i, sa - i );
    return k + ( sa - i );
}

// The galloping form of the merge above, out of line, for pairs that can take it.
template <typename T>
[[ nodiscard, gnu::noinline ]] inline std::size_t difference_sorted_scalar_long(
    T const * const a, std::size_t const sa,
    T const * const b, std::size_t const sb,
    T * const out
) noexcept {
    return difference_sorted_merge<true>( a, sa, b, sb, out );
}

// Small pairs of similar sizes pay only this test, and run the merge compiled without the galloping branches.
template <typename T>
[[ gnu::hot ]] inline std::size_t difference_sorted_scalar(
    T const * const a, std::size_t const sa,
    T const * const b, std::size_t const sb,
    T * const out
) noexcept {
    if ( merge_may_gallop( sa, sb ) ) [[unlikely]] {
        return difference_sorted_scalar_long( a, sa, b, sb, out );
    }
    return difference_sorted_merge<false>( a, sa, b, sb, out );
}

#if FRSR_ROARING_X86_V4
namespace x86_v4 {
// A side of fewer values than this keeps a pair with a longer side on the scalar merge: a handful of values are
// merged into a long array in less time than the vector merges take.
inline constexpr std::size_t union_min_side{ 8 };
#if FRSR_ROARING_ENABLE_SMALL_ARRAY_UNION
// A pair takes the one-merge union (defined with the vector union below) when neither side is empty or longer than
// this.
inline constexpr std::size_t union_small_max_side{ 32 };
[[ nodiscard ]] constexpr bool union_is_small( std::size_t const sa, std::size_t const sb ) noexcept {
    return sa - 1U < union_small_max_side && sb - 1U < union_small_max_side;
}
FRSR_ROARING_X86_V4_KERNEL
inline std::size_t union_sorted_uint16_small(
    std::uint16_t const * a, std::size_t sa, std::uint16_t const * b, std::size_t sb, std::uint16_t * out
) noexcept;
#endif
} // namespace x86_v4
#endif

// The elements that combine_array_array_into() asks its output to have room for when it intersects arrays of `sa` and `sb`
// values: the shorter length, and what the vector kernel it chooses writes past the last value.
template <typename Layout>
[[nodiscard]] inline std::uint32_t intersection_room( std::uint32_t const sa, std::uint32_t const sb ) noexcept {
    auto const most{ std::min( sa, sb ) };
    if ( shorter_by( kSkewedIntersectRatioThreshold, most, std::max( sa, sb ) ) ) { return most; }
    if constexpr ( kSimdArrayIntersect && std::is_same_v<typename Layout::low_type, std::uint16_t> ) {
#if FRSR_ROARING_VP2
        if ( most >= x86_vp2::intersect_min_side && have_vp2intersect() ) { return most + 16U; }
#endif
#if defined( __SSE4_2__ )
        if ( most >= sse42_intersect_min_side ) { return most + 8U; }
#endif
    }
#if !defined( __SSE4_2__ ) && FRSR_ROARING_NEON_ARRAY_INTERSECT
    if constexpr ( std::is_same_v<typename Layout::low_type, std::uint16_t> ) { return most + 8U; }
#endif
    return most;
}

// OutVector: a small_array_values scratch or a handle's payload_vector (direct write).
template <typename Layout, typename OutVector, typename CowPolicy = cow_value_semantics>
[[ gnu::hot ]] inline void combine_array_array_into(
    array_cref<Layout, CowPolicy> const lhs,
    array_cref<Layout, CowPolicy> const rhs,
    set_operation const op,
    OutVector & result
) {
    auto const * li{ lhs.values.data() };
    auto const * ri{ rhs.values.data() };

    if ( op == set_operation::bit_or ) {
        resize_uninitialized( result, lhs.values.size() + rhs.values.size() );
#if FRSR_ROARING_X86_V4
#if FRSR_ROARING_ENABLE_SMALL_ARRAY_UNION
        if constexpr ( std::is_same_v<typename Layout::low_type, std::uint16_t> ) {
            if ( x86_v4::union_is_small( lhs.values.size(), rhs.values.size() ) && have_x86_v4() ) {
                result.resize( static_cast<std::uint32_t>( x86_v4::union_sorted_uint16_small( li, lhs.values.size(), ri, rhs.values.size(), result.data() ) ) );
                return;
            }
        }
#endif
#endif
        result.resize( static_cast<std::uint32_t>( union_sorted_scalar( li, lhs.values.size(), ri, rhs.values.size(), result.data() ) ) );
        return;
    }

    if ( op == set_operation::bit_and ) {
        {
            auto const sa{ lhs.values.size() };
            auto const sb{ rhs.values.size() };
            auto const lo{ std::min( sa, sb ) };
            auto const hi{ std::max( sa, sb ) };
            if ( lo * kSkewedIntersectRatioThreshold < hi ) {
                if ( sa <= sb ) {
                    intersect_array_array_skewed_into( li, sa, ri, sb, result );
                } else {
                    intersect_array_array_skewed_into( ri, sb, li, sa, result );
                }
                return;
            }
        }
#if FRSR_ROARING_VP2
        // VP2INTERSECT ahead of SSE4.2 where the CPU has it and both sides fill a
        // 16-lane block: one instruction for the all-pairs compare against PCMPISTRM's
        // 8-lane one. Below the floor, or on a CPU without it, this falls through to
        // the SSE4.2 arm — the kernel is a pure addition, never a replacement.
        if constexpr ( kSimdArrayIntersect && std::is_same_v<typename Layout::low_type, std::uint16_t> ) {
            auto const sa{ lhs.values.size() };
            auto const sb{ rhs.values.size() };
            if ( sa >= x86_vp2::intersect_min_side && sb >= x86_vp2::intersect_min_side && have_vp2intersect() ) {
                // +16: the compress-store writes a full 16-lane vector past `count`.
                resize_uninitialized( result, std::min( sa, sb ) + 16U );
                auto const count{ x86_vp2::intersect_sorted_uint16( lhs.values.data(), sa, rhs.values.data(), sb, result.data() ) };
                result.resize( static_cast<std::uint32_t>( count ) );
                return;
            }
        }
#endif
#if defined( __SSE4_2__ )
        // SSE4.2 vectorized intersection for the 16-bit container element type. The
        // store writes a full vector past `count`, so over-allocate by one vector and
        // shrink to the true cardinality afterwards.
        if constexpr ( kSimdArrayIntersect && std::is_same_v<typename Layout::low_type, std::uint16_t> ) {
            auto const sa{ lhs.values.size() };
            auto const sb{ rhs.values.size() };
            // Only when the kernel's vector loop can actually run. Below one block
            // per side it degenerates to its own scalar tail, and taking it anyway
            // costs twice over: the +8 store slack it needs is dead, and it pushes
            // the result past the handle's inline payload capacity — so a result
            // that would have lived inline is forced onto the heap. The scalar
            // merge below sizes the result exactly and keeps small ones inline.
            if ( std::min( sa, sb ) >= sse42_intersect_min_side ) {
                resize_uninitialized( result, std::min( sa, sb ) + 8U );
                auto const count{ intersect_array_array_sse42( lhs.values.data(), sa, rhs.values.data(), sb, result.data() ) };
                result.resize( static_cast<std::uint32_t>( count ) );
                return;
            }
        }
#elif FRSR_ROARING_NEON_ARRAY_INTERSECT
        // NEON vectorized intersection — same over-allocate-by-one-vector contract.
        if constexpr ( std::is_same_v<typename Layout::low_type, std::uint16_t> ) {
            auto const sa{ lhs.values.size() };
            auto const sb{ rhs.values.size() };
            resize_uninitialized( result, std::min( sa, sb ) + 8U );
            auto const count{ intersect_array_array_neon( lhs.values.data(), sa, rhs.values.data(), sb, result.data() ) };
            result.resize( static_cast<std::uint32_t>( count ) );
            return;
        }
#endif
        resize_uninitialized( result, std::min( lhs.values.size(), rhs.values.size() ) );
        result.resize( static_cast<std::uint32_t>( intersect_sorted_scalar( li, lhs.values.size(), ri, rhs.values.size(), result.data() ) ) );
        return;
    }

    assert( op == set_operation::bit_andnot && "an exclusive-or goes through xor_array_array_to_vector" );
    resize_uninitialized( result, lhs.values.size() );
    result.resize( static_cast<std::uint32_t>( difference_sorted_scalar( li, lhs.values.size(), ri, rhs.values.size(), result.data() ) ) );
}

template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] [[ gnu::hot ]] inline small_array_values<typename Layout::low_type> combine_array_array(
    array_cref<Layout, CowPolicy> const lhs,
    array_cref<Layout, CowPolicy> const rhs,
    set_operation const op
) {
    small_array_values<typename Layout::low_type> result;
    combine_array_array_into<Layout>( lhs, rhs, op, result );
    return result;
}

// The tail of a vector merge is a few values against the rest of the longer array. The stepping merge walks the rest
// as far as the last of the few and copies what follows, so a gallop has something to skip only when that last value
// lies this many values or more into the rest.
inline constexpr std::size_t vector_tail_gallop_reach{ 128 };

[[ nodiscard, gnu::always_inline ]] inline bool vector_tail_gallops(
    std::uint16_t const * const few, std::size_t const few_count,
    std::uint16_t const * const rest, std::size_t const rest_count
) noexcept {
    return few_count != 0 && rest_count > vector_tail_gallop_reach && few[ few_count - 1 ] > rest[ vector_tail_gallop_reach ];
}

// Scalar forward merge of two sorted uint16 arrays into `out` (sa + sb slots, with union_sorted_scalar's aliasing:
// the vector union's in-place tail writes below the unread part of `b`). Returns the count. The vector union's tail is
// a few values against the rest of the longer array: the walk stops when the few run out and copies the rest, so there
// is nothing for a gallop to save and this merge is compiled without one.
// [croaring-ref] deps/croaring/src/array_util.c:union_uint16
[[ gnu::hot ]] inline std::size_t union_sorted_uint16_scalar(
    std::uint16_t const * const a, std::size_t const sa,
    std::uint16_t const * const b, std::size_t const sb,
    std::uint16_t * const out
) noexcept {
    return union_sorted_merge<false>( a, sa, b, sb, out );
}

#if FRSR_ROARING_X86_V4
// AVX-512 one-pass union of two sorted uint16 arrays: a Batcher bitonic merge of
// 32-lane blocks (one reverse permute + 5 compare-exchange stages per half), each
// merged low half deduplicated against its predecessor with a compare + register
// compress and stored as a FULL vector. `out` has sa + sb slots: the last full store ends within them (see below). The
// register-compress + plain store is deliberate: the compress-to-memory form is
// microcoded and slow on Zen 4 class parts, which the shipped workload runs on.
//
// Aliasing: an in-place caller may lay lhs out as `out + sb` and pass rhs
// separately (CRoaring's array_container_union_inplace shape). After consuming
// p1 + p2 whole blocks this routine has emitted at most 32·(p1 + p2) − 32 values —
// one merged block is always held back in vmax — so even a full 32-lane store
// ends at out + 32·(p1 + p2) ≤ out + sb + 32·p1, the first unread lhs value. The
// bound is exactly tight; emitting vmax sooner or shrinking `pending` breaks
// aliased callers.
// [croaring-ref] deps/croaring/src/array_util.c:avx512_union_uint16
namespace x86_v4 {

FRSR_ROARING_X86_V4_HELPER
inline __m512i bitonic_cx16( __m512i const v, __m512i const t, __mmask32 const hi ) noexcept {
    return _mm512_mask_mov_epi16( _mm512_min_epu16( v, t ), hi, _mm512_max_epu16( v, t ) );
}

// Sort a bitonic 32-lane sequence ascending; every distance has a cheap in-lane shuffle.
FRSR_ROARING_X86_V4_HELPER
inline __m512i bitonic_sort32( __m512i v ) noexcept {
    v = bitonic_cx16( v, _mm512_shuffle_i64x2( v, v, static_cast<_MM_PERM_ENUM>( 0x4E ) ), 0xFFFF0000U ); // d=16
    v = bitonic_cx16( v, _mm512_shuffle_i64x2( v, v, static_cast<_MM_PERM_ENUM>( 0xB1 ) ), 0xFF00FF00U ); // d=8
    v = bitonic_cx16( v, _mm512_shuffle_epi32( v, static_cast<_MM_PERM_ENUM>( 0x4E ) ),    0xF0F0F0F0U ); // d=4
    v = bitonic_cx16( v, _mm512_shuffle_epi32( v, static_cast<_MM_PERM_ENUM>( 0xB1 ) ),    0xCCCCCCCCU ); // d=2
    v = bitonic_cx16( v, _mm512_rol_epi32( v, 16 ),          0xAAAAAAAAU ); // d=1
    return v;
}

// Merge two ascending 32-lane vectors: lo ← the 32 smallest, hi ← the 32 largest. `b` is the one reversed first: a
// loop passes the register it carries as `a` and the block it has just loaded as `b`, which keeps the reversal out
// of the chain from one step to the next.
FRSR_ROARING_X86_V4_HELPER
inline void bitonic_merge32( __m512i const a, __m512i const b, __m512i & lo, __m512i & hi ) noexcept {
    alignas( 64 ) static constexpr std::uint16_t revtab[ 32 ]{
        31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16,
        15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,  0
    };
    __m512i const br{ _mm512_permutexvar_epi16( _mm512_load_si512( revtab ), b ) };
    lo = bitonic_sort32( _mm512_min_epu16( a, br ) );
    hi = bitonic_sort32( _mm512_max_epu16( a, br ) );
}

// Store the values of the ascending vector `v` that differ from their predecessor
// (lane 0's predecessor is `last`) as a full 32-lane vector at `out`; updates
// `last` to the vector's maximum and returns how many of the stored lanes count.
FRSR_ROARING_X86_V4_HELPER
inline std::size_t emit_unique16( __m512i const v, std::uint16_t * const out, std::uint16_t & last ) noexcept {
    alignas( 64 ) static constexpr std::uint16_t shift1[ 32 ]{
        32,  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14,
        15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30
    };
    __m512i const prev{ _mm512_permutex2var_epi16( v, _mm512_load_si512( shift1 ), _mm512_set1_epi16( static_cast<short>( last ) ) ) };
    __mmask32 const keep{ _mm512_cmpneq_epi16_mask( v, prev ) };
    _mm512_storeu_si512( out, _mm512_maskz_compress_epi16( keep, v ) );
    last = static_cast<std::uint16_t>( _mm_extract_epi16( _mm512_extracti32x4_epi32( v, 3 ), 7 ) );
    return static_cast<std::size_t>( std::popcount( static_cast<std::uint32_t>( keep ) ) );
}

// emit_unique16 for a register that may hold padding: lanes of the highest value are left out (the caller writes
// that value itself where an operand holds it) and the store is exactly as long as the values kept.
FRSR_ROARING_X86_V4_HELPER
inline std::size_t emit_unique16_exact( __m512i const v, std::uint16_t * const out, std::uint16_t & last ) noexcept {
    alignas( 64 ) static constexpr std::uint16_t shift1[ 32 ]{
        32,  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14,
        15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30
    };
    __m512i const prev{ _mm512_permutex2var_epi16( v, _mm512_load_si512( shift1 ), _mm512_set1_epi16( static_cast<short>( last ) ) ) };
    __mmask32 const keep{ _mm512_mask_cmpneq_epi16_mask( _mm512_cmpneq_epi16_mask( v, prev ), v, _mm512_set1_epi16( -1 ) ) };
    auto const count{ static_cast<unsigned>( std::popcount( static_cast<std::uint32_t>( keep ) ) ) };
    _mm512_mask_storeu_epi16( out, static_cast<__mmask32>( _bzhi_u32( ~0U, count ) ), _mm512_maskz_compress_epi16( keep, v ) );
    last = static_cast<std::uint16_t>( _mm_extract_epi16( _mm512_extracti32x4_epi32( v, 3 ), 7 ) );
    return count;
}

// The next block of an operand that has `left` values to go: 32 of them, or all that are left above lanes of the
// highest value.
FRSR_ROARING_X86_V4_HELPER
inline __m512i load_padded_block16( std::uint16_t const * const values, std::size_t const left ) noexcept {
    return _mm512_mask_loadu_epi16( _mm512_set1_epi16( -1 ), static_cast<__mmask32>( _bzhi_u32( ~0U, static_cast<unsigned>( std::min<std::size_t>( left, 32 ) ) ) ), values );
}

#if FRSR_ROARING_ENABLE_SMALL_ARRAY_UNION
// The union of two sorted arrays of 1 to 32 values each, in one merge with no branch on a value: each side is loaded
// as a block padded with the highest value, the two blocks are merged, and the values that differ from their
// predecessor are stored, exactly as many as there are (so `out` needs no slack, and may be `a` or `b`: both are
// read whole before anything is written). The padding merges into one highest value at the end, which is dropped
// unless a side really holds it. Two blocks that are alike are not merged: the union is the longer side (the
// shorter can only lack the highest value), which a bitmap united with one that holds the same few values in a
// chunk meets chunk after chunk.
FRSR_ROARING_X86_V4_KERNEL
inline std::size_t union_sorted_uint16_small(
    std::uint16_t const * const a, std::size_t const sa,
    std::uint16_t const * const b, std::size_t const sb,
    std::uint16_t       * const out
) noexcept {
    alignas( 64 ) static constexpr std::uint16_t predecessors[ 32 ]{
        63,  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14,
        15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30
    };
    auto const top{ _mm512_set1_epi16( -1 ) };
    auto const block_a{ _mm512_mask_loadu_epi16( top, static_cast<__mmask32>( _bzhi_u32( ~0U, static_cast<unsigned>( sa ) ) ), a ) };
    auto const block_b{ _mm512_mask_loadu_epi16( top, static_cast<__mmask32>( _bzhi_u32( ~0U, static_cast<unsigned>( sb ) ) ), b ) };
    if ( _mm512_cmpneq_epi16_mask( block_a, block_b ) == 0 ) {
        auto const longer{ std::max( sa, sb ) };
        if ( out != ( sa >= sb ? a : b ) ) {
            _mm512_mask_storeu_epi16( out, static_cast<__mmask32>( _bzhi_u32( ~0U, static_cast<unsigned>( longer ) ) ), block_a );
        }
        return longer;
    }
    bool const top_held{ a[ sa - 1 ] == 0xFFFFU || b[ sb - 1 ] == 0xFFFFU };
    __m512i lo, hi;
    bitonic_merge32( block_a, block_b, lo, hi );
    auto const before{ _mm512_load_si512( predecessors ) };
    // lane 0 of `lo` has no predecessor; that of `hi` follows the last lane of `lo`
    auto keep_lo{ static_cast<__mmask32>( _mm512_cmpneq_epi16_mask( lo, _mm512_permutex2var_epi16( lo, before, lo ) ) | 1U ) };
    auto keep_hi{ _mm512_cmpneq_epi16_mask( hi, _mm512_permutex2var_epi16( hi, before, lo ) ) };
    if ( !top_held ) {
        keep_lo &= _mm512_cmpneq_epi16_mask( lo, top );
        keep_hi &= _mm512_cmpneq_epi16_mask( hi, top );
    }
    auto const count_lo{ static_cast<std::size_t>( std::popcount( static_cast<std::uint32_t>( keep_lo ) ) ) };
    auto const count_hi{ static_cast<std::size_t>( std::popcount( static_cast<std::uint32_t>( keep_hi ) ) ) };
    _mm512_mask_storeu_epi16( out           , static_cast<__mmask32>( _bzhi_u32( ~0U, static_cast<unsigned>( count_lo ) ) ), _mm512_maskz_compress_epi16( keep_lo, lo ) );
    _mm512_mask_storeu_epi16( out + count_lo, static_cast<__mmask32>( _bzhi_u32( ~0U, static_cast<unsigned>( count_hi ) ) ), _mm512_maskz_compress_epi16( keep_hi, hi ) );
    return count_lo + count_hi;
}
#endif // FRSR_ROARING_ENABLE_SMALL_ARRAY_UNION

FRSR_ROARING_X86_V4_KERNEL
inline std::size_t union_sorted_uint16(
    std::uint16_t const * const a, std::size_t const sa,
    std::uint16_t const * const b, std::size_t const sb,
    std::uint16_t       * const out
) noexcept {
    constexpr std::size_t W{ 32 };
    // Neither side is empty. A side's first block enters padded like its last where the side is shorter than a block.
    std::size_t const blocks_a{ sa / W };
    std::size_t const blocks_b{ sb / W };
    std::size_t pa{ 1 };
    std::size_t pb{ 1 };
    auto * o{ out };
    __m512i vmin, vmax;
    bitonic_merge32( load_padded_block16( a, sa ), load_padded_block16( b, sb ), vmin, vmax );
    // Lane 0 of the first block has no predecessor: seed `last` with a value that
    // differs from it so the first value is kept.
    std::uint16_t last{ static_cast<std::uint16_t>( _mm_extract_epi16( _mm512_castsi512_si128( vmin ), 0 ) ^ 1 ) };
    o += emit_unique16_exact( vmin, o, last );

    while ( pa < blocks_a && pb < blocks_b ) {
        // Which side advances is essentially unpredictable: select without branching.
        auto const * const na{ a + W * pa };
        auto const * const nb{ b + W * pb };
        bool const take_a{ *na <= *nb };
        __m512i const v{ _mm512_loadu_si512( take_a ? na : nb ) };
        pa +=  take_a;
        pb += !take_a;
        // A block the two sides hold alike enters once for both: arrays that are much the same (a bitmap united
        // with a later state of itself) merge in half the steps. Such blocks begin alike, which is rare between
        // unrelated arrays, so the blocks are compared only then. Side a's block is the one loaded here.
        if ( *na == *nb ) {
            pb += _mm512_cmpneq_epi16_mask( v, _mm512_loadu_si512( nb ) ) == 0;
        }
        bitonic_merge32( vmax, v, vmin, vmax );
        o += emit_unique16( vmin, o, last );
    }

    // One side has no whole block left. What remains enters the machine all the same: the last block of a side, where
    // it is not a whole one, padded with the highest value (the padding sorts above every value, so it stays in the
    // held-back register to the end), and the stores from here on leave that value out and are exactly as long as
    // what they hold: a padded register holds fewer values than a block, so a whole store could reach into the
    // unread part of an operand that lies in the output.
    std::size_t const total_a{ ( sa + W - 1 ) / W };
    std::size_t const total_b{ ( sb + W - 1 ) / W };
    while ( pa < total_a && pb < total_b ) {
        auto const * const na{ a + W * pa };
        auto const * const nb{ b + W * pb };
        bool const take_a{ *na <= *nb };
        __m512i const v{ load_padded_block16( take_a ? na : nb, take_a ? sa - W * pa : sb - W * pb ) };
        pa +=  take_a;
        pb += !take_a;
        bitonic_merge32( vmax, v, vmin, vmax );
        o += emit_unique16_exact( vmin, o, last );
    }

    // One side is through. The other's blocks enter for as long as they begin at or below the highest value taken
    // in so far; what lies above it is copied behind everything else.
    bool const a_through{ pa == total_a };
    auto const * const rest{ a_through ? b : a };
    std::size_t const rest_size{ a_through ? sb : sa };
    std::size_t at{ std::min( W * ( a_through ? pb : pa ), rest_size ) };
    auto highest{ std::max( a[ std::min( W * pa, sa ) - 1 ], b[ std::min( W * pb, sb ) - 1 ] ) };
    while ( at < rest_size && rest[ at ] <= highest ) {
        std::size_t const left{ rest_size - at };
        __m512i const v{ load_padded_block16( rest + at, left ) };
        highest = std::max( highest, rest[ at + std::min( left, W ) - 1 ] );
        at += std::min( left, W );
        bitonic_merge32( vmax, v, vmin, vmax );
        o += emit_unique16_exact( vmin, o, last );
    }
    o += emit_unique16_exact( vmax, o, last );
    if ( highest == 0xFFFFU ) {
        *o++ = 0xFFFFU;
    }
    std::memmove( o, rest + at, ( rest_size - at ) * sizeof( std::uint16_t ) );
    o += rest_size - at;
    return static_cast<std::size_t>( o - out );
}


// Widening decode of an array container into 32-bit values, sixteen per store:
// a 256-bit load of keys is widened to a full 512-bit block, the chunk base is
// added, and the block is stored whole; the tail takes one masked load/store
// pair instead of a scalar loop. The baseline loop in container_decode_into
// auto-vectorizes only to 256-bit stores, half the width this tier moves per
// instruction, and the decode is store-bound.
// [croaring-ref] deps/croaring/src/array_util.c:avx512_array_container_to_uint32_array
FRSR_ROARING_X86_V4_KERNEL
inline std::uint32_t * decode_array_uint32(
    std::uint16_t const * const keys, std::size_t const count, std::uint32_t * const out, std::uint32_t const base
) noexcept {
    __m512i const base_lanes{ _mm512_set1_epi32( static_cast<int>( base ) ) };
    std::size_t i{ 0 };
    for ( ; i + 16 <= count; i += 16 ) {
        __m256i const packed{ _mm256_loadu_si256( reinterpret_cast<__m256i const *>( keys + i ) ) };
        _mm512_storeu_si512( out + i, _mm512_add_epi32( _mm512_cvtepu16_epi32( packed ), base_lanes ) );
    }
    if ( i < count ) {
        auto const tail{ static_cast<__mmask16>( ( 1U << ( count - i ) ) - 1U ) };
        __m256i const packed{ _mm256_maskz_loadu_epi16( tail, keys + i ) };
        _mm512_mask_storeu_epi32( out + i, tail, _mm512_add_epi32( _mm512_cvtepu16_epi32( packed ), base_lanes ) );
    }
    return out + count;
}
// Below this count the dispatched call is not worth its out-of-line hop.
inline constexpr std::size_t decode_array_min_count{ 64 };

} // namespace x86_v4
#endif


// True in-place union: one backward pass into room for every value of rhs (union_sorted_inplace, the sorted-group
// add's merge), the values above each rhs value moved up as one block when rhs is short against lhs, and the room
// the values both hold leave unused closed at the end; either side is galloped through the other when it is few.
// [croaring-ref] deps/croaring/src/containers/mixed_union.c:array_array_container_inplace_union
// From this many values in all, an array without room for the union is merged straight into its new payload, as the
// reference does, instead of being moved there and merged in place after: the in-place merge moves the held values
// a second time (up as a block before the vector merge, one by one in the backward one). Smaller pairs measured
// faster in place.
// [croaring-ref] deps/croaring/src/containers/mixed_union.c:array_array_container_inplace_union
inline constexpr std::size_t grown_union_new_payload_min_total{ 64 };
// The scalar in-place union moves the held values up and merges forwards while neither array is more than this many
// times the length of the other, and the two hold this many values in all. The backward merge that smaller pairs take
// moves the held values one by one and mispredicts more on AArch64: a pair of sixteen values, sharing none or half of
// them, took a third to two fifths longer than the forward merge, and a fifth longer than the reference's. A backward
// merge also ends with a move that closes the room the values both sides hold leave unused, and for a small pair
// sharing most of its values that is a few bytes read as one wide load straight after the narrow stores that wrote
// them, which the hardware cannot forward.
// [croaring-ref] deps/croaring/src/containers/mixed_union.c:array_array_container_inplace_union
#if defined( __aarch64__ ) || defined( _M_ARM64 )
inline constexpr std::size_t inplace_forward_union_min_total{ 24 };
#else
inline constexpr std::size_t inplace_forward_union_min_total{ 8 };
#endif
// On AArch64 the forward merge stays the faster against the reference's, which merges forwards whatever the lengths, up
// to a ratio of thirty: 500 values into 2000, and 128 into 2000 and into 3500, took a tenth longer with the backward
// merge, whose gallops over the longer array pay only for the shorter one past that ratio.
#if defined( __aarch64__ ) || defined( _M_ARM64 )
inline constexpr std::size_t inplace_forward_union_max_ratio{ 30 };
#else
inline constexpr std::size_t inplace_forward_union_max_ratio{ 3 };
#endif

template <typename Layout, typename CowPolicy = cow_value_semantics>
[[ gnu::hot ]] inline void union_array_array_inplace(
    array_ref<Layout, CowPolicy> lhs,
    array_cref<Layout, CowPolicy> const rhs
) {
    if ( lhs.values.data() == rhs.values.data() ) [[unlikely]] { return; }  // self-union
#if FRSR_ROARING_X86_V4
    // The AVX-512 merge cannot run backwards, so it takes CRoaring's in-place shape:
    // shift lhs up by lb and merge forwards into the vacated front — the kernel's
    // held-back block keeps the write cursor behind the shifted lhs (see its note).
    if constexpr ( std::is_same_v<typename Layout::low_type, std::uint16_t> ) {
        auto const la{ lhs.values.size() };
        auto const lb{ rhs.values.size() };
#if FRSR_ROARING_ENABLE_SMALL_ARRAY_UNION
        if ( x86_v4::union_is_small( la, lb ) && have_x86_v4() ) {
            lhs.values.resize_uninitialized( la + lb );
            auto * const a{ lhs.values.data() };
            lhs.values.resize_uninitialized( static_cast<std::uint32_t>( x86_v4::union_sorted_uint16_small( a, la, rhs.values.data(), lb, a ) ) );
            lhs.sync_header();
            return;
        }
#endif
        if ( la >= x86_v4::union_min_side && lb >= x86_v4::union_min_side && !lengths_apart( kSkewedVectorMergeRatio, la, lb ) && have_x86_v4() ) {
            lhs.values.resize_uninitialized( la + lb );
            auto * const a{ lhs.values.data() };
            std::memmove( a + lb, a, la * sizeof( *a ) );
            auto const n{ x86_v4::union_sorted_uint16( a + lb, la, rhs.values.data(), lb, a ) };
            lhs.values.resize_uninitialized( static_cast<std::uint32_t>( n ) );
            lhs.sync_header();
            return;
        }
    }
#endif
    auto const la{ lhs.values.size() };
    auto const lb{ rhs.values.size() };
    lhs.values.resize_uninitialized( la + lb );
    if ( la + lb >= inplace_forward_union_min_total && !lengths_apart( inplace_forward_union_max_ratio, la, lb ) ) {
        // Two arrays of like length take the reference's shape here too: the held values are moved up as one
        // block and merged forwards into the front (the forward merge writes at or below where it reads them).
        // The backward merge moves them one by one: on AArch64 two 2000-value arrays merge 2.7 times faster
        // forwards and a 128-value one into a 256-value one 1.7 times, while from a length ratio of four up (thirty on
        // AArch64) the backward merge, which gallops, is the faster by an eighth.
        auto * const a{ lhs.values.data() };
        std::memmove( a + lb, a, la * sizeof( *a ) );
        lhs.values.resize_uninitialized( static_cast<std::uint32_t>( union_sorted_scalar( static_cast<typename Layout::low_type const *>( a + lb ), la, rhs.values.data(), lb, a ) ) );
        lhs.sync_header();
        return;
    }
    auto const added{ union_sorted_inplace( lhs.values.data(), la, rhs.values.data(), lb ) };
    lhs.values.resize_uninitialized( static_cast<std::uint32_t>( la + added ) );
    lhs.sync_header();
}

template <typename Layout, typename OutVector, typename CowPolicy = cow_value_semantics>
[[ gnu::hot ]] inline void union_array_array_to_vector(
    array_cref<Layout, CowPolicy> const lhs,
    array_cref<Layout, CowPolicy> const rhs,
    OutVector & out
) {
#if FRSR_ROARING_X86_V4
    if constexpr ( std::is_same_v<typename Layout::low_type, std::uint16_t> ) {
        auto const sa{ lhs.values.size() };
        auto const sb{ rhs.values.size() };
#if FRSR_ROARING_ENABLE_SMALL_ARRAY_UNION
        if ( x86_v4::union_is_small( sa, sb ) && have_x86_v4() ) {
            resize_uninitialized( out, sa + sb );
            out.resize( static_cast<std::uint32_t>( x86_v4::union_sorted_uint16_small( lhs.values.data(), sa, rhs.values.data(), sb, out.data() ) ) );
            return;
        }
#endif
        if ( sa >= x86_v4::union_min_side && sb >= x86_v4::union_min_side && !lengths_apart( kSkewedVectorMergeRatio, sa, sb ) && have_x86_v4() ) {
            resize_uninitialized( out, sa + sb );
            auto const n{ x86_v4::union_sorted_uint16( lhs.values.data(), sa, rhs.values.data(), sb, out.data() ) };
            out.resize( static_cast<std::uint32_t>( n ) );
            return;
        }
    }
#endif
    resize_uninitialized( out, lhs.values.size() + rhs.values.size() );
    out.resize( static_cast<std::uint32_t>( union_sorted_scalar(
        lhs.values.data(), lhs.values.size(), rhs.values.data(), rhs.values.size(), out.data()
    ) ) );
}

// Above this result size the in-place intersection stops paying for itself: its
// per-block staging overhead grows with the operand while the allocation it saves
// is a fixed cost. Measured on the in-place array-intersection benchmarks (~30%
// win at 64-element operands, ~30% loss at ~1000), so the bound sits an octave
// inside the win region.
inline constexpr std::uint32_t kInplaceIntersectMaxElements{ 256 };

// Minimal OutVector shim over an existing payload the caller guarantees is big
// enough (in-place use: the result is a subset of that payload's contents, so
// capacity can never be exceeded). resize_uninitialized is a capacity request —
// a no-op here by that guarantee.
template <typename T>
struct inplace_array_out {
    T *         data_;
    std::size_t size_;
    [[nodiscard]] T * data() noexcept { return data_; }
    void resize( std::size_t const n ) noexcept { size_ = n; }
};
template <typename T>
inline void resize_uninitialized( inplace_array_out<T> &, std::size_t ) noexcept {}

// True in-place intersection: the result is compacted into lhs's own payload —
// the in-place AND fold's counterpart to difference_array_array_inplace. The
// skewed and scalar arms write forward with a cursor that can never pass the
// read cursor (the result is a subset of the merge progress); the SIMD arms use
// the staged-flush in-place kernels. Zero allocation on every arm — this is
// what lets the in-place combine walk drop the per-pair result-buffer
// allocation that dominated the AND fold.
// [croaring-ref] deps/croaring/src/containers/array.c:array_container_intersection_inplace
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[ gnu::hot ]] inline void intersect_array_array_inplace(
    array_ref<Layout, CowPolicy> lhs,
    array_cref<Layout, CowPolicy> const rhs
) {
    auto       * const a { lhs.values.data() };
    auto const * const b { rhs.values.data() };
    std::size_t const sa{ lhs.values.size() };
    std::size_t const sb{ rhs.values.size() };

    auto const finish{ [ & ]( std::size_t const count ) {
        lhs.values.resize( static_cast<std::uint32_t>( count ) );
        lhs.sync_header();
    } };

    {
        auto const lo{ std::min( sa, sb ) };
        auto const hi{ std::max( sa, sb ) };
        if ( lo * kSkewedIntersectRatioThreshold < hi ) {
            // Both roles are in-place safe: the forward write cursor trails both the
            // small-side read (small == lhs) and the matched-window progress
            // (large == lhs), so writing into lhs's own payload never clobbers
            // unread input.
            inplace_array_out<typename Layout::low_type> out{ a, 0 };
            auto const count{
                ( sa <= sb )
                    ? intersect_array_array_skewed_into( a, sa, b, sb, out )
                    : intersect_array_array_skewed_into( b, sb, a, sa, out )
            };
            finish( count );
            return;
        }
    }
#if defined( __SSE4_2__ )
    if constexpr ( kSimdArrayIntersect && std::is_same_v<typename Layout::low_type, std::uint16_t> ) {
        finish( intersect_array_array_inplace_sse42( a, sa, b, sb ) );
        return;
    }
#elif FRSR_ROARING_NEON_ARRAY_INTERSECT
    if constexpr ( std::is_same_v<typename Layout::low_type, std::uint16_t> ) {
        finish( intersect_array_array_inplace_neon( a, sa, b, sb ) );
        return;
    }
#endif
    finish( intersect_sorted_scalar( static_cast<typename Layout::low_type const *>( a ), sa, b, sb, a ) );
}

// True in-place difference: the write cursor can never pass the read cursor
// (the result is a subset of lhs), so the filter runs forward directly on
// lhs's payload — no scratch buffer, no copy-back.
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[ gnu::hot ]] inline void difference_array_array_inplace(
    array_ref<Layout, CowPolicy> lhs,
    array_cref<Layout, CowPolicy> const rhs
) {
    auto * const a{ lhs.values.data() };
#if FRSR_ROARING_VP2
    if constexpr ( kSimdArrayIntersect && std::is_same_v<typename Layout::low_type, std::uint16_t> ) {
        auto const sa{ lhs.values.size() };
        auto const sb{ rhs.values.size() };
        if ( sa >= x86_vp2::intersect_min_side && sb >= x86_vp2::intersect_min_side && !lengths_apart( kSkewedVectorDifferenceRatio, sa, sb ) && have_vp2intersect() ) {
            lhs.values.resize_uninitialized( static_cast<std::uint32_t>( x86_vp2::difference_sorted_uint16( a, sa, rhs.values.data(), sb, a ) ) );
            lhs.sync_header();
            return;
        }
    }
#endif
    lhs.values.resize_uninitialized( static_cast<std::uint32_t>(
        difference_sorted_scalar( static_cast<typename Layout::low_type const *>( a ), lhs.values.size(), rhs.values.data(), rhs.values.size(), a )
    ) );
    lhs.sync_header();
}

#if defined( __SSE4_2__ )
// The vectorized difference into `out`, which needs exactly `sa` slots (the reference sizes it the same way):
// every full-vector store lands at out + count with count at most the A cursor, and the cursor stays inside the
// whole vectors of A, so a store ends at or before sa. (The intersection kernel's extra vector of slack is not
// needed here, and one more vector would push a 512-value result over the allocator's small-block cache.)
template <typename Layout, typename OutVector, typename CowPolicy>
[[ gnu::hot, gnu::noinline ]] inline void difference_array_array_to_vector_sse42(
    array_cref<Layout, CowPolicy> const lhs,
    array_cref<Layout, CowPolicy> const rhs,
    OutVector & out
) {
    auto const sa{ lhs.values.size() };
    resize_uninitialized( out, sa );
    auto const count{ difference_array_array_sse42( lhs.values.data(), sa, rhs.values.data(), rhs.values.size(), out.data() ) };
    resize_uninitialized( out, count );
}
#endif

// The scalar merge into `out`, which it sizes exactly.
template <typename Layout, typename OutVector, typename CowPolicy>
[[ gnu::hot, gnu::noinline ]] inline void difference_array_array_to_vector_scalar(
    array_cref<Layout, CowPolicy> const lhs,
    array_cref<Layout, CowPolicy> const rhs,
    OutVector & out
) {
    resize_uninitialized( out, lhs.values.size() );
    out.resize( static_cast<std::uint32_t>( difference_sorted_scalar(
        lhs.values.data(), lhs.values.size(), rhs.values.data(), rhs.values.size(), out.data()
    ) ) );
}

// Routes a pair to one of the two forms above. Each is a function of its own, so the kernels compile as they do
// without the routing test, and the routing pays no frame of its own.
// [croaring-ref] deps/croaring/src/containers/array.c:array_container_andnot
template <typename Layout, typename OutVector, typename CowPolicy = cow_value_semantics>
[[ gnu::hot ]] inline void difference_array_array_to_vector(
    array_cref<Layout, CowPolicy> const lhs,
    array_cref<Layout, CowPolicy> const rhs,
    OutVector & out
) {
#if FRSR_ROARING_VP2
    // VP2INTERSECT ahead of SSE4.2 where the CPU has it and both sides fill a 16-lane block.
    if constexpr ( kSimdArrayIntersect && std::is_same_v<typename Layout::low_type, std::uint16_t> ) {
        auto const sa{ lhs.values.size() };
        auto const sb{ rhs.values.size() };
        if ( sa >= x86_vp2::intersect_min_side && sb >= x86_vp2::intersect_min_side && !lengths_apart( kSkewedVectorDifferenceRatio, sa, sb ) && have_vp2intersect() ) {
            resize_uninitialized( out, sa );
            out.resize( static_cast<std::uint32_t>( x86_vp2::difference_sorted_uint16( lhs.values.data(), sa, rhs.values.data(), sb, out.data() ) ) );
            return;
        }
    }
#endif
#if defined( __SSE4_2__ )
    // Below one vector on either side the kernel is all setup, so those pairs take the scalar merge.
    if constexpr ( kSimdArrayIntersect && std::is_same_v<typename Layout::low_type, std::uint16_t> ) {
        auto const sa{ lhs.values.size() };
        auto const sb{ rhs.values.size() };
        if ( sa >= 8U && sb >= 8U && !lengths_apart( kSkewedVectorDifferenceRatio, sa, sb ) ) {
            return difference_array_array_to_vector_sse42( lhs, rhs, out );
        }
    }
#endif
    difference_array_array_to_vector_scalar( lhs, rhs, out );
}

// The values in exactly one of two sorted arrays. Same hybrid merge as the others: while four values remain on
// each side it looks for a block of four to handle at once (all below the other side's current value, or equal
// to the other side's next four, which cancel), otherwise four branchless steps. `out` has sa + sb slots and
// may not alias either input.
// [croaring-ref] deps/croaring/src/array_util.c:xor_uint16
template <bool MayGallop, typename T>
[[ gnu::always_inline ]] inline std::size_t xor_sorted_merge(
    T const * const a, std::size_t const sa,
    T const * const b, std::size_t const sb,
    T * const out
) noexcept {
    std::size_t i{ 0 }, j{ 0 }, k{ 0 };
    // A side this much shorter than the other goes straight to the galloping form below.
    if ( !MayGallop || !lengths_apart( kSkewedMergeRatio, sa, sb ) ) {
        while ( i + 4 <= sa && j + 4 <= sb ) {
            if ( a[ i + 3 ] < b[ j ] ) {
                std::memcpy( out + k, a + i, 4 * sizeof( T ) );
                k += 4;
                i += 4;
            } else if ( b[ j + 3 ] < a[ i ] ) {
                std::memcpy( out + k, b + j, 4 * sizeof( T ) );
                k += 4;
                j += 4;
            } else if ( equal_blocks4( a + i, b + j ) ) {
                do {
                    i += 4;
                    j += 4;
                } while ( kEqualBlocksInOwnLoop && equal_block_follows( a, i, sa, b, j, sb ) );
            } else {
                for ( int step{ 0 }; step < 4; ++step ) {
                    T const x{ a[ i ] }, y{ b[ j ] };
                    out[ k ] = x < y ? x : y;
                    k += ( x != y );
                    i += ( x <= y );
                    j += ( x >= y );
                }
            }
        }
    }
    if constexpr ( MayGallop ) {
        if ( shorter_by( kSkewedMergeRatio, sa - i, sb - j ) ) {
            return k + merge_skewed_keeping_long<short_value_kept::when_absent>( a + i, sa - i, b + j, sb - j, out + k );
        }
        if ( shorter_by( kSkewedMergeRatio, sb - j, sa - i ) ) {
            return k + merge_skewed_keeping_long<short_value_kept::when_absent>( b + j, sb - j, a + i, sa - i, out + k );
        }
    }
    while ( i < sa && j < sb ) {
        T const x{ a[ i ] }, y{ b[ j ] };
        out[ k ] = x < y ? x : y;
        k += ( x != y );
        i += ( x <= y );
        j += ( x >= y );
    }
    move_tail( out + k, a + i, sa - i );
    k += sa - i;
    move_tail( out + k, b + j, sb - j );
    return k + ( sb - j );
}

// The galloping form of the merge above, out of line, for pairs that can take it.
template <typename T>
[[ nodiscard, gnu::noinline ]] inline std::size_t xor_sorted_scalar_long(
    T const * const a, std::size_t const sa,
    T const * const b, std::size_t const sb,
    T * const out
) noexcept {
    return xor_sorted_merge<true>( a, sa, b, sb, out );
}

// Small pairs of similar sizes pay only this test, and run the merge compiled without the galloping branches.
template <typename T>
[[ gnu::hot ]] inline std::size_t xor_sorted_scalar(
    T const * const a, std::size_t const sa,
    T const * const b, std::size_t const sb,
    T * const out
) noexcept {
    if ( merge_may_gallop( sa, sb ) ) [[unlikely]] {
        return xor_sorted_scalar_long( a, sa, b, sb, out );
    }
    return xor_sorted_merge<false>( a, sa, b, sb, out );
}

#if defined( __SSE4_2__ )
// SSE4.2 sorted-array symmetric difference — a port of CRoaring's xor_vector16. Two sorted 8-lane blocks are
// merged by a min/max network (the smaller block stays in `vec_max` as the running tail, the other is the next
// block of the array whose head is smaller); each merged low half is stored with the values that occur twice (a
// value in both arrays) dropped, comparing each lane with its neighbours across the vector boundary. What is left
// when one array's blocks run out — the running tail and the sub-vector remainders — is finished by a scalar
// exclusive-or. Each store writes a full 8-lane vector, so `out` must have sa + sb + 8 slots.
// [croaring-ref] deps/croaring/src/array_util.c:xor_vector16
inline constexpr std::size_t sse42_xor_min_side{ 8 };

// The lanes of `a` and `b` (both ascending, strictly) sorted ascending: low half in `lo`, high half in `hi`.
// [croaring-ref] deps/croaring/src/array_util.c:sse_merge
[[ gnu::always_inline ]] inline void merge_sorted_blocks_sse( __m128i const a, __m128i const b, __m128i & lo, __m128i & hi ) noexcept {
    __m128i const reverse{ _mm_setr_epi8( 14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1 ) };
    __m128i x{ a };
    __m128i y{ _mm_shuffle_epi8( b, reverse ) };
    for ( int stage{ 0 }; stage < 4; ++stage ) {
        __m128i const mn{ _mm_min_epu16( x, y ) };
        __m128i const mx{ _mm_max_epu16( x, y ) };
        x = _mm_unpacklo_epi16( mn, mx );
        y = _mm_unpackhi_epi16( mn, mx );
    }
    lo = x;
    hi = y;
}

// Stores, from the merged stream `old` ++ `fresh`, the last lane of `old` and the first seven of `fresh` with
// every value that occurs twice in a row removed (the last lane of `fresh` is decided by the next block), and
// returns how many values were stored. `old` is all ones on the first call: that lane never survives, since
// its neighbour on the left is itself.
[[ gnu::always_inline ]] inline int store_unique_xor_sse( __m128i const old, __m128i const fresh, std::uint16_t * const out ) noexcept {
    __m128i const two_back{ _mm_alignr_epi8( fresh, old, 16 - 4 ) };
    __m128i const one_back{ _mm_alignr_epi8( fresh, old, 16 - 2 ) };
    __m128i const equal{ _mm_or_si128( _mm_cmpeq_epi16( one_back, two_back ), _mm_cmpeq_epi16( one_back, fresh ) ) };
    unsigned const doubled{ static_cast<unsigned>( _mm_movemask_epi8( _mm_packs_epi16( equal, _mm_setzero_si128() ) ) ) };
    unsigned const keep{ ~doubled & 0xFFU };
    __m128i const ctrl{ _mm_lddqu_si128( reinterpret_cast<__m128i const *>( array_intersect_compact_table[ keep ].data() ) ) };
    _mm_storeu_si128( reinterpret_cast<__m128i *>( out ), _mm_shuffle_epi8( one_back, ctrl ) );
    return std::popcount( keep );
}

[[ gnu::hot ]] inline std::size_t xor_sorted_uint16_sse(
    std::uint16_t const * const a, std::size_t const sa,
    std::uint16_t const * const b, std::size_t const sb,
    std::uint16_t       * const out
) noexcept {
    constexpr std::size_t vl{ 8 };
    assert( sa >= vl && sb >= vl );
    std::size_t const blocks_a{ sa / vl };
    std::size_t const blocks_b{ sb / vl };
    std::size_t pos_a{ 1 }, pos_b{ 1 };   // blocks taken
    std::uint16_t * cursor{ out };

    __m128i low, high;
    merge_sorted_blocks_sse( _mm_lddqu_si128( reinterpret_cast<__m128i const *>( a ) ), _mm_lddqu_si128( reinterpret_cast<__m128i const *>( b ) ), low, high );
    cursor += store_unique_xor_sse( _mm_set1_epi16( -1 ), low, cursor );
    __m128i last{ low };

    if ( pos_a < blocks_a && pos_b < blocks_b ) {
        std::uint16_t head_a{ a[ vl * pos_a ] };
        std::uint16_t head_b{ b[ vl * pos_b ] };
        __m128i next;
        while ( true ) {
            if ( head_a <= head_b ) {
                next = _mm_lddqu_si128( reinterpret_cast<__m128i const *>( a + vl * pos_a ) );
                if ( ++pos_a == blocks_a ) { break; }
                head_a = a[ vl * pos_a ];
            } else {
                next = _mm_lddqu_si128( reinterpret_cast<__m128i const *>( b + vl * pos_b ) );
                if ( ++pos_b == blocks_b ) { break; }
                head_b = b[ vl * pos_b ];
            }
            merge_sorted_blocks_sse( high, next, low, high );
            cursor += store_unique_xor_sse( last, low, cursor );
            last = low;
        }
        merge_sorted_blocks_sse( high, next, low, high );
        cursor += store_unique_xor_sse( last, low, cursor );
        last = low;
    }
    std::size_t count{ static_cast<std::size_t>( cursor - out ) };

    // The running tail, deduplicated, plus the remainder of the array whose blocks ran out, sorted: a handful of
    // values, which the scalar exclusive-or then merges with the values of the other array they can meet.
    std::uint16_t pending[ 2 * vl + 1 ];
    std::size_t pending_count{ static_cast<std::size_t>( store_unique_xor_sse( last, high, pending ) ) };
    std::uint16_t const tail_top{ static_cast<std::uint16_t>( _mm_extract_epi16( high, 7 ) ) };
    if ( tail_top != static_cast<std::uint16_t>( _mm_extract_epi16( high, 6 ) ) ) { pending[ pending_count++ ] = tail_top; }
    bool const a_ran_out{ pos_a == blocks_a };
    std::uint16_t const * const rest      { a_ran_out ? b + vl * pos_b : a + vl * pos_a };
    std::size_t           const rest_count{ a_ran_out ? sb - vl * pos_b : sa - vl * pos_a };
    std::uint16_t const * const sub_vector{ a_ran_out ? a + vl * blocks_a : b + vl * blocks_b };
    std::size_t           const sub_count { a_ran_out ? sa - vl * blocks_a : sb - vl * blocks_b };
    std::memcpy( pending + pending_count, sub_vector, sub_count * sizeof( std::uint16_t ) );
    pending_count += sub_count;
    if ( pending_count == 0 ) {
        std::memcpy( out + count, rest, rest_count * sizeof( std::uint16_t ) );
        return count + rest_count;
    }
    // insertion sort of at most 16 values, then the pairs in it (equal neighbours) cancel
    for ( std::size_t i{ 1 }; i < pending_count; ++i ) {
        std::uint16_t const v{ pending[ i ] };
        std::size_t j{ i };
        for ( ; j > 0 && pending[ j - 1 ] > v; --j ) { pending[ j ] = pending[ j - 1 ]; }
        pending[ j ] = v;
    }
    std::size_t kept{ 0 };
    for ( std::size_t i{ 0 }; i < pending_count; ++i ) {
        if ( kept != 0 && pending[ kept - 1 ] == pending[ i ] ) { --kept; } else { pending[ kept++ ] = pending[ i ]; }
    }
    return count + ( vector_tail_gallops( pending, kept, rest, rest_count )
        ? xor_sorted_scalar( static_cast<std::uint16_t const *>( pending ), kept, rest, rest_count, out + count )
        : xor_sorted_merge<false>( static_cast<std::uint16_t const *>( pending ), kept, rest, rest_count, out + count ) );
}

// How many values two sorted arrays share: the intersection kernel above with the stores replaced by a count of the
// matches. Both sides must fill at least one block.
// [croaring-ref] deps/croaring/src/array_util.c:intersect_vector16_cardinality
[[ gnu::hot ]] inline std::size_t intersect_cardinality_array_array_sse42(
    std::uint16_t const * const a, std::size_t const sa,
    std::uint16_t const * const b, std::size_t const sb
) noexcept {
    constexpr std::size_t vl{ 8 };
    std::size_t const sta{ ( sa / vl ) * vl };
    std::size_t const stb{ ( sb / vl ) * vl };
    std::size_t ia{ 0 }, ib{ 0 }, count{ 0 };
    if ( ia < sta && ib < stb ) {
        __m128i va{ _mm_lddqu_si128( reinterpret_cast<__m128i const *>( a + ia ) ) };
        __m128i vb{ _mm_lddqu_si128( reinterpret_cast<__m128i const *>( b + ib ) ) };
        // PCMPISTRM treats a zero element as a terminator: while either block holds one, the explicit-length form.
        while ( a[ ia ] == 0 || b[ ib ] == 0 ) {
            __m128i const res{ _mm_cmpestrm( vb, vl, va, vl, _SIDD_UWORD_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_BIT_MASK ) };
            count += static_cast<std::size_t>( std::popcount( static_cast<unsigned>( _mm_extract_epi32( res, 0 ) ) ) );
            std::uint16_t const amax{ a[ ia + vl - 1 ] };
            std::uint16_t const bmax{ b[ ib + vl - 1 ] };
            if ( amax <= bmax ) {
                ia += vl;
                if ( ia == sta ) { break; }
                va = _mm_lddqu_si128( reinterpret_cast<__m128i const *>( a + ia ) );
            }
            if ( bmax <= amax ) {
                ib += vl;
                if ( ib == stb ) { break; }
                vb = _mm_lddqu_si128( reinterpret_cast<__m128i const *>( b + ib ) );
            }
        }
        if ( ia < sta && ib < stb ) {
            while ( true ) {
                __m128i const res{ _mm_cmpistrm( vb, va, _SIDD_UWORD_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_BIT_MASK ) };
                count += static_cast<std::size_t>( std::popcount( static_cast<unsigned>( _mm_extract_epi32( res, 0 ) ) ) );
                std::uint16_t const amax{ a[ ia + vl - 1 ] };
                std::uint16_t const bmax{ b[ ib + vl - 1 ] };
                if ( amax <= bmax ) {
                    ia += vl;
                    if ( ia == sta ) { break; }
                    va = _mm_lddqu_si128( reinterpret_cast<__m128i const *>( a + ia ) );
                }
                if ( bmax <= amax ) {
                    ib += vl;
                    if ( ib == stb ) { break; }
                    vb = _mm_lddqu_si128( reinterpret_cast<__m128i const *>( b + ib ) );
                }
            }
        }
    }
    while ( ia < sa && ib < sb ) {
        std::uint16_t const av{ a[ ia ] };
        std::uint16_t const bv{ b[ ib ] };
        count += av == bv;
        ia += av <= bv;
        ib += bv <= av;
    }
    return count;
}
#endif  // __SSE4_2__

template <typename Layout, typename OutVector, typename CowPolicy = cow_value_semantics>
[[ gnu::hot ]] inline void xor_array_array_to_vector(
    array_cref<Layout, CowPolicy> const lhs,
    array_cref<Layout, CowPolicy> const rhs,
    OutVector & out
) {
#if defined( __SSE4_2__ )
    // The vector merge stores whole blocks, so the result buffer has a block of slack; below one block on either
    // side it is all setup, and the scalar merge sizes the result exactly.
    if constexpr ( std::is_same_v<typename Layout::low_type, std::uint16_t> ) {
        auto const sa{ lhs.values.size() };
        auto const sb{ rhs.values.size() };
        if ( sa >= sse42_xor_min_side && sb >= sse42_xor_min_side && !lengths_apart( kSkewedVectorMergeRatio, sa, sb ) ) {
            resize_uninitialized( out, sa + sb + 8U );
            out.resize( static_cast<std::uint32_t>( xor_sorted_uint16_sse( lhs.values.data(), sa, rhs.values.data(), sb, out.data() ) ) );
            return;
        }
    }
#endif
    resize_uninitialized( out, lhs.values.size() + rhs.values.size() );
    out.resize( static_cast<std::uint32_t>( xor_sorted_scalar(
        lhs.values.data(), lhs.values.size(), rhs.values.data(), rhs.values.size(), out.data()
    ) ) );
}

// The first run at or after `index` (< `size`) whose end is not below `value` (`size` if none). The run the
// previous value landed in usually still reaches this one: one compare. A value a few runs ahead is reached by
// predictable linear steps (a gallop over such a skip mispredicts more than it saves); a value further ahead
// is reached out of line, so it does not weigh on the loops that call this per array value: first by strides
// over blocks of runs, each tested by the end of its last run, then by strides that double from there and a binary
// search of the last one. The search is a chain of loads that each wait for the one before, which on AArch64 costs
// about as much as thirty steps of the predictable loop (it runs a few of them at once), so there a skip of up to that
// many runs is stepped over: two thousand runs against sixty-four values, thirty-one runs for each, ran a tenth longer
// than the reference's plain loop when the search began at sixteen steps, and a fourth shorter when it begins at thirty-two.
// [croaring-ref] deps/croaring/src/containers/mixed_intersection.c:array_run_container_intersection
#if defined( __aarch64__ ) || defined( _M_ARM64 )
inline constexpr std::size_t linear_run_steps{ 32 };
#else
inline constexpr std::size_t linear_run_steps{ 16 };
#endif

// The strides of the out-of-line run search: a block of runs_per_stride runs is passed by one compare, which is
// cheaper than a search for a skip of a few dozen runs; strides_before_doubling of them come before the strides
// double.
inline constexpr std::size_t runs_per_stride{ 8 };
inline constexpr std::size_t strides_before_doubling{ 2 };

// The array values per run from which the values that follow a kept one in its run are moved by one copy loop
// (see filter_array_run_into) instead of being tested one by one.
inline constexpr std::size_t values_per_run_for_stretch_copy{ 16 };

// The values from a kept one to the end of its run from which the in-place intersection bounds the stretch by a
// gallop and moves it as one block instead of copying it value by value (filter_array_run_inplace_with).
inline constexpr std::size_t run_span_for_block_move{ 64 };

// How filter_array_run_into crosses a stretch of array values that lies before a run or inside it:
//  - per_value: each value on its own, tested against the run list (a few values to a run);
//  - stepped:   the difference only; a loop steps over the stretch (the values a run covers up to
//               covered_steps_before_gallop of them, then by a gallop);
//  - whole:     the stretch is bounded at once (a copy loop for the values the intersection keeps, a gallop and one
//               copy for the difference).
enum class stretch_form : std::uint8_t { per_value, stepped, whole };

// The array values per run from which the difference steps over its stretches, and from which it crosses them whole.
inline constexpr std::size_t values_per_run_for_difference_steps{ 8 };
// A stretch crossed whole costs a gallop each way and a block copy, whose few compares mispredict on AArch64 where the
// reference's loop (one branch a value, taken in long stretches) does not: with 32 to 128 values to a run the whole form took
// a tenth longer than the reference's loop and a tenth longer than the stepped form, so there the stretches are crossed by the
// stepped form up to 128 values a run.
#if defined( __aarch64__ ) || defined( _M_ARM64 )
inline constexpr std::size_t values_per_run_for_difference_whole{ 128 };
#else
inline constexpr std::size_t values_per_run_for_difference_whole{ 32 };
#endif

// With a few array values to a run the intersection keeps a value when the run it reached begins at or before it, as the
// difference drops it when it does not (the per-value form of filter_array_run_into_with): one store and one compare a value
// and no branch, where the branchy form gallops over the few values before a run, which costs more than it skips and
// mispredicts. On AArch64 the branchless form took two thirds to four fifths of the time of the branchy one.
#if defined( __aarch64__ ) || defined( _M_ARM64 )
inline constexpr bool intersect_few_values_per_run_without_branches{ true };
#else
inline constexpr bool intersect_few_values_per_run_without_branches{ false };
#endif

// The covered values the stepped difference steps over before it gallops past the rest of the run.
inline constexpr std::size_t covered_steps_before_gallop{ 8 };

template <typename Run, typename Value>
[[nodiscard]] [[gnu::noinline]] inline std::size_t stride_to_run_reaching( Run const * const runs, std::size_t index, std::size_t const size, Value const value ) noexcept {
    for ( std::size_t stride{ 0 }; stride < strides_before_doubling; ++stride ) {
        if ( size - index < runs_per_stride ) {
            while ( index < size && static_cast<Value>( runs[ index ].end ) < value ) {
                ++index;
            }
            return index;
        }
        if ( static_cast<Value>( runs[ index + runs_per_stride - 1 ].end ) >= value ) {
            while ( static_cast<Value>( runs[ index ].end ) < value ) {
                ++index;
            }
            return index;
        }
        index += runs_per_stride;
    }
    // runs[index - 1] still ends below the value
    auto step{ 2 * runs_per_stride };
    while ( size - index > step && static_cast<Value>( runs[ index + step - 1 ].end ) < value ) {
        index += step;
        step *= 2;
    }
    auto const * const found{ std::lower_bound( runs + index, runs + std::min( index + step, size ), value, []( auto const & run, Value const limit ) noexcept {
        return static_cast<Value>( run.end ) < limit;
    } ) };
    return static_cast<std::size_t>( found - runs );
}

// The first index in [`index`, `size`) whose value is above `end` (`size` if none): the gallop of the difference past
// the values a run covers, out of line for the loop that steps over the first few.
template <typename Value>
[[nodiscard]] [[gnu::noinline]] inline std::size_t gallop_past_covered( Value const * const keys, std::size_t const index, std::size_t const size, Value const end ) noexcept {
    return gallop_forward_bisecting<true>( keys, index, size, end );
}

template <typename Run, typename Value>
[[nodiscard]] [[gnu::always_inline]] inline std::size_t run_reaching( Run const * const runs, std::size_t index, std::size_t const size, Value const value ) noexcept {
    assert( index < size );
    std::size_t steps{ 0 };
    while ( static_cast<Value>( runs[ index ].end ) < value ) {
        if ( ++index == size ) {
            return size;
        }
        if ( ++steps == linear_run_steps ) {
            return stride_to_run_reaching( runs, index, size, value );
        }
    }
    return index;
}

// array∩run written directly into caller-supplied output (same OutVector
// contract as filter_array_bitset_into: reusable scratch or, on the hot combine
// path, the result container's own payload). Per-RUN slice copies over a
// monotone cursor: for each run, scan the (sorted) array forward past values
// below the run, then past the values it covers, and block-copy the covered
// slice in one memcpy. Same total element walk as a per-value merge, but the
// match span is emitted as a bulk copy instead of one compare+append per value,
// and both scans are perfectly predictable forward loops (a binary-search-per-
// run variant measured SLOWER on the ArrayRunAndFold bench — mispredicted
// probes beat its O(runs·log n) on real shapes). [croaring-ref: the block-copy
// shape of a downstream engine's run∩array kernel.]
//
// With a few array values to a run the kept values come one by one, and the loop or copy that moves the stretch of
// values at once only adds an exit test or a call to each (a mispredicted one when the stretches vary): the whole
// stretch form is the intersection's instantiation for lists with at least values_per_run_for_stretch_copy values to a
// run (the in-place filter below has the same two forms) and the difference's from values_per_run_for_difference_whole
// values to a run. The difference has the stepped form between: from values_per_run_for_difference_steps values to a
// run, as in the reference, the values before a run are copied in one loop and the values it covers are passed one at
// a time (up to covered_steps_before_gallop of them, then by a gallop, for a run that covers a long stretch).
template <typename Layout, typename OutVector, typename CowPolicy, typename Keep, stretch_form Form>
[[ gnu::hot, gnu::noinline ]] inline void filter_array_run_into_with(
    array_cref<Layout, CowPolicy> const lhs,
    run_cref<Layout, CowPolicy> const rhs,
    OutVector & result
) {
    using low_type = typename Layout::low_type;
    // true_type: the intersection, false_type: the difference.
    constexpr bool keep_matches{ Keep::value };
    static_assert( !keep_matches || Form != stretch_form::stepped, "the stepped form is the difference's" );
    auto const * const keys{ lhs.values.data() };
    auto const card{ static_cast<std::size_t>( lhs.values.size() ) };
    resize_uninitialized( result, lhs.values.size() );
    auto * const out{ result.data() };
    std::size_t written{ 0 };
    std::size_t ap{ 0 };
    // Array-driven with a lazy run advance, the reference's shape: each array
    // value is tested against the current run, the run cursor moves only when a
    // value has passed it, and a gap before the next run is crossed by a
    // gallop. A run-driven form (gallop to each run's start and end, memcpy the
    // span) was measured against it: it loses on short runs — two gallops and a
    // libc call per run for a 20-element span put array∩run 12-19 % behind the
    // reference — and an inline copy in its place lost 1.7x on long runs, while
    // this loop is at parity on both. (run.end is inclusive.)
    // The difference (keep_matches == false) keeps what the run does not cover;
    // in the whole form the stretch it keeps before a run is bounded by a gallop
    // and moved in one copy.
    // [croaring-ref] deps/croaring/src/containers/mixed_intersection.c:array_run_container_intersection
    // [croaring-ref] deps/croaring/src/containers/mixed_andnot.c:array_run_container_andnot
    // The run cursor moves by run_reaching: one compare when the current run still reaches the value (the
    // adjacent-run shape), and a few array values against thousands of short runs cost O(values * log runs)
    // instead of O(runs).
    auto const * const runs   { rhs.runs.data() };
    auto const         run_end{ static_cast<std::size_t>( rhs.runs.size() ) };
    std::size_t        run_ix { 0 };
    auto const finish{ [ & ] {
        if constexpr ( !keep_matches ) {
            // past the last run: every remaining value misses
            std::copy_n( keys + ap, card - ap, out + written );
            written += card - ap;
        }
        resize_uninitialized( result, static_cast<std::uint32_t>( written ) );
    } };
    if ( run_end == 0 ) {
        // a run chunk emptied by removals and kept as a lazily erased slot holds no runs
        finish();
        return;
    }
    while ( ap < card ) {
        auto const value{ keys[ ap ] };
        run_ix = run_reaching( runs, run_ix, run_end, value );
        if ( run_ix == run_end ) {
            finish();
            return;
        }
        auto const & run{ runs[ run_ix ] };
        if constexpr ( !keep_matches && Form == stretch_form::per_value ) {
            // whether the run covers a value is a coin toss here: the value is written and kept only when it is not
            out[ written ] = value;
            written += value < static_cast<low_type>( run.begin );
            ++ap;
            continue;
        }
        if constexpr ( keep_matches && Form == stretch_form::per_value && intersect_few_values_per_run_without_branches ) {
            out[ written ] = value;
            written += value >= static_cast<low_type>( run.begin );
            ++ap;
            continue;
        }
        if ( value >= static_cast<low_type>( run.begin ) ) {
            if constexpr ( keep_matches ) {
                if constexpr ( Form == stretch_form::whole ) {
                    // the values up to the end of the run
                    auto const stretch_end{ static_cast<std::size_t>( run.end ) + 1U };
                    do {
                        out[ written++ ] = keys[ ap++ ];
                    } while ( ap < card && keys[ ap ] < stretch_end );
                } else {
                    out[ written++ ] = value;
                    ++ap;
                }
            } else if constexpr ( Form == stretch_form::whole ) {
                ap = gallop_forward_bisecting<true>( keys, ap, card, static_cast<low_type>( run.end ) );
            } else if constexpr ( Form == stretch_form::per_value ) {
                // a run covers a value or two here: each is passed as it is met
                ++ap;
            } else {
                // the values the run covers are stepped over, and past a few of them the rest are galloped over
                auto const end{ static_cast<low_type>( run.end ) };
                std::size_t steps{ 0 };
                while ( ++ap < card && keys[ ap ] <= end ) {
                    if ( ++steps == covered_steps_before_gallop ) {
                        ap = gallop_past_covered( keys, ap, card, end );
                        break;
                    }
                }
            }
        } else if constexpr ( keep_matches ) {
            ap = gallop_forward_bisecting<false>( keys, ap, card, static_cast<low_type>( run.begin ) );
        } else if constexpr ( Form == stretch_form::whole ) {
            auto const stretch_end{ gallop_forward_bisecting<false>( keys, ap, card, static_cast<low_type>( run.begin ) ) };
            std::copy_n( keys + ap, stretch_end - ap, out + written );
            written += stretch_end - ap;
            ap = stretch_end;
        } else if constexpr ( Form == stretch_form::stepped ) {
            // the values before the run
            auto const begin{ static_cast<low_type>( run.begin ) };
            do {
                out[ written++ ] = keys[ ap ];
            } while ( ++ap < card && keys[ ap ] < begin );
        } else {
            out[ written++ ] = value;
            ++ap;
        }
    }
    resize_uninitialized( result, static_cast<std::uint32_t>( written ) );
}

template <typename Layout, typename OutVector, typename CowPolicy = cow_value_semantics, typename Keep = std::true_type>
[[ gnu::hot ]] inline void filter_array_run_into(
    array_cref<Layout, CowPolicy> const lhs,
    run_cref<Layout, CowPolicy> const rhs,
    OutVector & result,
    Keep = {}
) {
    auto const values{ static_cast<std::size_t>( lhs.values.size() ) };
    auto const runs{ static_cast<std::size_t>( rhs.runs.size() ) };
    if constexpr ( Keep::value ) {
        if ( values >= runs * values_per_run_for_stretch_copy ) {
            filter_array_run_into_with<Layout, OutVector, CowPolicy, Keep, stretch_form::whole>( lhs, rhs, result );
        } else {
            filter_array_run_into_with<Layout, OutVector, CowPolicy, Keep, stretch_form::per_value>( lhs, rhs, result );
        }
    } else if ( values >= runs * values_per_run_for_difference_whole ) {
        filter_array_run_into_with<Layout, OutVector, CowPolicy, Keep, stretch_form::whole>( lhs, rhs, result );
    } else if ( values >= runs * values_per_run_for_difference_steps ) {
        filter_array_run_into_with<Layout, OutVector, CowPolicy, Keep, stretch_form::stepped>( lhs, rhs, result );
    } else {
        filter_array_run_into_with<Layout, OutVector, CowPolicy, Keep, stretch_form::per_value>( lhs, rhs, result );
    }
}

template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline small_array_values<typename Layout::low_type> intersect_array_run(
    array_cref<Layout, CowPolicy> const lhs,
    run_cref<Layout, CowPolicy> const rhs
) {
    small_array_values<typename Layout::low_type> result;
    filter_array_run_into<Layout>( lhs, rhs, result );
    return result;
}

template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline small_array_values<typename Layout::low_type> difference_array_run(
    array_cref<Layout, CowPolicy> const lhs,
    run_cref<Layout, CowPolicy> const rhs
) {
    small_array_values<typename Layout::low_type> result;
    filter_array_run_into<Layout>( lhs, rhs, result, std::false_type{} );
    return result;
}

// The survivor cursor of the membership filters below and the test they add to it. The reference counts survivors in a
// 32-bit int and adds "1 minus the bit" for the difference; on AArch64 that is one shift of the word by the key's own
// low six bits and one bit clear (BIC) against 1, and it is so only while the cursor is 32 bits wide: a 64-bit cursor
// makes the compiler spell it as a not and an and-immediate, one instruction more per value. Where there is a bit test
// with a carry (x86-64) the mask test is the shorter spelling and the cursor stays pointer-wide.
// [croaring-ref] deps/croaring/src/containers/mixed_andnot.c:array_bitset_container_andnot
#if defined( __aarch64__ ) || defined( _M_ARM64 )
using survivor_cursor = std::uint32_t;
[[ gnu::always_inline ]] constexpr survivor_cursor bitset_key_is_clear( std::uint64_t const word, std::uint32_t const key ) noexcept {
    return 1U - static_cast<survivor_cursor>( ( word >> ( key & 63U ) ) & 1U );
}
#else
using survivor_cursor = std::size_t;
[[ gnu::always_inline ]] constexpr survivor_cursor bitset_key_is_clear( std::uint64_t const word, std::uint32_t const key ) noexcept {
    return ( word & ( std::uint64_t{ 1 } << ( key & 63U ) ) ) == 0;
}
#endif

// Membership filter of a sorted array against a bitset — array∩bitset for
// keep_matches == true, array\bitset for keep_matches == false — written directly
// into a caller-supplied output. OutVector is the same contract as
// combine_array_array_into: a reusable small_array_values scratch, or (on the hot
// combine path) the result container's own payload_vector, which lets the caller
// skip the intermediate scratch allocation and the scratch→payload copy that
// make_container_from_sorted_vector otherwise pays per call.
template <typename Layout, typename OutVector, typename CowPolicy = cow_value_semantics>
[[ gnu::hot ]] inline void filter_array_bitset_into(
    array_cref<Layout, CowPolicy> const lhs,
    bitset_cref<Layout, CowPolicy> const rhs,
    bool const keep_matches,
    OutVector & result
) {
    resize_uninitialized( result, lhs.values.size() );
    auto const * const keys{ lhs.values.data() };
    auto const card{ static_cast<std::size_t>( lhs.values.size() ) };
    auto * const out{ result.data() };
    if ( card == 0 ) [[ unlikely ]] {
        return;
    }
    // Flat branchless per-key probe for both polarities (CRoaring's mixed_intersection.c rationale: an
    // unpredictable match pattern costs more in mispredicted branches than an unconditional store + arithmetic
    // advance).
    // Hoist the word base once (matches CRoaring's direct words[] access) and
    // specialize polarity so the inner loop is `+= bit` / `+= 1-bit` with no
    // boolean compare against keep_matches.
    auto const * const words{ rhs.words.begin() };
    // Indexed survivor cursor, as in filter_array_bitset_inplace — see the note
    // there for the paired measurement that settled the form.
    survivor_cursor kept{ 0 };
    if ( keep_matches ) {
        for ( std::size_t i{ 0 }; i < card; ++i ) {
            auto const value{ keys[ i ] };
            out[ kept ] = value;
            kept += ( words[ static_cast<std::size_t>( value ) >> 6U ] &
                      ( std::uint64_t{ 1 } << ( value & 63U ) ) ) != 0;
        }
    } else {
        for ( std::size_t i{ 0 }; i < card; ++i ) {
            auto const value{ keys[ i ] };
            out[ kept ] = value;
            kept += bitset_key_is_clear( words[ static_cast<std::size_t>( value ) >> 6U ], value );
        }
    }
    resize_uninitialized( result, kept );
}

template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline small_array_values<typename Layout::low_type> filter_array_bitset(
    array_cref<Layout, CowPolicy> const lhs,
    bitset_cref<Layout, CowPolicy> const rhs,
    bool const keep_matches
) {
    small_array_values<typename Layout::low_type> result;
    filter_array_bitset_into<Layout>( lhs, rhs, keep_matches, result );
    return result;
}

// In-place membership filter of `arr` against `bitset` — array∩bitset for
// keep_matches == true, array\bitset for keep_matches == false. The result is a
// subset of the input, so it compacts within arr's own payload — the write cursor
// never overtakes the read cursor (out advances 0 or 1 per element, in advances 1,
// so out <= in throughout), no allocation, no representation change
// (|result| <= |arr| < the bitset threshold ⇒ still an array). The array∩array
// sibling merges into a caller payload via combine_array_array_into; this is the
// array-vs-bitset in-place form used by the sole-referent fast paths of
// operator&= (keep) and operator-= (drop).
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[ gnu::hot ]] inline void filter_array_bitset_inplace(
    array_ref<Layout, CowPolicy> arr,
    bitset_cref<Layout, CowPolicy> const bitset,
    bool const keep_matches = true
) {
    auto * const base{ arr.values.data() };
    auto const card{ static_cast<std::size_t>( arr.values.size() ) };
    // Flat branchless probe for both polarities. A downstream engine's prior
    // in-place array-x-bitset compaction attempt with a word-spanning walk
    // found that reading keys shortly after writing survivors a few slots
    // behind in the same cache line stalls the store buffer, and the flat
    // probe keeps that window minimal.
    // Polarity specialized + words base hoisted (same as filter_array_bitset_into).
    auto const * const words{ bitset.words.begin() };
    // Indexed survivor cursor (not an advancing output POINTER) plus a mask
    // membership test (not shift-and-1) on x86-64. Both are load-bearing there and
    // they split by polarity — isolated against each other in a dedicated build,
    // paired and interleaved with the reference implementation on a pinned core,
    // min-of-runs, 64-element probe against a dense block (us/op):
    //   intersect: 0.1061 -> 0.0956 (cursor) -> 0.0939 (both)
    //   subtract : 0.1143 -> 0.1093 (cursor) -> 0.0942 (both)
    // The cursor keeps the store address a plain base+index instead of extending
    // the loop-carried pointer chain, which is what the intersect side was paying;
    // the mask test drops the subtract side's `1 - bit` negation (bt+setnc against
    // shift+and+sub), which is what dominates there. On AArch64 the subtract side
    // takes the reference's `1 - bit` (see bitset_key_is_clear): there it is a bit
    // clear of the shifted word, one instruction fewer than the mask test.
    // ⛔ Do not re-attribute this to the cursor alone.
    // [croaring-ref] src/containers/mixed_andnot.c:array_bitset_container_andnot
    // uses both forms.
    survivor_cursor kept{ 0 };
    if ( keep_matches ) {
        for ( std::size_t i{ 0 }; i < card; ++i ) {
            auto const value{ base[ i ] };
            base[ kept ] = value;
            kept += ( words[ static_cast<std::size_t>( value ) >> 6U ] &
                      ( std::uint64_t{ 1 } << ( value & 63U ) ) ) != 0;
        }
    } else {
        for ( std::size_t i{ 0 }; i < card; ++i ) {
            auto const value{ base[ i ] };
            base[ kept ] = value;
            kept += bitset_key_is_clear( words[ static_cast<std::size_t>( value ) >> 6U ], value );
        }
    }
    arr.values.resize_uninitialized( static_cast<std::uint32_t>( kept ) );
}

// In-place membership filter of `arr` against a run list — array∩run for
// keep_matches == true, array\run for keep_matches == false. Same contract as
// filter_array_bitset_inplace above (result ⊆ input, forward compaction within
// arr's own payload, no allocation, stays an array). The walk is
// filter_array_run_into's array-driven shape, the reference's: each array value
// is tested against the current run, the run cursor moves only when a value has
// passed it, and a stretch the filter drops (the gap before a run for ∩, the
// run's cover for \) is crossed by a gallop. A kept value is written on its own,
// or, in the LongStretches form, with the values it keeps with it, bounded by
// a gallop and moved as one block: the values up to the end of the run for the
// intersection, before the next run for the difference. The intersection copies
// a stretch whose run ends within run_span_for_block_move values one value at a
// time instead (a gallop and a libc call per stretch lose on the short runs of
// many). A value is never written ahead of where it was read, so the compaction
// needs no scratch.
// [croaring-ref] deps/croaring/src/containers/mixed_intersection.c:array_run_container_intersection
// [croaring-ref] deps/croaring/src/containers/mixed_andnot.c:array_run_container_andnot
template <typename Layout, typename CowPolicy, bool LongStretches>
[[ gnu::hot, gnu::noinline ]] inline void filter_array_run_inplace_with(
    array_ref<Layout, CowPolicy> arr,
    run_cref<Layout, CowPolicy> const rhs,
    bool const keep_matches
) {
    using low_type = typename Layout::low_type;
    auto * const base{ arr.values.data() };
    auto const card{ static_cast<std::size_t>( arr.values.size() ) };
    std::size_t out{ 0 };
    std::size_t in { 0 };
    // Closes the filter. It is called from the two places the walk can end, and a call to it is a visible part of a
    // pair when the arrays are short, so it is part of the kernel's own body.
    auto const finish{ [ & ] [[ gnu::always_inline ]] () {
        if ( !keep_matches ) {
            // past the last run: every remaining value misses
            std::memmove( base + out, base + in, ( card - in ) * sizeof( *base ) );
            out += card - in;
        }
        arr.values.resize_uninitialized( static_cast<std::uint32_t>( out ) );
    } };
    auto const * const runs   { rhs.runs.data() };
    auto const         run_end{ static_cast<std::size_t>( rhs.runs.size() ) };
    std::size_t        run_ix { 0 };
    if ( run_end == 0 ) {
        // a run chunk emptied by removals and kept as a lazily erased slot holds no runs
        finish();
        return;
    }
    while ( in < card ) {
        auto const value{ base[ in ] };
        run_ix = run_reaching( runs, run_ix, run_end, value );
        if ( run_ix == run_end ) {
            finish();
            return;
        }
        auto const & run{ runs[ run_ix ] };
        bool const in_run{ value >= static_cast<low_type>( run.begin ) };
        if constexpr ( !LongStretches && intersect_few_values_per_run_without_branches ) {
            // few values to a run: each is stored and kept or not by its compare, with no branch (see filter_array_run_into_with)
            base[ out ] = value;
            out += static_cast<std::size_t>( in_run == keep_matches );
            ++in;
            continue;
        }
        if ( in_run == keep_matches ) {
            // the kept stretch: the values up to the end of the run (intersection) or to the start of the next run (difference)
            if constexpr ( LongStretches ) {
                if ( keep_matches && static_cast<std::size_t>( run.end ) - value < run_span_for_block_move ) {
                    auto const stretch_end{ static_cast<std::size_t>( run.end ) + 1U };
                    do {
                        base[ out++ ] = base[ in++ ];
                    } while ( in < card && base[ in ] < stretch_end );
                } else {
                    auto const stretch_end{ keep_matches
                        ? gallop_forward_bisecting<true >( base, in, card, static_cast<low_type>( run.end ) )
                        : gallop_forward_bisecting<false>( base, in, card, static_cast<low_type>( run.begin ) ) };
                    std::memmove( base + out, base + in, ( stretch_end - in ) * sizeof( *base ) );
                    out += stretch_end - in;
                    in = stretch_end;
                }
            } else {
                base[ out++ ] = value;
                ++in;
            }
        } else if ( in_run ) {
            in = gallop_forward_bisecting<true >( base, in, card, static_cast<low_type>( run.end ) );
        } else {
            in = gallop_forward_bisecting<false>( base, in, card, static_cast<low_type>( run.begin ) );
        }
    }
    finish();
}

template <typename Layout, typename CowPolicy = cow_value_semantics>
[[ gnu::hot ]] inline void filter_array_run_inplace(
    array_ref<Layout, CowPolicy> arr,
    run_cref<Layout, CowPolicy> const rhs,
    bool const keep_matches = true
) {
    if ( arr.values.size() >= rhs.runs.size() * values_per_run_for_stretch_copy ) {
        filter_array_run_inplace_with<Layout, CowPolicy, true>( arr, rhs, keep_matches );
    } else {
        filter_array_run_inplace_with<Layout, CowPolicy, false>( arr, rhs, keep_matches );
    }
}

template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline word_array<Layout> combine_bitset_array_words(
    bitset_cref<Layout, CowPolicy> const bitset,
    array_cref<Layout, CowPolicy> const array,
    set_operation const op
) {
    auto words{ bitset.words.as_array() };
    if ( op == set_operation::bit_and ) {
        words.fill( 0 );
    }

    for ( auto const value : array.values ) {
        auto const word_index{ static_cast<std::size_t>( value ) >> 6U };
        auto const bit_index{ static_cast<unsigned>( value ) & 63U };
        auto const mask{ std::uint64_t{ 1 } << bit_index };
        switch ( op ) {
            case set_operation::bit_or:
                words[ word_index ] |= mask;
                break;
            case set_operation::bit_and:
                words[ word_index ] |= bitset.words[ word_index ] & mask;
                break;
            case set_operation::bit_andnot:
                words[ word_index ] &= ~mask;
                break;
            case set_operation::bit_xor:
                words[ word_index ] ^= mask;
                break;
        }
    }
    return words;
}

} // namespace frsr::roaring::detail
