#pragma once

#include <frsr/roaring/containers.hpp>
#include <frsr/roaring/hw_info.hpp>
#include <frsr/roaring/popcount_words.hpp>

#if defined( __x86_64__ ) || defined( _M_X64 )
#include <immintrin.h>
#endif
#if defined( __ARM_NEON ) && defined( __aarch64__ )
#include <arm_neon.h>
#endif
#include <frsr/roaring/tuning.hpp>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace frsr::roaring::detail {

#if FRSR_ROARING_X86_V4

FRSR_ROARING_X86_V4_KERNEL
[[nodiscard]] inline std::size_t combine_words_into_popcount_v4(
    std::uint64_t * const out, std::uint64_t const * const a, std::uint64_t const * const b,
    std::size_t const n, set_operation const op
) noexcept {
    // Fused single pass: with VPOPCNTDQ the popcount no longer serializes the
    // combine (the reason the baseline template keeps two passes), and a second
    // 8 KB read through a separate noinline call measurably loses.
    std::size_t cardinality{ 0 };
    switch ( op ) {
        case set_operation::bit_or:
            for ( std::size_t i{ 0 }; i < n; ++i ) { out[ i ] = a[ i ] |  b[ i ]; cardinality += static_cast<std::size_t>( std::popcount( out[ i ] ) ); }
            break;
        case set_operation::bit_and:
            for ( std::size_t i{ 0 }; i < n; ++i ) { out[ i ] = a[ i ] &  b[ i ]; cardinality += static_cast<std::size_t>( std::popcount( out[ i ] ) ); }
            break;
        case set_operation::bit_andnot:
            for ( std::size_t i{ 0 }; i < n; ++i ) { out[ i ] = a[ i ] & ~b[ i ]; cardinality += static_cast<std::size_t>( std::popcount( out[ i ] ) ); }
            break;
        case set_operation::bit_xor:
            for ( std::size_t i{ 0 }; i < n; ++i ) { out[ i ] = a[ i ] ^  b[ i ]; cardinality += static_cast<std::size_t>( std::popcount( out[ i ] ) ); }
            break;
    }
    return cardinality;
}

// In-place form: a[i] = a[i] OP b[i]. Not the materializing kernel with out == a —
// clang versions that loop on an out/a overlap check, and the aliasing call
// takes the scalar fallback (measured 1.6x slower than the baseline tile loop).
FRSR_ROARING_X86_V4_KERNEL
[[nodiscard]] inline std::size_t combine_words_inplace_popcount_v4(
    std::uint64_t * const a, std::uint64_t const * const b, std::size_t const n, set_operation const op
) noexcept {
    std::size_t cardinality{ 0 };
    switch ( op ) {
        case set_operation::bit_or:
            for ( std::size_t i{ 0 }; i < n; ++i ) { a[ i ] |=  b[ i ]; cardinality += static_cast<std::size_t>( std::popcount( a[ i ] ) ); }
            break;
        case set_operation::bit_and:
            for ( std::size_t i{ 0 }; i < n; ++i ) { a[ i ] &=  b[ i ]; cardinality += static_cast<std::size_t>( std::popcount( a[ i ] ) ); }
            break;
        case set_operation::bit_andnot:
            for ( std::size_t i{ 0 }; i < n; ++i ) { a[ i ] &= ~b[ i ]; cardinality += static_cast<std::size_t>( std::popcount( a[ i ] ) ); }
            break;
        case set_operation::bit_xor:
            for ( std::size_t i{ 0 }; i < n; ++i ) { a[ i ] ^=  b[ i ]; cardinality += static_cast<std::size_t>( std::popcount( a[ i ] ) ); }
            break;
    }
    return cardinality;
}

FRSR_ROARING_X86_V4_KERNEL
inline void or_words_inplace_v4( std::uint64_t * const a, std::uint64_t const * const b, std::size_t const n ) noexcept {
    for ( std::size_t i{ 0 }; i < n; ++i ) { a[ i ] |= b[ i ]; }
}

FRSR_ROARING_X86_V4_KERNEL
[[nodiscard]] inline std::size_t copy_popcount_words_v4( std::uint64_t * const out, std::uint64_t const * const words, std::size_t const n ) noexcept {
    std::size_t cardinality{ 0 };
    for ( std::size_t i{ 0 }; i < n; ++i ) {
        auto const word{ words[ i ] };
        out[ i ] = word;
        cardinality += static_cast<std::size_t>( std::popcount( word ) );
    }
    return cardinality;
}

FRSR_ROARING_X86_V4_KERNEL
[[nodiscard]] inline std::size_t and_popcount_words_v4( std::uint64_t const * const a, std::uint64_t const * const b, std::size_t const n ) noexcept {
    // Four registers a step, each counted into a sum of its own. Written out: left to the compiler, the plain loop
    // comes out a register a step from one of them.
    auto sum0{ _mm512_setzero_si512() };
    auto sum1{ _mm512_setzero_si512() };
    auto sum2{ _mm512_setzero_si512() };
    auto sum3{ _mm512_setzero_si512() };
    std::size_t i{ 0 };
    for ( ; i + 32 <= n; i += 32 ) {
        sum0 = _mm512_add_epi64( sum0, _mm512_popcnt_epi64( _mm512_and_si512( _mm512_loadu_si512( a + i +  0 ), _mm512_loadu_si512( b + i +  0 ) ) ) );
        sum1 = _mm512_add_epi64( sum1, _mm512_popcnt_epi64( _mm512_and_si512( _mm512_loadu_si512( a + i +  8 ), _mm512_loadu_si512( b + i +  8 ) ) ) );
        sum2 = _mm512_add_epi64( sum2, _mm512_popcnt_epi64( _mm512_and_si512( _mm512_loadu_si512( a + i + 16 ), _mm512_loadu_si512( b + i + 16 ) ) ) );
        sum3 = _mm512_add_epi64( sum3, _mm512_popcnt_epi64( _mm512_and_si512( _mm512_loadu_si512( a + i + 24 ), _mm512_loadu_si512( b + i + 24 ) ) ) );
    }
    auto cardinality{ static_cast<std::size_t>( _mm512_reduce_add_epi64( _mm512_add_epi64( _mm512_add_epi64( sum0, sum1 ), _mm512_add_epi64( sum2, sum3 ) ) ) ) };
    for ( ; i < n; ++i ) { cardinality += static_cast<std::size_t>( std::popcount( a[ i ] & b[ i ] ) ); }
    return cardinality;
}

#endif // FRSR_ROARING_X86_V4

// Whether four words in a row hold no value, or every value: one VPTEST where the build has AVX2 (written out, as
// a compiler may take the four-word AND compared against all ones for a minimum and compute that in vectors).
[[ nodiscard, gnu::always_inline ]] inline bool four_words_empty( std::uint64_t const * const words ) noexcept {
#if defined( __AVX2__ )
    auto const four{ _mm256_loadu_si256( reinterpret_cast<__m256i const *>( words ) ) };
    return _mm256_testz_si256( four, four ) != 0;
#else
    return ( words[ 0 ] | words[ 1 ] | words[ 2 ] | words[ 3 ] ) == 0;
#endif
}
[[ nodiscard, gnu::always_inline ]] inline bool four_words_full( std::uint64_t const * const words ) noexcept {
#if defined( __AVX2__ )
    auto const four{ _mm256_loadu_si256( reinterpret_cast<__m256i const *>( words ) ) };
    return _mm256_testc_si256( four, _mm256_set1_epi64x( -1 ) ) != 0;
#else
    return ( words[ 0 ] & words[ 1 ] & words[ 2 ] & words[ 3 ] ) == ~std::uint64_t{ 0 };
#endif
}

// The index at which the stretch of words equal to `value` that starts at `index` ends (`end` at most).
#if FRSR_ROARING_X86_V4
FRSR_ROARING_X86_V4_KERNEL
[[nodiscard]] inline std::size_t end_of_equal_words_v4( std::uint64_t const * const words, std::size_t index, std::size_t const end, std::uint64_t const value ) noexcept {
    auto const lanes{ _mm512_set1_epi64( static_cast<long long>( value ) ) };
    for ( ; index + 8 <= end; index += 8 ) {
        auto const differing{ _mm512_cmpneq_epi64_mask( _mm512_loadu_si512( words + index ), lanes ) };
        if ( differing != 0 ) {
            return index + static_cast<std::size_t>( std::countr_zero( static_cast<unsigned>( differing ) ) );
        }
    }
    while ( index < end && words[ index ] == value ) {
        ++index;
    }
    return index;
}
#endif
// The same for the empty words (Full == false) or the full ones: four words at a time here, and a stretch that has
// gone on for eight words is followed a register at a time on the AVX-512 tier.
template <bool Full>
[[ nodiscard, gnu::always_inline ]] inline std::size_t end_of_whole_words( std::uint64_t const * const words, std::size_t index, std::size_t const end ) noexcept {
    constexpr auto value{ Full ? ~std::uint64_t{ 0 } : std::uint64_t{ 0 } };
    [[maybe_unused]] unsigned steps{ 0 };
    while ( index + 4U <= end && ( Full ? four_words_full( words + index ) : four_words_empty( words + index ) ) ) {
        index += 4U;
#if FRSR_ROARING_X86_V4
        if ( ++steps == 2U && have_x86_v4() ) {
            return end_of_equal_words_v4( words, index, end, value );
        }
#endif
    }
    while ( index < end && words[ index ] == value ) {
        ++index;
    }
    return index;
}

// How many of `n` words are neither empty nor full: compares a register at a time on the AVX-512 tier, elsewhere
// the plain loop.
#if FRSR_ROARING_X86_V4
FRSR_ROARING_X86_V4_KERNEL
[[nodiscard]] inline std::size_t partly_set_words_v4( std::uint64_t const * const words, std::size_t const n ) noexcept {
    std::size_t count{ 0 };
    for ( std::size_t i{ 0 }; i < n; ++i ) { count += static_cast<std::size_t>( ( words[ i ] != 0 ) & ( words[ i ] != ~std::uint64_t{ 0 } ) ); }
    return count;
}
#endif
[[nodiscard]] inline std::size_t partly_set_words( std::uint64_t const * const words, std::size_t const n ) noexcept {
#if FRSR_ROARING_X86_V4
    if ( have_x86_v4() ) [[likely]] {
        return partly_set_words_v4( words, n );
    }
#endif
    std::size_t count{ 0 };
    for ( std::size_t i{ 0 }; i < n; ++i ) { count += static_cast<std::size_t>( ( words[ i ] != 0 ) & ( words[ i ] != ~std::uint64_t{ 0 } ) ); }
    return count;
}

// Copies `n` words and returns their set-bit count, in one pass: the AVX-512 tier counts with VPOPCNTQ as it copies,
// elsewhere the plain fused loop.
[[nodiscard]] inline std::size_t copy_popcount_words( std::uint64_t * const out, std::uint64_t const * const words, std::size_t const n ) noexcept {
#if FRSR_ROARING_X86_V4
    if ( have_x86_v4() ) [[likely]] {
        return copy_popcount_words_v4( out, words, n );
    }
#endif
    std::size_t cardinality{ 0 };
    for ( std::size_t i{ 0 }; i < n; ++i ) {
        auto const word{ words[ i ] };
        out[ i ] = word;
        cardinality += static_cast<std::size_t>( std::popcount( word ) );
    }
    return cardinality;
}

// The in-place kernels that move the header cardinality by the number of bits they change are exact only
// if it is exact on entry. A bitset left by a lazy word kernel (the bulk-union accumulator) has a stale
// count until the whole fold is repaired, and an eager operation may meet it first: writing an adjusted
// count would mark the header exact with a wrong value. Counting the words first keeps the update right.
template <typename Layout, typename CowPolicy>
inline void settle_stale_cardinality( bitset_ref<Layout, CowPolicy> lhs ) noexcept {
    if ( !lhs.cardinality_valid() ) [[unlikely]] {
        auto const & words{ lhs.words.as_array() };
        lhs.cardinality = static_cast<std::uint32_t>( popcount_words( words.data(), words.size() ) );
    }
}

#if defined( __ARM_NEON ) && defined( __aarch64__ )
// Eight words a step: the byte counts of four registers are added in pairs and widened into two sums of 16-bit
// lanes. A lane gains at most 32 a step, so the sums are folded into the total before 2000 steps have passed.
// [croaring-ref] deps/croaring/src/containers/bitset.c:bitset_container_and_justcard (CROARING_USENEON)
[[ nodiscard, gnu::hot ]] inline std::size_t and_popcount_words_neon( std::uint64_t const * const a, std::uint64_t const * const b, std::size_t const n ) noexcept {
    constexpr std::size_t words_per_fold{ 8 * 2000 };
    auto const counted{ [ = ]( std::size_t const at ) noexcept {
        return vcntq_u8( vreinterpretq_u8_u64( vandq_u64( vld1q_u64( a + at ), vld1q_u64( b + at ) ) ) );
    } };
    std::size_t cardinality{ 0 };
    std::size_t i{ 0 };
    while ( i + 8 <= n ) {
        auto const fold_end{ i + std::min( words_per_fold, ( ( n - i ) / 8 ) * 8 ) };
        auto sum0{ vdupq_n_u16( 0 ) };
        auto sum1{ vdupq_n_u16( 0 ) };
        for ( ; i < fold_end; i += 8 ) {
            sum0 = vpadalq_u8( sum0, vaddq_u8( counted( i + 0 ), counted( i + 2 ) ) );
            sum1 = vpadalq_u8( sum1, vaddq_u8( counted( i + 4 ), counted( i + 6 ) ) );
        }
        cardinality += vaddlvq_u16( sum0 ) + vaddlvq_u16( sum1 );
    }
    for ( ; i < n; ++i ) { cardinality += static_cast<std::size_t>( std::popcount( a[ i ] & b[ i ] ) ); }
    return cardinality;
}
#endif

// Set-bit count of the AND of two `n`-word blocks, without storing it.
// [croaring-ref] deps/croaring/src/containers/bitset.c:bitset_container_and_justcard
[[nodiscard]] inline std::size_t and_popcount_words( std::uint64_t const * const a, std::uint64_t const * const b, std::size_t const n ) noexcept {
#if FRSR_ROARING_X86_V4
    if ( have_x86_v4() ) [[likely]] {
        return and_popcount_words_v4( a, b, n );
    }
#endif
#if defined( __ARM_NEON ) && defined( __aarch64__ )
    return and_popcount_words_neon( a, b, n );
#else
    std::size_t cardinality{ 0 };
    for ( std::size_t i{ 0 }; i < n; ++i ) { cardinality += static_cast<std::size_t>( std::popcount( a[ i ] & b[ i ] ) ); }
    return cardinality;
#endif
}

#if FRSR_ROARING_X86_V4
namespace x86_v4 {

// The byte indices 0..63: VPCOMPRESSB under a word's bits keeps the positions of its set bits, in order.
alignas( 64 ) inline constexpr std::uint8_t byte_indices[ 64 ]{
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
    48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
};

// The low `count` bits set, for a masked store of `count` values (0 to 64 of them). BZHI where the tier has it:
// a shift needs the 64 case told apart, which costs the word decoders a compare and a branch per word.
[[nodiscard]] FRSR_ROARING_X86_V4_HELPER
inline std::uint64_t low_lanes( unsigned const count ) noexcept {
#if FRSR_ROARING_X86_V4_DISPATCH || defined( __BMI2__ )
    return _bzhi_u64( ~std::uint64_t{ 0 }, count );
#else
    return count == 64U ? ~std::uint64_t{ 0 } : ( std::uint64_t{ 1 } << count ) - 1U;
#endif
}

// Writes the `count` set-bit positions of `word`, plus the 16-bit lanes of `base`, to `out`: VPCOMPRESSB compacts
// the byte indices the word names, which are widened to 16 bits and masked-stored (two halves when more than 32
// bits are set). A zero word writes nothing.
FRSR_ROARING_X86_V4_HELPER
inline void decode_word_uint16( std::uint64_t const word, unsigned const count, __m512i const base, __m512i const indices, std::uint16_t * const out ) noexcept {
    __m512i const packed{ _mm512_maskz_compress_epi8( static_cast<__mmask64>( word ), indices ) };
    auto const lanes{ low_lanes( count ) };
    _mm512_mask_storeu_epi16( out, static_cast<__mmask32>( lanes ),
        _mm512_add_epi16( base, _mm512_cvtepu8_epi16( _mm512_castsi512_si256( packed ) ) ) );
    if ( count > 32U ) {
        _mm512_mask_storeu_epi16( out + 32, static_cast<__mmask32>( lanes >> 32U ),
            _mm512_add_epi16( base, _mm512_cvtepu8_epi16( _mm512_extracti64x4_epi64( packed, 1 ) ) ) );
    }
}

// The same where `out` has room for 64 values whatever the count: whole stores, which cost less than masked ones,
// and the lanes past the count are overwritten by the next word or lie in that room.
FRSR_ROARING_X86_V4_HELPER
inline void decode_word_into_room_uint16( std::uint64_t const word, unsigned const count, __m512i const base, __m512i const indices, std::uint16_t * const out ) noexcept {
    __m512i const packed{ _mm512_maskz_compress_epi8( static_cast<__mmask64>( word ), indices ) };
    _mm512_storeu_si512( out, _mm512_add_epi16( base, _mm512_cvtepu8_epi16( _mm512_castsi512_si256( packed ) ) ) );
    if ( count > 32U ) {
        _mm512_storeu_si512( out + 32, _mm512_add_epi16( base, _mm512_cvtepu8_epi16( _mm512_extracti64x4_epi64( packed, 1 ) ) ) );
    }
}

// The values a block holds past its whole groups of eight words, one bit at a time.
inline void extract_setbits_tail_uint16(
    std::uint64_t const * const words, std::size_t i, std::size_t const n, std::uint16_t * out, [[ maybe_unused ]] std::uint16_t const * const end
) noexcept {
    for ( auto value_base{ static_cast<std::uint32_t>( i * 64 ) }; i < n && out < end; ++i, value_base += 64 ) {
        for ( auto word{ words[ i ] }; word != 0; word &= word - 1 ) {
            *out++ = static_cast<std::uint16_t>( value_base + static_cast<std::uint32_t>( std::countr_zero( word ) ) );
        }
    }
    assert( out == end );
}

// Where a run of words of a full block has been decoded to: the next word, the next output slot and the lanes
// that hold the first value of that word.
struct dense_decode_state {
    std::size_t     index;
    std::uint16_t * out;
    __m512i         base;
};

// Decodes the words from `index` up to `last` (a multiple of four further on), four at a step, for as long as
// `out` has room for the 256 values four words can hold. No word is looked at before it is decoded: in a block of
// two values a word or more a test of every few words costs more than the empty ones it would save, and where
// short runs lie scattered it is a branch no predictor follows. The loop is a function of its own: laid out
// inside its caller, the same instructions have been measured a quarter slower from g++.
FRSR_ROARING_X86_V4_KERNEL
inline dense_decode_state decode_dense_words(
    std::uint64_t const * const words, std::size_t i, std::size_t const last,
    std::uint16_t * out, std::uint16_t const * const end, __m512i base
) noexcept {
    auto const indices{ _mm512_load_si512( byte_indices ) };
    auto const inc64{ _mm512_set1_epi16( 64 ) };
    // four words hold 256 values at most: the room left is looked at once for the four
    for ( ; i + 4 <= last && static_cast<std::size_t>( end - out ) >= 4 * 64; i += 4 ) {
        for ( std::size_t j{ 0 }; j < 4; ++j ) {
            auto const word{ words[ i + j ] };
            auto const added{ static_cast<unsigned>( std::popcount( word ) ) };
            decode_word_into_room_uint16( word, added, base, indices, out );
            out += added;
            base = _mm512_add_epi16( base, inc64 );
        }
    }
    return { i, out, base };
}

// The decoder of a block of two values a word or more. A block that a subtracted run has emptied in long
// stretches is told apart by its yield: once 64 words in a row have given no value, each further 64 are looked at
// first (eight loads) and passed over whole while they hold none.
// [croaring-ref] deps/croaring/src/bitset_util.c:bitset_extract_setbits_avx512_uint16
FRSR_ROARING_X86_V4_KERNEL
inline void extract_setbits_dense_uint16(
    std::uint64_t const * const words, std::size_t const n, std::uint16_t * out, std::size_t const count
) noexcept {
    [[ maybe_unused ]] auto const * const end{ out + count };
    constexpr std::size_t stretch{ 64 };
    auto const inc_stretch{ _mm512_set1_epi16( static_cast<short>( stretch * 64 ) ) };
    auto base{ _mm512_setzero_si512() };
    std::size_t i{ 0 };
    bool barren{ false };
    while ( i + stretch <= n ) {
        if ( barren ) {
            auto any{ _mm512_loadu_si512( words + i ) };
            for ( std::size_t j{ 8 }; j < stretch; j += 8 ) {
                any = _mm512_or_si512( any, _mm512_loadu_si512( words + i + j ) );
            }
            if ( _mm512_test_epi64_mask( any, any ) == 0 ) {
                i   += stretch;
                base = _mm512_add_epi16( base, inc_stretch );
                continue;
            }
        }
        auto const decoded{ decode_dense_words( words, i, i + stretch, out, end, base ) };
        barren = decoded.out == out;
        out    = decoded.out;
        base   = decoded.base;
        if ( decoded.index != i + stretch ) {
            i = decoded.index;
            break;
        }
        i = decoded.index;
    }
    auto const indices{ _mm512_load_si512( byte_indices ) };
    auto const inc64{ _mm512_set1_epi16( 64 ) };
    for ( ; i < n && out < end; ++i ) {
        auto const word{ words[ i ] };
        auto const added{ static_cast<unsigned>( std::popcount( word ) ) };
        decode_word_uint16( word, added, base, indices, out );
        out += added;
        base = _mm512_add_epi16( base, inc64 );
    }
    assert( out == end );
}

// The decoder of a block of fewer than two values a word. Which words hold a value is as good as random to a
// branch predictor (one learns a few dozen blocks it is shown in turn, not the blocks of a real bitmap), so the
// decoder does not branch on it. The words that hold a value are first listed, 64 words at a step (their VPTESTMQ
// masks side by side are the mask under which VPCOMPRESSB keeps their indices), and then decoded one after
// another, as many steps as there are such words. The list is made for a stretch of the block at a time, short at
// first and a quarter of the block further on, and the decoder stops once `count` values are written instead of
// scanning the words past the last value: values clustered at the start of a block cost that start alone. For
// those the words of the first eight that hold a value are decoded one after another, as the reference decodes
// every eight, and the block ends there when they hold all its values; further on every whole group of words that
// all hold a value is decoded as it stands while no listed word waits before it.
FRSR_ROARING_X86_V4_KERNEL
inline void extract_setbits_sparse_uint16(
    std::uint64_t const * const words, std::size_t const n, std::uint16_t * out, std::size_t const count
) noexcept {
    auto const * const end{ out + count };
    auto const indices{ _mm512_load_si512( byte_indices ) };
    auto const inc64{ _mm512_set1_epi16( 64 ) };
    auto const whole_groups{ n & ~std::size_t{ 7 } };
    std::size_t i{ 0 };
    if ( whole_groups != 0 ) {
        auto const group{ _mm512_loadu_si512( words ) };
        auto nonzero{ static_cast<unsigned>( _mm512_test_epi64_mask( group, group ) ) };
        if ( nonzero == 0xFFU ) {
            // all eight hold a value: decoded as they stand
            auto base{ _mm512_setzero_si512() };
            for ( std::size_t j{ 0 }; j < 8; ++j ) {
                auto const word{ words[ j ] };
                auto const added{ static_cast<unsigned>( std::popcount( word ) ) };
                decode_word_uint16( word, added, base, indices, out );
                out += added;
                base = _mm512_add_epi16( base, inc64 );
            }
            nonzero = 0;
        }
        for ( ; nonzero != 0; nonzero &= nonzero - 1U ) {
            auto const j{ static_cast<unsigned>( std::countr_zero( nonzero ) ) };
            auto const word{ words[ j ] };
            auto const added{ static_cast<unsigned>( std::popcount( word ) ) };
            decode_word_uint16( word, added, _mm512_set1_epi16( static_cast<short>( j * 64U ) ), indices, out );
            out += added;
        }
        if ( out == end ) {
            return;
        }
        i = 8;
    }
    // the first value of each listed word; a whole vector of them is stored for each 64 words, so the last one may
    // run 63 lanes past those kept
    alignas( 64 ) std::uint16_t held[ 256 + 64 ];
    while ( i < whole_groups && out < end ) {
        auto const stretch_end{ std::min<std::size_t>( i < 64 ? 64 : i < 128 ? 128 : i < 256 ? 256 : i + 256, whole_groups ) };
        std::size_t holding{ 0 };
        while ( i < stretch_end ) {
            auto const groups{ std::min<std::size_t>( 8, ( stretch_end - i ) / 8 ) };
            std::uint64_t nonzero{ 0 };
            for ( std::size_t j{ 0 }; j < groups; ++j ) {
                auto const group{ _mm512_loadu_si512( words + i + 8 * j ) };
                nonzero |= std::uint64_t{ _mm512_test_epi64_mask( group, group ) } << ( 8 * j );
            }
            if ( nonzero != 0 ) [[ likely ]] {
                auto const first{ _mm512_set1_epi16( static_cast<short>( i * 64U ) ) };
                if ( holding == 0 ) {
                    auto const dense{ static_cast<std::size_t>( std::countr_one( nonzero ) ) & ~std::size_t{ 7 } };
                    auto base{ first };
                    for ( std::size_t j{ 0 }; j < dense; ++j ) {
                        auto const word{ words[ i + j ] };
                        auto const added{ static_cast<unsigned>( std::popcount( word ) ) };
                        decode_word_uint16( word, added, base, indices, out );
                        out += added;
                        base = _mm512_add_epi16( base, inc64 );
                    }
                    nonzero &= ~low_lanes( static_cast<unsigned>( dense ) );
                }
                auto const packed{ _mm512_maskz_compress_epi8( static_cast<__mmask64>( nonzero ), indices ) };
                _mm512_storeu_si512( held + holding     , _mm512_add_epi16( first, _mm512_slli_epi16( _mm512_cvtepu8_epi16( _mm512_castsi512_si256     ( packed    ) ), 6 ) ) );
                _mm512_storeu_si512( held + holding + 32, _mm512_add_epi16( first, _mm512_slli_epi16( _mm512_cvtepu8_epi16( _mm512_extracti64x4_epi64( packed, 1 ) ), 6 ) ) );
                holding += static_cast<unsigned>( std::popcount( nonzero ) );
            }
            i += groups * 8;
        }
        for ( std::size_t k{ 0 }; k < holding; ++k ) {
            auto const word{ words[ held[ k ] >> 6U ] };
            auto const added{ static_cast<unsigned>( std::popcount( word ) ) };
            decode_word_uint16( word, added, _mm512_set1_epi16( static_cast<short>( held[ k ] ) ), indices, out );
            out += added;
        }
    }
    extract_setbits_tail_uint16( words, i, n, out, end );
}

// AVX-512 VBMI2 set-bit decoder for one 8 KB block into the `count` 16-bit values its first `n` words hold (the
// array conversion passes the cardinality).
inline void extract_setbits_uint16(
    std::uint64_t const * const words, std::size_t const n, std::uint16_t * const out, std::size_t const count
) noexcept {
    if ( count >= 2 * n ) {
        extract_setbits_dense_uint16( words, n, out, count );
    } else {
        extract_setbits_sparse_uint16( words, n, out, count );
    }
}

// AVX-512 VBMI2 set-bit decoder into 32-bit values: the same byte-index compress
// as the uint16 form, widened to 32 bits in blocks of 16 and masked-stored, so a
// store writes exactly the values it produced (an exactly-sized output buffer
// needs no padding) and only the ceil(popcount/16) blocks that carry a value are
// computed — a bitset container is usually well under half full.
// [croaring-ref] deps/croaring/src/bitset_util.c:bitset_extract_setbits_avx512
FRSR_ROARING_X86_V4_KERNEL
inline std::uint32_t * extract_setbits_uint32(
    std::uint64_t const * const words, std::size_t const n,
    std::uint32_t * out, std::uint32_t * const out_end, std::uint32_t const base
) noexcept {
    __m512i       base_lanes{ _mm512_set1_epi32( static_cast<int>( base ) ) };
    __m512i const inc64     { _mm512_set1_epi32( 64 ) };
    __m512i const indices   { _mm512_load_si512( byte_indices ) };
    std::size_t index{ 0 };
    FRSR_ROARING_LOOP_ALIGN for ( ; index < n; ++index ) {
        auto const word{ words[ index ] };
        if ( word != 0 ) {
            auto const count{ static_cast<std::size_t>( std::popcount( word ) ) };
            if ( out + count > out_end ) { break; }
            __m512i const packed{ _mm512_maskz_compress_epi8( static_cast<__mmask64>( word ), indices ) };
            std::uint64_t const lanes{ ~std::uint64_t{ 0 } >> ( 64U - count ) };  // count is 1..64 here
            _mm512_mask_storeu_epi32( out, static_cast<__mmask16>( lanes ),
                _mm512_add_epi32( base_lanes, _mm512_cvtepu8_epi32( _mm512_castsi512_si128( packed ) ) ) );
            if ( count > 16 ) {
                _mm512_mask_storeu_epi32( out + 16, static_cast<__mmask16>( lanes >> 16 ),
                    _mm512_add_epi32( base_lanes, _mm512_cvtepu8_epi32( _mm512_extracti32x4_epi32( packed, 1 ) ) ) );
                if ( count > 32 ) {
                    _mm512_mask_storeu_epi32( out + 32, static_cast<__mmask16>( lanes >> 32 ),
                        _mm512_add_epi32( base_lanes, _mm512_cvtepu8_epi32( _mm512_extracti32x4_epi32( packed, 2 ) ) ) );
                    if ( count > 48 ) {
                        _mm512_mask_storeu_epi32( out + 48, static_cast<__mmask16>( lanes >> 48 ),
                            _mm512_add_epi32( base_lanes, _mm512_cvtepu8_epi32( _mm512_extracti32x4_epi32( packed, 3 ) ) ) );
                    }
                }
            }
            out += count;
        }
        base_lanes = _mm512_add_epi32( base_lanes, inc64 );
    }
    // Tail: whatever the capacity guard above stopped short of.
    auto value_base{ base + static_cast<std::uint32_t>( index * 64 ) };
    for ( ; index < n && out < out_end; ++index, value_base += 64 ) {
        auto word{ words[ index ] };
        while ( word != 0 && out < out_end ) {
            *out++ = value_base + static_cast<std::uint32_t>( std::countr_zero( word ) );
            word &= word - 1;
        }
    }
    return out;
}

// Writes the 16 byte values of `bytes` the low 16 bits of `lanes` select, plus the 64-bit lanes of `base`, to `out`:
// two stores of 8. The second is made whether or not it holds a value, sparing a branch on a word's count, unless
// it could lie past `end`.
FRSR_ROARING_X86_V4_HELPER
inline void decode_block_uint64( __m128i const bytes, std::uint64_t const lanes, __m512i const base, std::uint64_t * const out, std::uint64_t const * const end ) noexcept {
    _mm512_mask_storeu_epi64( out, static_cast<__mmask8>( lanes ), _mm512_add_epi64( base, _mm512_cvtepu8_epi64( bytes ) ) );
    if ( end - out >= 16 || ( lanes & 0xFF00U ) != 0 ) {
        _mm512_mask_storeu_epi64( out + 8, static_cast<__mmask8>( lanes >> 8U ),
            _mm512_add_epi64( base, _mm512_cvtepu8_epi64( _mm_unpackhi_epi64( bytes, bytes ) ) ) );
    }
}

// Writes the set-bit positions of `word`, plus the lanes of `base_lanes`, to `out` and returns the end of them: the
// byte-index compress widened to 64 bits and masked-stored, the first block of 16 always and the others only when
// they carry a value.
FRSR_ROARING_X86_V4_HELPER
inline std::uint64_t * decode_word_uint64( std::uint64_t const word, __m512i const base_lanes, __m512i const indices, std::uint64_t * const out, std::uint64_t const * const end ) noexcept {
    auto const added{ static_cast<unsigned>( std::popcount( word ) ) };
    auto const packed{ _mm512_maskz_compress_epi8( static_cast<__mmask64>( word ), indices ) };
    auto const lanes{ low_lanes( added ) };
    decode_block_uint64( _mm512_castsi512_si128( packed ), lanes, base_lanes, out, end );
    if ( added > 16U ) {
        decode_block_uint64( _mm512_extracti32x4_epi32( packed, 1 ), lanes >> 16U, base_lanes, out + 16, end );
        if ( added > 32U ) {
            decode_block_uint64( _mm512_extracti32x4_epi32( packed, 2 ), lanes >> 32U, base_lanes, out + 32, end );
            if ( added > 48U ) {
                decode_block_uint64( _mm512_extracti32x4_epi32( packed, 3 ), lanes >> 48U, base_lanes, out + 48, end );
            }
        }
    }
    return out + added;
}

// AVX-512 VBMI2 set-bit decoder into 64-bit values, `base` plus each position, for the `count` values the words
// hold. A bitset container can be sparse here (an intersection does not demote it), so a group of eight zero words
// is passed over by one VPTESTMQ; the words of the others are decoded without a zero test, a zero word writing
// nothing and advancing by zero, since a container's bitset is usually dense. It stops once `count` values are
// written, so that no store starts at or past `end`.
// [croaring-ref] deps/croaring/src/roaring64.c:roaring64_bitmap_to_uint64_array (the reference widens through a
// 32-bit scratch; this writes 64-bit lanes directly)
FRSR_ROARING_X86_V4_KERNEL
inline std::uint64_t * extract_setbits_uint64(
    std::uint64_t const * const words, std::size_t const n, std::uint64_t * out, std::size_t const count, std::uint64_t const base
) noexcept {
    auto const * const end{ out + count };
    auto const indices{ _mm512_load_si512( byte_indices ) };
    auto const inc64{ _mm512_set1_epi64( 64 ) };
    auto const inc512{ _mm512_set1_epi64( 512 ) };
    auto base_lanes{ _mm512_set1_epi64( static_cast<long long>( base ) ) };
    std::size_t i{ 0 };
    FRSR_ROARING_LOOP_ALIGN for ( ; i + 8 <= n && out < end; i += 8 ) {
        auto const group{ _mm512_loadu_si512( words + i ) };
        if ( _mm512_test_epi64_mask( group, group ) != 0 ) {
            auto word_base{ base_lanes };
            for ( std::size_t j{ 0 }; j < 8 && out < end; ++j ) {
                out = decode_word_uint64( words[ i + j ], word_base, indices, out, end );
                word_base = _mm512_add_epi64( word_base, inc64 );
            }
        }
        base_lanes = _mm512_add_epi64( base_lanes, inc512 );
    }
    for ( ; i < n && out < end; ++i ) {
        out = decode_word_uint64( words[ i ], base_lanes, indices, out, end );
        base_lanes = _mm512_add_epi64( base_lanes, inc64 );
    }
    return out;
}

// The same decoder for the words of (words1 AND words2), given the number of common bits `card` and writing
// exactly that many values. There is no `word != 0` test: on a sparse intersection about half the words are
// zero and the test mispredicts about once per value; with an empty word the masked store writes nothing and
// the output advances by zero. It stops once all `card` values are written, since a masked store with an empty
// mask still takes a slow microcode assist when it touches a page that was never written, such as one past
// the end of `out`.
// [croaring-ref] deps/croaring/src/bitset_util.c:bitset_extract_intersection_setbits_avx512_uint16
FRSR_ROARING_X86_V4_KERNEL
inline std::size_t extract_intersection_setbits_uint16(
    std::uint64_t const * const words1, std::uint64_t const * const words2, std::size_t const n,
    std::uint16_t * out, std::size_t const card
) noexcept {
    auto const * const start{ out };
    auto const * const end  { out + card };
    __m512i       base   { _mm512_setzero_si512() };
    __m512i const inc64  { _mm512_set1_epi16( 64 ) };
    __m512i const indices{ _mm512_load_si512( byte_indices ) };
    FRSR_ROARING_LOOP_ALIGN for ( std::size_t i{ 0 }; i < n && out < end; ++i ) {
        std::uint64_t const w{ words1[ i ] & words2[ i ] };
        auto const count{ static_cast<unsigned>( std::popcount( w ) ) };
        decode_word_uint16( w, count, base, indices, out );
        out += count;
        base = _mm512_add_epi16( base, inc64 );
    }
    return static_cast<std::size_t>( out - start );
}

} // namespace x86_v4
#endif // FRSR_ROARING_X86_V4

// Set-bit positions of one byte as eight 32-bit lanes, zero padded past the count, kept 0-based (CRoaring's is
// 1-based with a base-1 accumulator).
// [croaring-ref] deps/croaring/src/bitset_util.c:vecDecodeTable
inline constexpr auto setbit_decode_table_uint32{ []() {
    std::array<std::array<std::uint32_t, 8>, 256> table{};
    for ( unsigned value{ 0 }; value < 256U; ++value ) {
        unsigned pos{ 0 };
        for ( unsigned bit{ 0 }; bit < 8U; ++bit ) {
            if ( value & ( 1U << bit ) ) { table[ value ][ pos++ ] = bit; }
        }
    }
    return table;
}() };

// Eight uint32 lanes as one wide gnu vector: clang lowers a load/add/store triple to
// one AVX2 instruction each, two SSE ones, two NEON ones — no per-ISA duplication.
typedef std::uint32_t setbit_decode_lane_block
    __attribute__(( vector_size( 8 * sizeof( std::uint32_t ) ), aligned( 1 ), may_alias ));

// Writes the positions of the set bits of `words`, offset by `base`, as uint32 values
// into [out, out_end) and returns the end pointer. Byte-table driven: one vector load,
// add and store per byte, advanced by that byte's popcount, so a set bit costs a
// fraction of the tzcnt+store chain a scalar decode pays per value. Every byte stores
// a full 8-lane vector, so the vector loop stops 64 values short of `out_end` and a
// scalar tail finishes — which is what keeps an EXACTLY-sized output buffer safe.
// `out_end` is that slack guard, not a capacity clamp: the caller still owes room
// for every value the words hold.
// [croaring-ref] deps/croaring/src/bitset_util.c:bitset_extract_setbits_avx2
[[ gnu::hot ]] inline std::uint32_t * extract_setbits_uint32(
    std::uint64_t const * const words, std::size_t const n,
    std::uint32_t * out, std::uint32_t * const out_end, std::uint32_t const base
) noexcept {
#if FRSR_ROARING_X86_V4
    if ( have_x86_v4() ) [[likely]] {
        return x86_v4::extract_setbits_uint32( words, n, out, out_end, base );
    }
#endif
    setbit_decode_lane_block base_lanes;
    for ( unsigned lane{ 0 }; lane < 8U; ++lane ) { base_lanes[ lane ] = base; }
    setbit_decode_lane_block const eight{ 8, 8, 8, 8, 8, 8, 8, 8 };
    std::size_t index{ 0 };
    for ( ; index < n && out_end - out >= 64; ++index ) {
        auto word{ words[ index ] };
        if ( word == 0 ) {
            for ( unsigned lane{ 0 }; lane < 8U; ++lane ) { base_lanes[ lane ] += 64; }
            continue;
        }
        for ( unsigned byte_index{ 0 }; byte_index < 8U; ++byte_index ) {
            auto const byte{ static_cast<std::uint8_t>( word >> ( 8U * byte_index ) ) };
            auto const positions{ *reinterpret_cast<setbit_decode_lane_block const *>( setbit_decode_table_uint32[ byte ].data() ) };
            *reinterpret_cast<setbit_decode_lane_block *>( out ) = base_lanes + positions;
            out       += std::popcount( static_cast<unsigned>( byte ) );
            base_lanes = base_lanes + eight;
        }
    }
    // Scalar tail: the last words, and any layout whose word count is small.
    auto value_base{ base + static_cast<std::uint32_t>( index * 64 ) };
    for ( ; index < n && out < out_end; ++index, value_base += 64 ) {
        auto word{ words[ index ] };
        while ( word != 0 && out < out_end ) {
            *out++ = value_base + static_cast<std::uint32_t>( std::countr_zero( word ) );
            word &= word - 1;
        }
    }
    return out;
}

// The `count` values of a bitset of a 64-bit bitmap, `base` plus each position. `count` is the number of bits the
// words hold.
[[ gnu::hot ]] inline std::uint64_t * extract_setbits_uint64(
    std::uint64_t const * const words, std::size_t const n, std::uint64_t * out, std::size_t const count, std::uint64_t const base
) noexcept {
#if FRSR_ROARING_X86_V4
    if ( have_x86_v4() ) [[likely]] {
        return x86_v4::extract_setbits_uint64( words, n, out, count, base );
    }
#endif
    auto const * const end{ out + count };
    for ( std::size_t index{ 0 }; index < n && out != end; ++index ) {
        for ( auto word{ words[ index ] }; word != 0; word &= word - 1 ) {
            *out++ = base + index * 64 + static_cast<std::uint64_t>( std::countr_zero( word ) );
        }
    }
    return out;
}

// Writes a bitset's `cardinality` values into `result`, an empty handle or one that holds an array, whose payload
// is kept where it is large enough.
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[ gnu::always_inline ]] inline void fill_array_from_bitset(
    bitset_cref<Layout, CowPolicy> const bitset,
    std::uint32_t const cardinality,
    container_handle<Layout, CowPolicy> & result
) {
    auto array{ result.as_array() };
    auto const & words{ bitset.words.as_array() };
    resize_uninitialized( array.values, cardinality );
    // The vector decoder wins at every cardinality, down to a few values per block, as in the reference.
#if FRSR_ROARING_X86_V4
    if constexpr ( std::is_same_v<typename Layout::low_type, std::uint16_t> ) {
        if ( have_x86_v4() ) [[likely]] {
            x86_v4::extract_setbits_uint16( words.data(), words.size(), array.values.data(), cardinality );
            array.sync_header();
            return;
        }
    }
#endif
    // The plain trailing-zero loop, which stops at the last value instead of scanning the zero words past it.
    auto * out{ array.values.data() };
    auto const * const end{ out + cardinality };
    for ( std::size_t word_index{ 0 }; out != end; ++word_index ) {
        assert( word_index < words.size() );
        auto word{ words[ word_index ] };
        auto const base{ static_cast<std::uint32_t>( word_index ) << 6U };
        while ( word != 0 ) {
            *out++ = static_cast<typename Layout::low_type>( base + static_cast<std::uint32_t>( std::countr_zero( word ) ) );
            word &= word - 1;
        }
    }
    array.sync_header();
}

// The array of a bitset's `cardinality` values, in a payload of its own. The handle is made where it is returned:
// one taken from an empty argument would be loaded whole right after its fields were stored one by one, a load
// the stores cannot be forwarded to.
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline container_handle<Layout, CowPolicy> array_from_bitset(
    bitset_cref<Layout, CowPolicy> const bitset,
    std::uint32_t const cardinality
) {
    container_handle<Layout, CowPolicy> result;
    fill_array_from_bitset<Layout, CowPolicy>( bitset, cardinality, result );
    return result;
}

// The same into the payload of `reuse` where that is an array's (a retired array handle's: the reuse contract of
// intersect_bitset_bitset_to_array). A handle that owns no payload has nothing to offer, and is left alone for the
// reason above.
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline container_handle<Layout, CowPolicy> array_from_bitset(
    bitset_cref<Layout, CowPolicy> const bitset,
    std::uint32_t const cardinality,
    container_handle<Layout, CowPolicy> && reuse
) {
    if ( !reuse.holds_array() || !reuse.spilled() ) {
        return array_from_bitset<Layout, CowPolicy>( bitset, cardinality );
    }
    auto result{ std::move( reuse ) };
    fill_array_from_bitset<Layout, CowPolicy>( bitset, cardinality, result );
    return result;
}

// Decodes the words of (words1 AND words2) from word `index` onward into ascending values, four words at a time,
// writing K values per word unconditionally and advancing only past the real ones, so there is no data-dependent
// branch unless a word holds more than K bits. The trailing-zero count of (w | 1 << 63) is that of w when
// w != 0, and 63 (a harmless value, overwritten later) when w == 0. A group of four empty words is skipped by
// one branch: rare, and so well predicted, on random data, common on clustered data. The unconditional writes
// land up to K - 1 values past the last real one, so it stops while 256 slots of slack (64 for each word of a
// group) remain in `out`; the caller finishes with the plain loop.
// [croaring-ref] deps/croaring/src/bitset_util.c:extract_intersection_branchless_K
template <unsigned K, typename T>
[[ gnu::always_inline ]] inline std::size_t extract_intersection_setbits_branchless(
    std::uint64_t const * const words1, std::uint64_t const * const words2, std::size_t const n,
    T * const out, std::size_t const card, std::size_t & index, std::uint32_t & base
) noexcept {
    std::size_t pos{ 0 };
    auto j{ index };
    auto b{ base };
    for ( ; j + 4 <= n && pos + 256 <= card; j += 4, b += 256 ) {
        std::uint64_t group[ 4 ];
        for ( unsigned g{ 0 }; g < 4; ++g ) { group[ g ] = words1[ j + g ] & words2[ j + g ]; }
        if ( ( group[ 0 ] | group[ 1 ] | group[ 2 ] | group[ 3 ] ) == 0 ) { continue; }
        for ( unsigned g{ 0 }; g < 4; ++g ) {
            auto w{ group[ g ] };
            auto const word_base{ b + 64 * g };
            for ( unsigned k{ 0 }; k < K; ++k ) {
                out[ pos ] = static_cast<T>( word_base + static_cast<std::uint32_t>( std::countr_zero( w | ( std::uint64_t{ 1 } << 63 ) ) ) );
                pos += ( w != 0 );
                w &= w - 1;
            }
            while ( w != 0 ) {
                out[ pos++ ] = static_cast<T>( word_base + static_cast<std::uint32_t>( std::countr_zero( w ) ) );
                w &= w - 1;
            }
        }
    }
    index = j;
    base = b;
    return pos;
}

// The portable extraction of the `card` set bits of (words1 AND words2) as ascending values into `out`, which
// holds exactly `card`. The number of values written per word follows the density: about 2.5 times the average
// word's, so a word with more bits than that (handled by a branch) is rare; past 1.6 bits per word writing 8
// costs more than the occasional branch, so 4 serve up to 3 bits per word.
// [croaring-ref] deps/croaring/src/bitset_util.c:bitset_extract_intersection_setbits_uint16_with_card
template <typename T>
inline void extract_intersection_setbits_portable(
    std::uint64_t const * const words1, std::uint64_t const * const words2, std::size_t const n,
    T * const out, std::size_t const card
) noexcept {
    std::size_t index{ 0 };
    std::uint32_t base{ 0 };
    std::size_t pos;
    if ( card * 5 < n * 2 ) {
        pos = extract_intersection_setbits_branchless<1>( words1, words2, n, out, card, index, base );
    } else if ( card * 5 < n * 4 ) {
        pos = extract_intersection_setbits_branchless<2>( words1, words2, n, out, card, index, base );
    } else if ( card < n * 3 ) {
        pos = extract_intersection_setbits_branchless<4>( words1, words2, n, out, card, index, base );
    } else {
        pos = extract_intersection_setbits_branchless<8>( words1, words2, n, out, card, index, base );
    }
    for ( ; index < n && pos < card; ++index, base += 64 ) {
        for ( auto w{ words1[ index ] & words2[ index ] }; w != 0; w &= w - 1 ) {
            out[ pos++ ] = static_cast<T>( base + static_cast<std::uint32_t>( std::countr_zero( w ) ) );
        }
    }
    assert( pos == card );
}

// The same, on the best arm of this CPU: the AVX-512 VBMI2 decoder where there is one.
template <typename T>
inline void extract_intersection_setbits(
    std::uint64_t const * const words1, std::uint64_t const * const words2, std::size_t const n,
    T * const out, std::size_t const card
) noexcept {
#if FRSR_ROARING_X86_V4
    if constexpr ( std::is_same_v<T, std::uint16_t> ) {
        if ( have_x86_v4() ) {
            [[maybe_unused]] auto const written{ x86_v4::extract_intersection_setbits_uint16( words1, words2, n, out, card ) };
            assert( written == card );
            return;
        }
    }
#endif
    extract_intersection_setbits_portable( words1, words2, n, out, card );
}

// The array result of a bitset-and-bitset whose `cardinality` (from and_popcount_words) is below the array limit,
// extracted straight from the operands' words: no intermediate bitset is written. `reuse` is a retired payload.
// [croaring-ref] deps/croaring/src/containers/mixed_intersection.c:bitset_bitset_container_intersection
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline container_handle<Layout, CowPolicy> intersect_bitset_bitset_to_array(
    bitset_cref<Layout, CowPolicy> const lhs,
    bitset_cref<Layout, CowPolicy> const rhs,
    std::size_t const cardinality,
    container_handle<Layout, CowPolicy> && reuse = {}
) {
    if ( cardinality == 0 ) {
        return container_handle<Layout, CowPolicy>{};
    }
    auto result{ reuse.holds_array() ? std::move( reuse ) : container_handle<Layout, CowPolicy>{} };
    auto array{ result.as_array() };
    auto const & a{ lhs.words.as_array() };
    auto const & b{ rhs.words.as_array() };
    resize_uninitialized( array.values, cardinality );
    extract_intersection_setbits( a.data(), b.data(), a.size(), array.values.data(), cardinality );
    array.sync_header();
    return result;
}

template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline container_variant<Layout, CowPolicy> combine_bitset_bitset(
    bitset_cref<Layout, CowPolicy> const lhs,
    bitset_cref<Layout, CowPolicy> const rhs,
    set_operation const op,
    container_handle<Layout, CowPolicy> && reuse = {}
) noexcept {
    // Every word of the result is written below, so skip the zero-init. A
    // retired scratch bitset (chunk_store::take_retired) is adopted instead of
    // allocating a fresh 8 KB block — the scratch-reuse hot path.
    auto result{ reuse.holds_bitset()
        ? std::move( reuse )
        : container_handle<Layout, CowPolicy>::make_bitset_uninitialized() };
    auto result_bitset{ result.as_bitset() };
    auto const & a{ lhs.words.as_array() };
    auto const & b{ rhs.words.as_array() };
    auto       & out{ result_bitset.words.as_array() };
    auto const n{ a.size() };
    // Hoist the operation out of the loop so each variant is a branchless,
    // auto-vectorizable word kernel, with the popcount FUSED into each loop
    // (clang vectorizes the OP store + Mula popcount reduction together —
    // same single-pass shape that won on the in-place combine below).
    // [croaring-ref] deps/croaring/src/containers/bitset.c:bitset_container_{or,and,andnot}
#if FRSR_ROARING_X86_V4
    if ( have_x86_v4() ) [[likely]] {
        auto const v4_cardinality{ combine_words_into_popcount_v4( out.data(), a.data(), b.data(), n, op ) };
        if ( v4_cardinality == 0 ) {
            return container_handle<Layout, CowPolicy>{};
        }
        result.set_cardinality( static_cast<std::uint32_t>( v4_cardinality ) );
        return result;
    }
#endif
    std::size_t cardinality{ 0 };
    switch ( op ) {
        case set_operation::bit_or:
            for ( auto i{ 0U }; i < n; ++i ) {
                out[ i ] = a[ i ] | b[ i ];
                cardinality += static_cast<std::size_t>( std::popcount( out[ i ] ) );
            }
            break;
        case set_operation::bit_and:
            for ( auto i{ 0U }; i < n; ++i ) {
                out[ i ] = a[ i ] & b[ i ];
                cardinality += static_cast<std::size_t>( std::popcount( out[ i ] ) );
            }
            break;
        case set_operation::bit_andnot:
            for ( auto i{ 0U }; i < n; ++i ) {
                out[ i ] = a[ i ] & ~b[ i ];
                cardinality += static_cast<std::size_t>( std::popcount( out[ i ] ) );
            }
            break;
        case set_operation::bit_xor:
            for ( auto i{ 0U }; i < n; ++i ) {
                out[ i ] = a[ i ] ^ b[ i ];
                cardinality += static_cast<std::size_t>( std::popcount( out[ i ] ) );
            }
            break;
    }
    if ( cardinality == 0 ) {
        return container_handle<Layout, CowPolicy>{};
    }
    result.set_cardinality( static_cast<std::uint32_t>( cardinality ) );
    return result;
}

// The fill of intersect_run_bitset for many short runs, into words that are already zero: every
// covered word is OR-ed in with no state carried between runs. The masks come from one shift and one
// subtraction each (bits first_bit..63 and 0..last_bit; the shift of 2 by 63 wraps to 0, and 0 - 1 is
// all ones), with no branch for last_bit == 63. Kept out of line so the few-long-runs fill, which it
// would otherwise share a body with, keeps its own code. Returns the set-bit count.
template <typename Layout, typename Runs, typename Words>
[[ gnu::noinline ]] inline std::size_t fill_run_bitset_words_of_many_runs( Runs const & runs, Words const & src, Words & out ) noexcept {
    std::size_t cardinality{ 0 };
    for ( auto const & current : runs ) {
        auto const first_word{ static_cast<std::size_t>( current.begin ) >> 6U };
        auto const last_word { static_cast<std::size_t>( current.end   ) >> 6U };
        auto const first_mask{ std::uint64_t{ 0 } - ( std::uint64_t{ 1 } << ( current.begin & 63U ) ) };
        auto const last_mask { ( std::uint64_t{ 2 } << ( current.end & 63U ) ) - 1U };
        if ( first_word == last_word ) {
            auto const masked{ src[ first_word ] & first_mask & last_mask };
            out[ first_word ] |= masked;
            cardinality += static_cast<std::size_t>( std::popcount( masked ) );
        } else {
            auto const first_masked{ src[ first_word ] & first_mask };
            out[ first_word ] |= first_masked;
            cardinality += static_cast<std::size_t>( std::popcount( first_masked ) );
            for ( auto word_index{ first_word + 1U }; word_index < last_word; ++word_index ) {
                auto const word{ src[ word_index ] };
                out[ word_index ] = word;
                cardinality += static_cast<std::size_t>( std::popcount( word ) );
            }
            auto const last_masked{ src[ last_word ] & last_mask };
            out[ last_word ] = last_masked;
            cardinality += static_cast<std::size_t>( std::popcount( last_masked ) );
        }
    }
    return cardinality;
}

// run∩bitset written directly into a (retired or fresh) bitset handle — the
// dedicated combine-spine arm's analog of combine_bitset_bitset's reuse
// contract. The generic path builds a zero-initialized stack word_array, ORs
// masked source words into it per run, then pays make_bitset_container_from_words
// (fresh 8 KB alloc + copy + separate popcount pass + visit dispatch upstream);
// here the masked words land in the result payload directly with the popcount
// fused into the fill. Runs are disjoint, so per-(run,word) popcounts of the
// masked increments sum exactly even when adjacent runs share a boundary word.
// The result stays a bitset whatever its cardinality: demotion is the combine
// spine's decision (bitmap.hpp), which owns the chunk_store and can retire the
// vacated payload for scratch reuse — demoting inside a kernel destroys the
// adopted retired bitset and measured up to +14% on the fold-heavy workload.
// The spine demotes ANDNOT results and deliberately does not demote AND ones
// (an AND fold's accumulator loses its dense arms for every later pair: ~12%).
// [croaring-ref] deps/croaring/src/containers/mixed_intersection.c:
// run_bitset_container_intersection (dense-run branch)
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline container_handle<Layout, CowPolicy> intersect_run_bitset(
    run_cref<Layout, CowPolicy> const runs,
    bitset_cref<Layout, CowPolicy> const bitset,
    container_handle<Layout, CowPolicy> && reuse = {}
) noexcept {
    auto result{ reuse.holds_bitset()
        ? std::move( reuse )
        : container_handle<Layout, CowPolicy>::make_bitset_uninitialized() };
    auto result_bitset{ result.as_bitset() };
    auto const & src{ bitset.words.as_array() };
    auto       & out{ result_bitset.words.as_array() };
    // Zero only the inter-run gaps instead of a full upfront 8 KB fill: runs are
    // sorted and disjoint, so each word is either covered by a run (written with
    // the masked source word — OR-merged only at a boundary word shared with the
    // previous run) or lies in a gap (zeroed here or in the tail fill below).
    // With many short runs the per-gap fills lose to one bulk memset (measured:
    // 64 scattered 32-value runs regress ~40% under pure gap-zeroing while the
    // few-long-runs shape wins ~17%), so fall back to the upfront fill there —
    // the per-run write logic below is correct under either pre-state.
    bool const many_short_runs{ runs.runs.size() > 32U };
    if ( many_short_runs ) {
        out.fill( 0 );
        auto const cardinality{ fill_run_bitset_words_of_many_runs<Layout>( runs.runs, src, out ) };
        if ( cardinality == 0 ) {
            return container_handle<Layout, CowPolicy>{};
        }
        result.set_cardinality( static_cast<std::uint32_t>( cardinality ) );
        return result;
    }
    std::size_t cardinality{ 0 };
    std::size_t next_unwritten{ 0 }; // first word index not yet written
    for ( auto const & current : runs.runs ) {
        auto const first_word{ static_cast<std::size_t>( current.begin ) >> 6U };
        auto const last_word { static_cast<std::size_t>( current.end   ) >> 6U };
        auto const first_bit { static_cast<unsigned>( current.begin ) & 63U };
        auto const last_bit  { static_cast<unsigned>( current.end   ) & 63U };
        if ( first_word > next_unwritten ) {
            std::fill( &out[ next_unwritten ], &out[ first_word ], std::uint64_t{ 0 } );
        }
        auto const first_mask{ std::numeric_limits<std::uint64_t>::max() << first_bit };
        auto const last_mask { ( last_bit == 63U )
            ? std::numeric_limits<std::uint64_t>::max()
            : ( std::uint64_t{ 1 } << ( last_bit + 1U ) ) - 1U };
        if ( first_word == last_word ) {
            auto const masked{ src[ first_word ] & first_mask & last_mask };
            if ( first_word < next_unwritten ) {
                out[ first_word ] |= masked; // boundary word shared with the previous run
            } else {
                out[ first_word ] = masked;
            }
            cardinality += static_cast<std::size_t>( std::popcount( masked ) );
        } else {
            auto const first_masked{ src[ first_word ] & first_mask };
            if ( first_word < next_unwritten ) {
                out[ first_word ] |= first_masked;
            } else {
                out[ first_word ] = first_masked;
            }
            cardinality += static_cast<std::size_t>( std::popcount( first_masked ) );
            // Interior words are fully covered by the run: a straight copy with the popcount fused, which takes
            // the vector tier where there is one (the plain loop stays scalar in some compilers).
            if ( last_word > first_word + 1U ) {
                cardinality += copy_popcount_words( &out[ first_word + 1U ], &src[ first_word + 1U ], last_word - first_word - 1U );
            }
            auto const last_masked{ src[ last_word ] & last_mask };
            out[ last_word ] = last_masked;
            cardinality += static_cast<std::size_t>( std::popcount( last_masked ) );
        }
        next_unwritten = last_word + 1U;
    }
    if ( next_unwritten < out.size() ) {
        std::fill( &out[ next_unwritten ], out.data() + out.size(), std::uint64_t{ 0 } );
    }
    if ( cardinality == 0 ) {
        return container_handle<Layout, CowPolicy>{};
    }
    result.set_cardinality( static_cast<std::uint32_t>( cardinality ) );
    return result;
}

// Clone-and-recount run∩bitset: copy the bitset payload wholesale, clear the bits
// no run covers gap by gap (a mask per boundary word, a zero store per interior
// word), then recount the block once. Its cost is a block copy, the gap stores and
// one vector recount, flat in how many words the runs cover; the masked fill above
// pays a mask setup, a store and a popcount per covered word for every run, and the
// subtracting clone below pays a popcount per cleared word.
// [croaring-ref] deps/croaring/src/containers/mixed_intersection.c:
// run_bitset_container_intersection (clone + bitset_reset_range per gap +
// bitset_container_compute_cardinality)
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline container_handle<Layout, CowPolicy> intersect_run_bitset_clone_and_recount(
    run_cref<Layout, CowPolicy> const runs,
    bitset_cref<Layout, CowPolicy> const bitset,
    container_handle<Layout, CowPolicy> && reuse = {}
) noexcept {
    auto result{ reuse.holds_bitset()
        ? std::move( reuse )
        : container_handle<Layout, CowPolicy>::make_bitset_uninitialized() };
    auto result_bitset{ result.as_bitset() };
    auto const & src{ bitset.words.as_array() };
    auto       & out{ result_bitset.words.as_array() };
    std::copy( src.data(), src.data() + src.size(), out.data() );
    auto const clear_bits{ [ & ]( std::size_t const begin, std::size_t const end ) { // inclusive
        auto const first_word{ begin >> 6U };
        auto const last_word { end   >> 6U };
        auto const first_bit { static_cast<unsigned>( begin ) & 63U };
        auto const last_bit  { static_cast<unsigned>( end   ) & 63U };
        auto const first_mask{ std::numeric_limits<std::uint64_t>::max() << first_bit };
        auto const last_mask { ( last_bit == 63U )
            ? std::numeric_limits<std::uint64_t>::max()
            : ( std::uint64_t{ 1 } << ( last_bit + 1U ) ) - 1U };
        if ( first_word == last_word ) {
            out[ first_word ] &= ~( first_mask & last_mask );
        } else {
            out[ first_word ] &= ~first_mask;
            std::fill( &out[ first_word + 1U ], &out[ last_word ], std::uint64_t{ 0 } );
            out[ last_word ] &= ~last_mask;
        }
    } };
    std::size_t next{ 0 };
    for ( auto const & current : runs.runs ) {
        if ( current.begin > next ) {
            clear_bits( next, static_cast<std::size_t>( current.begin ) - 1U );
        }
        next = static_cast<std::size_t>( current.end ) + 1U;
    }
    if ( next < Layout::low_domain_size ) {
        clear_bits( next, Layout::low_domain_size - 1U );
    }
    auto const cardinality{ popcount_words( out.data(), out.size() ) };
    if ( cardinality == 0 ) {
        return container_handle<Layout, CowPolicy>{};
    }
    result.set_cardinality( static_cast<std::uint32_t>( cardinality ) );
    return result;
}

// Near-full run∩bitset: clone the bitset payload wholesale and clear only the
// inter-run gaps, subtracting each cleared word's popcount from the bitset's
// known cardinality — no per-run masked rewrite and no full-block popcount.
// Wins over the masked-fill sibling above when the runs cover almost the whole
// domain (the fill degenerates to copying every word anyway, but word-by-word
// with a fused scalar popcount, where this variant pays one straight memcpy plus
// work proportional to the gap volume only). Callers gate on run coverage.
// [croaring-ref] deps/croaring/src/containers/mixed_intersection.c:
// run_bitset_container_intersection (clone + bitset_reset_range per gap, then a
// full recount — the cardinality delta here replaces that recount)
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline container_handle<Layout, CowPolicy> intersect_run_bitset_dense_runs(
    run_cref<Layout, CowPolicy> const runs,
    bitset_cref<Layout, CowPolicy> const bitset,
    std::size_t const bitset_cardinality,
    container_handle<Layout, CowPolicy> && reuse = {}
) noexcept {
    auto result{ reuse.holds_bitset()
        ? std::move( reuse )
        : container_handle<Layout, CowPolicy>::make_bitset_uninitialized() };
    auto result_bitset{ result.as_bitset() };
    auto const & src{ bitset.words.as_array() };
    auto       & out{ result_bitset.words.as_array() };
    std::copy( src.data(), src.data() + src.size(), out.data() );
    std::size_t removed{ 0 };
    auto const clear_bits{ [ & ]( std::size_t const begin, std::size_t const end ) { // inclusive
        auto const first_word{ begin >> 6U };
        auto const last_word { end   >> 6U };
        auto const first_mask{ std::numeric_limits<std::uint64_t>::max() << ( begin & 63U ) };
        auto const last_bit  { static_cast<unsigned>( end & 63U ) };
        auto const last_mask { ( last_bit == 63U )
            ? std::numeric_limits<std::uint64_t>::max()
            : ( std::uint64_t{ 1 } << ( last_bit + 1U ) ) - 1U };
        if ( first_word == last_word ) {
            auto const mask{ first_mask & last_mask };
            removed += static_cast<std::size_t>( std::popcount( out[ first_word ] & mask ) );
            out[ first_word ] &= ~mask;
        } else {
            removed += static_cast<std::size_t>( std::popcount( out[ first_word ] & first_mask ) );
            out[ first_word ] &= ~first_mask;
            for ( auto word_index{ first_word + 1U }; word_index < last_word; ++word_index ) {
                removed += static_cast<std::size_t>( std::popcount( out[ word_index ] ) );
                out[ word_index ] = 0;
            }
            removed += static_cast<std::size_t>( std::popcount( out[ last_word ] & last_mask ) );
            out[ last_word ] &= ~last_mask;
        }
    } };
    std::size_t next{ 0 }; // first value not yet covered by a processed run
    for ( auto const & current : runs.runs ) {
        auto const begin{ static_cast<std::size_t>( current.begin ) };
        if ( begin > next ) {
            clear_bits( next, begin - 1U );
        }
        next = static_cast<std::size_t>( current.end ) + 1U;
    }
    if ( next < Layout::low_domain_size ) {
        clear_bits( next, Layout::low_domain_size - 1U );
    }
    auto const cardinality{ bitset_cardinality - removed };
    if ( cardinality == 0 ) {
        return container_handle<Layout, CowPolicy>{};
    }
    result.set_cardinality( static_cast<std::uint32_t>( cardinality ) );
    return result;
}

// Sparse run∩bitset extracted directly into an array handle: only the words the
// runs cover are read (masked at run boundaries) and their set bits emitted in
// order — the bitset-materializing sibling above touches all Layout::word_count
// words (gap zeroing / tail fill) and pays a full-block popcount even when the
// runs cover a handful of words. Callers gate on the run cardinality (result ⊆
// the runs, so |result| <= run cardinality < the array threshold ⇒ the array
// form is always legal). Runs are disjoint and sorted, so emission order is
// ascending even when adjacent runs share a boundary word (their masks don't
// overlap). Ported from a downstream engine's sparse run∩bitset kernel, whose
// HW instruction counts on the production fold ran ~an order of magnitude
// below the full-block fill on sparse-run shapes.
// [croaring-ref] deps/croaring/src/containers/mixed_intersection.c:
// run_bitset_container_intersection (sparse-run branch)
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline container_handle<Layout, CowPolicy> intersect_run_bitset_sparse(
    run_cref<Layout, CowPolicy> const runs,
    bitset_cref<Layout, CowPolicy> const bitset,
    std::uint32_t const max_cardinality,   // min(run, bitset cardinality) — result upper bound
    container_handle<Layout, CowPolicy> && reuse = {}
) {
    using low_type = typename Layout::low_type;
    auto result{ reuse.holds_array() ? std::move( reuse ) : container_handle<Layout, CowPolicy>{} };
    auto result_array{ result.as_array() };
    resize_uninitialized( result_array.values, max_cardinality );
    auto * const out{ result_array.values.data() };
    std::size_t written{ 0 };
    auto const & src{ bitset.words.as_array() };
    auto const emit_word{ [ & ]( std::uint64_t word, std::uint32_t const base ) {
        while ( word != 0 ) {
            out[ written++ ] = static_cast<low_type>( base + static_cast<std::uint32_t>( std::countr_zero( word ) ) );
            word &= word - 1;
        }
    } };
    for ( auto const & current : runs.runs ) {
        auto const first_word{ static_cast<std::size_t>( current.begin ) >> 6U };
        auto const last_word { static_cast<std::size_t>( current.end   ) >> 6U };
        auto const first_bit { static_cast<unsigned>( current.begin ) & 63U };
        auto const last_bit  { static_cast<unsigned>( current.end   ) & 63U };
        auto const first_mask{ std::numeric_limits<std::uint64_t>::max() << first_bit };
        auto const last_mask { ( last_bit == 63U )
            ? std::numeric_limits<std::uint64_t>::max()
            : ( std::uint64_t{ 1 } << ( last_bit + 1U ) ) - 1U };
        if ( first_word == last_word ) {
            emit_word( src[ first_word ] & first_mask & last_mask, static_cast<std::uint32_t>( first_word ) << 6U );
        } else {
            emit_word( src[ first_word ] & first_mask, static_cast<std::uint32_t>( first_word ) << 6U );
            for ( auto word_index{ first_word + 1U }; word_index < last_word; ++word_index ) {
                emit_word( src[ word_index ], static_cast<std::uint32_t>( word_index ) << 6U );
            }
            emit_word( src[ last_word ] & last_mask, static_cast<std::uint32_t>( last_word ) << 6U );
        }
    }
    if ( written == 0 ) {
        return container_handle<Layout, CowPolicy>{};
    }
    resize_uninitialized( result_array.values, static_cast<std::uint32_t>( written ) );
    result_array.sync_header();
    return result;
}

// In-place bitset\array: clear each array value's bit from the LHS bitset's own
// 8 KB block, tracking the removed count for an exact cardinality update — no
// allocation, no result construction, result stays a bitset (representation
// re-decision deferred to optimize(), as elsewhere in the spine).
// [croaring-ref] deps/croaring/src/containers/mixed_andnot.c:
// bitset_array_container_iandnot
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[ gnu::hot ]] inline void difference_bitset_array_inplace(
    bitset_ref<Layout, CowPolicy> lhs,
    array_cref<Layout, CowPolicy> const values
) noexcept {
    settle_stale_cardinality( lhs );
    auto & words{ lhs.words.as_array() };
    std::size_t removed{ 0 };
    // One load and one store per value; the bit that was set is read out of the word before it is cleared, which is
    // one bit-test-and-reset whose carry is the old bit. GCC does not form it from the portable loop and has no
    // builtin for it, so there the instruction pair is written out.
    // [croaring-ref] deps/croaring/src/bitset_util.c:_asm_bitset_clear_list
    for ( auto const value : values.values ) {
#if defined( __GNUC__ ) && !defined( __clang__ ) && defined( __x86_64__ )
        std::uint64_t const position{ value };
        auto &              word    { words[ position >> 6U ] };
        auto                loaded  { word };
        asm( "btr %[position], %[loaded]\n\tadc $0, %[removed]" : [ loaded ] "+r"( loaded ), [ removed ] "+r"( removed ) : [ position ] "r"( position ) : "cc" );
        word = loaded;
#else
        std::uint32_t const position{ value };
        auto &              word    { words[ position >> 6U ] };
        auto const          bit     { position & 63U };
        auto const          before  { word };
        removed += static_cast<std::size_t>( ( before >> bit ) & 1U );
        word = before & ~( std::uint64_t{ 1 } << bit );
#endif
    }
    lhs.cardinality -= static_cast<std::uint32_t>( removed );
    lhs.mark_endpoints_stale();
}

// In-place bitset×bitset combine: lhs.words OP= rhs.words, cardinality recomputed.
// Mirrors CRoaring's roaring_bitmap_{or,and,andnot}_inplace bitset×bitset case —
// mutates the LHS's existing 8 KB block (no allocation, no result construction),
// which is the dominant win for the *_inplace operators and pairwise N-way unions.
// The popcount is FUSED into each op loop so the 8 KB block is read+written once
// instead of re-read by a separate cardinality pass (CRoaring computes cardinality
// in the same pass via harley-seal; here clang vectorizes the OP store + the
// popcount reduction together). The op switch stays outside the loop so each
// variant is still a branchless, auto-vectorizable word kernel.
// [croaring-ref] deps/croaring/src/containers/bitset.c:bitset_container_{or,and,andnot}

// Defined below (uses bitset_reg / the Harley-Seal kernel from hw_info.hpp);
// forward-declared here for combine_bitset_bitset_inplace's dispatch.
template <typename Layout, set_operation Op>
std::size_t fused_combine_inplace_popcount(
    std::uint64_t * lhs_words, std::uint64_t const * rhs_words
) noexcept;

template <typename Layout, typename CowPolicy = cow_value_semantics>
void combine_bitset_bitset_inplace(
    bitset_ref<Layout, CowPolicy> lhs,
    bitset_cref<Layout, CowPolicy> const rhs,
    set_operation const op
) noexcept {
    // [croaring-ref] roaring_bitmap_or_inplace skips the combine when the LHS
    // container is already saturated — OR-ing into a full bitset is a no-op and its
    // cardinality is unchanged. The cardinality is exact on the in-place operators,
    // so this is an O(1) test that elides the 8 KB read+write+popcount entirely. A
    // fully populated chunk dominates the cost on dense operands; this shortcut is
    // also why CRoaring's in-place OR beats its in-place AND (which has no analog).
    if ( op == set_operation::bit_or && lhs.stored_cardinality() == Layout::word_count * 64U ) {
        return;
    }
    if constexpr ( kFusedHarleySealPopcount ) {
        auto       * const a{ lhs.words.as_array().data() };
        auto const * const b{ rhs.words.as_array().data() };
        switch ( op ) {
            case set_operation::bit_or:
                lhs.cardinality = static_cast<std::uint32_t>( fused_combine_inplace_popcount<Layout, set_operation::bit_or    >( a, b ) );
                break;
            case set_operation::bit_and:
                lhs.cardinality = static_cast<std::uint32_t>( fused_combine_inplace_popcount<Layout, set_operation::bit_and   >( a, b ) );
                break;
            case set_operation::bit_andnot:
                lhs.cardinality = static_cast<std::uint32_t>( fused_combine_inplace_popcount<Layout, set_operation::bit_andnot >( a, b ) );
                break;
            case set_operation::bit_xor:
                lhs.cardinality = static_cast<std::uint32_t>( fused_combine_inplace_popcount<Layout, set_operation::bit_xor    >( a, b ) );
                break;
        }
        lhs.mark_endpoints_stale();
        return;
    }
    auto       & a{ lhs.words.as_array() };
    auto const & b{ rhs.words.as_array() };
    auto const n{ a.size() };
#if FRSR_ROARING_X86_V4
    // Dispatched like the materializing combine. An earlier attempt (2026-07-19)
    // measured a ~4% in-context loss on the bitset-heavy workload from outlining
    // this spine-inlined step; re-measured now that the workload runs on AVX-512
    // silicon, where the baseline tile loop is the 2x-slower half of every
    // in-place bitset union.
    if ( have_x86_v4() ) [[likely]] {
        lhs.cardinality = static_cast<std::uint32_t>( combine_words_inplace_popcount_v4( a.data(), b.data(), n, op ) );
        lhs.mark_endpoints_stale();
        return;
    }
#endif
    std::size_t cardinality{ 0 };
    switch ( op ) {
        case set_operation::bit_or:
            for ( auto i{ 0U }; i < n; ++i ) {
                a[ i ] |= b[ i ];
                cardinality += static_cast<std::size_t>( std::popcount( a[ i ] ) );
            }
            break;
        case set_operation::bit_and:
            for ( auto i{ 0U }; i < n; ++i ) {
                a[ i ] &= b[ i ];
                cardinality += static_cast<std::size_t>( std::popcount( a[ i ] ) );
            }
            break;
        case set_operation::bit_andnot:
            for ( auto i{ 0U }; i < n; ++i ) {
                a[ i ] &= ~b[ i ];
                cardinality += static_cast<std::size_t>( std::popcount( a[ i ] ) );
            }
            break;
        case set_operation::bit_xor:
            for ( auto i{ 0U }; i < n; ++i ) {
                a[ i ] ^= b[ i ];
                cardinality += static_cast<std::size_t>( std::popcount( a[ i ] ) );
            }
            break;
    }
    lhs.cardinality = static_cast<std::uint32_t>( cardinality );
    lhs.mark_endpoints_stale();
}

// Fused in-place bitwise-combine + Harley-Seal population count: lhs[i] OP= rhs[i] for
// every word, returning the result cardinality in ONE pass over the 8 KB block. The
// carry-save tree folds 16 SIMD registers' worth of op-results into weighted counters
// (ones/twos/.../sixteens) so a single vector popcount runs per 16 registers — the
// instruction-count reduction CRoaring uses. Gated behind kFusedHarleySealPopcount
// (off): faster in isolation, slower wired into the library on this target — see the
// flag's comment. rhs is a distinct container from lhs, so it is restrict-qualified.
// [croaring-ref] deps/croaring/include/roaring/bitset_util.h:avx2_harley_seal_popcount256andstore
template <typename Layout, set_operation Op>
[[ gnu::noinline, gnu::hot ]] std::size_t fused_combine_inplace_popcount(
    std::uint64_t * lhs_words, std::uint64_t const * rhs_words
) noexcept {
    constexpr std::size_t lanes{ sizeof( bitset_reg ) / sizeof( std::uint64_t ) };
    constexpr std::size_t n    { Layout::word_count };
    constexpr std::size_t regs { n / lanes };
    bitset_reg       *            const a{ reinterpret_cast<bitset_reg       *>( lhs_words ) };
    bitset_reg const * __restrict const b{ reinterpret_cast<bitset_reg const *>( rhs_words ) };

    bitset_reg total{}, ones{}, twos{}, fours{}, eights{}, sixteens{};
    bitset_reg twosA, twosB, foursA, foursB, eightsA, eightsB;

    // Apply the op to register i, store it back in place, and yield it for the tree.
    auto const combine{ [ & ]( std::size_t const i ) -> bitset_reg {
        bitset_reg const r{ apply_bitwise_op<Op>( a[ i ], b[ i ] ) };
        a[ i ] = r;
        return r;
    } };

    constexpr std::size_t limit{ regs - regs % 16 };
    std::size_t i{ 0 };
    for ( ; i < limit; i += 16 ) {
        bitset_reg A1, A2;
        A1 = combine( i +  0 ); A2 = combine( i +  1 ); carry_save_add( twosA, ones, ones, A1, A2 );
        A1 = combine( i +  2 ); A2 = combine( i +  3 ); carry_save_add( twosB, ones, ones, A1, A2 );
        carry_save_add( foursA, twos, twos, twosA, twosB );
        A1 = combine( i +  4 ); A2 = combine( i +  5 ); carry_save_add( twosA, ones, ones, A1, A2 );
        A1 = combine( i +  6 ); A2 = combine( i +  7 ); carry_save_add( twosB, ones, ones, A1, A2 );
        carry_save_add( foursB,  twos,   twos,   twosA,  twosB  );
        carry_save_add( eightsA, fours,  fours,  foursA, foursB );
        A1 = combine( i +  8 ); A2 = combine( i +  9 ); carry_save_add( twosA, ones, ones, A1, A2 );
        A1 = combine( i + 10 ); A2 = combine( i + 11 ); carry_save_add( twosB, ones, ones, A1, A2 );
        carry_save_add( foursA, twos, twos, twosA, twosB );
        A1 = combine( i + 12 ); A2 = combine( i + 13 ); carry_save_add( twosA, ones, ones, A1, A2 );
        A1 = combine( i + 14 ); A2 = combine( i + 15 ); carry_save_add( twosB, ones, ones, A1, A2 );
        carry_save_add( foursB,   twos,   twos,   twosA,   twosB   );
        carry_save_add( eightsB,  fours,  fours,  foursA,  foursB  );
        carry_save_add( sixteens, eights, eights, eightsA, eightsB );
        total += vector_popcount( sixteens );
    }
    total <<= 4;
    total += vector_popcount( eights ) << 3;
    total += vector_popcount( fours  ) << 2;
    total += vector_popcount( twos   ) << 1;
    total += vector_popcount( ones   );
    for ( ; i < regs; ++i ) {
        total += vector_popcount( combine( i ) );
    }
    std::size_t cardinality{ static_cast<std::size_t>( vector_reduce_add( total ) ) };
    // Scalar tail for layouts whose word_count is not a multiple of the register width.
    for ( std::size_t w{ regs * lanes }; w < n; ++w ) {
        std::uint64_t const r{ apply_bitwise_op<Op>( lhs_words[ w ], rhs_words[ w ] ) };
        lhs_words[ w ] = r;
        cardinality += static_cast<std::size_t>( std::popcount( r ) );
    }
    return cardinality;
}

// Lazy in-place bitset OR: lhs.words |= rhs.words, cardinality left STALE. Used by
// the N-way bulk-union path (or_many_in_place / bulk_or_*) so the popcount runs
// once at the end (bitmap::repair_cardinality) instead of K times, mirroring
// CRoaring's lazy-OR + repair. Standalone callers must call repair afterwards.
// The wide-vector tile lowers to kernel_tile_vectors native OR instructions per
// iteration (CRoaring hand-unrolls 8×; clang auto-vectorized only 4×). A manual
// wide loop also drops clang's runtime aliasing check + scalar fallback, and stays
// correct under self-union (a==b) since the OR is elementwise.
// [croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_lazy_or_inplace
template <typename Layout, typename CowPolicy = cow_value_semantics>
void or_bitset_bitset_inplace_lazy(
    bitset_ref<Layout, CowPolicy> lhs,
    bitset_cref<Layout, CowPolicy> const rhs
) noexcept {
    auto       & a{ lhs.words.as_array() };
    auto const & b{ rhs.words.as_array() };
    constexpr std::size_t n{ Layout::word_count };
    constexpr std::size_t lanes{ hw_info::bitset_tile_words };
    constexpr std::size_t tiles{ n / lanes };
#if FRSR_ROARING_X86_V4
    if ( have_x86_v4() ) [[likely]] {
        or_words_inplace_v4( a.data(), b.data(), n );
        lhs.mark_cardinality_stale();
        lhs.mark_endpoints_stale();
        return;
    }
#endif
    auto       * wa{ reinterpret_cast<bitset_word_tile       *>( a.data() ) };
    auto const * wb{ reinterpret_cast<bitset_word_tile const *>( b.data() ) };
    for ( std::size_t i{ 0 }; i < tiles; ++i ) {
        wa[ i ] |= wb[ i ];
    }
    // Tail for layouts whose word_count is not a multiple of the tile (small bitsets).
    for ( std::size_t i{ tiles * lanes }; i < n; ++i ) {
        a[ i ] |= b[ i ];
    }
    lhs.mark_cardinality_stale();
    lhs.mark_endpoints_stale();
}

// Bulk-union bitset×bitset step with live cardinality (CRoaring's
// bitset_container_or under LAZY_OR_BITSET_CONVERSION_TO_FULL; the caller makes the
// bitset→full-run conversion from the count). Keeping cardinality exact lets container_is_known_full
// fire on later folds once a chunk saturates. noinline: inlining this into the
// bulk_or spine previously MidSkew-regressed via i-cache (measured 1.14).
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[ gnu::noinline ]] void or_bitset_bitset_inplace_bulk(
    bitset_ref<Layout, CowPolicy> lhs,
    bitset_cref<Layout, CowPolicy> const rhs
) noexcept {
#if FRSR_ROARING_X86_V4
    // Already out of line, so — unlike the spine-inlined in-place combine — the
    // dispatched kernel costs no extra call here. Same saturated-LHS shortcut as
    // combine_bitset_bitset_inplace.
    if ( have_x86_v4() ) [[likely]] {
        if ( lhs.stored_cardinality() == Layout::word_count * 64U ) {
            return;
        }
        auto       * const a{ lhs.words.as_array().data() };
        auto const * const b{ rhs.words.as_array().data() };
        lhs.cardinality = static_cast<std::uint32_t>( combine_words_inplace_popcount_v4( a, b, Layout::word_count, set_operation::bit_or ) );
        lhs.mark_endpoints_stale();
        return;
    }
#endif
    combine_bitset_bitset_inplace<Layout, CowPolicy>( lhs, rhs, set_operation::bit_or );
}

// A 16-bit value as a whole 32-bit register. gcc loads a value that only feeds a shift count and a word index into
// the low half of a register and narrows the arithmetic to 16 bits, and a partial-register write waits for the
// previous writer of the whole register: the loads of a scatter then form one chain, each waiting for the one
// before. An empty asm that takes the value as a 32-bit operand makes the load a zero-extending one.
template <typename Low>
[[ gnu::always_inline ]] inline unsigned whole_register( Low const loaded ) noexcept {
    static_assert( sizeof( Low ) <= sizeof( unsigned ) );
    unsigned value{ loaded };
#if defined( __GNUC__ ) && ( defined( __x86_64__ ) || defined( __i386__ ) )
    __asm__( "" : "+r"( value ) );
#endif
    return value;
}

// Span-to-count ratio at or below which the scatter switches to the word-grouped
// loop. The per-value read-modify-write costs a store-to-load forwarding round
// trip whenever consecutive values land in the SAME word — worst case a
// contiguous run, which hits one word 64 times in a row. Grouping them into a
// register-held mask makes that one store per word instead of 64, at the price of
// a data-dependent inner exit that mispredicts once the groups get short.
// Grouped wins from 64 values a word (2.6x at 2048 values) down to 8; at 4 values a
// word (4096 values spread over a chunk) the groups are short enough that the plain
// scatter takes 40% fewer instructions and a quarter less time.
inline constexpr std::size_t kScatterGroupingSpanRatio{ 8 };

// In-place scatter of an array into a bitset: set each array value's bit in
// lhs.words directly. The mixed-container analog of or_bitset_bitset_inplace_lazy
// for the N-way bulk-union path — it avoids the 8 KB copy + fresh allocation +
// popcount a materialized bitset×array combine would incur. With `Lazy` the
// cardinality is left STALE and the caller must repair it afterwards; otherwise it
// is kept exact by counting the bits that were not yet set.
// [croaring-ref] deps/croaring/src/containers/mixed_union.c:array_bitset_container_union
// [croaring-ref] deps/croaring/src/bitset_util.c:bitset_set_list_withcard
//
// noinline+cold: the word-grouped body grew this function enough that its
// presence in the shared header-only set-op spine shifted MidSkewIntersect
// (array∩array, never calls this) from ~0.31 to ~0.38 us — a pure
// i-cache/layout effect confirmed by fine-bisect (b88dd79 still 0.95×,
// 1ddde6e alone 1.30×). Keep the scatter out of line and in .text.unlikely
// so it does not sit next to the materializing AND merge.
//
// `lhs` is taken by reference: a proxy of three pointers passed by value is built in the caller's frame with 8-byte
// stores and copied into the argument area with one 16-byte load, which cannot be forwarded from those stores and
// stalls every call. Through a reference the callee loads each pointer with the load that matches its store.
template <bool Lazy, typename Layout, typename CowPolicy = cow_value_semantics>
[[ gnu::noinline, gnu::cold ]] void or_array_into_bitset_inplace(
    bitset_ref<Layout, CowPolicy> & lhs,
    array_cref<Layout, CowPolicy> const rhs
) noexcept {
    auto       & words { lhs.words.as_array() };
    auto const   count { rhs.values.size() };
    if ( count == 0 ) [[unlikely]] {
        return;
    }
    // The values are read through a pointer taken once: the array handle's flag byte, which locates the payload, may
    // alias the words stored to, so a read through the handle is repeated after every store.
    auto const * const values{ rhs.values.data() };
    if constexpr ( !Lazy ) {
        settle_stale_cardinality( lhs );
    }
    std::size_t gained{ 0 };
    auto const finish{ [ & ] {
        if constexpr ( Lazy ) {
            lhs.mark_cardinality_stale();
        } else {
            lhs.cardinality += static_cast<std::uint32_t>( gained );
        }
        lhs.mark_endpoints_stale();
    } };
    // Array payloads are sorted, so the endpoints bound the span in O(1) — the
    // cheapest way to ask "does this array cluster?" without touching the middle.
    auto const span{ static_cast<std::size_t>( values[ count - 1 ] ) - values[ 0 ] + 1U };
    if ( span <= kScatterGroupingSpanRatio * count ) {
        auto const * next{ values };
        auto const * const end{ values + count };
        do {
            auto          value{ whole_register( *next ) };
            auto const    word_index{ std::size_t{ value >> 6U } };
            std::uint64_t mask{ 0 };
            for ( ;; ) {
                mask |= std::uint64_t{ 1 } << ( value & 63U );
                if ( ++next == end ) {
                    break;
                }
                value = whole_register( *next );
                if ( ( value >> 6U ) != word_index ) {
                    break;
                }
            }
            if constexpr ( !Lazy ) {
                gained += static_cast<std::size_t>( std::popcount( mask & ~words[ word_index ] ) );
            }
            words[ word_index ] |= mask;
        } while ( next != end );
        finish();
        return;
    }
    // Unrolled by four, as in CRoaring's _asm_bitset_set_list (bitset_util.c).
    // This arm runs only when the values do NOT cluster - that is what the
    // grouped arm above is for - so the four read-modify-writes almost always
    // touch different words and their load->store latencies overlap instead of
    // serialising. Written out rather than left to the optimiser because this
    // function is gnu::cold, and a cold function is compiled for size: clang
    // then neither unrolls this loop nor lowers the set to bts.
    auto const set_bit{ [ & ]( auto const loaded ) {
        auto const   value{ whole_register( loaded ) };
        auto &       word{ words[ value >> 6U ] };
        auto const   bit { std::uint64_t{ 1 } << ( value & 63U ) };
        if constexpr ( !Lazy ) {
            gained += static_cast<std::size_t>( ( word & bit ) == 0 );
        }
        word |= bit;
    } };
    std::size_t scatter{ 0 };
    for ( ; scatter + 4 <= count; scatter += 4 ) {
        set_bit( values[ scatter     ] );
        set_bit( values[ scatter + 1 ] );
        set_bit( values[ scatter + 2 ] );
        set_bit( values[ scatter + 3 ] );
    }
    for ( ; scatter < count; ++scatter ) {
        set_bit( values[ scatter ] );
    }
    finish();
}

// Flips the bit of every value of a sorted array in a bitset's own words. The cardinality is kept exact by the
// sign of each flip, or, when `Lazy`, left stale for the caller to repair.
// [croaring-ref] deps/croaring/src/bitset_util.c:bitset_flip_list_withcard
template <bool Lazy, typename Layout, typename CowPolicy = cow_value_semantics>
inline void xor_array_into_bitset_inplace(
    bitset_ref<Layout, CowPolicy> lhs,
    array_cref<Layout, CowPolicy> const rhs
) noexcept {
    if constexpr ( !Lazy ) {
        settle_stale_cardinality( lhs );
    }
    auto & words{ lhs.words.as_array() };
    std::ptrdiff_t delta{ 0 };
    for ( auto const value : rhs.values ) {
        auto       & word{ words[ static_cast<std::size_t>( value ) >> 6U ] };
        auto const   shift{ static_cast<unsigned>( value ) & 63U };
        delta += 1 - 2 * static_cast<std::ptrdiff_t>( ( word >> shift ) & 1U );
        word ^= std::uint64_t{ 1 } << shift;
    }
    if constexpr ( Lazy ) {
        lhs.mark_cardinality_unknown();
    } else {
        lhs.cardinality = static_cast<std::uint32_t>( static_cast<std::ptrdiff_t>( lhs.size() ) + delta );
    }
    lhs.mark_endpoints_stale();
}

// Calls `apply( word index, mask )` for every word the runs touch, with the bits of the runs that lie in it.
template <typename Layout, typename CowPolicy, typename Apply>
[[ gnu::always_inline ]] inline void for_each_run_word_mask( run_cref<Layout, CowPolicy> const runs, Apply && apply ) noexcept {
    for ( auto const & current : runs.runs ) {
        auto const first_word{ static_cast<std::size_t>( current.begin ) >> 6U };
        auto const last_word { static_cast<std::size_t>( current.end   ) >> 6U };
        auto const first_mask{ std::uint64_t{ 0 } - ( std::uint64_t{ 1 } << ( current.begin & 63U ) ) };
        auto const last_mask { ( std::uint64_t{ 2 } << ( current.end & 63U ) ) - 1U };
        if ( first_word == last_word ) {
            apply( first_word, first_mask & last_mask );
            continue;
        }
        apply( first_word, first_mask );
        for ( auto index{ first_word + 1U }; index < last_word; ++index ) {
            apply( index, ~std::uint64_t{ 0 } );
        }
        apply( last_word, last_mask );
    }
}

// Flips every bit of every run in a bitset's own words, then, unless `Lazy`, counts the words once.
// [croaring-ref] deps/croaring/src/containers/mixed_xor.c:run_bitset_container_xor
template <bool Lazy, typename Layout, typename CowPolicy = cow_value_semantics>
inline void xor_runs_into_bitset_inplace(
    bitset_ref<Layout, CowPolicy> lhs,
    run_cref<Layout, CowPolicy> const rhs
) noexcept {
    auto & words{ lhs.words.as_array() };
    for_each_run_word_mask<Layout, CowPolicy>( rhs, [ & ]( std::size_t const index, std::uint64_t const mask ) noexcept { words[ index ] ^= mask; } );
    if constexpr ( Lazy ) {
        lhs.mark_cardinality_unknown();
    } else {
        lhs.cardinality = static_cast<std::uint32_t>( popcount_words( words.data(), words.size() ) );
    }
    lhs.mark_endpoints_stale();
}

// Sets (`Set`) or clears the bits of one run that spans several words, and returns how many bits changed.
template <bool Set>
[[ gnu::noinline ]] std::size_t apply_run_over_words( std::uint64_t * const words, std::uint32_t const begin, std::uint32_t const end ) noexcept {
    std::size_t const first_word{ begin / 64U };
    std::size_t const last_word { end   / 64U };
    auto const first_mask{ ~std::uint64_t{ 0 } << ( begin % 64U ) };
    auto const last_mask { ~std::uint64_t{ 0 } >> ( ~end & 63U ) };
    std::size_t changed{ 0 };
    auto const apply{ [ & ]( std::size_t const index, std::uint64_t const mask ) noexcept {
        auto const old{ words[ index ] };
        if constexpr ( Set ) {
            changed += static_cast<std::size_t>( std::popcount( mask & ~old ) );
            words[ index ] = old | mask;
        } else {
            changed += static_cast<std::size_t>( std::popcount( mask & old ) );
            words[ index ] = old & ~mask;
        }
    } };
    apply( first_word, first_mask );
    for ( auto index{ first_word + 1U }; index < last_word; ++index ) {
        apply( index, ~std::uint64_t{ 0 } );
    }
    apply( last_word, last_mask );
    return changed;
}

// Sets (`Set`) or clears every bit of every run in a bitset's own words, keeping the cardinality exact by
// the bits that change. A run inside one word, which is the usual run of a many-run container, is decided by one
// xor of its ends and takes one mask; a longer run goes through apply_run_over_words.
// [croaring-ref] deps/croaring/src/containers/mixed_union.c:run_bitset_container_union
// [croaring-ref] deps/croaring/src/containers/mixed_andnot.c:bitset_run_container_andnot
template <bool Set, typename Layout, typename CowPolicy = cow_value_semantics>
inline void apply_runs_to_bitset_inplace(
    bitset_ref<Layout, CowPolicy> lhs,
    run_cref<Layout, CowPolicy> const rhs
) noexcept {
    settle_stale_cardinality( lhs );
    auto * const words{ lhs.words.as_array().data() };
    std::size_t changed{ 0 };
    auto const * run { rhs.runs.data() };
    auto const * const last{ run + rhs.runs.size() };
    for ( ; run != last; ++run ) {
        std::uint32_t const begin{ run->begin };
        std::uint32_t const end  { run->end   };
        if ( ( ( begin ^ end ) >> 6U ) != 0U ) [[ unlikely ]] {
            changed += apply_run_over_words<Set>( words, begin, end );
            continue;
        }
        auto const mask{ ( ~std::uint64_t{ 0 } << ( begin & 63U ) ) & ( ~std::uint64_t{ 0 } >> ( ~end & 63U ) ) };
        auto * const word{ words + ( begin >> 6U ) };
        auto const old{ *word };
        if constexpr ( Set ) {
            changed += static_cast<std::size_t>( std::popcount( mask & ~old ) );
            *word = old | mask;
        } else {
            changed += static_cast<std::size_t>( std::popcount( mask & old ) );
            *word = old & ~mask;
        }
    }
    if constexpr ( Set ) {
        lhs.cardinality += static_cast<std::uint32_t>( changed );
    } else {
        lhs.cardinality -= static_cast<std::uint32_t>( changed );
    }
    lhs.mark_endpoints_stale();
}

// How the intersection of a run list with a bitset is made, from the number of runs and the values they hold: the runs
// cover half of the chunk or more (dense_runs: the gaps are few, and are cleared, with the cardinality kept by the bits
// they hold), they hold fewer values than an array can (sparse: the result is an array, extracted from the covered
// words), they are many and cover 3/16 to 7/16 of the chunk (clone_and_recount: the gaps are cleared and the block
// counted once), or the covered words are filled under their masks (masked_fill). The first and the third begin by
// copying the bitset into a block of their own; a bitset that is the left side of an in-place intersection and has no
// other owner is cleared where it lies instead.
enum class run_bitset_form : std::uint8_t { dense_runs, sparse, clone_and_recount, masked_fill };

template <typename Layout>
[[nodiscard]] constexpr run_bitset_form run_bitset_form_of( std::size_t const run_count, std::size_t const run_cardinality, std::size_t const array_to_bitset_threshold ) noexcept {
    if ( run_cardinality >= Layout::low_domain_size / 2U ) {
        return run_bitset_form::dense_runs;
    }
    if ( run_cardinality < array_to_bitset_threshold ) {
        return run_bitset_form::sparse;
    }
    if ( run_count > 32U && run_cardinality >= Layout::low_domain_size * 3U / 16U && run_cardinality < Layout::low_domain_size * 7U / 16U ) {
        return run_bitset_form::clone_and_recount;
    }
    return run_bitset_form::masked_fill;
}

// The gaps between the runs and before and after them of a bitset cleared in its own words, the cardinality kept by the bits
// each gap clears (`Counted`) or counted once, whole, afterwards.
template <bool Counted, typename Layout, typename CowPolicy>
inline void clear_bitset_outside_runs( bitset_ref<Layout, CowPolicy> lhs, run_cref<Layout, CowPolicy> const rhs ) noexcept {
    auto & words{ lhs.words.as_array() };
    auto * const data{ words.data() };
    std::size_t removed{ 0 };
    auto const clear_gap{ [ & ]( std::uint32_t const begin, std::uint32_t const end ) noexcept {   // inclusive
        auto const first_word{ begin >> 6U };
        auto const last_word { end   >> 6U };
        auto const first_mask{ ~std::uint64_t{ 0 } << ( begin & 63U ) };
        auto const last_mask { ~std::uint64_t{ 0 } >> ( ~end & 63U ) };
        if ( first_word == last_word ) {
            auto const mask{ first_mask & last_mask };
            if constexpr ( Counted ) { removed += static_cast<std::size_t>( std::popcount( data[ first_word ] & mask ) ); }
            data[ first_word ] &= ~mask;
            return;
        }
        if constexpr ( Counted ) {
            removed += static_cast<std::size_t>( std::popcount( data[ first_word ] & first_mask ) );
            removed += static_cast<std::size_t>( std::popcount( data[ last_word  ] & last_mask  ) );
        }
        data[ first_word ] &= ~first_mask;
        data[ last_word  ] &= ~last_mask;
        if constexpr ( Counted ) {
            for ( auto index{ first_word + 1U }; index < last_word; ++index ) {
                removed += static_cast<std::size_t>( std::popcount( data[ index ] ) );
                data[ index ] = 0;
            }
        } else {
            std::fill( data + first_word + 1U, data + last_word, std::uint64_t{ 0 } );
        }
    } };
    std::uint32_t next{ 0 };   // the first value no run seen so far covers
    for ( auto const & current : rhs.runs ) {
        if ( current.begin > next ) {
            clear_gap( next, static_cast<std::uint32_t>( current.begin ) - 1U );
        }
        next = static_cast<std::uint32_t>( current.end ) + 1U;
    }
    if ( next < Layout::low_domain_size ) {
        clear_gap( next, static_cast<std::uint32_t>( Layout::low_domain_size ) - 1U );
    }
    if constexpr ( Counted ) {
        lhs.cardinality -= static_cast<std::uint32_t>( removed );
    } else {
        lhs.cardinality = static_cast<std::uint32_t>( popcount_words( data, words.size() ) );
    }
    lhs.mark_endpoints_stale();
}

// Clears every bit of a bitset's own words that lies outside the runs (the gaps between them and before and after
// them): the intersection with a run list, where the bitset is the left side and has no other owner. The block is
// not copied. The cardinality is kept exact by the bits each gap clears (`counted`: the runs cover so much of the chunk
// that the gaps hold few words), or counted once, as a whole, after the gaps are cleared (the reference's way).
// [croaring-ref] deps/croaring/src/containers/mixed_intersection.c:run_bitset_container_intersection (the branch that
// resets the gaps in the bitset it was given)
template <typename Layout, typename CowPolicy = cow_value_semantics>
inline void intersect_bitset_runs_inplace(
    bitset_ref<Layout, CowPolicy> lhs,
    run_cref<Layout, CowPolicy> const rhs,
    bool const counted
) noexcept {
    if ( counted ) {
        settle_stale_cardinality( lhs );
        clear_bitset_outside_runs<true>( lhs, rhs );
    } else {
        clear_bitset_outside_runs<false>( lhs, rhs );
    }
}

// lhs.words ^= rhs.words with the cardinality left stale, for a fold whose caller repairs it once at the end.
// [croaring-ref] deps/croaring/src/containers/bitset.c:bitset_container_xor_nocard
template <typename Layout, typename CowPolicy = cow_value_semantics>
inline void xor_bitset_bitset_inplace_lazy(
    bitset_ref<Layout, CowPolicy> lhs,
    bitset_cref<Layout, CowPolicy> const rhs
) noexcept {
    auto       * const a{ lhs.words.as_array().data() };
    auto const * const b{ rhs.words.as_array().data() };
    for ( std::size_t i{ 0 }; i < Layout::word_count; ++i ) { a[ i ] ^= b[ i ]; }
    lhs.mark_cardinality_unknown();
    lhs.mark_endpoints_stale();
}

// A bitset handle holding the words of `source` (and its cardinality), in a retired payload when one is offered.
template <typename Layout, typename CowPolicy = cow_value_semantics>
[[nodiscard]] inline container_handle<Layout, CowPolicy> clone_bitset_words(
    bitset_cref<Layout, CowPolicy> const source,
    container_handle<Layout, CowPolicy> && reuse = {}
) {
    auto result{ reuse.holds_bitset()
        ? std::move( reuse )
        : container_handle<Layout, CowPolicy>::make_bitset_uninitialized() };
    std::memcpy( result.payload_data_raw(), source.words.begin(), sizeof( word_array<Layout> ) );
    result.set_cardinality( static_cast<std::uint32_t>( source.size() ) );
    result.mark_endpoints_stale();
    return result;
}

} // namespace frsr::roaring::detail
