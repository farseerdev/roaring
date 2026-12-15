#pragma once

// The set-bit count of a block of words, which the operand adapters (interop_operands.hpp) use to size a piece.

#include <frsr/roaring/hw_info.hpp>

#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>

namespace frsr::roaring::detail {

// The plain loop, written once: the baseline calls it, and on the AVX-512 tier a kernel compiled for that tier wraps it
// (compiler-generated dispatch cannot reach the tier's vector popcount, see bitset_ops.hpp).
[[ gnu::always_inline ]] inline std::size_t popcount_words_loop( std::uint64_t const * const words, std::size_t const n ) noexcept {
    std::size_t cardinality{ 0 };
    for ( std::size_t i{ 0 }; i < n; ++i ) { cardinality += static_cast<std::size_t>( std::popcount( words[ i ] ) ); }
    return cardinality;
}

#if FRSR_ROARING_X86_V4

FRSR_ROARING_X86_V4_KERNEL
[[nodiscard]] inline std::size_t popcount_words_v4( std::uint64_t const * const words, std::size_t const n ) noexcept {
    return popcount_words_loop( words, n );
}

#endif

// Set-bit count of `n` words: one VPOPCNTQ per register on the AVX-512 tier, elsewhere the plain loop.
// [croaring-ref] deps/croaring/src/containers/bitset.c:bitset_container_compute_cardinality
[[nodiscard]] inline std::size_t popcount_words( std::uint64_t const * const words, std::size_t const n ) noexcept {
#if FRSR_ROARING_X86_V4
    if ( have_x86_v4() ) [[likely]] {
        return popcount_words_v4( words, n );
    }
#endif
#if defined( __aarch64__ ) || defined( _M_ARM64 )
    // The count of each byte summed: the form the compiler turns into the vector byte count (CNT) and widening adds
    // that the reference spells out by hand. The same sum taken a word at a time is vectorized with an extra reduction
    // step per vector, and ran a sixth longer on a bitset of 1024 words.
    // [croaring-ref] deps/croaring/src/containers/bitset.c:bitset_container_compute_cardinality (CROARING_USENEON)
    // (A sum in 32 bits holds the bits of up to 2^26 words: a bitset has 1024.)
    assert( n <= ( std::size_t{ 1 } << 26 ) );
    auto const * const bytes{ reinterpret_cast<std::uint8_t const *>( words ) };
    std::uint32_t byte_sum{ 0 };
    for ( std::size_t i{ 0 }; i < n * sizeof( std::uint64_t ); ++i ) { byte_sum += static_cast<std::uint32_t>( std::popcount( bytes[ i ] ) ); }
    return byte_sum;
#else
    return popcount_words_loop( words, n );
#endif
}

} // namespace frsr::roaring::detail
