#pragma once

// The set-bit count of a block of words, which the operand adapters (interop_operands.hpp) use to size a piece.

#include <frsr/roaring/hw_info.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>

namespace frsr::roaring::detail {

#if FRSR_ROARING_X86_V4

FRSR_ROARING_X86_V4_KERNEL
[[nodiscard]] inline std::size_t popcount_words_v4( std::uint64_t const * const words, std::size_t const n ) noexcept {
    std::size_t cardinality{ 0 };
    for ( std::size_t i{ 0 }; i < n; ++i ) { cardinality += static_cast<std::size_t>( std::popcount( words[ i ] ) ); }
    return cardinality;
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
    std::size_t cardinality{ 0 };
    for ( std::size_t i{ 0 }; i < n; ++i ) { cardinality += static_cast<std::size_t>( std::popcount( words[ i ] ) ); }
    return cardinality;
}

} // namespace frsr::roaring::detail
