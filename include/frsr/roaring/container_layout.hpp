#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace frsr::roaring {

namespace detail {

template <std::unsigned_integral Key>
struct default_layout {
    static constexpr unsigned key_bits{ std::numeric_limits<Key>::digits };
    static constexpr unsigned low_bits{ key_bits < 16 ? key_bits : 16 };
    static constexpr std::size_t low_domain_size{ std::size_t{ 1 } << low_bits };
    static constexpr std::size_t word_count{ low_domain_size / 64 };
    // The largest cardinality a chunk holds as an array; one more is a bitset. For 16-bit lows it is the
    // byte-parity point (two bytes a value against a bit a value), the limit of the portable format as well;
    // a smaller domain keeps an array up to 64 values.
    static constexpr std::size_t array_max_cardinality{ low_domain_size >= 1024 ? low_domain_size / 16 : 64 };
    static constexpr Key low_mask{
        low_bits == key_bits
            ? std::numeric_limits<Key>::max()
            : static_cast<Key>( ( Key{ 1 } << low_bits ) - 1 )
    };

    using key_type = Key;
    using chunk_type = std::conditional_t<( key_bits <= 32 ), std::uint16_t, Key>;
    using low_type = std::conditional_t<( low_bits <= 8 ), std::uint8_t, std::uint16_t>;

    // What a container's next_after() returns: the next value widened past low_type, so that "no
    // further value" is a value of its own (no_next) and not a std::optional, which some ABIs
    // pass through memory (a store-forwarding stall on every call).
    using next_type = std::uint32_t;
    static constexpr next_type no_next{ std::numeric_limits<next_type>::max() };

    static constexpr chunk_type chunk_key( key_type const value ) noexcept {
        if constexpr ( key_bits == low_bits ) {
            return static_cast<chunk_type>( 0 );
        } else {
            return static_cast<chunk_type>( value >> low_bits );
        }
    }

    static constexpr low_type low_key( key_type const value ) noexcept {
        return static_cast<low_type>( value & low_mask );
    }

    // The first value of a chunk.
    static constexpr key_type chunk_base( chunk_type const chunk ) noexcept {
        if constexpr ( key_bits == low_bits ) {
            return key_type{ 0 };
        } else {
            return static_cast<key_type>( static_cast<key_type>( chunk ) << low_bits );
        }
    }

    static constexpr key_type compose( chunk_type const chunk, low_type const low ) noexcept {
        if constexpr ( key_bits == low_bits ) {
            return static_cast<key_type>( low );
        } else {
            return static_cast<key_type>( ( static_cast<key_type>( chunk ) << low_bits ) | static_cast<key_type>( low ) );
        }
    }
};

} // namespace detail

template <std::unsigned_integral Key>
using container_layout = detail::default_layout<Key>;

} // namespace frsr::roaring
