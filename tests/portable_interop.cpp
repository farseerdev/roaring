// The standard Roaring portable format, in both directions, against CRoaring:
// frsr writes what CRoaring reads and the other way round, byte for byte where
// the container kinds agree. Input that does not fit the buffer, or that the loaded form cannot represent, is
// refused by the load; input that is in bounds but not a valid bitmap (unordered, overlapping, a count that is
// not the number of its values) loads as it is, as with the reference, and validate() names what is wrong.

#include "bitmap_definitions.hpp"

#include <gtest/gtest.h>
#include <roaring/roaring.h>
#include <roaring/roaring64.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <concepts>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

using Bitmap32 = frsr::roaring::bitmap<std::uint32_t>;
using Bitmap64 = frsr::roaring::bitmap<std::uint64_t>;
using Bytes    = std::vector<std::byte>;

// The reference side, one trait per key width.
struct Reference32 {
    using bitmap = Bitmap32;
    using handle = std::unique_ptr<roaring_bitmap_t, decltype( &roaring_bitmap_free )>;

    static handle build( std::span<std::uint64_t const> values, bool const optimize ) {
        std::vector<std::uint32_t> narrow( values.begin(), values.end() );
        handle result{ roaring_bitmap_create(), &roaring_bitmap_free };
        roaring_bitmap_add_many( result.get(), narrow.size(), narrow.data() );
        if ( optimize ) {
            roaring_bitmap_run_optimize( result.get() );
        }
        return result;
    }
    static Bytes serialize( handle const & r ) {
        Bytes bytes( roaring_bitmap_portable_size_in_bytes( r.get() ) );
        EXPECT_EQ( roaring_bitmap_portable_serialize( r.get(), reinterpret_cast<char *>( bytes.data() ) ), bytes.size() );
        return bytes;
    }
    static handle deserialize( Bytes const & bytes ) {
        return handle{ roaring_bitmap_portable_deserialize_safe( reinterpret_cast<char const *>( bytes.data() ), bytes.size() ), &roaring_bitmap_free };
    }
    static std::vector<std::uint64_t> values( handle const & r ) {
        std::vector<std::uint32_t> raw( roaring_bitmap_get_cardinality( r.get() ) );
        roaring_bitmap_to_uint32_array( r.get(), raw.data() );
        return { raw.begin(), raw.end() };
    }
};

struct Reference64 {
    using bitmap = Bitmap64;
    using handle = std::unique_ptr<roaring64_bitmap_t, decltype( &roaring64_bitmap_free )>;

    static handle build( std::span<std::uint64_t const> values, bool const optimize ) {
        handle result{ roaring64_bitmap_create(), &roaring64_bitmap_free };
        roaring64_bitmap_add_many( result.get(), values.size(), values.data() );
        if ( optimize ) {
            roaring64_bitmap_run_optimize( result.get() );
        }
        return result;
    }
    static Bytes serialize( handle const & r ) {
        Bytes bytes( roaring64_bitmap_portable_size_in_bytes( r.get() ) );
        EXPECT_EQ( roaring64_bitmap_portable_serialize( r.get(), reinterpret_cast<char *>( bytes.data() ) ), bytes.size() );
        return bytes;
    }
    static handle deserialize( Bytes const & bytes ) {
        return handle{ roaring64_bitmap_portable_deserialize_safe( reinterpret_cast<char const *>( bytes.data() ), bytes.size() ), &roaring64_bitmap_free };
    }
    static std::vector<std::uint64_t> values( handle const & r ) {
        std::vector<std::uint64_t> raw( roaring64_bitmap_get_cardinality( r.get() ) );
        roaring64_bitmap_to_uint64_array( r.get(), raw.data() );
        return raw;
    }
};

struct Fixture {
    std::string                name;
    std::vector<std::uint64_t> values;   // sorted, unique
};

void append_range( std::vector<std::uint64_t> & out, std::uint64_t const first, std::uint64_t const last ) {
    for ( auto value{ first }; value <= last; ++value ) {
        out.push_back( value );
    }
}

void append_random( std::vector<std::uint64_t> & out, std::mt19937_64 & rng, std::uint64_t const base, std::size_t const count ) {
    for ( std::size_t i{ 0 }; i < count; ++i ) {
        out.push_back( base + ( rng() & 0xFFFFU ) );
    }
}

void finish( Fixture & fixture ) {
    std::ranges::sort( fixture.values );
    auto const duplicates{ std::ranges::unique( fixture.values ) };
    fixture.values.erase( duplicates.begin(), duplicates.end() );
}

// Container shapes of every kind, empty/single/full, the array/bitset boundary and
// bitmaps with fewer and more than four containers (with and without runs, which is
// where the offset header comes and goes). `high` shifts the whole set into another
// 32-bit bucket of a 64-bit key space.
std::vector<Fixture> make_fixtures( std::uint64_t const high ) {
    std::mt19937_64 rng{ 20261019U + high };
    constexpr std::uint64_t chunk{ 65536U };
    std::vector<Fixture> result;
    auto const add{ [&]( std::string name, auto && fill ) {
        Fixture fixture{ std::move( name ), {} };
        fill( fixture.values );
        for ( auto & value : fixture.values ) {
            value += high;
        }
        finish( fixture );
        result.push_back( std::move( fixture ) );
    } };

    add( "empty", []( auto & ) {} );
    add( "single", []( auto & v ) { v.push_back( 123456U ); } );
    add( "single_last", []( auto & v ) { v.push_back( 0xFFFFFFFFULL ); } );
    add( "array", [&]( auto & v ) { append_random( v, rng, 3 * chunk, 300 ); } );
    add( "array_4096", [&]( auto & v ) { for ( std::uint64_t i{ 0 }; i < 4096; ++i ) v.push_back( chunk + i * 16 ); } );
    add( "bitset_4097", [&]( auto & v ) { for ( std::uint64_t i{ 0 }; i < 4097; ++i ) v.push_back( chunk + i * 15 ); } );
    add( "bitset", [&]( auto & v ) { append_random( v, rng, chunk, 30000 ); } );
    add( "run", []( auto & v ) { append_range( v, 2 * chunk + 100, 2 * chunk + 30000 ); } );
    add( "run_many", [&]( auto & v ) { for ( std::uint64_t i{ 0 }; i < 200; ++i ) append_range( v, 5 * chunk + i * 300, 5 * chunk + i * 300 + 120 ); } );
    add( "full_chunk", []( auto & v ) { append_range( v, 7 * chunk, 8 * chunk - 1 ); } );
    add( "full_three", []( auto & v ) { append_range( v, 0, 3 * chunk - 1 ); } );
    add( "mixed", [&]( auto & v ) {
        append_random( v, rng, 0, 100 );
        append_random( v, rng, chunk, 20000 );
        append_range( v, 2 * chunk + 10, 2 * chunk + 40000 );
        append_random( v, rng, 40000 * chunk, 50 );
        append_range( v, 65535 * chunk, 65535 * chunk + 65535 );
    } );
    add( "three_containers_with_run", [&]( auto & v ) {
        append_random( v, rng, 0, 50 );
        append_range( v, chunk, chunk + 9000 );
        append_random( v, rng, 2 * chunk, 5000 );
    } );
    add( "three_containers_no_run", [&]( auto & v ) {
        for ( std::uint64_t c{ 0 }; c < 3; ++c ) append_random( v, rng, c * chunk, 40 );
    } );
    add( "many_containers", [&]( auto & v ) {
        for ( std::uint64_t c{ 0 }; c < 400; ++c ) {
            if ( c % 7 == 0 ) append_range( v, c * chunk + 5, c * chunk + 5 + c * 20 );
            else if ( c % 5 == 0 ) append_random( v, rng, c * chunk, 6000 );
            else append_random( v, rng, c * chunk, 1 + c % 90 );
        }
    } );
    return result;
}

std::vector<Fixture> make_all_fixtures_64() {
    std::vector<Fixture> all;
    for ( std::uint64_t const high : { 0ULL, 1ULL << 32, 7ULL << 32, 0xFFFFFFFEULL << 32 } ) {
        for ( auto & fixture : make_fixtures( high ) ) {
            if ( high != 0 && fixture.name == "single_last" ) {
                continue;   // would overflow the 64-bit space when shifted
            }
            if ( high != 0 ) fixture.name += "@" + std::to_string( high >> 32 );
            all.push_back( std::move( fixture ) );
        }
    }
    // Several high-32 buckets in ONE bitmap, including the extremes.
    Fixture spanning{ "buckets", {} };
    for ( auto const & fixture : make_fixtures( 0 ) ) {
        if ( fixture.name != "mixed" && fixture.name != "run_many" ) continue;
        for ( std::uint64_t const high : { 0ULL, 3ULL << 32, 9ULL << 32, 0xFFFFFFFFULL << 32 } ) {
            for ( auto const value : fixture.values ) spanning.values.push_back( value + high );
        }
    }
    spanning.values.push_back( ~std::uint64_t{ 0 } );
    finish( spanning );
    all.push_back( std::move( spanning ) );
    // One value per bucket: as many buckets as values.
    Fixture sparse{ "one_per_bucket", {} };
    for ( std::uint64_t i{ 0 }; i < 100; ++i ) sparse.values.push_back( ( i * 40000001ULL ) << 32 | ( i * 977 ) );
    finish( sparse );
    all.push_back( std::move( sparse ) );
    return all;
}

std::vector<Fixture> make_all_fixtures_32() {
    return make_fixtures( 0 );
}

template <typename Ref>
typename Ref::bitmap build_frsr( std::span<std::uint64_t const> values, bool const optimize ) {
    using key_type = typename Ref::bitmap::key_type;
    std::vector<key_type> keys( values.begin(), values.end() );
    typename Ref::bitmap result{ std::span<key_type const>{ keys } };
    if ( optimize ) {
        result.optimize_for_storage();
    }
    return result;
}

template <typename Ref>
Bytes frsr_bytes( typename Ref::bitmap const & bitmap ) {
    // A dirty destination: every output byte has to be written by the serializer.
    Bytes bytes( bitmap.portable_size_in_bytes(), std::byte{ 0xA5 } );
    EXPECT_EQ( bitmap.portable_serialize( bytes ), bytes.size() );
    return bytes;
}

template <typename Ref>
std::vector<std::uint64_t> frsr_values( typename Ref::bitmap const & bitmap ) {
    auto const raw{ bitmap.to_vector() };
    return { raw.begin(), raw.end() };
}

template <typename Ref>
void check_interop( std::vector<Fixture> const & fixtures ) {
    for ( auto const & fixture : fixtures ) {
        for ( bool const optimize : { false, true } ) {
            SCOPED_TRACE( fixture.name + ( optimize ? " optimized" : " plain" ) );
            auto const mine{ build_frsr<Ref>( fixture.values, optimize ) };
            auto const theirs{ Ref::build( fixture.values, optimize ) };

            // frsr -> bytes -> CRoaring (the safe reader) == original.
            auto const written{ frsr_bytes<Ref>( mine ) };
            auto const read_back{ Ref::deserialize( written ) };
            ASSERT_NE( read_back, nullptr );
            EXPECT_EQ( Ref::values( read_back ), fixture.values );

            // CRoaring -> bytes -> frsr == original.
            auto const reference_bytes{ Ref::serialize( theirs ) };
            auto const loaded{ Ref::bitmap::portable_deserialize( reference_bytes ) };
            ASSERT_TRUE( loaded.has_value() );
            EXPECT_EQ( loaded->size(), fixture.values.size() );
            EXPECT_EQ( frsr_values<Ref>( *loaded ), fixture.values );
            EXPECT_TRUE( *loaded == mine );

            // The same bytes also when the writer is frsr.
            auto const reloaded{ Ref::bitmap::portable_deserialize( written ) };
            ASSERT_TRUE( reloaded.has_value() );
            EXPECT_EQ( frsr_values<Ref>( *reloaded ), fixture.values );

            // Same logical set and same container kinds => same bytes. Run-optimizing
            // both sides makes the kinds a function of the set.
            if ( optimize ) {
                EXPECT_EQ( written.size(), reference_bytes.size() );
                EXPECT_TRUE( written == reference_bytes );
            }
        }
    }
}

TEST( FrsrRoaringPortable, Interop32 ) {
    check_interop<Reference32>( make_all_fixtures_32() );
}

TEST( FrsrRoaringPortable, Interop64 ) {
    check_interop<Reference64>( make_all_fixtures_64() );
}

// A deserialized bitmap is a first-class bitmap: it mutates and combines like any other.
TEST( FrsrRoaringPortable, LoadedBitmapStaysUsable ) {
    auto fixtures{ make_all_fixtures_32() };
    for ( auto const & fixture : fixtures ) {
        auto const theirs{ Reference32::build( fixture.values, true ) };
        auto loaded{ *Bitmap32::portable_deserialize( Reference32::serialize( theirs ) ) };
        auto expected{ build_frsr<Reference32>( fixture.values, false ) };
        for ( std::uint32_t const value : { 0U, 77U, 65536U + 5U, 300000U, 0xFFFFFFFFU } ) {
            loaded.add( value );
            expected.add( value );
        }
        loaded.remove( 123456U );
        expected.remove( 123456U );
        EXPECT_TRUE( loaded == expected ) << fixture.name;
        EXPECT_TRUE( ( loaded & expected ) == expected ) << fixture.name;
    }
}

TEST( FrsrRoaringPortable, SizeQueryMatchesReference ) {
    for ( auto const & fixture : make_all_fixtures_64() ) {
        auto const mine{ build_frsr<Reference64>( fixture.values, true ) };
        auto const theirs{ Reference64::build( fixture.values, true ) };
        EXPECT_EQ( mine.portable_size_in_bytes(), roaring64_bitmap_portable_size_in_bytes( theirs.get() ) ) << fixture.name;
    }
}

// ---- malformed input ---------------------------------------------------------------

template <typename Bitmap>
void expect_rejected( Bytes const & bytes, char const * what ) {
    EXPECT_FALSE( Bitmap::portable_deserialize( bytes ).has_value() ) << what;
}

// Changing a bitmap that was never validated and is not valid, and combining it with an array, a run and a bitset
// bitmap and with itself: the answers are meaningless, but no operation may write outside the memory it owns.
template <typename Bitmap>
void mutate_unvalidated( Bitmap loaded ) {
    std::vector<std::uint32_t> array_keys, run_keys, bitset_keys;
    for ( std::uint32_t v{ 3 }; v < 9000; v += 3 ) { array_keys.push_back( v ); }
    for ( std::uint32_t v{ 4 }; v < 5000; ++v ) { run_keys.push_back( v ); }
    for ( std::uint32_t v{ 0 }; v < 60000; v += 2 ) { bitset_keys.push_back( v ); }
    for ( auto const * const keys : { &array_keys, &run_keys, &bitset_keys } ) {
        Bitmap other{ std::span<std::uint32_t const>{ *keys } };
        if ( keys == &run_keys ) { other.optimize(); }
        { auto c{ loaded }; c &= other; (void)c.size(); }
        { auto c{ loaded }; c |= other; (void)c.size(); }
        { auto c{ loaded }; c -= other; (void)c.size(); }
        { auto c{ loaded }; c ^= other; (void)c.size(); }
        { auto c{ other }; c &= loaded; (void)c.size(); }
        { auto c{ other }; c |= loaded; (void)c.size(); }
        { auto c{ other }; c -= loaded; (void)c.size(); }
        { auto c{ other }; c ^= loaded; (void)c.size(); }
        (void)loaded.intersects( other ); (void)loaded.is_subset_of( other ); (void)( loaded == other );
    }
    { auto c{ loaded }; c &= loaded; c |= loaded; c -= loaded; c ^= loaded; }
    { auto c{ loaded }; c.optimize(); (void)c.size(); }
    { auto c{ loaded }; for ( std::uint32_t v : { 0U, 1U, 5U, 10U, 17U, 100U, 4095U, 4096U, 65535U } ) { (void)c.remove( v ); (void)c.add( v ); } (void)c.size(); }
}

// What can be done with a loaded bitmap that validate() refused for the order of its values: everything that only reads
// it, and writing it out. Its answers are meaningless, but nothing may touch memory it does not own (a sanitiser build
// checks). Walking it in order, and changing it (`walk`), are left to builds without assertions, which are what a loader's
// caller runs: a debug build asserts the order of runs and the counts that validate() reports. `walk` is only for a bitmap
// whose bitsets are known to hold what they declare: listing the values of one that does not is undefined.
template <typename Bitmap>
void exercise_unvalidated( Bitmap const & loaded, bool const walk = true ) {
    (void)loaded.size();
    (void)loaded.statistics();
    (void)loaded.data_byte_size();
    for ( typename Bitmap::key_type probe : { typename Bitmap::key_type{ 0 }, typename Bitmap::key_type{ 5 }, typename Bitmap::key_type{ 9 }, typename Bitmap::key_type{ 20 }, typename Bitmap::key_type{ 61 }, typename Bitmap::key_type{ 4095 }, typename Bitmap::key_type{ 65535 } } ) {
        (void)loaded.contains( probe );
    }
    Bytes written( loaded.portable_size_in_bytes() );
    EXPECT_EQ( loaded.portable_serialize( written ), written.size() );
    auto const copy{ loaded };
    (void)copy;
    (void)walk;
#ifdef NDEBUG
    if ( !walk ) {
        return;
    }
    if ( !loaded.empty() ) {
        (void)loaded.front();
        (void)loaded.back();
        (void)loaded.contains( loaded.front() );
        (void)loaded.contains( loaded.back() );
    }
    std::size_t visited{ 0 };
    for ( auto const value : loaded ) {
        (void)value;
        ++visited;
    }
    (void)visited;
    (void)loaded.to_vector();
    if constexpr ( std::same_as<Bitmap, Bitmap32> ) {
        mutate_unvalidated( loaded );
    }
#endif
}

// The bytes are in bounds, so the load takes them; validate() refuses what they made.
template <typename Bitmap>
void expect_loaded_but_invalid( Bytes const & bytes, char const * what ) {
    auto const loaded{ Bitmap::portable_deserialize( bytes ) };
    ASSERT_TRUE( loaded.has_value() ) << what;
    auto const problem{ loaded->validate() };
    ASSERT_NE( problem, nullptr ) << what;
    EXPECT_STRNE( problem, "a bitset's cardinality header differs from its popcount" ) << what;
    exercise_unvalidated( *loaded );
}

// As above for a bitset whose declared count is not what its bits hold: validate() refuses it, and nothing else is done
// with it, because listing the values of such a bitset writes one value per set bit into a buffer sized by the count.
template <typename Bitmap>
void expect_loaded_but_count_invalid( Bytes const & bytes, char const * what ) {
    auto const loaded{ Bitmap::portable_deserialize( bytes ) };
    ASSERT_TRUE( loaded.has_value() ) << what;
    EXPECT_NE( loaded->validate(), nullptr ) << what;
}

template <typename T>
void poke( Bytes & bytes, std::size_t const offset, T const value ) {
    ASSERT_LE( offset + sizeof( T ), bytes.size() );
    std::memcpy( bytes.data() + offset, &value, sizeof( T ) );
}

TEST( FrsrRoaringPortable, RejectsEveryTruncation ) {
    for ( auto const & fixture : make_all_fixtures_32() ) {
        if ( fixture.values.size() > 70000 ) continue;   // keep the quadratic sweep small
        auto const bytes{ frsr_bytes<Reference32>( build_frsr<Reference32>( fixture.values, true ) ) };
        for ( std::size_t length{ 0 }; length < bytes.size(); length += 1 + length / 64 ) {
            Bytes const prefix( bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>( length ) );
            EXPECT_FALSE( Bitmap32::portable_deserialize( prefix ).has_value() ) << fixture.name << " prefix " << length;
        }
    }
    for ( auto const & fixture : make_all_fixtures_64() ) {
        if ( fixture.values.size() > 70000 ) continue;
        auto const bytes{ frsr_bytes<Reference64>( build_frsr<Reference64>( fixture.values, true ) ) };
        for ( std::size_t length{ 0 }; length < bytes.size(); length += 1 + length / 64 ) {
            Bytes const prefix( bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>( length ) );
            EXPECT_FALSE( Bitmap64::portable_deserialize( prefix ).has_value() ) << fixture.name << " prefix " << length;
        }
    }
}

TEST( FrsrRoaringPortable, AnArrayOutOfOrderLoadsAndValidateRefusesItAtAnyPosition ) {
    // One array container: cookie, count, (key, card-1), offset, then the values.
    constexpr std::size_t payload{ 16 };
    for ( std::size_t const cardinality : { 2U, 15U, 16U, 17U, 18U, 31U, 32U, 33U, 100U, 4096U } ) {
        std::vector<std::uint64_t> values;
        for ( std::size_t i{ 0 }; i < cardinality; ++i ) {
            values.push_back( 10 + 2 * i );
        }
        auto const valid{ frsr_bytes<Reference32>( build_frsr<Reference32>( values, false ) ) };
        ASSERT_EQ( valid.size(), payload + 2 * cardinality );
        {
            auto const loaded{ Bitmap32::portable_deserialize( valid ) };
            ASSERT_TRUE( loaded.has_value() ) << cardinality;
            EXPECT_EQ( loaded->validate(), nullptr ) << cardinality;
        }
        for ( std::size_t at{ 1 }; at < cardinality; ++at ) {
            auto const previous{ static_cast<std::uint16_t>( values[ at - 1 ] ) };
            auto equal{ valid };
            poke<std::uint16_t>( equal, payload + 2 * at, previous );
            expect_loaded_but_invalid<Bitmap32>( equal, "duplicate value" );
            auto below{ valid };
            poke<std::uint16_t>( below, payload + 2 * at, static_cast<std::uint16_t>( previous - 1 ) );
            expect_loaded_but_invalid<Bitmap32>( below, "descending value" );
        }
    }
}

TEST( FrsrRoaringPortable, RejectsStructurallyInvalidInput ) {
    // Cookie 12346: [cookie][count] then (key, card-1) pairs, offsets, payloads.
    std::vector<std::uint64_t> two_arrays{ 1, 2, 3, 65536 + 9 };
    auto const valid{ frsr_bytes<Reference32>( build_frsr<Reference32>( two_arrays, false ) ) };
    ASSERT_TRUE( Bitmap32::portable_deserialize( valid ).has_value() );
    constexpr std::size_t descriptive{ 8 };
    constexpr std::size_t payload{ descriptive + 2 * 4 + 2 * 4 };

    { auto b{ valid }; poke<std::uint32_t>( b, 0, 0xDEADBEEF ); expect_rejected<Bitmap32>( b, "bad cookie" ); }
    { auto b{ valid }; poke<std::uint32_t>( b, 4, 65537 ); expect_rejected<Bitmap32>( b, "container count above 65536" ); }
    { auto b{ valid }; poke<std::uint32_t>( b, 4, 0xFFFFFFFF ); expect_rejected<Bitmap32>( b, "huge container count" ); }
    { auto b{ valid }; poke<std::uint16_t>( b, descriptive + 4, 0 ); expect_rejected<Bitmap32>( b, "keys not increasing" ); }
    { auto b{ valid }; poke<std::uint16_t>( b, descriptive + 2, 5 ); expect_rejected<Bitmap32>( b, "cardinality exceeding the data" ); }
    { auto b{ valid }; poke<std::uint16_t>( b, payload, 3 ); poke<std::uint16_t>( b, payload + 2, 2 ); expect_loaded_but_invalid<Bitmap32>( b, "unsorted array" ); }
    { auto b{ valid }; poke<std::uint16_t>( b, payload + 2, 1 ); expect_loaded_but_invalid<Bitmap32>( b, "duplicate array value" ); }

    // A bitset whose popcount disagrees with the descriptive header loads (the count is the header's) and fails validate().
    // (Every third value, so that the chunk is a bitset and not a run.)
    std::vector<std::uint64_t> dense;
    for ( std::uint64_t i{ 0 }; i < 20000; ++i ) {
        dense.push_back( 3 * i );
    }
    auto const bitset_bytes{ frsr_bytes<Reference32>( build_frsr<Reference32>( dense, false ) ) };
    ASSERT_EQ( bitset_bytes.size(), 8U + 8U + 8192U );
    ASSERT_EQ( Bitmap32::portable_deserialize( bitset_bytes )->statistics().bitset_containers, 1U );
    { auto b{ bitset_bytes }; b[ b.size() - 1 ] ^= std::byte{ 1 }; expect_loaded_but_count_invalid<Bitmap32>( b, "bitset popcount" ); }

    // The same with the cardinality far from the popcount, either way, and with no bit set. (One container: cookie, count,
    // key, cardinality less one, offset, then the 8 KiB of words.)
    for ( std::uint16_t const declared : { std::uint16_t{ 4096 }, std::uint16_t{ 20000 }, std::uint16_t{ 65535 } } ) {
        for ( std::byte const fill : { std::byte{ 0x00 }, std::byte{ 0xFF }, std::byte{ 0x01 } } ) {
            auto b{ bitset_bytes };
            poke<std::uint16_t>( b, descriptive + 2, declared );
            std::fill( b.end() - 8192, b.end(), fill );
            if ( declared == 65535 && fill == std::byte{ 0xFF } ) {
                auto const loaded{ Bitmap32::portable_deserialize( b ) };   // every bit set: the one that fits
                ASSERT_TRUE( loaded.has_value() );
                EXPECT_EQ( loaded->validate(), nullptr );
            } else {
                expect_loaded_but_count_invalid<Bitmap32>( b, "bitset count far from its popcount" );
            }
        }
    }

    // Run containers: out of range, overlapping, and a cardinality mismatch.
    std::vector<std::uint64_t> runs;
    append_range( runs, 10, 20 );
    append_range( runs, 40, 60 );
    auto const run_bytes{ frsr_bytes<Reference32>( build_frsr<Reference32>( runs, true ) ) };
    auto const run_payload{ run_bytes.size() - ( 2 + 8 ) };
    ASSERT_TRUE( Bitmap32::portable_deserialize( run_bytes ).has_value() );
    { auto b{ run_bytes }; poke<std::uint16_t>( b, run_payload + 2 + 4, 65530 ); expect_rejected<Bitmap32>( b, "run beyond 65535" ); }
    { auto b{ run_bytes }; poke<std::uint16_t>( b, run_payload + 2 + 4, 15 ); expect_loaded_but_invalid<Bitmap32>( b, "overlapping runs" ); }
    { auto b{ run_bytes }; poke<std::uint16_t>( b, run_payload + 2 + 6, 3 ); expect_rejected<Bitmap32>( b, "run cardinality mismatch" ); }
    { auto b{ run_bytes }; poke<std::uint16_t>( b, run_payload, 0 ); expect_rejected<Bitmap32>( b, "zero runs" ); }

    // 64-bit: bucket count and key order.
    std::vector<std::uint64_t> buckets{ 5, 6, ( 3ULL << 32 ) + 1, ( 9ULL << 32 ) + 2 };
    auto const wide{ frsr_bytes<Reference64>( build_frsr<Reference64>( buckets, false ) ) };
    ASSERT_TRUE( Bitmap64::portable_deserialize( wide ).has_value() );
    { auto b{ wide }; poke<std::uint64_t>( b, 0, 1ULL << 40 ); expect_rejected<Bitmap64>( b, "bucket count above 32 bits" ); }
    { auto b{ wide }; poke<std::uint64_t>( b, 0, 0xFFFFFFFFULL ); expect_rejected<Bitmap64>( b, "more buckets than bytes" ); }
    { auto b{ wide }; poke<std::uint32_t>( b, 8, 9 ); expect_rejected<Bitmap64>( b, "bucket keys not increasing" ); }
    // The first bucket's array (5, 6) follows its bucket key (8 + 4), cookie, count, key and cardinality, and offset.
    { auto b{ wide }; poke<std::uint16_t>( b, 28, 6 ); poke<std::uint16_t>( b, 30, 5 ); expect_loaded_but_invalid<Bitmap64>( b, "unsorted array in a 64-bit bitmap" ); }
}

// One chunk holding the given runs as (begin, length - 1) pairs: the 12347 cookie, the run flag, the key and
// cardinality, then the run count and the runs. A bitmap of fewer than four containers has no offset table.
struct wire_run {
    std::uint16_t begin;
    std::uint16_t length_less_one;
};

Bytes one_run_chunk( std::vector<wire_run> const & runs ) {
    std::uint32_t covered{ 0 };
    for ( auto const & run : runs ) {
        covered += std::uint32_t{ run.length_less_one } + 1U;
    }
    Bytes bytes( 4 + 1 + 4 + 2 + 4 * runs.size() );
    auto at{ std::size_t{ 0 } };
    auto const put{ [&]( std::uint32_t const value, std::size_t const width ) { std::memcpy( bytes.data() + at, &value, width ); at += width; } };
    put( 12347U, 4 );                    // one container: the count less one is in the cookie's high half
    put( 1U, 1 );                        // run flags
    put( 0U, 2 );                        // key
    put( ( covered - 1U ) & 0xFFFFU, 2 );// cardinality less one
    put( static_cast<std::uint32_t>( runs.size() ), 2 );
    for ( auto const & run : runs ) {
        put( run.begin, 2 );
        put( run.length_less_one, 2 );
    }
    return bytes;
}

std::vector<std::uint64_t> values_of_runs( std::vector<wire_run> const & runs ) {
    std::vector<std::uint64_t> values;
    for ( auto const & run : runs ) {
        for ( std::uint32_t v{ run.begin }; v <= std::uint32_t{ run.begin } + run.length_less_one; ++v ) {
            values.push_back( v );
        }
    }
    return values;
}

// A list of `count` well-formed runs of 3 to 5 values a gap of 2 to 4 apart.
std::vector<wire_run> separate_runs( std::size_t const count ) {
    std::vector<wire_run> runs;
    std::uint32_t begin{ 7 };
    for ( std::size_t i{ 0 }; i < count; ++i ) {
        auto const length{ static_cast<std::uint16_t>( 3 + i % 3 ) };
        runs.push_back( { static_cast<std::uint16_t>( begin ), static_cast<std::uint16_t>( length - 1 ) } );
        begin += length + 2 + i % 3;
    }
    return runs;
}

// Run counts that straddle every vector width and unroll a loader might use.
constexpr std::size_t run_list_lengths[]{ 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 257 };

TEST( FrsrRoaringPortable, ALongRunListLoadsAsItIs ) {
    for ( auto const count : run_list_lengths ) {
        auto const runs{ separate_runs( count ) };
        auto const loaded{ Bitmap32::portable_deserialize( one_run_chunk( runs ) ) };
        ASSERT_TRUE( loaded.has_value() ) << count;
        EXPECT_EQ( loaded->statistics().run_containers, 1U ) << count;
        EXPECT_EQ( frsr_values<Reference32>( *loaded ), values_of_runs( runs ) ) << count;
    }
}

TEST( FrsrRoaringPortable, AnOverlappingOrUnsortedRunLoadsAndValidateRefusesItAtAnyPosition ) {
    for ( auto const count : run_list_lengths ) {
        auto const valid{ separate_runs( count ) };
        for ( std::size_t at{ 1 }; at < count; ++at ) {
            auto const previous_end{ static_cast<std::uint16_t>( valid[ at - 1 ].begin + valid[ at - 1 ].length_less_one ) };
            // Begins on the last value of the run before it, then one value earlier, then at the start of that run.
            for ( auto const begin : { previous_end, static_cast<std::uint16_t>( previous_end - 1 ), valid[ at - 1 ].begin } ) {
                auto runs{ valid };
                runs[ at ].begin = begin;
                expect_loaded_but_invalid<Bitmap32>( one_run_chunk( runs ), "a run beginning inside or before the one before it" );
            }
        }
    }
}

// The load takes a bitset's declared count as written and validate() counts the bits against it.
TEST( FrsrRoaringPortable, BitsetWithAWrongDeclaredCountLoadsAndFailsValidate ) {
    std::vector<std::uint64_t> dense;
    for ( std::uint64_t i{ 0 }; i < 20000; ++i ) {
        dense.push_back( 3 * i );
    }
    auto bytes{ frsr_bytes<Reference32>( build_frsr<Reference32>( dense, false ) ) };
    auto const intact{ Bitmap32::portable_deserialize( bytes ) };
    ASSERT_TRUE( intact.has_value() );
    EXPECT_EQ( intact->validate(), nullptr );
    for ( std::uint16_t const declared : { std::uint16_t{ 4096 }, std::uint16_t{ 19998 }, std::uint16_t{ 19999 }, std::uint16_t{ 20000 }, std::uint16_t{ 65535 } } ) {
        poke<std::uint16_t>( bytes, 8 + 2, declared );   // the cardinality less one; 19999 is what it holds
        auto const loaded{ Bitmap32::portable_deserialize( bytes ) };
        ASSERT_TRUE( loaded.has_value() ) << declared;
        EXPECT_EQ( loaded->size(), std::size_t{ declared } + 1U ) << declared;
        auto const problem{ loaded->validate() };
        if ( declared == 19999 ) {
            EXPECT_EQ( problem, nullptr );
        } else {
            ASSERT_NE( problem, nullptr ) << declared;
            EXPECT_STREQ( problem, "a bitset's cardinality header differs from its popcount" ) << declared;
        }
    }
}

TEST( FrsrRoaringPortable, RejectsARunEndingBeyondTheChunk ) {
    for ( auto const count : run_list_lengths ) {
        auto runs{ separate_runs( count ) };
        ASSERT_TRUE( Bitmap32::portable_deserialize( one_run_chunk( runs ) ).has_value() ) << count;
        // The last run ends one value past the chunk, the cardinality in the header still matching the runs.
        runs.back().begin = 65530;
        runs.back().length_less_one = 6;
        EXPECT_FALSE( Bitmap32::portable_deserialize( one_run_chunk( runs ) ).has_value() ) << count;
        // One value less and the run ends on the last value of the chunk, which is fine.
        runs.back().length_less_one = 5;
        EXPECT_TRUE( Bitmap32::portable_deserialize( one_run_chunk( runs ) ).has_value() ) << count;
    }
}

TEST( FrsrRoaringPortable, RejectsARunListWhoseValuesDoNotAddUp ) {
    for ( auto const count : run_list_lengths ) {
        auto bytes{ one_run_chunk( separate_runs( count ) ) };
        poke<std::uint16_t>( bytes, 4 + 1 + 2, static_cast<std::uint16_t>( 1000 ) );
        EXPECT_FALSE( Bitmap32::portable_deserialize( bytes ).has_value() ) << count;
    }
}

TEST( FrsrRoaringPortable, RunsHoldingMoreValuesThanAChunkAreRefused ) {
    // Overlapping, so that the runs hold more values between them than the chunk has.
    for ( auto const count : run_list_lengths ) {
        if ( count < 2 ) continue;
        std::vector<wire_run> runs( count, wire_run{ 0, 65535 } );
        EXPECT_FALSE( Bitmap32::portable_deserialize( one_run_chunk( runs ) ).has_value() ) << count;
        runs.assign( count, wire_run{ 0, 40000 } );
        EXPECT_FALSE( Bitmap32::portable_deserialize( one_run_chunk( runs ) ).has_value() ) << count;
    }
}

// A bitmap that holds touching runs (the reference loads them as they come) against the same values built the ordinary
// way: equal, the same through optimize, and the same through every set operation with an array, a run and a bitset.
void expect_touching_runs_behave( Bitmap32 const & loaded, std::vector<std::uint64_t> const & values, std::string const & what ) {
    std::vector<std::uint32_t> keys( values.begin(), values.end() );
    Bitmap32 const native{ std::span<std::uint32_t const>{ keys } };
    EXPECT_TRUE( loaded == native ) << what;
    EXPECT_TRUE( native == loaded ) << what;
    EXPECT_EQ( loaded.size(), native.size() ) << what;
    EXPECT_EQ( loaded.back(), native.back() ) << what;
    std::vector<std::uint32_t> array_keys, run_keys, bitset_keys;
    for ( std::uint32_t v{ 3 }; v < 600; v += 7 ) { array_keys.push_back( v ); }
    for ( std::uint32_t v{ 20 }; v < 30; ++v ) { run_keys.push_back( v ); }
    for ( std::uint32_t v{ 0 }; v < 20000; v += 2 ) { bitset_keys.push_back( v ); }
    for ( auto const * const operand_keys : { &array_keys, &run_keys, &bitset_keys } ) {
        Bitmap32 operand{ std::span<std::uint32_t const>{ *operand_keys } };
        if ( operand_keys == &run_keys ) { operand.optimize(); }
        auto const same{ [ & ]( auto && operation ) {
            auto mine{ loaded };
            auto theirs{ native };
            operation( mine, operand );
            operation( theirs, operand );
            EXPECT_TRUE( mine == theirs ) << what;
            EXPECT_EQ( mine.validate(), nullptr ) << what;
            mine.optimize();
            EXPECT_TRUE( mine == theirs ) << what;
            EXPECT_EQ( mine.validate(), nullptr ) << what;
        } };
        same( []( Bitmap32 & l, Bitmap32 const & r ) { l &= r; } );
        same( []( Bitmap32 & l, Bitmap32 const & r ) { l |= r; } );
        same( []( Bitmap32 & l, Bitmap32 const & r ) { l -= r; } );
        same( []( Bitmap32 & l, Bitmap32 const & r ) { l ^= r; } );
        same( []( Bitmap32 & l, Bitmap32 const & r ) { Bitmap32 flipped{ r }; flipped -= l; l = flipped; } );
        same( []( Bitmap32 & l, Bitmap32 const & r ) { Bitmap32 joined{ r }; joined |= l; l = joined; } );
    }
    auto optimized{ loaded };
    optimized.optimize();
    EXPECT_TRUE( optimized == native ) << what;
    EXPECT_EQ( optimized.validate(), nullptr ) << what;
}

TEST( FrsrRoaringPortable, RunsThatTouchAreKeptAsTheyAreAtAnyPosition ) {
    for ( auto const count : run_list_lengths ) {
        auto const valid{ separate_runs( count ) };
        // Each run in turn is stretched back to start on the value after the end of the one before it, so the two touch.
        for ( std::size_t at{ 1 }; at < count; ++at ) {
            auto runs{ valid };
            auto const end_before{ std::uint32_t{ runs[ at - 1 ].begin } + runs[ at - 1 ].length_less_one };
            auto const old_end{ std::uint32_t{ runs[ at ].begin } + runs[ at ].length_less_one };
            runs[ at ].begin = static_cast<std::uint16_t>( end_before + 1U );
            runs[ at ].length_less_one = static_cast<std::uint16_t>( old_end - runs[ at ].begin );
            auto const loaded{ Bitmap32::portable_deserialize( one_run_chunk( runs ) ) };
            ASSERT_TRUE( loaded.has_value() ) << "run " << at << " of " << count;
            EXPECT_EQ( loaded->statistics().run_containers, 1U );
            EXPECT_EQ( loaded->validate(), nullptr );
            EXPECT_EQ( frsr_values<Reference32>( *loaded ), values_of_runs( runs ) ) << "run " << at << " of " << count;
            // The runs are kept apart, as the reference keeps them: written out again they take as many bytes as they came in.
            auto const bytes{ one_run_chunk( runs ) };
            EXPECT_EQ( loaded->portable_size_in_bytes(), bytes.size() );
            auto const reference{ Reference32::deserialize( bytes ) };
            ASSERT_TRUE( reference ) << "run " << at << " of " << count;
            EXPECT_EQ( Reference32::values( reference ), frsr_values<Reference32>( *loaded ) );
            if ( at == 1 || at == count / 2 || at + 1 == count ) {
                expect_touching_runs_behave( *loaded, values_of_runs( runs ), "run " + std::to_string( at ) + " of " + std::to_string( count ) );
            }
        }
    }
}

TEST( FrsrRoaringPortable, ARunListOfTouchingRunsStaysAsGiven ) {
    for ( auto const count : run_list_lengths ) {
        std::vector<wire_run> runs;
        for ( std::size_t i{ 0 }; i < count; ++i ) {
            runs.push_back( { static_cast<std::uint16_t>( 10 + 4 * i ), 3 } );
        }
        auto const loaded{ Bitmap32::portable_deserialize( one_run_chunk( runs ) ) };
        ASSERT_TRUE( loaded.has_value() ) << count;
        EXPECT_EQ( frsr_values<Reference32>( *loaded ), values_of_runs( runs ) ) << count;
        EXPECT_EQ( loaded->size(), 4 * count ) << count;
        EXPECT_EQ( loaded->statistics().run_containers, 1U ) << count;
        EXPECT_EQ( loaded->portable_size_in_bytes(), one_run_chunk( runs ).size() ) << count;
        expect_touching_runs_behave( *loaded, values_of_runs( runs ), "touching runs, " + std::to_string( count ) );
    }
}

// A damaged buffer is mostly refused. What loads is read and written out under a sanitiser (see exercise_unvalidated),
// and a bitmap that validate() accepts is an ordinary one.
template <typename Ref>
void fuzz( std::vector<Fixture> const & fixtures, std::size_t const rounds ) {
    std::mt19937_64 rng{ 77U };
    std::size_t accepted{ 0 }, refused{ 0 }, valid{ 0 };
    for ( auto const & fixture : fixtures ) {
        if ( fixture.values.empty() || fixture.values.size() > 70000 ) continue;
        auto const original{ frsr_bytes<Ref>( build_frsr<Ref>( fixture.values, true ) ) };
        for ( std::size_t round{ 0 }; round < rounds; ++round ) {
            auto bytes{ original };
            auto const mutations{ 1 + rng() % 4 };
            for ( std::size_t m{ 0 }; m < mutations; ++m ) {
                switch ( rng() % 4 ) {
                    case 0: bytes[ rng() % bytes.size() ] = static_cast<std::byte>( rng() ); break;
                    case 1: bytes[ rng() % bytes.size() ] ^= static_cast<std::byte>( 1U << ( rng() % 8 ) ); break;
                    case 2: {   // overwrite a field-sized window, biased toward the header
                        auto const at{ rng() % std::min<std::size_t>( bytes.size(), 64 ) };
                        auto const value{ static_cast<std::uint32_t>( rng() ) };
                        std::memcpy( bytes.data() + at, &value, std::min<std::size_t>( 4, bytes.size() - at ) );
                        break;
                    }
                    default: bytes.resize( rng() % ( bytes.size() + 1 ) ); if ( bytes.empty() ) bytes.push_back( std::byte{} ); break;
                }
            }
            auto const result{ Ref::bitmap::portable_deserialize( bytes ) };
            if ( !result ) {
                ++refused;
                continue;
            }
            ++accepted;
            // Validated first: the values of what the load took on trust are only walked once validate() has passed (a
            // bitset that declares the wrong count must not be, and validate() names only the first problem it finds).
            if ( result->validate() != nullptr ) {
                exercise_unvalidated( *result, false );
                continue;
            }
            exercise_unvalidated( *result );
            ++valid;
            auto const values{ frsr_values<Ref>( *result ) };
            EXPECT_EQ( values.size(), result->size() );
            EXPECT_TRUE( std::ranges::adjacent_find( values, std::greater_equal<>{} ) == values.end() );
            auto const again{ Ref::bitmap::portable_deserialize( frsr_bytes<Ref>( *result ) ) };
            ASSERT_TRUE( again.has_value() );
            EXPECT_TRUE( *again == *result );
        }
    }
    EXPECT_GT( refused + accepted, std::size_t{ 0 } );
    EXPECT_GT( valid, std::size_t{ 0 } );
}

TEST( FrsrRoaringPortable, MutatedInputNeverMisbehaves32 ) { fuzz<Reference32>( make_all_fixtures_32(), 60 ); }
TEST( FrsrRoaringPortable, MutatedInputNeverMisbehaves64 ) { fuzz<Reference64>( make_all_fixtures_64(), 12 ); }

} // namespace
