// An in-place difference (`-=`) walks the chunks of the left bitmap against those of the right one: a chunk the right
// side does not hold stays where it is, a chunk that is subtracted away leaves the table, and once the right side
// has no chunk left the rest of the left table is kept as it stands. The count of the bitmap stays exact through
// all of them, for the narrow chunk keys of a flat table and the wide ones of a tree. The difference written to a new
// bitmap (`-`) has the same values and changes neither operand.

#include "bitmap_definitions.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <set>
#include <tuple>
#include <vector>

namespace {

using namespace frsr::roaring;

using narrow_bitmap = bitmap<std::uint32_t>;
using wide_bitmap   = bitmap<std::uint64_t>;
using atomic_narrow = bitmap<std::uint32_t, default_container_set<std::uint32_t>, cow_atomic_refcount>;
using atomic_wide   = bitmap<std::uint64_t, default_container_set<std::uint64_t>, cow_atomic_refcount>;

constexpr std::uint64_t chunk_size{ 65'536 };

template <typename Bitmap>
class DifferenceWalk : public ::testing::Test {
protected:
    using values_type = std::set<std::uint64_t>;

    // The chunks `keys`, each holding `per_chunk` values spread over the chunk.
    [[nodiscard]] static values_type values_of( std::vector<std::uint64_t> const & keys, std::uint64_t const per_chunk, std::uint64_t const step ) {
        values_type result;
        for ( auto const key : keys ) {
            for ( std::uint64_t index{ 0 }; index < per_chunk; ++index ) {
                result.insert( key * chunk_size + ( index * step ) % chunk_size );
            }
        }
        return result;
    }

    [[nodiscard]] static Bitmap bitmap_of( values_type const & values ) {
        Bitmap result;
        for ( auto const value : values ) {
            std::ignore = result.add( static_cast<typename Bitmap::key_type>( value ) );
        }
        return result;
    }

    static void expect_difference( values_type const & left, values_type const & right, char const * const what ) {
        values_type expected;
        std::ranges::set_difference( left, right, std::inserter( expected, expected.end() ) );
        auto result{ bitmap_of( left ) };
        auto const operand{ bitmap_of( right ) };
        result -= operand;
        EXPECT_EQ( result.validate(), nullptr ) << what;
        EXPECT_EQ( result.size(), expected.size() ) << what;
        EXPECT_EQ( result.to_vector().size(), expected.size() ) << what;
        auto const actual{ result.to_vector() };
        EXPECT_TRUE( std::ranges::equal( actual, expected ) ) << what;
        EXPECT_EQ( result.container_count(), bitmap_of( expected ).container_count() ) << what;

        auto const source{ bitmap_of( left ) };
        auto const difference{ source - operand };
        EXPECT_EQ( difference.validate(), nullptr ) << what;
        EXPECT_EQ( difference.size(), expected.size() ) << what;
        EXPECT_TRUE( std::ranges::equal( difference.to_vector(), expected ) ) << what;
        EXPECT_EQ( difference.container_count(), result.container_count() ) << what;
        EXPECT_TRUE( std::ranges::equal( source .to_vector(), left  ) ) << what;
        EXPECT_TRUE( std::ranges::equal( operand.to_vector(), right ) ) << what;
    }
};

using walk_types = ::testing::Types<narrow_bitmap, wide_bitmap, atomic_narrow, atomic_wide>;
TYPED_TEST_SUITE( DifferenceWalk, walk_types );

TYPED_TEST( DifferenceWalk, ChunksTheRightSideDoesNotHoldStayAndTheRestIsKeptAfterItsLastChunk ) {
    using test = DifferenceWalk<TypeParam>;
    std::vector<std::uint64_t> keys;
    for ( std::uint64_t key{ 0 }; key < 40; ++key ) {
        keys.push_back( key );
    }
    auto const left{ test::values_of( keys, 40, 977 ) };
    // Chunks in the middle: the chunks before and after them are untouched.
    test::expect_difference( left, test::values_of( { 10, 11, 12 }, 20, 977 ), "a few chunks in the middle, partly" );
    // The last chunk of the right side is the first chunk of the left one, and the last one.
    test::expect_difference( left, test::values_of( { 0 }, 40, 977 ), "the first chunk, all of it" );
    test::expect_difference( left, test::values_of( { 39 }, 40, 977 ), "the last chunk, all of it" );
    // Chunks that are subtracted away shift what follows them down.
    test::expect_difference( left, test::values_of( { 3, 4, 5, 6 }, 40, 977 ), "four chunks, all of them" );
    test::expect_difference( left, test::values_of( { 3, 5, 7, 20 }, 40, 977 ), "four chunks apart, all of them" );
    // Chunks the left side does not hold.
    test::expect_difference( left, test::values_of( { 40, 41, 100 }, 40, 977 ), "chunks beyond the left side" );
    test::expect_difference( left, test::values_of( { 2, 41 }, 40, 977 ), "a chunk of the left side and one beyond it" );
    // Nothing in common, and everything.
    test::expect_difference( left, {}, "an empty right side" );
    test::expect_difference( left, left, "the left side itself" );
    test::expect_difference( test::values_of( { 5 }, 40, 977 ), test::values_of( { 4, 5, 6 }, 40, 977 ), "a single chunk" );
}

// Long stretches of chunks the right side does not hold, in a table of several hundred: before its first chunk,
// between its chunks and after the last, with chunks subtracted away before them and without.
TYPED_TEST( DifferenceWalk, LongStretchesOfUntouchedChunksAreKept ) {
    using test = DifferenceWalk<TypeParam>;
    std::vector<std::uint64_t> keys;
    for ( std::uint64_t key{ 0 }; key < 600; ++key ) {
        keys.push_back( key * 3 );
    }
    auto const left{ test::values_of( keys, 6, 9973 ) };
    test::expect_difference( left, test::values_of( { 900 }, 3, 9973 ), "one chunk in the middle, partly" );
    test::expect_difference( left, test::values_of( { 900 }, 6, 9973 ), "one chunk in the middle, all of it" );
    test::expect_difference( left, test::values_of( { 3, 750, 1797 }, 6, 9973 ), "three chunks far apart, all of them" );
    test::expect_difference( left, test::values_of( { 0, 1, 2, 899, 901, 1500 }, 6, 9973 ), "chunks the left side lacks between those it holds" );
    auto partly{ test::values_of( { 6, 1200 }, 2, 9973 ) };
    partly.merge( test::values_of( { 300, 1794 }, 6, 9973 ) );
    test::expect_difference( left, partly, "chunks subtracted partly and wholly in turn" );
}

// Arrays of many sizes, each chunk emptied followed by one that keeps values, larger or smaller than it, with an array and
// a bitset on the right side in turn: what an emptied chunk was written into is used again for the chunk after it.
TYPED_TEST( DifferenceWalk, ArraysThatKeepValuesFollowArraysThatAreEmptied ) {
    using test = DifferenceWalk<TypeParam>;
    typename test::values_type left, right;
    std::uint64_t const sizes[]{ 1, 40, 3, 4000, 7, 8, 300, 2, 2500, 5, 64, 1000 };
    std::uint64_t key{ 0 };
    for ( auto const size : sizes ) {
        for ( auto const next_size : sizes ) {
            auto const emptied{ test::values_of( { key }, size, 13 ) };
            left .insert( emptied.begin(), emptied.end() );
            right.insert( emptied.begin(), emptied.end() );
            if ( key % 4 == 0 ) {
                right.merge( test::values_of( { key }, 5000, 13 ) );
            }
            left .merge( test::values_of( { key + 1 }, next_size, 13 ) );
            right.merge( test::values_of( { key + 1 }, key % 8 == 2 ? 5000 : 4, 26 ) );
            key += 2;
        }
    }
    test::expect_difference( left, right, "emptied chunks and chunks that keep values in turn" );
}

TYPED_TEST( DifferenceWalk, TheCountStaysExactAcrossChunksOfEveryKind ) {
    using test = DifferenceWalk<TypeParam>;
    // Arrays (a few values), a bitset chunk (dense) and a run chunk (consecutive values).
    typename test::values_type left;
    for ( std::uint64_t key{ 0 }; key < 12; ++key ) {
        left.merge( test::values_of( { key }, 30, 641 ) );
    }
    for ( std::uint64_t value{ 0 }; value < 12'000; ++value ) {
        left.insert( 12 * chunk_size + value );
    }
    for ( std::uint64_t value{ 0 }; value < 30'000; value += 2 ) {
        left.insert( 13 * chunk_size + value );
    }
    for ( std::uint64_t key{ 14 }; key < 20; ++key ) {
        left.merge( test::values_of( { key }, 30, 641 ) );
    }
    typename test::values_type right;
    right.merge( test::values_of( { 2, 3 }, 30, 641 ) );
    for ( std::uint64_t value{ 0 }; value < 12'000; value += 3 ) {
        right.insert( 12 * chunk_size + value );
    }
    for ( std::uint64_t value{ 0 }; value < 30'000; value += 2 ) {
        right.insert( 13 * chunk_size + value );
    }
    right.merge( test::values_of( { 15 }, 15, 641 ) );
    test::expect_difference( left, right, "chunks of every kind, some emptied" );
}

} // namespace
