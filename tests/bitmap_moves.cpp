// A bitmap that has been moved from is an empty bitmap: it says so, it can be filled again, and a bulk_context that was
// filled on it before the move is stale. Checked for every key width and copy-on-write policy.

#include "bitmap_definitions.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace frsr::roaring;

template <typename Key, typename Cow>
using bitmap_of = bitmap<Key, default_container_set<Key>, Cow>;

template <typename Bitmap>
class BitmapMoves : public ::testing::Test {};

using moved_bitmaps = ::testing::Types<
    bitmap_of<std::uint16_t, detail::cow_value_semantics>,
    bitmap_of<std::uint16_t, detail::cow_atomic_refcount>,
    bitmap_of<std::uint16_t, detail::cow_unsynchronized_refcount>,
    bitmap_of<std::uint32_t, detail::cow_value_semantics>,
    bitmap_of<std::uint32_t, detail::cow_atomic_refcount>,
    bitmap_of<std::uint32_t, detail::cow_unsynchronized_refcount>,
    bitmap_of<std::uint64_t, detail::cow_value_semantics>,
    bitmap_of<std::uint64_t, detail::cow_atomic_refcount>,
    bitmap_of<std::uint64_t, detail::cow_unsynchronized_refcount>
>;
TYPED_TEST_SUITE( BitmapMoves, moved_bitmaps );

template <typename Bitmap>
[[nodiscard]] Bitmap filled() {
    Bitmap result;
    for ( std::uint32_t i{ 0 }; i < 200; ++i ) {
        std::ignore = result.add( static_cast<typename Bitmap::key_type>( i * 300 ) );
    }
    return result;
}

template <typename Bitmap>
[[nodiscard]] std::vector<std::uint64_t> values_of( Bitmap const & bitmap ) {
    std::vector<std::uint64_t> values;
    for ( auto const value : bitmap ) { values.push_back( value ); }
    return values;
}

template <typename Bitmap>
void expect_empty_and_usable( Bitmap & bitmap ) {
    EXPECT_TRUE( bitmap.empty() );
    EXPECT_EQ( bitmap.size(), 0U );
    EXPECT_EQ( bitmap.container_count(), 0U );
    EXPECT_STREQ( bitmap.validate(), nullptr );
    EXPECT_TRUE( bitmap.begin() == bitmap.end() );
    EXPECT_FALSE( bitmap.contains( 300 ) );
    EXPECT_TRUE( bitmap.add( 7 ) );
    EXPECT_TRUE( bitmap.add( 5 ) );
    EXPECT_EQ( bitmap.size(), 2U );
    EXPECT_EQ( values_of( bitmap ), ( std::vector<std::uint64_t>{ 5, 7 } ) );
    EXPECT_STREQ( bitmap.validate(), nullptr );
}

TYPED_TEST( BitmapMoves, MoveConstructionLeavesAnEmptyBitmap ) {
    auto source{ filled<TypeParam>() };
    auto const expected{ values_of( source ) };
    TypeParam const target{ std::move( source ) };
    EXPECT_EQ( values_of( target ), expected );
    EXPECT_STREQ( target.validate(), nullptr );
    expect_empty_and_usable( source );
}

TYPED_TEST( BitmapMoves, MoveAssignmentLeavesAnEmptyBitmap ) {
    auto source{ filled<TypeParam>() };
    auto const expected{ values_of( source ) };
    TypeParam target;
    std::ignore = target.add( 1 );
    target = std::move( source );
    EXPECT_EQ( values_of( target ), expected );
    EXPECT_STREQ( target.validate(), nullptr );
    expect_empty_and_usable( source );
}

TYPED_TEST( BitmapMoves, MovingABitmapIntoItselfKeepsIt ) {
    auto bitmap{ filled<TypeParam>() };
    auto const expected{ values_of( bitmap ) };
    auto & alias{ bitmap };
    bitmap = std::move( alias );
    EXPECT_EQ( values_of( bitmap ), expected );
    EXPECT_EQ( bitmap.size(), expected.size() );
    EXPECT_STREQ( bitmap.validate(), nullptr );
}

// The context points at a slot of the table that has left the bitmap, and the bitmap that took it is gone.
TYPED_TEST( BitmapMoves, AContextFilledBeforeAMoveIsStale ) {
    using bitmap = TypeParam;
    for ( bool const assign : { false, true } ) {
        auto source{ filled<bitmap>() };
        typename bitmap::bulk_context reading;
        typename bitmap::bulk_context writing;
        ASSERT_TRUE( source.contains_bulk( reading, 300 ) );
        ASSERT_TRUE( source.add_bulk( writing, 301 ) );
        if ( assign ) {
            auto target{ std::make_unique<bitmap>() };
            *target = std::move( source );
        } else {
            auto const target{ std::make_unique<bitmap>( std::move( source ) ) };
        }
        EXPECT_FALSE( source.contains_bulk( reading, 300 ) );
        EXPECT_TRUE( source.add_bulk( writing, 302 ) );
        EXPECT_EQ( values_of( source ), ( std::vector<std::uint64_t>{ 302 } ) );
        EXPECT_EQ( source.size(), 1U );
        EXPECT_STREQ( source.validate(), nullptr );
    }
}

} // namespace
