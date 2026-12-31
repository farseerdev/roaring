// A program that includes only <frsr/roaring/bitmap.hpp>, never the member definitions: every call below must
// resolve to the library's compiled instantiations.
// The results are checked against a std::set oracle.

#include <frsr/roaring/bitmap.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <deque>
#include <cstdint>
#include <iterator>
#include <list>
#include <memory>
#include <limits>
#include <random>
#include <set>
#include <span>
#include <utility>
#include <vector>

namespace {

using frsr::roaring::key_range;
using frsr::roaring::sorted_keys;

template <typename Bitmap>
std::vector<typename Bitmap::key_type> keys_of( Bitmap const & bitmap ) {
    std::vector<typename Bitmap::key_type> keys;
    for ( auto const key : bitmap ) { keys.push_back( key ); }
    return keys;
}

template <typename Key>
std::vector<Key> random_keys( std::mt19937_64 & rng, std::size_t const count, Key const bound ) {
    std::vector<Key> keys( count );
    for ( auto & key : keys ) { key = static_cast<Key>( rng() % bound ); }
    return keys;
}

template <typename Bitmap>
void exercise() {
    using key_type = typename Bitmap::key_type;
    constexpr key_type bound{ static_cast<key_type>( std::min<std::uint64_t>( std::numeric_limits<key_type>::max(), 1'000'000 ) ) };
    std::mt19937_64 rng{ 5 };

    auto const lhs_keys{ random_keys<key_type>( rng, 20'000, bound ) };
    auto const rhs_keys{ random_keys<key_type>( rng, 30'000, bound ) };
    std::set<key_type> const lhs_set{ lhs_keys.begin(), lhs_keys.end() };
    std::set<key_type> const rhs_set{ rhs_keys.begin(), rhs_keys.end() };

    Bitmap const lhs{ lhs_keys };
    Bitmap const rhs{ rhs_keys };
    auto const as_vector{ []( auto const & set ) { return std::vector<key_type>( set.begin(), set.end() ); } };
    EXPECT_EQ( keys_of( lhs ), as_vector( lhs_set ) );
    EXPECT_EQ( lhs.size(), lhs_set.size() );

    std::vector<key_type> read;
    lhs.for_each_range( [ & ]( key_type const first, key_type const last ) {
        for ( auto key{ first }; ; ++key ) { read.push_back( key ); if ( key == last ) { break; } }
    } );
    EXPECT_EQ( read, as_vector( lhs_set ) );
    auto const check{ [ & ]( Bitmap const & result, auto const & oracle ) { EXPECT_EQ( keys_of( result ), as_vector( oracle ) ); } };
    std::set<key_type> oracle;
    std::ranges::set_union( lhs_set, rhs_set, std::inserter( oracle, oracle.end() ) );
    check( lhs | rhs, oracle );
    oracle.clear(); std::ranges::set_intersection( lhs_set, rhs_set, std::inserter( oracle, oracle.end() ) );
    check( lhs & rhs, oracle );
    EXPECT_EQ( lhs.and_cardinality( rhs ), oracle.size() );
    EXPECT_EQ( lhs.intersects( rhs ), !oracle.empty() );
    oracle.clear(); std::ranges::set_difference( lhs_set, rhs_set, std::inserter( oracle, oracle.end() ) );
    check( lhs - rhs, oracle );
    oracle.clear(); std::ranges::set_symmetric_difference( lhs_set, rhs_set, std::inserter( oracle, oracle.end() ) );
    check( lhs ^ rhs, oracle );
    EXPECT_EQ( lhs.xor_cardinality( rhs ), oracle.size() );

    Bitmap mutated{ lhs };
    mutated |= rhs; mutated &= lhs; mutated -= rhs; mutated ^= rhs;
    mutated.add_many( rhs_keys ); mutated.remove_many( lhs_keys );
    oracle = rhs_set; for ( auto const key : lhs_keys ) { oracle.erase( key ); }
    check( mutated, oracle );
    mutated.optimize();
    check( mutated, oracle );

    // operands that are not bitmaps
    Bitmap interval{ lhs };
    interval.and_with( key_range::closed( 1000, 5000 ) );
    oracle.clear(); for ( auto const key : lhs_set ) { if ( key >= 1000 && key <= 5000 ) { oracle.insert( key ); } }
    check( interval, oracle );
    EXPECT_EQ( lhs.cardinality_in_range( 1000, 5001 ), oracle.size() );
    EXPECT_TRUE( interval.is_subset_of( lhs ) );
    EXPECT_TRUE( lhs.is_superset_of( interval ) );

    Bitmap with_keys{ lhs };
    with_keys.or_with( std::span<key_type const>{ rhs_keys } );
    oracle = lhs_set; oracle.insert( rhs_keys.begin(), rhs_keys.end() );
    check( with_keys, oracle );
    EXPECT_EQ( lhs.and_cardinality( rhs_keys ), (lhs & rhs).size() );
    EXPECT_TRUE( with_keys.is_superset_of( rhs_keys ) );

    auto sorted{ rhs_keys }; std::ranges::sort( sorted );
    Bitmap without_sorted{ lhs };
    without_sorted.andnot_with( sorted_keys{ sorted } );
    oracle.clear(); std::ranges::set_difference( lhs_set, rhs_set, std::inserter( oracle, oracle.end() ) );
    check( without_sorted, oracle );

    std::array<std::uint64_t, 4> words{ 0xF0F0F0F0F0F0F0F0ULL, 0x1, ~0ULL, 0x8000000000000000ULL };
    Bitmap with_words;
    with_words.or_with( frsr::roaring::bit_words( std::span<std::uint64_t const>{ words }, 10 ) );
    std::vector<key_type> expected_words;
    for ( std::size_t bit{ 0 }; bit < 256; ++bit ) { if ( ( words[ bit / 64 ] >> ( bit % 64 ) ) & 1U ) { expected_words.push_back( static_cast<key_type>( 10 + bit ) ); } }
    EXPECT_EQ( keys_of( with_words ), expected_words );
    EXPECT_TRUE( with_words.equals( expected_words ) );

    // serialization
    if constexpr ( std::numeric_limits<key_type>::digits >= 32 ) {
        std::vector<std::byte> buffer( lhs.portable_size_in_bytes() );
        EXPECT_EQ( lhs.portable_serialize( buffer ), buffer.size() );
        auto const back{ Bitmap::portable_deserialize( buffer ) };
        ASSERT_TRUE( back.has_value() );
        EXPECT_EQ( keys_of( *back ), keys_of( lhs ) );
    }

    // views as operands: the same compiled instantiations serve them, nothing of the engine is built here
    {
        using frsr::roaring::view_of;
        Bitmap with_view{ lhs };
        with_view |= view_of( rhs );
        oracle = lhs_set; oracle.insert( rhs_keys.begin(), rhs_keys.end() );
        check( with_view, oracle );
        with_view &= view_of( lhs );
        check( with_view, lhs_set );
        with_view -= view_of( rhs );
        oracle.clear(); std::ranges::set_difference( lhs_set, rhs_set, std::inserter( oracle, oracle.end() ) );
        check( with_view, oracle );
        with_view ^= view_of( rhs );   // (lhs minus rhs) xor rhs is lhs | rhs
        oracle.clear(); std::ranges::set_union( lhs_set, rhs_set, std::inserter( oracle, oracle.end() ) );
        check( with_view, oracle );
        oracle.clear(); std::ranges::set_intersection( lhs_set, rhs_set, std::inserter( oracle, oracle.end() ) );
        EXPECT_EQ( lhs.and_cardinality( view_of( rhs ) ), oracle.size() );
        EXPECT_EQ( lhs.intersects( view_of( rhs ) ), !oracle.empty() );
        EXPECT_FALSE( lhs.equals( view_of( rhs ) ) );
        EXPECT_TRUE( lhs.is_subset_of( view_of( lhs ) ) );
        EXPECT_TRUE( lhs.is_superset_of( view_of( lhs ) ) );
        EXPECT_EQ( lhs.xor_cardinality( view_of( rhs ) ), lhs.xor_cardinality( rhs ) );
        check( lhs & view_of( rhs ), oracle );
        check( view_of( lhs ) & view_of( rhs ), oracle );
        std::array<frsr::roaring::typed_view<Bitmap>, 2> const views{ view_of( lhs ), view_of( rhs ) };
        check( Bitmap::and_many( views ), oracle );
        EXPECT_EQ( Bitmap::and_many_cardinality( views ), oracle.size() );
        EXPECT_EQ( Bitmap::and_many_intersects( views ), !oracle.empty() );
        Bitmap into;
        lhs.intersect_into( view_of( rhs ), into );
        check( into, oracle );
    }

    std::array<Bitmap const *, 3> const many{ &lhs, &rhs, &mutated };
    EXPECT_EQ( Bitmap::and_many_cardinality( many ), ( lhs & rhs & mutated ).size() );
    EXPECT_EQ( Bitmap::xor_many( many ).size(), ( lhs ^ rhs ^ mutated ).size() );

    std::span<Bitmap const * const> const last_two{ many.data() + 1, 2 };
    Bitmap left{ lhs };
    left.andnot_many_in_place( last_two );
    EXPECT_EQ( left.size(), ( lhs - ( rhs | mutated ) ).size() );
    left = lhs;
    left.and_any_in_place( last_two );
    EXPECT_EQ( left.size(), ( lhs & ( rhs | mutated ) ).size() );
}

// The set of touched chunks and the run-shaped pass over it, through the compiled instantiations only.
template <typename Bitmap>
void exercise_touched_chunks( bool const lazy_runs ) {
    using key_type = typename Bitmap::key_type;
    constexpr std::size_t chunks{ sizeof( key_type ) > 2 ? 4 : 1 };   // a 16-bit key has one chunk
    std::vector<key_type> values;
    for ( std::size_t chunk{ 0 }; chunk < chunks; ++chunk ) {
        for ( std::uint32_t low{ 0 }; low < 600; ++low ) {
            values.push_back( static_cast<key_type>( ( static_cast<std::uint64_t>( chunk ) << ( sizeof( key_type ) > 2 ? 16 : 0 ) ) + low ) );
        }
    }
    Bitmap bitmap{ values };

    typename Bitmap::touched_chunks none;
    EXPECT_TRUE( none.empty() );
    auto const before{ bitmap.statistics().run_containers };
    std::as_const( bitmap ).optimize_run_shaped( 64, none );
    EXPECT_EQ( bitmap.statistics().run_containers, before );

    typename Bitmap::touched_chunks by_values;
    by_values.add_values( values );
    typename Bitmap::touched_chunks by_range;
    by_range.add_range( values.front(), values.back() );
    typename Bitmap::touched_chunks by_bitmap;
    by_bitmap.add_chunks_of( bitmap );
    EXPECT_FALSE( by_values.empty() );
    EXPECT_TRUE( by_values == by_range );
    EXPECT_TRUE( by_values == by_bitmap );
    EXPECT_FALSE( by_values == none );

    std::as_const( bitmap ).optimize_run_shaped( 64, by_values );
    EXPECT_EQ( keys_of( bitmap ), values );
    if ( lazy_runs ) {
        EXPECT_EQ( bitmap.statistics().run_containers, chunks );
    }
}

TEST( CompiledConsumer, TouchedChunks ) {
    using namespace frsr::roaring;
    using lazy_cow = cow_atomic_refcount;
    exercise_touched_chunks<bitmap<std::uint32_t>>( false );
    exercise_touched_chunks<bitmap<std::uint64_t>>( false );
    exercise_touched_chunks<bitmap<std::uint16_t>>( false );
    exercise_touched_chunks<bitmap<std::uint32_t, default_container_set<std::uint32_t>, lazy_cow, run_selection_lazy>>( true );
    exercise_touched_chunks<bitmap<std::uint64_t, default_container_set<std::uint64_t>, lazy_cow, run_selection_lazy>>( true );
}

TEST( CompiledConsumer, DefaultBitmap32 ) { exercise<frsr::roaring::bitmap<std::uint32_t>>(); }
TEST( CompiledConsumer, DefaultBitmap64 ) { exercise<frsr::roaring::bitmap<std::uint64_t>>(); }
TEST( CompiledConsumer, DefaultBitmap16 ) { exercise<frsr::roaring::bitmap<std::uint16_t>>(); }
TEST( CompiledConsumer, AtomicLazyBitmap32 ) {
    exercise<frsr::roaring::bitmap<std::uint32_t, frsr::roaring::default_container_set<std::uint32_t>,
                                   frsr::roaring::cow_atomic_refcount, frsr::roaring::run_selection_lazy>>();
}
TEST( CompiledConsumer, UnsynchronizedBitmap32 ) {
    exercise<frsr::roaring::bitmap<std::uint32_t, frsr::roaring::default_container_set<std::uint32_t>,
                                   frsr::roaring::cow_unsynchronized_refcount>>();
}

// Operands the library holds no compiled form for are applied by the interop engine, whose walks are templates that
// bitmap.hpp makes available; everything they call below the operand is in the library.
template <typename Operand>
void check_foreign_operand( std::set<std::uint32_t> const & members, Operand const & operand, char const * const tag ) {
    using Bitmap = frsr::roaring::bitmap<std::uint32_t>;
    std::mt19937_64 rng{ 17 };
    std::set<std::uint32_t> const own_set{ [ & ] {
        auto const keys{ random_keys<std::uint32_t>( rng, 12'000, 400'000U ) };
        return std::set<std::uint32_t>{ keys.begin(), keys.end() };
    }() };
    auto const keys_of_set{ []( auto const & set ) { return std::vector<std::uint32_t>( set.begin(), set.end() ); } };
    Bitmap const base{ keys_of_set( own_set ) };

    std::set<std::uint32_t> oracle;
    auto const reset{ [ & ] { oracle.clear(); } };

    { Bitmap b{ base }; b.or_with( operand );  reset(); std::ranges::set_union( own_set, members, std::inserter( oracle, oracle.end() ) );
      EXPECT_EQ( keys_of( b ), keys_of_set( oracle ) ) << tag << " or"; }
    { Bitmap b{ base }; b.and_with( operand ); reset(); std::ranges::set_intersection( own_set, members, std::inserter( oracle, oracle.end() ) );
      EXPECT_EQ( keys_of( b ), keys_of_set( oracle ) ) << tag << " and"; }
    { Bitmap b{ base }; b.andnot_with( operand ); reset(); std::ranges::set_difference( own_set, members, std::inserter( oracle, oracle.end() ) );
      EXPECT_EQ( keys_of( b ), keys_of_set( oracle ) ) << tag << " andnot"; }
    { Bitmap b{ base }; b.xor_with( operand ); reset(); std::ranges::set_symmetric_difference( own_set, members, std::inserter( oracle, oracle.end() ) );
      EXPECT_EQ( keys_of( b ), keys_of_set( oracle ) ) << tag << " xor"; }

    std::vector<std::uint32_t> common;
    std::ranges::set_intersection( own_set, members, std::back_inserter( common ) );
    EXPECT_EQ( base.and_cardinality( operand ), common.size() ) << tag;
    EXPECT_EQ( base.intersects( operand ), !common.empty() ) << tag;
    EXPECT_FALSE( base.equals( operand ) ) << tag;
    Bitmap const same{ keys_of_set( members ) };
    EXPECT_TRUE( same.equals( operand ) ) << tag;
    EXPECT_TRUE( same.is_subset_of( operand ) ) << tag;
    EXPECT_TRUE( same.is_superset_of( operand ) ) << tag;
    EXPECT_EQ( base.is_superset_of( operand ), std::ranges::includes( own_set, members ) ) << tag;
}

TEST( CompiledConsumer, BitsetOperand ) {
    std::mt19937_64 rng{ 3 };
    auto bits{ std::make_unique<std::bitset<300'000>>() };
    std::set<std::uint32_t> members;
    for ( auto const key : random_keys<std::uint32_t>( rng, 9'000, 300'000U ) ) { bits->set( key ); members.insert( key ); }
    check_foreign_operand( members, *bits, "std::bitset" );
    std::bitset<64> small{ 0xA5A5'0000'FF00'1234ULL };
    std::set<std::uint32_t> small_members;
    for ( std::uint32_t i{ 0 }; i < 64; ++i ) { if ( small.test( i ) ) { small_members.insert( i ); } }
    check_foreign_operand( small_members, small, "small std::bitset" );
}

TEST( CompiledConsumer, ForeignRangeOperand ) {
    std::mt19937_64 rng{ 4 };
    auto const keys{ random_keys<std::uint32_t>( rng, 15'000, 500'000U ) };
    std::set<std::uint32_t> const members{ keys.begin(), keys.end() };
    // a range that is not contiguous, unsorted and with repeats
    std::list<std::uint32_t> const listed{ keys.begin(), keys.end() };
    check_foreign_operand( members, listed, "std::list" );
    // sorted, in another integer type
    std::deque<std::uint64_t> const wide{ members.begin(), members.end() };
    check_foreign_operand( members, wide, "std::deque<uint64_t>" );
    // few keys: probed one by one
    std::set<std::uint32_t> const few{ keys.begin(), keys.begin() + 40 };
    std::list<std::uint32_t> const few_listed{ keys.begin(), keys.begin() + 40 };
    check_foreign_operand( few, few_listed, "short std::list" );
}

} // namespace
