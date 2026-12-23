// Two runs of a container never touch: validate() refuses a run that begins right after the one before it, so no
// operation may leave one. Random calls on bitmaps whose runs lie close to each other, with a validate() after each.

#include "bitmap_definitions.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <tuple>
#include <vector>

namespace {

using namespace frsr::roaring;

template <typename Bitmap>
class RunsStayCoalesced : public ::testing::Test {
protected:
    using key_type = typename Bitmap::key_type;

    // The keys are those of the first three chunks (or of the one there is).
    static constexpr std::uint64_t last_key{ std::min<std::uint64_t>( std::numeric_limits<key_type>::max(), 3 * 65'536 - 1 ) };

    std::mt19937_64 rng{ 20261223 };

    // Half of the keys are among the first few of a chunk or around its end, where the edges of runs meet often.
    [[nodiscard]] key_type key() {
        if ( rng() % 2 == 0 ) { return static_cast<key_type>( rng() % ( last_key + 1 ) ); }
        auto const chunk{ ( rng() % 3 ) * 65'536 };
        auto const near { rng() % 200 };
        return static_cast<key_type>( std::min( last_key, rng() % 4 == 0 ? chunk + 65'436 + near : chunk + near ) );
    }

    [[nodiscard]] key_type range_end( key_type const first ) {
        std::uint64_t const lengths[]{ 1, 4, 40, 3'000, 70'000 };
        return static_cast<key_type>( std::min( last_key, first + rng() % lengths[ rng() % std::size( lengths ) ] ) );
    }

    [[nodiscard]] std::vector<key_type> sorted_keys() {
        std::vector<key_type> keys;
        auto const pieces{ 1 + rng() % 30 };
        for ( std::size_t i{ 0 }; i < pieces; ++i ) {
            auto const first{ key() };
            auto const last { std::min<std::uint64_t>( last_key, first + rng() % 12 ) };
            for ( std::uint64_t value{ first }; value <= last; ++value ) { keys.push_back( static_cast<key_type>( value ) ); }
        }
        std::ranges::sort( keys );
        keys.erase( std::ranges::unique( keys ).begin(), keys.end() );
        return keys;
    }

    [[nodiscard]] Bitmap operand() {
        Bitmap result;
        for ( auto pieces{ rng() % 40 }; pieces != 0; --pieces ) {
            auto const first{ key() };
            auto const last { range_end( first ) };
            if ( rng() % 4 == 0 ) { result.remove_closed_range( first, last ); } else { result.add_closed_range( first, last ); }
        }
        if ( rng() % 3 == 0 ) { result.add_many( sorted_keys() ); }
        if ( rng() % 2 == 0 ) { result.optimize(); }
        return result;
    }
};

using bitmaps = ::testing::Types<
    bitmap<std::uint8_t >,
    bitmap<std::uint16_t>,
    bitmap<std::uint32_t>,
    bitmap<std::uint64_t>,
    bitmap<std::uint32_t, default_container_set<std::uint32_t>, detail::cow_atomic_refcount, detail::run_selection_lazy>,
    bitmap<std::uint64_t, default_container_set<std::uint64_t>, detail::cow_atomic_refcount, detail::run_selection_lazy>
>;
TYPED_TEST_SUITE( RunsStayCoalesced, bitmaps );

TYPED_TEST( RunsStayCoalesced, ThroughRandomOperations ) {
    using bitmap   = TypeParam;
    using key_type = typename bitmap::key_type;
    bitmap current;
    std::size_t runs_seen{ 0 };
    for ( int step{ 0 }; step < 12'000; ++step ) {
        auto const first{ this->key() };
        auto const last { this->range_end( first ) };
        auto const right{ this->operand() };
        auto const third{ this->operand() };
        bitmap const * operands[]{ &right, &third };
        auto const keys{ this->sorted_keys() };
        bitmap result;
        auto const choice{ this->rng() % 38 };
        switch ( choice ) {
            case  0: std::ignore = current.add   ( first ); break;
            case  1: std::ignore = current.remove( first ); break;
            case  2: current.add_closed_range   ( first, last ); break;
            case  3: current.remove_closed_range( first, last ); break;
            case  4: current.flip_closed_range  ( first, last ); break;
            case  5: current.add_many_sorted   ( keys ); break;
            case  6: current.remove_many_sorted( keys ); break;
            case  7: current |= right; break;
            case  8: current &= right; break;
            case  9: current -= right; break;
            case 10: current ^= right; break;
            case 11: current.subtract_keeping_runs( right ); break;
            case 12: current.union_into     ( right, result ); break;
            case 13: current.intersect_into ( right, result ); break;
            case 14: current.difference_into( right, result ); break;
            case 15: right  .difference_into( current, result ); break;
            case 16: current.difference_into_keeping_runs( right, result ); break;
            case 17: current.xor_into       ( right, result ); break;
            case 18: current.or_with    ( key_range::closed( first, last ) ); break;
            case 19: current.and_with   ( key_range::closed( first, last ) ); break;
            case 20: current.andnot_with( key_range::closed( first, last ) ); break;
            case 21: current.xor_with   ( key_range::closed( first, last ) ); break;
            case 22: current.or_with ( std::span<key_type const>{ keys } ); break;
            case 23: current.xor_with( std::span<key_type const>{ keys } ); break;
            case 24: current.andnot_with( std::span<key_type const>{ keys } ); break;
            case 25: current.or_many_in_place ( operands ); break;
            case 26: current.xor_many_in_place( operands ); break;
            case 27: current.or_many_sorted_in_place ( operands ); break;
            case 28: current.and_many_sorted_in_place( operands ); break;
            case 29: current.bulk_or_intermediate( right ); current.bulk_or_intermediate( third ); current.bulk_or_finish(); break;
            case 30: current.bulk_or_intermediate( right, lazy_union_conversion::bitset ); current.bulk_or_finish_keep_bitsets(); break;
            case 31: current.bulk_or_intermediate( right ); current.bulk_or_repair_after_lazy(); break;
            case 32: current.bulk_xor_intermediate( right ); current.bulk_xor_intermediate( third ); current.bulk_xor_repair_after_lazy(); break;
            case 33: current.optimize(); break;
            case 34: current.optimize_keep_bitsets(); break;
            case 35: current.optimize_run_shaped( 8 ); break;
            case 36: std::ignore = current.shrink_to_fit(); break;
            default: current = right; break;
        }
        ASSERT_STREQ( right  .validate(), nullptr ) << "an operand, step " << step;
        ASSERT_STREQ( current.validate(), nullptr ) << "operation " << choice << ", step " << step;
        ASSERT_STREQ( result .validate(), nullptr ) << "the result of operation " << choice << ", step " << step;
        runs_seen += current.statistics().run_containers + result.statistics().run_containers;
        if ( !result.empty() ) { current = std::move( result ); }
    }
    EXPECT_GT( runs_seen, 1'000U );
}

} // namespace
