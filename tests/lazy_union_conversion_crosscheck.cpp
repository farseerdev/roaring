// A lazy union step with the bitset conversion (bulk_or_intermediate with lazy_union_conversion::bitset, then
// bulk_or_repair_after_lazy) against CRoaring's roaring_bitmap_lazy_or_inplace( acc, operand, true ) followed by
// roaring_bitmap_repair_after_lazy: the same sources folded in the same order, for every pair of accumulator chunk
// kind and operand chunk kind (run, array, bitset, full-domain run), must end with the same values and the same
// number of containers of each kind. A chunk only one side has is part of every case. Sources whose union is a whole
// chunk are folded as well: a bitset-with-bitset step that completes the chunk ends in the full run, a step of an
// array or a run that completes a bitset ends in a bitset.

#include <frsr/roaring/bitmap.hpp>

#include <roaring/roaring.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace frsr::roaring;

using eager_bitmap  = bitmap<std::uint32_t>;
using lazy_bitmap   = bitmap<std::uint32_t, default_container_set<std::uint32_t>, detail::cow_value_semantics, detail::run_selection_lazy>;
using atomic_bitmap = bitmap<std::uint32_t, default_container_set<std::uint32_t>, detail::cow_atomic_refcount, detail::run_selection_lazy>;
using values_t      = std::vector<std::uint32_t>;

enum class kind { run, array, bitset, full };

constexpr std::array all_kinds{ kind::run, kind::array, kind::bitset, kind::full };

[[nodiscard]] char const * name_of( kind const k ) {
    switch ( k ) {
        case kind::run:    return "run";
        case kind::array:  return "array";
        case kind::bitset: return "bitset";
        case kind::full:   return "full";
    }
    return "";
}

// The values of one chunk of the kind, in the chunk `key`; `variant` moves the content so that sources of one kind differ.
[[nodiscard]] values_t chunk_of( kind const k, std::uint32_t const key, std::uint32_t const variant ) {
    values_t values;
    auto const base{ key << 16 };
    auto const append_range{ [ & ]( std::uint32_t const first, std::uint32_t const last ) {
        for ( auto value{ first }; value <= last; ++value ) {
            values.push_back( base + value );
        }
    } };
    switch ( k ) {
        case kind::run:
            append_range( 100 + variant * 700, 1'600 + variant * 700 );
            append_range( 30'000 + variant * 1'100, 31'200 + variant * 1'100 );
            break;
        case kind::array: {
            std::mt19937_64 rng{ 0xA77A1U + variant * 31U + key };
            for ( std::uint32_t i{ 0 }; i < 300; ++i ) {
                values.push_back( base + static_cast<std::uint32_t>( rng() & 0xFFFFU ) );
            }
            std::ranges::sort( values );
            values.erase( std::unique( values.begin(), values.end() ), values.end() );
            break;
        }
        case kind::bitset:
            // every fifth value, from an offset that differs per source: the union of a few sources is not the whole chunk
            for ( std::uint32_t value{ variant % 5U }; value < 65'536; value += 5 ) {
                values.push_back( base + value );
            }
            break;
        case kind::full:
            append_range( 0, 65'535 );
            break;
    }
    return values;
}

// One source: the kind in chunk 0, again in `second_chunk`.
[[nodiscard]] values_t source_of( kind const k, std::uint32_t const variant, std::uint32_t const second_chunk ) {
    auto values{ chunk_of( k, 0, variant ) };
    auto const more{ chunk_of( k, second_chunk, variant ) };
    values.insert( values.end(), more.begin(), more.end() );
    return values;
}

struct croaring {
    explicit croaring( values_t const & values ) : r{ roaring_bitmap_of_ptr( values.size(), values.data() ) } {
        roaring_bitmap_run_optimize( r );
    }
    croaring() : r{ roaring_bitmap_create() } {}
    explicit croaring( roaring_bitmap_t * const owned ) : r{ owned } {}
    croaring( croaring const & ) = delete;
    ~croaring() { roaring_bitmap_free( r ); }

    roaring_bitmap_t * r;
};

template <typename Bitmap>
class LazyUnionConversionCrosscheck : public ::testing::Test {
protected:
    [[nodiscard]] static Bitmap bitmap_of( values_t const & values ) {
        Bitmap result;
        result.add_many( values );
        result.optimize();
        return result;
    }

    // The accumulator's source folds first into the empty accumulator, then `operand_count` operands of the other kind.
    static void expect_same_as_reference( kind const accumulator, kind const operand, std::size_t const operand_count ) {
        std::string const what{ std::string{ name_of( accumulator ) } + " accumulator, " + name_of( operand ) + " operand x" + std::to_string( operand_count ) };
        // The accumulator has chunks 0 and 1, the operands chunks 0 and 2: chunk 1 and chunk 2 are held by one side only.
        std::vector<values_t> sources{ source_of( accumulator, 0, 1 ) };
        for ( std::uint32_t index{ 0 }; index < operand_count; ++index ) {
            sources.push_back( source_of( operand, index + 1, 2 ) );
        }
        expect_same_as_reference( sources, what );
    }

    // The sources fold in order into the empty accumulator in both libraries.
    static void expect_same_as_reference( std::vector<values_t> const & sources, std::string const & what ) {
        Bitmap ours;
        croaring reference;
        for ( auto const & source : sources ) {
            auto const source_bitmap{ bitmap_of( source ) };
            ours.bulk_or_intermediate( source_bitmap, lazy_union_conversion::bitset );
            croaring const source_reference{ source };
            roaring_bitmap_lazy_or_inplace( reference.r, source_reference.r, true );
        }
        repair_and_expect_same( ours, reference, what );
    }

    // Both accumulators are repaired and must then hold the same values in the same number of containers of each kind.
    static void repair_and_expect_same( Bitmap & ours, croaring & reference, std::string const & what ) {
        ours.bulk_or_repair_after_lazy();
        roaring_bitmap_repair_after_lazy( reference.r );

        EXPECT_EQ( ours.validate(), nullptr ) << what;
        values_t expected( roaring_bitmap_get_cardinality( reference.r ) );
        roaring_bitmap_to_uint32_array( reference.r, expected.data() );
        EXPECT_EQ( ours.to_vector(), expected ) << what;
        EXPECT_EQ( ours.size(), expected.size() ) << what;
        roaring_statistics_t reference_stats{};
        roaring_bitmap_statistics( reference.r, &reference_stats );
        auto const stats{ ours.statistics() };
        EXPECT_EQ( stats.array_containers , reference_stats.n_array_containers  ) << what << ": array containers";
        EXPECT_EQ( stats.run_containers   , reference_stats.n_run_containers    ) << what << ": run containers";
        EXPECT_EQ( stats.bitset_containers, reference_stats.n_bitset_containers ) << what << ": bitset containers";
    }
};

using policies = ::testing::Types<eager_bitmap, lazy_bitmap, atomic_bitmap>;
TYPED_TEST_SUITE( LazyUnionConversionCrosscheck, policies );

TYPED_TEST( LazyUnionConversionCrosscheck, every_accumulator_and_operand_kind_ends_in_the_reference_kinds ) {
    for ( auto const accumulator : all_kinds ) {
        for ( auto const operand : all_kinds ) {
            for ( auto const operand_count : { std::size_t{ 1 }, std::size_t{ 2 }, std::size_t{ 3 } } ) {
                TestFixture::expect_same_as_reference( accumulator, operand, operand_count );
            }
        }
    }
}

// Values of chunk `key` that satisfy the predicate.
template <typename Predicate>
[[nodiscard]] values_t chunk_where( std::uint32_t const key, Predicate const & predicate ) {
    values_t values;
    for ( std::uint32_t value{ 0 }; value < 65'536; ++value ) {
        if ( predicate( value ) ) {
            values.push_back( ( key << 16 ) + value );
        }
    }
    return values;
}

TYPED_TEST( LazyUnionConversionCrosscheck, two_bitsets_that_complete_a_chunk_end_in_the_full_run ) {
    auto const thirds{ chunk_where( 0, []( std::uint32_t const value ) { return value % 3U != 0U; } ) };
    auto const rest  { chunk_where( 0, []( std::uint32_t const value ) { return value % 3U == 0U; } ) };
    auto const some  { chunk_where( 0, []( std::uint32_t const value ) { return value % 7U == 0U; } ) };
    TestFixture::expect_same_as_reference( { thirds, rest }, "bitset, then its complement" );
    TestFixture::expect_same_as_reference( { rest, thirds }, "bitset, then its complement, the other way round" );
    TestFixture::expect_same_as_reference( { thirds, rest, some }, "the complete chunk meets a further bitset" );
    TestFixture::expect_same_as_reference( { some, thirds, rest }, "a bitset completed by the second of two" );
}

TYPED_TEST( LazyUnionConversionCrosscheck, an_array_or_a_run_that_completes_a_bitset_leaves_a_bitset ) {
    auto const without_missing{ chunk_where( 0, []( std::uint32_t const value ) { return value % 17U != 5U; } ) };
    auto const missing        { chunk_where( 0, []( std::uint32_t const value ) { return value % 17U == 5U; } ) };
    TestFixture::expect_same_as_reference( { without_missing, missing }, "bitset completed by an array" );

    auto const dense   { chunk_where( 0, []( std::uint32_t const value ) { return value >= 30'000U || value % 3U != 0U; } ) };
    auto const stretch { chunk_where( 0, []( std::uint32_t const value ) { return value < 30'000U; } ) };
    TestFixture::expect_same_as_reference( { dense, stretch }, "bitset completed by a run" );
}

// A source that holds a whole chunk as a bitset (the plain union of two bitsets leaves one in both libraries): no
// counting step completes the chunk in the fold, so it stays a bitset, also when a further bitset is folded into it.
TYPED_TEST( LazyUnionConversionCrosscheck, a_whole_chunk_bitset_source_stays_a_bitset ) {
    auto const thirds{ chunk_where( 0, []( std::uint32_t const value ) { return value % 3U != 0U; } ) };
    auto const rest  { chunk_where( 0, []( std::uint32_t const value ) { return value % 3U == 0U; } ) };
    auto const some  { chunk_where( 0, []( std::uint32_t const value ) { return value % 7U == 0U; } ) };
    auto const whole_ours{ TestFixture::bitmap_of( thirds ) | TestFixture::bitmap_of( rest ) };
    croaring const thirds_reference{ thirds };
    croaring const rest_reference  { rest   };
    croaring const whole_reference { roaring_bitmap_or( thirds_reference.r, rest_reference.r ) };
    roaring_statistics_t whole_stats{};
    roaring_bitmap_statistics( whole_reference.r, &whole_stats );
    ASSERT_EQ( whole_ours.statistics().bitset_containers, 1U );
    ASSERT_EQ( whole_stats.n_bitset_containers, 1U );
    for ( auto const further : { false, true } ) {
        TypeParam ours;
        croaring  reference;
        ours.bulk_or_intermediate( whole_ours, lazy_union_conversion::bitset );
        roaring_bitmap_lazy_or_inplace( reference.r, whole_reference.r, true );
        if ( further ) {
            ours.bulk_or_intermediate( TestFixture::bitmap_of( some ), lazy_union_conversion::bitset );
            croaring const some_reference{ some };
            roaring_bitmap_lazy_or_inplace( reference.r, some_reference.r, true );
        }
        TestFixture::repair_and_expect_same( ours, reference, further ? "whole-chunk bitset source, then a bitset" : "whole-chunk bitset source" );
    }
}

TYPED_TEST( LazyUnionConversionCrosscheck, a_chunk_completed_in_one_chunk_beside_others_that_are_not ) {
    auto first { chunk_where( 0, []( std::uint32_t const value ) { return value % 3U != 0U; } ) };
    auto second{ chunk_where( 0, []( std::uint32_t const value ) { return value % 3U == 0U; } ) };
    auto const other_a{ chunk_where( 1, []( std::uint32_t const value ) { return value % 5U == 0U; } ) };
    auto const other_b{ chunk_where( 1, []( std::uint32_t const value ) { return value % 5U == 1U; } ) };
    first.insert( first.end(), other_a.begin(), other_a.end() );
    second.insert( second.end(), other_b.begin(), other_b.end() );
    TestFixture::expect_same_as_reference( { first, second }, "one chunk completed, one not" );
}

}  // namespace
