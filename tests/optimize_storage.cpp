// optimize() and optimize_keep_bitsets() settle every chunk in the form CRoaring's run_optimize picks, decided from
// the chunk's cardinality and run count by serialized size (runs: 2 + 4 per run, array: 2 per value, bitset: its
// words), the held kind keeping a tie. A chunk that keeps its kind is left as it is: nothing is allocated and a
// copy that shares it still does. The cases follow CRoaring's own run_optimize tests (array to run, array to
// itself, bitset to itself, bitset to run, run to itself), plus the size boundaries of each rule.

#include "bitmap_definitions.hpp"

#include "allocation_fault.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace frsr::roaring;

using values_t = std::vector<std::uint32_t>;

constexpr std::uint32_t chunk{ 65'536U };

template <typename Bitmap>
class OptimizeStorage : public ::testing::Test {};

// The lazy policy builds arrays and bitsets only, so every run container below comes from the optimize call.
using OptimizeStorageBitmaps = ::testing::Types<
    bitmap<std::uint32_t, default_container_set<std::uint32_t>, detail::cow_atomic_refcount, detail::run_selection_lazy>,
    bitmap<std::uint32_t, default_container_set<std::uint32_t>, detail::cow_value_semantics, detail::run_selection_lazy>,
    bitmap<std::uint64_t, default_container_set<std::uint64_t>, detail::cow_atomic_refcount, detail::run_selection_lazy>
>;
TYPED_TEST_SUITE( OptimizeStorage, OptimizeStorageBitmaps );

// `runs` runs of `length` values each, `gap` absent values apart, from `first` on.
[[nodiscard]] values_t runs_of( std::uint32_t const first, std::uint32_t const runs, std::uint32_t const length, std::uint32_t const gap ) {
    values_t values;
    for ( std::uint32_t run{ 0U }; run < runs; ++run ) {
        auto const begin{ first + run * ( length + gap ) };
        for ( std::uint32_t offset{ 0U }; offset < length; ++offset ) {
            values.push_back( begin + offset );
        }
    }
    return values;
}

// [first, last) but `hole`: two runs.
[[nodiscard]] values_t range_but( std::uint32_t const first, std::uint32_t const last, std::uint32_t const hole ) {
    values_t values;
    for ( auto value{ first }; value < last; ++value ) {
        if ( value != hole ) {
            values.push_back( value );
        }
    }
    return values;
}

template <typename Bitmap>
[[nodiscard]] Bitmap make( values_t const & values ) {
    Bitmap result;
    for ( auto const value : values ) {
        result.add( value );
    }
    return result;
}

template <typename Bitmap>
[[nodiscard]] values_t contents( Bitmap const & bitmap ) {
    values_t result;
    for ( auto const value : bitmap ) {
        result.push_back( static_cast<std::uint32_t>( value ) );
    }
    return result;
}

enum class kind { array, run, bitset };

template <typename Bitmap>
[[nodiscard]] kind only_kind( Bitmap const & bitmap ) {
    auto const statistics{ bitmap.statistics() };
    EXPECT_EQ( statistics.container_count(), 1U );
    if ( statistics.run_containers != 0 ) {
        return kind::run;
    }
    return statistics.bitset_containers != 0 ? kind::bitset : kind::array;
}

// The allocations the calling thread makes while `f` runs (0 when the binary does not count them).
template <typename F>
[[nodiscard]] std::uint32_t allocations_during( F && f ) {
    namespace fault = frsr::roaring::kernel_test::alloc_fault;
    fault::armed const armed{ 0x7fff'ffffU };
    auto const before{ fault::counter };
    f();
    return fault::counter - before;
}

// A pass that keeps every container allocates nothing on a chunk table of its own. A shared table (a copy's, with table
// sharing on; every table, in the build that counts every table as shared) is made the bitmap's own, or the pass runs
// on a copy of it, which allocates.
template <typename Bitmap>
[[nodiscard]] bool owns_table( Bitmap const & bitmap ) {
#if FRSR_ROARING_TEST_SHARE_EVERY_TABLE
    std::ignore = bitmap;
    return false;
#else
    return bitmap.is_unique();
#endif
}

// Both optimize calls, each on its own copy: the kind they leave and whether the chunk was left as it was.
template <typename Bitmap>
void expect_settles( values_t const & values, kind const before, kind const after ) {
    auto const source{ make<Bitmap>( values ) };
    ASSERT_EQ( only_kind( source ), before );
    for ( auto const keep_bitsets : { false, true } ) {
        auto copy{ source };
        auto const owned{ owns_table( copy ) };
        auto const allocations{ allocations_during( [ & ] {
            if ( keep_bitsets ) {
                copy.optimize_keep_bitsets();
            } else {
                copy.optimize();
            }
        } ) };
        EXPECT_EQ( only_kind( copy ), after ) << "keep_bitsets=" << keep_bitsets;
        EXPECT_EQ( contents( copy ), values );
        EXPECT_EQ( contents( source ), values );
        EXPECT_EQ( only_kind( source ), before );
        EXPECT_EQ( copy.validate(), nullptr );
        if ( before == after && owned ) {
            EXPECT_EQ( allocations, 0U ) << "keep_bitsets=" << keep_bitsets;
        }
    }
}

TYPED_TEST( OptimizeStorage, ArrayToRun ) {
    expect_settles<TypeParam>( range_but( chunk, chunk + 500U, chunk + 300U ), kind::array, kind::run );
}

TYPED_TEST( OptimizeStorage, ArrayToSelf ) {
    expect_settles<TypeParam>( runs_of( chunk, 250U, 1U, 1U ), kind::array, kind::array );
}

TYPED_TEST( OptimizeStorage, BitsetToSelf ) {
    expect_settles<TypeParam>( runs_of( chunk, 25'000U, 1U, 1U ), kind::bitset, kind::bitset );
}

TYPED_TEST( OptimizeStorage, BitsetToRun ) {
    expect_settles<TypeParam>( range_but( chunk, chunk + 50'000U, chunk + 300U ), kind::bitset, kind::run );
}

TYPED_TEST( OptimizeStorage, RunToSelf ) {
    auto const values{ range_but( chunk, chunk + 50'000U, chunk + 300U ) };
    auto source{ make<TypeParam>( values ) };
    source.optimize_keep_bitsets();
    ASSERT_EQ( only_kind( source ), kind::run );
    for ( auto const keep_bitsets : { false, true } ) {
        auto copy{ source };
        auto const owned{ owns_table( copy ) };
        auto const allocations{ allocations_during( [ & ] {
            if ( keep_bitsets ) {
                copy.optimize_keep_bitsets();
            } else {
                copy.optimize();
            }
        } ) };
        EXPECT_EQ( only_kind( copy ), kind::run );
        EXPECT_EQ( contents( copy ), values );
        if ( owned ) {
            EXPECT_EQ( allocations, 0U ) << "keep_bitsets=" << keep_bitsets;
        }
    }
}

// A run container that single removals have left with too many runs for its values becomes an array: 300 runs of
// one value, runs long enough for a fill of their own, and a last run that reaches the top of the chunk.
TYPED_TEST( OptimizeStorage, RunToArrayWithRunsOfAnyLength ) {
    for ( auto const last_length : { 1U, 20U, 31U, 32U, 33U, 65U } ) {
        auto values{ runs_of( chunk, 1U, 600U, 0U ) };
        auto next{ chunk + 1'000U };
        for ( auto const length : { 31U, 32U, 33U, 65U } ) {
            for ( auto const value : runs_of( next, 1U, length, 0U ) ) {
                values.push_back( value );
            }
            next += length + 10U;
        }
        for ( auto const value : runs_of( 2U * chunk - last_length, 1U, last_length, 0U ) ) {
            values.push_back( value );
        }
        auto source{ make<TypeParam>( values ) };
        source.optimize_keep_bitsets();
        ASSERT_EQ( only_kind( source ), kind::run );
        values_t expected;
        for ( auto const value : values ) {
            if ( value < chunk + 600U && ( value - chunk ) % 2U == 1U ) {
                std::ignore = source.remove( value );
            } else {
                expected.push_back( value );
            }
        }
        ASSERT_EQ( only_kind( source ), kind::run ) << "last_length=" << last_length;
        for ( auto const keep_bitsets : { false, true } ) {
            auto copy{ source };
            if ( keep_bitsets ) {
                copy.optimize_keep_bitsets();
            } else {
                copy.optimize();
            }
            EXPECT_EQ( only_kind( copy ), kind::array ) << "last_length=" << last_length << " keep_bitsets=" << keep_bitsets;
            EXPECT_EQ( contents( copy ), expected );
            EXPECT_EQ( copy.validate(), nullptr );
        }
    }
}

// A run container cut into many runs of one to five values becomes an array, whatever the run at the end of it is: a
// short run is stored with the room for a few values after it, which only the values of the runs that follow take.
TYPED_TEST( OptimizeStorage, RunToArrayWithShortRuns ) {
    constexpr std::uint32_t cut_length{ 2'000U };
    constexpr std::uint32_t pattern[]{ 1U, 1U, 1U, 2U, 1U, 1U, 1U, 3U, 1U, 1U, 1U, 4U, 1U, 1U, 1U, 5U };
    for ( auto const last_length : { 1U, 2U, 3U, 4U, 5U, 6U } ) {
        auto values{ runs_of( chunk, 1U, cut_length, 0U ) };
        for ( auto const value : runs_of( 2U * chunk - last_length, 1U, last_length, 0U ) ) {
            values.push_back( value );
        }
        auto source{ make<TypeParam>( values ) };
        source.optimize_keep_bitsets();
        ASSERT_EQ( only_kind( source ), kind::run );
        // keep the values of each pattern length, then remove one
        values_t expected;
        auto step{ std::size_t{ 0 } };
        auto kept{ 0U };
        for ( auto const value : values ) {
            if ( value - chunk < cut_length && kept == pattern[ step % std::size( pattern ) ] ) {
                std::ignore = source.remove( value );
                kept = 0U;
                ++step;
            } else {
                expected.push_back( value );
                ++kept;
            }
        }
        ASSERT_EQ( only_kind( source ), kind::run ) << "last_length=" << last_length;
        for ( auto const keep_bitsets : { false, true } ) {
            auto copy{ source };
            if ( keep_bitsets ) {
                copy.optimize_keep_bitsets();
            } else {
                copy.optimize();
            }
            EXPECT_EQ( only_kind( copy ), kind::array ) << "last_length=" << last_length << " keep_bitsets=" << keep_bitsets;
            EXPECT_EQ( contents( copy ), expected );
            EXPECT_EQ( copy.validate(), nullptr );
        }
    }
}

// A handful of values in one run is smaller as runs, however few they are.
TYPED_TEST( OptimizeStorage, FewValuesInRunsBecomeRuns ) {
    expect_settles<TypeParam>( runs_of( chunk, 1U, 10U, 0U ), kind::array, kind::run );
    expect_settles<TypeParam>( runs_of( chunk, 3U, 2U, 5U ), kind::array, kind::array );
}

// An array of 2n + 1 values in n runs serializes to as many bytes as the runs (4n + 2): the array keeps the tie.
// One value more and the runs are smaller, one fewer and the array is.
TYPED_TEST( OptimizeStorage, ArrayRunBoundary ) {
    constexpr std::uint32_t runs{ 100U };
    auto tie{ runs_of( chunk, runs - 1U, 2U, 1U ) };
    for ( auto const value : runs_of( chunk + ( runs - 1U ) * 3U, 1U, 3U, 0U ) ) {
        tie.push_back( value );
    }
    ASSERT_EQ( tie.size(), 2U * runs + 1U );
    expect_settles<TypeParam>( tie, kind::array, kind::array );

    auto smaller_as_runs{ tie };
    smaller_as_runs.push_back( tie.back() + 1U );
    expect_settles<TypeParam>( smaller_as_runs, kind::array, kind::run );

    auto smaller_as_array{ runs_of( chunk, runs, 2U, 1U ) };
    expect_settles<TypeParam>( smaller_as_array, kind::array, kind::array );
}

// A bitset (8192 bytes) becomes runs below 2048 of them: 2047 runs serialize to 8190 bytes, 2048 to 8194.
TYPED_TEST( OptimizeStorage, BitsetRunBoundary ) {
    expect_settles<TypeParam>( runs_of( chunk, 2'047U, 3U, 1U ), kind::bitset, kind::run );
    expect_settles<TypeParam>( runs_of( chunk, 2'048U, 3U, 1U ), kind::bitset, kind::bitset );
}

// Runs that end the chunk: the last run reaches the domain's top value.
TYPED_TEST( OptimizeStorage, RunsToTheEndOfTheChunk ) {
    auto values{ runs_of( chunk, 100U, 7U, 9U ) };
    for ( auto const value : runs_of( 2U * chunk - 5'000U, 1U, 5'000U, 0U ) ) {
        values.push_back( value );
    }
    expect_settles<TypeParam>( values, kind::bitset, kind::run );
}

// Arrays whose runs end anywhere against the 32 values a conversion step looks at: a stretch of single values (more
// run ends in a step than half its values) before runs of lengths around one and two steps, and a last run that
// reaches the top of the chunk.
TYPED_TEST( OptimizeStorage, ArrayToRunWithRunEndsAnywhere ) {
    for ( auto const singles : { 0U, 1U, 15U, 16U, 17U, 31U, 32U, 33U, 40U } ) {
        for ( auto const length : { 1U, 2U, 30U, 31U, 32U, 33U, 34U, 63U, 64U, 65U, 66U, 200U } ) {
            values_t values;
            for ( std::uint32_t single{ 0U }; single < singles; ++single ) {
                values.push_back( chunk + 2U * single );
            }
            for ( auto const value : runs_of( chunk + 2U * singles + 1U, 3U, length, 1U ) ) {
                values.push_back( value );
            }
            for ( auto const value : runs_of( 2U * chunk - 300U, 1U, 300U, 0U ) ) {
                values.push_back( value );
            }
            expect_settles<TypeParam>( values, kind::array, kind::run );
        }
    }
}

// The selective run pass and the full one agree: a chunk the first turned into runs is left alone by the second.
TYPED_TEST( OptimizeStorage, RunShapedPassThenOptimizeLeavesTheChunk ) {
    auto const values{ runs_of( chunk, 1U, 40U, 0U ) };
    auto bitmap{ make<TypeParam>( values ) };
    bitmap.optimize_run_shaped( 32U );
    ASSERT_EQ( only_kind( bitmap ), kind::run );
    auto const owned{ owns_table( bitmap ) };
    auto const allocations{ allocations_during( [ & ] { bitmap.optimize_keep_bitsets(); } ) };
    EXPECT_EQ( only_kind( bitmap ), kind::run );
    if ( owned ) {
        EXPECT_EQ( allocations, 0U );
    }
    EXPECT_EQ( contents( bitmap ), values );
}

// Every kind at once, each chunk left as it is or converted on its own; a second call changes nothing.
TYPED_TEST( OptimizeStorage, MixedChunksSettleOnceThenStay ) {
    values_t values;
    for ( auto const & part : {
        range_but( 0U, 500U, 300U ), // array -> runs
        runs_of( 1U * chunk, 250U, 1U, 1U ), // array
        runs_of( 2U * chunk, 25'000U, 1U, 1U ), // bitset
        range_but( 3U * chunk, 3U * chunk + 50'000U, 3U * chunk + 7U ), // bitset -> runs
    } ) {
        values.insert( values.end(), part.begin(), part.end() );
    }
    auto bitmap{ make<TypeParam>( values ) };
    bitmap.optimize_keep_bitsets();
    auto const once{ bitmap.statistics() };
    EXPECT_EQ( once.run_containers, 2U );
    EXPECT_EQ( once.array_containers, 1U );
    EXPECT_EQ( once.bitset_containers, 1U );
    EXPECT_EQ( contents( bitmap ), values );

    auto copy{ bitmap };
    auto const owned{ owns_table( copy ) };
    auto const allocations{ allocations_during( [ & ] { copy.optimize_keep_bitsets(); } ) };
    if ( owned ) {
        EXPECT_EQ( allocations, 0U );
    }
    auto const twice{ copy.statistics() };
    EXPECT_EQ( twice.run_containers, once.run_containers );
    EXPECT_EQ( twice.array_containers, once.array_containers );
    EXPECT_EQ( twice.bitset_containers, once.bitset_containers );
    EXPECT_EQ( contents( copy ), values );
}

} // namespace

namespace {

namespace forms {

using namespace frsr::roaring;
using B32 = bitmap<std::uint32_t>;
using V = std::vector<std::uint32_t>;
constexpr std::uint32_t chunk{ 65'536 };

// every second value of [0, 65536) but none of [hole_first, hole_last], plus `extra`
B32 bitset_without( std::uint32_t const hole_first, std::uint32_t const hole_last, V const & extra = {} ) {
    V v;
    for ( std::uint32_t i{ 0 }; i < chunk; i += 2 ) { if ( i < hole_first || i > hole_last ) { v.push_back( i ); } }
    v.insert( v.end(), extra.begin(), extra.end() );
    std::ranges::sort( v );
    B32 b{ v };
    EXPECT_EQ( b.statistics().bitset_containers, 1U );
    return b;
}

V odd_values( std::uint32_t const n ) {
    V v;
    for ( std::uint32_t i{ 0 }; i < n; ++i ) { v.push_back( 9 * i + 1 ); }
    return v;
}

// Runs that take exactly the bytes of the array do not replace it (as in the reference, which keeps the array at a tie)
TEST( ContainerForms, PairsOfValuesStayAnArrayAtTheTieOfTheTwoSizes ) {
    V pairs;
    for ( std::uint32_t i{ 0 }; i < 100; ++i ) { pairs.insert( pairs.end(), { 10 * i, 10 * i + 1 } ); }
    EXPECT_EQ( B32{ pairs }.statistics().array_containers, 1U );
    B32 sorted;
    sorted.add_sorted_many( pairs );
    EXPECT_EQ( sorted.statistics().array_containers, 1U );
    B32 many;
    many.add_many_sorted( pairs );
    EXPECT_EQ( many.statistics().array_containers, 1U );
    many.optimize();
    EXPECT_EQ( many.statistics().array_containers, 1U );
}

// Validate( true ) refuses a bitset an intersection left below the array limit
TEST( ContainerForms, CanonicalKindsAreChecked ) {
    B32 b{ bitset_without( 70'000, 70'000 ) };
    V odd_in_the_hole;
    for ( std::uint32_t i{ 1001 }; i < 61'535; i += 2 ) { odd_in_the_hole.push_back( i ); }
    b &= bitset_without( 1000, 61'535, odd_in_the_hole );
    ASSERT_EQ( b.size(), 2500U );
    ASSERT_EQ( b.statistics().bitset_containers, 1U );   // 256 is where an intersection gives an array
    EXPECT_STREQ( b.validate(), nullptr );
    EXPECT_STRNE( b.validate( true ), nullptr );
}

// 4097 values are the fewest a bitset holds, however they get there
TEST( ContainerForms, ExactlyTheFirstBitsetCardinalityIsABitset ) {
    B32 many;
    many.add_many_sorted( odd_values( 4097 ) );
    EXPECT_EQ( many.statistics().bitset_containers, 1U );
    EXPECT_STREQ( many.validate( true ), nullptr );
    B32 fewer;
    fewer.add_many_sorted( odd_values( 4096 ) );
    EXPECT_EQ( fewer.statistics().array_containers, 1U );
    EXPECT_STREQ( fewer.validate( true ), nullptr );
    V const all{ odd_values( 6000 ) };
    B32 folded{ all };
    B32 const cut{ V{ all.begin(), all.begin() + 1903 } };
    B32 const * const others[]{ &cut };
    folded.xor_many_in_place( others );
    EXPECT_EQ( folded.size(), 4097U );
    EXPECT_EQ( folded.statistics().bitset_containers, 1U );
}

// A sorted batch that begins in the last chunk the bitmap holds
TEST( ContainerForms, SortedBatchThatStartsInTheLastChunkIsMergedIntoIt ) {
    B32 b{ V{ 1, 2, chunk + 5 } };
    b.add_sorted_many( V{ chunk + 3, chunk + 9, 3 * chunk } );
    EXPECT_STREQ( b.validate(), nullptr );
    EXPECT_EQ( b.to_vector(), ( V{ 1, 2, chunk + 3, chunk + 5, chunk + 9, 3 * chunk } ) );
}

} // namespace forms

} // namespace
