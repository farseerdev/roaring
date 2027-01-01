// run_ref::add_sorted - the group insert of a sorted, duplicate-free batch into a run container -
// against a std::set oracle, under every copy-on-write policy (and with or without the small-payload
// optimization, per the build). Contents, cardinality, endpoints and the run normal form (sorted,
// non-adjacent, non-overlapping) are all checked after each batch. The calls that add or remove one value or one range
// are checked the same way at the end of the file.

#include "allocation_fault.hpp"
#include "bitmap_definitions.hpp"
#include <frsr/roaring/container_handle.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace {

using namespace frsr::roaring;
using namespace frsr::roaring::detail;

using layout   = default_layout<std::uint32_t>;
using low_type = layout::low_type;
using values_t = std::vector<low_type>;
using ranges_t = std::vector<std::pair<low_type, low_type>>;

template <typename CowPolicy>
class RunAddSorted : public ::testing::Test {
protected:
    using handle_t = container_handle<layout, CowPolicy>;

    // A run container over the given closed ranges.
    static handle_t make( ranges_t const & ranges ) {
        auto handle{ handle_t::make_run() };
        auto run{ handle.as_run() };
        for ( auto const & [ begin, end ] : ranges ) {
            run.add_closed_range( begin, end );
        }
        return handle;
    }

    static std::set<low_type> contents_of( handle_t const & handle ) {
        std::set<low_type> result;
        container_for_each( handle, layout::chunk_type{}, [ & ]( layout::key_type const value ) { result.insert( static_cast<low_type>( value ) ); } );
        return result;
    }

    // Adds the batch and checks everything against the oracle; returns the added count.
    static std::size_t add_and_check( handle_t & handle, values_t const & batch ) {
        auto oracle{ contents_of( handle ) };
        auto const expected_added{ static_cast<std::size_t>( std::ranges::count_if( batch, [ & ]( low_type const v ) { return !oracle.contains( v ); } ) ) };
        oracle.insert( batch.begin(), batch.end() );

        auto const added{ handle.as_run().add_sorted( { batch.data(), batch.size() } ) };
        EXPECT_EQ( added, expected_added );
        check( handle, oracle );
        return added;
    }

    static void check( handle_t const & handle, std::set<low_type> const & oracle ) {
        EXPECT_EQ( contents_of( handle ), oracle );
        EXPECT_EQ( handle.cardinality(), oracle.size() );
        auto const runs{ handle.as_run().runs };
        std::uint32_t total{ 0 };
        for ( std::uint32_t i{ 0 }; i < runs.size(); ++i ) {
            EXPECT_LE( runs[ i ].begin, runs[ i ].end );
            if ( i != 0 ) {
                EXPECT_LT( std::size_t{ runs[ i - 1 ].end } + 1U, std::size_t{ runs[ i ].begin } ) << "runs " << i - 1 << '/' << i << " not normalized";
            }
            total += static_cast<std::uint32_t>( runs[ i ].end - runs[ i ].begin + 1U );
        }
        EXPECT_EQ( total, oracle.size() );
        if ( !oracle.empty() ) {
            EXPECT_EQ( handle.min_value(), *oracle.begin() );
            EXPECT_EQ( handle.max_value(), *oracle.rbegin() );
        }
    }
};

using all_policies = ::testing::Types<cow_value_semantics, cow_atomic_refcount, cow_unsynchronized_refcount>;
TYPED_TEST_SUITE( RunAddSorted, all_policies );

TYPED_TEST( RunAddSorted, EmptyBatchChangesNothing ) {
    auto handle{ TestFixture::make( { { 10, 20 } } ) };
    EXPECT_EQ( TestFixture::add_and_check( handle, {} ), 0U );
}

TYPED_TEST( RunAddSorted, IntoAnEmptyRunContainer ) {
    auto handle{ TestFixture::make( {} ) };
    EXPECT_EQ( TestFixture::add_and_check( handle, { 5, 6, 7, 20, 40, 41 } ), 6U );
}

TYPED_TEST( RunAddSorted, FillsGapsWithoutMergingNeighbours ) {
    auto handle{ TestFixture::make( { { 10, 20 }, { 40, 50 }, { 100, 110 } } ) };
    EXPECT_EQ( TestFixture::add_and_check( handle, { 25, 30, 70, 120 } ), 4U );
}

TYPED_TEST( RunAddSorted, BatchBridgesRuns ) {
    auto handle{ TestFixture::make( { { 10, 20 }, { 24, 30 }, { 34, 40 }, { 60, 70 } } ) };
    EXPECT_EQ( TestFixture::add_and_check( handle, { 21, 22, 23, 31, 32, 33 } ), 6U );
    EXPECT_EQ( handle.count(), 2U );
}

TYPED_TEST( RunAddSorted, ExtendsTheFirstAndLastRun ) {
    auto handle{ TestFixture::make( { { 100, 110 }, { 200, 210 } } ) };
    EXPECT_EQ( TestFixture::add_and_check( handle, { 98, 99 } ), 2U );
    EXPECT_EQ( TestFixture::add_and_check( handle, { 211, 212, 213 } ), 3U );
    EXPECT_EQ( TestFixture::add_and_check( handle, { 0, 65'535 } ), 2U );
    EXPECT_EQ( handle.count(), 4U );
}

TYPED_TEST( RunAddSorted, ValuesAlreadyPresentAddNothing ) {
    auto handle{ TestFixture::make( { { 10, 20 }, { 40, 50 } } ) };
    EXPECT_EQ( TestFixture::add_and_check( handle, { 10, 15, 20 } ), 0U );
    EXPECT_EQ( TestFixture::add_and_check( handle, { 12, 18, 40, 50 } ), 0U );
    EXPECT_EQ( TestFixture::add_and_check( handle, { 20, 21, 40, 41, 45, 51, 52 } ), 3U );
}

TYPED_TEST( RunAddSorted, FullRange ) {
    values_t all( 65'536 );
    for ( std::uint32_t i{ 0 }; i < all.size(); ++i ) { all[ i ] = static_cast<low_type>( i ); }

    auto empty{ TestFixture::make( {} ) };
    EXPECT_EQ( TestFixture::add_and_check( empty, all ), 65'536U );
    EXPECT_EQ( empty.count(), 1U );

    auto sparse{ TestFixture::make( { { 3, 3 }, { 500, 600 }, { 65'535, 65'535 } } ) };
    EXPECT_EQ( TestFixture::add_and_check( sparse, all ), 65'536U - 103U );
    EXPECT_EQ( sparse.count(), 1U );

    EXPECT_EQ( TestFixture::add_and_check( sparse, all ), 0U );
}

TYPED_TEST( RunAddSorted, WritesThroughASharedCopyOnlyOnTheWrittenHandle ) {
    auto original{ TestFixture::make( { { 10, 20 }, { 40, 50 }, { 70, 80 }, { 100, 110 }, { 130, 140 }, { 160, 170 } } ) };
    auto const before{ TestFixture::contents_of( original ) };
    auto copy{ original };
    EXPECT_EQ( TestFixture::add_and_check( copy, { 21, 60, 61, 150 } ), 4U );
    TestFixture::check( original, before );
}

// A batch whose every value is already inside some run opens no run: nothing is reserved, however many
// groups the batch has.
TYPED_TEST( RunAddSorted, AllPresentBatchAllocatesNothing ) {
    auto handle{ TestFixture::make( { { 0, 30'000 }, { 30'002, 65'535 } } ) };
    values_t evens;
    for ( std::uint32_t value{ 0 }; value < 65'536U; value += 2 ) { evens.push_back( static_cast<low_type>( value ) ); }

    auto const runs{ handle.as_run().runs };
    auto const capacity{ runs.capacity() };
    auto const data    { runs.data() };
    EXPECT_EQ( TestFixture::add_and_check( handle, evens ), 0U );
    EXPECT_EQ( handle.count(), 2U );
    EXPECT_EQ( handle.as_run().runs.capacity(), capacity );
    EXPECT_EQ( handle.as_run().runs.data(), data );
}

// Only groups outside the existing runs are reserved for.
TYPED_TEST( RunAddSorted, ReservesOnlyForGroupsOutsideTheRuns ) {
    auto handle{ TestFixture::make( { { 0, 3'000 }, { 5'000, 9'000 } } ) };
    values_t every_other;
    for ( std::uint32_t value{ 0 }; value <= 9'000U; value += 2 ) { every_other.push_back( static_cast<low_type>( value ) ); }
    auto const capacity{ handle.as_run().runs.capacity() };
    auto const required{ 2U + 999U };
    TestFixture::add_and_check( handle, every_other );
    // one growth step, sized by the groups that open runs and not by all of the batch's groups
    EXPECT_EQ( handle.as_run().runs.capacity(), std::max( required, 2U * capacity ) );
}

// A result that fits the payload's capacity is written in place; one that does not grows it exactly once.
TYPED_TEST( RunAddSorted, GrowsAtMostOncePerBatch ) {
    auto handle{ TestFixture::make( { { 10, 20 }, { 40, 50 } } ) };
    handle.as_run().runs.reserve( 8 );
    auto const capacity{ handle.as_run().runs.capacity() };
    auto const data    { handle.as_run().runs.data() };
    ASSERT_GE( capacity, 8U );

    values_t const fits( { 1, 3, 5, 25, 60, 62 } );
    TestFixture::add_and_check( handle, fits );
    EXPECT_EQ( handle.as_run().runs.capacity(), capacity );
    EXPECT_EQ( handle.as_run().runs.data(), data );

    values_t exceeds;
    for ( std::uint32_t value{ 100 }; value < 100U + 2U * ( capacity + 5U ); value += 2 ) { exceeds.push_back( static_cast<low_type>( value ) ); }
    auto const required{ handle.count() + static_cast<std::uint32_t>( exceeds.size() ) };
    TestFixture::add_and_check( handle, exceeds );
    EXPECT_EQ( handle.as_run().runs.capacity(), std::max( required, 2U * capacity ) );
}

// Random batches against random run lists: sparse, clustered and dense shapes, so batches land inside,
// between, around and beyond runs, over both the inline and the spilled payload.
TYPED_TEST( RunAddSorted, MatchesTheOracleOnRandomBatches ) {
    std::mt19937 rng{ 0x5EED };
    for ( int trial{ 0 }; trial < 400; ++trial ) {
        auto const universe{ std::array<std::uint32_t, 4>{ 64U, 400U, 5'000U, 65'536U }[ rng() % 4 ] };
        auto const offset  { rng() % ( 65'536U - universe + 1U ) };
        auto draw{ [ & ]() { return static_cast<low_type>( offset + rng() % universe ); } };

        ranges_t ranges;
        for ( auto n{ rng() % 40 }; n != 0; --n ) {
            auto const begin{ draw() };
            ranges.emplace_back( begin, static_cast<low_type>( std::min<std::uint32_t>( 65'535U, begin + rng() % 6 ) ) );
        }
        auto handle{ TestFixture::make( ranges ) };

        for ( int round{ 0 }; round < 3; ++round ) {
            std::set<low_type> batch_set;
            for ( auto n{ rng() % ( 1U + universe / 2U ) }; n != 0; --n ) { batch_set.insert( draw() ); }
            for ( auto n{ rng() % 4 }; n != 0; --n ) {
                auto const begin{ draw() };
                for ( auto i{ 0U }, length{ static_cast<std::uint32_t>( rng() % 20 ) }; i < length && begin + i <= 65'535U; ++i ) {
                    batch_set.insert( static_cast<low_type>( begin + i ) );
                }
            }
            values_t const batch{ batch_set.begin(), batch_set.end() };
            SCOPED_TRACE( ::testing::Message() << "trial " << trial << " round " << round );
            TestFixture::add_and_check( handle, batch );
            if ( ::testing::Test::HasFailure() ) { return; }
        }
    }
}

// A batch merged through as_run_for_merge() into a handle that shares its payload with a copy (or borrows it) is
// written into a block of the handle's own: the other holder keeps what it had, and a batch that adds nothing
// leaves the sharing as it was.
TYPED_TEST( RunAddSorted, MergingIntoASharedPayloadLeavesTheOtherHolderAlone ) {
    ranges_t ranges;
    for ( low_type begin{ 100 }; ranges.size() < 40; begin += 50 ) {
        ranges.emplace_back( begin, static_cast<low_type>( begin + 20 ) );
    }
    auto const master{ TestFixture::make( ranges ) };
    auto const before{ TestFixture::contents_of( master ) };

    auto copy{ master };
    EXPECT_EQ( as_run_for_merge( copy ).add_sorted( {} ), 0U );
    if constexpr ( TypeParam::refcounted ) {
        EXPECT_TRUE( copy.shares_payload_with( master ) );
    }
    values_t const present{ 105, 110, 155 };
    EXPECT_EQ( as_run_for_merge( copy ).add_sorted( { present.data(), present.size() } ), 0U );
    if constexpr ( TypeParam::refcounted ) {
        EXPECT_TRUE( copy.shares_payload_with( master ) );
        EXPECT_EQ( master.payload_refcount(), 2U );
    }

    values_t const batch{ 30, 125, 126, 127, 140, 141, 1'000, 1'001, 60'000 };
    auto oracle{ before };
    oracle.insert( batch.begin(), batch.end() );
    EXPECT_EQ( as_run_for_merge( copy ).add_sorted( { batch.data(), batch.size() } ), oracle.size() - before.size() );
    TestFixture::check( copy, oracle );
    TestFixture::check( master, before );
    EXPECT_FALSE( copy.shares_payload_with( master ) );
    if constexpr ( TypeParam::refcounted ) {
        EXPECT_EQ( master.payload_refcount(), 1U );
        EXPECT_EQ( copy.payload_refcount(), 1U );
    }
}

TYPED_TEST( RunAddSorted, MergingIntoABorrowedPayloadLeavesTheMasterAlone ) {
    ranges_t ranges;
    for ( low_type begin{ 100 }; ranges.size() < 40; begin += 50 ) {
        ranges.emplace_back( begin, static_cast<low_type>( begin + 20 ) );
    }
    auto const master{ TestFixture::make( ranges ) };
    auto const before{ TestFixture::contents_of( master ) };

    auto alias{ TestFixture::handle_t::make_borrowed_alias( master ) };
    values_t const batch{ 30, 125, 126, 127, 1'000 };
    auto oracle{ before };
    oracle.insert( batch.begin(), batch.end() );
    EXPECT_EQ( as_run_for_merge( alias ).add_sorted( { batch.data(), batch.size() } ), oracle.size() - before.size() );
    TestFixture::check( alias, oracle );
    TestFixture::check( master, before );
    EXPECT_FALSE( alias.shares_payload_with( master ) );
}

// add() and remove() of one value, which edit the run list in place, and of a closed range.
template <typename CowPolicy>
class RunEdit : public RunAddSorted<CowPolicy> {
protected:
    using handle_t = typename RunAddSorted<CowPolicy>::handle_t;

    static bool add( handle_t & handle, low_type const value ) {
        auto oracle{ RunEdit::contents_of( handle ) };
        auto const expected{ oracle.insert( value ).second };
        auto const added{ handle.as_run().add( value ) };
        EXPECT_EQ( added, expected ) << "add " << value;
        RunEdit::check( handle, oracle );
        return added;
    }
    static bool remove( handle_t & handle, low_type const value ) {
        auto oracle{ RunEdit::contents_of( handle ) };
        auto const expected{ oracle.erase( value ) != 0 };
        auto const removed{ handle.as_run().remove( value ) };
        EXPECT_EQ( removed, expected ) << "remove " << value;
        RunEdit::check( handle, oracle );
        return removed;
    }
    static void add_range( handle_t & handle, low_type const begin, low_type const end ) {
        auto oracle{ RunEdit::contents_of( handle ) };
        for ( std::uint32_t value{ begin }; value <= end; ++value ) { oracle.insert( static_cast<low_type>( value ) ); }
        handle.as_run().add_closed_range( begin, end );
        RunEdit::check( handle, oracle );
    }
    static void remove_range( handle_t & handle, low_type const begin, low_type const end ) {
        auto oracle{ RunEdit::contents_of( handle ) };
        if ( begin <= end ) { oracle.erase( oracle.lower_bound( begin ), oracle.upper_bound( end ) ); }
        handle.as_run().remove_closed_range( begin, end );
        RunEdit::check( handle, oracle );
    }
};
TYPED_TEST_SUITE( RunEdit, all_policies );

TYPED_TEST( RunEdit, OneValue ) {
    auto handle{ TestFixture::make( { { 10, 20 }, { 22, 30 }, { 40, 40 }, { 60, 70 } } ) };
    EXPECT_FALSE( TestFixture::add   ( handle, 15 ) );   // held: inside a run, and at both of its ends
    EXPECT_FALSE( TestFixture::add   ( handle, 10 ) );
    EXPECT_FALSE( TestFixture::add   ( handle, 20 ) );
    EXPECT_FALSE( TestFixture::remove( handle,  5 ) );   // not held: below, between and above the runs
    EXPECT_FALSE( TestFixture::remove( handle, 21 ) );
    EXPECT_FALSE( TestFixture::remove( handle, 90 ) );
    EXPECT_EQ( handle.count(), 4U );
    EXPECT_TRUE( TestFixture::add   ( handle, 21 ) ); EXPECT_EQ( handle.count(), 3U );   // joins two runs
    EXPECT_TRUE( TestFixture::add   ( handle, 31 ) ); EXPECT_EQ( handle.count(), 3U );   // joins the run below
    EXPECT_TRUE( TestFixture::add   ( handle, 59 ) ); EXPECT_EQ( handle.count(), 3U );   // joins the run above
    EXPECT_TRUE( TestFixture::add   ( handle, 50 ) ); EXPECT_EQ( handle.count(), 4U );   // a run of its own
    EXPECT_TRUE( TestFixture::remove( handle, 25 ) ); EXPECT_EQ( handle.count(), 5U );   // splits a run
    EXPECT_TRUE( TestFixture::remove( handle, 10 ) ); EXPECT_EQ( handle.count(), 5U );   // the first value of a run
    EXPECT_TRUE( TestFixture::remove( handle, 70 ) ); EXPECT_EQ( handle.count(), 5U );   // the last value of a run
    EXPECT_TRUE( TestFixture::remove( handle, 40 ) ); EXPECT_EQ( handle.count(), 4U );   // a whole run
}

TYPED_TEST( RunEdit, TheEndsOfTheDomain ) {
    auto handle{ TestFixture::make( { { 0, 65'535 } } ) };
    EXPECT_FALSE( TestFixture::add   ( handle, 0      ) );
    EXPECT_FALSE( TestFixture::add   ( handle, 65'535 ) );
    EXPECT_TRUE ( TestFixture::remove( handle, 0      ) );
    EXPECT_TRUE ( TestFixture::remove( handle, 65'535 ) );
    EXPECT_FALSE( TestFixture::remove( handle, 65'535 ) );
    EXPECT_EQ( handle.count(), 1U );
    EXPECT_TRUE ( TestFixture::add   ( handle, 65'535 ) );
    EXPECT_TRUE ( TestFixture::add   ( handle, 0      ) );
    EXPECT_EQ( handle.count(), 1U );
    TestFixture::remove_range( handle, 0, 65'535 );
    EXPECT_EQ( handle.count(), 0U );
    EXPECT_FALSE( TestFixture::remove( handle, 3 ) );
    EXPECT_TRUE ( TestFixture::add   ( handle, 65'535 ) );
    TestFixture::add_range( handle, 0, 65'535 );
    EXPECT_EQ( handle.count(), 1U );
}

TYPED_TEST( RunEdit, OneValueAllocatesNothingWhileThereIsRoom ) {
    auto handle{ TestFixture::make( { { 10, 20 }, { 40, 50 }, { 60, 70 } } ) };
    handle.as_run().runs.reserve( 40 );
    auto changed{ 0U };
    auto const allocations{ kernel_test::alloc_fault::allocations_during( [ & ] {
        auto runs{ handle.as_run() };
        changed += runs.add   (  30 );
        changed += runs.remove(  45 );
        changed += runs.add   (  45 );
        changed += runs.remove(  30 );
        changed += runs.add   (  15 );
        changed += runs.remove( 100 );
    } ) };
    EXPECT_EQ( changed, 4U );
    EXPECT_EQ( allocations, 0U );
}

TYPED_TEST( RunEdit, ARangeAllocatesNothingWhileThereIsRoom ) {
    ranges_t ranges;
    for ( low_type begin{ 0 }; ranges.size() < 40; begin += 4 ) { ranges.emplace_back( begin, static_cast<low_type>( begin + 1 ) ); }
    auto handle{ TestFixture::make( ranges ) };
    handle.as_run().runs.reserve( 41 );
    auto const allocations{ kernel_test::alloc_fault::allocations_during( [ & ] {
        auto runs{ handle.as_run() };
        runs.add_closed_range   ( 200, 210 );   // a run of its own
        runs.add_closed_range   (   2,  21 );   // joins the first six
        runs.remove_closed_range(   8,   9 );   // cuts the joined one in two
        runs.remove_closed_range(  40,  63 );   // drops six
    } ) };
    EXPECT_EQ( allocations, 0U );
    EXPECT_EQ( handle.count(), 31U );
    EXPECT_EQ( handle.cardinality(), 80U + 11U + 10U - 2U - 12U );
}

TYPED_TEST( RunEdit, OfACopyLeavesTheOriginalAlone ) {
    ranges_t ranges;
    for ( low_type begin{ 100 }; ranges.size() < 40; begin += 50 ) { ranges.emplace_back( begin, static_cast<low_type>( begin + 20 ) ); }
    auto const original{ TestFixture::make( ranges ) };
    auto const before  { TestFixture::contents_of( original ) };
    auto split{ original }; TestFixture::remove( split, 110 );
    auto apart{ original }; TestFixture::add   ( apart, 130 );
    auto alias{ TestFixture::handle_t::make_borrowed_alias( original ) }; TestFixture::remove( alias, 110 );
    TestFixture::check( original, before );
}

TYPED_TEST( RunEdit, MatchesTheOracleOnRandomEdits ) {
    std::mt19937 rng{ 0xED17 };
    for ( std::uint32_t const universe : { 12U, 60U, 700U, 65'536U } ) {
        // At the bottom of the domain, and at its top.
        for ( std::uint32_t const offset : { 0U, 65'536U - universe } ) {
            auto handle{ TestFixture::make( {} ) };
            auto const draw{ [ & ] { return static_cast<low_type>( offset + rng() % universe ); } };
            for ( int step{ 0 }; step < 600; ++step ) {
                auto const value{ draw() };
                auto const other{ rng() % 8 == 0 ? draw() : static_cast<low_type>( std::min<std::uint32_t>( 65'535U, value + rng() % 9 ) ) };   // now and then below `value`
                switch ( rng() % 6 ) {
                    case 0: case 1: TestFixture::add         ( handle, value        ); break;
                    case 2: case 3: TestFixture::remove      ( handle, value        ); break;
                    case 4        : TestFixture::add_range   ( handle, value, other ); break;
                    default       : TestFixture::remove_range( handle, value, other ); break;
                }
                if ( ::testing::Test::HasFailure() ) { FAIL() << "universe " << universe << " offset " << offset << " step " << step; }
            }
        }
    }
}

// The container that owns its list of runs ends up with the same runs as one behind a handle.
TEST( RunContainerEdit, OneValueGivesTheRunsOfAHandle ) {
    std::mt19937 rng{ 0xED18 };
    for ( std::uint32_t const universe : { 12U, 700U } ) {
        // At the bottom of the domain, and at its top.
        for ( std::uint32_t const offset : { 0U, 65'536U - universe } ) {
            frsr::roaring::run_container<std::uint32_t> standalone;
            auto handle{ container_handle<layout>::make_run() };
            for ( int step{ 0 }; step < 3'000; ++step ) {
                auto const value{ static_cast<low_type>( offset + rng() % universe ) };
                // More adds than removals at first, then the other way round.
                if ( rng() % 4 < ( step < 1'500 ? 3U : 1U ) ) { ASSERT_EQ( standalone.add   ( value ), handle.as_run().add   ( value ) ) << step; }
                else                                          { ASSERT_EQ( standalone.remove( value ), handle.as_run().remove( value ) ) << step; }
                auto const runs{ std::as_const( handle ).as_run().runs };
                ASSERT_TRUE( std::ranges::equal( standalone.runs, runs, []( auto const & a, auto const & b ) { return a.begin == b.begin && a.end == b.end; } ) ) << step;
                ASSERT_EQ( standalone.size(), handle.cardinality() ) << step;
            }
        }
    }
}

TEST( RunContainerEdit, ARangeGivesTheRunsOfAHandle ) {
    std::mt19937 rng{ 0xED19 };
    for ( std::uint32_t const universe : { 60U, 2'000U } ) {
        // At the bottom of the domain, and at its top.
        for ( std::uint32_t const offset : { 0U, 65'536U - universe } ) {
            frsr::roaring::run_container<std::uint32_t> standalone;
            auto handle{ container_handle<layout>::make_run() };
            for ( int step{ 0 }; step < 3'000; ++step ) {
                auto const begin{ static_cast<low_type>( offset + rng() % universe ) };
                auto const end  { static_cast<low_type>( std::min<std::uint32_t>( 65'535U, begin + rng() % 20 ) ) };
                if ( rng() % 2 == 0 ) { standalone.add_closed_range   ( begin, end ); handle.as_run().add_closed_range   ( begin, end ); }
                else                  { standalone.remove_closed_range( begin, end ); handle.as_run().remove_closed_range( begin, end ); }
                auto const runs{ std::as_const( handle ).as_run().runs };
                ASSERT_TRUE( std::ranges::equal( standalone.runs, runs, []( run<low_type> const & a, run<low_type> const & b ) { return a.begin == b.begin && a.end == b.end; } ) ) << step;
                ASSERT_EQ( standalone.size(), handle.cardinality() ) << step;
            }
        }
    }
}

} // namespace
