// What an operation leaves behind when an allocation inside it fails (README, Exceptions): every bitmap it touched
// validates, holds size() keys and still shares nothing it should not; an operand holds what it held; an operation that
// only adds, or only changes the form of the containers, loses no key, and one that only removes gains none. Each
// operation is failed at each of its allocations in turn. in_place_allocation_failure.cpp does the same for the set
// operators over larger tables; here every other operation that allocates gets the containers that take it through
// its different paths.

#include "allocation_fault.hpp"

#include "bitmap_definitions.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <new>
#include <ranges>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace fr = frsr::roaring;
namespace alloc_fault = fr::kernel_test::alloc_fault;

template <typename Key, typename Cow>
using bitmap_of = fr::bitmap<Key, fr::default_container_set<Key>, Cow>;

enum class keeps { all_it_held, only_what_it_held, neither };

template <typename Bitmap>
class AllocationFailureStates : public ::testing::Test {
protected:
    using key_type    = typename Bitmap::key_type;
    using handle_type = fr::detail::container_handle<typename Bitmap::layout_type, typename Bitmap::cow_policy>;

    // `target` is what the operation changes, `result` what a materializing one writes.
    struct bitmaps {
        Bitmap target;
        Bitmap first;
        Bitmap second;
        Bitmap result;
    };

    struct scenario {
        char const *                     name;
        std::function<void( bitmaps & )> make;
        std::function<void( bitmaps & )> run;
        keeps                            target_keeps;
    };

    // `count` keys of chunk `chunk`, `step` apart.
    static void spread( Bitmap & bitmap, key_type const chunk, key_type const count, key_type const step ) {
        for ( key_type i{ 0 }; i < count; ++i ) { std::ignore = bitmap.add( chunk * 65'536 + i * step ); }
    }

    // `count` runs of `length` keys, their first keys `step` apart.
    static void blocks( Bitmap & bitmap, key_type const chunk, key_type const count, key_type const length, key_type const step ) {
        for ( key_type i{ 0 }; i < count; ++i ) {
            for ( key_type j{ 0 }; j < length; ++j ) { std::ignore = bitmap.add( chunk * 65'536 + i * step + j ); }
        }
    }

    [[nodiscard]] static std::vector<key_type> keys_of( Bitmap const & bitmap ) {
        std::vector<key_type> keys;
        bitmap.for_each( [ & ]( key_type const key ) { keys.push_back( key ); } );
        return keys;
    }

    static void expect_valid( Bitmap const & bitmap, std::string const & what ) {
        auto const invalid{ bitmap.validate() };
        EXPECT_EQ( invalid, nullptr ) << what << ": " << ( invalid != nullptr ? invalid : "" );
        EXPECT_EQ( keys_of( bitmap ).size(), bitmap.size() ) << what;
    }

    static void check( std::span<scenario const> const scenarios ) {
        for ( auto const & [ name, make, run, target_keeps ] : scenarios ) {
            std::uint32_t failures{ 0 };
            for ( std::uint32_t fail_at{ 1 }; fail_at < 200; ++fail_at ) {
                bitmaps all;
                make( all );
                auto const held  { keys_of( all.target ) };
                auto const first { keys_of( all.first  ) };
                auto const second{ keys_of( all.second ) };
                // A freed word block is kept for the next container that wants one, which then allocates nothing: these
                // take the ones kept.
                std::vector<handle_type> blocks_taken;
                for ( int i{ 0 }; i < 16; ++i ) { blocks_taken.push_back( handle_type::make_bitset_zeroed() ); }
                bool threw{ false };
                alloc_fault::counter = 0;
                try {
                    alloc_fault::armed const armed{ fail_at };
                    run( all );
                } catch ( std::bad_alloc const & ) {
                    threw = true;
                }
                alloc_fault::counter = 0;
                if ( !threw ) { break; }
                ++failures;
                auto const what{ std::string{ name } + ", failing allocation " + std::to_string( fail_at ) };
                expect_valid( all.target, what );
                expect_valid( all.result, what + ", the result" );
                expect_valid( all.first , what + ", an operand" );
                expect_valid( all.second, what + ", an operand" );
                EXPECT_EQ( keys_of( all.first  ), first  ) << what;
                EXPECT_EQ( keys_of( all.second ), second ) << what;
                auto const left{ keys_of( all.target ) };
                if ( target_keeps == keeps::all_it_held       ) { EXPECT_TRUE( std::ranges::includes( left, held ) ) << what; }
                if ( target_keeps == keeps::only_what_it_held ) { EXPECT_TRUE( std::ranges::includes( held, left ) ) << what; }
            }
            EXPECT_NE( failures, 0U ) << name << " allocates nothing";
        }
    }
};

using policies = ::testing::Types<
    bitmap_of<std::uint32_t, fr::detail::cow_value_semantics>,
    bitmap_of<std::uint32_t, fr::detail::cow_atomic_refcount>,
    bitmap_of<std::uint64_t, fr::detail::cow_value_semantics>,
    bitmap_of<std::uint64_t, fr::detail::cow_atomic_refcount>
>;
TYPED_TEST_SUITE( AllocationFailureStates, policies );

TYPED_TEST( AllocationFailureStates, AContainerChangesItsFormOrStaysAsItWas ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    using self = TestFixture;
    using all  = typename self::bitmaps;
    using enum keeps;
    typename self::scenario const scenarios[]{
        { "optimize, arrays to runs", []( all & b ) { self::blocks( b.target, 0, 10, 100, 500 ); self::blocks( b.target, 1, 10, 100, 500 ); }, []( all & b ) { b.target.optimize(); }, all_it_held },
        { "optimize, a bitset to runs", []( all & b ) { self::blocks( b.target, 0, 10, 1'000, 5'000 ); }, []( all & b ) { b.target.optimize(); }, all_it_held },
        { "optimize_keep_bitsets", []( all & b ) { self::blocks( b.target, 0, 10, 100, 500 ); }, []( all & b ) { b.target.optimize_keep_bitsets(); }, all_it_held },
        { "optimize_run_shaped", []( all & b ) { self::blocks( b.target, 0, 10, 100, 500 ); self::blocks( b.target, 1, 10, 1'000, 5'000 ); }, []( all & b ) { b.target.optimize_run_shaped( 8 ); }, all_it_held },
        { "remove_many_sorted, a bitset to an array", []( all & b ) { self::spread( b.target, 0, 4'100, 10 ); },
          []( all & b ) { static constexpr typename TypeParam::key_type gone[]{ 0, 10, 20, 30, 40, 50, 60, 70 }; b.target.remove_many_sorted( gone ); }, only_what_it_held },
    };
    self::check( scenarios );
}

TYPED_TEST( AllocationFailureStates, AClosedRangeIsAppliedToWholeContainers ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    using self = TestFixture;
    using all  = typename self::bitmaps;
    using enum keeps;
    auto const array { []( all & b ) { self::spread( b.target, 0, 300, 100 ); } };
    auto const runs  { []( all & b ) { self::blocks( b.target, 0, 10, 100, 500 ); b.target.optimize(); } };
    auto const bitset{ []( all & b ) { self::spread( b.target, 0, 6'000, 10 ); } };
    auto const nearly_full{ []( all & b ) { self::blocks( b.target, 0, 2'000, 19, 20 ); } };
    typename self::scenario const scenarios[]{
        { "add_closed_range, array",       array , []( all & b ) { b.target.add_closed_range( 10, 5'000 ); }, all_it_held },
        { "add_closed_range, runs",        runs  , []( all & b ) { b.target.add_closed_range( 20'000, 20'100 ); }, all_it_held },
        { "add_closed_range, bitset",      bitset, []( all & b ) { b.target.add_closed_range( 1'000, 50'000 ); }, all_it_held },
        { "add_closed_range, new chunks",  array , []( all & b ) { b.target.add_closed_range( 5 * 65'536, 9 * 65'536 + 5 ); }, all_it_held },
        { "remove_closed_range, array",    []( all & b ) { self::spread( b.target, 0, 3'000, 10 ); }, []( all & b ) { b.target.remove_closed_range( 1'000, 5'000 ); }, only_what_it_held },
        { "remove_closed_range, runs",     runs  , []( all & b ) { b.target.remove_closed_range( 510, 520 ); }, only_what_it_held },
        { "remove_closed_range, bitset",   bitset, []( all & b ) { b.target.remove_closed_range( 1'000, 50'000 ); }, only_what_it_held },
        { "flip_closed_range, array",      array , []( all & b ) { b.target.flip_closed_range( 1'000, 5'000 ); }, neither },
        { "flip_closed_range, runs",       runs  , []( all & b ) { b.target.flip_closed_range( 0, 70'000 ); }, neither },
        // the 2,000 values that the bitset lacks in the range are what remains, as an array
        { "flip_closed_range, bitset to array",     nearly_full, []( all & b ) { b.target.flip_closed_range( 0, 39'999 ); }, neither },
        { "xor_with( key_range ), bitset to array", nearly_full, []( all & b ) { b.target.xor_with( fr::key_range::closed( 0, 39'999 ) ); }, neither },
    };
    self::check( scenarios );
}

TYPED_TEST( AllocationFailureStates, AUnionOfManyIsCounted ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    using self = TestFixture;
    using all  = typename self::bitmaps;
    using enum keeps;
    auto const mixed{ []( all & b ) {
        self::blocks( b.target, 0, 10, 100, 500 );
        b.target.optimize();
        self::spread( b.target, 1, 300, 7 );
        self::spread( b.target, 7, 5, 7 );
        self::spread( b.first , 0, 3'000, 11 );
        self::spread( b.first , 1, 3'000, 9 );
        self::spread( b.first , 5, 100, 9 );
        self::spread( b.second, 0, 3'000, 13 );
        self::spread( b.second, 1, 5'000, 12 );
        self::spread( b.second, 3, 100, 9 );
    } };
    auto const all_runs{ []( all & b ) {
        self::blocks( b.target, 0, 10, 100, 500 ); b.target.optimize();
        self::blocks( b.first , 0, 10, 100, 600 ); b.first .optimize();
        self::blocks( b.second, 0, 10, 100, 700 ); b.second.optimize();
    } };
    typename self::scenario const scenarios[]{
        { "or_many_in_place",         mixed   , []( all & b ) { TypeParam const * const operands[]{ &b.first, &b.second }; b.target.or_many_in_place( operands ); }, all_it_held },
        { "or_many_in_place, runs",   all_runs, []( all & b ) { TypeParam const * const operands[]{ &b.first, &b.second }; b.target.or_many_in_place( operands ); }, all_it_held },
        { "or_many_sorted_in_place",  mixed   , []( all & b ) { TypeParam const * operands[]{ &b.first, &b.second }; b.target.or_many_sorted_in_place( operands ); }, all_it_held },
        { "xor_many_in_place",        mixed   , []( all & b ) { TypeParam const * const operands[]{ &b.first, &b.second }; b.target.xor_many_in_place( operands ); }, neither },
        { "xor_many_in_place, chunks that cancel or shrink",
          []( all & b ) {
              for ( typename TypeParam::key_type chunk{ 0 }; chunk < 3; ++chunk ) {
                  self::spread( b.target, chunk, 5'000, 7 );
                  self::spread( b.first , chunk, chunk == 0 ? 5'000 : 4'990, 7 );
              }
          },
          []( all & b ) { TypeParam const * const operands[]{ &b.first }; b.target.xor_many_in_place( operands ); }, neither },
        { "and_many_sorted_in_place", mixed   , []( all & b ) { TypeParam const * operands[]{ &b.first, &b.second }; b.target.and_many_sorted_in_place( operands ); }, only_what_it_held },
    };
    self::check( scenarios );
}

// A union into a copy, whose chunk table may still be the original's: the first allocation a fold makes then is the one
// that gives the copy a table of its own, and there may be no memory for that, nor for any that follows.
TYPED_TEST( AllocationFailureStates, AUnionOfManyIntoACopyFailsWhileMemoryIsOut ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    using self = TestFixture;
    TypeParam original;
    TypeParam more;
    for ( typename TypeParam::key_type chunk{ 0 }; chunk < 40; ++chunk ) {
        self::spread( original, chunk, 300, 7 );
        self::spread( more    , chunk, 300, 5 );
    }
    auto const held{ self::keys_of( original ) };
    TypeParam copy{ original };
    TypeParam const * const operands[]{ &more };
    alloc_fault::counter = 0;
    {
        alloc_fault::armed const armed{ 1 };
        EXPECT_THROW( copy.or_many_in_place( operands ), std::bad_alloc );
    }
    alloc_fault::counter = 0;
    self::expect_valid( copy, "the copy" );
    self::expect_valid( original, "the original" );
    EXPECT_EQ( self::keys_of( original ), held );
    EXPECT_TRUE( std::ranges::includes( self::keys_of( copy ), held ) );
}

// The chunks of a lazy union that a repair got to have their counts when it fails, the others do not: the size stays
// deferred, so that the next repair counts them all.
TYPED_TEST( AllocationFailureStates, ARepairThatFailedIsDoneAgain ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    using self = TestFixture;
    std::uint32_t failures{ 0 };
    for ( std::uint32_t fail_at{ 1 }; ; ++fail_at ) {
        typename self::bitmaps b;
        for ( typename TypeParam::key_type chunk{ 0 }; chunk < 4; ++chunk ) {
            self::spread( b.target, chunk, 300, 7 );
            self::blocks( b.first, chunk, 3, 100, 5'000 );   // the union is a bitset that the repair makes an array
        }
        b.first.optimize();
        auto const expected{ self::keys_of( b.target | b.first ) };
        b.target.bulk_or_intermediate( b.first, fr::lazy_union_conversion::bitset );
        bool threw{ false };
        alloc_fault::counter = 0;
        try {
            alloc_fault::armed const armed{ fail_at };
            b.target.bulk_or_repair_after_lazy();
        } catch ( std::bad_alloc const & ) {
            threw = true;
        }
        alloc_fault::counter = 0;
        b.target.repair_cardinality();
        self::expect_valid( b.target, "failing allocation " + std::to_string( fail_at ) );
        EXPECT_EQ( self::keys_of( b.target ), expected ) << fail_at;
        if ( !threw ) { break; }
        ++failures;
    }
    EXPECT_NE( failures, 0U );
}

// An assignment of one container to another copies first: when the copy cannot be made the container still owns the
// payload it had, once.
TYPED_TEST( AllocationFailureStates, AContainerSurvivesAFailedAssignment ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    using handle_type = typename TestFixture::handle_type;
    using low_type    = typename TypeParam::low_type;
    std::vector<low_type> few;
    std::vector<low_type> many;
    for ( std::uint32_t i{ 0 }; i < 300; ++i ) {
        many.push_back( static_cast<low_type>( i * 3 ) );
        if ( i < 100 ) { few.push_back( static_cast<low_type>( i * 5 ) ); }
    }
    auto       to  { handle_type::make_array_from_sorted( few  ) };
    auto const from{ handle_type::make_array_from_sorted( many ) };
    bool threw{ false };
    alloc_fault::counter = 0;
    try {
        alloc_fault::armed const armed{ 1 };
        to = from;
    } catch ( std::bad_alloc const & ) {
        threw = true;
    }
    alloc_fault::counter = 0;
    auto const held{ std::as_const( to ).as_array().values };
    EXPECT_TRUE( std::ranges::equal( std::span{ held.data(), held.size() }, threw ? few : many ) );
    EXPECT_FALSE( threw && to.shares_payload_with( from ) );
}

// Clearing a bitmap allocates nothing it cannot do without: when the pool has no room for the payloads they are freed.
TYPED_TEST( AllocationFailureStates, ClearingNeverFails ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    using self = TestFixture;
    typename self::bitmaps b;
    for ( typename TypeParam::key_type chunk{ 0 }; chunk < 20; ++chunk ) { self::spread( b.target, chunk, 300, 7 ); }
    {
        alloc_fault::counter = 0;
        alloc_fault::armed const armed{ 1 };
        b.target.clear_keep_capacity();
    }
    alloc_fault::counter = 0;
    EXPECT_TRUE( b.target.empty() );
    EXPECT_EQ( b.target.validate(), nullptr );
    self::spread( b.target, 3, 300, 7 );
    self::expect_valid( b.target, "a bitmap filled again" );
    EXPECT_EQ( b.target.size(), 300U );
}

// A long table of a wide chunk key is held by a directory that is rebuilt narrower, or given up, as chunks go. That
// only keeps lookups short: a removal goes through where there is no memory for it.
// (Without inline payloads a flip, or a range that ends inside a chunk, allocates the container that it makes: the
// range here takes whole chunks, and there is no flip.)
TYPED_TEST( AllocationFailureStates, AChunkLeavesALongTableWithNoMemoryForItsDirectory ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    if constexpr ( sizeof( typename TypeParam::key_type ) == sizeof( std::uint32_t ) ) {
        GTEST_SKIP() << "taking a chunk out of the table of 32-bit keys allocates nothing";
    }
    using self     = TestFixture;
    using key_type = typename TypeParam::key_type;
    constexpr key_type chunks{ 3'000 };
    std::vector<key_type> all_but_ten;
    for ( key_type chunk{ 0 }; chunk < chunks - 10; ++chunk ) { all_but_ten.push_back( chunk * 65'536 ); }
    std::pair<char const *, std::function<void( TypeParam & )>> const removals[]{
        { "remove",              []( TypeParam & b ) { for ( key_type chunk{ 0 }; chunk < chunks; ++chunk ) { std::ignore = b.remove( chunk * 65'536 ); } } },
        { "remove_many_sorted",  [ & ]( TypeParam & b ) { b.remove_many_sorted( all_but_ten ); } },
        { "remove_closed_range", []( TypeParam & b ) { b.remove_closed_range( 0, ( chunks - 10 ) * 65'536 - 1 ); } },
    };
    for ( auto const & [ name, removal ] : removals ) {
        TypeParam bitmap;
        TypeParam expected;
        for ( key_type chunk{ 0 }; chunk < chunks; ++chunk ) {
            std::ignore = bitmap  .add( chunk * 65'536 );
            std::ignore = expected.add( chunk * 65'536 );
        }
        removal( expected );
        {
            alloc_fault::armed const armed{ 1 };
            EXPECT_NO_THROW( removal( bitmap ) ) << name;
        }
        alloc_fault::counter = 0;
        self::expect_valid( bitmap, name );
        EXPECT_EQ( self::keys_of( bitmap ), self::keys_of( expected ) ) << name;
    }
}

} // namespace
