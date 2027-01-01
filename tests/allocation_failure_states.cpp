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
#include <array>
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
    bitmap_of<std::uint32_t, fr::cow_value_semantics>,
    bitmap_of<std::uint32_t, fr::cow_atomic_refcount>,
    bitmap_of<std::uint64_t, fr::cow_value_semantics>,
    bitmap_of<std::uint64_t, fr::cow_atomic_refcount>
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
        { "add_many_sorted, an array past its limit", []( all & b ) { self::spread( b.target, 0, 4'000, 10 ); },
          []( all & b ) {
              std::vector<typename TypeParam::key_type> keys;
              for ( typename TypeParam::key_type i{ 0 }; i < 300; ++i ) { keys.push_back( i * 10 + 5 ); }
              b.target.add_many_sorted( keys );
          }, all_it_held },
        // An array built from 2,500 values at once and grown by one add() has room for the 1,600 of the union.
        { "|=, an array with room for more than its limit",
          []( all & b ) {
              std::vector<typename TypeParam::key_type> keys;
              for ( typename TypeParam::key_type i{ 0 }; i < 2'500; ++i ) { keys.push_back( i * 2 ); }
              b.target.add_many_sorted( keys );
              std::ignore = b.target.add( 5'000 );
              for ( typename TypeParam::key_type i{ 0 }; i < 1'600; ++i ) { std::ignore = b.first.add( i * 2 + 1 ); }
          },
          []( all & b ) { b.target |= b.first; }, all_it_held },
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
        // the two below edit an array where it is: its growth and the copy it shares are what can fail
        { "add_closed_range, array that stays one",    array, []( all & b ) { b.target.add_closed_range( 10, 2'000 ); }, all_it_held },
        { "add_closed_range, array a copy shares",     []( all & b ) { self::spread( b.target, 0, 300, 100 ); b.first = b.target; }, []( all & b ) { b.target.add_closed_range( 10, 2'000 ); }, all_it_held },
        { "add_closed_range, runs",        runs  , []( all & b ) { b.target.add_closed_range( 20'000, 20'100 ); }, all_it_held },
        { "add_closed_range, bitset",      bitset, []( all & b ) { b.target.add_closed_range( 1'000, 50'000 ); }, all_it_held },
        { "add_closed_range, new chunks",  array , []( all & b ) { b.target.add_closed_range( 5 * 65'536, 9 * 65'536 + 5 ); }, all_it_held },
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

TYPED_TEST( AllocationFailureStates, OneValueOpensARun ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    using self = TestFixture;
    using all  = typename self::bitmaps;
    using enum keeps;
    auto const runs  { []( all & b ) { self::blocks( b.target, 0, 10, 100, 500 ); b.target.optimize(); } };
    auto const shared{ []( all & b ) { self::blocks( b.target, 0, 10, 100, 500 ); b.target.optimize(); b.first = b.target; } };
    typename self::scenario const scenarios[]{
        { "add, between two runs",                 runs  , []( all & b ) { std::ignore = b.target.add   ( 1'300 ); }, all_it_held       },
        { "add, between two runs a copy shares",   shared, []( all & b ) { std::ignore = b.target.add   ( 1'300 ); }, all_it_held       },
        { "remove, inside a run",                  runs  , []( all & b ) { std::ignore = b.target.remove( 1'050 ); }, only_what_it_held },
        { "remove, inside a run a copy shares",    shared, []( all & b ) { std::ignore = b.target.remove( 1'050 ); }, only_what_it_held },
    };
    self::check( scenarios );
}

// An add or remove of a range that cannot allocate what its result needs leaves the bitmap as it was. The change of form
// it makes on the side only saves space: when that allocation fails the call succeeds and the container keeps its form.
TYPED_TEST( AllocationFailureStates, ARangeLeavesOutTheChangeOfFormItCannotAllocate ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    using self = TestFixture;
    using handle_type = typename self::handle_type;

    struct scenario {
        char const *                       name;
        std::function<void( TypeParam & )> make;
        std::function<void( TypeParam & )> run;
    };
    auto const short_runs{ []( TypeParam & b ) { self::blocks( b, 0, 100, 20, 40 ); } };   // 2,000 values, an array
    scenario const scenarios[]{
        { "remove, an array that turns into runs", short_runs, []( TypeParam & b ) { b.remove_closed_range( 0, 9 ); } },
        { "add, an array that turns into runs"   , short_runs, []( TypeParam & b ) { b.add_closed_range( 4'000, 4'999 ); } },
        { "remove, runs that turn into an array",
          []( TypeParam & b ) {
              self::blocks( b, 0, 1, 1'000, 1'000 );
              for ( typename TypeParam::key_type i{ 0 }; i < 200; ++i ) { std::ignore = b.add( 2'000 + i * 10 ); }
              b.optimize();
          },
          []( TypeParam & b ) { b.remove_closed_range( 0, 998 ); } },
        { "add, runs that turn into a bitset",
          []( TypeParam & b ) { self::blocks( b, 0, 2'047, 3, 8 ); b.optimize(); },
          []( TypeParam & b ) { b.add_closed_range( 60'000, 60'000 ); } },
    };
    auto const form_of{ []( TypeParam const & b ) {
        auto const statistics{ b.statistics() };
        return std::array{ statistics.array_containers, statistics.run_containers, statistics.bitset_containers };
    } };
    for ( auto const & [ name, make, run ] : scenarios ) {
        TypeParam done;
        make( done );
        auto const form_before{ form_of( done ) };
        run( done );
        auto const form_after{ form_of( done ) };
        ASSERT_NE( form_before, form_after ) << name;

        std::uint32_t left_out{ 0 };
        for ( std::uint32_t fail_at{ 1 }; fail_at < 50; ++fail_at ) {
            TypeParam target;
            make( target );
            auto const held{ self::keys_of( target ) };
            std::vector<handle_type> blocks_taken;   // as in check(): a kept word block would be had without allocating
            for ( int i{ 0 }; i < 16; ++i ) { blocks_taken.push_back( handle_type::make_bitset_zeroed() ); }
            bool threw{ false };
            alloc_fault::counter = 0;
            try {
                alloc_fault::armed const armed{ fail_at };
                run( target );
            } catch ( std::bad_alloc const & ) {
                threw = true;
            }
            bool const failed{ alloc_fault::counter >= fail_at };
            alloc_fault::counter = 0;
            auto const what{ std::string{ name } + ", failing allocation " + std::to_string( fail_at ) };
            self::expect_valid( target, what );
            EXPECT_EQ( self::keys_of( target ), threw ? held : self::keys_of( done ) ) << what;
            EXPECT_EQ( form_of( target ), failed ? form_before : form_after ) << what;
            left_out += failed && !threw;
            if ( !failed ) { break; }
        }
        EXPECT_NE( left_out, 0U ) << name;
    }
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

// The result of a materializing operation is a bitmap like any other: the chunks it already holds are counted. The operands
// have the pairs of containers that are combined by kernels of their own, runs against a bitset in each of its three forms among them.
TYPED_TEST( AllocationFailureStates, AResultIsCounted ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    using self = TestFixture;
    using all  = typename self::bitmaps;
    using enum keeps;
    auto const operands{ []( all & b ) {
        self::spread( b.first , 0, 300, 7 );       self::spread( b.second, 0, 300, 5 );
        self::spread( b.first , 1, 5'000, 7 );     self::spread( b.second, 1, 5'000, 9 );
        self::spread( b.first , 2, 300, 7 );       self::spread( b.second, 3, 300, 7 );
        self::blocks( b.first , 4, 2, 20'000, 30'000 );  self::spread( b.second, 4, 20'000, 3 );   // few runs
        self::blocks( b.first , 5, 300, 60, 200 );       self::spread( b.second, 5, 20'000, 3 );   // many
        self::blocks( b.first , 6, 3, 21'000, 21'500 );  self::spread( b.second, 6, 20'000, 3 );   // nearly the whole chunk
        self::spread( b.first , 7, 300, 7 );       self::spread( b.second, 7, 300, 7 );
        b.first.optimize();
    } };
    auto const with_used_result{ [ operands ]( all & b ) {
        operands( b );
        for ( typename TypeParam::key_type chunk{ 0 }; chunk < 3; ++chunk ) { self::spread( b.result, chunk, 300, 7 ); }
    } };
    typename self::scenario const scenarios[]{
        { "union_into",                        operands,         []( all & b ) { b.first.union_into     ( b.second, b.result ); }, neither },
        { "difference_into",                   operands,         []( all & b ) { b.first.difference_into( b.second, b.result ); }, neither },
        { "difference_into, the other way",    operands,         []( all & b ) { b.second.difference_into( b.first, b.result ); }, neither },
        { "xor_into",                          operands,         []( all & b ) { b.first.xor_into       ( b.second, b.result ); }, neither },
        { "intersect_into",                    operands,         []( all & b ) { b.first.intersect_into ( b.second, b.result ); }, neither },
        { "intersect_into, the other way",     operands,         []( all & b ) { b.second.intersect_into( b.first, b.result ); }, neither },
        { "union_into a used result",          with_used_result, []( all & b ) { b.first.union_into     ( b.second, b.result ); }, neither },
        { "difference_into a used result",     with_used_result, []( all & b ) { b.first.difference_into( b.second, b.result ); }, neither },
        { "xor_into a used result",            with_used_result, []( all & b ) { b.first.xor_into       ( b.second, b.result ); }, neither },
        { "intersect_into a used result",      with_used_result, []( all & b ) { b.first.intersect_into ( b.second, b.result ); }, neither },
        { "and_many_into",                     operands,         []( all & b ) { TypeParam const * const both[]{ &b.first, &b.second }; TypeParam::and_many_into( both, b.result ); }, neither },
        { "&, a view",                         operands,         []( all & b ) { b.first.intersect_into ( fr::view_of( b.second ), b.result ); }, neither },
        { "-, a view",                         operands,         []( all & b ) { b.first.difference_into( fr::view_of( b.second ), b.result ); }, neither },
        { "&=",                                []( all & b ) { self::spread( b.target, 0, 5'000, 7 ); self::spread( b.first, 0, 5'000, 9 ); }, []( all & b ) { TypeParam shared{ b.target }; shared &= b.first; b.target &= b.first; b.target = shared; }, only_what_it_held },
    };
    self::check( scenarios );
}

// The table of a wide chunk key allocates as chunks are appended to it, whatever its payloads do: here a result gets enough
// chunks of one pair of kinds, or chunks that only one side holds, for one of those allocations to fail at each append.
TYPED_TEST( AllocationFailureStates, AResultOfManyChunksIsCounted ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    using self     = TestFixture;
    using all      = typename self::bitmaps;
    using key_type = typename TypeParam::key_type;
    using enum keeps;
    constexpr key_type chunks{ 20 };
    enum class kind { array, bitset, run };
    auto const with_chunks{ [ = ]( kind const of, key_type const first_chunk, key_type const step, bool const right ) {
        TypeParam bitmap;
        for ( key_type i{ 0 }; i < chunks; ++i ) {
            auto const chunk{ first_chunk + i * step };
            switch ( of ) {
                case kind::array : self::spread( bitmap, chunk, 300, right ? 193 : 211 ); break;
                case kind::bitset: self::spread( bitmap, chunk, 5'000, right ? 9 : 7 ); break;
                case kind::run   : self::blocks( bitmap, chunk, 3, 1'000, right ? 15'000 : 20'000 ); break;
            }
        }
        bitmap.optimize();
        return bitmap;
    } };
    auto const check_results_of{ []( std::string const & what, TypeParam const & left, TypeParam const & right, bool const intersect ) {
        auto const operands{ [ & ]( all & b ) { b.first = left; b.second = right; } };
        std::string const names[]{ "union_into, " + what, "difference_into, " + what, "xor_into, " + what, "intersect_into, " + what };
        typename self::scenario const scenarios[]{
            { names[ 0 ].c_str(), operands, []( all & b ) { b.first.union_into     ( b.second, b.result ); }, neither },
            { names[ 1 ].c_str(), operands, []( all & b ) { b.first.difference_into( b.second, b.result ); }, neither },
            { names[ 2 ].c_str(), operands, []( all & b ) { b.first.xor_into       ( b.second, b.result ); }, neither },
            { names[ 3 ].c_str(), operands, []( all & b ) { b.first.intersect_into ( b.second, b.result ); }, neither },
        };
        self::check( std::span{ scenarios }.first( intersect ? 4 : 3 ) );
    } };
    std::pair<kind, char const *> const kinds[]{ { kind::array, "array" }, { kind::bitset, "bitset" }, { kind::run, "run" } };
    for ( auto const & [ left, left_name ] : kinds ) {
        for ( auto const & [ right, right_name ] : kinds ) {
            check_results_of( std::string{ left_name } + " and " + right_name, with_chunks( left, 0, 1, false ), with_chunks( right, 0, 1, true ), true );
        }
    }
    auto const even{ with_chunks( kind::array, 0, 2, false ) };
    auto const odd { with_chunks( kind::array, 1, 2, true  ) };
    auto const past{ with_chunks( kind::array, 2 * chunks, 1, true ) };
    check_results_of( "chunks of one side only",  even, odd,  false );
    check_results_of( "chunks past the other's",  even, past, false );
    check_results_of( "chunks past the other's, on the left", past, even, false );
}

// Chunks with something in common after chunks with nothing: a result takes over the payload of an empty one before it, or
// not, and an allocation fails while such a payload is held.
TYPED_TEST( AllocationFailureStates, AnIntersectionWithEmptyChunksIsCounted ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    using self     = TestFixture;
    using all      = typename self::bitmaps;
    using key_type = typename TypeParam::key_type;
    using enum keeps;
    auto const side{ []( bool const right ) {
        TypeParam bitmap;
        for ( key_type chunk{ 0 }; chunk < 12; ++chunk ) {
            auto const     first{ chunk * 65'536 + ( right && chunk % 3 != 2 ? 20 : 0 ) };   // every third chunk is in both
            key_type const count{ chunk % 4 == 0 ? 500U : 60U };
            key_type const width{ chunk % 2 == 0 ? 1U : 12U };                               // arrays and runs
            for ( key_type i{ 0 }; i < count; ++i ) {
                bitmap.add_closed_range( static_cast<key_type>( first + i * 40 ), static_cast<key_type>( first + i * 40 + width - 1 ) );
            }
        }
        bitmap.optimize();
        return bitmap;
    } };
    auto const left { side( false ) };
    auto const right{ side( true  ) };
    typename self::scenario const scenarios[]{
        { "intersect_into",       [ & ]( all & b ) { b.first = left; b.second = right; }, []( all & b ) { b.first.intersect_into( b.second, b.result ); }, neither },
        { "&= of a shared chunk", [ & ]( all & b ) { b.target = left; b.first = right; }, []( all & b ) { TypeParam const holder{ b.target }; b.target &= b.first; }, only_what_it_held },
    };
    self::check( scenarios );
    EXPECT_EQ( ( left & right ).size(), ( left.size() + right.size() - ( left | right ).size() ) );
}

TYPED_TEST( AllocationFailureStates, ABatchIsCounted ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    using self     = TestFixture;
    using all      = typename self::bitmaps;
    using key_type = typename TypeParam::key_type;
    using enum keeps;
    auto const nothing{ []( all & ) {} };
    typename self::scenario const scenarios[]{
        { "add_many, a bitset in a new chunk", nothing, []( all & b ) {
              std::vector<key_type> keys;
              for ( key_type i{ 0 }; i < 5'000; ++i ) { keys.push_back( i * 10 ); }
              b.target.add_many( keys );
          }, all_it_held },
        { "add_many, runs in a new chunk", nothing, []( all & b ) {
              std::vector<key_type> keys;
              for ( key_type i{ 0 }; i < 5'000; ++i ) { keys.push_back( i ); }
              b.target.add_many( keys );
          }, all_it_held },
        { "add_many of a view", nothing, []( all & b ) {
              b.target.add_many( std::views::iota( 0, 5'000 ) | std::views::transform( []( int const i ) { return static_cast<key_type>( i * 10 ); } ) );
          }, all_it_held },
    };
    self::check( scenarios );
}

// The chunks of a lazy union that a repair got to have their counts when it fails, the others do not: the size stays
// deferred, so that the next operation that needs it counts them all.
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
        b.target.add_many_sorted( std::span{ expected }.first( 1 ) );   // held already
        self::expect_valid( b.target, "failing allocation " + std::to_string( fail_at ) );
        EXPECT_EQ( self::keys_of( b.target ), expected ) << fail_at;
        if ( !threw ) { break; }
        ++failures;
    }
    EXPECT_NE( failures, 0U );
}

// A bitmap that is to borrow the containers of an image and cannot is left empty.
TYPED_TEST( AllocationFailureStates, ABorrowThatFailsLeavesNothing ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    using self = TestFixture;
    using all  = typename self::bitmaps;
    TypeParam source;
    for ( typename TypeParam::key_type chunk{ 0 }; chunk < 40; ++chunk ) { self::spread( source, chunk, 30, 7 ); }
    std::vector<std::uint64_t> image( source.frozen_size_bytes() / 8 + 1 );
    auto const bytes{ std::as_writable_bytes( std::span{ image } ).first( source.frozen_size_bytes() ) };
    ASSERT_EQ( source.frozen_serialize( bytes ), bytes.size() );
    auto const view{ TypeParam::frozen_view_from( bytes ) };
    ASSERT_TRUE( static_cast<bool>( view ) );
    typename self::scenario const scenarios[]{
        { "borrow_into", []( all & b ) { self::spread( b.target, 0, 300, 7 ); }, [ & ]( all & b ) { view.borrow_into( b.target ); }, keeps::neither },
    };
    self::check( scenarios );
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

// A bulk_context is used again after an add through it failed: the adds that follow write the bitmap's own containers and
// not one that a copy still shares.
TYPED_TEST( AllocationFailureStates, ABulkContextWhoseAddFailedLeavesTheCopyAlone ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    using self        = TestFixture;
    using key_type    = typename TypeParam::key_type;
    using handle_type = typename self::handle_type;
    std::pair<char const *, std::function<void( TypeParam & )>> const forms[]{
        { "an array", []( TypeParam & b ) { self::spread( b, 0, 300, 7 ); } },
        { "runs"    , []( TypeParam & b ) { self::blocks( b, 0, 10, 100, 500 ); b.optimize(); } },
        { "a bitset", []( TypeParam & b ) { self::spread( b, 0, 5'000, 7 ); } },
    };
    constexpr key_type absent[]{ 100, 311 };   // in no form; 100 extends the run 0..99 where it is, so no new block hides the write
    for ( auto const & [ name, make ] : forms ) {
        std::uint32_t failures{ 0 };
        for ( std::uint32_t fail_at{ 1 }; fail_at < 50; ++fail_at ) {
            TypeParam target;
            make( target );
            TypeParam const copy{ target };
            auto const held{ self::keys_of( copy ) };
            std::vector<handle_type> blocks_taken;   // as in check(): a kept word block would be had without allocating
            for ( int i{ 0 }; i < 16; ++i ) { blocks_taken.push_back( handle_type::make_bitset_zeroed() ); }
            typename TypeParam::bulk_context context;
            bool threw{ false };
            alloc_fault::counter = 0;
            try {
                alloc_fault::armed const armed{ fail_at };
                std::ignore = target.add_bulk( context, absent[ 0 ] );
            } catch ( std::bad_alloc const & ) {
                threw = true;
            }
            alloc_fault::counter = 0;
            if ( !threw ) { break; }
            ++failures;
            auto const what{ std::string{ name } + ", failing allocation " + std::to_string( fail_at ) };
            for ( auto const key : absent ) { EXPECT_TRUE( target.add_bulk( context, key ) ) << what; }
            self::expect_valid( target, what );
            self::expect_valid( copy, what + ", the copy" );
            EXPECT_EQ( self::keys_of( copy ), held ) << what;
            auto expected{ held };
            expected.insert( expected.end(), std::begin( absent ), std::end( absent ) );
            std::ranges::sort( expected );
            EXPECT_EQ( self::keys_of( target ), expected ) << what;
        }
        if ( TypeParam::cow_policy::refcounted ) { EXPECT_NE( failures, 0U ) << name << ": the add allocates nothing"; }
    }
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
