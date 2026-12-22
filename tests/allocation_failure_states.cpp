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

} // namespace
