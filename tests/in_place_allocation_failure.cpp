// An in-place set operation whose allocation fails leaves its left side valid (README, Exceptions): the walk over it
// yields size() keys, it validates, and it holds no key that neither side held. A union keeps every key it held, an
// intersection or a difference holds none it did not hold. Each operation is failed at each of its allocations in
// turn, for every copy-on-write policy and key width, on a left side of a few chunks (a union merges the tables) and
// of many (a union looks the operand's chunks up one at a time).

#include "allocation_fault.hpp"

#include "bitmap_definitions.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <new>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fr = frsr::roaring;
namespace alloc_fault = fr::kernel_test::alloc_fault;

template <typename Key, typename Cow>
using bitmap_of = fr::bitmap<Key, fr::default_container_set<Key>, Cow>;

template <typename Bitmap>
class InPlaceAllocationFailure : public ::testing::Test {};

using policies = ::testing::Types<
    bitmap_of<std::uint32_t, fr::detail::cow_value_semantics>,
    bitmap_of<std::uint32_t, fr::detail::cow_atomic_refcount>,
    bitmap_of<std::uint32_t, fr::detail::cow_unsynchronized_refcount>,
    bitmap_of<std::uint64_t, fr::detail::cow_value_semantics>,
    bitmap_of<std::uint64_t, fr::detail::cow_atomic_refcount>,
    bitmap_of<std::uint64_t, fr::detail::cow_unsynchronized_refcount>
>;
TYPED_TEST_SUITE( InPlaceAllocationFailure, policies );

// An array, a bitset and a run container, and a small array past a gap; `extra_chunks` more small arrays past the
// chunks of the right side.
template <typename Bitmap>
[[nodiscard]] Bitmap make_left( std::uint32_t const extra_chunks ) {
    Bitmap bitmap;
    for ( std::uint32_t i{ 0 }; i < 11; ++i ) {
        std::ignore = bitmap.add( i * 7 );
    }
    for ( std::uint32_t i{ 0 }; i < 5'000; ++i ) {
        std::ignore = bitmap.add( 65'536 + i * 3 );
    }
    // below the array limit: what an array takes out of it is an array again, whose allocation can fail
    bitmap.add_closed_range( 2 * 65'536 + 100, 2 * 65'536 + 3'000 );
    bitmap.optimize();
    for ( std::uint32_t i{ 0 }; i < 20; ++i ) {
        std::ignore = bitmap.add( 5 * 65'536 + i * 11 );
    }
    for ( std::uint32_t chunk{ 0 }; chunk < extra_chunks; ++chunk ) {
        for ( std::uint32_t i{ 0 }; i < 3; ++i ) {
            std::ignore = bitmap.add( ( 16 + chunk ) * 65'536 + i * 13 );
        }
    }
    return bitmap;
}

// Keys in chunks the left side holds (an array, the bitset, the run) and in chunks it does not (between and after).
template <typename Bitmap>
[[nodiscard]] Bitmap make_right() {
    Bitmap bitmap;
    for ( std::uint32_t i{ 0 }; i < 300; ++i ) {
        std::ignore = bitmap.add( i * 5 );
        std::ignore = bitmap.add( 65'536 + i * 4 );
        std::ignore = bitmap.add( 2 * 65'536 + 50 + i * 9 );
        std::ignore = bitmap.add( 3 * 65'536 + i * 5 );
        std::ignore = bitmap.add( 9 * 65'536 + i * 5 );
    }
    return bitmap;
}

template <typename Bitmap>
[[nodiscard]] std::set<typename Bitmap::key_type> keys_of( Bitmap const & bitmap ) {
    std::set<typename Bitmap::key_type> keys;
    for ( auto const value : bitmap ) {
        keys.insert( value );
    }
    return keys;
}

enum class bound { superset_of_left, subset_of_left, none };

template <typename Bitmap>
struct operation {
    std::string name;
    bound limit;
    std::function<void( Bitmap & )> apply;
};

// Fails each operation at its first, second, ... allocation until one runs through, and checks what is left of `left`.
// The operation is applied to `make_target()`, a copy of `left` (or `left` built anew, so that nothing else holds its payloads).
template <typename Bitmap, typename MakeTarget>
void check_failures_of( Bitmap const & left, Bitmap const & right, std::span<operation<Bitmap> const> const operations, MakeTarget const & make_target ) {
    auto const left_keys{ keys_of( left ) };
    auto both{ left_keys };
    for ( auto const key : right ) {
        both.insert( key );
    }
    for ( auto const & [ name, limit, apply ] : operations ) {
        bool failed_any{ false };
        for ( std::uint32_t fail_at{ 1 }; fail_at < 200; ++fail_at ) {
            Bitmap target{ make_target() };
            bool threw{ false };
            alloc_fault::counter = 0;
            try {
                alloc_fault::armed const armed{ fail_at };
                apply( target );
            } catch ( std::bad_alloc const & ) {
                threw = true;
            }
            alloc_fault::counter = 0;
            failed_any |= threw;
            auto const invalid{ target.validate() };
            EXPECT_EQ( invalid, nullptr ) << name << " failing allocation " << fail_at << ": " << ( invalid != nullptr ? invalid : "" );
            auto const keys{ keys_of( target ) };
            EXPECT_EQ( keys.size(), target.size() ) << name << " failing allocation " << fail_at;
            EXPECT_TRUE( std::ranges::includes( both, keys ) ) << name << " failing allocation " << fail_at;
            if ( limit == bound::superset_of_left ) {
                EXPECT_TRUE( std::ranges::includes( keys, left_keys ) ) << name << " failing allocation " << fail_at;
            }
            if ( limit == bound::subset_of_left ) {
                EXPECT_TRUE( std::ranges::includes( left_keys, keys ) ) << name << " failing allocation " << fail_at;
            }
            EXPECT_EQ( keys_of( left ), left_keys ) << name;
            if ( !threw ) {
                break;
            }
        }
        EXPECT_TRUE( failed_any ) << name;
    }
}

template <typename Bitmap>
void check_failures( Bitmap const & left, Bitmap const & right, std::span<operation<Bitmap> const> const operations ) {
    check_failures_of<Bitmap>( left, right, operations, [ & ] { return left; } );
}

TYPED_TEST( InPlaceAllocationFailure, LeavesTheLeftSideValid ) {
    using bitmap = TypeParam;
    using key_type = typename bitmap::key_type;
    if constexpr ( frsr::roaring::detail::allocation_failure_terminates ) {
        GTEST_SKIP() << "an allocation failure terminates in this build";
    }
#if !FRSR_TESTS_COUNT_ALLOCATIONS
    GTEST_SKIP() << "allocations cannot be made to fail in this build";
#else
    auto const right{ make_right<bitmap>() };
    auto const right_keys{ right.to_vector() };
    std::vector<key_type> const right_values( right_keys.begin(), right_keys.end() );
    std::vector<operation<bitmap>> const operations{
        { "|=",                  bound::superset_of_left, [ & ]( bitmap & b ) { b |= right; } },
        { "&=",                  bound::subset_of_left,   [ & ]( bitmap & b ) { b &= right; } },
        { "-=",                  bound::subset_of_left,   [ & ]( bitmap & b ) { b -= right; } },
        { "^=",                  bound::none,             [ & ]( bitmap & b ) { b ^= right; } },
        { "or_with( keys )",     bound::superset_of_left, [ & ]( bitmap & b ) { b.or_with( std::span{ right_values } ); } },
        { "and_with( keys )",    bound::subset_of_left,   [ & ]( bitmap & b ) { b.and_with( std::span{ right_values } ); } },
        { "andnot_with( keys )", bound::subset_of_left,   [ & ]( bitmap & b ) { b.andnot_with( std::span{ right_values } ); } },
        { "xor_with( keys )",    bound::none,             [ & ]( bitmap & b ) { b.xor_with( std::span{ right_values } ); } },
        { "add_many_sorted",     bound::superset_of_left, [ & ]( bitmap & b ) { b.add_many_sorted( right_values ); } },
        { "remove_many_sorted",  bound::subset_of_left,   [ & ]( bitmap & b ) { b.remove_many_sorted( right_values ); } },
    };
    check_failures<bitmap>( make_left<bitmap>( 0 ), right, operations );
    check_failures<bitmap>( make_left<bitmap>( 48 ), right, operations );
#endif
}

// A chunk only the right side has, between two of the left side's, is copied into the middle of the table. A copy that
// fails there must not leave a slot with the bytes of the right side's handle: the left side would then hold keys of
// neither side, or free the right side's payload.
TEST( InPlaceAllocationFailureOfACopy, IntoTheMiddleOfTheTableTakesNothingFromTheRightSide ) {
    // value semantics: a copied chunk is an allocation
    using bitmap = bitmap_of<std::uint32_t, fr::detail::cow_value_semantics>;
    if constexpr ( frsr::roaring::detail::allocation_failure_terminates ) {
        GTEST_SKIP() << "an allocation failure terminates in this build";
    }
#if !FRSR_TESTS_COUNT_ALLOCATIONS
    GTEST_SKIP() << "allocations cannot be made to fail in this build";
#else
    // Built anew for every attempt: three chunks leave room for a fourth in the table, so the insert moves the chunks
    // above it up instead of building a larger table (a copy of the table has no room to spare).
    auto const make_left_of_three{ [] {
        bitmap left;
        for ( std::uint32_t i{ 0 }; i < 64; ++i ) {
            std::ignore = left.add(              i * 3 );
            std::ignore = left.add( 2 * 65'536 + i * 3 );
        }
        for ( std::uint32_t i{ 0 }; i < 1'500; ++i ) {
            std::ignore = left.add( 4 * 65'536 + i * 2 );
        }
        return left;
    } };
    auto const left{ make_left_of_three() };
    bitmap right;
    for ( std::uint32_t i{ 0 }; i < 64; ++i ) {
        std::ignore = right.add( 65'536 + i * 5 );
    }
    // a chunk of both whose union, folded as a bitset, is an array again when the fold is finished (an allocation too)
    for ( std::uint32_t i{ 0 }; i < 1'500; ++i ) {
        std::ignore = right.add( 4 * 65'536 + i * 2 + 1 );
    }
    auto const right_keys{ keys_of( right ) };
    bitmap const * const others[]{ &right };
    std::vector<operation<bitmap>> const operations{
        { "|=",               bound::superset_of_left, [ & ]( bitmap & b ) { b |= right; } },
        { "^=",               bound::none,             [ & ]( bitmap & b ) { b ^= right; } },
        { "or_many_in_place", bound::none,             [ & ]( bitmap & b ) { b.or_many_in_place( others ); } },
        { "xor_many_in_place", bound::none,            [ & ]( bitmap & b ) { b.xor_many_in_place( others ); } },
    };
    check_failures_of<bitmap>( left, right, operations, make_left_of_three );
    EXPECT_EQ( keys_of( right ), right_keys );
#endif
}

// An add that makes a new chunk and fails leaves the bitmap as it was: no empty chunk is left in the table.
TYPED_TEST( InPlaceAllocationFailure, AnAddOfANewChunkLeavesNoEmptyChunk ) {
    using bitmap = TypeParam;
    if constexpr ( frsr::roaring::detail::allocation_failure_terminates ) {
        GTEST_SKIP() << "an allocation failure terminates in this build";
    }
#if !FRSR_TESTS_COUNT_ALLOCATIONS
    GTEST_SKIP() << "allocations cannot be made to fail in this build";
#else
    constexpr auto key{ 12 * 65'536 + 7 };
    for ( auto const & left : { bitmap{}, make_left<bitmap>( 0 ) } ) {
        auto const left_keys{ keys_of( left ) };
        bool failed_any{ false };
        for ( std::uint32_t fail_at{ 1 }; fail_at < 50; ++fail_at ) {
            bitmap target{ left };
            bool threw{ false };
            alloc_fault::counter = 0;
            try {
                alloc_fault::armed const armed{ fail_at };
                std::ignore = target.add( key );
            } catch ( std::bad_alloc const & ) {
                threw = true;
            }
            alloc_fault::counter = 0;
            failed_any |= threw;
            auto const invalid{ target.validate() };
            EXPECT_EQ( invalid, nullptr ) << "failing allocation " << fail_at << ": " << ( invalid != nullptr ? invalid : "" );
            auto expected{ left_keys };
            if ( !threw ) {
                expected.insert( key );
            }
            EXPECT_EQ( keys_of( target ), expected ) << "failing allocation " << fail_at;
            EXPECT_EQ( target.size(), expected.size() ) << "failing allocation " << fail_at;
            if ( !threw ) {
                break;
            }
        }
        EXPECT_TRUE( failed_any || !left.empty() );
    }
#endif
}

// Three bitset chunks that the right side takes below the array limit (each becomes an array), a bitset chunk that stays
// a bitset, and an array; `extra_chunks` more small arrays after them.
template <typename Bitmap>
[[nodiscard]] Bitmap make_dense_left( std::uint32_t const extra_chunks ) {
    Bitmap bitmap;
    for ( std::uint32_t chunk{ 0 }; chunk < 3; ++chunk ) {
        for ( std::uint32_t i{ 0 }; i < 4'600; ++i ) {
            std::ignore = bitmap.add( chunk * 65'536 + i * 14 );
        }
    }
    for ( std::uint32_t i{ 0 }; i < 40'000; ++i ) {
        std::ignore = bitmap.add( 3 * 65'536 + i );
    }
    for ( std::uint32_t i{ 0 }; i < 20; ++i ) {
        std::ignore = bitmap.add( 5 * 65'536 + i * 11 );
    }
    for ( std::uint32_t chunk{ 0 }; chunk < extra_chunks; ++chunk ) {
        for ( std::uint32_t i{ 0 }; i < 3; ++i ) {
            std::ignore = bitmap.add( ( 16 + chunk ) * 65'536 + i * 13 );
        }
    }
    return bitmap;
}

// The same chunks as run containers that clear most of the first three and a part of the fourth, and a run chunk the left
// side lacks.
template <typename Bitmap>
[[nodiscard]] Bitmap make_dense_right_runs() {
    Bitmap bitmap;
    for ( std::uint32_t chunk{ 0 }; chunk < 3; ++chunk ) {
        bitmap.add_closed_range( chunk * 65'536, chunk * 65'536 + 30'000 );
    }
    bitmap.add_closed_range( 3 * 65'536, 3 * 65'536 + 30'000 );
    bitmap.add_closed_range( 4 * 65'536 + 10, 4 * 65'536 + 5'000 );
    bitmap.optimize();
    return bitmap;
}

template <typename Bitmap>
[[nodiscard]] Bitmap make_dense_right_array() {
    Bitmap bitmap;
    for ( std::uint32_t chunk{ 0 }; chunk < 3; ++chunk ) {
        for ( std::uint32_t i{ 0 }; i < 3'000; ++i ) {
            std::ignore = bitmap.add( chunk * 65'536 + i * 14 );
        }
    }
    for ( std::uint32_t i{ 0 }; i < 5'000; ++i ) {
        std::ignore = bitmap.add( 3 * 65'536 + i );
    }
    return bitmap;
}

// A bitset chunk that an in-place difference takes below the array limit has its words cleared before the array that
// replaces it is allocated, so a failure there leaves a bitset that holds fewer values than it did: it must still be
// valid, with the count it holds. Applied to a copy that shares its payloads (the clone happens first) and to a left
// side that nothing else holds (the words are cleared in place).
TYPED_TEST( InPlaceAllocationFailure, ABitsetTakenBelowTheArrayLimitLeavesTheLeftSideValid ) {
    using bitmap = TypeParam;
    if constexpr ( frsr::roaring::detail::allocation_failure_terminates ) {
        GTEST_SKIP() << "an allocation failure terminates in this build";
    }
#if !FRSR_TESTS_COUNT_ALLOCATIONS
    GTEST_SKIP() << "allocations cannot be made to fail in this build";
#else
    auto const right_runs { make_dense_right_runs<bitmap>() };
    auto const right_array{ make_dense_right_array<bitmap>() };
    ASSERT_EQ( right_runs.statistics().run_containers, 5U );
    ASSERT_EQ( right_array.statistics().array_containers, 3U );
    std::vector<operation<bitmap>> const run_operations{
        { "-= runs", bound::subset_of_left, [ & ]( bitmap & b ) { b -= right_runs; } },
    };
    std::vector<operation<bitmap>> const array_operations{
        { "-= array", bound::subset_of_left, [ & ]( bitmap & b ) { b -= right_array; } },
    };
    for ( auto const extra_chunks : { 0U, 48U } ) {
        auto const left{ make_dense_left<bitmap>( extra_chunks ) };
        ASSERT_EQ( left.statistics().bitset_containers, 4U );
        auto const make_unshared{ [ & ] { return make_dense_left<bitmap>( extra_chunks ); } };
        check_failures<bitmap>( left, right_runs, run_operations );
        check_failures<bitmap>( left, right_array, array_operations );
        check_failures_of<bitmap>( left, right_runs, run_operations, make_unshared );
        check_failures_of<bitmap>( left, right_array, array_operations, make_unshared );
    }
#endif
}

} // namespace
