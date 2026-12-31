// andnot_many_in_place and and_any_in_place against a plain set of keys: every kind of container on both sides, from no
// operand to thousands, and what the calls promise about the operands, the form of the result and a failed allocation.

#include "allocation_fault.hpp"

#include "bitmap_definitions.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <random>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

namespace fr = frsr::roaring;
namespace alloc_fault = fr::kernel_test::alloc_fault;

template <typename Bitmap>
class UnionOfMany : public ::testing::Test {};

template <typename Key, typename Cow, typename Selection>
using bitmap_of = fr::bitmap<Key, fr::default_container_set<Key>, Cow, Selection>;

// Container sets that lack a kind.
using without_bitsets = fr::bitmap<std::uint32_t, std::variant<fr::array_container<std::uint32_t>, fr::run_container   <std::uint32_t>>, fr::cow_atomic_refcount>;
using without_runs    = fr::bitmap<std::uint32_t, std::variant<fr::array_container<std::uint32_t>, fr::bitset_container<std::uint32_t>>, fr::cow_atomic_refcount>;

using bitmaps = ::testing::Types<
    bitmap_of<std::uint16_t, fr::cow_value_semantics        , fr::run_selection_eager>,
    bitmap_of<std::uint16_t, fr::cow_atomic_refcount        , fr::run_selection_lazy >,
    bitmap_of<std::uint32_t, fr::cow_value_semantics        , fr::run_selection_lazy >,
    bitmap_of<std::uint32_t, fr::cow_value_semantics        , fr::run_selection_eager>,
    bitmap_of<std::uint32_t, fr::cow_atomic_refcount        , fr::run_selection_lazy >,
    bitmap_of<std::uint32_t, fr::cow_atomic_refcount        , fr::run_selection_eager>,
    bitmap_of<std::uint32_t, fr::cow_unsynchronized_refcount, fr::run_selection_lazy >,
    bitmap_of<std::uint64_t, fr::cow_value_semantics        , fr::run_selection_eager>,
    bitmap_of<std::uint64_t, fr::cow_atomic_refcount        , fr::run_selection_lazy >,
    bitmap_of<std::uint64_t, fr::cow_unsynchronized_refcount, fr::run_selection_eager>,
    without_bitsets,
    without_runs
>;
TYPED_TEST_SUITE( UnionOfMany, bitmaps );

using key_set = std::vector<std::uint64_t>;   // ascending

enum class form { none, one, few, array, big_array, bitset, dense, one_run, runs, short_runs, full, count };

// Adds keys of the chunk that begins at `base`.
template <typename Bitmap>
void add_chunk( Bitmap & bitmap, std::uint64_t const base, form const kind, std::mt19937_64 & rng ) {
    using key_type = typename Bitmap::key_type;
    auto const range{ [ & ]( std::uint64_t const first, std::uint64_t const last ) { bitmap.add_closed_range( static_cast<key_type>( base + first ), static_cast<key_type>( base + last ) ); } };
    auto const some{ [ & ]( std::size_t const count ) {
        std::vector<key_type> keys( count );
        for ( auto & key : keys ) { key = static_cast<key_type>( base + rng() % 65'536 ); }
        std::ranges::sort( keys );
        bitmap.add_many( keys );
    } };
    switch ( kind ) {
        case form::none      : break;
        case form::one       : some( 1 ); break;
        case form::few       : some( 2 + rng() % 12 ); break;
        case form::array     : some( 100 + rng() % 900 ); break;
        case form::big_array : some( 3'900 ); break;
        case form::bitset    : some( 6'000 + rng() % 9'000 ); break;
        case form::dense     : some( 60'000 ); break;
        case form::one_run   : { auto const first{ rng() % 40'000 }; range( first, first + rng() % 25'000 ); break; }
        case form::runs      : for ( auto at{ rng() % 3'000 }; at < 60'000; at += 2'000 + rng() % 3'000 ) { range( at, at + rng() % 1'900 ); } break;
        case form::short_runs: for ( auto at{ rng() % 100 }; at < 65'000; at += 40 + rng() % 60 ) { range( at, at + rng() % 30 ); } break;
        case form::full      : range( 0, 65'535 ); break;
        case form::count     : break;
    }
}

template <typename Bitmap>
constexpr std::size_t most_chunks{ sizeof( typename Bitmap::key_type ) == 2 ? 1 : 1'000'000 };

template <typename Bitmap>
[[nodiscard]] Bitmap make( std::span<form const> const chunks, std::size_t const stride, std::mt19937_64 & rng ) {
    Bitmap bitmap;
    for ( std::size_t i{ 0 }; i < chunks.size() && i * stride < most_chunks<Bitmap>; ++i ) { add_chunk( bitmap, std::uint64_t{ i } * stride * 65'536, chunks[ i ], rng ); }
    if ( std::ranges::any_of( chunks, []( form const kind ) { return kind >= form::one_run; } ) ) { bitmap.optimize(); }
    return bitmap;
}

template <typename Bitmap>
[[nodiscard]] key_set keys_of( Bitmap const & bitmap ) {
    key_set keys;
    for ( auto const key : bitmap ) { keys.push_back( key ); }
    return keys;
}

// The union of the operands as a sorted list.
template <typename Bitmap>
[[nodiscard]] key_set union_of( std::span<Bitmap const * const> const operands ) {
    key_set all;
    for ( auto const * const operand : operands ) {
        if ( operand != nullptr ) { std::ranges::copy( keys_of( *operand ), std::back_inserter( all ) ); }
    }
    std::ranges::sort( all );
    all.erase( std::ranges::unique( all ).begin(), all.end() );
    return all;
}

template <typename Bitmap>
[[nodiscard]] std::vector<std::byte> bytes_of( Bitmap const & bitmap ) {
    typename Bitmap::serialized_byte_vector bytes;
    bitmap.serialize_to_vm_vector( bytes );
    return { reinterpret_cast<std::byte const *>( bytes.data() ), reinterpret_cast<std::byte const *>( bytes.data() ) + bytes.size() };
}

template <typename Bitmap>
void expect_holds( Bitmap const & bitmap, key_set const & expected, std::string const & what ) {
    auto const * const problem{ bitmap.validate() };
    ASSERT_EQ( problem, nullptr ) << what << ": " << problem;
    ASSERT_EQ( bitmap.size(), expected.size() ) << what;
    ASSERT_TRUE( keys_of( bitmap ) == expected ) << what;
}

// Both calls on a copy that shares its containers, on one that borrows them and on one that owns its own, against the reference.
template <typename Bitmap>
void check( Bitmap const & receiver, std::span<Bitmap const * const> const operands, std::string const & what ) {
    auto const held{ keys_of( receiver ) };
    auto const all { union_of( operands ) };
    key_set difference, intersection;
    std::ranges::set_difference  ( held, all, std::back_inserter( difference   ) );
    std::ranges::set_intersection( held, all, std::back_inserter( intersection ) );
    std::vector<std::vector<std::byte>> before;
    for ( auto const * const operand : operands ) { if ( operand != nullptr ) { before.push_back( bytes_of( *operand ) ); } }

    auto const unshared{ [ & ] {
        typename Bitmap::serialized_byte_vector bytes;
        receiver.serialize_to_vm_vector( bytes );
        return Bitmap::deserialize_from_vm_vector( bytes );
    } };
    { Bitmap x{ receiver   }; x.andnot_many_in_place( operands ); expect_holds( x, difference  , what + " andnot, shared" ); }
    { Bitmap x{ unshared() }; x.andnot_many_in_place( operands ); expect_holds( x, difference  , what + " andnot, own" ); }
    auto const borrowed{ [ & ] { return Bitmap::borrowed_copy( fr::view_of( receiver ) ); } };
    { Bitmap x{ borrowed() }; x.andnot_many_in_place( operands ); expect_holds( x, difference  , what + " andnot, borrowed" ); }
    { Bitmap x{ borrowed() }; x.and_any_in_place    ( operands ); expect_holds( x, intersection, what + " and, borrowed" ); }
    { Bitmap x{ receiver   }; x.and_any_in_place    ( operands ); expect_holds( x, intersection, what + " and, shared" ); }
    { Bitmap x{ unshared() }; x.and_any_in_place    ( operands ); expect_holds( x, intersection, what + " and, own" ); }

    ASSERT_TRUE( keys_of( receiver ) == held ) << what << ": the copied bitmap changed";
    std::size_t i{ 0 };
    for ( auto const * const operand : operands ) {
        if ( operand != nullptr ) { ASSERT_TRUE( bytes_of( *operand ) == before[ i++ ] ) << what << ": an operand changed"; }
    }
}

template <typename Bitmap>
[[nodiscard]] std::vector<Bitmap const *> pointers_to( std::vector<Bitmap> const & operands ) {
    std::vector<Bitmap const *> pointers;
    for ( auto const & operand : operands ) { pointers.push_back( &operand ); }
    return pointers;
}

constexpr auto forms{ static_cast<int>( form::count ) };

// One chunk of every form against a few operands of every form.
TYPED_TEST( UnionOfMany, OneChunkOfEveryForm ) {
    std::mt19937_64 rng{ 1 };
    for ( int mine{ 0 }; mine < forms; ++mine ) {
        for ( int theirs{ 0 }; theirs < forms; ++theirs ) {
            form const my_form   []{ static_cast<form>( mine   ) };
            form const their_form[]{ static_cast<form>( theirs ) };
            auto const receiver{ make<TypeParam>( my_form, 1, rng ) };
            for ( auto const count : { 1, 2, 3, 9 } ) {
                std::vector<TypeParam> operands;
                for ( int i{ 0 }; i < count; ++i ) { operands.push_back( make<TypeParam>( their_form, 1, rng ) ); }
                ASSERT_NO_FATAL_FAILURE( check<TypeParam>( receiver, pointers_to( operands ), "forms " + std::to_string( mine ) + ", " + std::to_string( theirs ) + ", operands " + std::to_string( count ) ) );
            }
        }
    }
}

// Operands of mixed forms over several chunks, some of which only one side holds, with null and repeated entries.
TYPED_TEST( UnionOfMany, ManyChunksOfMixedForms ) {
    std::mt19937_64 rng{ 2 };
    for ( int round{ 0 }; round < 60; ++round ) {
        auto const some_forms{ [ & ]( int const kinds ) {
            std::vector<form> chunks( 1 + rng() % 12 );
            for ( auto & chunk : chunks ) { chunk = static_cast<form>( rng() % static_cast<std::uint64_t>( kinds ) ); }
            return chunks;
        } };
        auto const receiver{ make<TypeParam>( some_forms( forms ), 1 + rng() % 2, rng ) };
        std::vector<TypeParam> operands( 1 + rng() % 25 );
        auto const kinds{ round % 3 == 0 ? 4 : forms };
        for ( auto & operand : operands ) { operand = make<TypeParam>( some_forms( kinds ), 1 + rng() % 3, rng ); }
        auto pointers{ pointers_to( operands ) };
        pointers.push_back( nullptr );
        pointers.push_back( &operands[ rng() % operands.size() ] );
        std::ranges::shuffle( pointers, rng );
        ASSERT_NO_FATAL_FAILURE( check<TypeParam>( receiver, pointers, "round " + std::to_string( round ) ) );
    }
}

// Thousands of operands of one or a few values, over one chunk, a few, and more chunks than operands.
TYPED_TEST( UnionOfMany, ThousandsOfSmallOperands ) {
    using key_type = typename TypeParam::key_type;
    std::mt19937_64 rng{ 3 };
    for ( auto const chunks : { 1U, 3U, 40U, 3'000U } ) {
        if ( chunks > most_chunks<TypeParam> ) { continue; }
        for ( auto const count : { 17U, 300U, 5'000U } ) {
            auto const any_key{ [ & ] { return static_cast<key_type>( rng() % ( std::uint64_t{ chunks } * 65'536 ) ); } };
            std::vector<TypeParam> operands( count );
            for ( auto & operand : operands ) { for ( auto left{ 1 + rng() % 3 }; left != 0; --left ) { std::ignore = operand.add( any_key() ); } }
            for ( auto const held : { 60U, 20'000U } ) {
                TypeParam receiver;
                for ( std::uint32_t i{ 0 }; i < held; ++i ) { std::ignore = receiver.add( any_key() ); }
                for ( std::uint32_t i{ 0 }; i < count; i += 7 ) { std::ignore = receiver.add( *operands[ i ].begin() ); }
                ASSERT_NO_FATAL_FAILURE( check<TypeParam>( receiver, pointers_to( operands ), std::to_string( count ) + " operands, " + std::to_string( chunks ) + " chunks, " + std::to_string( held ) + " keys" ) );
            }
        }
    }
}

// Small and large operands in turn: the way a chunk is worked on changes with them.
TYPED_TEST( UnionOfMany, SmallAndLargeOperandsInTurn ) {
    std::mt19937_64 rng{ 4 };
    for ( auto const mine : { form::array, form::big_array, form::bitset, form::dense, form::short_runs, form::one_run } ) {
        form const my_form[]{ mine };
        auto const receiver{ make<TypeParam>( my_form, 1, rng ) };
        for ( auto const large : { form::array, form::big_array, form::bitset, form::runs, form::short_runs } ) {
            std::vector<TypeParam> operands;
            for ( int i{ 0 }; i < 60; ++i ) {
                form const kind[]{ i % 9 == 8 ? large : form::one };
                operands.push_back( make<TypeParam>( kind, 1, rng ) );
            }
            ASSERT_NO_FATAL_FAILURE( check<TypeParam>( receiver, pointers_to( operands ), "forms " + std::to_string( static_cast<int>( mine ) ) + ", " + std::to_string( static_cast<int>( large ) ) ) );
        }
    }
}

TYPED_TEST( UnionOfMany, NoOperands ) {
    std::mt19937_64 rng{ 5 };
    form const chunks[]{ form::array, form::bitset, form::runs };
    auto const receiver{ make<TypeParam>( chunks, 1, rng ) };
    TypeParam const empty;
    ASSERT_NO_FATAL_FAILURE( check<TypeParam>( receiver, {}, "none" ) );
    TypeParam const * const nulls[]{ nullptr, nullptr };
    ASSERT_NO_FATAL_FAILURE( check<TypeParam>( receiver, nulls, "nulls" ) );
    TypeParam const * const empties[]{ &empty, nullptr, &empty };
    ASSERT_NO_FATAL_FAILURE( check<TypeParam>( receiver, empties, "empty ones" ) );
    TypeParam const * const something[]{ &receiver };
    ASSERT_NO_FATAL_FAILURE( check<TypeParam>( empty, something, "an empty receiver" ) );
}

TYPED_TEST( UnionOfMany, TheReceiverAsAnOperand ) {
    std::mt19937_64 rng{ 6 };
    form const chunks[]{ form::array, form::bitset, form::runs };
    auto const other   { make<TypeParam>( chunks, 1, rng ) };
    auto const original{ make<TypeParam>( chunks, 1, rng ) };
    TypeParam const copy{ original };
    for ( bool const itself : { true, false } ) {
        TypeParam x{ original };
        TypeParam const * const operands[]{ &other, itself ? &x : &copy };
        x.and_any_in_place( operands );
        expect_holds( x, keys_of( original ), "and" );
        x.andnot_many_in_place( operands );
        expect_holds( x, {}, "andnot" );
    }
}

// What is left of a run container is runs where they are its smallest form.
TYPED_TEST( UnionOfMany, RunsStayRuns ) {
    if constexpr ( std::same_as<TypeParam, without_runs> ) { GTEST_SKIP() << "holds no runs"; }
    using key_type = typename TypeParam::key_type;
    auto const range{ []( std::uint32_t const first, std::uint32_t const last ) {
        TypeParam bitmap;
        bitmap.add_closed_range( static_cast<key_type>( first ), static_cast<key_type>( last ) );
        bitmap.optimize();
        return bitmap;
    } };
    auto const receiver{ range( 100, 60'000 ) };
    ASSERT_EQ( receiver.statistics().run_containers, 1U );
    for ( auto const count : { 2U, 5U, 40U, 200U } ) {
        std::vector<TypeParam> values( count ), pieces;
        for ( std::uint32_t i{ 0 }; i < count; ++i ) {
            for ( std::uint32_t k{ 0 }; k < 3; ++k ) { std::ignore = values[ i ].add( static_cast<key_type>( 1'000 + i * 250 + k * 17 ) ); }
            pieces.push_back( range( 1'000 + i * 250, 1'100 + i * 250 ) );
        }
        for ( auto const * const operands : { &values, &pieces } ) {
            TypeParam x{ receiver };
            x.andnot_many_in_place( pointers_to( *operands ) );
            // Not many single values: see ManyScatteredValuesMakeRunsABitset.
            if ( operands == &pieces || count < 10 ) { EXPECT_EQ( x.statistics().run_containers, 1U ) << count; }
            expect_holds( x, [ & ] {
                key_set left;
                std::ranges::set_difference( keys_of( receiver ), union_of<TypeParam>( pointers_to( *operands ) ), std::back_inserter( left ) );
                return left;
            }(), "runs" );
        }
        TypeParam x{ receiver };
        x.and_any_in_place( pointers_to( pieces ) );
        EXPECT_EQ( x.statistics().run_containers, 1U ) << count;
    }
}

// A bitset from which nearly everything is taken out becomes an array.
TYPED_TEST( UnionOfMany, AFewValuesLeftAreAnArray ) {
    using key_type = typename TypeParam::key_type;
    std::vector<TypeParam> operands( 5 );
    TypeParam receiver;
    for ( std::uint32_t i{ 0 }; i < 10'000; ++i ) {
        auto const key{ static_cast<key_type>( i * 3 ) };
        std::ignore = receiver.add( key );
        if ( i % 100 != 0 ) { std::ignore = operands[ i % operands.size() ].add( key ); }
    }
    receiver.andnot_many_in_place( pointers_to( operands ) );
    EXPECT_EQ( receiver.size(), 100U );
    EXPECT_EQ( receiver.statistics().array_containers, 1U );
}

// Many single values taken out of a run container leave what operator-= does, not thousands of runs.
TYPED_TEST( UnionOfMany, ManyScatteredValuesMakeRunsABitset ) {
    if constexpr ( std::same_as<TypeParam, without_runs> || std::same_as<TypeParam, without_bitsets> ) { GTEST_SKIP() << "has no such kind"; }
    using key_type = typename TypeParam::key_type;
    TypeParam receiver;
    receiver.add_closed_range( key_type{ 100 }, key_type{ 60'000 } );
    receiver.optimize();
    ASSERT_EQ( receiver.statistics().run_containers, 1U );
    std::vector<TypeParam> operands( 5 );
    for ( std::uint32_t i{ 0 }; i < 500; ++i ) { std::ignore = operands[ i % operands.size() ].add( static_cast<key_type>( 1'000 + i * 100 ) ); }
    receiver.andnot_many_in_place( pointers_to( operands ) );
    EXPECT_EQ( receiver.statistics().bitset_containers, 1U );
    EXPECT_EQ( receiver.size(), 59'901U - 500U );
}

// A run container keeps its form while values are removed one by one, so an operand's may hold more runs than a bitset has room for.
TYPED_TEST( UnionOfMany, OperandsOfThousandsOfRuns ) {
    using key_type = typename TypeParam::key_type;
    auto const every_other{ []( std::uint32_t const first ) {
        TypeParam bitmap;
        bitmap.add_closed_range( key_type{ 0 }, key_type{ 65'535 } );
        bitmap.optimize();
        for ( std::uint32_t key{ first }; key < 65'536; key += 2 ) { std::ignore = bitmap.remove( static_cast<key_type>( key ) ); }
        return bitmap;
    } };
    std::vector<TypeParam> operands( 1 );
    operands[ 0 ].add_closed_range( key_type{ 20'000 }, key_type{ 65'535 } );
    operands[ 0 ].optimize();
    operands.push_back( every_other( 1 ) );
    if constexpr ( !std::same_as<TypeParam, without_runs> ) { ASSERT_EQ( operands[ 1 ].statistics().run_containers, 1U ); }

    // 5,000 values are left, more than an array holds. Smaller than the receiver, no operand is taken out alone.
    TypeParam receiver;
    receiver.add_closed_range( key_type{ 20'000 }, key_type{ 40'000 } );
    for ( std::uint32_t key{ 1     }; key < 10'000; key += 2 ) { std::ignore = receiver.add( static_cast<key_type>( key ) ); }
    for ( std::uint32_t key{ 45'001 }; key < 65'000; key += 2 ) { std::ignore = receiver.add( static_cast<key_type>( key ) ); }
    if constexpr ( sizeof( key_type ) > 2 ) { receiver.add_closed_range( key_type{ 131'072 }, key_type{ 196'607 } ); }
    ASSERT_NO_FATAL_FAILURE( check<TypeParam>( receiver, pointers_to( operands ), "every other value" ) );
    operands.push_back( every_other( 0 ) );
    ASSERT_NO_FATAL_FAILURE( check<TypeParam>( receiver, pointers_to( operands ), "every value" ) );
    ASSERT_NO_FATAL_FAILURE( check<TypeParam>( operands[ 2 ], pointers_to( operands ), "from many runs" ) );
}

// Chunks of 256 keys: arrays, bitsets and runs of the smallest layout.
TEST( UnionOfManySmallKeys, EveryForm ) {
    using bitmap = bitmap_of<std::uint8_t, fr::cow_value_semantics, fr::run_selection_lazy>;
    std::mt19937_64 rng{ 9 };
    auto const some{ [ & ] {
        bitmap result;
        for ( auto left{ std::array<std::uint64_t, 4>{ 1, 8, 60, 200 }[ rng() % 4 ] }; left != 0; --left ) { std::ignore = result.add( static_cast<std::uint8_t>( rng() ) ); }
        if ( rng() % 3 == 0 ) {
            auto const first{ rng() % 200 };
            result.add_closed_range( static_cast<std::uint8_t>( first ), static_cast<std::uint8_t>( first + rng() % 56 ) );
            result.optimize();
        }
        return result;
    } };
    for ( int round{ 0 }; round < 500; ++round ) {
        auto const receiver{ some() };
        std::vector<bitmap> operands( 1 + rng() % 12 );
        for ( auto & operand : operands ) { operand = some(); }
        ASSERT_NO_FATAL_FAILURE( check<bitmap>( receiver, pointers_to( operands ), "round " + std::to_string( round ) ) );
    }
}

// A call that changes nothing copies nothing: neither the table that a copy shares nor a container. Tables are shared for
// 32-bit keys: the one chunk of 16-bit keys is in a small table, and 64-bit keys have a tree.
TYPED_TEST( UnionOfMany, NothingIsCopiedWhenNothingChanges ) {
    if constexpr ( !TypeParam::cow_policy::refcounted || !fr::detail::table_sharing_policy::enabled || sizeof( typename TypeParam::key_type ) != 4 ) {
        GTEST_SKIP() << "copies do not share their table";
    } else {
        TypeParam receiver, disjoint, superset;
        for ( std::uint32_t i{ 0 }; i < 1'000; ++i ) { receiver.add_closed_range( i * 65'536, i * 65'536 + 50 ); }
        superset = receiver;
        superset.add_closed_range( 100, 200 );
        disjoint.add_closed_range( 77 * 65'536 + 100, 77 * 65'536 + 200 );
        TypeParam const * const nothing_common[]{ &disjoint, nullptr, &disjoint };
        TypeParam const * const all_common    []{ &disjoint, &superset };
        TypeParam x{ receiver };
        ASSERT_TRUE( x.shares_storage_with( receiver ) );
        EXPECT_EQ( alloc_fault::allocations_during( [ & ] {
            x.andnot_many_in_place( {} );
            x.andnot_many_in_place( nothing_common );
            x.and_any_in_place( all_common );
        } ), 0U );
        EXPECT_TRUE( x.shares_storage_with( receiver ) );
        x.andnot_many_in_place( all_common );
        EXPECT_TRUE( x.empty() );
        EXPECT_EQ( receiver.size(), 51'000U );
    }
}

// Fails each allocation in turn: the receiver then holds the result and at most what it held, and the operands are untouched.
TYPED_TEST( UnionOfMany, AFailedAllocationLeavesTheReceiverValid ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    std::mt19937_64 rng{ 8 };
    std::vector<form> const kinds{ form::array, form::bitset, form::short_runs, form::one_run, form::few, form::dense, form::big_array };
    for ( auto const theirs : { form::few, form::array, form::bitset, form::runs, form::one } ) {
        for ( auto const count : { 1U, 2U, 6U, 40U } ) {
            auto const receiver{ make<TypeParam>( sizeof( typename TypeParam::key_type ) == 2 ? std::vector<form>{ kinds[ count % kinds.size() ] } : kinds, 1, rng ) };
            std::vector<TypeParam> operands;
            std::vector<form> const chunks( kinds.size(), theirs );
            for ( std::uint32_t i{ 0 }; i < count; ++i ) { operands.push_back( make<TypeParam>( chunks, 1, rng ) ); }
            auto const pointers{ pointers_to( operands ) };
            auto const held{ keys_of( receiver ) };
            auto const all { union_of<TypeParam>( pointers ) };
            for ( auto const & [ subtract, borrowed ] : std::array{ std::pair{ true, false }, std::pair{ false, false }, std::pair{ true, true }, std::pair{ false, true } } ) {
                key_set expected;
                if ( subtract ) { std::ranges::set_difference( held, all, std::back_inserter( expected ) ); } else { std::ranges::set_intersection( held, all, std::back_inserter( expected ) ); }
                bool done{ false };
                for ( std::uint32_t fail_at{ 1 }; !done; ++fail_at ) {
                    ASSERT_LT( fail_at, 5'000U );
                    TypeParam x{ borrowed ? TypeParam::borrowed_copy( fr::view_of( receiver ) ) : receiver };
                    alloc_fault::counter = 0;
                    try {
                        alloc_fault::armed const armed{ fail_at };
                        if ( subtract ) { x.andnot_many_in_place( pointers ); } else { x.and_any_in_place( pointers ); }
                        done = alloc_fault::counter < fail_at;
                    } catch ( std::bad_alloc const & ) {}
                    alloc_fault::counter = 0;
                    auto const * const problem{ x.validate() };
                    ASSERT_EQ( problem, nullptr ) << problem;
                    auto const left{ keys_of( x ) };
                    ASSERT_EQ( left.size(), x.size() );
                    ASSERT_TRUE( std::ranges::includes( held, left ) );
                    ASSERT_TRUE( std::ranges::includes( left, expected ) );
                    if ( done ) { ASSERT_TRUE( left == expected ); }
                }
            }
            ASSERT_TRUE( keys_of( receiver ) == held );
            ASSERT_TRUE( union_of<TypeParam>( pointers ) == all );
        }
    }
}

} // namespace
