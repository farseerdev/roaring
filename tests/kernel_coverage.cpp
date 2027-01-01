// Container-kernel coverage against std:: oracles: array/array merges, bitset AND
// bitset extraction, small-array export, big-by-few union, in-place array union
// with spare capacity, run counting, and shrink_to_fit followed by mutation.
//
// Contents are compared, never container kinds: the kind a result settles in is a
// property of the implementation (validate() checks it is a legal one).

#include "bitmap_definitions.hpp"
#include "kernel_test_support.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <iterator>
#include <map>
#include <random>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace frsr::roaring;
using namespace frsr::roaring::kernel_test;

using Bitmap32 = bitmap<std::uint32_t>;
using Bitmap64 = bitmap<std::uint64_t>;
using CowBitmap32 = bitmap<std::uint32_t, default_container_set<std::uint32_t>, cow_atomic_refcount>;
using LazyCowBitmap32 = bitmap<
    std::uint32_t, default_container_set<std::uint32_t>, cow_atomic_refcount, run_selection_lazy
>;
using Values32 = std::vector<std::uint32_t>;

constexpr std::size_t array_sizes[]{ 0, 1, 2, 3, 7, 16, 31, 32, 33, 63, 64, 65, 100, 255, 256, 257, 1000, 2047, 2048, 2049, 3000, 4095, 4096 };

// ---------------------------------------------------------------------------
// Array-array merge kernels, through the real dispatch (materialized and in-place).
// The operation set is the library's: union, intersection, difference.
// ---------------------------------------------------------------------------

TEST( KernelCoverage, ArrayArrayMergesMatchReference ) {
    std::mt19937_64 rng{ 0xA77A7 };
    for ( int trial{ 0 }; trial < 2000; ++trial ) {
        auto const pa{ all_patterns[ rng() % all_patterns.size() ] };
        auto const pb{ all_patterns[ rng() % all_patterns.size() ] };
        auto const na{ array_sizes[ rng() % std::size(array_sizes) ] };
        auto const nb{ array_sizes[ rng() % std::size(array_sizes) ] };
        constexpr std::uint32_t bases[]{ 0U, 0x10000U, 0xFFFF0000U };
        auto const base{ bases[ rng() % std::size(bases) ] };
        auto const va{ in_chunk( make_pattern( pa, na, rng ), base ) };
        auto const vb{ in_chunk( make_pattern( pb, nb, rng ), base ) };
        auto const how_a{ all_layouts[ rng() % all_layouts.size() ] };
        auto const how_b{ all_layouts[ rng() % all_layouts.size() ] };
        SCOPED_TRACE( ::testing::Message()
            << "trial " << trial << " a=" << name_of( pa ) << '/' << va.size() << " b=" << name_of( pb ) << '/' << vb.size()
            << " layouts " << int( how_a ) << ',' << int( how_b ) << " base " << base );

        auto const a{ build_with_layout<Bitmap32>( va, how_a, rng ) };
        auto const b{ build_with_layout<Bitmap32>( vb, how_b, rng ) };
        ASSERT_TRUE( matches( a, va ) );
        ASSERT_TRUE( matches( b, vb ) );

        auto const expected_or { set_union_of       ( va, vb ) };
        auto const expected_and{ set_intersection_of( va, vb ) };
        auto const expected_sub{ set_difference_of  ( va, vb ) };

        EXPECT_TRUE( matches( a | b, expected_or  ) ) << "operator|";
        EXPECT_TRUE( matches( a & b, expected_and ) ) << "operator&";
        EXPECT_TRUE( matches( a - b, expected_sub ) ) << "operator-";
        EXPECT_EQ( a.intersects( b ), !expected_and.empty() );

        { auto t{ a }; t |= b; EXPECT_TRUE( matches( t, expected_or  ) ) << "operator|="; }
        { auto t{ a }; t &= b; EXPECT_TRUE( matches( t, expected_and ) ) << "operator&="; }
        { auto t{ a }; t -= b; EXPECT_TRUE( matches( t, expected_sub ) ) << "operator-="; }
        // The operands are unchanged by the materializing forms.
        EXPECT_TRUE( matches( a, va ) );
        EXPECT_TRUE( matches( b, vb ) );
    }
}

// The kernels themselves, driven directly across sizes that straddle the vector
// widths, with the output guarded on both sides.
TEST( KernelCoverage, SortedUnionKernelsMatchReference ) {
    std::mt19937_64 rng{ 0x4E10 };
    constexpr std::size_t guard{ 64 };
    constexpr std::uint16_t canary{ 0xCAFE };
    for ( int trial{ 0 }; trial < 500; ++trial ) {
        auto const na{ array_sizes[ 1 + rng() % ( std::size(array_sizes) - 1 ) ] };
        auto const nb{ array_sizes[ 1 + rng() % ( std::size(array_sizes) - 1 ) ] };
        auto const pa{ all_patterns[ rng() % 4 ] };
        auto const pb{ all_patterns[ rng() % 4 ] };
        auto const a{ make_pattern( pa, na, rng ) };
        auto const b{ make_pattern( pb, nb, rng ) };
        std::vector<std::uint16_t> expected;
        std::ranges::set_union( a, b, std::back_inserter( expected ) );
        SCOPED_TRACE( ::testing::Message() << "a=" << name_of( pa ) << '/' << a.size() << " b=" << name_of( pb ) << '/' << b.size() );

        auto const run{ [&]( auto && kernel, std::size_t const slack, char const * const what ) {
            std::vector<std::uint16_t> out( guard + a.size() + b.size() + slack + guard, canary );
            auto const n{ kernel( a.data(), a.size(), b.data(), b.size(), out.data() + guard ) };
            ASSERT_EQ( n, expected.size() ) << what;
            EXPECT_TRUE( std::equal( expected.begin(), expected.end(), out.begin() + guard ) ) << what;
            EXPECT_TRUE( std::all_of( out.begin(), out.begin() + guard, [&]( auto v ) { return v == canary; } ) ) << what << ": wrote before the output";
            EXPECT_TRUE( std::all_of( out.begin() + guard + a.size() + b.size() + slack, out.end(), [&]( auto v ) { return v == canary; } ) ) << what << ": wrote past the output slack";
        } };
        run( detail::union_sorted_uint16_scalar, 0, "scalar" );
#if FRSR_ROARING_X86_V4
        if ( detail::have_x86_v4() && a.size() >= detail::x86_v4::union_min_side && b.size() >= detail::x86_v4::union_min_side ) {
            run( detail::x86_v4::union_sorted_uint16, 0, "avx512" );
        }
#endif
    }
}

#if FRSR_ROARING_X86_V4
// The AVX-512 union over pairs of lengths below and around its 32-value blocks, the domain's top value in neither operand, in
// either and in both, from values that mostly coincide to values spread wide: into an output of exactly sa + sb
// values, and in place as the in-place union lays it (the first operand sb values into the output).
TEST( KernelCoverage, VectorUnionTailsAndTopValue ) {
    if ( !detail::have_x86_v4() ) {
        GTEST_SKIP() << "no AVX-512 VBMI2";
    }
    std::mt19937_64 rng{ 0x7A11 };
    constexpr std::size_t guard{ 64 };
    constexpr std::uint16_t canary{ 0xCAFE };
    constexpr std::size_t lengths[]{ 1, 5, 20, 31, 32, 33, 47, 63, 64, 65, 95, 96, 97, 128, 130, 200 };
    auto const draw{ [ & ]( std::size_t const count, bool const top, std::size_t const spread ) {
        std::set<std::uint16_t> values;
        if ( top ) {
            values.insert( 0xFFFFU );
        }
        while ( values.size() < count ) {
            values.insert( static_cast<std::uint16_t>( rng() % ( count * spread ) ) );
        }
        return std::vector<std::uint16_t>( values.begin(), values.end() );
    } };
    for ( auto const sa : lengths ) {
        for ( auto const sb : lengths ) {
            for ( unsigned tops{ 0 }; tops < 4; ++tops ) {
                for ( std::size_t const spread : { 1U, 3U, 40U } ) {
                    auto const a{ draw( sa, ( tops & 1U ) != 0, spread ) };
                    auto const b{ draw( sb, ( tops & 2U ) != 0, spread ) };
                    std::vector<std::uint16_t> expected;
                    std::ranges::set_union( a, b, std::back_inserter( expected ) );
                    SCOPED_TRACE( ::testing::Message() << "sa=" << sa << " sb=" << sb << " tops=" << tops << " spread=" << spread );
                    for ( bool const in_place : { false, true } ) {
                        std::vector<std::uint16_t> out( guard + sa + sb + guard, canary );
                        auto const * first{ a.data() };
                        if ( in_place ) {
                            std::ranges::copy( a, out.begin() + guard + sb );
                            first = out.data() + guard + sb;
                        }
                        auto const n{ detail::x86_v4::union_sorted_uint16( first, sa, b.data(), sb, out.data() + guard ) };
                        ASSERT_EQ( n, expected.size() ) << "in_place=" << in_place;
                        EXPECT_TRUE( std::equal( expected.begin(), expected.end(), out.begin() + guard ) ) << "in_place=" << in_place;
                        EXPECT_TRUE( std::all_of( out.begin(), out.begin() + guard, [ & ]( auto const v ) { return v == canary; } ) ) << "wrote before the output";
                        EXPECT_TRUE( std::all_of( out.begin() + guard + sa + sb, out.end(), [ & ]( auto const v ) { return v == canary; } ) ) << "wrote past the output";
                    }
                }
            }
        }
    }
}

#if FRSR_ROARING_VP2
// The VP2INTERSECT difference over pairs of lengths below and around its 16-value blocks, from values that mostly
// coincide to values spread wide, with the lowest and the highest value of the domain on either side: into an
// output of exactly sa values, and over the left operand itself.
TEST( KernelCoverage, Vp2DifferenceAcrossBlockEdges ) {
    if ( !detail::have_vp2intersect() ) {
        GTEST_SKIP() << "no AVX-512 VP2INTERSECT";
    }
    std::mt19937_64 rng{ 0xD1FF };
    constexpr std::size_t guard{ 64 };
    constexpr std::uint16_t canary{ 0xCAFE };
    constexpr std::size_t lengths[]{ 1, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 100, 300 };
    auto const draw{ [ & ]( std::size_t const count, unsigned const ends, std::size_t const spread ) {
        std::set<std::uint16_t> values;
        if ( ( ends & 1U ) != 0 ) { values.insert( 0U ); }
        if ( ( ends & 2U ) != 0 && count > 1 ) { values.insert( 0xFFFFU ); }
        while ( values.size() < count ) {
            values.insert( static_cast<std::uint16_t>( 1U + rng() % ( count * spread ) ) );
        }
        return std::vector<std::uint16_t>( values.begin(), values.end() );
    } };
    for ( auto const sa : lengths ) {
        for ( auto const sb : lengths ) {
            for ( unsigned ends{ 0 }; ends < 16; ++ends ) {
                for ( std::size_t const spread : { 1U, 3U, 40U } ) {
                    auto const a{ draw( sa, ends & 3U, spread ) };
                    auto const b{ draw( sb, ends >> 2U, spread ) };
                    std::vector<std::uint16_t> expected;
                    std::ranges::set_difference( a, b, std::back_inserter( expected ) );
                    std::vector<std::uint16_t> out( guard + sa + guard, canary );
                    auto const n{ detail::x86_vp2::difference_sorted_uint16( a.data(), sa, b.data(), sb, out.data() + guard ) };
                    ASSERT_EQ( n, expected.size() ) << "sa=" << sa << " sb=" << sb << " ends=" << ends << " spread=" << spread;
                    EXPECT_TRUE( std::equal( expected.begin(), expected.end(), out.begin() + guard ) ) << "sa=" << sa << " sb=" << sb << " ends=" << ends << " spread=" << spread;
                    EXPECT_TRUE( std::all_of( out.begin(), out.begin() + guard, [ & ]( auto const v ) { return v == canary; } ) ) << "wrote before the output";
                    EXPECT_TRUE( std::all_of( out.begin() + guard + sa, out.end(), [ & ]( auto const v ) { return v == canary; } ) ) << "wrote past the output";
                    std::vector<std::uint16_t> in_place( guard + sa + guard, canary );
                    std::ranges::copy( a, in_place.begin() + guard );
                    auto const m{ detail::x86_vp2::difference_sorted_uint16( in_place.data() + guard, sa, b.data(), sb, in_place.data() + guard ) };
                    ASSERT_EQ( m, expected.size() ) << "in place, sa=" << sa << " sb=" << sb << " ends=" << ends << " spread=" << spread;
                    EXPECT_TRUE( std::equal( expected.begin(), expected.end(), in_place.begin() + guard ) ) << "in place, sa=" << sa << " sb=" << sb << " ends=" << ends << " spread=" << spread;
                    EXPECT_TRUE( std::all_of( in_place.begin(), in_place.begin() + guard, [ & ]( auto const v ) { return v == canary; } ) ) << "in place, wrote before the operand";
                    EXPECT_TRUE( std::all_of( in_place.begin() + guard + sa, in_place.end(), [ & ]( auto const v ) { return v == canary; } ) ) << "in place, wrote past the operand";
                }
            }
        }
    }
}
#endif // FRSR_ROARING_VP2

#if defined( __SSE4_2__ )
// The SSE4.2 array difference into an output of exactly sa values (no spare vector): lengths that are whole vectors
// (where the last full-vector store ends exactly at the end of the output) and around them, operands that coincide,
// have nothing in common or hold the value zero, which the kernel settles up front.
TEST( KernelCoverage, Sse42DifferenceIntoExactlySlots ) {
    std::mt19937_64 rng{ 0x5E42 };
    constexpr std::size_t guard{ 32 };
    constexpr std::uint16_t canary{ 0xCAFE };
    constexpr std::size_t lengths[]{ 1, 7, 8, 9, 15, 16, 17, 24, 63, 64, 65, 255, 256, 511, 512, 513, 1024 };
    auto const draw{ [ & ]( std::size_t const count, bool const zero, std::size_t const spread ) {
        std::set<std::uint16_t> values;
        if ( zero ) { values.insert( 0U ); }
        while ( values.size() < count ) {
            values.insert( static_cast<std::uint16_t>( 1U + rng() % ( count * spread ) ) );
        }
        return std::vector<std::uint16_t>( values.begin(), values.end() );
    } };
    for ( auto const sa : lengths ) {
        for ( auto const sb : lengths ) {
            for ( unsigned zeros{ 0 }; zeros < 4; ++zeros ) {
                for ( std::size_t const spread : { 1U, 2U, 40U } ) {
                    auto const a{ draw( sa, ( zeros & 1U ) != 0, spread ) };
                    for ( bool const same : { false, true } ) {
                        auto const b{ same ? a : draw( sb, ( zeros & 2U ) != 0, spread ) };
                        std::vector<std::uint16_t> expected;
                        std::ranges::set_difference( a, b, std::back_inserter( expected ) );
                        std::vector<std::uint16_t> out( guard + sa + guard, canary );
                        auto const n{ detail::difference_array_array_sse42( a.data(), sa, b.data(), b.size(), out.data() + guard ) };
                        SCOPED_TRACE( ::testing::Message() << "sa=" << sa << " sb=" << b.size() << " zeros=" << zeros << " spread=" << spread << " same=" << same );
                        ASSERT_EQ( n, expected.size() );
                        EXPECT_TRUE( std::equal( expected.begin(), expected.end(), out.begin() + guard ) );
                        EXPECT_TRUE( std::all_of( out.begin(), out.begin() + guard, [ & ]( auto const v ) { return v == canary; } ) ) << "wrote before the output";
                        EXPECT_TRUE( std::all_of( out.data() + guard + sa, out.data() + out.size(), [ & ]( auto const v ) { return v == canary; } ) ) << "wrote past the output";
                    }
                }
            }
        }
    }
}
#endif // __SSE4_2__

// Which of the kernels picked when the program starts this run has tested: in the log of the run.
TEST( KernelCoverage, KernelsPickedAtStartup ) {
#if FRSR_ROARING_X86_V4
    std::printf( "x86-64-v4 kernels: %s; VP2INTERSECT kernels: %s\n", detail::have_x86_v4() ? "tested" : "not tested (no such CPU)",
#   if FRSR_ROARING_VP2
        detail::have_vp2intersect() ? "tested" : "not tested (no such CPU)" );
#   else
        "not built" );
#   endif
#else
    std::printf( "x86-64-v4 kernels: not built\n" );
#endif
#if FRSR_ROARING_NEON_ARRAY_INTERSECT
    std::printf( "NEON array intersection: tested\n" );
#endif
}

// Calls check( a, b, expected, description ) for pairs of arrays of lengths below and around the blocks of a kernel, from
// values that mostly coincide to values spread wide, with the lowest and the highest value of the domain on either side.
template <typename Check>
void for_each_intersection_case( Check const check ) {
    std::mt19937_64 rng{ 0x1A7E };
    constexpr std::size_t lengths[]{ 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 100, 300 };
    auto const draw{ [ & ]( std::size_t const count, unsigned const ends, std::size_t const spread ) {
        std::set<std::uint16_t> values;
        if ( ( ends & 1U ) != 0 ) { values.insert( 0U ); }
        if ( ( ends & 2U ) != 0 && count > 1 ) { values.insert( 0xFFFFU ); }
        while ( values.size() < count ) {
            values.insert( static_cast<std::uint16_t>( 1U + rng() % ( count * spread ) ) );
        }
        return std::vector<std::uint16_t>( values.begin(), values.end() );
    } };
    for ( auto const sa : lengths ) {
        for ( auto const sb : lengths ) {
            for ( unsigned ends{ 0 }; ends < 16; ++ends ) {
                for ( std::size_t const spread : { 1U, 3U, 40U } ) {
                    auto const a{ draw( sa, ends & 3U, spread ) };
                    auto const b{ draw( sb, ends >> 2U, spread ) };
                    std::vector<std::uint16_t> expected;
                    std::ranges::set_intersection( a, b, std::back_inserter( expected ) );
                    SCOPED_TRACE( ::testing::Message() << "sa=" << sa << " sb=" << sb << " ends=" << ends << " spread=" << spread );
                    check( a, b, expected );
                }
            }
        }
    }
}

// Whether `out` holds `expected` from `guard` on, and `canary` before it and from `room` values past it.
[[nodiscard]] ::testing::AssertionResult holds_only( std::vector<std::uint16_t> const & out, std::size_t const guard, std::vector<std::uint16_t> const & expected, std::size_t const room, std::uint16_t const canary ) {
    auto const is_canary{ [ canary ]( std::uint16_t const value ) { return value == canary; } };
    auto const begin{ out.begin() + static_cast<std::ptrdiff_t>( guard ) };
    if ( !std::equal( expected.begin(), expected.end(), begin ) )                                        { return ::testing::AssertionFailure() << "other values"; }
    if ( !std::all_of( out.begin(), begin, is_canary ) )                                                 { return ::testing::AssertionFailure() << "wrote before the output"; }
    if ( !std::all_of( begin + static_cast<std::ptrdiff_t>( room ), out.end(), is_canary ) )             { return ::testing::AssertionFailure() << "wrote past the output"; }
    return ::testing::AssertionSuccess();
}

// An output that is exactly as large as the intersection asks for, with other memory on both sides.
struct exact_output {
    static constexpr std::size_t   guard{ 64 };
    static constexpr std::uint16_t canary{ 0xCAFE };
    std::vector<std::uint16_t> memory;
    std::size_t room { 0 };
    std::size_t count{ 0 };
    [[nodiscard]] std::uint16_t * data() noexcept { return memory.data() + guard; }
    void resize( std::size_t const values ) noexcept { count = values; }
    friend void resize_uninitialized( exact_output & self, std::size_t const values ) {
        self.room = values;
        self.memory.assign( guard + values + guard, canary );
    }
};

// Whichever kernel the lengths and the CPU choose: it asks for the room that intersection_room() names, and stores nothing past it.
TEST( KernelCoverage, AnIntersectionStaysInTheRoomItAsksFor ) {
    using layout = Bitmap32::layout_type;
    using handle = detail::container_handle<layout, cow_value_semantics>;
    std::set<std::size_t> extra_room;
    for_each_intersection_case( [ & ]( auto const & a, auto const & b, auto const & expected ) {
        auto const left { handle::make_array_from_sorted( a ) };
        auto const right{ handle::make_array_from_sorted( b ) };
        exact_output out;
        detail::combine_array_array_into<layout>( left.as_array(), right.as_array(), detail::set_operation::bit_and, out );
        EXPECT_EQ( out.room, detail::intersection_room<layout>( left.count(), right.count() ) );
        ASSERT_EQ( out.count, expected.size() );
        EXPECT_TRUE( holds_only( out.memory, exact_output::guard, expected, out.room, exact_output::canary ) );
        extra_room.insert( out.room - std::min( a.size(), b.size() ) );
    } );
    std::set<std::size_t> kernels{ 0 };   // what each kernel of this build and CPU asks for past the shorter length
#if defined( __SSE4_2__ ) || FRSR_ROARING_NEON_ARRAY_INTERSECT
    kernels.insert( 8 );
#endif
#if FRSR_ROARING_VP2
    if ( detail::have_vp2intersect() ) { kernels.insert( 16 ); }
#endif
    EXPECT_EQ( extra_room, kernels );
}

#if FRSR_ROARING_VP2
TEST( KernelCoverage, Vp2IntersectionAcrossBlockEdges ) {
    if ( !detail::have_vp2intersect() ) {
        GTEST_SKIP() << "no AVX-512 VP2INTERSECT";
    }
    for_each_intersection_case( []( auto const & a, auto const & b, auto const & expected ) {
        constexpr std::size_t   guard{ 64 };
        constexpr std::uint16_t canary{ 0xCAFE };
        auto const room{ std::min( a.size(), b.size() ) + 16 };   // a store writes a whole block
        std::vector<std::uint16_t> out( guard + room + guard, canary );
        ASSERT_EQ( detail::x86_vp2::intersect_sorted_uint16( a.data(), a.size(), b.data(), b.size(), out.data() + guard ), expected.size() );
        EXPECT_TRUE( holds_only( out, guard, expected, room, canary ) );
    } );
}
#endif // FRSR_ROARING_VP2

#if FRSR_ROARING_NEON_ARRAY_INTERSECT
// The NEON intersection into an output, over its left operand and counted.
TEST( KernelCoverage, NeonIntersectionAcrossBlockEdges ) {
    for_each_intersection_case( []( auto const & a, auto const & b, auto const & expected ) {
        constexpr std::size_t   guard{ 64 };
        constexpr std::uint16_t canary{ 0xCAFE };
        auto const room{ std::min( a.size(), b.size() ) + 8 };   // a store writes a whole vector
        std::vector<std::uint16_t> out( guard + room + guard, canary );
        ASSERT_EQ( detail::intersect_array_array_neon( a.data(), a.size(), b.data(), b.size(), out.data() + guard ), expected.size() );
        EXPECT_TRUE( holds_only( out, guard, expected, room, canary ) );
        std::vector<std::uint16_t> in_place( guard + a.size() + guard, canary );
        std::ranges::copy( a, in_place.begin() + guard );
        ASSERT_EQ( detail::intersect_array_array_inplace_neon( in_place.data() + guard, a.size(), b.data(), b.size() ), expected.size() );
        EXPECT_TRUE( holds_only( in_place, guard, expected, a.size(), canary ) ) << "in place";
        EXPECT_EQ( detail::intersect_cardinality_array_array_neon( a.data(), a.size(), b.data(), b.size() ), expected.size() );
    } );
}
#endif // FRSR_ROARING_NEON_ARRAY_INTERSECT

#if FRSR_ROARING_ENABLE_SMALL_ARRAY_UNION
// The one-merge union of two short arrays: the same values on both sides, one side the other plus the domain's top
// value, and unrelated values, into an output of its own and over either operand.
TEST( KernelCoverage, SmallVectorUnionAlikeAndApart ) {
    if ( !detail::have_x86_v4() ) {
        GTEST_SKIP() << "no AVX-512 VBMI2";
    }
    std::mt19937_64 rng{ 0x5A11 };
    constexpr std::size_t guard{ 64 };
    constexpr std::uint16_t canary{ 0xCAFE };
    auto const draw{ [ & ]( std::size_t const count, std::uint32_t const below ) {
        std::set<std::uint16_t> values;
        while ( values.size() < count ) {
            values.insert( static_cast<std::uint16_t>( rng() % below ) );
        }
        return std::vector<std::uint16_t>( values.begin(), values.end() );
    } };
    auto const check{ [ & ]( std::vector<std::uint16_t> const & a, std::vector<std::uint16_t> const & b ) {
        std::vector<std::uint16_t> expected;
        std::ranges::set_union( a, b, std::back_inserter( expected ) );
        // 0: an output of its own, 1: over the first operand, 2: over the second
        for ( int layout{ 0 }; layout < 3; ++layout ) {
            std::vector<std::uint16_t> out( guard + a.size() + b.size() + guard, canary );
            auto * const o{ out.data() + guard };
            auto const * first { a.data() };
            auto const * second{ b.data() };
            if ( layout == 1 ) { std::ranges::copy( a, o ); first  = o; }
            if ( layout == 2 ) { std::ranges::copy( b, o ); second = o; }
            auto const n{ detail::x86_v4::union_sorted_uint16_small( first, a.size(), second, b.size(), o ) };
            ASSERT_EQ( n, expected.size() ) << "layout " << layout << " sa=" << a.size() << " sb=" << b.size();
            EXPECT_TRUE( std::equal( expected.begin(), expected.end(), o ) ) << "layout " << layout << " sa=" << a.size() << " sb=" << b.size();
            EXPECT_TRUE( std::all_of( out.begin(), out.begin() + guard, [ & ]( auto const v ) { return v == canary; } ) ) << "wrote before the output";
            EXPECT_TRUE( std::all_of( out.begin() + guard + a.size() + b.size(), out.end(), [ & ]( auto const v ) { return v == canary; } ) ) << "wrote past the output";
        }
    } };
    for ( std::size_t size{ 1 }; size <= 32; ++size ) {
        auto const values{ draw( size, 60'000U ) };
        check( values, values );
        if ( size < 32 ) {
            auto with_top{ values };
            with_top.push_back( 0xFFFFU );
            check( values, with_top );
            check( with_top, values );
            check( with_top, with_top );
        }
        for ( std::size_t other{ 1 }; other <= 32; other += 5 ) {
            check( values, draw( other, 60'000U ) );
            check( values, draw( other, 40U ) );
        }
    }
}
#endif // FRSR_ROARING_ENABLE_SMALL_ARRAY_UNION

#endif

// The scalar merges, driven directly. Every output is exactly as large as the contract says (a union and a symmetric
// difference sa + sb, an intersection min(sa, sb), a difference sa) so a write past it is an out-of-bounds write
// under ASan, and a guard on both sides catches the rest. The in-place layouts place the output over the first
// operand (the difference and the intersection) or sb values before the first operand or sa values before the
// second (the union), the shapes the callers use.
template <typename T>
void scalar_merges_match( std::vector<T> const & a, std::vector<T> const & b ) {
    constexpr std::size_t guard{ 8 };
    constexpr T canary{ static_cast<T>( 0xCAFE ) };
    auto const untouched{ [ & ]( auto const first, auto const last ) {
        return std::all_of( first, last, [ & ]( T const v ) { return v == canary; } );
    } };
    auto const check{ [ & ]( std::vector<T> const & expected, std::size_t const slots, auto && kernel, char const * const what ) {
        std::vector<T> storage( guard + slots + guard, canary );
        auto const n{ kernel( storage.data() + guard ) };
        ASSERT_EQ( n, expected.size() ) << what;
        EXPECT_TRUE( std::equal( expected.begin(), expected.end(), storage.begin() + guard ) ) << what;
        EXPECT_TRUE( untouched( storage.begin(), storage.begin() + guard ) ) << what << ": wrote before the output";
        EXPECT_TRUE( untouched( storage.begin() + guard + slots, storage.end() ) ) << what << ": wrote past the output";
    } };
    std::vector<T> expected_union, expected_and, expected_sub, expected_xor;
    std::ranges::set_union( a, b, std::back_inserter( expected_union ) );
    std::ranges::set_intersection( a, b, std::back_inserter( expected_and ) );
    std::ranges::set_difference( a, b, std::back_inserter( expected_sub ) );
    std::ranges::set_symmetric_difference( a, b, std::back_inserter( expected_xor ) );

    auto const sa{ a.size() };
    auto const sb{ b.size() };
    check( expected_union, sa + sb, [ & ]( T * const out ) { return detail::union_sorted_scalar( a.data(), sa, b.data(), sb, out ); }, "union" );
    check( expected_and, std::min( sa, sb ), [ & ]( T * const out ) { return detail::intersect_sorted_scalar( a.data(), sa, b.data(), sb, out ); }, "intersection" );
    check( expected_sub, sa, [ & ]( T * const out ) { return detail::difference_sorted_scalar( a.data(), sa, b.data(), sb, out ); }, "difference" );
    EXPECT_EQ( detail::intersect_sorted_scalar_cardinality( a.data(), sa, b.data(), sb ), expected_and.size() ) << "intersection cardinality";
    EXPECT_EQ( detail::intersect_sorted_scalar_cardinality( b.data(), sb, a.data(), sa ), expected_and.size() ) << "intersection cardinality, operands swapped";
    check( expected_xor, sa + sb, [ & ]( T * const out ) { return detail::xor_sorted_scalar( a.data(), sa, b.data(), sb, out ); }, "symmetric difference" );

    // In place over the first operand.
    {
        auto t{ a };
        t.resize( std::max<std::size_t>( t.size(), 1 ) );
        auto const n{ detail::intersect_sorted_scalar( static_cast<T const *>( t.data() ), sa, b.data(), sb, t.data() ) };
        ASSERT_EQ( n, expected_and.size() ) << "intersection in place";
        EXPECT_TRUE( std::equal( expected_and.begin(), expected_and.end(), t.begin() ) ) << "intersection in place";
    }
    {
        auto t{ a };
        t.resize( std::max<std::size_t>( t.size(), 1 ) );
        auto const n{ detail::difference_sorted_scalar( static_cast<T const *>( t.data() ), sa, b.data(), sb, t.data() ) };
        ASSERT_EQ( n, expected_sub.size() ) << "difference in place";
        EXPECT_TRUE( std::equal( expected_sub.begin(), expected_sub.end(), t.begin() ) ) << "difference in place";
    }
    // The union written sb values before the first operand, in one buffer: [ room for sb | a ].
    {
        std::vector<T> buffer( sb + sa );
        std::ranges::copy( a, buffer.begin() + static_cast<std::ptrdiff_t>( sb ) );
        auto const n{ detail::union_sorted_scalar( static_cast<T const *>( buffer.data() + sb ), sa, b.data(), sb, buffer.data() ) };
        ASSERT_EQ( n, expected_union.size() ) << "union in place before the first";
        EXPECT_TRUE( std::equal( expected_union.begin(), expected_union.end(), buffer.begin() ) ) << "union in place before the first";
    }
    // The union written sa values before the second operand: [ room for sa | b ].
    {
        std::vector<T> buffer( sa + sb );
        std::ranges::copy( b, buffer.begin() + static_cast<std::ptrdiff_t>( sa ) );
        auto const n{ detail::union_sorted_scalar( a.data(), sa, static_cast<T const *>( buffer.data() + sa ), sb, buffer.data() ) };
        ASSERT_EQ( n, expected_union.size() ) << "union in place before the second";
        EXPECT_TRUE( std::equal( expected_union.begin(), expected_union.end(), buffer.begin() ) ) << "union in place before the second";
    }
}

template <typename T, typename Generator>
void scalar_merges_case( std::uint64_t const seed, Generator && generate ) {
    std::mt19937_64 rng{ seed };
    constexpr std::size_t sizes[]{ 0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 255, 256, 257, 1000, 4096 };
    for ( int trial{ 0 }; trial < 1500; ++trial ) {
        auto const a{ generate( rng, sizes[ rng() % std::size( sizes ) ] ) };
        auto const b{ generate( rng, sizes[ rng() % std::size( sizes ) ] ) };
        SCOPED_TRACE( ::testing::Message() << "trial " << trial << " sa " << a.size() << " sb " << b.size() );
        scalar_merges_match( a, b );
    }
}

// `n` distinct sorted values in [ first, last ).
[[nodiscard]] std::vector<std::uint16_t> distinct_lows( std::mt19937_64 & rng, std::size_t const n, std::uint32_t const first, std::uint32_t const last ) {
    std::set<std::uint16_t> chosen;
    while ( chosen.size() < n ) {
        chosen.insert( static_cast<std::uint16_t>( first + rng() % ( last - first ) ) );
    }
    return { chosen.begin(), chosen.end() };
}

// Two arrays whose first `low` values meet in blocks of four, after which the first one's last `high` values, above
// every other, remain against most of the second one: the shape whose merge ends in the galloping tail.
[[nodiscard]] std::pair<std::vector<std::uint16_t>, std::vector<std::uint16_t>> tail_pair( std::mt19937_64 & rng, std::size_t const low, std::size_t const high ) {
    auto first{ distinct_lows( rng, low, 0, 1000 ) };
    auto const top{ distinct_lows( rng, high, 60000, 65536 ) };
    first.insert( first.end(), top.begin(), top.end() );
    return { std::move( first ), distinct_lows( rng, low, 0, 65536 ) };
}

// Sorted distinct values made of short consecutive stretches, so the four-value block shortcuts, their
// fallbacks and the tails all run.
template <typename T>
[[nodiscard]] std::vector<T> blocky_values( std::mt19937_64 & rng, std::size_t const n, std::uint64_t const span ) {
    std::set<T> chosen;
    while ( chosen.size() < n ) {
        auto const start{ static_cast<T>( rng() % ( span - 8 ) ) };
        auto const length{ 1 + rng() % 9 };
        for ( std::uint64_t i{ 0 }; i < length && chosen.size() < n; ++i ) { chosen.insert( static_cast<T>( start + i ) ); }
    }
    return { chosen.begin(), chosen.end() };
}

TEST( KernelCoverage, ScalarMergesMatchReferenceUint16Random ) {
    scalar_merges_case<std::uint16_t>( 0x5CA1A2, []( std::mt19937_64 & rng, std::size_t const n ) { return make_pattern( pattern::random, n, rng ); } );
}
TEST( KernelCoverage, ScalarMergesMatchReferenceUint16Blocky ) {
    scalar_merges_case<std::uint16_t>( 0xB10C, []( std::mt19937_64 & rng, std::size_t const n ) { return blocky_values<std::uint16_t>( rng, n, 6000 ); } );
}
TEST( KernelCoverage, ScalarMergesMatchReferenceUint16Structured ) {
    scalar_merges_case<std::uint16_t>( 0x57AC, []( std::mt19937_64 & rng, std::size_t const n ) { return make_pattern( all_patterns[ rng() % 4 ], n, rng ); } );
}
TEST( KernelCoverage, ScalarMergesMatchReferenceUint32Blocky ) {
    scalar_merges_case<std::uint32_t>( 0x32B10C, []( std::mt19937_64 & rng, std::size_t const n ) { return blocky_values<std::uint32_t>( rng, n, 100'000 ); } );
}
TEST( KernelCoverage, ScalarMergesMatchReferenceUint16Tails ) {
    std::mt19937_64 rng{ 0x7A11 };
    for ( std::size_t const low : { std::size_t{ 200 }, std::size_t{ 201 }, std::size_t{ 202 }, std::size_t{ 203 } } ) {
        for ( std::size_t const high : { std::size_t{ 1 }, std::size_t{ 2 }, std::size_t{ 3 } } ) {
            auto const [ first, second ] { tail_pair( rng, low, high ) };
            SCOPED_TRACE( ::testing::Message() << "low " << low << " high " << high );
            scalar_merges_match( first, second );
            scalar_merges_match( second, first );
        }
    }
}

// Array pairs of very different sizes through the real dispatch, materialized and in place, both ways round: the
// short side's size on either side of each ratio the merges switch on, the short side empty, all below, all above,
// interleaved with or a subset of the long one, or holding the chunk's end values; and pairs of similar sizes whose
// four-value block loop leaves one to three values on one side against hundreds on the other. Under a refcounted
// policy the in-place forms start from a copy that shares the receiver's payload.
template <typename Bitmap>
void skewed_merges_case() {
    std::mt19937_64 rng{ 0x5E3D };
    constexpr std::uint32_t base{ 0x30000U };
    auto const in_place{ [ & ]( Bitmap const & receiver, Bitmap const & operand, auto const op, Values32 const & expected, char const * const what ) {
        auto t{ receiver };
        op( t, operand );
        EXPECT_TRUE( matches( t, expected ) ) << what;
    } };
    auto const unite{ []( Bitmap & t, Bitmap const & o ) { t |= o; } };
    auto const intersect{ []( Bitmap & t, Bitmap const & o ) { t &= o; } };
    auto const exclusive{ []( Bitmap & t, Bitmap const & o ) { t ^= o; } };
    auto const subtract{ []( Bitmap & t, Bitmap const & o ) { t -= o; } };
    auto const check{ [ & ]( std::vector<std::uint16_t> const & lows_a, std::vector<std::uint16_t> const & lows_b, char const * const shape ) {
        auto const va{ in_chunk( lows_a, base ) };
        auto const vb{ in_chunk( lows_b, base ) };
        SCOPED_TRACE( ::testing::Message() << shape << " sa " << va.size() << " sb " << vb.size() );
        Bitmap a;
        a.add_many( va );
        Bitmap b;
        b.add_many( vb );
        auto const expected_or{ set_union_of( va, vb ) };
        auto const expected_and{ set_intersection_of( va, vb ) };
        auto const expected_xor{ set_symmetric_difference_of( va, vb ) };
        auto const expected_ab{ set_difference_of( va, vb ) };
        auto const expected_ba{ set_difference_of( vb, va ) };
        EXPECT_TRUE( matches( a | b, expected_or ) ) << "a | b";
        EXPECT_TRUE( matches( b | a, expected_or ) ) << "b | a";
        EXPECT_TRUE( matches( a & b, expected_and ) ) << "a & b";
        EXPECT_TRUE( matches( b & a, expected_and ) ) << "b & a";
        EXPECT_TRUE( matches( a ^ b, expected_xor ) ) << "a ^ b";
        EXPECT_TRUE( matches( b ^ a, expected_xor ) ) << "b ^ a";
        EXPECT_TRUE( matches( a - b, expected_ab ) ) << "a - b";
        EXPECT_TRUE( matches( b - a, expected_ba ) ) << "b - a";
        EXPECT_EQ( a.intersects( b ), !expected_and.empty() );
        EXPECT_EQ( b.intersects( a ), !expected_and.empty() );
        in_place( a, b, unite, expected_or, "a |= b" );
        in_place( b, a, unite, expected_or, "b |= a" );
        in_place( a, b, intersect, expected_and, "a &= b" );
        in_place( b, a, intersect, expected_and, "b &= a" );
        in_place( a, b, exclusive, expected_xor, "a ^= b" );
        in_place( a, b, subtract, expected_ab, "a -= b" );
        in_place( b, a, subtract, expected_ba, "b -= a" );
    } };
    constexpr std::size_t ratios[]{ detail::kSkewedMergeRatio, detail::kSkewedIntersectsRatio, detail::kSkewedVectorMergeRatio, detail::kSkewedIntersectRatioThreshold, detail::kSkewedVectorDifferenceRatio };
    for ( std::size_t const longer : { std::size_t{ 256 }, std::size_t{ 1000 }, std::size_t{ 2000 }, std::size_t{ 4000 } } ) {
        for ( std::size_t const ratio : ratios ) {
            for ( std::size_t const shorter : { longer / ratio - 1, longer / ratio, longer / ratio + 1 } ) {
                auto const spread{ distinct_lows( rng, longer, 0, 65536 ) };
                check( distinct_lows( rng, shorter, 0, 65536 ), spread, "interleaved" );
                auto subset{ spread };
                std::ranges::shuffle( subset, rng );
                subset.resize( shorter );
                std::ranges::sort( subset );
                check( subset, spread, "subset" );
                check( distinct_lows( rng, shorter, 0, 32768 ), distinct_lows( rng, longer, 32768, 65536 ), "below" );
                check( distinct_lows( rng, shorter, 32768, 65536 ), distinct_lows( rng, longer, 0, 32768 ), "above" );
                auto edges{ distinct_lows( rng, shorter, 1, 65535 ) };
                edges.insert( edges.begin(), 0 );
                edges.push_back( 65535 );
                check( edges, spread, "chunk ends" );
                // A gallop that opens within three values of the long side's end, or of its start, cannot probe three ahead.
                for ( std::size_t const count : { std::size_t{ 1 }, std::size_t{ 2 }, std::size_t{ 3 }, std::size_t{ 4 }, std::size_t{ 5 } } ) {
                    check( { spread.end() - static_cast<std::ptrdiff_t>( count ), spread.end() }, spread, "the long side's last values" );
                    check( { spread.begin(), spread.begin() + static_cast<std::ptrdiff_t>( count ) }, spread, "the long side's first values" );
                    auto both{ std::vector<std::uint16_t>( spread.begin(), spread.begin() + static_cast<std::ptrdiff_t>( count ) ) };
                    both.insert( both.end(), spread.end() - static_cast<std::ptrdiff_t>( count ), spread.end() );
                    check( both, spread, "the long side's first and last values" );
                }
            }
        }
        check( {}, distinct_lows( rng, longer, 0, 65536 ), "empty" );
    }
    for ( std::size_t const low : { std::size_t{ 200 }, std::size_t{ 201 }, std::size_t{ 202 }, std::size_t{ 203 } } ) {
        for ( std::size_t const high : { std::size_t{ 1 }, std::size_t{ 2 }, std::size_t{ 3 } } ) {
            auto const [ first, second ] { tail_pair( rng, low, high ) };
            check( first, second, "tail" );
        }
    }
}

TEST( KernelCoverage, SkewedArrayMergesMatchReference ) { skewed_merges_case<Bitmap32>(); }
TEST( KernelCoverage, SkewedArrayMergesMatchReferenceCow ) { skewed_merges_case<CowBitmap32>(); }
TEST( KernelCoverage, SkewedArrayMergesMatchReferenceLazyCow ) { skewed_merges_case<LazyCowBitmap32>(); }

// One to nine values taken out in place of an array of 1 to 70 that no other bitmap shares: values it holds and values
// drawn at random, on both sides of the sizes at which the difference starts to search. The chunk before them loses its
// only value, so the arrays after it also move down in the table.
template <typename Bitmap>
void few_values_out_of_small_arrays_case() {
    std::mt19937_64 rng{ 0xF3A };
    for ( std::size_t held{ 1 }; held <= 70; ++held ) {
        for ( std::size_t taken{ 1 }; taken <= 9; ++taken ) {
            for ( std::uint32_t const span : { 90U, 65536U } ) {
                Values32 receiver{ 5 };
                Values32 operand { 5 };
                for ( std::uint32_t const base : { 0x10000U, 0x30000U } ) {
                    auto const lows{ distinct_lows( rng, held, 0, span ) };
                    auto out{ distinct_lows( rng, taken, 0, span ) };
                    if ( base == 0x30000U && taken <= held ) {
                        out = lows;
                        std::ranges::shuffle( out, rng );
                        out.resize( taken );
                        std::ranges::sort( out );
                    }
                    auto const kept_from{ in_chunk( lows, base ) };
                    auto const taken_out{ in_chunk( out, base ) };
                    receiver.insert( receiver.end(), kept_from.begin(), kept_from.end() );
                    operand .insert( operand .end(), taken_out.begin(), taken_out.end() );
                }
                SCOPED_TRACE( ::testing::Message() << "held " << held << " taken " << taken << " span " << span );
                Bitmap t;
                t.add_many( receiver );
                Bitmap o;
                o.add_many( operand );
                auto const expected{ set_difference_of( receiver, operand ) };
                t -= o;
                EXPECT_TRUE( matches( t, expected ) );
                t -= o;
                EXPECT_TRUE( matches( t, expected ) ) << "the values are already gone";
                EXPECT_TRUE( matches( o, operand ) ) << "the operand is only read";
            }
        }
    }
}

TEST( KernelCoverage, FewValuesOutOfSmallArraysMatchReference ) { few_values_out_of_small_arrays_case<Bitmap32>(); }
TEST( KernelCoverage, FewValuesOutOfSmallArraysMatchReferenceCow ) { few_values_out_of_small_arrays_case<CowBitmap32>(); }
TEST( KernelCoverage, FewValuesOutOfSmallArraysMatchReferenceLazyCow ) { few_values_out_of_small_arrays_case<LazyCowBitmap32>(); }

// ---------------------------------------------------------------------------
// bitset AND bitset -> (usually) array, swept over the result's bits per 64-bit word.
// ---------------------------------------------------------------------------

struct word_pair {
    std::array<std::uint64_t, 1024> a, b, both;
};

// `overlap_words` words are fully shared (clustered) or every word shares exactly
// `bits` positions (spread); outside the shared bits the operands never overlap, so
// the intersection is exactly the shared set.
[[nodiscard]] word_pair make_word_pair( unsigned const bits, bool const clustered, std::mt19937_64 & rng ) {
    word_pair w{};
    auto const cluster_words{ ( bits * 1024U + 32U ) / 64U };
    for ( std::size_t i{ 0 }; i < 1024; ++i ) {
        std::uint64_t shared{ 0 };
        if ( clustered ) {
            shared = i < cluster_words ? ~std::uint64_t{ 0 } : 0;
        } else {
            while ( static_cast<unsigned>( std::popcount( shared ) ) < bits ) { shared |= std::uint64_t{ 1 } << ( rng() % 64 ); }
        }
        auto const rest{ ~shared };
        auto const split{ rng() };
        w.a[ i ] = shared | ( rest & split );
        w.b[ i ] = shared | ( rest & ~split & rng() );
        w.both[ i ] = shared;
    }
    return w;
}

[[nodiscard]] Values32 values_of_words( std::array<std::uint64_t, 1024> const & words, std::uint32_t const base ) {
    Values32 values;
    for ( std::size_t i{ 0 }; i < words.size(); ++i ) {
        for ( auto w{ words[ i ] }; w != 0; w &= w - 1 ) {
            values.push_back( base + static_cast<std::uint32_t>( i * 64 + std::countr_zero( w ) ) );
        }
    }
    return values;
}

TEST( KernelCoverage, BitsetAndBitsetAcrossDensities ) {
    std::mt19937_64 rng{ 0xB175E7 };
    for ( bool const clustered : { false, true } ) {
        for ( unsigned bits{ 0 }; bits <= 64; ++bits ) {
            SCOPED_TRACE( ::testing::Message() << ( clustered ? "clustered" : "spread" ) << " bits/word " << bits );
            constexpr std::uint32_t base{ 0x20000U };
            auto const w{ make_word_pair( bits, clustered, rng ) };
            auto const va{ values_of_words( w.a, base ) };
            auto const vb{ values_of_words( w.b, base ) };
            auto const expected{ values_of_words( w.both, base ) };
            ASSERT_GT( va.size(), 4096U );
            ASSERT_GT( vb.size(), 4096U );
            Bitmap32 a, b;
            a.add_many( va );
            b.add_many( vb );
            EXPECT_TRUE( matches( a & b, expected ) ) << "operator&";
            EXPECT_TRUE( matches( b & a, expected ) ) << "operator& swapped";
            { auto t{ a }; t &= b; EXPECT_TRUE( matches( t, expected ) ) << "operator&="; }
            EXPECT_EQ( a.intersects( b ), !expected.empty() );
        }
    }
}

// ---------------------------------------------------------------------------
// The extraction of a bitset intersection straight into an exactly sized array, on every arm: the portable
// branchless decoder (all four values-per-word variants) and the AVX-512 decoder where the CPU has it.
// ---------------------------------------------------------------------------

void expect_intersection_extracted( std::array<std::uint64_t, 1024> const & words1, std::array<std::uint64_t, 1024> const & words2, std::size_t const n ) {
    std::vector<std::uint16_t> expected;
    for ( std::size_t i{ 0 }; i < n; ++i ) {
        for ( auto w{ words1[ i ] & words2[ i ] }; w != 0; w &= w - 1 ) { expected.push_back( static_cast<std::uint16_t>( i * 64 + std::countr_zero( w ) ) ); }
    }
    constexpr std::size_t guard{ 8 };
    constexpr std::uint16_t canary{ 0xCAFE };
    auto const check{ [ & ]( auto && extract, char const * const what ) {
        std::vector<std::uint16_t> storage( guard + expected.size() + guard, canary );
        extract( storage.data() + guard );
        EXPECT_TRUE( std::equal( expected.begin(), expected.end(), storage.begin() + guard ) ) << what;
        EXPECT_TRUE( std::all_of( storage.begin(), storage.begin() + guard, [ & ]( auto const v ) { return v == canary; } ) ) << what << ": wrote before the output";
        EXPECT_TRUE( std::all_of( storage.begin() + guard + expected.size(), storage.end(), [ & ]( auto const v ) { return v == canary; } ) ) << what << ": wrote past the output";
    } };
    // `n` is also the length of a partial block, so the group tails and the final plain loop run.
    check( [ & ]( std::uint16_t * const out ) { detail::extract_intersection_setbits_portable( words1.data(), words2.data(), n, out, expected.size() ); }, "portable" );
    check( [ & ]( std::uint16_t * const out ) { detail::extract_intersection_setbits( words1.data(), words2.data(), n, out, expected.size() ); }, "dispatched" );
#if FRSR_ROARING_X86_V4
    if ( detail::have_x86_v4() ) {
        check( [ & ]( std::uint16_t * const out ) {
            EXPECT_EQ( detail::x86_v4::extract_intersection_setbits_uint16( words1.data(), words2.data(), n, out, expected.size() ), expected.size() );
        }, "avx512" );
    }
#endif
}

TEST( KernelCoverage, BitsetIntersectionExtractionAcrossDensities ) {
    std::mt19937_64 rng{ 0xE57AC7 };
    for ( bool const clustered : { false, true } ) {
        for ( unsigned bits{ 1 }; bits <= 64; ++bits ) {
            SCOPED_TRACE( ::testing::Message() << ( clustered ? "clustered" : "spread" ) << " bits/word " << bits );
            auto const w{ make_word_pair( bits, clustered, rng ) };
            expect_intersection_extracted( w.a, w.b, 1024 );
        }
    }
}

// Words of arbitrary density, empty stretches and full words mixed in the same block, and partial lengths.
TEST( KernelCoverage, BitsetIntersectionExtractionMixedWords ) {
    std::mt19937_64 rng{ 0x31D };
    for ( int trial{ 0 }; trial < 600; ++trial ) {
        std::array<std::uint64_t, 1024> a{}, b{};
        auto const thinning{ static_cast<unsigned>( rng() % 7 ) };   // how many times b's words are thinned out
        for ( std::size_t i{ 0 }; i < 1024; ++i ) {
            switch ( rng() % 6 ) {
                case 0: break;
                case 1: a[ i ] = b[ i ] = ~std::uint64_t{ 0 }; break;
                default:
                    a[ i ] = rng() | rng();
                    b[ i ] = rng();
                    for ( unsigned k{ 0 }; k < thinning; ++k ) { b[ i ] &= rng(); }
                    break;
            }
        }
        for ( std::size_t const n : { std::size_t{ 1024 }, std::size_t{ 1023 }, std::size_t{ 1021 }, std::size_t{ 37 }, std::size_t{ 4 }, std::size_t{ 3 }, std::size_t{ 1 } } ) {
            SCOPED_TRACE( ::testing::Message() << "trial " << trial << " thinning " << thinning << " n " << n );
            expect_intersection_extracted( a, b, n );
        }
    }
}

// ---------------------------------------------------------------------------
// The AVX-512 extraction of a bitset into the values it holds, 16- and 64-bit: zero words spread out, in stretches,
// between groups of nonzero words or after the last value, and lengths that end inside a group of eight words.
// ---------------------------------------------------------------------------

#if FRSR_ROARING_X86_V4

using block_words = std::array<std::uint64_t, 1024>;

// About `card` set bits: at random over the block, at random over its first card * 4 bits, in runs of 16 at
// 16-aligned starts, packed into every other word with the words between them zero, or at random within some
// groups of eight words, the other groups zero, or as whole words of 64 set bits.
[[nodiscard]] block_words sparse_block( std::mt19937_64 & rng, std::size_t const card, unsigned const shape ) {
    block_words words{};
    auto const set{ [ & ]( std::size_t const bit ) { words[ bit / 64 ] |= std::uint64_t{ 1 } << ( bit % 64 ); } };
    for ( std::size_t k{ 0 }; k < card; ++k ) {
        switch ( shape ) {
            case 0:
                set( rng() % 65536 );
                break;
            case 1:
                set( rng() % std::min<std::size_t>( 65536, card * 4 ) );
                break;
            case 2:
                set( ( rng() % 4096 ) * 16 + k % 16 );
                break;
            case 3: {
                auto const every_other_word{ rng() % 512 };
                auto const bit{ rng() % 64 };
                set( every_other_word * 128 + bit );
                break;
            }
            case 4: {
                auto const group{ rng() % 16 };
                auto const bit{ rng() % 512 };
                set( group * 4096 + bit );
                break;
            }
            default:
                words[ rng() % 1024 ] = ~std::uint64_t{ 0 };
                break;
        }
    }
    return words;
}

void expect_setbits_extracted( block_words const & words, std::size_t const n ) {
    std::vector<std::uint16_t> expected;
    for ( std::size_t i{ 0 }; i < n; ++i ) {
        for ( auto w{ words[ i ] }; w != 0; w &= w - 1 ) {
            expected.emplace_back( static_cast<std::uint16_t>( i * 64 + std::countr_zero( w ) ) );
        }
    }
    constexpr std::size_t guard{ 8 };
    constexpr std::uint16_t canary{ 0xCAFE };
    std::vector<std::uint16_t> storage( guard + expected.size() + guard, canary );
    detail::x86_v4::extract_setbits_uint16( words.data(), n, storage.data() + guard, expected.size() );
    EXPECT_TRUE( std::equal( expected.begin(), expected.end(), storage.begin() + guard ) );
    EXPECT_TRUE( std::all_of( storage.begin(), storage.begin() + guard, [ & ]( auto const v ) { return v == canary; } ) ) << "wrote before the output";
    EXPECT_TRUE( std::all_of( storage.begin() + static_cast<std::ptrdiff_t>( guard + expected.size() ), storage.end(), [ & ]( auto const v ) { return v == canary; } ) ) << "wrote past the output";
}

#if FRSR_ROARING_ENABLE_U64_DECODERS
TEST( KernelCoverage, BitsetExtractionUint64SparsePrefix ) {
    if ( !detail::have_x86_v4() ) {
        GTEST_SKIP() << "no AVX-512 VBMI2";
    }
    block_words words{};
    words[ 900 ]  = std::uint64_t{ 1 } << 5U;
    words[ 1021 ] = ( std::uint64_t{ 1 } << 63U ) | 1U;
    words[ 1023 ] = std::uint64_t{ 1 } << 63U;
    std::uint64_t const base{ std::uint64_t{ 7 } << 32U };
    std::array const expected{ base + 900 * 64 + 5, base + 1021 * 64, base + 1021 * 64 + 63, base + 1023 * 64 + 63 };
    constexpr std::uint64_t canary{ 0xCAFE'F00D'CAFE'F00DULL };
    std::array<std::uint64_t, 12> storage;
    storage.fill( canary );
    auto const * const end{ detail::x86_v4::extract_setbits_uint64( words.data(), words.size(), storage.data() + 4, expected.size(), base ) };
    ASSERT_EQ( end, storage.data() + 4 + expected.size() );
    EXPECT_TRUE( std::equal( expected.begin(), expected.end(), storage.begin() + 4 ) );
    EXPECT_EQ( storage[ 3 ], canary );
    EXPECT_TRUE( std::all_of( storage.begin() + 8, storage.end(), [ & ]( auto const v ) { return v == canary; } ) ) << "wrote past the output";
}

// The last words of a block holding 50 and 57 values: the block of 16 that ends the output is written in full, its
// second store included, and nothing lands past it.
TEST( KernelCoverage, BitsetExtractionUint64LastWord ) {
    if ( !detail::have_x86_v4() ) {
        GTEST_SKIP() << "no AVX-512 VBMI2";
    }
    for ( unsigned const bits : { 50U, 57U } ) {
        SCOPED_TRACE( ::testing::Message() << "bits " << bits );
        block_words words{};
        words[ 1023 ] = ( std::uint64_t{ 1 } << bits ) - 1U;
        std::uint64_t const base{ std::uint64_t{ 5 } << 32U };
        constexpr std::size_t guard{ 8 };
        constexpr std::uint64_t canary{ 0xCAFE'F00D'CAFE'F00DULL };
        std::vector<std::uint64_t> storage( guard + bits + guard, canary );
        auto * const first{ storage.data() + guard };
        auto const * const end{ detail::x86_v4::extract_setbits_uint64( words.data(), words.size(), first, bits, base ) };
        ASSERT_EQ( end, first + bits );
        for ( unsigned bit{ 0 }; bit < bits; ++bit ) {
            EXPECT_EQ( first[ bit ], base + 1023 * 64 + bit );
        }
        EXPECT_TRUE( std::all_of( storage.begin(), storage.begin() + guard, [ & ]( auto const v ) { return v == canary; } ) ) << "wrote before the output";
        EXPECT_TRUE( std::all_of( storage.end() - guard, storage.end(), [ & ]( auto const v ) { return v == canary; } ) ) << "wrote past the output";
    }
}
#endif // FRSR_ROARING_ENABLE_U64_DECODERS

// A group of eight words in which no word holds more than one value: every lane nonzero, and zero words around the
// largest value of a block.
TEST( KernelCoverage, BitsetExtractionSingleValueGroups ) {
    if ( !detail::have_x86_v4() ) {
        GTEST_SKIP() << "no AVX-512 VBMI2";
    }
    block_words last_value{};
    last_value[ 1017 ] = 1U;
    last_value[ 1023 ] = std::uint64_t{ 1 } << 63U;
    expect_setbits_extracted( last_value, last_value.size() );
    block_words all_lanes{};
    for ( std::size_t i{ 0 }; i < 8; ++i ) {
        all_lanes[ i ] = std::uint64_t{ 1 } << ( i * 7 );
    }
    expect_setbits_extracted( all_lanes, all_lanes.size() );
}

// A bitset in the last chunk of the key space, up to the largest key.
TEST( KernelCoverage, Uint64ToVectorOfBitsetInLastChunk ) {
    std::uint64_t const base{ 0xFFFF'FFFF'FFFF'0000ULL };
    Bitmap64 bitmap;
    for ( std::uint64_t low{ 0 }; low < 65536; low += 2 ) {
        std::ignore = bitmap.add( base + low );
    }
    std::ignore = bitmap.add( ~std::uint64_t{ 0 } );
    ASSERT_EQ( bitmap.statistics().bitset_containers, 1U );
    auto const values{ bitmap.to_vector() };
    ASSERT_EQ( values.size(), 32769U );
    EXPECT_EQ( values[ 0 ], base );
    EXPECT_EQ( values[ 1 ], base + 2 );
    EXPECT_EQ( values[ 32768 ], ~std::uint64_t{ 0 } );
}

// An intersection of two bitsets that leaves one value keeps the bitset (unless the build demotes it), and to_vector() scans past its zero words.
TEST( KernelCoverage, Uint64ToVectorOfSparseIntersection ) {
    std::uint64_t const base{ std::uint64_t{ 3 } << 40U };
    Bitmap64 even_and_last;
    Bitmap64 odd;
    for ( std::uint64_t low{ 0 }; low < 65536; ++low ) {
        if ( low % 2 == 0 || low == 65535 ) {
            std::ignore = even_and_last.add( base + low );
        }
        if ( low % 2 == 1 ) {
            std::ignore = odd.add( base + low );
        }
    }
    even_and_last &= odd;
    ASSERT_EQ( even_and_last.statistics().bitset_containers, detail::kAndInplaceDemoteLimit == 0 ? 1U : 0U );
    auto const values{ even_and_last.to_vector() };
    ASSERT_EQ( values.size(), 1U );
    EXPECT_EQ( values[ 0 ], base + 65535 );
}

// A block whose values lie in its first words: the stretch of nonzero words ends inside the first eight, at them, inside
// the next eight, at sixteen or past it, with or without a value far behind it.
TEST( KernelCoverage, BitsetExtractionLeadingWords ) {
    if ( !detail::have_x86_v4() ) {
        GTEST_SKIP() << "no AVX-512 VBMI2";
    }
    for ( std::size_t const leading : std::initializer_list<std::size_t>{ 7, 8, 9, 15, 16, 17, 24 } ) {
        for ( bool const far_value : { false, true } ) {
            block_words words{};
            for ( std::size_t i{ 0 }; i < leading; ++i ) {
                words[ i ] = ( std::uint64_t{ 1 } << ( i % 64 ) ) | ( std::uint64_t{ 1 } << 63U );
            }
            if ( far_value ) {
                words[ 900 ] = 1U;
            }
            for ( std::size_t const n : std::initializer_list<std::size_t>{ 1024, 24, 16, 12, 8 } ) {
                SCOPED_TRACE( ::testing::Message() << "leading " << leading << " far " << far_value << " n " << n );
                expect_setbits_extracted( words, n );
            }
        }
    }
}

TEST( KernelCoverage, BitsetExtractionSparse ) {
    if ( !detail::have_x86_v4() ) {
        GTEST_SKIP() << "no AVX-512 VBMI2";
    }
    std::mt19937_64 rng{ 0x5E7B175 };
    for ( std::size_t const card : { 1, 16, 100, 1000, 1024, 2047, 2048, 2049, 3000, 4096, 6000 } ) {
        for ( unsigned shape{ 0 }; shape < 6; ++shape ) {
            for ( int trial{ 0 }; trial < 8; ++trial ) {
                auto const words{ sparse_block( rng, card, shape ) };
                for ( std::size_t const n : { std::size_t{ 1024 }, std::size_t{ 1021 }, std::size_t{ 13 }, std::size_t{ 8 }, std::size_t{ 5 } } ) {
                    SCOPED_TRACE( ::testing::Message() << "card " << card << " shape " << shape << " trial " << trial << " n " << n );
                    expect_setbits_extracted( words, n );
                }
            }
        }
    }
}

#if FRSR_ROARING_ENABLE_U64_DECODERS
TEST( KernelCoverage, BitsetExtractionUint64 ) {
    if ( !detail::have_x86_v4() ) {
        GTEST_SKIP() << "no AVX-512 VBMI2";
    }
    std::mt19937_64 rng{ 0x64B175 };
    for ( int trial{ 0 }; trial < 300; ++trial ) {
        block_words words{};
        for ( auto & word : words ) {
            switch ( rng() % 6 ) {
                case 0:
                    break;
                case 1:
                    word = ~std::uint64_t{ 0 };
                    break;
                case 2:
                    word = rng() & rng() & rng();
                    break;
                default:
                    word = rng();
                    for ( auto thin{ trial % 4 }; thin > 0; --thin ) {
                        word &= rng() | rng();
                    }
                    break;
            }
        }
        auto const base{ ( std::uint64_t{ 0xABCDE } << 32 ) | ( ( rng() & 0xFFFF ) << 16 ) };
        for ( std::size_t const n : { std::size_t{ 1024 }, std::size_t{ 1021 }, std::size_t{ 3 } } ) {
            SCOPED_TRACE( ::testing::Message() << "trial " << trial << " n " << n );
            std::vector<std::uint64_t> expected;
            for ( std::size_t i{ 0 }; i < n; ++i ) {
                for ( auto w{ words[ i ] }; w != 0; w &= w - 1 ) {
                    expected.emplace_back( base + i * 64 + static_cast<std::uint64_t>( std::countr_zero( w ) ) );
                }
            }
            constexpr std::size_t guard{ 8 };
            constexpr std::uint64_t canary{ 0xCAFE'F00D'CAFE'F00DULL };
            std::vector<std::uint64_t> storage( guard + expected.size() + guard, canary );
            auto const * const end{ detail::x86_v4::extract_setbits_uint64( words.data(), n, storage.data() + guard, expected.size(), base ) };
            ASSERT_EQ( static_cast<std::size_t>( end - ( storage.data() + guard ) ), expected.size() );
            EXPECT_TRUE( std::equal( expected.begin(), expected.end(), storage.begin() + guard ) );
            EXPECT_TRUE( std::all_of( storage.begin(), storage.begin() + guard, [ & ]( auto const v ) { return v == canary; } ) ) << "wrote before the output";
            EXPECT_TRUE( std::all_of( storage.begin() + static_cast<std::ptrdiff_t>( guard + expected.size() ), storage.end(), [ & ]( auto const v ) { return v == canary; } ) ) << "wrote past the output";
        }
    }
}
#endif // FRSR_ROARING_ENABLE_U64_DECODERS

#endif // FRSR_ROARING_X86_V4

// ---------------------------------------------------------------------------
// Small-array export into a caller's buffer: every cardinality around the vector
// widths, misaligned destinations, a guarded buffer, and the top chunk.
// ---------------------------------------------------------------------------

template <typename Bitmap>
void expect_export_exact( Bitmap const & bm, std::vector<typename Bitmap::key_type> const & expected ) {
    using key_type = typename Bitmap::key_type;
    constexpr std::size_t guard{ 32 };
    constexpr key_type canary{ static_cast<key_type>( 0xDEADBEEFDEADBEEFULL ) };
    for ( std::size_t const misalign : { 0, 1, 2, 3, 5, 7, 15 } ) {
        std::vector<key_type> buffer( guard + misalign + expected.size() + guard, canary );
        std::span const out{ buffer.data() + guard + misalign, expected.size() };
        auto const written{ bm.to_array_into( out ) };
        ASSERT_EQ( written, expected.size() ) << "misalign " << misalign;
        EXPECT_TRUE( std::equal( expected.begin(), expected.end(), out.begin() ) ) << "misalign " << misalign;
        EXPECT_TRUE( std::all_of( buffer.begin(), out.data() ? buffer.begin() + guard + misalign : buffer.begin(), [&]( auto v ) { return v == canary; } ) )
            << "wrote before the output, misalign " << misalign;
        EXPECT_TRUE( std::all_of( buffer.begin() + guard + misalign + expected.size(), buffer.end(), [&]( auto v ) { return v == canary; } ) )
            << "wrote past the output, misalign " << misalign;
    }
}

template <typename Bitmap>
void export_small_arrays_case() {
    using key_type = typename Bitmap::key_type;
    std::mt19937_64 rng{ 0xE5B027 };
    constexpr key_type bases[]{
        0, static_cast<key_type>( 0xFFFF0000ULL ), static_cast<key_type>( 0x00010000ULL ), static_cast<key_type>( ~key_type{ 0 } & ~key_type{ 0xFFFF } )
    };
    for ( auto const base : bases ) {
        for ( std::size_t n{ 0 }; n <= 80; ++n ) {
            SCOPED_TRACE( ::testing::Message() << "base " << static_cast<unsigned long long>( base ) << " n " << n );
            for ( auto const p : { pattern::random, pattern::one_run, pattern::every_third } ) {
                auto const values{ in_chunk<key_type>( make_pattern( p, n, rng ), base ) };
                Bitmap bm;
                bm.add_many( values );
                expect_export_exact( bm, values );
            }
        }
    }
    // Many tiny containers in one export, the shape the per-container decode setup
    // dominates: 4096 chunks of 1..16 values.
    std::vector<key_type> values;
    for ( std::size_t chunk{ 0 }; chunk < 4096; ++chunk ) {
        auto const base{ static_cast<key_type>( chunk << 16 ) };
        auto const n{ 1 + rng() % 16 };
        for ( auto const low : make_pattern( pattern::random, n, rng ) ) { values.push_back( static_cast<key_type>( base + low ) ); }
    }
    Bitmap bm;
    bm.add_many( values );
    expect_export_exact( bm, values );
}

TEST( KernelCoverage, SmallArrayExport32 ) { export_small_arrays_case<Bitmap32>(); }
TEST( KernelCoverage, SmallArrayExport64 ) { export_small_arrays_case<Bitmap64>(); }

// A sparse bitset demotes to the array of the same values at every cardinality around the break-even of the
// vector decoder (1024), whichever decoder serves it.
template <typename Bitmap>
void bitset_demotion_case() {
    using key_type = typename Bitmap::key_type;
    std::mt19937_64 rng{ 0xDE507E };
    for ( std::size_t const cardinality : { 1, 2, 63, 1023, 1024, 1025, 4000, 4095 } ) {
        SCOPED_TRACE( ::testing::Message() << cardinality << " values" );
        auto const values{ in_chunk<key_type>( make_pattern( pattern::random, cardinality, rng ), key_type{ 3 } << 16 ) };
        Bitmap bm;
        bm.add_many( values );
        bm.optimize_for_speed( 1 ); // every array into a bitset
        expect_export_exact( bm, values );
        bm.optimize();              // and the sparse ones back into arrays
        expect_export_exact( bm, values );
    }
}

TEST( KernelCoverage, BitsetDemotion32 ) { bitset_demotion_case<Bitmap32>(); }
TEST( KernelCoverage, BitsetDemotion64 ) { bitset_demotion_case<Bitmap64>(); }

// Runs of lengths around the block the run decoder writes at a time (it writes a long run in blocks, the last one over the
// end of the one before it), alone in a chunk and one after the other in a chunk, at every misalignment of the output.
template <typename Bitmap>
void export_runs_case() {
    using key_type = typename Bitmap::key_type;
    constexpr std::uint32_t lengths[]{ 1, 2, 3, 7, 8, 9, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1000, 4097, 65535, 65536 };
    std::vector<key_type> values;
    std::size_t chunk{ 0 };
    for ( auto const length : lengths ) {
        auto const base{ static_cast<key_type>( chunk++ ) << 16 };
        auto const first{ length <= 60000 ? std::uint32_t{ 3 } : std::uint32_t{ 0 } };
        for ( std::uint32_t i{ 0 }; i < length; ++i ) { values.push_back( base + first + i ); }
    }
    auto const base{ static_cast<key_type>( chunk++ ) << 16 };
    std::uint32_t at{ 0 };
    for ( auto const length : { 127U, 128U, 129U, 300U, 1U, 256U, 2U, 5000U } ) {
        for ( std::uint32_t i{ 0 }; i < length; ++i ) { values.push_back( base + at + i ); }
        at += length + 2;
    }
    Bitmap bm;
    bm.add_many( values );
    bm.optimize();
    expect_export_exact( bm, values );
    // Each length on its own, so that no neighbour hides a write past the end of the run.
    for ( auto const length : lengths ) {
        std::vector<key_type> one;
        for ( std::uint32_t i{ 0 }; i < length; ++i ) { one.push_back( static_cast<key_type>( 7U ) + i ); }
        Bitmap single;
        single.add_many( one );
        single.optimize();
        expect_export_exact( single, one );
    }
}

TEST( KernelCoverage, RunExport32 ) { export_runs_case<Bitmap32>(); }
TEST( KernelCoverage, RunExport64 ) { export_runs_case<Bitmap64>(); }

// An array whose values crowd into few words against a bitset of empty, full, half-filled and single-bit words, in both
// polarities and both ways: into a new bitmap and in place.
template <typename Bitmap>
void dense_array_against_bitset_case() {
    std::mt19937_64 rng{ 0xDA75E };
    for ( std::uint32_t const stride : { 1U, 2U, 3U, 4U, 8U, 9U, 16U, 31U } ) {
        for ( std::uint32_t const count : { 1U, 2U, 100U, 1000U, 2048U, 4000U, 4096U } ) {
            SCOPED_TRACE( ::testing::Message() << "stride " << stride << " count " << count );
            Values32 array_values;
            for ( std::uint32_t i{ 0 }; i < count && 5U + i * stride < 65536U; ++i ) { array_values.push_back( 5U + i * stride ); }
            Values32 bitset_values;
            auto const shape{ static_cast<unsigned>( rng() % 4 ) };
            for ( std::uint32_t word{ 0 }; word < 1024; ++word ) {
                std::uint64_t bits{ 0 };
                switch ( ( word + shape ) % 4 ) {
                    case 0: bits = 0; break;
                    case 1: bits = ~std::uint64_t{ 0 }; break;
                    case 2: bits = rng(); break;
                    default: bits = std::uint64_t{ 1 } << ( rng() % 64 ); break;
                }
                for ( auto w{ bits }; w != 0; w &= w - 1 ) { bitset_values.push_back( word * 64U + static_cast<std::uint32_t>( std::countr_zero( w ) ) ); }
            }
            Values32 expected_and, expected_andnot;
            std::ranges::set_intersection( array_values, bitset_values, std::back_inserter( expected_and ) );
            std::ranges::set_difference( array_values, bitset_values, std::back_inserter( expected_andnot ) );
            auto const as_values{ []( auto const & bitmap ) { auto const values{ bitmap.to_vector() }; return Values32( values.begin(), values.end() ); } };
            auto const make_array{ [ & ] { Bitmap bitmap; bitmap.add_many( array_values ); return bitmap; } };
            Bitmap bitset_bitmap;
            bitset_bitmap.add_many( bitset_values );
            ASSERT_EQ( as_values( make_array() & bitset_bitmap ), expected_and );
            ASSERT_EQ( as_values( make_array() - bitset_bitmap ), expected_andnot );
            { auto sole{ make_array() }; sole &= bitset_bitmap; ASSERT_EQ( as_values( sole ), expected_and ); }
            { auto sole{ make_array() }; sole -= bitset_bitmap; ASSERT_EQ( as_values( sole ), expected_andnot ); }
        }
    }
}

TEST( KernelCoverage, DenseArrayAgainstBitset32 ) { dense_array_against_bitset_case<Bitmap32>(); }
TEST( KernelCoverage, DenseArrayAgainstBitsetCow32 ) { dense_array_against_bitset_case<CowBitmap32>(); }
TEST( KernelCoverage, DenseArrayAgainstBitsetLazyCow32 ) { dense_array_against_bitset_case<LazyCowBitmap32>(); }

// ---------------------------------------------------------------------------
// Big target |= few keys: the target holds 1000 containers of every kind, the
// operand 1..125 keys that hit existing keys, fall between them, or lie before/after
// (124 keys is the largest operand taken key by key, 125 the smallest merged; only the
// existing and between modes have that many candidate keys).
// ---------------------------------------------------------------------------

enum class key_mode : std::uint8_t { existing, between, before, after, mixed };

constexpr std::uint32_t target_first_key{ 10 };
constexpr std::size_t   target_chunks{ 1000 };

[[nodiscard]] Values32 make_target_values( std::mt19937_64 & rng, Values32 & fulls ) {
    Values32 values;
    for ( std::size_t i{ 0 }; i < target_chunks; ++i ) {
        auto const base{ ( target_first_key + 2 * static_cast<std::uint32_t>( i ) ) << 16 };
        switch ( i % 4 ) {
            case 0: // array
                for ( auto const low : make_pattern( pattern::random, 100, rng ) ) { values.push_back( base + low ); }
                break;
            case 1: // bitset
                for ( auto const low : make_pattern( pattern::random, 6000, rng ) ) { values.push_back( base + low ); }
                break;
            case 2: // runs
                for ( std::uint32_t r{ 0 }; r < 5; ++r ) {
                    for ( std::uint32_t k{ 0 }; k < 150; ++k ) { values.push_back( base + r * 5000 + k ); }
                }
                break;
            case 3: // full, on every tenth such chunk (a few dozen of them) the rest runs
                if ( i % 40 == 3 ) {
                    for ( std::uint32_t k{ 0 }; k < 65536; ++k ) { values.push_back( base + k ); }
                    fulls.push_back( base );
                } else {
                    for ( std::uint32_t k{ 1000 }; k < 3000; ++k ) { values.push_back( base + k ); }
                }
                break;
        }
    }
    return values;
}

template <typename Bitmap>
[[nodiscard]] Bitmap make_big_target( Values32 const & values ) {
    Bitmap target;
    target.add_many( values );
    target.optimize(); // arrays/runs/full chunks settle in their run form where that is smaller
    return target;
}

// Every key the target does not hold, or does, in the places `mode` names: before the
// first key (10 of them), between the existing ones, after the last (50), or the
// existing ones themselves.
[[nodiscard]] std::vector<std::uint32_t> candidate_keys( key_mode const mode ) {
    std::vector<std::uint32_t> keys;
    switch ( mode ) {
        case key_mode::before:
            for ( std::uint32_t k{ 0 }; k < target_first_key; ++k ) { keys.push_back( k ); }
            break;
        case key_mode::after:
            for ( std::uint32_t k{ 0 }; k < 50; ++k ) { keys.push_back( target_first_key + 2 * static_cast<std::uint32_t>( target_chunks ) + k ); }
            break;
        default:
            for ( std::uint32_t i{ 0 }; i < target_chunks; ++i ) {
                keys.push_back( target_first_key + 2 * i + ( mode == key_mode::between ? 1U : 0U ) );
            }
            break;
    }
    return keys;
}

[[nodiscard]] Values32 make_few_values( std::size_t const keys, key_mode const mode, std::mt19937_64 & rng ) {
    Values32 values;
    std::map<key_mode, std::vector<std::uint32_t>> pools;
    for ( auto const m : { key_mode::existing, key_mode::between, key_mode::before, key_mode::after } ) {
        pools[ m ] = candidate_keys( m );
        std::ranges::shuffle( pools[ m ], rng );
    }
    for ( std::size_t k{ 0 }; k < keys; ++k ) {
        auto const which{ mode == key_mode::mixed ? static_cast<key_mode>( k % 4 ) : mode };
        auto & pool{ pools[ which ] };
        if ( pool.empty() ) { continue; } // a mode with fewer candidate keys than asked for
        auto const key{ pool.back() };
        pool.pop_back();
        auto const base{ key << 16 };
        switch ( k % 3 ) {
            case 0: for ( auto const low : make_pattern( pattern::random, 50, rng ) ) { values.push_back( base + low ); } break;
            case 1: for ( auto const low : make_pattern( pattern::random, 5000, rng ) ) { values.push_back( base + low ); } break;
            default: for ( std::uint32_t i{ 0 }; i < 4000; ++i ) { values.push_back( base + 100 + i ); } break;
        }
    }
    return sorted_unique( std::move( values ) );
}

template <typename Bitmap>
void big_by_few_case() {
    std::mt19937_64 rng{ 0xB16B };
    Values32 fulls;
    auto const target_values{ sorted_unique( make_target_values( rng, fulls ) ) };
    auto const target{ make_big_target<Bitmap>( target_values ) };
    ASSERT_TRUE( matches( target, target_values ) );
    ASSERT_GE( target.container_count(), target_chunks );

    for ( std::size_t const keys : { 1, 2, 4, 8, 16, 20, 32, 124, 125 } ) {
        for ( auto const mode : { key_mode::existing, key_mode::between, key_mode::before, key_mode::after, key_mode::mixed } ) {
            SCOPED_TRACE( ::testing::Message() << keys << " keys, mode " << int( mode ) );
            auto const few_values{ make_few_values( keys, mode, rng ) };
            Bitmap few;
            few.add_many( few_values );
            if ( mode == key_mode::existing || mode == key_mode::between ) {
                ASSERT_EQ( few.container_count(), keys ) << "the operand must hold the number of keys the case names";
            }
            auto const expected{ set_union_of( target_values, few_values ) };

            // Unshared: the target is a private copy of the prebuilt one (a value copy
            // under value semantics, a payload-sharing copy under CoW).
            {
                auto t{ target };
                t |= few;
                EXPECT_TRUE( matches( t, expected ) );
                // Mutating the result must never reach the original or the operand.
                (void)t.add( 0xFFFFFFFFU );
                t.remove_closed_range( target_first_key << 16, ( target_first_key + 40 ) << 16 );
                EXPECT_TRUE( matches( target, target_values ) ) << "the source of the copy changed";
                EXPECT_TRUE( matches( few, few_values ) ) << "the operand changed";
            }
            // Shared: another copy stays alive across the union and is checked after.
            {
                auto t{ target };
                auto const sibling{ t };
                t |= few;
                EXPECT_TRUE( matches( t, expected ) );
                EXPECT_TRUE( matches( sibling, target_values ) ) << "a sharing copy changed under |=";
                auto u{ sibling };
                u |= few;
                (void)t.add( 123456789U );
                EXPECT_TRUE( matches( u, expected ) ) << "a later copy was affected by another copy's write";
            }
            // The few-by-big direction (operand larger than the receiver).
            {
                auto t{ few };
                t |= target;
                EXPECT_TRUE( matches( t, expected ) );
            }
            // Self-aliasing through a copy.
            {
                auto t{ target };
                auto const same{ t };
                t |= same;
                EXPECT_TRUE( matches( t, target_values ) );
            }
        }
    }
}

TEST( KernelCoverage, BigByFewUnion )          { big_by_few_case<Bitmap32>(); }
TEST( KernelCoverage, BigByFewUnionCow )       { big_by_few_case<CowBitmap32>(); }
TEST( KernelCoverage, BigByFewUnionLazyCow )   { big_by_few_case<LazyCowBitmap32>(); }

// ---------------------------------------------------------------------------
// Array |= array with spare capacity in the receiver, including unions that
// overflow the array limit and must settle as a bitset.
// ---------------------------------------------------------------------------

TEST( KernelCoverage, ArrayInplaceUnionWithSpareCapacity ) {
    std::mt19937_64 rng{ 0x5ACE };
    constexpr std::size_t sizes[]{ 32, 33, 100, 1000, 2000, 2048, 3000, 4000, 4096 };
    constexpr std::uint32_t base{ 5U << 16 };
    for ( auto const la : sizes ) {
        for ( auto const lb : sizes ) {
            for ( unsigned const overlap_percent : { 0U, 50U, 100U } ) {
                SCOPED_TRACE( ::testing::Message() << "la " << la << " lb " << lb << " overlap " << overlap_percent << '%' );
                auto const lows_a{ make_pattern( pattern::random, la, rng ) };
                // The shared part of b comes from a, the rest from outside a.
                auto const shared_count{ std::min( lb * overlap_percent / 100U, la ) };
                std::vector<std::uint16_t> lows_b;
                {
                    auto pool{ lows_a };
                    std::ranges::shuffle( pool, rng );
                    lows_b.assign( pool.begin(), pool.begin() + static_cast<std::ptrdiff_t>( shared_count ) );
                    auto const rest{ random_outside( lb - shared_count, lows_a, rng ) };
                    lows_b.insert( lows_b.end(), rest.begin(), rest.end() );
                    std::ranges::sort( lows_b );
                }
                auto const va{ in_chunk( lows_a, base ) };
                auto const vb{ in_chunk( lows_b, base ) };
                auto const expected{ set_union_of( va, vb ) };

                for ( auto const how : all_layouts ) {
                    auto a{ build_with_layout<Bitmap32>( va, how, rng ) };
                    auto const b{ build_with_layout<Bitmap32>( vb, layout::bulk, rng ) };
                    a |= b;
                    ASSERT_TRUE( matches( a, expected ) ) << "layout " << int( how );
                    ASSERT_TRUE( matches( b, vb ) );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Array | array across the array limit: operand totals on both sides of it, and unions that land on
// either side of it whatever the total (shared values pull a large total back under it).
// ---------------------------------------------------------------------------

template <typename Bitmap>
void array_union_across_limit_case() {
    std::mt19937_64 rng{ 0x11117 };
    constexpr std::size_t sizes[]{ 1, 100, 1000, 2000, 2047, 2048, 2049, 3000, 4000, 4095 };
    constexpr std::uint32_t base{ 7U << 16 };
    for ( auto const la : sizes ) {
        for ( auto const lb : sizes ) {
            for ( unsigned const overlap_percent : { 0U, 25U, 50U, 100U } ) {
                SCOPED_TRACE( ::testing::Message() << "la " << la << " lb " << lb << " overlap " << overlap_percent << '%' );
                auto const lows_a{ make_pattern( pattern::random, la, rng ) };
                auto const shared_count{ std::min( lb * overlap_percent / 100U, la ) };
                std::vector<std::uint16_t> lows_b;
                {
                    auto pool{ lows_a };
                    std::ranges::shuffle( pool, rng );
                    lows_b.assign( pool.begin(), pool.begin() + static_cast<std::ptrdiff_t>( shared_count ) );
                    auto const rest{ random_outside( lb - shared_count, lows_a, rng ) };
                    lows_b.insert( lows_b.end(), rest.begin(), rest.end() );
                    std::ranges::sort( lows_b );
                }
                auto const va{ in_chunk( lows_a, base ) };
                auto const vb{ in_chunk( lows_b, base ) };
                auto const expected{ set_union_of( va, vb ) };
                auto const a{ build_with_layout<Bitmap>( va, layout::bulk, rng ) };
                auto const b{ build_with_layout<Bitmap>( vb, layout::bulk, rng ) };

                auto const united{ a | b };
                ASSERT_TRUE( matches( united, expected ) ) << "operator|";
                // The result's bounds are what a later operation prunes by.
                EXPECT_TRUE( united.contains( expected.front() ) );
                EXPECT_TRUE( united.contains( expected.back() ) );
                EXPECT_EQ( united.front(), expected.front() );
                EXPECT_EQ( united.back(), expected.back() );
                EXPECT_TRUE( matches( united & a, va ) ) << "union & first operand";
                EXPECT_TRUE( matches( united - b, set_difference_of( expected, vb ) ) ) << "union - second operand";
            }
        }
    }
}

TEST( KernelCoverage, ArrayUnionAcrossArrayLimit32 )    { array_union_across_limit_case<Bitmap32>(); }
TEST( KernelCoverage, ArrayUnionAcrossArrayLimitCow32 ) { array_union_across_limit_case<CowBitmap32>(); }

// ---------------------------------------------------------------------------
// Run counting over sorted values, with and without the early-exit cap.
// ---------------------------------------------------------------------------

[[nodiscard]] std::size_t naive_run_count( std::vector<std::uint16_t> const & v ) {
    std::size_t runs{ 0 };
    for ( std::size_t i{ 0 }; i < v.size(); ++i ) {
        if ( i == 0 || static_cast<unsigned>( v[ i ] ) != static_cast<unsigned>( v[ i - 1 ] ) + 1U ) { ++runs; }
    }
    return runs;
}

TEST( KernelCoverage, RunCountMatchesNaive ) {
    using layout_t = detail::default_layout<std::uint32_t>;
    std::mt19937_64 rng{ 0x2U };
    constexpr auto npos{ std::numeric_limits<std::size_t>::max() };
    EXPECT_EQ( detail::run_count_from_sorted_values<layout_t>( {} ), 0U );
    for ( int trial{ 0 }; trial < 1000; ++trial ) {
        auto const p{ all_patterns[ rng() % all_patterns.size() ] };
        auto const n{ array_sizes[ rng() % std::size(array_sizes) ] };
        auto values{ make_pattern( p, n, rng ) };
        if ( trial % 5 == 0 ) { // exercise the top of the 16-bit range, where value + 1 wraps
            for ( std::uint16_t v{ 0xFFF0 }; v != 0; ++v ) { values.push_back( v ); }
            values = sorted_unique( std::move( values ) );
        }
        auto const exact{ naive_run_count( values ) };
        EXPECT_EQ( detail::run_count_from_sorted_values<layout_t>( values ), exact ) << name_of( p ) << '/' << n;
        for ( std::size_t const cap : { std::size_t{ 1 }, std::size_t{ 2 }, exact, exact + 1, exact / 2 + 1 } ) {
            if ( cap == 0 ) { continue; }
            EXPECT_EQ( detail::run_count_from_sorted_values<layout_t>( values, cap ), std::min( exact, cap ) )
                << name_of( p ) << '/' << n << " cap " << cap;
        }
        EXPECT_EQ( detail::run_count_from_sorted_values<layout_t>( values, npos ), exact );
    }
}

// ---------------------------------------------------------------------------
// Run counting and bit counting over the words of a bitset, with and without the early-exit cap.
// ---------------------------------------------------------------------------

[[nodiscard]] std::size_t naive_run_count_of_words( std::vector<std::uint64_t> const & words ) {
    std::size_t runs{ 0 };
    bool previous{ false };
    for ( auto const word : words ) {
        for ( unsigned bit{ 0 }; bit < 64; ++bit ) {
            bool const set{ ( ( word >> bit ) & 1U ) != 0 };
            runs += set && !previous;
            previous = set;
        }
    }
    return runs;
}

[[nodiscard]] std::vector<std::uint64_t> words_of_shape( std::size_t const n, int const shape, std::mt19937_64 & rng ) {
    std::vector<std::uint64_t> words( n );
    for ( std::size_t i{ 0 }; i < n; ++i ) {
        switch ( shape ) {
            case 0: words[ i ] = rng(); break;                                           // random
            case 1: words[ i ] = rng() & rng() & rng(); break;                           // sparse
            case 2: words[ i ] = ~std::uint64_t{ 0 }; break;                             // one run over every word
            case 3: words[ i ] = 0xAAAAAAAAAAAAAAAAULL; break;                           // a run of one bit at every second place
            case 4: words[ i ] = i % 3 == 0 ? ~std::uint64_t{ 0 } : std::uint64_t{ 0 }; break;   // runs that end at word edges
            default: words[ i ] = ( i & 1U ) != 0 ? std::uint64_t{ 1 } << 63 : std::uint64_t{ 1 }; break;   // runs that straddle word edges
        }
    }
    return words;
}

TEST( KernelCoverage, RunCountFromBitsetWordsMatchesNaive ) {
    using layout_t = detail::default_layout<std::uint32_t>;
    std::mt19937_64 rng{ 0x5EED };
    constexpr auto npos{ std::numeric_limits<std::size_t>::max() };
    EXPECT_EQ( detail::run_count_from_bitset_words<layout_t>( {} ), 0U );
    // the sizes straddle the blocks the count steps by (one word, then 64 at a time, then 8, then one)
    for ( std::size_t const n : { 1U, 2U, 7U, 8U, 9U, 10U, 63U, 64U, 65U, 66U, 72U, 73U, 74U, 129U, 130U, 1023U, 1024U, 1100U } ) {
        for ( int shape{ 0 }; shape < 6; ++shape ) {
            auto const words{ words_of_shape( n, shape, rng ) };
            auto const exact{ naive_run_count_of_words( words ) };
            EXPECT_EQ( detail::run_count_from_bitset_words<layout_t>( words ), exact ) << n << " words, shape " << shape;
            for ( std::size_t const cap : { std::size_t{ 1 }, std::size_t{ 2 }, std::size_t{ 100 }, exact, exact + 1, exact / 2 + 1 } ) {
                if ( cap == 0 ) { continue; }
                EXPECT_EQ( detail::run_count_from_bitset_words<layout_t>( words, cap ), std::min( exact, cap ) )
                    << n << " words, shape " << shape << ", cap " << cap;
            }
            EXPECT_EQ( detail::run_count_from_bitset_words<layout_t>( words, npos ), exact );
        }
    }
}

TEST( KernelCoverage, PopcountWordsMatchesNaive ) {
    std::mt19937_64 rng{ 0x909C };
    EXPECT_EQ( detail::popcount_words( nullptr, 0 ), 0U );
    for ( std::size_t const n : { 1U, 2U, 7U, 8U, 9U, 63U, 64U, 65U, 1023U, 1024U, 2048U } ) {
        for ( int shape{ 0 }; shape < 6; ++shape ) {
            auto const words{ words_of_shape( n, shape, rng ) };
            std::size_t exact{ 0 };
            for ( auto const word : words ) { exact += std::bitset<64>( word ).count(); }
            EXPECT_EQ( detail::popcount_words( words.data(), words.size() ), exact ) << n << " words, shape " << shape;
        }
    }
}

// ---------------------------------------------------------------------------
// Unions of run containers with run containers and with arrays, through the operators that merge them.
// ---------------------------------------------------------------------------

namespace {
struct closed_range { std::uint32_t first, last; };

// A bitmap whose one chunk holds exactly the ranges (a run container: the runs are what is smallest) and the values.
[[nodiscard]] Bitmap32 bitmap_of_runs( std::vector<closed_range> const & ranges ) {
    Bitmap32 bm;
    for ( auto const & r : ranges ) { bm.add_closed_range( r.first, r.last ); }
    return bm;
}
[[nodiscard]] Values32 values_of_runs( std::vector<closed_range> const & ranges ) {
    std::set<std::uint32_t> all;
    for ( auto const & r : ranges ) { for ( auto v{ r.first }; v <= r.last; ++v ) { all.insert( v ); } }
    return { all.begin(), all.end() };
}
} // namespace

TEST( KernelCoverage, RunUnionsWithRunsAndArraysMatchReference ) {
    struct run_union_case { std::vector<closed_range> runs; std::vector<closed_range> other_runs; Values32 values; };
    std::vector<run_union_case> const cases{
        // touching runs merge, a run inside the other is absorbed, the edges of the chunk are held
        { { { 10, 20 }, { 30, 40 } }, { { 21, 29 } }, { 5, 41, 42, 65535 } },
        { { { 10, 20 } }, { { 12, 15 }, { 21, 25 }, { 27, 30 } }, { 9, 26, 31 } },
        { { { 0, 3 }, { 65532, 65535 } }, { { 4, 65531 } }, {} },
        { { { 0, 0 }, { 2, 2 }, { 65535, 65535 } }, { { 1, 1 }, { 65534, 65534 } }, { 0, 1, 3 } },
        { { { 100, 200 } }, { { 100, 200 } }, { 100, 150, 200, 201 } },
        { { { 100, 200 }, { 300, 400 }, { 500, 600 } }, { { 201, 299 }, { 401, 499 } }, { 99, 601, 602 } },
        { { { 7, 7 } }, { { 9, 9 } }, { 8 } },
        { { { 1000, 1010 } }, { { 5, 6 } }, { 1011, 1012, 1013, 2000 } },
    };
    for ( auto const & c : cases ) {
        SCOPED_TRACE( ::testing::Message() << "runs " << c.runs.size() << ", other runs " << c.other_runs.size() << ", values " << c.values.size() );
        auto const left{ bitmap_of_runs( c.runs ) };
        auto const right{ bitmap_of_runs( c.other_runs ) };
        Bitmap32 values;
        values.add_many( c.values );
        auto const left_values{ values_of_runs( c.runs ) };
        auto const right_values{ values_of_runs( c.other_runs ) };
        ASSERT_TRUE( matches( left, left_values ) );
        ASSERT_TRUE( matches( right, right_values ) );
        auto const run_run{ set_union_of( left_values, right_values ) };
        auto const run_array{ set_union_of( left_values, c.values ) };
        auto const array_run{ set_union_of( c.values, left_values ) };
        EXPECT_TRUE( matches( left | right, run_run ) ) << "run | run";
        EXPECT_TRUE( matches( right | left, run_run ) ) << "run | run, the other way";
        { auto t{ left }; t |= right; EXPECT_TRUE( matches( t, run_run ) ) << "run |= run"; }
        EXPECT_TRUE( matches( left | values, run_array ) ) << "run | array";
        EXPECT_TRUE( matches( values | left, array_run ) ) << "array | run";
        { auto t{ left }; t |= values; EXPECT_TRUE( matches( t, run_array ) ) << "run |= array"; }
        { auto t{ values }; t |= left; EXPECT_TRUE( matches( t, array_run ) ) << "array |= run"; }
    }
}

TEST( KernelCoverage, RunUnionsWithRunsAndArraysRandom ) {
    std::mt19937_64 rng{ 0xA0B1 };
    for ( int trial{ 0 }; trial < 400; ++trial ) {
        auto const ranges{ [ & ]( std::size_t const count ) {
            std::vector<closed_range> r;
            std::uint32_t at{ static_cast<std::uint32_t>( rng() % 50 ) };
            for ( std::size_t i{ 0 }; i < count && at < 65536; ++i ) {
                auto const last{ std::min<std::uint32_t>( 65535, at + static_cast<std::uint32_t>( rng() % ( 1 + 400 ) ) ) };
                r.push_back( { at, last } );
                at = last + 2 + static_cast<std::uint32_t>( rng() % 300 );   // 1 or more apart: a gap of one value is still two runs
            }
            return r;
        } };
        auto const a_ranges{ ranges( 1 + rng() % 40 ) };
        auto const b_ranges{ ranges( 1 + rng() % 40 ) };
        Values32 values;
        for ( std::size_t i{ 0 }, n{ rng() % 120 }; i < n; ++i ) { values.push_back( static_cast<std::uint32_t>( rng() % 65536 ) ); }
        values = sorted_unique( std::move( values ) );
        auto const a{ bitmap_of_runs( a_ranges ) };
        auto const b{ bitmap_of_runs( b_ranges ) };
        Bitmap32 v;
        v.add_many( values );
        SCOPED_TRACE( ::testing::Message() << "trial " << trial );
        EXPECT_TRUE( matches( a | b, set_union_of( values_of_runs( a_ranges ), values_of_runs( b_ranges ) ) ) );
        EXPECT_TRUE( matches( a | v, set_union_of( values_of_runs( a_ranges ), values ) ) );
        { auto t{ a }; t |= v; EXPECT_TRUE( matches( t, set_union_of( values_of_runs( a_ranges ), values ) ) ); }
        { auto t{ v }; t |= a; EXPECT_TRUE( matches( t, set_union_of( values_of_runs( a_ranges ), values ) ) ); }
    }
}

// ---------------------------------------------------------------------------
// Intersections of arrays that hold runs of consecutive values at every offset against each other: the vector kernels meet
// blocks of eight values that are equal, partly equal and not equal, whatever the offset of the second array.
// ---------------------------------------------------------------------------

TEST( KernelCoverage, ArrayIntersectionsOfConsecutiveValuesAtEveryOffset ) {
    constexpr std::uint32_t chunk{ 5U << 16 };
    for ( std::uint32_t const length_a : { 8U, 9U, 15U, 16U, 17U, 40U, 63U, 100U, 257U } ) {
        for ( std::uint32_t const length_b : { 8U, 9U, 16U, 17U, 33U, 100U, 300U } ) {
            for ( std::int32_t offset{ -20 }; offset <= 40; ++offset ) {
                SCOPED_TRACE( ::testing::Message() << length_a << " values against " << length_b << " at offset " << offset );
                Bitmap32 a, b;
                Values32 va, vb;
                for ( std::uint32_t i{ 0 }; i < length_a; ++i ) { va.push_back( chunk + 100 + i ); }
                for ( std::uint32_t i{ 0 }; i < length_b; ++i ) { vb.push_back( chunk + static_cast<std::uint32_t>( 100 + offset ) + i ); }
                // a value at a time: the chunks stay arrays
                for ( auto const v : va ) { std::ignore = a.add( v ); }
                for ( auto const v : vb ) { std::ignore = b.add( v ); }
                auto const expected{ set_intersection_of( va, vb ) };
                EXPECT_TRUE( matches( a & b, expected ) ) << "operator&";
                EXPECT_TRUE( matches( b & a, expected ) ) << "operator&, the other way";
                { auto t{ a }; t &= b; EXPECT_TRUE( matches( t, expected ) ) << "operator&="; }
                { auto t{ b }; t &= a; EXPECT_TRUE( matches( t, expected ) ) << "operator&=, the other way"; }
                EXPECT_EQ( a.and_cardinality( b ), expected.size() );
                EXPECT_EQ( b.and_cardinality( a ), expected.size() );
                EXPECT_EQ( a.xor_cardinality( b ), va.size() + vb.size() - 2 * expected.size() );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// In-place unions of small arrays that hold spare room, across every pair of lengths up to forty and the lengths
// at which the merge changes direction (the held values moved up and merged forwards, or merged backwards).
// ---------------------------------------------------------------------------

TEST( KernelCoverage, InPlaceUnionOfSmallArraysWithSpareRoom ) {
    std::mt19937_64 rng{ 0x5FA1 };
    for ( std::size_t na{ 1 }; na <= 40; ++na ) {
        for ( std::size_t nb{ 1 }; nb <= 40; ++nb ) {
            for ( int const overlap : { 0, 1, 2 } ) {   // none, half, all of b held by a
                SCOPED_TRACE( ::testing::Message() << na << " values |= " << nb << ", overlap " << overlap );
                auto va{ make_pattern( pattern::random, na, rng ) };
                std::vector<std::uint16_t> vb;
                if ( overlap == 2 ) {
                    vb.assign( va.begin(), va.begin() + static_cast<std::ptrdiff_t>( std::min( nb, na ) ) );
                } else {
                    auto const own{ make_pattern( pattern::random, nb, rng ) };
                    vb = own;
                    if ( overlap == 1 ) { for ( std::size_t i{ 0 }; i < std::min( nb, na ) / 2; ++i ) { vb[ i ] = va[ i ]; } vb = sorted_unique( std::move( vb ) ); }
                }
                Values32 a32( va.begin(), va.end() ), b32( vb.begin(), vb.end() );
                auto const a{ build_with_layout<Bitmap32>( a32, layout::spare_capacity, rng ) };
                auto const b{ build_with_layout<Bitmap32>( b32, layout::bulk, rng ) };
                auto const expected{ set_union_of( a32, b32 ) };
                auto t{ a };
                t |= b;
                EXPECT_TRUE( matches( t, expected ) );
                auto u{ build_with_layout<LazyCowBitmap32>( a32, layout::spare_capacity, rng ) };
                u |= build_with_layout<LazyCowBitmap32>( b32, layout::bulk, rng );
                EXPECT_TRUE( matches( u, expected ) );
            }
        }
    }
}

// The same at the other key widths: the merge's element type is the width of the key's low part (a byte for the narrowest
// bitmap, two bytes for the others), and the lengths either side of eight (one pair in the narrowest bitmap reaches its
// array limit of sixty-three values) are the ones at which the merge changes direction on x86-64.
template <typename Bitmap>
void in_place_union_of_small_arrays_case() {
    using key_type = typename Bitmap::key_type;
    constexpr std::size_t domain{ std::min<std::size_t>( std::size_t{ std::numeric_limits<key_type>::max() }, 60'000U ) + 1U };
    std::mt19937_64 rng{ 0x5FA2 };
    auto const draw{ [ & ]( std::size_t const count ) {
        std::vector<key_type> values;
        while ( values.size() < count ) {
            values.push_back( static_cast<key_type>( rng() % domain ) );
            values = sorted_unique( std::move( values ) );
        }
        return values;
    } };
    for ( std::size_t na{ 1 }; na <= 36; ++na ) {
        for ( std::size_t nb{ 1 }; nb <= 36; ++nb ) {
            for ( int const overlap : { 0, 1, 2 } ) {   // none, half, all of b held by a
                SCOPED_TRACE( ::testing::Message() << na << " values |= " << nb << ", overlap " << overlap );
                auto const va{ draw( na ) };
                std::vector<key_type> vb;
                if ( overlap == 2 ) {
                    vb.assign( va.begin(), va.begin() + static_cast<std::ptrdiff_t>( std::min( nb, na ) ) );
                } else {
                    vb = draw( nb );
                    if ( overlap == 1 ) { for ( std::size_t i{ 0 }; i < std::min( nb, na ) / 2; ++i ) { vb[ i ] = va[ i ]; } vb = sorted_unique( std::move( vb ) ); }
                }
                auto const expected{ set_union_of( va, vb ) };
                auto t{ build_with_layout<Bitmap>( va, layout::spare_capacity, rng ) };
                t |= build_with_layout<Bitmap>( vb, layout::bulk, rng );
                EXPECT_TRUE( matches( t, expected ) );
            }
        }
    }
}
TEST( KernelCoverage, InPlaceUnionOfSmallArraysWithSpareRoom8 ) { in_place_union_of_small_arrays_case<bitmap<std::uint8_t>>(); }
TEST( KernelCoverage, InPlaceUnionOfSmallArraysWithSpareRoom64 ) { in_place_union_of_small_arrays_case<Bitmap64>(); }

// In-place unions of arrays of very different lengths, with the length ratio on either side of the ones at which the merge
// changes direction (4 and 30), in both orders, sharing none, half or all of the shorter one.
TEST( KernelCoverage, InPlaceUnionOfSkewedArrays ) {
    std::mt19937_64 rng{ 0x5CE7 };
    for ( auto const [ shorter, longer ] : { std::pair{ 500U, 2000U }, std::pair{ 128U, 2000U }, std::pair{ 128U, 3500U }, std::pair{ 100U, 3000U }, std::pair{ 100U, 3001U },
                                             std::pair{ 100U, 3100U }, std::pair{ 8U, 256U }, std::pair{ 32U, 2000U }, std::pair{ 3U, 2000U }, std::pair{ 1000U, 3999U }, std::pair{ 700U, 2800U } } ) {
        for ( int const overlap : { 0, 1, 2 } ) {   // none, half, all of the shorter one held by the longer
            for ( bool const longer_held : { true, false } ) {
                SCOPED_TRACE( ::testing::Message() << shorter << " and " << longer << ", overlap " << overlap << ( longer_held ? ", the longer one held" : ", the shorter one held" ) );
                auto const vb{ make_pattern( pattern::random, longer, rng ) };
                std::vector<std::uint16_t> va;
                if ( overlap == 2 ) {
                    for ( std::size_t i{ 0 }; i < vb.size() && va.size() < shorter; i += std::max<std::size_t>( 1, vb.size() / shorter ) ) { va.push_back( vb[ i ] ); }
                } else {
                    va = make_pattern( pattern::random, shorter, rng );
                    if ( overlap == 1 ) { for ( std::size_t i{ 0 }; i < va.size() / 2; ++i ) { va[ i ] = vb[ i * ( vb.size() / va.size() ) ]; } va = sorted_unique( std::move( va ) ); }
                }
                Values32 held32( ( longer_held ? vb : va ).begin(), ( longer_held ? vb : va ).end() );
                Values32 other32( ( longer_held ? va : vb ).begin(), ( longer_held ? va : vb ).end() );
                auto const expected{ set_union_of( held32, other32 ) };
                auto const held{ build_with_layout<Bitmap32>( held32, layout::spare_capacity, rng ) };
                auto const other{ build_with_layout<Bitmap32>( other32, layout::bulk, rng ) };
                auto t{ held };
                t |= other;
                EXPECT_TRUE( matches( t, expected ) );
                auto u{ build_with_layout<LazyCowBitmap32>( held32, layout::spare_capacity, rng ) };
                u |= build_with_layout<LazyCowBitmap32>( other32, layout::bulk, rng );
                EXPECT_TRUE( matches( u, expected ) );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// An array against a list of runs, with few and many runs to each array value: the run list is stepped through a run at a
// time for a few runs and searched for more, whichever way the walk is arranged.
// ---------------------------------------------------------------------------

TEST( KernelCoverage, ArrayAgainstRunsAtEveryDistance ) {
    constexpr std::uint32_t runs{ 1500 };
    constexpr std::uint32_t spacing{ 10 };
    Values32 run_values;
    for ( std::uint32_t r{ 0 }; r < runs; ++r ) {
        for ( std::uint32_t i{ 0 }; i < 3; ++i ) { run_values.push_back( r * spacing + i ); }
    }
    Bitmap32 run_bitmap;
    for ( std::uint32_t r{ 0 }; r < runs; ++r ) { run_bitmap.add_closed_range( r * spacing, r * spacing + 2 ); }
    ASSERT_TRUE( matches( run_bitmap, run_values ) );
    for ( std::uint32_t const distance : { 1U, 2U, 7U, 15U, 16U, 17U, 30U, 31U, 32U, 33U, 34U, 47U, 64U, 200U, 1499U } ) {
        // one value in a run and one between runs, every `distance` runs
        Values32 array_values;
        for ( std::uint32_t r{ 0 }; r < runs; r += distance ) {
            array_values.push_back( r * spacing + r % 3 );
            array_values.push_back( r * spacing + 5 );
        }
        array_values = sorted_unique( std::move( array_values ) );
        SCOPED_TRACE( ::testing::Message() << array_values.size() << " values, a run every " << distance );
        Bitmap32 array_bitmap;
        for ( auto const v : array_values ) { std::ignore = array_bitmap.add( v ); }
        ASSERT_TRUE( matches( array_bitmap, array_values ) );
        auto const expected_and{ set_intersection_of( array_values, run_values ) };
        auto const expected_sub{ set_difference_of( array_values, run_values ) };
        EXPECT_TRUE( matches( array_bitmap & run_bitmap, expected_and ) );
        EXPECT_TRUE( matches( run_bitmap & array_bitmap, expected_and ) );
        EXPECT_TRUE( matches( array_bitmap - run_bitmap, expected_sub ) );
        { auto t{ array_bitmap }; t &= run_bitmap; EXPECT_TRUE( matches( t, expected_and ) ); }
        { auto t{ array_bitmap }; t -= run_bitmap; EXPECT_TRUE( matches( t, expected_sub ) ); }
    }
}

// The array values to a run decide how an array and a list of runs are walked (value by value, in stretches of a run, or a
// stretch at a time bounded by gallops); every count of values to a run on either side of those limits, in both
// orientations, materialized and in place, for the intersection and the difference, against the oracle. The runs cover half of
// every period, the array values are random, and the edges (a value on the first and the last value of a run, below the
// first run and past the last) are always among them.
TEST( KernelCoverage, ArrayAgainstRunsAtEveryNumberOfValuesPerRun ) {
    std::mt19937_64 rng{ 0xA77A };
    for ( std::uint32_t const runs : { 1U, 3U, 16U, 100U } ) {
        auto const period{ 60'000U / runs };
        Values32 run_values;
        Bitmap32 run_bitmap;
        for ( std::uint32_t r{ 0 }; r < runs; ++r ) {
            auto const first{ 500U + r * period };
            run_bitmap.add_closed_range( first, first + period / 2U - 1U );
            for ( std::uint32_t v{ first }; v < first + period / 2U; ++v ) { run_values.push_back( v ); }
        }
        run_bitmap.optimize();
        ASSERT_EQ( run_bitmap.statistics().run_containers, 1U );
        for ( std::uint32_t const per_run : { 1U, 2U, 3U, 4U, 7U, 8U, 9U, 15U, 16U, 17U, 31U, 32U, 33U, 63U, 64U, 65U, 127U, 128U, 129U, 255U } ) {
            auto const wanted{ std::min<std::size_t>( 4'000U, static_cast<std::size_t>( per_run ) * runs ) };
            Values32 array_values{ 3U, 500U, 500U + period / 2U - 1U, 500U + period / 2U, 59'999U + 500U, 65'000U };
            while ( array_values.size() < wanted + 6U ) { array_values.push_back( static_cast<std::uint32_t>( rng() % 65'536U ) ); }
            array_values = sorted_unique( std::move( array_values ) );
            if ( array_values.size() > 4'000U ) { array_values.resize( 4'000U ); }
            SCOPED_TRACE( ::testing::Message() << array_values.size() << " values against " << runs << " runs" );
            Bitmap32 array_bitmap;
            for ( auto const v : array_values ) { std::ignore = array_bitmap.add( v ); }
            ASSERT_EQ( array_bitmap.statistics().array_containers, 1U );
            auto const expected_and{ set_intersection_of( array_values, run_values ) };
            auto const expected_sub{ set_difference_of( array_values, run_values ) };
            EXPECT_TRUE( matches( array_bitmap & run_bitmap, expected_and ) );
            EXPECT_TRUE( matches( run_bitmap & array_bitmap, expected_and ) );
            EXPECT_TRUE( matches( array_bitmap - run_bitmap, expected_sub ) );
            { auto t{ array_bitmap }; t &= run_bitmap; EXPECT_TRUE( matches( t, expected_and ) ); }
            { auto t{ array_bitmap }; t -= run_bitmap; EXPECT_TRUE( matches( t, expected_sub ) ); }
        }
    }
}

// ---------------------------------------------------------------------------
// shrink_to_fit after mass removal, then every kind of mutation.
// ---------------------------------------------------------------------------
// Run-list intersection counting: a run of one list that ends before the other's run ends must not
// hide the next run of its own list
// ---------------------------------------------------------------------------

TEST( KernelCoverage, RunIntersectionCardinalityMatchesNaive ) {
    using layout = detail::default_layout<std::uint32_t>;
    using run_type = run<std::uint16_t>;
    std::mt19937_64 rng{ 0x2A2A };
    auto const random_runs{ [ & ]( std::size_t const count ) {
        std::vector<run_type> runs;
        std::uint32_t at{ static_cast<std::uint32_t>( rng() % 50 ) };
        for ( std::size_t i{ 0 }; i < count && at < 65000; ++i ) {
            auto const length{ static_cast<std::uint32_t>( rng() % ( 1 + ( rng() % 3 == 0 ? 3000 : 40 ) ) ) };
            runs.push_back( { static_cast<std::uint16_t>( at ), static_cast<std::uint16_t>( at + length ) } );
            at += length + 2 + static_cast<std::uint32_t>( rng() % 60 );
        }
        return runs;
    } };
    {
        std::vector<run_type> const left{ { 0, 9 }, { 20, 29 } };
        std::vector<run_type> const right{ { 5, 24 } };
        EXPECT_EQ( ( detail::intersect_runs_cardinality<layout>( left.data(), left.size(), right.data(), right.size() ) ), 10U );
        EXPECT_EQ( ( detail::intersect_runs_cardinality<layout>( right.data(), right.size(), left.data(), left.size() ) ), 10U );
    }
    for ( int trial{ 0 }; trial < 3000; ++trial ) {
        auto const left { random_runs( rng() % 40 ) };
        auto const right{ random_runs( rng() % 40 ) };
        std::vector<bool> in_left( 65536 );
        for ( auto const & r : left ) { for ( std::uint32_t k{ r.begin }; k <= r.end; ++k ) { in_left[ k ] = true; } }
        std::size_t expected{ 0 };
        for ( auto const & r : right ) { for ( std::uint32_t k{ r.begin }; k <= r.end; ++k ) { expected += in_left[ k ]; } }
        ASSERT_EQ( ( detail::intersect_runs_cardinality<layout>( left.data(), left.size(), right.data(), right.size() ) ), expected ) << "trial " << trial;
    }
}

// The run-list intersection against a per-value oracle, over lists that mix many short runs with a few long
// ones in both orientations: the short runs inside a long one are copied across in one piece, and the runs
// around them, the run that ends together with the long one and the runs past it must come out unchanged.
TEST( KernelCoverage, RunIntersectionMatchesNaive ) {
    using layout = detail::default_layout<std::uint32_t>;
    using run_type = run<std::uint16_t>;
    std::mt19937_64 rng{ 0x3B3B };
    auto const random_runs{ [ & ]( std::size_t const count, std::uint32_t const short_length, std::uint32_t const long_length ) {
        std::vector<run_type> runs;
        std::uint32_t at{ static_cast<std::uint32_t>( rng() % 50 ) };
        for ( std::size_t i{ 0 }; i < count && at < 64000; ++i ) {
            auto const is_long{ rng() % 5 == 0 };
            auto const length{ static_cast<std::uint32_t>( rng() % ( 1 + ( is_long ? long_length : short_length ) ) ) };
            runs.push_back( { static_cast<std::uint16_t>( at ), static_cast<std::uint16_t>( at + length ) } );
            at += length + 2 + static_cast<std::uint32_t>( rng() % ( is_long ? 200 : 6 ) );
        }
        return runs;
    } };
    auto const values_of{ []( std::span<run_type const> const runs ) {
        std::vector<bool> present( 65536 );
        for ( auto const & r : runs ) { for ( std::uint32_t k{ r.begin }; k <= r.end; ++k ) { present[ k ] = true; } }
        return present;
    } };
    for ( int trial{ 0 }; trial < 3000; ++trial ) {
        auto const dense{ trial % 2 == 0 };
        // Every third trial pairs lists of nearly the same length, which are merged a run at a time.
        auto const balanced_count{ 1 + rng() % 60 };
        auto const left { random_runs( trial % 3 == 2 ? balanced_count : 1 + rng() % ( dense ? 400 : 30 ), dense ? 4 : 400, 3000 ) };
        auto const right{ random_runs( trial % 3 == 2 ? balanced_count + rng() % ( balanced_count + 1 ) : 1 + rng() % ( dense ? 12 : 400 ), dense ? 3000 : 4, 3000 ) };
        for ( auto const swap : { false, true } ) {
            auto const & lhs{ swap ? right : left };
            auto const & rhs{ swap ? left : right };
            std::vector<run_type> out( lhs.size() + rhs.size() );
            auto const result{ detail::intersect_runs<layout>( lhs.data(), lhs.size(), rhs.data(), rhs.size(), out.data() ) };
            ASSERT_LE( result.runs, out.size() );
            auto const in_lhs{ values_of( lhs ) };
            auto const in_rhs{ values_of( rhs ) };
            std::vector<bool> got( 65536 );
            std::size_t covered{ 0 };
            std::int64_t previous_end{ -1 };
            for ( std::size_t i{ 0 }; i < result.runs; ++i ) {
                ASSERT_LE( out[ i ].begin, out[ i ].end ) << "trial " << trial;
                ASSERT_GT( static_cast<std::int64_t>( out[ i ].begin ), previous_end ) << "runs out of order, trial " << trial;
                previous_end = out[ i ].end;
                for ( std::uint32_t k{ out[ i ].begin }; k <= out[ i ].end; ++k ) { got[ k ] = true; }
                covered += out[ i ].end - out[ i ].begin + 1U;
            }
            std::size_t expected{ 0 };
            for ( std::uint32_t k{ 0 }; k < 65536; ++k ) {
                ASSERT_EQ( got[ k ], in_lhs[ k ] && in_rhs[ k ] ) << "value " << k << ", trial " << trial << ( swap ? " swapped" : "" );
                expected += in_lhs[ k ] && in_rhs[ k ];
            }
            ASSERT_EQ( result.cardinality, expected ) << "trial " << trial;
            ASSERT_EQ( covered, expected ) << "trial " << trial;
        }
    }
}

// ---------------------------------------------------------------------------

template <typename Bitmap>
void shrink_then_mutate_case() {
    using key_type = typename Bitmap::key_type;
    std::mt19937_64 rng{ 0x5121 };
    constexpr std::size_t chunks{ 600 };
    std::vector<key_type> all;
    for ( std::size_t c{ 0 }; c < chunks; ++c ) {
        auto const base{ static_cast<key_type>( c * 3 ) << 16 };
        auto const n{ c % 3 == 0 ? 6000U : ( c % 3 == 1 ? 900U : 20U ) };
        for ( auto const low : make_pattern( pattern::random, n, rng ) ) { all.push_back( static_cast<key_type>( base + low ) ); }
    }
    all = sorted_unique( std::move( all ) );

    Bitmap bm;
    bm.add_many( all );
    // Mass removal: keep roughly one value in 32, and empty a third of the chunks.
    std::vector<key_type> kept, doomed;
    for ( auto const v : all ) {
        ( ( rng() % 32 == 0 && ( ( v >> 16 ) / 3 ) % 3 != 2 ) ? kept : doomed ).push_back( v );
    }
    bm.remove_many( doomed );
    ASSERT_TRUE( matches( bm, kept ) );

    auto const before_bytes{ bm.byte_size() };
    (void)bm.shrink_to_fit();
    EXPECT_LE( bm.byte_size(), before_bytes );
    ASSERT_TRUE( matches( bm, kept ) );
    for ( std::size_t i{ 0 }; i < kept.size(); i += 7 ) { EXPECT_TRUE( bm.contains( kept[ i ] ) ); }

    // Mutate after the shrink: point adds into shrunk arrays (forcing regrowth), a
    // range add, point removes, a union, an intersection and a difference.
    auto expected{ kept };
    for ( int i{ 0 }; i < 3000; ++i ) {
        auto const v{ static_cast<key_type>( all[ rng() % all.size() ] ) };
        if ( bm.add( v ) ) { expected.insert( std::ranges::lower_bound( expected, v ), v ); }
    }
    ASSERT_TRUE( matches( bm, expected ) );
    for ( int i{ 0 }; i < 500; ++i ) {
        auto const v{ expected[ rng() % expected.size() ] };
        if ( bm.remove( v ) ) { expected.erase( std::ranges::lower_bound( expected, v ) ); }
    }
    ASSERT_TRUE( matches( bm, expected ) );

    constexpr key_type range_begin{ static_cast<key_type>( 7U ) << 16 };
    constexpr key_type range_end{ ( static_cast<key_type>( 9U ) << 16 ) + 123 };
    bm.add_closed_range( range_begin, range_end );
    std::vector<key_type> range;
    for ( key_type v{ range_begin }; v <= range_end; ++v ) { range.push_back( v ); }
    expected = set_union_of( expected, range );
    ASSERT_TRUE( matches( bm, expected ) );

    Bitmap other;
    other.add_many( sorted_unique( [&] { std::vector<key_type> v; for ( std::size_t i{ 0 }; i < all.size(); i += 5 ) { v.push_back( all[ i ] ); } return v; }() ) );
    auto const other_values{ other.to_vector() };
    std::vector<key_type> const other_copy( other_values.begin(), other_values.end() );
    { auto t{ bm }; t |= other; EXPECT_TRUE( matches( t, set_union_of( expected, other_copy ) ) ); }
    { auto t{ bm }; t &= other; EXPECT_TRUE( matches( t, set_intersection_of( expected, other_copy ) ) ); }
    { auto t{ bm }; t -= other; EXPECT_TRUE( matches( t, set_difference_of( expected, other_copy ) ) ); }

    // Shrinking an emptied bitmap, and mutating it afterwards.
    Bitmap emptied;
    emptied.add_many( kept );
    emptied.remove_many( kept );
    (void)emptied.shrink_to_fit();
    EXPECT_TRUE( emptied.empty() );
    ASSERT_TRUE( emptied.add( 42 ) );
    EXPECT_TRUE( emptied.contains( 42 ) );
    EXPECT_EQ( emptied.size(), 1U );
}

TEST( KernelCoverage, ShrinkToFitThenMutate32 ) { shrink_then_mutate_case<Bitmap32>(); }
TEST( KernelCoverage, ShrinkToFitThenMutate64 ) { shrink_then_mutate_case<Bitmap64>(); }

// ---------------------------------------------------------------------------
// Flipping a closed range over sparse arrays: cardinalities around the array
// limit and around half of a chunk, ranges inside a chunk, over a whole chunk and
// across several. Only the contents are checked (the container kind the result
// settles in is the implementation's choice).
// ---------------------------------------------------------------------------

template <typename Bitmap>
void flip_sparse_case() {
    using key_type = typename Bitmap::key_type;
    std::mt19937_64 rng{ 0xF11B };
    constexpr key_type chunk{ 3 };
    constexpr key_type base{ chunk << 16 };
    struct range_t { key_type first, last; char const * name; };
    constexpr range_t ranges[]{
        { base,           base + 65535,                 "whole chunk" },
        { base + 5,       base + 65530,                 "inside, almost whole" },
        { base + 1000,    base + 20000,                 "inside, middle" },
        { base + 777,     base + 777,                   "single value" },
        { base + 65535,   base + 65535,                 "last value" },
        { base,           base,                         "first value" },
        { base - 10,      base + 65535 + 10,            "chunk and a margin each side" },
        { base + 100,     base + 2 * 65536 + 500,       "multi-chunk" },
        { base - 65536,   base + 65535 + 65536,         "three whole chunks" },
        { base + 65000,   base + 65536 + 600,           "chunk tail into the next" },
    };
    for ( std::size_t const cardinality : { 1, 2, 100, 2045, 2046, 2047, 3000, 4096 } ) {
        for ( auto const pat : { pattern::random, pattern::one_run, pattern::every_third } ) {
            auto const values{ in_chunk<key_type>( make_pattern( pat, cardinality, rng ), base ) };
            // Neighbouring chunks hold data too, so a multi-chunk flip mixes
            // existing and absent chunks.
            auto const neighbour{ in_chunk<key_type>( make_pattern( pattern::random, 100, rng ), static_cast<key_type>( base + 65536 ) ) };
            auto const before  { in_chunk<key_type>( make_pattern( pattern::random, 5000, rng ), static_cast<key_type>( base - 65536 ) ) };
            for ( bool const with_neighbours : { false, true } ) {
                auto all{ values };
                if ( with_neighbours ) { all = sorted_unique( [&] { auto v{ before }; v.insert( v.end(), values.begin(), values.end() ); v.insert( v.end(), neighbour.begin(), neighbour.end() ); return v; }() ); }
                for ( auto const & r : ranges ) {
                    SCOPED_TRACE( ::testing::Message() << "card " << cardinality << " " << name_of( pat ) << " neighbours " << with_neighbours << " range " << r.name );
                    std::vector<key_type> range;
                    for ( key_type v{ r.first }; v <= r.last; ++v ) { range.push_back( v ); }
                    auto const expected{ set_union_of( set_difference_of( all, range ), set_difference_of( range, all ) ) };
                    for ( bool const run_optimized : { false, true } ) {
                        Bitmap bm;
                        bm.add_many( all );
                        if ( run_optimized ) { bm.optimize(); }
                        bm.flip_closed_range( r.first, r.last );
                        ASSERT_TRUE( matches( bm, expected ) ) << "run_optimized " << run_optimized;
                        bm.flip_closed_range( r.first, r.last );
                        ASSERT_TRUE( matches( bm, all ) ) << "the second flip must restore the input";
                    }
                }
            }
        }
    }
}

TEST( KernelCoverage, FlipSparseArray32 ) { flip_sparse_case<Bitmap32>(); }
TEST( KernelCoverage, FlipSparseArray64 ) { flip_sparse_case<Bitmap64>(); }

// Every container form in, every boundary range: absent / array / bitset / run
// chunks flipped in place, then flipped back. The oracle is a membership map over
// the five chunks the ranges can touch.
template <typename Bitmap>
void flip_forms_case() {
    using key_type = typename Bitmap::key_type;
    std::mt19937_64 rng{ 0xF1195 };
    constexpr key_type base{ key_type{ 3 } << 16 };
    constexpr key_type window_begin{ base - 65'536 };
    auto const ranges{ flip_ranges<key_type>( base ) };
    for ( auto const & source : flip_sources( rng ) ) {
        auto const values{ in_chunk<key_type>( source.lows, base ) };
        for ( bool const run_optimized : { false, true } ) {
            for ( auto const & [first, last] : ranges ) {
                SCOPED_TRACE( ::testing::Message() << source.name << " range " << first - base << ".." << last - base << " run_optimized " << run_optimized );
                std::vector<bool> member( 5 * 65'536 );
                for ( auto const v : values ) { member[ v - window_begin ] = true; }
                for ( auto v{ first }; v <= last; ++v ) { member[ v - window_begin ] = !member[ v - window_begin ]; }
                std::vector<key_type> expected;
                for ( std::size_t i{ 0 }; i < member.size(); ++i ) {
                    if ( member[ i ] ) { expected.push_back( static_cast<key_type>( window_begin + i ) ); }
                }
                Bitmap bm;
                bm.add_many( values );
                if ( run_optimized ) { bm.optimize(); }
                bm.flip_closed_range( first, last );
                ASSERT_TRUE( matches( bm, expected ) );
                bm.flip_closed_range( first, last );
                ASSERT_TRUE( matches( bm, values ) ) << "the second flip must restore the input";
            }
        }
    }
}

TEST( KernelCoverage, FlipAcrossForms32 ) { flip_forms_case<Bitmap32>(); }
TEST( KernelCoverage, FlipAcrossForms64 ) { flip_forms_case<Bitmap64>(); }
TEST( KernelCoverage, FlipAcrossFormsLazyRuns ) { flip_forms_case<LazyCowBitmap32>(); }

// A 64-bit bitmap whose high key bytes are spread widely (so the chunk index has
// every fan-out), shrunk after most of its chunks were removed.
TEST( KernelCoverage, ShrinkToFitSpreadHighKeys64 ) {
    constexpr std::uint64_t highs[]{ 0, 1, 3, 7, 20, 100, 1000 };
    for ( std::uint64_t const step : { 1ULL, 2ULL, 3ULL, 10ULL, 100ULL, 1'000'000ULL } ) {
        SCOPED_TRACE( ::testing::Message() << "step " << step );
        std::vector<std::uint64_t> all, kept;
        for ( auto const high : highs ) {
            for ( std::uint64_t i{ 0 }, n{ 4 * ( high + 1 ) + 300 }; i < n; ++i ) { all.push_back( ( high << 40 ) | ( i << 16 ) | ( i & 7 ) ); }
        }
        for ( std::size_t k{ 0 }; k < all.size(); ++k ) { if ( k % step == 0 ) { kept.push_back( all[ k ] ); } }
        Bitmap64 bm;
        bm.add_many( all );
        bm.remove_many( set_difference_of( all, kept ) );
        (void)bm.shrink_to_fit();
        ASSERT_TRUE( matches( bm, kept ) );
        auto expected{ kept };
        for ( auto const v : kept ) { if ( bm.add( v + 1 ) ) { expected.push_back( v + 1 ); } }
        (void)bm.remove( kept[ 0 ] );
        expected = sorted_unique( std::move( expected ) );
        expected.erase( std::ranges::lower_bound( expected, kept[ 0 ] ) );
        ASSERT_TRUE( matches( bm, expected ) );
    }
    // Every chunk removed, then reuse.
    Bitmap64 bm;
    for ( std::uint64_t i{ 0 }; i < 1000; ++i ) { (void)bm.add( i << 16 ); }
    for ( std::uint64_t i{ 0 }; i < 1000; ++i ) { (void)bm.remove( i << 16 ); }
    (void)bm.shrink_to_fit();
    EXPECT_TRUE( bm.empty() );
    (void)bm.add( 42 );
    EXPECT_TRUE( bm.contains( 42 ) );
}

// remove_many naming the same value twice, the second time after the first removal
// emptied its chunk.
TEST( KernelCoverage, RemoveManyDuplicateAfterEmptyingChunk ) {
    for ( bool const wide : { false, true } ) {
        Bitmap64 bm;
        bm.add_many( std::vector<std::uint64_t>{ 0, 1ULL << ( wide ? 40 : 20 ) } );
        std::array<std::uint64_t, 2> const doomed{ 0, 0 };
        bm.remove_many( doomed );
        EXPECT_TRUE( matches( bm, { 1ULL << ( wide ? 40 : 20 ) } ) );
        EXPECT_TRUE( bm.contains( 1ULL << ( wide ? 40 : 20 ) ) );
        EXPECT_FALSE( bm.contains( 0 ) );
    }
}

// ---------------------------------------------------------------------------
// Runs updating a chunk: every receiver form against every operand form, by the bitmap operators and by the
// view forms. A copy of the receiver is kept alive in the second round, so that a copy-on-write payload is
// shared with it: the update must leave the copy as it was.
// ---------------------------------------------------------------------------

template <typename Bitmap>
void operand_updating_every_form_case() {
    using key_type = typename Bitmap::key_type;
    std::mt19937_64 rng{ 0xB175E7 };
    constexpr key_type base{ key_type{ 3 } << 16 };
    auto const sources{ flip_sources( rng ) };
    for ( auto const & receiver : sources ) {
        auto const received{ in_chunk<key_type>( receiver.lows, base ) };
        for ( auto const & operand : sources ) {
            auto const operated{ in_chunk<key_type>( operand.lows, base ) };
            std::vector<key_type> united;
            std::vector<key_type> differed;
            std::ranges::set_union( received, operated, std::back_inserter( united ) );
            std::ranges::set_difference( received, operated, std::back_inserter( differed ) );
            Bitmap operand_bitmap;
            operand_bitmap.add_many( operated );
            operand_bitmap.optimize();
            auto const check{ [ & ]( auto const & update, std::vector<key_type> const & expected, char const * const what, bool const difference = false ) {
                for ( bool const keep_a_copy : { false, true } ) {
                    SCOPED_TRACE( ::testing::Message() << receiver.name << ' ' << what << ' ' << operand.name << ( keep_a_copy ? " with a copy kept" : "" ) );
                    Bitmap bm;
                    bm.add_many( received );
                    Bitmap const copy{ keep_a_copy ? Bitmap{ bm } : Bitmap{} };
                    update( bm );
                    ASSERT_TRUE( matches( bm, expected ) );
                    ASSERT_EQ( bm.size(), expected.size() );
                    ASSERT_EQ( bm.validate( false ), nullptr );
                    // a bitset that a difference leaves below the array limit is an array again, whatever the operand
                    if ( difference && expected.size() < Bitmap::array_to_bitset_threshold ) { ASSERT_EQ( bm.statistics().bitset_containers, 0U ); }
                    if ( keep_a_copy ) { ASSERT_TRUE( matches( copy, received ) ); }
                }
            } };
            check( [ & ]( Bitmap & bm ) { bm |= operand_bitmap; }, united, "|=" );
            check( [ & ]( Bitmap & bm ) { bm -= operand_bitmap; }, differed, "-=", true );
            check( [ & ]( Bitmap & bm ) { bm.or_with( view_of( operand_bitmap ) ); }, united, "or_with( view )" );
            check( [ & ]( Bitmap & bm ) { bm.andnot_with( view_of( operand_bitmap ) ); }, differed, "andnot_with( view )", true );
            if ( ::testing::Test::HasFatalFailure() ) { return; }
        }
    }
}

TEST( KernelCoverage, OperandUpdatingEveryReceiverForm32 ) { operand_updating_every_form_case<Bitmap32>(); }
TEST( KernelCoverage, OperandUpdatingEveryReceiverFormCow32 ) { operand_updating_every_form_case<CowBitmap32>(); }
TEST( KernelCoverage, OperandUpdatingEveryReceiverFormLazyRuns ) { operand_updating_every_form_case<LazyCowBitmap32>(); }

// A range of bits set in the words of a bitset (a run turned into a bitset, a run folded into a bitset): every number of
// whole words between the end words from none to past the longest block the stores are made in, at starts and ends all
// around a word, over words that already hold bits, against a loop of single bits. A block stored over a word that is
// not whole (the end words, the words outside the range) must leave its bits as they were.
TEST( KernelCoverage, RangeSetInWordsMatchesBitLoop ) {
    using layout  = detail::default_layout<std::uint32_t>;
    using words_t = std::array<std::uint64_t, layout::word_count>;
    std::mt19937_64 rng{ 0x5E7A };
    words_t background;
    for ( auto & word : background ) { word = rng() & rng(); }
    for ( std::uint32_t const begin : { 0U, 1U, 62U, 63U, 64U, 65U, 200U, 4095U, 40000U } ) {
        for ( std::uint32_t span{ 0 }; span <= 80U; ++span ) {
            for ( std::uint32_t const end_bit : { 0U, 1U, 62U, 63U } ) {
                std::uint32_t const end{ ( begin / 64U + span ) * 64U + end_bit };
                if ( end < begin || end > 65535U ) { continue; }
                words_t expected{ background };
                for ( std::uint32_t bit{ begin }; bit <= end; ++bit ) { expected[ bit >> 6 ] |= std::uint64_t{ 1 } << ( bit & 63U ); }
                words_t by_set{ background };
                detail::set_range_in_words<layout>( by_set, static_cast<std::uint16_t>( begin ), static_cast<std::uint16_t>( end ) );
                ASSERT_EQ( by_set, expected ) << "set_range_in_words " << begin << ".." << end;
                words_t by_apply{ background };
                detail::apply_range_to_words<layout>( by_apply, static_cast<std::uint16_t>( begin ), static_cast<std::uint16_t>( end ), detail::range_operation::add );
                ASSERT_EQ( by_apply, expected ) << "apply_range_to_words " << begin << ".." << end;
            }
        }
    }
}

// Both heads of the forward gallop find the first key at or above (below, for Greater) the limit, from any start.
TEST( KernelCoverage, GallopHeadsFindTheSameBound ) {
    std::mt19937_64 rng{ 0x6A110 };
    for ( int trial{ 0 }; trial < 3000; ++trial ) {
        auto const keys{ make_pattern( pattern::random, std::size_t{ rng() % 600 }, rng ) };
        auto const n{ keys.size() };
        for ( int probe{ 0 }; probe < 8; ++probe ) {
            auto const start{ n == 0 ? std::size_t{ 0 } : std::size_t{ rng() % ( n + 1 ) } };
            auto const limit{ static_cast<std::uint16_t>( rng() ) };
            auto const first_at_or_above{ static_cast<std::size_t>( std::lower_bound( keys.begin() + static_cast<std::ptrdiff_t>( start ), keys.end(), limit ) - keys.begin() ) };
            auto const first_above{ static_cast<std::size_t>( std::upper_bound( keys.begin() + static_cast<std::ptrdiff_t>( start ), keys.end(), limit ) - keys.begin() ) };
            EXPECT_EQ( ( detail::gallop_forward<false, detail::gallop_head::none   >( keys.data(), start, n, limit ) ), first_at_or_above );
            EXPECT_EQ( ( detail::gallop_forward<false, detail::gallop_head::linear3>( keys.data(), start, n, limit ) ), first_at_or_above );
            EXPECT_EQ( ( detail::gallop_forward<true , detail::gallop_head::none   >( keys.data(), start, n, limit ) ), first_above );
            EXPECT_EQ( ( detail::gallop_forward<true , detail::gallop_head::linear3>( keys.data(), start, n, limit ) ), first_above );
        }
    }
}

// An array of 4096 values (the array limit) is as many bytes as a bitset's word block: copied, written through a copy
// and dropped under every sharing policy, it has to come back from the allocator the way it went in.
template <typename Bitmap>
void full_array_lifecycle_case() {
    std::vector<std::uint32_t> values;
    for ( std::uint32_t i{ 0 }; i < 4096; ++i ) { values.push_back( i * 15 + 1 ); }
    Bitmap original;
    for ( auto const v : values ) { std::ignore = original.add( v ); }
    Bitmap copy{ original };
    std::ignore = copy.remove( values[ 100 ] );
    std::ignore = copy.add( values[ 100 ] + 1 );
    Bitmap grown{ original };
    for ( std::uint32_t i{ 0 }; i < 300; ++i ) { std::ignore = grown.add( 70000 + i ); }   // another chunk, and one more value in the first
    std::ignore = grown.add( 2 );
    EXPECT_EQ( original.size(), 4096U );
    EXPECT_EQ( copy.size(), 4096U );
    EXPECT_EQ( grown.size(), 4096U + 300U + 1U );
    EXPECT_TRUE( original.contains( values[ 100 ] ) );
    EXPECT_FALSE( copy.contains( values[ 100 ] ) );
}
TEST( KernelCoverage, FullArrayLifecycleValue ) { full_array_lifecycle_case<Bitmap32>(); }
TEST( KernelCoverage, FullArrayLifecycleCow ) { full_array_lifecycle_case<CowBitmap32>(); }

// A result of few values is an array when the build's limit for the AND covers it, a bitset otherwise: the materializing AND
// (`a & b`) and the in-place AND (`a &= b`) have a limit each, and both leave the values the same.
TEST( KernelCoverage, SparseBitsetAndResultKindFollowsTheLimit ) {
    Bitmap32 evens;
    for ( std::uint32_t key{ 0 }; key < 65536; key += 2 ) { std::ignore = evens.add( key ); }
    Bitmap32 operand;
    for ( std::uint32_t key{ 1 }; key < 65536; key += 2 ) { std::ignore = operand.add( key ); }
    for ( std::uint32_t key{ 0 }; key < 6400; key += 64 ) { std::ignore = operand.add( key ); }   // 100 common values
    auto const common{ evens & operand };
    EXPECT_EQ( common.size(), 100U );
    EXPECT_EQ( common.statistics().array_containers, detail::kAndDemoteLimit >= 100 ? 1U : 0U );
    EXPECT_EQ( common.statistics().bitset_containers, detail::kAndDemoteLimit >= 100 ? 0U : 1U );
    auto accumulator{ evens };
    accumulator &= operand;
    EXPECT_EQ( accumulator.size(), 100U );
    EXPECT_TRUE( accumulator == common );
    EXPECT_EQ( accumulator.statistics().array_containers, detail::kAndInplaceDemoteLimit >= 100 ? 1U : 0U );
    // an accumulator that shrinks below the limit part way keeps giving the right values
    Bitmap32 many;
    for ( std::uint32_t key{ 0 }; key < 65536; ++key ) { if ( key % 3 != 0 ) { std::ignore = many.add( key ); } }
    auto step{ many };
    std::set<std::uint32_t> expected;
    for ( std::uint32_t key{ 0 }; key < 65536; ++key ) { if ( key % 3 != 0 ) { expected.insert( key ); } }
    for ( std::uint32_t const prime : { 5U, 7U, 11U, 13U, 17U, 19U } ) {
        Bitmap32 mask;
        for ( std::uint32_t key{ 0 }; key < 65536; ++key ) { if ( key % prime != 0 ) { std::ignore = mask.add( key ); } }
        step &= mask;
        std::erase_if( expected, [ prime ]( std::uint32_t const key ) { return key % prime == 0; } );
        EXPECT_TRUE( matches( step, Values32{ expected.begin(), expected.end() } ) );
    }
}

} // namespace

namespace {

namespace edges {

using namespace frsr::roaring;
using B32 = bitmap<std::uint32_t>;
using V = std::vector<std::uint32_t>;
constexpr std::uint32_t chunk{ 65'536 };

template <typename B = B32>
B runs( std::initializer_list<std::pair<std::uint32_t, std::uint32_t>> const list ) {
    B b;
    for ( auto const [ first, last ] : list ) { b.add_closed_range( first, last ); }
    b.optimize_keep_bitsets();
    EXPECT_EQ( b.statistics().run_containers, 1U );
    return b;
}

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

// The last three values of a small array are searched for in a large one two and one at a time
TEST( KernelEdges, SkewedIntersectionWhoseSecondLastValueIsAbsentAndLastIsTheNextPresentOne ) {
    V large;
    for ( std::uint32_t i{ 0 }; i < 4000; ++i ) { large.push_back( 10 * i ); }
    for ( std::uint32_t const k1 : { 15U, 5005U, 20'001U, 39'985U } ) {
        V const small{ 0, k1, ( k1 / 10 + 1 ) * 10 };
        EXPECT_EQ( ( B32{ small } & B32{ large } ).to_vector(), ( V{ 0, small[ 2 ] } ) ) << k1;
        EXPECT_EQ( ( B32{ large } & B32{ small } ).to_vector(), ( V{ 0, small[ 2 ] } ) ) << k1;
        EXPECT_EQ( B32{ small }.and_cardinality( B32{ large } ), 2U ) << k1;
    }
}

// Run containers that share exactly one value, the end of one and the start of the other
TEST( KernelEdges, RunsThatTouchInOneValueIntersect ) {
    auto const left{ runs( { { 100, 200 }, { 1000, 1100 } } ) };
    auto const at_end{ runs( { { 200, 300 }, { 5000, 5100 } } ) };
    auto const at_begin{ runs( { { 10, 100 }, { 7000, 7100 } } ) };
    EXPECT_TRUE( left.intersects( at_end ) );
    EXPECT_TRUE( at_end.intersects( left ) );
    EXPECT_TRUE( left.intersects( at_begin ) );
    EXPECT_TRUE( at_begin.intersects( left ) );
    EXPECT_FALSE( left.intersects( runs( { { 201, 999 }, { 1101, 1200 } } ) ) );
}

// A run and a bitset that share the run's first or last word but no value of the run
TEST( KernelEdges, RunNextToSetBitsOfTheSameWordDoesNotIntersectTheBitset ) {
    auto const run{ runs( { { 1000, 1300 } } ) };   // words 15 (bit 40) to 20 (bit 20)
    auto const before{ bitset_without( 1000, 1343 ) };   // bits of word 15 below the run
    auto const after { bitset_without(  960, 1300 ) };   // bits of word 20 above the run
    EXPECT_FALSE( run.intersects( before ) );
    EXPECT_FALSE( before.intersects( run ) );
    EXPECT_FALSE( run.intersects( after  ) );
    EXPECT_FALSE( after .intersects( run ) );
    EXPECT_TRUE( run.intersects( bitset_without( 960, 1343, { 1000 } ) ) );
    EXPECT_TRUE( bitset_without( 960, 1343, { 1300 } ).intersects( run ) );
}

// The symmetric difference of touching runs is one run, not two (seen in the serialized size)
TEST( KernelEdges, SymmetricDifferenceJoinsTouchingRuns ) {
    B32 const joined{ runs( { { 100, 499 }, { 1000, 1499 } } ) };
    auto const a{ runs( { { 100, 299 }, { 1200, 1499 } } ) };
    auto const b{ runs( { { 300, 499 }, { 1000, 1199 } } ) };
    EXPECT_EQ( ( a ^ b ).portable_size_in_bytes(), joined.portable_size_in_bytes() );
    auto in_place{ a };
    in_place ^= b;
    EXPECT_EQ( in_place.portable_size_in_bytes(), joined.portable_size_in_bytes() );
    auto flipped{ a };
    flipped.flip_closed_range( 300, 499 );
    flipped.flip_closed_range( 1000, 1199 );
    EXPECT_EQ( flipped.portable_size_in_bytes(), joined.portable_size_in_bytes() );
}

} // namespace edges

} // namespace
