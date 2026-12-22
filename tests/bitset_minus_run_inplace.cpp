// A run container taken out of a bitset container in place (`-=`, `andnot_with`) clears the run ranges in the
// bitset's own words when nothing else holds the payload. The result is the one the materializing difference (`-`)
// gives for the same operands: no container when nothing is left, an array below the array limit, otherwise the
// bitset. A payload that another bitmap shares is cloned or replaced, never written. The same holds for a run
// container intersected with a bitset in place (`&=`, `and_with`): the bits outside the runs are cleared in the
// bitset's own words, and the values are those of the materializing intersection (`&`).

#include "bitmap_definitions.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace frsr::roaring;

using eager_bitmap  = bitmap<std::uint32_t>;
using lazy_bitmap   = bitmap<std::uint32_t, default_container_set<std::uint32_t>, detail::cow_value_semantics, detail::run_selection_lazy>;
using atomic_bitmap = bitmap<std::uint32_t, default_container_set<std::uint32_t>, detail::cow_atomic_refcount>;

constexpr std::uint32_t chunk_size { 65'536 };
constexpr std::uint32_t array_limit{ 4'097 };  // a bitset holds at least this many values

struct closed_run {
    std::uint32_t first;
    std::uint32_t last;
};

template <typename Bitmap>
class BitsetMinusRunInPlace : public ::testing::Test {
protected:
    // The values as the chunk `key` of a bitmap, a bitset when there are at least array_limit of them.
    [[nodiscard]] static Bitmap bitset_of( std::vector<std::uint32_t> values, std::uint32_t const key = 0 ) {
        for ( auto & value : values ) {
            value += key * chunk_size;
        }
        Bitmap result;
        result.add_many_sorted( { values.data(), values.size() } );
        return result;
    }

    [[nodiscard]] static Bitmap runs_of( std::vector<closed_run> const & runs, std::uint32_t const key = 0 ) {
        Bitmap result;
        for ( auto const & current : runs ) {
            result.add_closed_range( key * chunk_size + current.first, key * chunk_size + current.last );
        }
        result.optimize();
        return result;
    }

    [[nodiscard]] static std::vector<std::uint32_t> evens( std::uint32_t const count, std::uint32_t const first = 0 ) {
        std::vector<std::uint32_t> result;
        for ( std::uint32_t index{ 0 }; index < count; ++index ) {
            result.push_back( first + 2U * index );
        }
        return result;
    }

    [[nodiscard]] static std::vector<std::uint32_t> every_value() {
        std::vector<std::uint32_t> result( chunk_size );
        for ( std::uint32_t value{ 0 }; value < chunk_size; ++value ) {
            result[ value ] = value;
        }
        return result;
    }

    static void expect_same_kinds( Bitmap const & actual, Bitmap const & expected, char const * const what ) {
        auto const actual_stats  { actual.statistics()   };
        auto const expected_stats{ expected.statistics() };
        EXPECT_EQ( actual_stats.array_containers , expected_stats.array_containers  ) << what;
        EXPECT_EQ( actual_stats.run_containers   , expected_stats.run_containers    ) << what;
        EXPECT_EQ( actual_stats.bitset_containers, expected_stats.bitset_containers ) << what;
    }

    // `left - right` against the set difference of the operands' values; then `left -= right` on a sole holder, through
    // andnot_with, and on a copy that shares the payload (the original must keep its values), each against
    // `left - right`. `make_left` builds the left operand anew for every use, so that nothing else holds its payloads.
    template <typename MakeLeft>
    static void expect_in_place_like_out_of_place( MakeLeft const & make_left, Bitmap const & right, char const * const what ) {
        auto const expected{ make_left() - right };
        EXPECT_EQ( expected.validate(), nullptr ) << what;
        auto const expected_values{ expected.to_vector() };
        auto const left_values { make_left().to_vector() };
        auto const right_values{ right.to_vector() };
        std::vector<std::uint32_t> remaining;
        std::ranges::set_difference( left_values, right_values, std::back_inserter( remaining ) );
        EXPECT_EQ( expected_values, remaining ) << what << ": left - right";
        EXPECT_EQ( expected.size(), remaining.size() ) << what << ": left - right";
        {
            auto sole{ make_left() };
            sole -= right;
            EXPECT_EQ( sole.validate(), nullptr ) << what;
            EXPECT_EQ( sole.to_vector(), expected_values ) << what;
            EXPECT_EQ( sole.size(), expected_values.size() ) << what;
            expect_same_kinds( sole, expected, what );
        }
        {
            auto sole{ make_left() };
            sole.andnot_with( right );
            EXPECT_EQ( sole.validate(), nullptr ) << what;
            EXPECT_EQ( sole.to_vector(), expected_values ) << what;
            expect_same_kinds( sole, expected, what );
        }
        {
            auto const original{ make_left() };
            auto const original_values{ original.to_vector() };
            auto shared{ original };
            shared -= right;
            EXPECT_EQ( shared.validate(), nullptr ) << what;
            EXPECT_EQ( shared.to_vector(), expected_values ) << what;
            expect_same_kinds( shared, expected, what );
            EXPECT_EQ( original.to_vector(), original_values ) << what << ": the other holder";
            EXPECT_EQ( original.size(), original_values.size() ) << what << ": the other holder";
        }
    }

    // The operands are the kinds the case is about: one bitset chunk on the left, one run chunk on the right.
    static void expect_kinds( Bitmap const & left, Bitmap const & right ) {
        ASSERT_EQ( left.statistics().bitset_containers, 1U );
        ASSERT_EQ( right.statistics().run_containers, 1U );
    }
};

using policies = ::testing::Types<eager_bitmap, lazy_bitmap, atomic_bitmap>;
TYPED_TEST_SUITE( BitsetMinusRunInPlace, policies );

TYPED_TEST( BitsetMinusRunInPlace, one_run_out_of_a_bitset ) {
    auto const make_left{ [] { return TestFixture::bitset_of( TestFixture::evens( 20'000 ) ); } };
    auto const right{ TestFixture::runs_of( { { 100, 9'999 } } ) };
    TestFixture::expect_kinds( make_left(), right );
    TestFixture::expect_in_place_like_out_of_place( make_left, right, "one run" );
}

TYPED_TEST( BitsetMinusRunInPlace, the_full_domain_run_leaves_nothing ) {
    auto const make_left{ [] { return TestFixture::bitset_of( TestFixture::evens( 20'000 ) ); } };
    auto const right{ TestFixture::runs_of( { { 0, chunk_size - 1U } } ) };
    TestFixture::expect_kinds( make_left(), right );
    TestFixture::expect_in_place_like_out_of_place( make_left, right, "full-domain run" );
    auto sole{ make_left() };
    sole -= right;
    EXPECT_TRUE( sole.empty() );
    EXPECT_EQ( sole.statistics().container_count(), 0U );
}

TYPED_TEST( BitsetMinusRunInPlace, a_full_bitset_minus_the_full_domain_run ) {
    auto const make_left{ [] { return TestFixture::bitset_of( TestFixture::every_value() ); } };
    auto const right{ TestFixture::runs_of( { { 0, chunk_size - 1U } } ) };
    TestFixture::expect_in_place_like_out_of_place( make_left, right, "full minus full" );
}

TYPED_TEST( BitsetMinusRunInPlace, runs_at_both_ends_of_the_domain ) {
    auto const make_left{ [] { return TestFixture::bitset_of( TestFixture::evens( 32'768 ) ); } };
    {
        auto const right{ TestFixture::runs_of( { { 0, 4 } } ) };
        TestFixture::expect_kinds( make_left(), right );
        TestFixture::expect_in_place_like_out_of_place( make_left, right, "run [0, 4]" );
    }
    {
        auto const right{ TestFixture::runs_of( { { chunk_size - 5U, chunk_size - 1U } } ) };
        TestFixture::expect_kinds( make_left(), right );
        TestFixture::expect_in_place_like_out_of_place( make_left, right, "run [top - 4, top]" );
    }
    {
        auto const right{ TestFixture::runs_of( { { 0, 63 }, { chunk_size - 64U, chunk_size - 1U } } ) };
        TestFixture::expect_kinds( make_left(), right );
        TestFixture::expect_in_place_like_out_of_place( make_left, right, "word-sized runs at both ends" );
    }
    {
        auto const right{ TestFixture::runs_of( { { 1, 62 }, { 64, 127 }, { chunk_size - 65U, chunk_size - 2U } } ) };
        TestFixture::expect_kinds( make_left(), right );
        TestFixture::expect_in_place_like_out_of_place( make_left, right, "runs inside the edge words" );
    }
}

TYPED_TEST( BitsetMinusRunInPlace, the_result_size_decides_between_array_and_bitset ) {
    // The left holds `left_count` even numbers from 10 up; a run over the first `taken` of them leaves 4096, 4097 or 4098 values.
    constexpr std::uint32_t first{ 10 };
    for ( std::uint32_t const left_count : { array_limit + 1U, array_limit + 2U, array_limit + 3U, array_limit + 1000U } ) {
        for ( std::uint32_t const left_over : { array_limit - 1U, array_limit, array_limit + 1U } ) {
            if ( left_over >= left_count ) {
                continue;
            }
            auto const taken{ left_count - left_over };
            auto const make_left{ [ left_count ] { return TestFixture::bitset_of( TestFixture::evens( left_count, first ) ); } };
            auto const right{ TestFixture::runs_of( { { 0, first + 2U * taken - 2U } } ) };
            TestFixture::expect_kinds( make_left(), right );
            TestFixture::expect_in_place_like_out_of_place( make_left, right, "result at the array limit" );
            auto sole{ make_left() };
            sole -= right;
            EXPECT_EQ( sole.size(), left_over );
            EXPECT_EQ( sole.statistics().array_containers, left_over < array_limit ? 1U : 0U ) << left_over;
            EXPECT_EQ( sole.statistics().bitset_containers, left_over < array_limit ? 0U : 1U ) << left_over;
        }
    }
}

TYPED_TEST( BitsetMinusRunInPlace, a_run_that_empties_the_chunk_exactly ) {
    auto const make_left{ [] { return TestFixture::bitset_of( TestFixture::evens( array_limit + 10U ) ); } };
    auto const right{ TestFixture::runs_of( { { 0, 2U * ( array_limit + 10U ) - 2U } } ) };
    TestFixture::expect_kinds( make_left(), right );
    TestFixture::expect_in_place_like_out_of_place( make_left, right, "chunk emptied exactly" );
    auto sole{ make_left() };
    sole -= right;
    EXPECT_TRUE( sole.empty() );
}

TYPED_TEST( BitsetMinusRunInPlace, a_run_that_misses_every_value ) {
    auto const make_left{ [] {
        std::vector<std::uint32_t> odds;
        for ( std::uint32_t value{ 1 }; value < 40'000U; value += 2U ) {
            odds.push_back( value );
        }
        return TestFixture::bitset_of( odds );
    } };
    auto const right{ TestFixture::runs_of( { { 50'000, 60'000 } } ) };
    TestFixture::expect_kinds( make_left(), right );
    TestFixture::expect_in_place_like_out_of_place( make_left, right, "disjoint run" );
}

TYPED_TEST( BitsetMinusRunInPlace, every_chunk_takes_its_own_path ) {
    // chunk 0: bitset - run, 1: bitset - array, 2: array - run, 3: run - run, 4: bitset - run, emptied, 5: left only.
    auto const make_left{ [] {
        TypeParam left;
        left |= TestFixture::bitset_of( TestFixture::evens( 20'000 ), 0 );
        left |= TestFixture::bitset_of( TestFixture::evens( 20'000 ), 1 );
        left |= TestFixture::bitset_of( { 1, 2, 3, 500, 501 }, 2 );
        left |= TestFixture::runs_of( { { 100, 30'000 } }, 3 );
        left |= TestFixture::bitset_of( TestFixture::evens( 5'000 ), 4 );
        left |= TestFixture::bitset_of( TestFixture::evens( 6'000 ), 5 );
        return left;
    } };
    TypeParam right;
    right |= TestFixture::runs_of( { { 10, 5'000 }, { 9'000, 9'100 } }, 0 );
    right |= TestFixture::bitset_of( { 2, 4, 6, 7, 9 }, 1 );
    right |= TestFixture::runs_of( { { 2, 500 } }, 2 );
    right |= TestFixture::runs_of( { { 200, 29'000 } }, 3 );
    right |= TestFixture::runs_of( { { 0, chunk_size - 1U } }, 4 );
    TestFixture::expect_in_place_like_out_of_place( make_left, right, "six chunks" );
}

TYPED_TEST( BitsetMinusRunInPlace, random_bitsets_and_runs ) {
    std::mt19937 random{ 20'240'311 };
    std::size_t bitset_run_pairs{ 0 };
    for ( int round{ 0 }; round < 600; ++round ) {
        std::vector<std::uint32_t> values;
        auto const density{ std::uniform_int_distribution<int>{ 5, 100 }( random ) };
        for ( std::uint32_t value{ 0 }; value < chunk_size; ++value ) {
            if ( std::uniform_int_distribution<int>{ 1, 100 }( random ) <= density ) {
                values.push_back( value );
            }
        }
        std::vector<closed_run> runs;
        auto const run_count{ std::uniform_int_distribution<int>{ 1, round % 3 == 0 ? 600 : 12 }( random ) };
        auto const max_length{ round % 2 == 0 ? 40U : 6'000U };
        for ( int index{ 0 }; index < run_count; ++index ) {
            auto const first{ std::uniform_int_distribution<std::uint32_t>{ 0, chunk_size - 1U }( random ) };
            auto const length{ std::uniform_int_distribution<std::uint32_t>{ 1, max_length }( random ) };
            runs.push_back( { first, std::min<std::uint32_t>( first + length - 1U, chunk_size - 1U ) } );
        }
        auto const make_left{ [ & ] { return TestFixture::bitset_of( values ); } };
        auto const right{ TestFixture::runs_of( runs ) };
        if ( make_left().statistics().bitset_containers == 1U && right.statistics().run_containers == 1U ) {
            ++bitset_run_pairs;
        }
        TestFixture::expect_in_place_like_out_of_place( make_left, right, "random" );
    }
    EXPECT_GT( bitset_run_pairs, 100U );
}

// ---- the intersection with a run container, in place ----------------------------------------------------------------

template <typename Bitmap>
class BitsetAndRunInPlace : public BitsetMinusRunInPlace<Bitmap> {
protected:
    // `left &= right` on a sole holder, through and_with, and on a copy that shares the payload (the original must keep
    // its values); each against `left & right`.
    template <typename MakeLeft>
    static void expect_in_place_like_out_of_place( MakeLeft const & make_left, Bitmap const & right, char const * const what ) {
        auto const expected{ make_left() & right };
        EXPECT_EQ( expected.validate(), nullptr ) << what;
        auto const expected_values{ expected.to_vector() };
        {
            auto sole{ make_left() };
            sole &= right;
            EXPECT_EQ( sole.validate(), nullptr ) << what;
            EXPECT_EQ( sole.to_vector(), expected_values ) << what;
            EXPECT_EQ( sole.size(), expected_values.size() ) << what;
        }
        {
            auto sole{ make_left() };
            sole.and_with( right );
            EXPECT_EQ( sole.validate(), nullptr ) << what;
            EXPECT_EQ( sole.to_vector(), expected_values ) << what;
        }
        {
            auto const original{ make_left() };
            auto const original_values{ original.to_vector() };
            auto shared{ original };
            shared &= right;
            EXPECT_EQ( shared.validate(), nullptr ) << what;
            EXPECT_EQ( shared.to_vector(), expected_values ) << what;
            EXPECT_EQ( original.to_vector(), original_values ) << what << ": the other holder";
            EXPECT_EQ( original.size(), original_values.size() ) << what << ": the other holder";
        }
    }
};

TYPED_TEST_SUITE( BitsetAndRunInPlace, policies );

// The intersection of a run list with a bitset has four forms, by how many values the runs hold: three quarters of the chunk
// (the gaps are cleared, counted as they go), 30 % in many runs (cleared, counted once), a tenth (the covered words are
// filled, in a block of its own), and under an array's worth (the result is an array). Only the first two are done in place.
TYPED_TEST( BitsetAndRunInPlace, runs_holding_three_quarters_of_the_chunk ) {
    auto const make_left{ [] { return TestFixture::bitset_of( TestFixture::evens( 20'000 ) ); } };
    auto const right{ TestFixture::runs_of( { { 100, 49'999 } } ) };
    TestFixture::expect_kinds( make_left(), right );
    TestFixture::expect_in_place_like_out_of_place( make_left, right, "one run" );
}

TYPED_TEST( BitsetAndRunInPlace, many_runs_holding_a_third_of_the_chunk ) {
    auto const make_left{ [] { return TestFixture::bitset_of( TestFixture::evens( 30'000 ) ); } };
    std::vector<closed_run> runs;
    for ( std::uint32_t first{ 10 }; first + 200U < chunk_size; first += 600U ) { runs.push_back( { first, first + 199U } ); }
    auto const right{ TestFixture::runs_of( runs ) };
    TestFixture::expect_kinds( make_left(), right );
    TestFixture::expect_in_place_like_out_of_place( make_left, right, "many runs" );
}

TYPED_TEST( BitsetAndRunInPlace, runs_holding_a_tenth_of_the_chunk ) {
    auto const make_left{ [] { return TestFixture::bitset_of( TestFixture::evens( 30'000 ) ); } };
    std::vector<closed_run> runs;
    for ( std::uint32_t first{ 10 }; first + 48U < chunk_size; first += 640U ) { runs.push_back( { first, first + 47U } ); }
    auto const right{ TestFixture::runs_of( runs ) };
    TestFixture::expect_kinds( make_left(), right );
    TestFixture::expect_in_place_like_out_of_place( make_left, right, "a tenth" );
}

TYPED_TEST( BitsetAndRunInPlace, the_full_domain_run_leaves_the_bitset_as_it_is ) {
    auto const make_left{ [] { return TestFixture::bitset_of( TestFixture::evens( 20'000 ) ); } };
    auto const right{ TestFixture::runs_of( { { 0, chunk_size - 1U } } ) };
    TestFixture::expect_kinds( make_left(), right );
    TestFixture::expect_in_place_like_out_of_place( make_left, right, "full-domain run" );
    auto sole{ make_left() };
    sole &= right;
    EXPECT_EQ( sole.size(), 20'000U );
    EXPECT_EQ( sole.statistics().bitset_containers, 1U );
}

TYPED_TEST( BitsetAndRunInPlace, runs_at_and_between_the_edge_words ) {
    auto const make_left{ [] { return TestFixture::bitset_of( TestFixture::evens( 32'768 ) ); } };
    for ( auto const & runs : std::vector<std::vector<closed_run>>{
        { { 0, 4999 } },
        { { chunk_size - 5000U, chunk_size - 1U } },
        { { 0, 63 }, { 100, 163 }, { chunk_size - 64U, chunk_size - 1U } },
        { { 1, 62 }, { 64, 127 }, { 130, 5'000 }, { chunk_size - 65U, chunk_size - 2U } },
        { { 3, 10 }, { 12, 20 }, { 22, 30 }, { 32, 6'000 }, { 6'002, 6'003 }, { 6'005, 9'000 } },
    } ) {
        auto const right{ TestFixture::runs_of( runs ) };
        TestFixture::expect_kinds( make_left(), right );
        TestFixture::expect_in_place_like_out_of_place( make_left, right, "runs at the edges" );
    }
}

TYPED_TEST( BitsetAndRunInPlace, runs_holding_fewer_values_than_an_array_can_hold ) {
    auto const make_left{ [] { return TestFixture::bitset_of( TestFixture::evens( 20'000 ) ); } };
    for ( auto const & runs : std::vector<std::vector<closed_run>>{
        { { 1'000, 1'999 } },
        { { 10, 20 }, { 5'000, 5'100 }, { 40'000, 40'050 } },
    } ) {
        auto const right{ TestFixture::runs_of( runs ) };
        TestFixture::expect_in_place_like_out_of_place( make_left, right, "sparse runs" );
    }
}

TYPED_TEST( BitsetAndRunInPlace, a_run_that_misses_every_value ) {
    auto const make_left{ [] {
        std::vector<std::uint32_t> odds;
        for ( std::uint32_t value{ 1 }; value < 20'000U; value += 2U ) {
            odds.push_back( value );
        }
        return TestFixture::bitset_of( odds );
    } };
    auto const right{ TestFixture::runs_of( { { 30'000, 40'000 } } ) };
    TestFixture::expect_kinds( make_left(), right );
    TestFixture::expect_in_place_like_out_of_place( make_left, right, "disjoint run" );
    auto sole{ make_left() };
    sole &= right;
    EXPECT_TRUE( sole.empty() );
    EXPECT_EQ( sole.statistics().container_count(), 0U );
}

TYPED_TEST( BitsetAndRunInPlace, every_chunk_takes_its_own_path ) {
    // chunk 0: bitset & run, 1: bitset & array, 2: array & run, 3: run & run, 4: bitset & full run, 5: left only.
    auto const make_left{ [] {
        TypeParam left;
        left |= TestFixture::bitset_of( TestFixture::evens( 20'000 ), 0 );
        left |= TestFixture::bitset_of( TestFixture::evens( 20'000 ), 1 );
        left |= TestFixture::bitset_of( { 1, 2, 3, 500, 501 }, 2 );
        left |= TestFixture::runs_of( { { 100, 30'000 } }, 3 );
        left |= TestFixture::bitset_of( TestFixture::evens( 5'000 ), 4 );
        left |= TestFixture::bitset_of( TestFixture::evens( 6'000 ), 5 );
        return left;
    } };
    TypeParam right;
    right |= TestFixture::runs_of( { { 10, 5'000 }, { 9'000, 19'100 } }, 0 );
    right |= TestFixture::bitset_of( { 2, 4, 6, 7, 9 }, 1 );
    right |= TestFixture::runs_of( { { 2, 500 } }, 2 );
    right |= TestFixture::runs_of( { { 200, 29'000 } }, 3 );
    right |= TestFixture::runs_of( { { 0, chunk_size - 1U } }, 4 );
    TestFixture::expect_in_place_like_out_of_place( make_left, right, "six chunks" );
}

TYPED_TEST( BitsetAndRunInPlace, random_bitsets_and_runs ) {
    std::mt19937 random{ 20'240'312 };
    std::size_t bitset_run_pairs{ 0 };
    for ( int round{ 0 }; round < 600; ++round ) {
        std::vector<std::uint32_t> values;
        auto const density{ std::uniform_int_distribution<int>{ 8, 100 }( random ) };
        for ( std::uint32_t value{ 0 }; value < chunk_size; ++value ) {
            if ( std::uniform_int_distribution<int>{ 1, 100 }( random ) <= density ) {
                values.push_back( value );
            }
        }
        std::vector<closed_run> runs;
        auto const run_count{ std::uniform_int_distribution<int>{ 1, round % 3 == 0 ? 600 : 12 }( random ) };
        auto const max_length{ round % 2 == 0 ? 400U : 9'000U };
        for ( int index{ 0 }; index < run_count; ++index ) {
            auto const first{ std::uniform_int_distribution<std::uint32_t>{ 0, chunk_size - 1U }( random ) };
            auto const length{ std::uniform_int_distribution<std::uint32_t>{ 1, max_length }( random ) };
            runs.push_back( { first, std::min<std::uint32_t>( first + length - 1U, chunk_size - 1U ) } );
        }
        auto const make_left{ [ & ] { return TestFixture::bitset_of( values ); } };
        auto const right{ TestFixture::runs_of( runs ) };
        if ( make_left().statistics().bitset_containers == 1U && right.statistics().run_containers == 1U ) {
            ++bitset_run_pairs;
        }
        TestFixture::expect_in_place_like_out_of_place( make_left, right, "random" );
    }
    EXPECT_GT( bitset_run_pairs, 100U );
}

}  // namespace
