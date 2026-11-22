// A lazy union step asked for the bitset conversion (bulk_or_intermediate with lazy_union_conversion::bitset), as
// CRoaring's roaring_bitmap_lazy_or_inplace(..., bitsetconversion = true) does it: an accumulator chunk that is a run
// (or an array meeting a run) becomes a bitset at its first same-key fold and every operand is ORed into it in place,
// the count is left to the finisher. Chunks only one side has are not converted. The contents are the plain union's;
// after bulk_or_repair_after_lazy a chunk is an array below the array limit, otherwise a bitset, and a chunk that a
// full-domain run reached is that run.

#include <frsr/roaring/bitmap.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace frsr::roaring;

using eager_bitmap  = bitmap<std::uint32_t>;
using lazy_bitmap   = bitmap<std::uint32_t, default_container_set<std::uint32_t>, detail::cow_value_semantics, detail::run_selection_lazy>;
using atomic_bitmap = bitmap<std::uint32_t, default_container_set<std::uint32_t>, detail::cow_atomic_refcount>;

constexpr std::uint32_t chunk_size{ 65'536 };
constexpr std::uint32_t array_limit{ 4'096 };

using values       = std::vector<std::uint32_t>;
using closed_ranges = std::vector<std::pair<std::uint32_t, std::uint32_t>>;

enum class finisher { repair, keep_bitsets, finish };

template <typename Bitmap>
class LazyUnionConversion : public ::testing::Test {
protected:
    [[nodiscard]] static Bitmap array_of( values const & sorted_unique, std::uint32_t const key = 0 ) {
        Bitmap result;
        for ( auto const value : sorted_unique ) {
            std::ignore = result.add( key * chunk_size + value );
        }
        return result;
    }

    [[nodiscard]] static Bitmap runs_of( closed_ranges const & ranges, std::uint32_t const key = 0 ) {
        Bitmap result;
        for ( auto const & [ first, last ] : ranges ) {
            result.add_closed_range( key * chunk_size + first, key * chunk_size + last );
        }
        result.optimize();
        return result;
    }

    // A bitset chunk: every `step`-th value from `first` up to the end of the chunk.
    [[nodiscard]] static Bitmap bitset_of( std::uint32_t const first, std::uint32_t const step, std::uint32_t const key = 0 ) {
        values members;
        for ( auto value{ first }; value < chunk_size; value += step ) {
            members.push_back( key * chunk_size + value );
        }
        Bitmap result;
        result.add_many_sorted( { members.data(), members.size() } );
        return result;
    }

    static void finish( Bitmap & accumulator, finisher const how ) {
        switch ( how ) {
            case finisher::repair      : accumulator.bulk_or_repair_after_lazy   (); break;
            case finisher::keep_bitsets: accumulator.bulk_or_finish_keep_bitsets (); break;
            case finisher::finish      : accumulator.bulk_or_finish              (); break;
        }
    }

    [[nodiscard]] static values union_of( std::vector<Bitmap> const & operands ) {
        std::set<std::uint32_t> all;
        for ( auto const & operand : operands ) {
            for ( auto const value : operand.to_vector() ) {
                all.insert( value );
            }
        }
        return values( all.begin(), all.end() );
    }

    // The accumulator after folding `operands` in order, with the given conversion and finisher.
    [[nodiscard]] static Bitmap fold( std::vector<Bitmap> const & operands, lazy_union_conversion const conversion, finisher const how, Bitmap accumulator = {} ) {
        for ( auto const & operand : operands ) {
            accumulator.bulk_or_intermediate( operand, conversion );
        }
        finish( accumulator, how );
        return accumulator;
    }

    static void expect_union( std::vector<Bitmap> const & operands, lazy_union_conversion const conversion, finisher const how, char const * const what ) {
        auto const expected{ union_of( operands ) };
        auto const accumulator{ fold( operands, conversion, how ) };
        EXPECT_EQ( accumulator.validate(), nullptr ) << what;
        EXPECT_EQ( accumulator.to_vector(), expected ) << what;
        EXPECT_EQ( accumulator.size(), expected.size() ) << what;
    }

    // The kind a one-chunk accumulator has after bulk_or_repair_after_lazy.
    static void expect_kind_after_repair( Bitmap const & accumulator, bool const full_run_reached, char const * const what ) {
        auto const stats{ accumulator.statistics() };
        ASSERT_EQ( stats.container_count(), 1U ) << what;
        if ( full_run_reached ) {
            EXPECT_EQ( stats.run_containers, 1U ) << what;
        } else if ( accumulator.size() == chunk_size ) {
            // The whole chunk through other operands: the full run when a bitset-with-bitset step completed it, a bitset
            // when an array or a run completed it, as the reference ends it (the crosscheck pins which).
            EXPECT_EQ( stats.run_containers + stats.bitset_containers, 1U ) << what;
        } else if ( accumulator.size() < array_limit ) {
            EXPECT_EQ( stats.array_containers, 1U ) << what;
        } else {
            EXPECT_EQ( stats.bitset_containers, 1U ) << what;
        }
    }
};

using policies = ::testing::Types<eager_bitmap, lazy_bitmap, atomic_bitmap>;
TYPED_TEST_SUITE( LazyUnionConversion, policies );

// tests/toplevel_unit.c: test_lazy_or_inplace_then_repair, with the conversion asked for.
TYPED_TEST( LazyUnionConversion, the_reference_lazy_or_case ) {
    using Bitmap = TypeParam;
    for ( auto const how : { finisher::repair, finisher::finish } ) {
        Bitmap r;
        for ( auto const value : values{ 65'536, 262'144, 524'288 } ) { std::ignore = r.add( value ); }
        Bitmap r2;
        for ( auto const value : values{ 4, 7, 8, 9 } ) { std::ignore = r2.add( value ); }
        Bitmap r3;
        for ( auto const value : values{ 1, 2, 3, 4, 5, 65'536, 131'072, 1'048'576 } ) { std::ignore = r3.add( value ); }
        r.bulk_or_intermediate( r2, lazy_union_conversion::bitset );
        r.bulk_or_intermediate( r3, lazy_union_conversion::bitset );
        TestFixture::finish( r, how );
        EXPECT_EQ( r.to_vector(), ( values{ 1, 2, 3, 4, 5, 7, 8, 9, 65'536, 131'072, 262'144, 524'288, 1'048'576 } ) );
        EXPECT_EQ( r.validate(), nullptr );

        // dense: a bitset chunk
        Bitmap dense;
        for ( std::uint32_t value{ 3 }; value < 65'537; value += 3 ) { std::ignore = dense.add( value ); }
        Bitmap const dense_other{ TestFixture::array_of( { 0, 2, 4, 6, 8 } ) };
        auto const eager{ dense | dense_other };
        dense.bulk_or_intermediate( dense_other, lazy_union_conversion::bitset );
        TestFixture::finish( dense, how );
        EXPECT_EQ( dense.front(), 0U );
        EXPECT_EQ( dense.back(), 65'535U );
        EXPECT_EQ( dense.to_vector(), eager.to_vector() );
        EXPECT_EQ( dense.validate(), nullptr );
    }
}

TYPED_TEST( LazyUnionConversion, a_run_accumulator_takes_every_operand_kind ) {
    using Bitmap = TypeParam;
    struct scenario {
        char const * name;
        Bitmap       operand;
    };
    std::vector<scenario> scenarios;
    scenarios.push_back( { "run",    TestFixture::runs_of( { { 500, 2'000 }, { 40'000, 40'100 } } ) } );
    scenarios.push_back( { "array",  TestFixture::array_of( { 1, 3, 600, 7'000, 65'535 } ) } );
    scenarios.push_back( { "bitset", TestFixture::bitset_of( 1, 3 ) } );
    for ( auto const & each : scenarios ) {
        auto const accumulator_seed{ TestFixture::runs_of( { { 0, 400 }, { 1'000, 3'000 }, { 30'000, 31'000 } } ) };
        ASSERT_EQ( accumulator_seed.statistics().run_containers, 1U ) << each.name;
        std::vector<Bitmap> const operands{ accumulator_seed, each.operand };
        for ( auto const how : { finisher::repair, finisher::keep_bitsets, finisher::finish } ) {
            TestFixture::expect_union( operands, lazy_union_conversion::bitset, how, each.name );
        }
        auto const accumulator{ TestFixture::fold( operands, lazy_union_conversion::bitset, finisher::repair ) };
        TestFixture::expect_kind_after_repair( accumulator, false, each.name );
    }
}

TYPED_TEST( LazyUnionConversion, a_full_run_is_the_result_whatever_the_accumulator_chunk_is ) {
    using Bitmap = TypeParam;
    auto const full{ TestFixture::runs_of( { { 0, chunk_size - 1U } } ) };
    ASSERT_EQ( full.statistics().run_containers, 1U );
    std::vector<Bitmap> const seeds{
        TestFixture::runs_of( { { 10, 900 } } ),
        TestFixture::array_of( { 5, 9, 700 } ),
        TestFixture::bitset_of( 0, 7 ),
    };
    for ( auto const & seed : seeds ) {
        std::vector<Bitmap> const operands{ seed, full, TestFixture::array_of( { 1, 2, 3 } ) };
        auto const accumulator{ TestFixture::fold( operands, lazy_union_conversion::bitset, finisher::repair ) };
        EXPECT_EQ( accumulator.size(), chunk_size );
        EXPECT_EQ( accumulator.validate(), nullptr );
        TestFixture::expect_kind_after_repair( accumulator, true, "full run" );
    }
}

TYPED_TEST( LazyUnionConversion, an_array_accumulator_meeting_a_run_becomes_a_bitset ) {
    using Bitmap = TypeParam;
    std::vector<Bitmap> const operands{ TestFixture::array_of( { 2, 3, 5, 700 } ), TestFixture::runs_of( { { 100, 9'999 } } ) };
    for ( auto const how : { finisher::repair, finisher::keep_bitsets, finisher::finish } ) {
        TestFixture::expect_union( operands, lazy_union_conversion::bitset, how, "array then run" );
    }
    auto const accumulator{ TestFixture::fold( operands, lazy_union_conversion::bitset, finisher::repair ) };
    TestFixture::expect_kind_after_repair( accumulator, false, "array then run" );
}

TYPED_TEST( LazyUnionConversion, chunks_only_one_side_has_are_not_converted ) {
    using Bitmap = TypeParam;
    auto const accumulator_seed{ TestFixture::runs_of( { { 100, 20'000 } }, 3 ) };
    auto const operand{ TestFixture::runs_of( { { 100, 20'000 } }, 5 ) };
    ASSERT_EQ( accumulator_seed.statistics().run_containers, 1U );
    auto accumulator{ TestFixture::fold( { operand }, lazy_union_conversion::bitset, finisher::repair, accumulator_seed ) };
    auto const stats{ accumulator.statistics() };
    EXPECT_EQ( stats.run_containers, 2U );
    EXPECT_EQ( stats.bitset_containers, 0U );
    EXPECT_EQ( accumulator.size(), 2U * 19'901U );
    EXPECT_EQ( accumulator.validate(), nullptr );
}

TYPED_TEST( LazyUnionConversion, a_shared_accumulator_leaves_the_other_holder_alone ) {
    using Bitmap = TypeParam;
    auto const seed{ TestFixture::runs_of( { { 100, 20'000 }, { 30'000, 30'500 } } ) };
    auto const seed_values{ seed.to_vector() };
    auto const operand{ TestFixture::array_of( { 4, 40'000 } ) };
    auto accumulator{ seed };
    accumulator.bulk_or_intermediate( operand, lazy_union_conversion::bitset );
    accumulator.bulk_or_repair_after_lazy();
    EXPECT_EQ( seed.to_vector(), seed_values );
    EXPECT_EQ( seed.statistics().run_containers, 1U );
    EXPECT_EQ( accumulator.size(), seed_values.size() + 2U );
    EXPECT_EQ( accumulator.validate(), nullptr );
}

TYPED_TEST( LazyUnionConversion, the_default_keeps_the_runs ) {
    using Bitmap = TypeParam;
    std::vector<Bitmap> const operands{
        TestFixture::runs_of( { { 100, 20'000 } } ),
        TestFixture::runs_of( { { 15'000, 30'000 } } ),
    };
    TestFixture::expect_union( operands, lazy_union_conversion::none, finisher::repair, "default" );
    auto accumulator{ operands.front() };
    accumulator.bulk_or_intermediate( operands.back() );
    accumulator.bulk_or_repair_after_lazy();
    EXPECT_EQ( accumulator.statistics().run_containers, 1U );
}

TYPED_TEST( LazyUnionConversion, random_operands_give_the_plain_union ) {
    using Bitmap = TypeParam;
    std::mt19937 random{ 7'654'321 };
    auto const pick{ [ & ]( std::uint32_t const low, std::uint32_t const high ) {
        return std::uniform_int_distribution<std::uint32_t>{ low, high }( random );
    } };
    // One chunk per operand, of a random form; a full-domain run now and then.
    auto const make_operand{ [ & ]( std::uint32_t const key, bool & full_run ) {
        switch ( pick( 0, 9 ) ) {
            case 0: case 1: case 2: {
                std::set<std::uint32_t> members;
                auto const count{ pick( 1, pick( 0, 1 ) != 0 ? 60 : 3'000 ) };
                while ( members.size() < count ) { members.insert( pick( 0, chunk_size - 1U ) ); }
                return TestFixture::array_of( values( members.begin(), members.end() ), key );
            }
            case 3: case 4: case 5: case 6: {
                closed_ranges ranges;
                auto const count{ pick( 1, 6 ) };
                for ( std::uint32_t i{ 0 }; i < count; ++i ) {
                    auto const first{ pick( 0, chunk_size - 1U ) };
                    ranges.emplace_back( first, std::min( chunk_size - 1U, first + pick( 0, pick( 0, 1 ) != 0 ? 200 : 20'000 ) ) );
                }
                return TestFixture::runs_of( ranges, key );
            }
            case 7: case 8: {
                auto const first{ pick( 0, 5 ) };
                auto const step { pick( 2, 9 ) };
                return TestFixture::bitset_of( first, step, key );
            }
            default:
                full_run = true;
                return TestFixture::runs_of( { { 0, chunk_size - 1U } }, key );
        }
    } };
    std::size_t converted_kinds{ 0 };
    for ( int round{ 0 }; round < 400; ++round ) {
        std::vector<Bitmap> operands;
        bool full_run{ false };
        auto const count{ pick( 2, 7 ) };
        for ( std::uint32_t i{ 0 }; i < count; ++i ) {
            operands.push_back( make_operand( 0, full_run ) );
        }
        auto const expected{ TestFixture::union_of( operands ) };
        for ( auto const how : { finisher::repair, finisher::keep_bitsets, finisher::finish } ) {
            auto const accumulator{ TestFixture::fold( operands, lazy_union_conversion::bitset, how ) };
            EXPECT_EQ( accumulator.validate(), nullptr ) << round;
            ASSERT_EQ( accumulator.to_vector(), expected ) << round;
            EXPECT_EQ( accumulator.size(), expected.size() ) << round;
        }
        auto const repaired{ TestFixture::fold( operands, lazy_union_conversion::bitset, finisher::repair ) };
        // A full-domain run that is not the first operand reaches the chunk's end as that run; one that comes first
        // is a known-full accumulator and stays; a union that is the whole chunk through other operands is the full run or a bitset.
        TestFixture::expect_kind_after_repair( repaired, full_run, "random" );
        converted_kinds += repaired.statistics().bitset_containers;
        auto const unconverted{ TestFixture::fold( operands, lazy_union_conversion::none, finisher::repair ) };
        EXPECT_EQ( unconverted.to_vector(), expected ) << round;
    }
    EXPECT_GT( converted_kinds, 20U );
}

TYPED_TEST( LazyUnionConversion, random_multi_chunk_operands_give_the_plain_union ) {
    using Bitmap = TypeParam;
    std::mt19937 random{ 1'357'911 };
    auto const pick{ [ & ]( std::uint32_t const low, std::uint32_t const high ) {
        return std::uniform_int_distribution<std::uint32_t>{ low, high }( random );
    } };
    for ( int round{ 0 }; round < 200; ++round ) {
        std::vector<Bitmap> operands;
        auto const count{ pick( 2, 6 ) };
        for ( std::uint32_t i{ 0 }; i < count; ++i ) {
            Bitmap operand;
            for ( std::uint32_t key{ 0 }; key < 6; ++key ) {
                if ( pick( 0, 2 ) == 0 ) {
                    continue;
                }
                switch ( pick( 0, 2 ) ) {
                    case 0: operand |= TestFixture::array_of( { pick( 0, 100 ), 200 + pick( 0, 100 ), 500 + pick( 0, 1'000 ) }, key ); break;
                    case 1: operand |= TestFixture::runs_of( { { pick( 0, 1'000 ), 2'000 + pick( 0, 30'000 ) } }, key ); break;
                    default: operand |= TestFixture::bitset_of( pick( 0, 3 ), pick( 2, 5 ), key ); break;
                }
            }
            operands.push_back( std::move( operand ) );
        }
        auto const expected{ TestFixture::union_of( operands ) };
        for ( auto const how : { finisher::repair, finisher::keep_bitsets, finisher::finish } ) {
            auto const accumulator{ TestFixture::fold( operands, lazy_union_conversion::bitset, how ) };
            EXPECT_EQ( accumulator.validate(), nullptr ) << round;
            ASSERT_EQ( accumulator.to_vector(), expected ) << round;
            EXPECT_EQ( accumulator.size(), expected.size() ) << round;
        }
    }
}

}  // namespace
