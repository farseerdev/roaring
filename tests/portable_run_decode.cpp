// The portable loader's run-list decoder against a plain serial decoder: the same verdict on every list, and for an
// accepted list the same runs and value count. The decoder refuses a list only when a run ends past the chunk or the
// runs hold more values than a chunk can; their order and overlap are for validate() to judge, so lists that overlap or
// run backwards are accepted and must come out as given. The lists are random, mutated at every position that matters to
// a vectorised decoder (the first and last run, every position around a vector boundary, the tail), and damaged in the
// ways a loader meets: overlap, wrong order, an end past 65535 in the middle and at the end of the list. The input and
// output buffers are exactly as long as the list, so a read or write past it is caught by a sanitiser.

#include "bitmap_definitions.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using frsr::roaring::run;
using decoded_run = run<std::uint16_t>;

struct wire_run {
    std::uint32_t begin;          // the wire holds 16 bits of each; wider values are written truncated
    std::uint32_t length_less_one;
};
using run_list = std::vector<wire_run>;

struct verdict {
    bool          accepted;
    std::uint32_t covered;
    std::vector<decoded_run> runs;
};

// Straight from the definition: every run ends within 16 bits and the runs hold no more than a chunk's values together.
verdict decode_serially( std::vector<std::byte> const & bytes, std::size_t const count ) {
    verdict result{ true, 0, {} };
    std::uint64_t covered{ 0 };
    for ( std::size_t r{ 0 }; r < count; ++r ) {
        std::uint16_t begin, length_less_one;
        std::memcpy( &begin, bytes.data() + 4 * r, 2 );
        std::memcpy( &length_less_one, bytes.data() + 4 * r + 2, 2 );
        std::int64_t const end{ std::int64_t{ begin } + length_less_one };
        if ( end > 0xFFFF ) {
            result.accepted = false;
        }
        covered += std::uint64_t{ length_less_one } + 1U;
        result.runs.push_back( { begin, static_cast<std::uint16_t>( end ) } );
    }
    result.accepted = result.accepted && covered <= 0x10000U;
    result.covered = static_cast<std::uint32_t>( covered );
    return result;
}

std::vector<std::byte> encode( run_list const & list ) {
    std::vector<std::byte> bytes( 4 * list.size() );
    for ( std::size_t r{ 0 }; r < list.size(); ++r ) {
        auto const begin{ static_cast<std::uint16_t>( list[ r ].begin ) };
        auto const length{ static_cast<std::uint16_t>( list[ r ].length_less_one ) };
        std::memcpy( bytes.data() + 4 * r, &begin, 2 );
        std::memcpy( bytes.data() + 4 * r + 2, &length, 2 );
    }
    bytes.shrink_to_fit();
    return bytes;
}

// Runs the decoder under test on `list` and compares it with the serial one.
void expect_same_verdict( run_list const & list, std::string const & what ) {
    ASSERT_FALSE( list.empty() );
    auto const bytes{ encode( list ) };
    auto const expected{ decode_serially( bytes, list.size() ) };

    std::vector<decoded_run> out( list.size() );
    out.shrink_to_fit();
    auto const covered{ frsr::roaring::detail::portable_decode_runs( bytes.data(), list.size(), out.data() ) };
    bool const accepted{ covered <= 0x10000U };

    ASSERT_EQ( accepted, expected.accepted ) << what << ", " << list.size() << " runs";
    if ( accepted ) {
        EXPECT_EQ( covered, expected.covered ) << what << ", " << list.size() << " runs";
        for ( std::size_t r{ 0 }; r < list.size(); ++r ) {
            ASSERT_TRUE( out[ r ].begin == expected.runs[ r ].begin && out[ r ].end == expected.runs[ r ].end ) << what << ", run " << r << " of " << list.size();
        }
    }
}

// A well-formed list of `count` runs: lengths of 1 to `longest`, gaps of 1 (touching, if `touching`) or 2 to `widest`
// values between them. Fewer runs than asked for if the chunk is full.
run_list valid_list( std::mt19937 & rng, std::size_t const count, std::uint32_t const longest, std::uint32_t const widest, bool const touching ) {
    run_list list;
    std::uint32_t at{ static_cast<std::uint32_t>( rng() % 4 ) };
    for ( std::size_t r{ 0 }; r < count; ++r ) {
        std::uint32_t const length{ static_cast<std::uint32_t>( rng() % longest ) };
        if ( at + length > 0xFFFF ) {
            break;
        }
        list.push_back( { at, length } );
        std::uint32_t const gap{ touching && rng() % 4 == 0 ? 1U : 2U + static_cast<std::uint32_t>( rng() % widest ) };
        at += length + gap;
    }
    if ( list.empty() ) {
        list.push_back( { 0, 0 } );
    }
    return list;
}

// Run counts at, just below and just above every multiple of a vector's runs up to a few vectors, then a few larger ones.
std::vector<std::size_t> interesting_counts() {
    std::vector<std::size_t> counts;
    for ( std::size_t c{ 1 }; c <= 70; ++c ) {
        counts.push_back( c );
    }
    for ( std::size_t c : { 95, 96, 97, 127, 128, 129, 255, 256, 257, 500, 1000, 2000, 4097 } ) {
        counts.push_back( c );
    }
    return counts;
}

TEST( FrsrRoaringPortableRunDecode, ValidListsOfEveryShape ) {
    std::mt19937 rng{ 12345 };
    for ( auto const count : interesting_counts() ) {
        for ( bool const touching : { false, true } ) {
            for ( std::uint32_t const longest : { 1U, 3U, 40U } ) {
                expect_same_verdict( valid_list( rng, count, longest, 6, touching ), "valid" );
            }
        }
    }
}

TEST( FrsrRoaringPortableRunDecode, EveryPositionDamagedEveryWay ) {
    std::mt19937 rng{ 777 };
    for ( auto const count : interesting_counts() ) {
        auto const valid{ valid_list( rng, count, 5, 5, false ) };
        auto const n{ valid.size() };
        // every position for short lists, the interesting ones (around vector boundaries and the ends) for long ones
        std::vector<std::size_t> positions;
        for ( std::size_t at{ 0 }; at < n; ++at ) {
            if ( n <= 70 || at < 20 || at + 20 >= n || at % 8 < 2 || at % 8 > 5 ) {
                positions.push_back( at );
            }
        }
        for ( auto const at : positions ) {
            auto const end_before{ at != 0 ? valid[ at - 1 ].begin + valid[ at - 1 ].length_less_one : 0U };
            auto const stretch{ [ & ]( std::uint32_t const begin, std::uint32_t const length ) { auto list{ valid }; list[ at ] = { begin, length }; return list; } };
            // starts on the last value of the run before it / one value earlier / on its start / touches it
            if ( at != 0 ) {
                expect_same_verdict( stretch( end_before, 1 ), "begins on the previous end" );
                expect_same_verdict( stretch( end_before - 1, 1 ), "begins before the previous end" );
                expect_same_verdict( stretch( valid[ at - 1 ].begin, 0 ), "begins where the previous begins" );
                expect_same_verdict( stretch( end_before + 1, valid[ at ].length_less_one ), "touches the previous run" );
                auto swapped{ valid };
                std::swap( swapped[ at ], swapped[ at - 1 ] );
                expect_same_verdict( swapped, "two runs swapped" );
            }
            // ends exactly on the last value of the chunk, one past it, far past it
            for ( std::uint32_t const past : { 0U, 1U, 2U, 100U } ) {
                auto list{ valid };
                list[ at ].length_less_one = 0xFFFFU - list[ at ].begin + past;
                if ( list[ at ].length_less_one > 0xFFFFU ) {
                    list[ at ].length_less_one = 0xFFFFU;   // the wire cannot hold more: begin + 65535 is past the chunk
                }
                expect_same_verdict( list, "run to the end of the chunk, plus " + std::to_string( past ) );
            }
            // the run before the last one carrying a wrapping end (begin + length past 16 bits modulo 16 bits lands back inside the list)
            auto wrapped{ valid };
            wrapped[ at ].length_less_one = 0xFFFFU;
            expect_same_verdict( wrapped, "length 65536 less one" );
        }
        // a last run that ends exactly at, and one value past, the end of the chunk
        for ( std::uint32_t const past : { 0U, 1U } ) {
            auto list{ valid };
            list.back().begin = 65530U;
            list.back().length_less_one = 5U + past;
            if ( n >= 2 && valid[ n - 2 ].begin + valid[ n - 2 ].length_less_one >= 65530U ) {
                continue;
            }
            expect_same_verdict( list, "last run ends at the chunk end plus " + std::to_string( past ) );
        }
    }
}

TEST( FrsrRoaringPortableRunDecode, RandomWordsAgreeWithTheSerialDecoder ) {
    std::mt19937 rng{ 4242 };
    for ( auto const count : interesting_counts() ) {
        for ( int round{ 0 }; round < 40; ++round ) {
            run_list list;
            for ( std::size_t r{ 0 }; r < count; ++r ) {
                list.push_back( { static_cast<std::uint32_t>( rng() & 0xFFFFU ), static_cast<std::uint32_t>( rng() & 0xFFFFU ) } );
            }
            expect_same_verdict( list, "random words" );
            // sorted by begin with small lengths: mostly valid, with the occasional overlap
            std::ranges::sort( list, {}, &wire_run::begin );
            for ( auto & wire : list ) {
                wire.length_less_one &= 7U;
            }
            expect_same_verdict( list, "sorted random runs" );
        }
    }
}

TEST( FrsrRoaringPortableRunDecode, OverlappingRunsHoldingMoreThanAChunkAreRefused ) {
    // Every run is the whole chunk, or a long stretch of it: the sums in the length lanes would wrap round
    // to a small number if they did not saturate.
    for ( auto const count : interesting_counts() ) {
        for ( std::uint32_t const length_less_one : { 0xFFFFU, 0x8000U, 0x4000U, 0x1000U, 0x100U } ) {
            run_list list( count, wire_run{ 0, length_less_one } );
            expect_same_verdict( list, "overlapping long runs" );
            // exactly a chunk's values: accepted
            run_list exact( count, wire_run{ 0, 0 } );
            if ( count > 1 ) {
                exact.resize( 1 );
                exact[ 0 ].length_less_one = 0xFFFFU - static_cast<std::uint32_t>( count - 1 );
                for ( std::size_t r{ 1 }; r < count; ++r ) {
                    exact.push_back( { 0, 0 } );
                }
                expect_same_verdict( exact, "overlapping runs holding exactly a chunk" );
            }
        }
    }
}

TEST( FrsrRoaringPortableRunDecode, RunsPastTheChunkInSeveralLanesAreRefused ) {
    // Every run ends exactly one past the chunk: the flags of the lanes must not cancel one another out.
    for ( auto const count : interesting_counts() ) {
        for ( std::uint32_t const begin : { 0x8000U, 0xFFFFU, 0x4000U } ) {
            run_list list( count, wire_run{ begin, 0x10000U - begin } );
            for ( std::size_t r{ 0 }; r < count; ++r ) { list[ r ].length_less_one &= 0xFFFFU; }
            expect_same_verdict( list, "every run one past the chunk" );
        }
    }
}

TEST( FrsrRoaringPortableRunDecode, WholeChunkShapes ) {
    // one run over the whole chunk
    expect_same_verdict( { { 0, 0xFFFFU } }, "one run over the chunk" );
    // every other value: the longest list a chunk can hold without touching runs, and then touching (single values side by side)
    run_list sparse;
    for ( std::uint32_t at{ 0 }; at <= 0xFFFFU; at += 2 ) {
        sparse.push_back( { at, 0 } );
    }
    expect_same_verdict( sparse, "every other value" );
    run_list touching;
    for ( std::uint32_t at{ 0 }; at <= 0xFFFEU; ++at ) {
        touching.push_back( { at, 0 } );
    }
    expect_same_verdict( touching, "65535 single values side by side" );
    // runs as long as the chunk allows next to each other and in total 65536 values
    for ( std::size_t pieces : { 2, 3, 7, 8, 9, 16, 17, 64, 100 } ) {
        run_list list;
        std::uint32_t at{ 0 };
        for ( std::size_t p{ 0 }; p < pieces; ++p ) {
            std::uint32_t const share{ static_cast<std::uint32_t>( 65536U / pieces ) - ( p == 0 ? 0U : 0U ) };
            std::uint32_t const length{ p + 1 == pieces ? 0x10000U - at : share };
            list.push_back( { at, length - 1U } );
            at += length;
        }
        expect_same_verdict( list, "the chunk split into " + std::to_string( pieces ) + " touching runs" );
    }
}

} // namespace
