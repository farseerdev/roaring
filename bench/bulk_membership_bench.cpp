// Sequences of membership tests on a bitmap that does not change: contains(), and contains_bulk() with each of its two contexts.
//
// usage: frsr_roaring_bulk_membership_bench [--cell substring] [--arm substring] [--reps R] [--min-ms M]
//
// Every cell probes a bitmap with up to 65536 precomputed keys, one context for the whole pass. Cells:
//   Hit32, Miss32, HitShuffled32  the values i * step; the probes are the values, the values + 1, and the values in random order
//   Runs                          chunks that all hold N runs over half of the chunk: every k-th key in order, or random keys
//   Bitset                        chunks of random values above the array limit, probed in order or at random
//   OneChunk, OutsideOneChunk     a bitmap with one chunk, probed inside it or only outside
//   ChunkProbe                    512 values in each of N chunks: ascending keys over all the chunks, or random keys
// Output, tab separated: cell arm ns cycles instructions branch-misses, all per probe (the median of the repetitions; the
// counters are 0 where the system does not give them).
#include <frsr/roaring/bitmap.hpp>

#ifdef FRSR_ROARING_HAS_CROARING
#   include <roaring/roaring.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined( __linux__ )
#   include <linux/perf_event.h>
#   include <sys/ioctl.h>
#   include <sys/syscall.h>
#   include <unistd.h>
#endif

namespace {

using bitmap32 = frsr::roaring::bitmap<std::uint32_t>;

struct config {
    std::string cell;
    std::string arm;
    int         reps{ 7 };
    double      min_ms{ 10 };
};
config C;

struct counters {
    std::array<int, 3> fds{ -1, -1, -1 };
    counters() {
#if defined( __linux__ )
        constexpr std::array<std::uint64_t, 3> events{ PERF_COUNT_HW_CPU_CYCLES, PERF_COUNT_HW_INSTRUCTIONS, PERF_COUNT_HW_BRANCH_MISSES };
        for ( std::size_t i{ 0 }; i < events.size(); ++i ) {
            perf_event_attr attr{};
            attr.type = PERF_TYPE_HARDWARE;
            attr.size = sizeof( attr );
            attr.config = events[ i ];
            attr.exclude_kernel = 1;
            attr.exclude_hv = 1;
            fds[ i ] = static_cast<int>( syscall( SYS_perf_event_open, &attr, 0, -1, -1, 0 ) );
        }
#endif
    }
    [[nodiscard]] std::array<double, 3> read_all() const {
        std::array<double, 3> values{};
#if defined( __linux__ )
        for ( std::size_t i{ 0 }; i < fds.size(); ++i ) {
            std::uint64_t value{ 0 };
            if ( fds[ i ] >= 0 && ::read( fds[ i ], &value, sizeof( value ) ) == sizeof( value ) ) { values[ i ] = static_cast<double>( value ); }
        }
#endif
        return values;
    }
};

std::uint64_t volatile g_sink;
// One set for the program: more events than the processor counts at a time would share the counters.
counters const pmu;

template <typename Pass>
void measure( std::string const & cell, char const * const arm, std::size_t const probes, std::uint64_t const expected, Pass const & pass ) {
    if ( !C.arm.empty() && !std::strstr( arm, C.arm.c_str() ) ) { return; }
    if ( auto const hits{ pass() }; hits != expected ) {
        std::fprintf( stderr, "%s %s: %llu hits, expected %llu\n", cell.c_str(), arm, static_cast<unsigned long long>( hits ), static_cast<unsigned long long>( expected ) );
        std::exit( 4 );
    }
    using clock = std::chrono::steady_clock;
    std::vector<std::array<double, 4>> samples;
    for ( int r{ 0 }; r < C.reps; ++r ) {
        std::uint64_t sum{ 0 };
        std::size_t   passes{ 0 };
        double        ns{ 0 };
        auto const before{ pmu.read_all() };
        auto const start { clock::now() };
        do {
            sum += pass();
            ++passes;
            ns = std::chrono::duration<double, std::nano>( clock::now() - start ).count();
        } while ( ns < C.min_ms * 1e6 );
        auto const after{ pmu.read_all() };
        g_sink = sum;
        auto const n{ static_cast<double>( passes * probes ) };
        samples.push_back( { ns / n, ( after[ 0 ] - before[ 0 ] ) / n, ( after[ 1 ] - before[ 1 ] ) / n, ( after[ 2 ] - before[ 2 ] ) / n } );
    }
    std::printf( "%s\t%s", cell.c_str(), arm );
    for ( std::size_t column{ 0 }; column < 4; ++column ) {
        std::ranges::sort( samples, {}, [ = ]( auto const & s ) { return s[ column ]; } );
        std::printf( "\t%.4f", samples[ samples.size() / 2 ][ column ] );
    }
    std::printf( "\n" );
    std::fflush( stdout );
}

[[gnu::noinline]] std::uint64_t pass_contains( bitmap32 const & bm, std::vector<std::uint32_t> const & probes ) {
    std::uint64_t hits{ 0 };
    for ( auto const v : probes ) { hits += bm.contains( v ); }
    return hits;
}
template <typename Context>
[[gnu::noinline]] std::uint64_t pass_bulk( bitmap32 const & bm, std::vector<std::uint32_t> const & probes ) {
    Context ctx{};
    std::uint64_t hits{ 0 };
    for ( auto const v : probes ) { hits += bm.contains_bulk( ctx, v ); }
    return hits;
}
// The same through a call that is not inlined: link-time optimization inlines a function with one call site, which a program that
// uses it in several places does not get.
[[gnu::noinline]] std::uint64_t pass_bulk_called( bitmap32 const & bm, std::vector<std::uint32_t> const & probes ) {
    using function = bool ( bitmap32::* )( bitmap32::bulk_context &, std::uint32_t ) const noexcept;
    static function volatile const held{ &bitmap32::contains_bulk };
    function const contains_bulk{ held };
    bitmap32::bulk_context ctx{};
    std::uint64_t hits{ 0 };
    for ( auto const v : probes ) { hits += ( bm.*contains_bulk )( ctx, v ); }
    return hits;
}
#ifdef FRSR_ROARING_HAS_CROARING
[[gnu::noinline]] std::uint64_t pass_reference( roaring_bitmap_t const * const bm, std::vector<std::uint32_t> const & probes ) {
    std::uint64_t hits{ 0 };
    for ( auto const v : probes ) { hits += roaring_bitmap_contains( bm, v ); }
    return hits;
}
[[gnu::noinline]] std::uint64_t pass_reference_bulk( roaring_bitmap_t const * const bm, std::vector<std::uint32_t> const & probes ) {
    roaring_bulk_context_t ctx{};
    std::uint64_t hits{ 0 };
    for ( auto const v : probes ) { hits += roaring_bitmap_contains_bulk( bm, &ctx, v ); }
    return hits;
}
#endif

constexpr std::size_t probe_count{ 65536 };

// `values` ascending; `probes` as they are asked.
void run_cell( std::string const & cell, std::vector<std::uint32_t> const & values, std::vector<std::uint32_t> const & probes ) {
    if ( !C.cell.empty() && !std::strstr( cell.c_str(), C.cell.c_str() ) ) { return; }
    std::uint64_t expected{ 0 };
    for ( auto const v : probes ) { expected += std::ranges::binary_search( values, v ); }
    bitmap32 bm;
    bm.add_many( values );
    bm.optimize();
    measure( cell, "contains"         , probes.size(), expected, [ & ] { return pass_contains                           ( bm, probes ); } );
    measure( cell, "bulk_context"      , probes.size(), expected, [ & ] { return pass_bulk<bitmap32::bulk_context      >( bm, probes ); } );
    measure( cell, "bulk_context_called", probes.size(), expected, [ & ] { return pass_bulk_called( bm, probes ); } );
    measure( cell, "const_bulk_context", probes.size(), expected, [ & ] { return pass_bulk<bitmap32::const_bulk_context>( bm, probes ); } );
#ifdef FRSR_ROARING_HAS_CROARING
    auto * const reference{ roaring_bitmap_of_ptr( values.size(), values.data() ) };
    roaring_bitmap_run_optimize( reference );
    roaring_bitmap_shrink_to_fit( reference );
    measure( cell, "croaring_contains", probes.size(), expected, [ & ] { return pass_reference     ( reference, probes ); } );
    measure( cell, "croaring_bulk"    , probes.size(), expected, [ & ] { return pass_reference_bulk( reference, probes ); } );
    roaring_bitmap_free( reference );
#endif
}

template <typename Make>
std::vector<std::uint32_t> make( std::size_t const count, Make const & value ) {
    std::vector<std::uint32_t> result( count );
    for ( std::size_t i{ 0 }; i < count; ++i ) { result[ i ] = static_cast<std::uint32_t>( value( i ) ); }
    return result;
}

void stepped_values() {
    std::mt19937_64 rng{ 1 };
    for ( std::size_t const count : { 1000U, 10000U, 100000U, 1000000U } ) {
        for ( std::size_t const step : { 1U, 256U, 65536U } ) {
            if ( count * step > std::size_t{ 1 } << 32 ) { continue; }
            auto const values{ make( count, [ & ]( std::size_t const i ) { return i * step; } ) };
            auto const shape { "/count=" + std::to_string( count ) + "/step=" + std::to_string( step ) };
            auto const probes{ std::min( count, probe_count ) };
            run_cell( "Hit32"         + shape, values, make( probes, [ & ]( std::size_t const i ) { return i * step; } ) );
            run_cell( "Miss32"        + shape, values, make( probes, [ & ]( std::size_t const i ) { return ( step == 1 ? count + i : i * step + 1 ); } ) );
            run_cell( "HitShuffled32" + shape, values, make( probes, [ & ]( std::size_t       ) { return ( rng() % count ) * step; } ) );
        }
    }
}

void run_containers() {
    constexpr std::size_t chunks{ 32 };
    for ( std::size_t const runs : { 4U, 36U, 484U } ) {
        std::mt19937_64 rng{ runs };
        std::vector<std::uint32_t> values;
        for ( std::size_t c{ 0 }; c < chunks; ++c ) {
            // 2 * runs distinct boundaries: the keys between the first and the second are held, and so on.
            std::vector<std::uint32_t> edges;
            while ( edges.size() < 2 * runs ) {
                for ( auto missing{ 2 * runs - edges.size() }; missing != 0; --missing ) { edges.push_back( static_cast<std::uint32_t>( rng() % 65536 ) ); }
                std::ranges::sort( edges );
                edges.erase( std::unique( edges.begin(), edges.end() ), edges.end() );
            }
            for ( std::size_t r{ 0 }; r < runs; ++r ) {
                for ( auto v{ edges[ 2 * r ] }; v < edges[ 2 * r + 1 ]; ++v ) { values.push_back( static_cast<std::uint32_t>( c * 65536 + v ) ); }
            }
        }
        auto const shape{ "Runs/runs=" + std::to_string( runs ) };
        for ( std::size_t const stride : { 1U, 7U, 31U } ) {
            run_cell( shape + "/every=" + std::to_string( stride ), values, make( probe_count, [ & ]( std::size_t const i ) { return i * stride; } ) );
        }
        run_cell( shape + "/random", values, make( probe_count, [ & ]( std::size_t ) { return rng() % ( chunks * 65536 ); } ) );
    }
}

void bitsets() {
    std::mt19937_64 rng{ 3 };
    constexpr std::size_t chunks{ 32 };
    std::vector<std::uint32_t> values;
    for ( std::size_t v{ 0 }; v < chunks * 65536; ++v ) {
        if ( rng() % 4 == 0 ) { values.push_back( static_cast<std::uint32_t>( v ) ); }
    }
    run_cell( "Bitset/every=7", values, make( probe_count, [ & ]( std::size_t const i ) { return i * 7; } ) );
    run_cell( "Bitset/random" , values, make( probe_count, [ & ]( std::size_t         ) { return rng() % ( chunks * 65536 ); } ) );
}

void one_chunk() {
    std::mt19937_64 rng{ 4 };
    auto const array { make( 1000 , [ & ]( std::size_t const i ) { return 65536 + i * 64; } ) };
    std::vector<std::uint32_t> bits;
    for ( std::size_t v{ 0 }; v < 65536; ++v ) {
        if ( rng() % 4 == 0 ) { bits.push_back( static_cast<std::uint32_t>( 65536 + v ) ); }
    }
    auto const run{ make( 30000, [ & ]( std::size_t const i ) { return 65536 + 1000 + i; } ) };
    auto const inside { make( probe_count, [ & ]( std::size_t const i ) { return 65536 + i; } ) };
    auto const random { make( probe_count, [ & ]( std::size_t         ) { return 65536 + rng() % 65536; } ) };
    auto const outside{ make( probe_count, [ & ]( std::size_t const i ) { return 131072 + i * 7; } ) };
    auto const both{ [ & ]( std::string const & name, std::vector<std::uint32_t> const & values ) {
        run_cell( "OneChunk/" + name + "/every=1", values, inside );
        run_cell( "OneChunk/" + name + "/random" , values, random );
    } };
    both( "array" , array );
    both( "bitset", bits  );
    both( "run"   , run   );
    run_cell( "OutsideOneChunk", array, outside );
}

void chunk_probe() {
    for ( std::size_t const chunks : { 64U, 256U, 1024U } ) {
        std::mt19937_64 rng{ chunks };
        auto const values{ make( chunks * 512, [ & ]( std::size_t const i ) { return ( i / 512 ) * 65536 + ( i % 512 ) * 64; } ) };
        auto const shape { "/chunks=" + std::to_string( chunks ) };
        run_cell( "ChunkProbe/ascending" + shape, values, make( probe_count, [ & ]( std::size_t const i ) { return i * chunks; } ) );
        run_cell( "ChunkProbe/scatter"   + shape, values, make( probe_count, [ & ]( std::size_t         ) { return rng() % ( chunks * 65536 ); } ) );
    }
}

} // namespace

int main( int const argc, char const * const * const argv ) {
    for ( int i{ 1 }; i + 1 < argc; i += 2 ) {
        std::string const option{ argv[ i ] };
        if      ( option == "--cell"   ) { C.cell   = argv[ i + 1 ]; }
        else if ( option == "--arm"    ) { C.arm    = argv[ i + 1 ]; }
        else if ( option == "--reps"   ) { C.reps   = std::atoi( argv[ i + 1 ] ); }
        else if ( option == "--min-ms" ) { C.min_ms = std::atof( argv[ i + 1 ] ); }
        else { std::fprintf( stderr, "unknown option %s\n", option.c_str() ); return 2; }
    }
    stepped_values();
    run_containers();
    bitsets();
    one_chunk();
    chunk_probe();
}
