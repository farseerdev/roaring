// Lookups in run containers: the searches of a list of runs on their own, and contains() / contains_bulk() of whole bitmaps around them,
// each as a lookup without an order argument and as one of keys in random order (lookup_order.hpp).
//
// usage: frsr_roaring_run_lookup_bench [--runs N|mixed] [--chunks N] [--arm substring] [--order random|ascending] [--reps R] [--min-ms M]
//
// Each cell is a set of chunks that all hold N runs (mixed: from 1 to 2000, short lists as often as long ones) with begins and ends
// drawn at random (half of a chunk is covered), probed with 65536 precomputed values, about half of them covered, in a random or in
// ascending order. "independent" lookups do not wait for each other, "dependent" ones each need the answer of the one before, and
// after a "branching" one the caller branches on the answer. Output, tab separated: arm runs chunks order mode ns cycles instructions
// branch-misses, all per lookup (the median of the repetitions; counters are 0 where the kernel does not give them).
#include <frsr/roaring/bitmap.hpp>

#ifdef FRSR_ROARING_HAS_CROARING
#   include <roaring/roaring.h>
#   include <roaring/containers/run.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <span>
#include <string>
#include <vector>

#if defined( __linux__ )
#   include <linux/perf_event.h>
#   include <sys/ioctl.h>
#   include <sys/syscall.h>
#   include <unistd.h>
#endif

namespace {

using namespace frsr::roaring;
using run16 = run<std::uint16_t>;

struct config {
    std::string runs;
    std::size_t chunks{ 0 };
    std::string arm;
    std::string order;
    int         reps{ 7 };
    double      min_ms{ 20 };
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

constexpr std::size_t mixed{ 0 };   // the run count of a cell whose chunks differ in theirs
constexpr std::size_t probe_count{ 65536 };
std::uint64_t         g_sink;
std::uint32_t volatile g_zero{ 0 };

struct data_set {
    std::vector<std::vector<run16>> lists;    // one per chunk
    std::vector<std::uint32_t>      probes;   // chunk << 16 | low
};

data_set make_data( std::size_t const cell_runs, std::size_t const chunks, bool const ascending ) {
    std::mt19937_64 rng{ 0x5eed + cell_runs * 131 + chunks };
    data_set d;
    for ( std::size_t c{ 0 }; c < chunks; ++c ) {
        auto const runs{ cell_runs != mixed ? cell_runs : static_cast<std::size_t>( std::pow( 2000.0, static_cast<double>( rng() % 1024 ) / 1023.0 ) ) };
        // 2 * runs distinct points are the begins and the ends in turn; a gap of at least one value is kept between runs by
        // drawing from a range that is `runs` smaller and shifting the points of run i up by i.
        std::vector<std::uint32_t> points;
        std::vector<bool> taken( 65536 - runs );
        while ( points.size() < 2 * runs ) {
            auto const p{ static_cast<std::uint32_t>( rng() % ( 65536 - runs ) ) };
            if ( !taken[ p ] ) { taken[ p ] = true; points.push_back( p ); }
        }
        std::ranges::sort( points );
        std::vector<run16> list;
        for ( std::size_t i{ 0 }; i < runs; ++i ) {
            list.push_back( { static_cast<std::uint16_t>( points[ 2 * i ] + i ), static_cast<std::uint16_t>( points[ 2 * i + 1 ] + i ) } );
        }
        d.lists.push_back( std::move( list ) );
    }
    for ( std::size_t i{ 0 }; i < probe_count; ++i ) {
        d.probes.push_back( static_cast<std::uint32_t>( rng() % ( chunks << 16U ) ) );
    }
    if ( ascending ) { std::ranges::sort( d.probes ); }
    return d;
}

// Something the compiler must assume to have an effect: without it a loop that only reads is a pure function, and the calls of
// a repetition are made once.
[[ gnu::always_inline ]] inline void not_pure() { __asm__ volatile( "" : : : "memory" ); }

// The lookups are inlined into these loops in every arm; left to the compiler, one arm would get a call that another does not.
template <typename Lookup>
[[ gnu::noinline ]] std::uint64_t independent( std::vector<std::uint32_t> const & probes, Lookup const & lookup ) {
    not_pure();
    std::uint64_t hits{ 0 };
    for ( auto const probe : probes ) { hits += lookup( probe ) ? 1U : 0U; }
    return hits;
}

template <typename Lookup>
[[ gnu::noinline ]] std::uint64_t dependent( std::vector<std::uint32_t> const & probes, Lookup const & lookup ) {
    not_pure();
    std::uint64_t hits{ 0 };
    std::uint32_t const zero{ g_zero };
    std::uint32_t previous{ 0 };
    for ( auto const probe : probes ) {
        previous = lookup( probe ^ ( previous & zero ) ) ? 1U : 0U;
        detail::keep_in_register( previous );
        hits += previous;
    }
    return hits;
}

// The caller does something else for a covered value, as most callers do.
template <typename Lookup>
[[ gnu::noinline ]] std::uint64_t branching( std::vector<std::uint32_t> const & probes, Lookup const & lookup ) {
    not_pure();
    std::uint64_t hits{ 0 };
    for ( auto const probe : probes ) {
        if ( lookup( probe ) ) {
            not_pure();
            ++hits;
        }
    }
    return hits;
}

counters & hardware() { static counters c; return c; }

template <typename Loop>
void measure( char const * const arm, std::size_t const runs, std::size_t const chunks, bool const ascending, char const * const mode, Loop const & loop, std::uint64_t const expected ) {
    using clock = std::chrono::steady_clock;
    auto const once{ [ & ]( std::size_t const passes ) {
        auto const before{ hardware().read_all() };
        auto const t0{ clock::now() };
        for ( std::size_t p{ 0 }; p < passes; ++p ) {
            auto const hits{ loop() };
            g_sink += hits;
            if ( hits != expected ) { std::fprintf( stderr, "WRONG ANSWER %s runs=%zu: %llu, not %llu\n", arm, runs, static_cast<unsigned long long>( hits ), static_cast<unsigned long long>( expected ) ); std::exit( 1 ); }
        }
        auto const ns{ std::chrono::duration<double, std::nano>( clock::now() - t0 ).count() };
        auto const after{ hardware().read_all() };
        auto const lookups{ static_cast<double>( passes * probe_count ) };
        return std::array<double, 4>{ ns / lookups, ( after[ 0 ] - before[ 0 ] ) / lookups, ( after[ 1 ] - before[ 1 ] ) / lookups, ( after[ 2 ] - before[ 2 ] ) / lookups };
    } };
    auto const first{ once( 1 ) };
    auto const passes{ static_cast<std::size_t>( C.min_ms * 1e6 / ( first[ 0 ] * static_cast<double>( probe_count ) ) ) + 1 };
    std::array<std::vector<double>, 4> samples;
    for ( int r{ 0 }; r < C.reps; ++r ) {
        auto const s{ once( passes ) };
        for ( std::size_t i{ 0 }; i < 4; ++i ) { samples[ i ].push_back( s[ i ] ); }
    }
    for ( auto & s : samples ) { std::ranges::sort( s ); }
    auto const mid{ static_cast<std::size_t>( C.reps ) / 2 };
    std::printf( "%s\t%s\t%zu\t%s\t%s\t%.3f\t%.2f\t%.2f\t%.3f\n", arm, runs == mixed ? "mixed" : std::to_string( runs ).c_str(), chunks, ascending ? "ascending" : "random", mode,
        samples[ 0 ][ mid ], samples[ 1 ][ mid ], samples[ 2 ][ mid ], samples[ 3 ][ mid ] );
    std::fflush( stdout );
}

template <typename Lookup>
void measure_modes( char const * const arm, data_set const & d, std::size_t const runs, bool const ascending, Lookup const & lookup, std::uint64_t const expected ) {
    if ( !C.arm.empty() && std::strstr( arm, C.arm.c_str() ) == nullptr ) { return; }
    measure( arm, runs, d.lists.size(), ascending, "independent", [ & ] { return independent( d.probes, lookup ); }, expected );
    measure( arm, runs, d.lists.size(), ascending, "dependent", [ & ] { return dependent( d.probes, lookup ); }, expected );
    measure( arm, runs, d.lists.size(), ascending, "branching", [ & ] { return branching( d.probes, lookup ); }, expected );
}

template <typename Bitmap>
void bitmap_arms( std::string const & name, data_set const & d, std::size_t const runs, bool const ascending, std::uint64_t const expected ) {
    using key = typename Bitmap::key_type;
    Bitmap bitmap;
    for ( std::size_t c{ 0 }; c < d.lists.size(); ++c ) {
        for ( auto const & r : d.lists[ c ] ) { bitmap.add_closed_range( static_cast<key>( c << 16U | r.begin ), static_cast<key>( c << 16U | r.end ) ); }
    }
    bitmap.optimize();
    if ( bitmap.statistics().run_containers != d.lists.size() ) { std::fprintf( stderr, "%s runs=%zu: not every chunk is a run container\n", name.c_str(), runs ); std::exit( 1 ); }
    typename Bitmap::bulk_context context;
    measure_modes( name.c_str(), d, runs, ascending, [ & ] [[ gnu::always_inline ]] ( std::uint32_t const probe ) { return bitmap.contains( static_cast<key>( probe ) ); }, expected );
    measure_modes( ( name + "-random" ).c_str(), d, runs, ascending, [ & ] [[ gnu::always_inline ]] ( std::uint32_t const probe ) { return bitmap.contains( static_cast<key>( probe ), lookup_order::random ); }, expected );
    measure_modes( ( name + "-bulk" ).c_str(), d, runs, ascending, [ & ] [[ gnu::always_inline ]] ( std::uint32_t const probe ) { return bitmap.contains_bulk( context, static_cast<key>( probe ) ); }, expected );
    measure_modes( ( name + "-bulk-random" ).c_str(), d, runs, ascending, [ & ] [[ gnu::always_inline ]] ( std::uint32_t const probe ) { return bitmap.contains_bulk( context, static_cast<key>( probe ), lookup_order::random ); }, expected );
    std::vector<std::uint64_t> image( bitmap.frozen_size_bytes() / sizeof( std::uint64_t ) + 1 );
    bitmap.frozen_serialize( std::as_writable_bytes( std::span{ image } ) );
    auto const view{ Bitmap::frozen_view_from( std::as_bytes( std::span{ image } ) ) };
    measure_modes( ( name + "-frozen" ).c_str(), d, runs, ascending, [ & ] [[ gnu::always_inline ]] ( std::uint32_t const probe ) { return view.contains( static_cast<key>( probe ) ); }, expected );
}

void cell( std::size_t const runs, std::size_t const chunks, bool const ascending ) {
    auto const d{ make_data( runs, chunks, ascending ) };
    // the answer of a plain scan, which every arm is held to
    std::uint64_t expected{ 0 };
    for ( auto const probe : d.probes ) {
        auto const & list{ d.lists[ probe >> 16U ] };
        auto const low{ static_cast<std::uint16_t>( probe ) };
        expected += std::ranges::any_of( list, [ low ]( run16 const r ) { return r.begin <= low && low <= r.end; } ) ? 1U : 0U;
    }

    struct view { run16 const * runs; std::uint32_t count; };
    std::vector<view> views;
    for ( auto const & list : d.lists ) { views.push_back( { list.data(), static_cast<std::uint32_t>( list.size() ) } ); }

    auto const search{ [ & ]<lookup_order Order>( char const * const arm ) {
        measure_modes( arm, d, runs, ascending, [ & ] [[ gnu::always_inline ]] ( std::uint32_t const probe ) {
            auto const list{ views[ probe >> 16U ] };
            return detail::run_list_contains<Order>( list.runs, static_cast<std::int32_t>( list.count ), static_cast<std::uint16_t>( probe ) );
        }, expected );
    } };
    search.template operator()<lookup_order::ascending>( "search" );
    search.template operator()<lookup_order::random>( "search-random" );
#ifdef FRSR_ROARING_HAS_CROARING
    {
        std::vector<std::vector<::roaring::internal::rle16_t>> lists;
        std::vector<::roaring::internal::run_container_t> containers;
        for ( auto const & list : d.lists ) {
            auto & l{ lists.emplace_back() };
            for ( auto const & r : list ) { l.push_back( { r.begin, static_cast<std::uint16_t>( r.end - r.begin ) } ); }
        }
        for ( auto & l : lists ) {
            auto & container{ containers.emplace_back() };
            container.n_runs   = static_cast<std::int32_t>( l.size() );
            container.capacity = static_cast<std::int32_t>( l.size() );
            container.runs     = l.data();
        }
        measure_modes( "search-croaring", d, runs, ascending, [ & ] [[ gnu::always_inline ]] ( std::uint32_t const probe ) {
            return ::roaring::internal::run_container_contains( &containers[ probe >> 16U ], static_cast<std::uint16_t>( probe ) );
        }, expected );
        auto * const r{ roaring_bitmap_create() };
        for ( std::size_t c{ 0 }; c < d.lists.size(); ++c ) {
            for ( auto const & x : d.lists[ c ] ) { roaring_bitmap_add_range_closed( r, static_cast<std::uint32_t>( c << 16U | x.begin ), static_cast<std::uint32_t>( c << 16U | x.end ) ); }
        }
        roaring_bitmap_run_optimize( r );
        measure_modes( "bitmap-croaring", d, runs, ascending, [ & ] [[ gnu::always_inline ]] ( std::uint32_t const probe ) { return roaring_bitmap_contains( r, probe ); }, expected );
        roaring_bulk_context_t context{};
        measure_modes( "bitmap-croaring-bulk", d, runs, ascending, [ & ] [[ gnu::always_inline ]] ( std::uint32_t const probe ) { return roaring_bitmap_contains_bulk( r, &context, probe ); }, expected );
        roaring_bitmap_free( r );
    }
#endif
    bitmap_arms<bitmap<std::uint32_t>>( "bitmap-u32", d, runs, ascending, expected );
    bitmap_arms<bitmap<std::uint64_t>>( "bitmap-u64", d, runs, ascending, expected );
}

} // namespace

int main( int const argc, char ** const argv ) {
    for ( int i{ 1 }; i + 1 < argc; i += 2 ) {
        std::string const name{ argv[ i ] };
        auto const * const value{ argv[ i + 1 ] };
        if      ( name == "--runs"   ) { C.runs   = value; }
        else if ( name == "--chunks" ) { C.chunks = std::strtoull( value, nullptr, 10 ); }
        else if ( name == "--arm"    ) { C.arm    = value; }
        else if ( name == "--order"  ) { C.order  = value; }
        else if ( name == "--reps"   ) { C.reps   = std::atoi( value ); }
        else if ( name == "--min-ms" ) { C.min_ms = std::atof( value ); }
        else { std::fprintf( stderr, "unknown option %s\n", name.c_str() ); return 2; }
    }
    for ( std::size_t const runs : { 1UZ, 2UZ, 3UZ, 4UZ, 7UZ, 16UZ, 36UZ, 128UZ, 484UZ, 2000UZ, mixed } ) {
        if ( !C.runs.empty() && C.runs != ( runs == mixed ? "mixed" : std::to_string( runs ) ) ) { continue; }
        for ( std::size_t const chunks : { 1UZ, 64UZ } ) {
            if ( C.chunks != 0 && C.chunks != chunks ) { continue; }
            for ( bool const ascending : { false, true } ) {
                if ( !C.order.empty() && C.order != ( ascending ? "ascending" : "random" ) ) { continue; }
                cell( runs, chunks, ascending );
            }
        }
    }
    return g_sink == 0 ? 1 : 0;
}
