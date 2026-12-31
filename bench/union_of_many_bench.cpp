// A bitmap minus the union of many bitmaps, and a bitmap intersected with it: andnot_many_in_place and and_any_in_place
// against the two ways there are without them, by this library and by CRoaring:
//
//   one-by-one   the operands subtracted one after the other (there is no such form of the intersection)
//   union        the union of the operands made first, then one operation with it
//
// A difference one by one with operator-= turns runs into arrays and bitsets; where the receiver holds runs, one by one with
// subtract_keeping_runs, whose result has the form that the new call gives, is timed as well (last column).
//
// Every arm starts from a copy of the receiver, whose time is included, and is checked to give the same number of keys. The
// arms of a cell run interleaved, round after round, and the fastest round of each is reported, in nanoseconds per call.
// CRoaring runs with copy-on-write off and on; the faster of the two is reported. "vs ours" is the time of the new call
// over the faster of the two other ways of this library, "vs croaring" the same for CRoaring: below 1 the new call is faster.
//
// Build with -DFRSR_ROARING_NO_SBO=1 for equal terms with CRoaring, which has no small-buffer storage.
//
//   frsr_roaring_union_of_many_bench [--filter text] [--rounds n] [--min-time-ms ms] [--verify]

#include <frsr/roaring/bitmap.hpp>

#include <roaring/roaring.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fr = frsr::roaring;
using bitmap32 = fr::bitmap<std::uint32_t, fr::default_container_set<std::uint32_t>, fr::cow_atomic_refcount, fr::run_selection_lazy>;
using clock_type = std::chrono::steady_clock;
using keys = std::vector<std::uint32_t>;

struct shape {
    std::string       name;
    keys              receiver;
    std::vector<keys> operands;
    bool              runs{ false };   // run-encoded on both sides
};

// ---- the shapes ------------------------------------------------------------------------------------------------------

keys random_part( std::uint32_t const domain, double const share, std::mt19937_64 & rng ) {
    keys result;
    std::bernoulli_distribution held{ share };
    for ( std::uint32_t key{ 0 }; key < domain; ++key ) { if ( held( rng ) ) { result.push_back( key ); } }
    return result;
}

keys random_keys( std::uint32_t const domain, std::size_t const count, std::mt19937_64 & rng ) {
    keys result( count );
    for ( auto & key : result ) { key = static_cast<std::uint32_t>( rng() % domain ); }
    std::ranges::sort( result );
    result.erase( std::ranges::unique( result ).begin(), result.end() );
    return result;
}

// Each key of the domain belongs to one of domain / per groups; the operands are the keys of `count` of the groups.
shape groups( std::uint32_t const domain, std::uint32_t const per, std::size_t const count, std::size_t const receiver ) {
    std::mt19937_64 rng{ domain + per * 31U + count };
    shape result;
    result.name = "groups/domain=" + std::to_string( domain ) + "/per=" + std::to_string( per ) + "/operands=" + std::to_string( count ) + "/receiver=" + ( receiver == 0 ? "half" : std::to_string( receiver ) );
    result.receiver = receiver == 0 ? random_part( domain, 0.5, rng ) : random_keys( domain, receiver, rng );
    result.operands.resize( count );
    auto const group_count{ domain / per };
    for ( std::uint32_t key{ 0 }; key < domain; ++key ) {
        if ( auto const group{ rng() % group_count }; group < count ) { result.operands[ group ].push_back( key ); }
    }
    return result;
}

keys ranges( std::uint32_t const domain, std::uint32_t const first, std::uint32_t const length, std::uint32_t const stride ) {
    keys result;
    for ( std::uint64_t begin{ first }; begin + length <= domain; begin += stride ) {
        for ( std::uint32_t i{ 0 }; i < length; ++i ) { result.push_back( static_cast<std::uint32_t>( begin + i ) ); }
    }
    return result;
}

std::vector<shape> make_shapes() {
    std::vector<shape> all;
    all.push_back( groups(    40'000,      1,      2,  0 ) );
    all.push_back( groups(    40'000,      1,    100, 50 ) );
    all.push_back( groups(    40'000,      1,  1'000, 57 ) );
    all.push_back( groups(    40'000,      1, 20'000, 52 ) );
    all.push_back( groups( 2'000'000,    100,    100,  0 ) );
    all.push_back( groups( 2'000'000, 20'000,     50, 54 ) );
    // between them, and at two operands
    all.push_back( groups(    40'000,      1,      2, 50 ) );
    all.push_back( groups(    40'000,    100,      2, 50 ) );
    all.push_back( groups(    40'000,  2'000,      2, 50 ) );
    all.push_back( groups(    40'000,  2'000,      8,  0 ) );
    all.push_back( groups(    40'000,    100,     50, 2'000 ) );
    all.push_back( groups(    40'000,    100,      4, 2'000 ) );
    all.push_back( groups( 2'000'000,    100,      2,  0 ) );
    all.push_back( groups( 2'000'000,    100,  1'000, 20'000 ) );
    all.push_back( groups( 2'000'000, 20'000,      2,  0 ) );
    all.push_back( groups( 2'000'000, 20'000,      2, 54 ) );
    all.push_back( groups( 2'000'000, 20'000,     50,  0 ) );
    all.push_back( groups( 2'000'000,      1, 20'000, 50'000 ) );

    std::mt19937_64 rng{ 7 };
    for ( auto const count : { 2U, 100U } ) {
        for ( auto const receiver : { 50U, 20'000U } ) {
            shape emptied;
            emptied.name = "emptied-by-first/operands=" + std::to_string( count ) + "/receiver=" + std::to_string( receiver );
            emptied.receiver = random_keys( 65'536, receiver, rng );
            for ( std::size_t i{ 0 }; i < count; ++i ) { emptied.operands.push_back( random_keys( 65'536, receiver, rng ) ); }
            emptied.operands.front() = emptied.receiver;
            all.push_back( emptied );
            emptied.name.replace( 0, emptied.name.find( '/' ), "emptied-by-larger-first" );
            auto & first{ emptied.operands.front() };
            first.insert( first.end(), emptied.operands.back().begin(), emptied.operands.back().end() );
            std::ranges::sort( first );
            first.erase( std::ranges::unique( first ).begin(), first.end() );
            all.push_back( std::move( emptied ) );
        }
    }
    constexpr std::uint32_t million{ 1'048'576 };
    for ( auto const count : { 2U, 8U, 64U } ) {
        auto const tag{ "/operands=" + std::to_string( count ) };
        shape dense{ "dense/share=20%" + tag, random_part( million, 0.5, rng ), {} };
        shape few  { "runs/receiver=few/operands-of=few-runs"  + tag, ranges( million, 0, 30'000, 40'000 ), {}, true };
        shape many { "runs/receiver=many/operands-of=many-runs" + tag, ranges( million, 0, 100, 200 ), {}, true };
        shape holes{ "runs/receiver=few/operands-of=values"    + tag, ranges( million, 0, 30'000, 40'000 ), {}, true };
        shape bits { "runs/receiver=many/operands-of=bitsets"  + tag, ranges( million, 0, 100, 200 ), {}, true };
        shape lists{ "runs/receiver=values/operands-of=few-runs" + tag, random_keys( million, 16'000, rng ), {}, true };
        for ( std::uint32_t i{ 0 }; i < count; ++i ) {
            dense.operands.push_back( random_part( million, 0.2, rng ) );
            few  .operands.push_back( ranges( million, i * 911, 5'000, 50'000 ) );
            many .operands.push_back( ranges( million, i * 37, 60, 400 ) );
            holes.operands.push_back( random_keys( million, 300, rng ) );
            bits .operands.push_back( random_part( million, 0.2, rng ) );
            lists.operands.push_back( ranges( million, i * 911, 5'000, 50'000 ) );
        }
        for ( auto * const each : { &dense, &few, &many, &holes, &bits, &lists } ) { all.push_back( std::move( *each ) ); }
    }
    return all;
}

// ---- the operands of a cell ------------------------------------------------------------------------------------------

struct state {
    bitmap32                              receiver;
    std::vector<bitmap32>                 operands;
    std::vector<bitmap32 const *>         pointers;
    roaring_bitmap_t *                    croaring_receiver[ 2 ];   // copy-on-write off, on
    std::vector<roaring_bitmap_t const *> croaring_operands[ 2 ];

    explicit state( shape const & from ) {
        operands.resize( from.operands.size() );
        fill( receiver, from.receiver, from.runs );
        for ( std::size_t i{ 0 }; i < operands.size(); ++i ) {
            fill( operands[ i ], from.operands[ i ], from.runs );
            pointers.push_back( &operands[ i ] );
        }
        for ( auto const cow : { false, true } ) {
            croaring_receiver[ cow ] = make( from.receiver, from.runs, cow );
            for ( auto const & values : from.operands ) { croaring_operands[ cow ].push_back( make( values, from.runs, cow ) ); }
        }
    }
    state( state const & ) = delete;
    ~state() {
        for ( auto const cow : { false, true } ) {
            roaring_bitmap_free( croaring_receiver[ cow ] );
            for ( auto const * const each : croaring_operands[ cow ] ) { roaring_bitmap_free( each ); }
        }
    }

    static void fill( bitmap32 & bitmap, keys const & values, bool const runs ) {
        bitmap.add_many( values );
        if ( runs ) { bitmap.optimize(); }
        std::ignore = bitmap.shrink_to_fit();
    }
    static roaring_bitmap_t * make( keys const & values, bool const runs, bool const cow ) {
        auto * const bitmap{ roaring_bitmap_of_ptr( values.size(), values.data() ) };
        if ( runs ) { roaring_bitmap_run_optimize( bitmap ); }
        roaring_bitmap_shrink_to_fit( bitmap );
        roaring_bitmap_set_copy_on_write( bitmap, cow );
        return bitmap;
    }
};

std::uint64_t take_count( roaring_bitmap_t * const bitmap ) {
    auto const count{ roaring_bitmap_get_cardinality( bitmap ) };
    roaring_bitmap_free( bitmap );
    return count;
}

// ---- the arms --------------------------------------------------------------------------------------------------------

struct arm {
    std::function<std::uint64_t()> run;
    double                         best{ 1e300 };
    std::int64_t                   repetitions{ 1 };
};

enum : std::size_t { arm_new, arm_one_by_one, arm_union, arm_keeping_runs, arm_croaring_one_by_one, arm_croaring_union = arm_croaring_one_by_one + 2, arm_count = arm_croaring_union + 2 };

std::vector<arm> arms_of( state const & s, bool const subtract ) {
    std::vector<arm> arms( arm_count );
    if ( subtract ) {
        arms[ arm_new ].run = [ &s ] { auto x{ s.receiver }; x.andnot_many_in_place( s.pointers ); return std::uint64_t{ x.size() }; };
        arms[ arm_one_by_one ].run = [ &s ] { auto x{ s.receiver }; for ( auto const * const each : s.pointers ) { x -= *each; } return std::uint64_t{ x.size() }; };
        arms[ arm_union ].run = [ &s ] { auto x{ s.receiver }; bitmap32 all; all.or_many_in_place( s.pointers ); x -= all; return std::uint64_t{ x.size() }; };
        if ( s.receiver.statistics().run_containers != 0 ) {
            arms[ arm_keeping_runs ].run = [ &s ] { auto x{ s.receiver }; for ( auto const * const each : s.pointers ) { x.subtract_keeping_runs( *each ); } return std::uint64_t{ x.size() }; };
        }
    } else {
        arms[ arm_new ].run = [ &s ] { auto x{ s.receiver }; x.and_any_in_place( s.pointers ); return std::uint64_t{ x.size() }; };
        arms[ arm_union ].run = [ &s ] { auto x{ s.receiver }; bitmap32 all; all.or_many_in_place( s.pointers ); x &= all; return std::uint64_t{ x.size() }; };
    }
    for ( auto const cow : { false, true } ) {
        if ( subtract ) {
            arms[ arm_croaring_one_by_one + cow ].run = [ &s, cow ] {
                auto * const x{ roaring_bitmap_copy( s.croaring_receiver[ cow ] ) };
                for ( auto const * const each : s.croaring_operands[ cow ] ) { roaring_bitmap_andnot_inplace( x, each ); }
                return take_count( x );
            };
        }
        arms[ arm_croaring_union + cow ].run = [ &s, cow, subtract ]() mutable {
            auto * const x{ roaring_bitmap_copy( s.croaring_receiver[ cow ] ) };
            auto & operands{ s.croaring_operands[ cow ] };
            auto * const all{ roaring_bitmap_or_many( operands.size(), const_cast<roaring_bitmap_t const **>( operands.data() ) ) };
            if ( subtract ) { roaring_bitmap_andnot_inplace( x, all ); } else { roaring_bitmap_and_inplace( x, all ); }
            roaring_bitmap_free( all );
            return take_count( x );
        };
    }
    return arms;
}

std::uint64_t g_sink{ 0 };

double time_of( arm const & each ) {
    auto const begin{ clock_type::now() };
    for ( std::int64_t i{ 0 }; i < each.repetitions; ++i ) { g_sink += each.run(); }
    return std::chrono::duration<double, std::nano>( clock_type::now() - begin ).count() / static_cast<double>( each.repetitions );
}

struct options {
    std::string filter;
    int         rounds{ 7 };
    double      min_time_ms{ 4.0 };
    bool        verify{ false };
};

void run_cell( std::string const & name, state const & s, bool const subtract, options const & opts ) {
    auto arms{ arms_of( s, subtract ) };
    auto const expected{ arms[ arm_croaring_union ].run() };
    for ( auto const & each : arms ) {
        if ( each.run && each.run() != expected ) {
            std::printf( "%s: the ways differ\n", name.c_str() );
            std::exit( 1 );
        }
    }
    if ( opts.verify ) { return; }
    for ( auto & each : arms ) {
        if ( each.run ) { each.repetitions = std::max<std::int64_t>( 1, static_cast<std::int64_t>( opts.min_time_ms * 1e6 / std::max( 1.0, std::min( time_of( each ), time_of( each ) ) ) ) ); }
    }
    for ( int round{ 0 }; round < opts.rounds; ++round ) {
        for ( auto & each : arms ) { if ( each.run ) { each.best = std::min( each.best, time_of( each ) ); } }
    }
    auto const ns{ []( double const value ) { return value == 1e300 ? std::string{ "-" } : std::to_string( static_cast<long long>( value + 0.5 ) ); } };
    auto const croaring_one_by_one{ std::min( arms[ arm_croaring_one_by_one ].best, arms[ arm_croaring_one_by_one + 1 ].best ) };
    auto const croaring_union     { std::min( arms[ arm_croaring_union      ].best, arms[ arm_croaring_union      + 1 ].best ) };
    std::printf( "%-86s\t%s\t%s\t%s\t%s\t%s\t%.3f\t%.3f\t%s\n", name.c_str(), ns( arms[ arm_new ].best ).c_str(),
        ns( arms[ arm_one_by_one ].best ).c_str(), ns( arms[ arm_union ].best ).c_str(), ns( croaring_one_by_one ).c_str(), ns( croaring_union ).c_str(),
        arms[ arm_new ].best / std::min( arms[ arm_one_by_one ].best, arms[ arm_union ].best ),
        arms[ arm_new ].best / std::min( croaring_one_by_one, croaring_union ), ns( arms[ arm_keeping_runs ].best ).c_str() );
    std::fflush( stdout );
}

} // namespace

int main( int const argc, char const * const * const argv ) {
    options opts;
    for ( int i{ 1 }; i < argc; ++i ) {
        std::string const option{ argv[ i ] };
        if ( option == "--verify" ) { opts.verify = true; continue; }
        if ( i + 1 == argc ) { std::printf( "%s needs a value\n", option.c_str() ); return 2; }
        std::string const value{ argv[ ++i ] };
        if      ( option == "--filter"      ) { opts.filter      = value; }
        else if ( option == "--rounds"      ) { opts.rounds      = std::atoi( value.c_str() ); }
        else if ( option == "--min-time-ms" ) { opts.min_time_ms = std::atof( value.c_str() ); }
        else { std::printf( "unknown option %s\n", option.c_str() ); return 2; }
    }
    std::printf( "%-86s\tnew\tone-by-one\tunion\tcroaring one-by-one\tcroaring union\tvs ours\tvs croaring\tone-by-one keeping runs\n", "ns per call" );
    for ( auto const & each : make_shapes() ) {
        std::string const names[]{ "andnot/" + each.name, "and/" + each.name };
        if ( std::ranges::none_of( names, [ & ]( auto const & name ) { return name.contains( opts.filter ); } ) ) { continue; }
        state const s{ each };
        for ( auto const subtract : { true, false } ) {
            if ( auto const & name{ names[ !subtract ] }; name.contains( opts.filter ) ) { run_cell( name, s, subtract, opts ); }
        }
    }
    return g_sink == 1 ? 3 : 0;
}
