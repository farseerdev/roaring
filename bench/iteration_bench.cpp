// Reading a whole bitmap in order: one callback per value, a value iterator, whole blocks, and ranges.
//
// Values, with three callback bodies (`sum`: adds the values and never stops, which the compiler can turn into vector
// code; `until`: adds the values and stops at one that is never there; `mix`: a chain of multiplications, which no
// compiler vectorizes, that stops at zero):
//   for_each_*       bitmap::for_each, which cannot stop (the `until` body then only records that it would have)
//   iterate_*        bitmap::iterate
//   iterator_*       a range-for over the bitmap, left by a break
//   ref_iterate_*    CRoaring's roaring_iterate
//   ref_iterator_*   CRoaring's roaring_uint32_iterator_t
// Blocks, with a consumer that looks at the ends of a block only (`ends`: the cost of producing it) or adds its values:
//   to_array_*       bitmap::to_array_into() into a buffer that holds the whole bitmap, allocated once
//   and_many_*       bitmap::and_many_for_each_block() with the bitmap as the only operand
//   ref_read_*       CRoaring's roaring_uint32_iterator_read, 256 values a call
// Ranges, listed into a vector whose memory is kept (`list`) or counted (`count`):
//   ranges_*         bitmap::for_each_range
//   joined_*         for_each with a callback that extends the last range or opens a new one
//   ref_ranges_*     CRoaring's roaring_uint32_iterator_read_ranges, 256 ranges a call
//
// The arms of a shape run one after the other, round after round, and the fastest round of each is reported in
// nanoseconds per traversal. Every arm's answer is compared with the first one's of its group before it is timed.
//
//   frsr_roaring_iteration_bench [--filter text] [--shape text] [--rounds n] [--ms n]
//   frsr_roaring_iteration_bench --calls n --arm name --shape name     runs one arm n times and times nothing (for counters)

#include <frsr/roaring/bitmap.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#if FRSR_ROARING_HAS_CROARING
#   include <roaring/roaring.h>
#   include <roaring/roaring64.h>
#endif

// g++ zeroes automatic arrays in C++26 unless they are marked; what is measured here is the reading.
#if __has_attribute( uninitialized )
#   define UNINITIALIZED __attribute__(( uninitialized ))
#else
#   define UNINITIALIZED
#endif

namespace {

using namespace frsr::roaring;

template <typename Key>
using shared_bitmap_of = bitmap<Key, default_container_set<Key>, detail::cow_atomic_refcount, detail::run_selection_lazy>;

template <typename Key>
struct range_of { Key first; Key last; };

template <typename Key>
struct state {
    shared_bitmap_of<Key> bm;
    std::vector<Key>      buffer;
    std::vector<range_of<Key>> mutable ranges;
#if FRSR_ROARING_HAS_CROARING
    roaring_bitmap_t   * ref{};
    roaring64_bitmap_t * ref64{};
#endif
    std::vector<Key> mutable out;

    explicit state( std::vector<Key> const & values ) {
        bm.add_sorted_many( values );
        bm.optimize();
        out.resize( values.size() );
        ranges.reserve( values.size() );
#if FRSR_ROARING_HAS_CROARING
        if constexpr ( sizeof( Key ) == 4 ) {
            ref = roaring_bitmap_of_ptr( values.size(), values.data() );
            roaring_bitmap_run_optimize( ref );
        } else {
            ref64 = roaring64_bitmap_of_ptr( values.size(), values.data() );
            roaring64_bitmap_run_optimize( ref64 );
        }
#endif
    }
    state( state const & ) = delete;
    ~state() {
#if FRSR_ROARING_HAS_CROARING
        if ( ref   ) { roaring_bitmap_free( ref ); }
        if ( ref64 ) { roaring64_bitmap_free( ref64 ); }
#endif
    }
};

// The callback bodies: add() takes the value and says whether to go on.
struct sum_body {
    std::uint64_t total{};
    [[ gnu::always_inline ]] bool add( std::uint64_t const value ) noexcept { total += value; return true; }
};
struct until_body {
    std::uint64_t total{};
    [[ gnu::always_inline ]] bool add( std::uint64_t const value ) noexcept { total += value; return value != 0xFFFF'FFFFU; }
};
struct mix_body {
    std::uint64_t total{ 1 };
    [[ gnu::always_inline ]] bool add( std::uint64_t const value ) noexcept { total = ( total ^ value ) * 0x9E37'79B9'7F4A'7C15U; return total != 0; }
};

template <typename Key, typename Body>
[[ gnu::noinline ]] std::uint64_t run_for_each( state<Key> const & s ) {
    Body body;
    bool wanted_more{ true };
    s.bm.for_each( [ & ]( Key const value ) { wanted_more &= body.add( value ); } );
    return body.total + !wanted_more;
}
template <typename Key, typename Body>
[[ gnu::noinline ]] std::uint64_t run_iterate( state<Key> const & s ) {
    Body body;
    auto const wanted_more{ s.bm.iterate( [ & ]( Key const value ) { return body.add( value ); } ) };
    return body.total + !wanted_more;
}
template <typename Key, typename Body>
[[ gnu::noinline ]] std::uint64_t run_iterator( state<Key> const & s ) {
    Body body;
    bool wanted_more{ true };
    for ( auto const value : s.bm ) {
        if ( !body.add( value ) ) {
            wanted_more = false;
            break;
        }
    }
    return body.total + !wanted_more;
}

struct ends_of_block {
    std::uint64_t total{};
    template <typename Key>
    [[ gnu::always_inline ]] void add( std::span<Key const> const block ) noexcept { total += block.size(); __asm__ volatile( "" : : "r"( block.data() ) : "memory" ); }
};
struct sum_of_block {
    std::uint64_t total{};
    template <typename Key>
    [[ gnu::always_inline ]] void add( std::span<Key const> const block ) noexcept { for ( auto const value : block ) { total += value; } }
};

template <typename Key, typename Body>
[[ gnu::noinline ]] std::uint64_t run_to_array( state<Key> const & s ) {
    Body body;
    auto const count{ s.bm.to_array_into( s.out ) };
    body.add( std::span<Key const>{ s.out.data(), count } );
    return body.total;
}
template <typename Key, typename Body>
[[ gnu::noinline ]] std::uint64_t run_and_many( state<Key> const & s ) {
    Body body;
    shared_bitmap_of<Key> const * const operands[]{ &s.bm };
    shared_bitmap_of<Key>::and_many_for_each_block( operands, [ & ]( std::span<Key const> const block ) { body.add( block ); } );
    return body.total;
}

template <typename Key>
[[ gnu::always_inline ]] inline void append_range( std::vector<range_of<Key>> & ranges, Key const first, Key const last ) {
    ranges.push_back( { first, last } );
}
template <typename Key, bool List>
[[ gnu::noinline ]] std::uint64_t run_ranges( state<Key> const & s ) {
    std::uint64_t total{};
    if constexpr ( requires { s.bm.for_each_range( []( Key, Key ) {} ); } ) {
        s.ranges.clear();
        s.bm.for_each_range( [ & ]( Key const first, Key const last ) {
            if constexpr ( List ) { append_range( s.ranges, first, last ); } else { total += last - first + 3U; }
        } );
        if constexpr ( List ) { total = s.ranges.size(); }
    }
    return total;
}
template <typename Key, bool List>
[[ gnu::noinline ]] std::uint64_t run_joined( state<Key> const & s ) {
    std::uint64_t total{};
    if constexpr ( List ) {
        s.ranges.clear();
        s.bm.for_each( [ & ]( Key const value ) {
            if ( !s.ranges.empty() && s.ranges.back().last + 1U == value ) { s.ranges.back().last = value; } else { append_range( s.ranges, value, value ); }
        } );
        total = s.ranges.size();
    } else {
        Key last{};
        bool any{ false };
        s.bm.for_each( [ & ]( Key const value ) {
            total += ( any && last + 1U == value ) ? 1U : 3U;
            last = value;
            any = true;
        } );
    }
    return total;
}

#if FRSR_ROARING_HAS_CROARING
template <typename Key, typename Body>
[[ gnu::noinline ]] std::uint64_t run_ref_iterate( state<Key> const & s ) {
    Body body;
    bool wanted_more;
    if constexpr ( sizeof( Key ) == 4 ) {
        wanted_more = roaring_iterate( s.ref, []( std::uint32_t const value, void * const context ) { return static_cast<Body *>( context )->add( value ); }, &body );
    } else {
        wanted_more = roaring64_bitmap_iterate( s.ref64, []( std::uint64_t const value, void * const context ) { return static_cast<Body *>( context )->add( value ); }, &body );
    }
    return body.total + !wanted_more;
}
template <typename Key, typename Body>
[[ gnu::noinline ]] std::uint64_t run_ref_iterator( state<Key> const & s ) {
    Body body;
    bool wanted_more{ true };
    if constexpr ( sizeof( Key ) == 4 ) {
        roaring_uint32_iterator_t it;
        roaring_iterator_init( s.ref, &it );
        while ( it.has_value && ( wanted_more = body.add( it.current_value ) ) ) {
            roaring_uint32_iterator_advance( &it );
        }
    } else {
        auto * const it{ roaring64_iterator_create( s.ref64 ) };
        while ( roaring64_iterator_has_value( it ) && ( wanted_more = body.add( roaring64_iterator_value( it ) ) ) ) {
            roaring64_iterator_advance( it );
        }
        roaring64_iterator_free( it );
    }
    return body.total + !wanted_more;
}
template <typename Key, typename Body>
[[ gnu::noinline ]] std::uint64_t run_ref_read( state<Key> const & s ) {
    Body body;
    UNINITIALIZED Key block[ 256 ];
    if constexpr ( sizeof( Key ) == 4 ) {
        roaring_uint32_iterator_t it;
        roaring_iterator_init( s.ref, &it );
        std::size_t count;
        do {
            count = roaring_uint32_iterator_read( &it, block, 256 );
            body.add( std::span<Key const>{ block, count } );
        } while ( count == 256 );
    } else {
        auto * const it{ roaring64_iterator_create( s.ref64 ) };
        std::size_t count;
        do {
            count = static_cast<std::size_t>( roaring64_iterator_read( it, block, 256 ) );
            body.add( std::span<Key const>{ block, count } );
        } while ( count == 256 );
        roaring64_iterator_free( it );
    }
    return body.total;
}
template <typename Key, bool List>
[[ gnu::noinline ]] std::uint64_t run_ref_ranges( state<Key> const & s ) {
    std::uint64_t total{};
    s.ranges.clear();
    auto const consume{ [ & ]( auto const & block, std::size_t const count ) {
        for ( std::size_t i{ 0 }; i < count; ++i ) {
            if constexpr ( List ) { append_range<Key>( s.ranges, block[ i ].min, block[ i ].max ); } else { total += block[ i ].max - block[ i ].min + 3U; }
        }
    } };
    if constexpr ( sizeof( Key ) == 4 ) {
        UNINITIALIZED roaring_uint32_range_closed_t block[ 256 ];
        roaring_uint32_iterator_t it;
        roaring_iterator_init( s.ref, &it );
        while ( auto const count{ roaring_uint32_iterator_read_ranges( &it, block, 256 ) } ) {
            consume( block, count );
        }
    } else {
        UNINITIALIZED roaring64_range_closed_t block[ 256 ];
        auto * const it{ roaring64_iterator_create( s.ref64 ) };
        while ( auto const count{ roaring64_iterator_read_ranges( it, block, 256 ) } ) {
            consume( block, count );
        }
        roaring64_iterator_free( it );
    }
    if constexpr ( List ) { total = s.ranges.size(); }
    return total;
}
#endif

template <typename Key>
struct arm {
    std::string_view name;
    std::string_view group;   // the arms of a group give the same answer
    std::uint64_t ( * run )( state<Key> const & );
    double           best_ns{ 1e300 };
    std::size_t      calls{ 1 };
};

template <typename Key>
std::vector<arm<Key>> arms_of() {
    std::vector<arm<Key>> arms{
        { "for_each_sum",   "sum",   run_for_each<Key, sum_body>   },
        { "for_each_until", "until", run_for_each<Key, until_body> },
        { "for_each_mix",   "mix",   run_for_each<Key, mix_body>   },
        { "iterate_sum",    "sum",   run_iterate <Key, sum_body>   },
        { "iterate_until",  "until", run_iterate <Key, until_body> },
        { "iterate_mix",    "mix",   run_iterate <Key, mix_body>   },
        { "iterator_sum",   "sum",   run_iterator<Key, sum_body>   },
        { "iterator_until", "until", run_iterator<Key, until_body> },
        { "iterator_mix",   "mix",   run_iterator<Key, mix_body>   },
        { "to_array_ends",  "ends",  run_to_array<Key, ends_of_block> },
        { "to_array_sum",   "sum",   run_to_array<Key, sum_of_block>  },
        { "and_many_ends",  "ends",  run_and_many<Key, ends_of_block> },
        { "and_many_sum",   "sum",   run_and_many<Key, sum_of_block>  },
        { "joined_list",    "list",  run_joined<Key, true >  },
        { "joined_count",   "count", run_joined<Key, false>  },
    };
    if constexpr ( requires( shared_bitmap_of<Key> const & bm ) { bm.for_each_range( []( Key, Key ) {} ); } ) {
        arms.push_back( { "ranges_list",  "list",  run_ranges<Key, true > } );
        arms.push_back( { "ranges_count", "count", run_ranges<Key, false> } );
    }
#if FRSR_ROARING_HAS_CROARING
    arms.push_back( { "ref_iterate_sum",    "sum",   run_ref_iterate <Key, sum_body>   } );
    arms.push_back( { "ref_iterate_until",  "until", run_ref_iterate <Key, until_body> } );
    arms.push_back( { "ref_iterate_mix",    "mix",   run_ref_iterate <Key, mix_body>   } );
    arms.push_back( { "ref_iterator_sum",   "sum",   run_ref_iterator<Key, sum_body>   } );
    arms.push_back( { "ref_iterator_until", "until", run_ref_iterator<Key, until_body> } );
    arms.push_back( { "ref_iterator_mix",   "mix",   run_ref_iterator<Key, mix_body>   } );
    arms.push_back( { "ref_read_ends",      "ends",  run_ref_read<Key, ends_of_block> } );
    arms.push_back( { "ref_read_sum",       "sum",   run_ref_read<Key, sum_of_block>  } );
    arms.push_back( { "ref_ranges_list",    "list",  run_ref_ranges<Key, true > } );
    arms.push_back( { "ref_ranges_count",   "count", run_ref_ranges<Key, false> } );
#endif
    return arms;
}

// ---- shapes ----------------------------------------------------------------------------------------------------------

struct shape {
    char const *  name;
    std::uint32_t count;       // values in all
    std::uint32_t per_chunk;   // values a chunk of 65536
    std::uint32_t run;         // consecutive values a time; 0: the values are drawn at random
};
constexpr shape shapes[]{
    { "ten"          ,        10,    10,    1 },   // one array of ten values
    { "ten_chunks"   ,        10,     1,    1 },   // ten arrays of one value
    { "thousand"     ,     1'000, 1'000,    1 },   // one array
    { "one_run"      ,    30'000, 30'000, 30'000 },
    { "one_bitset"   ,    30'000, 30'000,   0 },
    { "arrays"       , 1'000'000,  4'000,   1 },
    { "random_arrays", 1'000'000,  2'000,   0 },
    { "runs_1000"    , 1'000'000, 60'000, 1'000 },
    { "runs_32"      , 1'000'000, 30'000,  32 },
    { "bitsets_half" , 1'000'000, 32'768,   0 },   // half of the bits, at random: ranges of two values on average
    { "bitsets_thin" , 1'000'000,  6'000,   0 },   // six values a word
    { "bitsets_runs8", 1'000'000, 30'000,   8 },   // too many ranges for a run container
    { "bitsets_runs3", 1'000'000, 40'000,   3 },
};

template <typename Key>
std::vector<Key> values_of( shape const & s ) {
    std::vector<Key> values;
    values.reserve( s.count );
    std::mt19937_64 rng{ 12'345 };
    for ( std::uint64_t chunk{ 0 }; values.size() < s.count; ++chunk ) {
        auto const count{ std::min<std::size_t>( s.per_chunk, s.count - values.size() ) };
        auto const base{ static_cast<Key>( chunk << 16U ) };
        if ( s.run == 0 ) {
            std::vector<bool> chosen( 65'536 );
            for ( std::size_t i{ 0 }; i < count; ) {
                auto const low{ rng() & 0xFFFFU };
                if ( !chosen[ low ] ) { chosen[ low ] = true; ++i; }
            }
            for ( std::uint32_t low{ 0 }; low < 65'536; ++low ) {
                if ( chosen[ low ] ) { values.push_back( base + low ); }
            }
        } else {
            auto const stride{ std::max<std::size_t>( s.run + ( s.run < 65'536 ), 65'536U * std::size_t{ s.run } / s.per_chunk ) };
            for ( std::size_t i{ 0 }; i < count; ++i ) {
                values.push_back( base + static_cast<Key>( ( i / s.run ) * stride + i % s.run ) );
            }
        }
    }
    return values;
}

struct options {
    std::string filter, shape, arm;
    int rounds{ 9 };
    double ms{ 5 };
    std::size_t calls{ 0 };
};

template <typename Key>
int run_shapes( options const & opts ) {
    for ( auto const & which : shapes ) {
        auto const name{ std::string{ which.name } + ( sizeof( Key ) == 8 ? "/64" : "/32" ) };
        if ( opts.calls != 0 ? name != opts.shape : name.find( opts.shape ) == std::string::npos ) {
            continue;
        }
        state<Key> const s{ values_of<Key>( which ) };
        auto arms{ arms_of<Key>() };
        if ( opts.calls != 0 ) {
            for ( auto const & a : arms ) {
                if ( a.name == opts.arm ) {
                    std::uint64_t sink{};
                    for ( std::size_t i{ 0 }; i < opts.calls; ++i ) { sink += a.run( s ); }
                    std::printf( "%s\t%s\t%llu\n", name.c_str(), opts.arm.c_str(), static_cast<unsigned long long>( sink ) );
                    return 0;
                }
            }
            continue;
        }
        for ( auto const & a : arms ) {
            auto const first{ std::ranges::find( arms, a.group, &arm<Key>::group ) };
            if ( a.run( s ) != first->run( s ) ) {
                std::fprintf( stderr, "arm %.*s disagrees on %s\n", static_cast<int>( a.name.size() ), a.name.data(), name.c_str() );
                return 1;
            }
        }
        std::erase_if( arms, [ & ]( auto const & a ) { return a.name.find( opts.filter ) == std::string_view::npos; } );
        std::uint64_t sink{};
        auto const timed{ [ & ]( arm<Key> const & a ) {
            auto const begin{ std::chrono::steady_clock::now() };
            for ( std::size_t i{ 0 }; i < a.calls; ++i ) { sink += a.run( s ); }
            return std::chrono::duration<double, std::nano>( std::chrono::steady_clock::now() - begin ).count();
        } };
        for ( auto & a : arms ) {
            double ns{ timed( a ) };
            while ( ns < 2e5 && a.calls < ( std::size_t{ 1 } << 24U ) ) { a.calls *= 2; ns = timed( a ); }
            a.calls = std::max<std::size_t>( 1, static_cast<std::size_t>( static_cast<double>( a.calls ) * opts.ms * 1e6 / ns ) );
        }
        for ( int round{ 0 }; round < opts.rounds; ++round ) {
            for ( auto & a : arms ) { a.best_ns = std::min( a.best_ns, timed( a ) / static_cast<double>( a.calls ) ); }
        }
        for ( auto const & a : arms ) {
            std::printf( "%s\t%.*s\t%.3f\t%.4f\n", name.c_str(), static_cast<int>( a.name.size() ), a.name.data(), a.best_ns, a.best_ns / static_cast<double>( s.bm.size() ) );
        }
        std::fflush( stdout );
        if ( sink == 1 ) { std::puts( "" ); }
    }
    return 0;
}

} // namespace

int main( int const argc, char ** const argv ) {
    options opts;
    for ( int i{ 1 }; i + 1 < argc; i += 2 ) {
        std::string_view const option{ argv[ i ] };
        char const * const value{ argv[ i + 1 ] };
        if      ( option == "--filter" ) { opts.filter = value; }
        else if ( option == "--shape"  ) { opts.shape  = value; }
        else if ( option == "--arm"    ) { opts.arm    = value; }
        else if ( option == "--rounds" ) { opts.rounds = std::atoi( value ); }
        else if ( option == "--ms"     ) { opts.ms     = std::atof( value ); }
        else if ( option == "--calls"  ) { opts.calls  = std::strtoull( value, nullptr, 10 ); }
        else { std::fprintf( stderr, "unknown option %s\n", argv[ i ] ); return 2; }
    }
    if ( auto const result{ run_shapes<std::uint32_t>( opts ) } ) { return result; }
    return run_shapes<std::uint64_t>( opts );
}
