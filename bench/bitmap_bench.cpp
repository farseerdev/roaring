#include "bitmap_definitions.hpp"
#include <frsr/roaring/ranked_view.hpp>
#include <frsr/roaring/shared_bitmap.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <linux/perf_event.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <libproc.h>
#include <unistd.h>
#endif

#if FRSR_ROARING_HAS_CROARING
#include <roaring/roaring.h>
#include <roaring/roaring64.h>
#include <roaring/containers/containers.h>
#include <roaring/roaring_array.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;
using TestBitmap32 = frsr::roaring::bitmap<std::uint32_t>;
using TestBitmap64 = frsr::roaring::bitmap<std::uint64_t>;

// ========================================================================
// Arms: every policy combination the library offers, benchmarked through ONE
// templated body. A downstream wrapper does not use the defaults — it ships
// cow_atomic_refcount + run_selection_lazy — and the CRoaring side of a fair
// comparison runs with copy_on_write enabled, as that wrapper did. Bands that
// only ever measured bitmap<uint32_t> against a bare roaring_bitmap_create()
// compared two configurations nobody ships.
// ========================================================================
namespace arms {

template <class CowPolicy> struct cow_tag;
template <> struct cow_tag<frsr::roaring::cow_value_semantics>        { static constexpr char const * value = "";      };
template <> struct cow_tag<frsr::roaring::cow_atomic_refcount>        { static constexpr char const * value = "-rc";   };
template <> struct cow_tag<frsr::roaring::cow_unsynchronized_refcount>{ static constexpr char const * value = "-urc";  };
template <class RunPolicy> struct run_tag;
template <> struct run_tag<frsr::roaring::run_selection_eager>{ static constexpr char const * value = "";      };
template <> struct run_tag<frsr::roaring::run_selection_lazy> { static constexpr char const * value = "-lazy"; };

template <class CowPolicy, class RunPolicy>
struct Frsr {
    using bitmap = frsr::roaring::bitmap<
        std::uint32_t,
        frsr::roaring::default_container_set<std::uint32_t>,
        CowPolicy,
        RunPolicy
    >;
    // "frsr" is the library default; the suffixes name the deviation from it, so
    // the shipped downstream configuration reads "frsr-rc-lazy".
    static char const * label() {
        static std::string const l = std::string( "frsr" ) + cow_tag<CowPolicy>::value + run_tag<RunPolicy>::value;
        return l.c_str();
    }
};

template <class CowPolicy, class RunPolicy>
struct Frsr64 {
    using bitmap = frsr::roaring::bitmap<std::uint64_t, frsr::roaring::default_container_set<std::uint64_t>, CowPolicy, RunPolicy>;
    static char const * label() {
        static std::string const l = std::string( "frsr" ) + cow_tag<CowPolicy>::value + run_tag<RunPolicy>::value;
        return l.c_str();
    }
};
template <template <class> class Registrar, class... Args>
void for_each_frsr64( Args &&... args ) {
    Registrar<Frsr64<frsr::roaring::cow_value_semantics,         frsr::roaring::run_selection_eager>>::run( args... );
    Registrar<Frsr64<frsr::roaring::cow_value_semantics,         frsr::roaring::run_selection_lazy >>::run( args... );
    Registrar<Frsr64<frsr::roaring::cow_atomic_refcount,         frsr::roaring::run_selection_eager>>::run( args... );
    Registrar<Frsr64<frsr::roaring::cow_atomic_refcount,         frsr::roaring::run_selection_lazy >>::run( args... );
    Registrar<Frsr64<frsr::roaring::cow_unsynchronized_refcount, frsr::roaring::run_selection_eager>>::run( args... );
    Registrar<Frsr64<frsr::roaring::cow_unsynchronized_refcount, frsr::roaring::run_selection_lazy >>::run( args... );
}

using FrsrDefault = Frsr<frsr::roaring::cow_value_semantics,         frsr::roaring::run_selection_eager>;
using FrsrShipped = Frsr<frsr::roaring::cow_atomic_refcount,         frsr::roaring::run_selection_lazy >;

// Register a band body for every frsr policy combination.
template <template <class> class Registrar, class... Args>
void for_each_frsr( Args &&... args ) {
    Registrar<Frsr<frsr::roaring::cow_value_semantics,         frsr::roaring::run_selection_eager>>::run( args... );
    Registrar<Frsr<frsr::roaring::cow_value_semantics,         frsr::roaring::run_selection_lazy >>::run( args... );
    Registrar<Frsr<frsr::roaring::cow_atomic_refcount,         frsr::roaring::run_selection_eager>>::run( args... );
    Registrar<Frsr<frsr::roaring::cow_atomic_refcount,         frsr::roaring::run_selection_lazy >>::run( args... );
    Registrar<Frsr<frsr::roaring::cow_unsynchronized_refcount, frsr::roaring::run_selection_eager>>::run( args... );
    Registrar<Frsr<frsr::roaring::cow_unsynchronized_refcount, frsr::roaring::run_selection_lazy >>::run( args... );
}

#if FRSR_ROARING_HAS_CROARING
// CRoaring arm: with and without copy-on-write. Every bitmap the arm creates
// goes through create() so the flag is set once, at birth.
template <bool Cow>
struct Croaring {
    static constexpr bool cow = Cow;
    static char const * label() { return Cow ? "cpp-cow" : "cpp"; }
    static roaring_bitmap_t * create() {
        auto * const bm = roaring_bitmap_create();
        roaring_bitmap_set_copy_on_write( bm, Cow );
        return bm;
    }
    static roaring_bitmap_t * copy( roaring_bitmap_t const * const src ) {
        auto * const bm = roaring_bitmap_copy( src );
        roaring_bitmap_set_copy_on_write( bm, Cow );
        return bm;
    }
};
template <template <class> class Registrar, class... Args>
void for_each_croaring( Args &&... args ) {
    Registrar<Croaring<false>>::run( args... );
    Registrar<Croaring<true >>::run( args... );
}
#endif

} // namespace arms

static inline std::uint64_t rand_u64( std::mt19937_64 & rng ) {
    return std::uniform_int_distribution<std::uint64_t>(
        std::numeric_limits<std::uint64_t>::min(),
        std::numeric_limits<std::uint64_t>::max()
    )( rng );
}

#if FRSR_ROARING_HAS_CROARING
// CRoaring builds in this repo expose the C 64-bit API but not the C++
// Roaring64Map wrapper class. Provide a minimal local shim for benchmark parity.
class Roaring64Map {
public:
    Roaring64Map() : bitmap_{ roaring64_bitmap_create() } {}
    explicit Roaring64Map( roaring64_bitmap_t * bitmap ) : bitmap_{ bitmap } {}

    ~Roaring64Map() {
        if ( bitmap_ != nullptr ) {
            roaring64_bitmap_free( bitmap_ );
        }
    }

    Roaring64Map( Roaring64Map const & other )
        : bitmap_{ other.bitmap_ != nullptr ? roaring64_bitmap_copy( other.bitmap_ ) : nullptr } {}

    Roaring64Map & operator=( Roaring64Map const & other ) {
        if ( this == &other ) {
            return *this;
        }
        roaring64_bitmap_t * copy{ other.bitmap_ != nullptr ? roaring64_bitmap_copy( other.bitmap_ ) : nullptr };
        if ( bitmap_ != nullptr ) {
            roaring64_bitmap_free( bitmap_ );
        }
        bitmap_ = copy;
        return *this;
    }

    Roaring64Map( Roaring64Map && other ) noexcept : bitmap_{ other.bitmap_ } { other.bitmap_ = nullptr; }

    Roaring64Map & operator=( Roaring64Map && other ) noexcept {
        if ( this != &other ) {
            if ( bitmap_ != nullptr ) {
                roaring64_bitmap_free( bitmap_ );
            }
            bitmap_ = other.bitmap_;
            other.bitmap_ = nullptr;
        }
        return *this;
    }

    void add( std::uint64_t const value ) { roaring64_bitmap_add( bitmap_, value ); }
    void remove( std::uint64_t const value ) { roaring64_bitmap_remove( bitmap_, value ); }
    [[nodiscard]] bool contains( std::uint64_t const value ) const { return roaring64_bitmap_contains( bitmap_, value ); }
    [[nodiscard]] std::uint64_t cardinality() const { return roaring64_bitmap_get_cardinality( bitmap_ ); }

    void runOptimize() { static_cast<void>( roaring64_bitmap_run_optimize( bitmap_ ) ); }
    void shrinkToFit() { static_cast<void>( roaring64_bitmap_shrink_to_fit( bitmap_ ) ); }

    // The frozen format mirrors the bitmap's memory layout, so CRoaring asks for a
    // shrunk bitmap before it will size or write one. The caller shrinks it once,
    // where it builds the bitmap, instead of every size and write call shrinking a
    // copy of its own and charging the copy to whoever is timing the call.
    [[nodiscard]] std::size_t getSizeInBytes( bool const portable ) const {
        if ( portable ) {
            return roaring64_bitmap_portable_size_in_bytes( bitmap_ );
        }
        return roaring64_bitmap_frozen_size_in_bytes( bitmap_ );
    }

    [[nodiscard]] std::size_t getFrozenSizeInBytes() const { return getSizeInBytes( false ); }

    std::size_t write( char * dst, bool const portable ) const {
        if ( portable ) {
            return roaring64_bitmap_portable_serialize( bitmap_, dst );
        }
        return roaring64_bitmap_frozen_serialize( bitmap_, dst );
    }

    std::size_t writeFrozen( char * dst ) const { return write( dst, false ); }

    [[nodiscard]] static Roaring64Map read( char const * src, bool const portable ) {
        if ( portable ) {
            // Portable read in this benchmark is always called on trusted buffers.
            // Use a large max size bound; deserializer validates format internally.
            auto * bitmap{ roaring64_bitmap_portable_deserialize_safe( src, std::numeric_limits<std::size_t>::max() ) };
            return Roaring64Map{ bitmap };
        }
        return Roaring64Map{ nullptr };
    }

    [[nodiscard]] static Roaring64Map frozenView( char const * src, std::size_t const maxbytes ) {
        return Roaring64Map{ roaring64_bitmap_frozen_view( src, maxbytes ) };
    }

private:
    roaring64_bitmap_t * bitmap_{};
};
#endif

// ========================================================================
// Entry-based Benchmark System
// ========================================================================

struct Entry {
    std::string name;
    std::string description;
    std::function<void*()> setup;           // Returns opaque state pointer
    std::function<int64_t(void*)> run;      // Runs benchmark, returns checksum
    std::function<void(void*)> teardown;    // Cleans up state
    int64_t ops_per_run = 1;                // Operations per run for rate calculation
    int64_t inner_reps = 1;                 // How many times to repeat measurement
    bool reusable_state = false;            // If true, state is reused across iterations
};

// Global benchmark registry
static std::vector<Entry> g_benchmarks;

// ========================================================================
// Synthetic Benchmark Constants (ported from CRoaring benchmark.cpp)
// ========================================================================

namespace synthetic {

// google-benchmark's CreateRange(1000, 1000000, 10) yields these four.
static constexpr size_t kCounts[] = {1000, 10000, 100000, 1000000};

// google-benchmark's CreateRange(1, 1<<48, 256) yields these seven.
static const uint64_t kSteps[] = {
    1ULL,
    256ULL,
    65536ULL,
    16777216ULL,
    4294967296ULL,       // 2^32
    1099511627776ULL,    // 2^40
    281474976710656ULL,  // 2^48
};

// The 10 bitmasks from synthetic_bench.cpp used for "random" variants.
static constexpr uint64_t kBitmasks[] = {
    0x00000000000FFFFFULL, 0x0000000FFFFF0000ULL, 0x000FFFFF00000000ULL,
    0xFFFFF00000000000ULL, 0x000000005DBFC83EULL, 0x00005DBFC83E0000ULL,
    0x5DBFC83E00000000ULL, 0x0000493B189604B6ULL, 0x493B189604B60000ULL,
    0x420C684950A2D088ULL};

// The lookups a measured run of the contains bands makes (see FAMILY 1).
static constexpr std::int64_t kContainsBatch{ 1000 };

// The lookups, or add and remove pairs, a measured run of the random bands makes (see FAMILY 2).
static constexpr std::int64_t kRandomBatch{ 1000 };

// CRoaring microbench uses 2^20 preload. Keep a lower default here so the full
// cross-backend suite remains runnable in one session while preserving behavior.
static constexpr std::size_t kRandomPreload = (1U << 16);

// Thread-local RNG for the random-bitmask variants. Seeded deterministically
// so runs are reproducible.
static inline uint64_t rand_u64(std::mt19937_64 &rng) {
    return std::uniform_int_distribution<uint64_t>(
        std::numeric_limits<uint64_t>::min(),
        std::numeric_limits<uint64_t>::max())(rng);
}

// ---- helper: print "count=1000000/step=16777216" into a filter-friendly
// name fragment --------------------------------------------------------
static std::string fmt_params(size_t count, uint64_t step) {
    char buf[64];
    snprintf(buf, sizeof(buf), "count=%zu/step=%" PRIu64, count, step);
    return buf;
}

// ====== FAMILY 1: ContainsHit / ContainsMiss (r64, cpp, set) ===================
// ported from deps/croaring/benchmarks/benchmark.cpp:3233-3423
//
// Upstream's google-benchmark loop reads the clock around the whole run of lookups, not around each one, so a measured
// run here is a batch of lookups. Reading the clock around each lookup would add more than the lookup costs and keep
// one lookup from overlapping the next: it would measure the latency of a lookup, where upstream measures how many
// lookups a loop gets through.

#if FRSR_ROARING_HAS_CROARING

struct r64HitState {
    roaring64_bitmap_t *r;
    size_t count;
    uint64_t step;
    size_t i;
};

struct cppHitState {
    Roaring64Map *r;
    size_t count;
    uint64_t step;
    size_t i;
};

struct setHitState {
    std::set<uint64_t> *s;
    size_t count;
    uint64_t step;
    size_t i;
};

template <class Arm>
struct frsrHitState {
    using TestBitmap64 = typename Arm::bitmap;
    TestBitmap64 r;
    size_t count;
    uint64_t step;
    size_t i;
};

template <class Arm>
struct synthetic_frsr_ContainsHit_registrar {
    using TestBitmap64 = typename Arm::bitmap;
    static void run(std::size_t count, std::uint64_t step, std::string const &ptag) {
        // ported from deps/croaring/benchmarks/benchmark.cpp:3272-3301
        {
            Entry e;
            e.name = std::string("synthetic/") + Arm::label() + "ContainsHit/" + ptag;
            e.description =
                "frsr variant of r64ContainsHit using "
                "frsr::roaring::bitmap<uint64_t>::contains().";
            e.setup = [count, step]() -> void * {
                auto *s = new frsrHitState<Arm>{ TestBitmap64{}, count, step, 0 };
                for (size_t i = 0; i < count; ++i) {
                    s->r.add(i * step);
                }
                return s;
            };
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<frsrHitState<Arm> *>(sv);
                std::int64_t found{ 0 };
                for (std::int64_t k{ 0 }; k < kContainsBatch; ++k) {
                    uint64_t v = s->i * s->step;
                    s->i = (s->i + 1) % s->count;
                    found += s->r.contains(v) ? 1 : 0;
                }
                return found;
            };
            e.teardown = [](void *sv) { delete static_cast<frsrHitState<Arm> *>(sv); };
            e.ops_per_run = kContainsBatch;
            e.inner_reps = 10000 / kContainsBatch;
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }

    }
};

template <class Arm>
struct synthetic_frsr_ContainsMiss_registrar {
    using TestBitmap64 = typename Arm::bitmap;
    static void run(std::size_t count, std::uint64_t step, std::string const &ptag) {
        // ported from deps/croaring/benchmarks/benchmark.cpp:3365-3392
        {
            Entry e;
            e.name = std::string("synthetic/") + Arm::label() + "ContainsMiss/" + ptag;
            e.description =
                "frsr variant of r64ContainsMiss using "
                "frsr::roaring::bitmap<uint64_t>::contains() miss path.";
            e.setup = [count, step]() -> void * {
                auto *s = new frsrHitState<Arm>{ TestBitmap64{}, count, step, 0 };
                for (size_t i = 0; i < count; ++i) {
                    s->r.add(i * step);
                }
                return s;
            };
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<frsrHitState<Arm> *>(sv);
                std::int64_t found{ 0 };
                for (std::int64_t k{ 0 }; k < kContainsBatch; ++k) {
                    uint64_t v = ( ( s->i + 1 ) * s->step ) - 1;
                    s->i = (s->i + 1) % s->count;
                    found += s->r.contains(v) ? 1 : 0;
                }
                return found;
            };
            e.teardown = [](void *sv) { delete static_cast<frsrHitState<Arm> *>(sv); };
            e.ops_per_run = kContainsBatch;
            e.inner_reps = 10000 / kContainsBatch;
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }

    }
};

static void register_contains_variants() {
    for (size_t count : kCounts) {
        for (uint64_t step : kSteps) {
            std::string ptag = fmt_params(count, step);

            // r64ContainsHit
            // ported from deps/croaring/benchmarks/benchmark.cpp:3239-3271
            {
                Entry e;
                e.name = "synthetic/r64ContainsHit/" + ptag;
                e.description =
                    "synthetic_bench.cpp r64ContainsHit: preload a "
                    "roaring64_bitmap_t with `count` values at positions "
                    "{0, step, 2*step, ..., (count-1)*step}; each "
                    "measured call does a batch of "
                    "roaring64_bitmap_contains() for values guaranteed "
                    "to be present, cycling through the stored values.";
                e.setup = [count, step]() -> void * {
                    auto *s = new r64HitState{roaring64_bitmap_create(), count,
                                              step, 0};
                    for (size_t i = 0; i < count; ++i)
                        roaring64_bitmap_add(s->r, i * step);
                    return s;
                };
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<r64HitState *>(sv);
                    std::int64_t found{ 0 };
                    for (std::int64_t k{ 0 }; k < kContainsBatch; ++k) {
                        uint64_t v = s->i * s->step;
                        s->i = (s->i + 1) % s->count;
                        found += roaring64_bitmap_contains(s->r, v) ? 1 : 0;
                    }
                    return found;
                };
                e.teardown = [](void *sv) {
                    auto *s = static_cast<r64HitState *>(sv);
                    roaring64_bitmap_free(s->r);
                    delete s;
                };
                e.ops_per_run = kContainsBatch;
                e.inner_reps = 10000 / kContainsBatch;
                e.reusable_state = true;
                g_benchmarks.push_back(std::move(e));
            }

            // cppContainsHit
            arms::for_each_frsr64<synthetic_frsr_ContainsHit_registrar>(count, step, ptag);

            // cppContainsHit
            // ported from deps/croaring/benchmarks/benchmark.cpp:3272-3301
            {
                Entry e;
                e.name = "synthetic/cppContainsHit/" + ptag;
                e.description =
                    "synthetic_bench.cpp cppContainsHit: same as "
                    "r64ContainsHit but through the Roaring64Map C++ "
                    "wrapper (.contains(v) for each lookup).";
                e.setup = [count, step]() -> void * {
                    auto *s =
                        new cppHitState{new Roaring64Map(), count, step, 0};
                    for (size_t i = 0; i < count; ++i) s->r->add(i * step);
                    return s;
                };
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<cppHitState *>(sv);
                    std::int64_t found{ 0 };
                    for (std::int64_t k{ 0 }; k < kContainsBatch; ++k) {
                        uint64_t v = s->i * s->step;
                        s->i = (s->i + 1) % s->count;
                        found += s->r->contains(v) ? 1 : 0;
                    }
                    return found;
                };
                e.teardown = [](void *sv) {
                    auto *s = static_cast<cppHitState *>(sv);
                    delete s->r;
                    delete s;
                };
                e.ops_per_run = kContainsBatch;
                e.inner_reps = 10000 / kContainsBatch;
                e.reusable_state = true;
                g_benchmarks.push_back(std::move(e));
            }

            // setContainsHit
            // ported from deps/croaring/benchmarks/benchmark.cpp:3302-3331
            {
                Entry e;
                e.name = "synthetic/setContainsHit/" + ptag;
                e.description =
                    "synthetic_bench.cpp setContainsHit: std::set<uint64_t> "
                    "baseline for the same count×step cycling-hit query "
                    "pattern. Each lookup is `set.find(v) != set.end()`.";
                e.setup = [count, step]() -> void * {
                    auto *s = new setHitState{new std::set<uint64_t>(), count,
                                              step, 0};
                    for (size_t i = 0; i < count; ++i) s->s->insert(i * step);
                    return s;
                };
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<setHitState *>(sv);
                    std::int64_t found{ 0 };
                    for (std::int64_t k{ 0 }; k < kContainsBatch; ++k) {
                        uint64_t v = s->i * s->step;
                        s->i = (s->i + 1) % s->count;
                        found += s->s->find(v) != s->s->end() ? 1 : 0;
                    }
                    return found;
                };
                e.teardown = [](void *sv) {
                    auto *s = static_cast<setHitState *>(sv);
                    delete s->s;
                    delete s;
                };
                e.ops_per_run = kContainsBatch;
                e.inner_reps = 10000 / kContainsBatch;
                e.reusable_state = true;
                g_benchmarks.push_back(std::move(e));
            }

            // r64ContainsMiss
            // ported from deps/croaring/benchmarks/benchmark.cpp:3333-3364
            {
                Entry e;
                e.name = "synthetic/r64ContainsMiss/" + ptag;
                e.description =
                    "synthetic_bench.cpp r64ContainsMiss: same preload as "
                    "r64ContainsHit, but each query is at (i+1)*step-1 — "
                    "a value that is not in the bitmap. Measures the "
                    "negative-lookup path.";
                e.setup = [count, step]() -> void * {
                    auto *s = new r64HitState{roaring64_bitmap_create(), count,
                                              step, 0};
                    for (size_t i = 0; i < count; ++i)
                        roaring64_bitmap_add(s->r, i * step);
                    return s;
                };
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<r64HitState *>(sv);
                    std::int64_t found{ 0 };
                    for (std::int64_t k{ 0 }; k < kContainsBatch; ++k) {
                        uint64_t v = (s->i + 1) * s->step - 1;
                        s->i = (s->i + 1) % s->count;
                        found += roaring64_bitmap_contains(s->r, v) ? 1 : 0;
                    }
                    return found;
                };
                e.teardown = [](void *sv) {
                    auto *s = static_cast<r64HitState *>(sv);
                    roaring64_bitmap_free(s->r);
                    delete s;
                };
                e.ops_per_run = kContainsBatch;
                e.inner_reps = 10000 / kContainsBatch;
                e.reusable_state = true;
                g_benchmarks.push_back(std::move(e));
            }

            // cppContainsMiss
            arms::for_each_frsr64<synthetic_frsr_ContainsMiss_registrar>(count, step, ptag);

            // cppContainsMiss
            // ported from deps/croaring/benchmarks/benchmark.cpp:3365-3392
            {
                Entry e;
                e.name = "synthetic/cppContainsMiss/" + ptag;
                e.description =
                    "synthetic_bench.cpp cppContainsMiss: miss pattern "
                    "via Roaring64Map::contains().";
                e.setup = [count, step]() -> void * {
                    auto *s =
                        new cppHitState{new Roaring64Map(), count, step, 0};
                    for (size_t i = 0; i < count; ++i) s->r->add(i * step);
                    return s;
                };
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<cppHitState *>(sv);
                    std::int64_t found{ 0 };
                    for (std::int64_t k{ 0 }; k < kContainsBatch; ++k) {
                        uint64_t v = (s->i + 1) * s->step - 1;
                        s->i = (s->i + 1) % s->count;
                        found += s->r->contains(v) ? 1 : 0;
                    }
                    return found;
                };
                e.teardown = [](void *sv) {
                    auto *s = static_cast<cppHitState *>(sv);
                    delete s->r;
                    delete s;
                };
                e.ops_per_run = kContainsBatch;
                e.inner_reps = 10000 / kContainsBatch;
                e.reusable_state = true;
                g_benchmarks.push_back(std::move(e));
            }

            // setContainsMiss
            // ported from deps/croaring/benchmarks/benchmark.cpp:3393-3420
            {
                Entry e;
                e.name = "synthetic/setContainsMiss/" + ptag;
                e.description =
                    "synthetic_bench.cpp setContainsMiss: miss pattern "
                    "against std::set.";
                e.setup = [count, step]() -> void * {
                    auto *s = new setHitState{new std::set<uint64_t>(), count,
                                              step, 0};
                    for (size_t i = 0; i < count; ++i) s->s->insert(i * step);
                    return s;
                };
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<setHitState *>(sv);
                    std::int64_t found{ 0 };
                    for (std::int64_t k{ 0 }; k < kContainsBatch; ++k) {
                        uint64_t v = (s->i + 1) * s->step - 1;
                        s->i = (s->i + 1) % s->count;
                        found += s->s->find(v) != s->s->end() ? 1 : 0;
                    }
                    return found;
                };
                e.teardown = [](void *sv) {
                    auto *s = static_cast<setHitState *>(sv);
                    delete s->s;
                    delete s;
                };
                e.ops_per_run = kContainsBatch;
                e.inner_reps = 10000 / kContainsBatch;
                e.reusable_state = true;
                g_benchmarks.push_back(std::move(e));
            }
        }
    }
}

#endif // FRSR_ROARING_HAS_CROARING

// ====== FAMILY 2: ContainsRandom / InsertRemoveRandom (per bitmask) ============
// ported from deps/croaring/benchmarks/benchmark.cpp:3425-3643
//
// As in FAMILY 1, a measured run is a batch, read by the clock once as upstream's loop is: lookups, or pairs of an add
// and a remove.

#if FRSR_ROARING_HAS_CROARING

struct r64RandState {
    roaring64_bitmap_t *r;
    uint64_t bitmask;
    std::mt19937_64 rng;
};

struct cppRandState {
    Roaring64Map *r;
    uint64_t bitmask;
    std::mt19937_64 rng;
};

struct setRandState {
    std::set<uint64_t> *s;
    uint64_t bitmask;
    std::mt19937_64 rng;
};

template <class Arm>
struct frsrRandState {
    using TestBitmap64 = typename Arm::bitmap;
    TestBitmap64 r;
    uint64_t bitmask;
    std::mt19937_64 rng;
};

template <class Arm>
struct synthetic_frsr_ContainsRandom_registrar {
    using TestBitmap64 = typename Arm::bitmap;
    static void run(std::uint64_t mask, std::string const &tag) {
        // ported from deps/croaring/benchmarks/benchmark.cpp:3482-3511
        {
            Entry e;
            e.name = std::string(std::string("synthetic/") + Arm::label() + "ContainsRandom/") + tag;
            e.description =
                "frsr variant of r64ContainsRandom using "
                "frsr::roaring::bitmap<uint64_t>::contains().";
            e.setup = [mask]() -> void * {
                auto *s =
                    new frsrRandState<Arm>{TestBitmap64{}, mask,
                                     std::mt19937_64(0xdeadbeefULL + mask)};
                for (size_t i = 0; i < kRandomPreload; ++i) {
                    s->r.add(rand_u64(s->rng) & mask);
                }
                return s;
            };
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<frsrRandState<Arm> *>(sv);
                std::int64_t found{ 0 };
                for (std::int64_t k{ 0 }; k < kRandomBatch; ++k) {
                    uint64_t v = rand_u64(s->rng) & s->bitmask;
                    found += s->r.contains(v) ? 1 : 0;
                }
                return found;
            };
            e.teardown = [](void *sv) { delete static_cast<frsrRandState<Arm> *>(sv); };
            e.ops_per_run = kRandomBatch;
            e.inner_reps = 10000 / kRandomBatch;
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }

    }
};

template <class Arm>
struct synthetic_frsr_InsertRemoveRandom_registrar {
    using TestBitmap64 = typename Arm::bitmap;
    static void run(std::uint64_t mask, std::string const &tag) {
        // ported from deps/croaring/benchmarks/benchmark.cpp:3578-3609
        {
            Entry e;
            e.name = std::string(std::string("synthetic/") + Arm::label() + "InsertRemoveRandom/") + tag;
            e.description =
                "frsr variant of r64InsertRemoveRandom using paired add/remove.";
            e.setup = [mask]() -> void * {
                auto *s =
                    new frsrRandState<Arm>{TestBitmap64{}, mask,
                                     std::mt19937_64(0xdeadbeefULL + mask)};
                for (size_t i = 0; i < kRandomPreload; ++i) {
                    s->r.add(rand_u64(s->rng) & mask);
                }
                return s;
            };
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<frsrRandState<Arm> *>(sv);
                for (std::int64_t k{ 0 }; k < kRandomBatch; ++k) {
                    uint64_t a = rand_u64(s->rng) & s->bitmask;
                    uint64_t r = rand_u64(s->rng) & s->bitmask;
                    s->r.add(a);
                    s->r.remove(r);
                }
                return 0;
            };
            e.teardown = [](void *sv) { delete static_cast<frsrRandState<Arm> *>(sv); };
            e.ops_per_run = 2 * kRandomBatch;
            e.inner_reps = 5000 / kRandomBatch;
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }

    }
};

static void register_random_variants() {
    for (size_t bi = 0; bi < sizeof(kBitmasks) / sizeof(kBitmasks[0]); ++bi) {
        uint64_t mask = kBitmasks[bi];
        char tag[32];
        snprintf(tag, sizeof(tag), "bitmask=%zu", bi);

        // r64ContainsRandom
        // ported from deps/croaring/benchmarks/benchmark.cpp:3449-3481
        {
            Entry e;
            e.name = std::string("synthetic/r64ContainsRandom/") + tag;
            e.description =
                "synthetic_bench.cpp r64ContainsRandom: preload a "
                "roaring64_bitmap_t with 2^20 values randomly chosen via "
                "rand() & bitmask, then time a batch of contains() on "
                "fresh random (& bitmask) values. The 10 bitmasks cover "
                "20, 32, 48, and 64 bit spreads.";
            e.setup = [mask]() -> void * {
                auto *s =
                    new r64RandState{roaring64_bitmap_create(), mask,
                                     std::mt19937_64(0xdeadbeefULL + mask)};
                for (size_t i = 0; i < kRandomPreload; ++i)
                    roaring64_bitmap_add(s->r, rand_u64(s->rng) & mask);
                return s;
            };
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<r64RandState *>(sv);
                std::int64_t found{ 0 };
                for (std::int64_t k{ 0 }; k < kRandomBatch; ++k) {
                    uint64_t v = rand_u64(s->rng) & s->bitmask;
                    found += roaring64_bitmap_contains(s->r, v) ? 1 : 0;
                }
                return found;
            };
            e.teardown = [](void *sv) {
                auto *s = static_cast<r64RandState *>(sv);
                roaring64_bitmap_free(s->r);
                delete s;
            };
            e.ops_per_run = kRandomBatch;
            e.inner_reps = 10000 / kRandomBatch;
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }

        // cppContainsRandom
        arms::for_each_frsr64<synthetic_frsr_ContainsRandom_registrar>(mask, tag);

        // cppContainsRandom
        // ported from deps/croaring/benchmarks/benchmark.cpp:3482-3511
        {
            Entry e;
            e.name = std::string("synthetic/cppContainsRandom/") + tag;
            e.description =
                "synthetic_bench.cpp cppContainsRandom: random-bitmask "
                "contains through the Roaring64Map C++ wrapper.";
            e.setup = [mask]() -> void * {
                auto *s =
                    new cppRandState{new Roaring64Map(), mask,
                                     std::mt19937_64(0xdeadbeefULL + mask)};
                for (size_t i = 0; i < kRandomPreload; ++i)
                    s->r->add(rand_u64(s->rng) & mask);
                return s;
            };
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<cppRandState *>(sv);
                std::int64_t found{ 0 };
                for (std::int64_t k{ 0 }; k < kRandomBatch; ++k) {
                    uint64_t v = rand_u64(s->rng) & s->bitmask;
                    found += s->r->contains(v) ? 1 : 0;
                }
                return found;
            };
            e.teardown = [](void *sv) {
                auto *s = static_cast<cppRandState *>(sv);
                delete s->r;
                delete s;
            };
            e.ops_per_run = kRandomBatch;
            e.inner_reps = 10000 / kRandomBatch;
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }

        // setContainsRandom
        // ported from deps/croaring/benchmarks/benchmark.cpp:3512-3541
        {
            Entry e;
            e.name = std::string("synthetic/setContainsRandom/") + tag;
            e.description =
                "synthetic_bench.cpp setContainsRandom: random-bitmask "
                "contains against std::set<uint64_t>.";
            e.setup = [mask]() -> void * {
                auto *s =
                    new setRandState{new std::set<uint64_t>(), mask,
                                     std::mt19937_64(0xdeadbeefULL + mask)};
                for (size_t i = 0; i < kRandomPreload; ++i)
                    s->s->insert(rand_u64(s->rng) & mask);
                return s;
            };
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<setRandState *>(sv);
                std::int64_t found{ 0 };
                for (std::int64_t k{ 0 }; k < kRandomBatch; ++k) {
                    uint64_t v = rand_u64(s->rng) & s->bitmask;
                    found += s->s->find(v) != s->s->end() ? 1 : 0;
                }
                return found;
            };
            e.teardown = [](void *sv) {
                auto *s = static_cast<setRandState *>(sv);
                delete s->s;
                delete s;
            };
            e.ops_per_run = kRandomBatch;
            e.inner_reps = 10000 / kRandomBatch;
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }

        // r64InsertRemoveRandom
        // ported from deps/croaring/benchmarks/benchmark.cpp:3543-3577
        {
            Entry e;
            e.name = std::string("synthetic/r64InsertRemoveRandom/") + tag;
            e.description =
                "synthetic_bench.cpp r64InsertRemoveRandom: preload a "
                "roaring64_bitmap_t with 2^20 random (& bitmask) values, "
                "then each step of a batch adds one fresh random value "
                "and removes another. Reports per-pair cost (insert + "
                "remove).";
            e.setup = [mask]() -> void * {
                auto *s =
                    new r64RandState{roaring64_bitmap_create(), mask,
                                     std::mt19937_64(0xdeadbeefULL + mask)};
                for (size_t i = 0; i < kRandomPreload; ++i)
                    roaring64_bitmap_add(s->r, rand_u64(s->rng) & mask);
                return s;
            };
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<r64RandState *>(sv);
                for (std::int64_t k{ 0 }; k < kRandomBatch; ++k) {
                    uint64_t a = rand_u64(s->rng) & s->bitmask;
                    uint64_t r = rand_u64(s->rng) & s->bitmask;
                    roaring64_bitmap_add(s->r, a);
                    roaring64_bitmap_remove(s->r, r);
                }
                return 0;
            };
            e.teardown = [](void *sv) {
                auto *s = static_cast<r64RandState *>(sv);
                roaring64_bitmap_free(s->r);
                delete s;
            };
            e.ops_per_run = 2 * kRandomBatch;
            e.inner_reps = 5000 / kRandomBatch;
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }

        // cppInsertRemoveRandom
        arms::for_each_frsr64<synthetic_frsr_InsertRemoveRandom_registrar>(mask, tag);

        // cppInsertRemoveRandom
        // ported from deps/croaring/benchmarks/benchmark.cpp:3578-3609
        {
            Entry e;
            e.name = std::string("synthetic/cppInsertRemoveRandom/") + tag;
            e.description =
                "synthetic_bench.cpp cppInsertRemoveRandom: paired "
                "add/remove through Roaring64Map.";
            e.setup = [mask]() -> void * {
                auto *s =
                    new cppRandState{new Roaring64Map(), mask,
                                     std::mt19937_64(0xdeadbeefULL + mask)};
                for (size_t i = 0; i < kRandomPreload; ++i)
                    s->r->add(rand_u64(s->rng) & mask);
                return s;
            };
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<cppRandState *>(sv);
                for (std::int64_t k{ 0 }; k < kRandomBatch; ++k) {
                    uint64_t a = rand_u64(s->rng) & s->bitmask;
                    uint64_t r = rand_u64(s->rng) & s->bitmask;
                    s->r->add(a);
                    s->r->remove(r);
                }
                return 0;
            };
            e.teardown = [](void *sv) {
                auto *s = static_cast<cppRandState *>(sv);
                delete s->r;
                delete s;
            };
            e.ops_per_run = 2 * kRandomBatch;
            e.inner_reps = 5000 / kRandomBatch;
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }

        // setInsertRemoveRandom
        // ported from deps/croaring/benchmarks/benchmark.cpp:3610-3641
        {
            Entry e;
            e.name = std::string("synthetic/setInsertRemoveRandom/") + tag;
            e.description =
                "synthetic_bench.cpp setInsertRemoveRandom: paired "
                "insert/erase against std::set.";
            e.setup = [mask]() -> void * {
                auto *s =
                    new setRandState{new std::set<uint64_t>(), mask,
                                     std::mt19937_64(0xdeadbeefULL + mask)};
                for (size_t i = 0; i < kRandomPreload; ++i)
                    s->s->insert(rand_u64(s->rng) & mask);
                return s;
            };
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<setRandState *>(sv);
                for (std::int64_t k{ 0 }; k < kRandomBatch; ++k) {
                    uint64_t a = rand_u64(s->rng) & s->bitmask;
                    uint64_t r = rand_u64(s->rng) & s->bitmask;
                    s->s->insert(a);
                    s->s->erase(r);
                }
                return 0;
            };
            e.teardown = [](void *sv) {
                auto *s = static_cast<setRandState *>(sv);
                delete s->s;
                delete s;
            };
            e.ops_per_run = 2 * kRandomBatch;
            e.inner_reps = 5000 / kRandomBatch;
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }
    }
}

#endif // FRSR_ROARING_HAS_CROARING

// ====== FAMILY 3: Insert / Remove (build-from-scratch timed) ===================
// ported from deps/croaring/benchmarks/benchmark.cpp:3645-3837

#if FRSR_ROARING_HAS_CROARING

struct insertParams {
    size_t count;
    uint64_t step;
};

template <class Arm>
struct synthetic_frsr_Insert_registrar {
    using TestBitmap64 = typename Arm::bitmap;
    static void run(std::size_t count, std::uint64_t step, std::string const &ptag) {
        // ported from deps/croaring/benchmarks/benchmark.cpp:3687-3708
        {
            Entry e;
            e.name = std::string("synthetic/") + Arm::label() + "Insert/" + ptag;
            e.description =
                "frsr variant of r64Insert: build-from-scratch "
                "with bitmap<uint64_t> and sequential add().";
            e.setup = [count, step]() -> void * {
                return new insertParams{count, step};
            };
            e.run = [](void *sv) -> int64_t {
                auto *p = static_cast<insertParams *>(sv);
                TestBitmap64 r;
                for (size_t i = 0; i < p->count; ++i) {
                    r.add(i * p->step);
                }
                return static_cast<int64_t>(r.size());
            };
            e.teardown = [](void *sv) {
                delete static_cast<insertParams *>(sv);
            };
            e.ops_per_run = static_cast<int64_t>(count);
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }

    }
};

template <class Arm>
struct synthetic_frsr_Remove_registrar {
    using TestBitmap64 = typename Arm::bitmap;
    static void run(std::size_t count, std::uint64_t step, std::string const &ptag) {
        // ported from deps/croaring/benchmarks/benchmark.cpp:3773-3803
        {
            Entry e;
            e.name = std::string("synthetic/") + Arm::label() + "Remove/" + ptag;
            e.description =
                "frsr variant of r64Remove: remove-all with setup "
                "rebuilding populated bitmap before each iteration.";
            struct S {
                size_t count;
                uint64_t step;
                TestBitmap64 r;
            };
            e.setup = [count, step]() -> void * {
                auto *s = new S{count, step, TestBitmap64{}};
                for (size_t i = 0; i < count; ++i) {
                    s->r.add(i * step);
                }
                return s;
            };
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<S *>(sv);
                for (size_t i = 0; i < s->count; ++i) {
                    s->r.remove(i * s->step);
                }
                return static_cast<int64_t>(s->r.size());
            };
            e.teardown = [](void *sv) {
                delete static_cast<S *>(sv);
            };
            e.ops_per_run = static_cast<int64_t>(count);
            g_benchmarks.push_back(std::move(e));
        }

    }
};

static void register_insert_remove() {
    for (size_t count : kCounts) {
        for (uint64_t step : kSteps) {
            std::string ptag = fmt_params(count, step);

            // r64Insert — each timed iteration builds a fresh bitmap.
            // ported from deps/croaring/benchmarks/benchmark.cpp:3657-3686
            {
                Entry e;
                e.name = "synthetic/r64Insert/" + ptag;
                e.description =
                    "synthetic_bench.cpp r64Insert: each timed call "
                    "allocates a fresh roaring64_bitmap_t, inserts "
                    "`count` values at positions {0, step, 2*step, ...}, "
                    "and frees it. Measures build-from-scratch cost, "
                    "including allocation/free.";
                e.setup = [count, step]() -> void * {
                    return new insertParams{count, step};
                };
                e.run = [](void *sv) -> int64_t {
                    auto *p = static_cast<insertParams *>(sv);
                    roaring64_bitmap_t *r = roaring64_bitmap_create();
                    for (size_t i = 0; i < p->count; ++i)
                        roaring64_bitmap_add(r, i * p->step);
                    int64_t c = static_cast<int64_t>(
                        roaring64_bitmap_get_cardinality(r));
                    roaring64_bitmap_free(r);
                    return c;
                };
                e.teardown = [](void *sv) {
                    delete static_cast<insertParams *>(sv);
                };
                e.ops_per_run = static_cast<int64_t>(count);
                e.reusable_state = true;
                g_benchmarks.push_back(std::move(e));
            }

            // cppInsert
            arms::for_each_frsr64<synthetic_frsr_Insert_registrar>(count, step, ptag);

            // cppInsert
            // ported from deps/croaring/benchmarks/benchmark.cpp:3687-3708
            {
                Entry e;
                e.name = "synthetic/cppInsert/" + ptag;
                e.description =
                    "synthetic_bench.cpp cppInsert: build-from-scratch "
                    "cost through the Roaring64Map C++ wrapper.";
                e.setup = [count, step]() -> void * {
                    return new insertParams{count, step};
                };
                e.run = [](void *sv) -> int64_t {
                    auto *p = static_cast<insertParams *>(sv);
                    Roaring64Map r;
                    for (size_t i = 0; i < p->count; ++i) r.add(i * p->step);
                    return static_cast<int64_t>(r.cardinality());
                };
                e.teardown = [](void *sv) {
                    delete static_cast<insertParams *>(sv);
                };
                e.ops_per_run = static_cast<int64_t>(count);
                e.reusable_state = true;
                g_benchmarks.push_back(std::move(e));
            }

            // setInsert
            // ported from deps/croaring/benchmarks/benchmark.cpp:3709-3730
            {
                Entry e;
                e.name = "synthetic/setInsert/" + ptag;
                e.description =
                    "synthetic_bench.cpp setInsert: build-from-scratch "
                    "cost for std::set<uint64_t>.";
                e.setup = [count, step]() -> void * {
                    return new insertParams{count, step};
                };
                e.run = [](void *sv) -> int64_t {
                    auto *p = static_cast<insertParams *>(sv);
                    std::set<uint64_t> s;
                    for (size_t i = 0; i < p->count; ++i) s.insert(i * p->step);
                    return static_cast<int64_t>(s.size());
                };
                e.teardown = [](void *sv) {
                    delete static_cast<insertParams *>(sv);
                };
                e.ops_per_run = static_cast<int64_t>(count);
                e.reusable_state = true;
                g_benchmarks.push_back(std::move(e));
            }

            // r64Remove — setup rebuilds the populated container each iter
            // ported from deps/croaring/benchmarks/benchmark.cpp:3735-3772
            {
                Entry e;
                e.name = "synthetic/r64Remove/" + ptag;
                e.description =
                    "synthetic_bench.cpp r64Remove: each measured call "
                    "removes `count` previously-inserted values. Setup "
                    "rebuilds the populated bitmap before every iteration "
                    "so the timed region only covers the removes, "
                    "matching bench.cpp's PauseTiming/ResumeTiming "
                    "pattern.";
                struct S {
                    size_t count;
                    uint64_t step;
                    roaring64_bitmap_t *r;
                };
                e.setup = [count, step]() -> void * {
                    auto *s = new S{count, step, roaring64_bitmap_create()};
                    for (size_t i = 0; i < count; ++i)
                        roaring64_bitmap_add(s->r, i * step);
                    return s;
                };
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<S *>(sv);
                    for (size_t i = 0; i < s->count; ++i)
                        roaring64_bitmap_remove(s->r, i * s->step);
                    return static_cast<int64_t>(
                        roaring64_bitmap_get_cardinality(s->r));
                };
                e.teardown = [](void *sv) {
                    auto *s = static_cast<S *>(sv);
                    roaring64_bitmap_free(s->r);
                    delete s;
                };
                e.ops_per_run = static_cast<int64_t>(count);
                // Not reusable: setup rebuilds the populated state
                g_benchmarks.push_back(std::move(e));
            }

            // cppRemove
            arms::for_each_frsr64<synthetic_frsr_Remove_registrar>(count, step, ptag);

            // cppRemove
            // ported from deps/croaring/benchmarks/benchmark.cpp:3773-3803
            {
                Entry e;
                e.name = "synthetic/cppRemove/" + ptag;
                e.description =
                    "synthetic_bench.cpp cppRemove: remove-all through "
                    "Roaring64Map, with setup rebuilding the populated "
                    "map before each measured iteration.";
                struct S {
                    size_t count;
                    uint64_t step;
                    Roaring64Map *r;
                };
                e.setup = [count, step]() -> void * {
                    auto *s = new S{count, step, new Roaring64Map()};
                    for (size_t i = 0; i < count; ++i) s->r->add(i * step);
                    return s;
                };
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<S *>(sv);
                    for (size_t i = 0; i < s->count; ++i)
                        s->r->remove(i * s->step);
                    return static_cast<int64_t>(s->r->cardinality());
                };
                e.teardown = [](void *sv) {
                    auto *s = static_cast<S *>(sv);
                    delete s->r;
                    delete s;
                };
                e.ops_per_run = static_cast<int64_t>(count);
                g_benchmarks.push_back(std::move(e));
            }

            // setRemove
            // ported from deps/croaring/benchmarks/benchmark.cpp:3804-3834
            {
                Entry e;
                e.name = "synthetic/setRemove/" + ptag;
                e.description =
                    "synthetic_bench.cpp setRemove: remove-all through "
                    "std::set<uint64_t>::erase, setup rebuilding before "
                    "each iteration.";
                struct S {
                    size_t count;
                    uint64_t step;
                    std::set<uint64_t> *s;
                };
                e.setup = [count, step]() -> void * {
                    auto *s = new S{count, step, new std::set<uint64_t>()};
                    for (size_t i = 0; i < count; ++i) s->s->insert(i * step);
                    return s;
                };
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<S *>(sv);
                    for (size_t i = 0; i < s->count; ++i)
                        s->s->erase(i * s->step);
                    return static_cast<int64_t>(s->s->size());
                };
                e.teardown = [](void *sv) {
                    auto *s = static_cast<S *>(sv);
                    delete s->s;
                    delete s;
                };
                e.ops_per_run = static_cast<int64_t>(count);
                g_benchmarks.push_back(std::move(e));
            }
        }
    }
}

#endif // FRSR_ROARING_HAS_CROARING
// ====== FAMILY 4: Serialize / Deserialize (r64 + cpp; portable + frozen) =======
// ported from deps/croaring/benchmarks/benchmark.cpp:3839-4142
//
// One run() is one serialize or one deserialize call over a bitmap of `count`
// values, so one op is one call: the reported time is what that call costs, not
// what it costs per value the bitmap carries.
//
// Every arm of a frozen band starts from the same bitmap: run encoded and shrunk
// in setup. CRoaring requires the shrink before it will size or write a frozen
// buffer, and run encoding is what the frsr arms' eager run selection hands them
// anyway, so it is the one state every arm can hold at once.

#if FRSR_ROARING_HAS_CROARING

struct serState {
    roaring64_bitmap_t *r;
    std::vector<char> buf;
};

struct serStateCpp {
    Roaring64Map *r;
    std::vector<char> buf;
    size_t size;
};

struct serStateFrozen {
    roaring64_bitmap_t *r;
    char *buf;
    size_t size;
};

struct serStateCppFrozen {
    Roaring64Map *r;
    char *buf;
    size_t size;
};

template <class Arm>
struct serStateFrsr {
    using TestBitmap64 = typename Arm::bitmap;
    TestBitmap64 r;
#ifdef FRSR_ROARING_HAS_PSI_VM
    TestBitmap64::serialized_byte_vector serialized;
#else
    std::vector<std::byte> serialized;
#endif
    // Standard portable format buffer (sized once in setup, like the reference arms').
    std::vector<std::byte> portable;
    // Frozen image buffer, sized once in setup, like the reference arms'.
    std::vector<std::byte> frozen;
};

// A rep is a timed region of its own - one run() between one clock pair - so the
// rep count buys samples, not a longer region. What a frozen write costs follows
// the bitmap's containers, not its values: consecutive values collapse into one
// container however many of them there are, and writing a handful of containers
// finishes well inside one clock tick, where a sample reads the tick or nothing
// and only the mean over many of them carries the time. A bitmap spread over
// enough containers already spans hundreds of ticks in a single call, and a few
// samples settle that.
static int64_t frozen_reps(size_t count, uint64_t step) {
    uint64_t const values_per_chunk = step >= 65536 ? 1 : 65536 / step;
    uint64_t const chunks = values_per_chunk <= 1 ? count : 1 + (count - 1) / values_per_chunk;
    return chunks >= 1000 ? 20 : 2000;
}

template <class Arm>
struct synthetic_frsr_PortableSerialize_registrar {
    using TestBitmap64 = typename Arm::bitmap;
    static void run(std::size_t count, std::uint64_t step, std::string const &ptag) {
        // frsrPortableSerialize
        {
            Entry e;
            e.name = std::string("synthetic/") + Arm::label() + "PortableSerialize/" + ptag;
            e.description =
                "frsr portable serialize: one portable_serialize() call "
                "per measured iteration into a buffer preallocated in "
                "setup (standard Roaring portable format; the bitmap is "
                "not run-optimized, as in the reference arms).";
            e.setup = [count, step]() -> void * {
                auto *s = new serStateFrsr<Arm>;
                for (size_t i = 0; i < count; ++i) {
                    auto const v = static_cast<std::uint64_t>(i) * step;
                    s->r.add(v);
                }
                s->portable.resize(s->r.portable_size_in_bytes());
                return s;
            };
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<serStateFrsr<Arm> *>(sv);
                return static_cast<int64_t>(s->r.portable_serialize(s->portable));
            };
            e.teardown = [](void *sv) {
                delete static_cast<serStateFrsr<Arm> *>(sv);
            };
            e.ops_per_run = 1;
            e.inner_reps = 5;
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }

    }
};

template <class Arm>
struct synthetic_frsr_FrozenSerialize_registrar {
    using TestBitmap64 = typename Arm::bitmap;
    static void run(std::size_t count, std::uint64_t step, std::string const &ptag) {
        // frsrFrozenSerialize
        {
            Entry e;
            e.name = std::string("synthetic/") + Arm::label() + "FrozenSerialize/" + ptag;
            e.description =
                "frsr frozen serialize into the native indexed frozen wire format: one frozen_serialize() call per measured iteration into a buffer preallocated in setup (as in the reference arms, whose caller sizes the buffer).";
            e.setup = [count, step]() -> void * {
                auto *s = new serStateFrsr<Arm>;
                for (size_t i = 0; i < count; ++i) {
                    auto const v = static_cast<std::uint64_t>(i) * step;
                    s->r.add(v);
                }
                s->r.optimize_for_storage();
                s->r.shrink_to_fit();
                s->frozen.resize(s->r.frozen_size_bytes());
                return s;
            };
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<serStateFrsr<Arm> *>(sv);
                return static_cast<int64_t>(s->r.frozen_serialize(s->frozen));
            };
            e.teardown = [](void *sv) {
                delete static_cast<serStateFrsr<Arm> *>(sv);
            };
            e.ops_per_run = 1;
            e.inner_reps = frozen_reps(count, step);
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }
        // frsrFrozenSerializeVector
        {
            Entry e;
            e.name = std::string("synthetic/") + Arm::label() + "FrozenSerializeVector/" + ptag;
            e.description =
                "frsr frozen serialize through serialize_frozen_to_vm_vector: sizes the image, resizes the destination vector and writes it, all inside the timed call.";
            e.setup = [count, step]() -> void * {
                auto *s = new serStateFrsr<Arm>;
                for (size_t i = 0; i < count; ++i) {
                    auto const v = static_cast<std::uint64_t>(i) * step;
                    s->r.add(v);
                }
                s->r.optimize_for_storage();
                s->r.shrink_to_fit();
                return s;
            };
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<serStateFrsr<Arm> *>(sv);
                s->r.serialize_frozen_to_vm_vector(s->serialized);
                return static_cast<int64_t>(s->serialized.size());
            };
            e.teardown = [](void *sv) {
                delete static_cast<serStateFrsr<Arm> *>(sv);
            };
            e.ops_per_run = 1;
            e.inner_reps = frozen_reps(count, step);
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }

    }
};

template <class Arm>
struct synthetic_frsr_PortableDeserialize_registrar {
    using TestBitmap64 = typename Arm::bitmap;
    static void run(std::size_t count, std::uint64_t step, std::string const &ptag) {
        // frsrPortableDeserialize
        {
            Entry e;
            e.name = std::string("synthetic/") + Arm::label() + "PortableDeserialize/" + ptag;
            e.description =
                "frsr portable deserialize: validating portable_deserialize() "
                "of a standard portable buffer prepared once in setup "
                "(not run-optimized, as in the reference arms).";
            e.setup = [count, step]() -> void * {
                auto *s = new serStateFrsr<Arm>;
                for (size_t i = 0; i < count; ++i) {
                    s->r.add(static_cast<std::uint64_t>(i) * step);
                }
                s->portable.resize(s->r.portable_size_in_bytes());
                s->r.portable_serialize(s->portable);
                return s;
            };
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<serStateFrsr<Arm> *>(sv);
                auto roundtrip = TestBitmap64::portable_deserialize(s->portable);
                return roundtrip ? static_cast<int64_t>(roundtrip->size()) : -1;
            };
            e.teardown = [](void *sv) {
                delete static_cast<serStateFrsr<Arm> *>(sv);
            };
            e.ops_per_run = 1;
            e.inner_reps = 3;
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }

    }
};

template <class Arm>
struct synthetic_frsr_FrozenDeserialize_registrar {
    using TestBitmap64 = typename Arm::bitmap;
    static void run(std::size_t count, std::uint64_t step, std::string const &ptag) {
        // frsrFrozenDeserialize
        {
            Entry e;
            e.name = std::string("synthetic/") + Arm::label() + "FrozenDeserialize/" + ptag;
            e.description =
                "frsr frozen view construction over the native indexed "
                "frozen wire format.";
            e.setup = [count, step]() -> void * {
                auto *s = new serStateFrsr<Arm>;
                for (size_t i = 0; i < count; ++i) {
                    s->r.add(static_cast<std::uint64_t>(i) * step);
                }
                s->r.optimize_for_storage();
                s->r.shrink_to_fit();
                s->r.serialize_frozen_to_vm_vector(s->serialized);
                return s;
            };
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<serStateFrsr<Arm> *>(sv);
                auto view = TestBitmap64::frozen_view_from_vm_vector(s->serialized);
                return static_cast<int64_t>(view.size());
            };
            e.teardown = [](void *sv) {
                delete static_cast<serStateFrsr<Arm> *>(sv);
            };
            e.ops_per_run = 1;
            e.inner_reps = frozen_reps(count, step);
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }

    }
};

static void register_ser_deser() {
    for (size_t count : kCounts) {
        for (uint64_t step : kSteps) {
            std::string ptag = fmt_params(count, step);

            // r64PortableSerialize
            // ported from deps/croaring/benchmarks/benchmark.cpp:3866-3899
            {
                Entry e;
                e.name = "synthetic/r64PortableSerialize/" + ptag;
                e.description =
                    "synthetic_bench.cpp r64PortableSerialize: preload a "
                    "bitmap of `count` values at stride `step`, then time "
                    "one roaring64_bitmap_portable_serialize() call per "
                    "measured iteration into a preallocated buffer.";
                e.setup = [count, step]() -> void * {
                    auto *s = new serState;
                    s->r = roaring64_bitmap_create();
                    for (size_t i = 0; i < count; ++i)
                        roaring64_bitmap_add(s->r, i * step);
                    s->buf.resize(
                        roaring64_bitmap_portable_size_in_bytes(s->r));
                    return s;
                };
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<serState *>(sv);
                    return static_cast<int64_t>(
                        roaring64_bitmap_portable_serialize(s->r,
                                                            s->buf.data()));
                };
                e.teardown = [](void *sv) {
                    auto *s = static_cast<serState *>(sv);
                    roaring64_bitmap_free(s->r);
                    delete s;
                };
                e.ops_per_run = 1;
                e.inner_reps = 5;
                e.reusable_state = true;
                g_benchmarks.push_back(std::move(e));
            }

            // r64FrozenSerialize
            // ported from deps/croaring/benchmarks/benchmark.cpp:3900-3932
            {
                Entry e;
                e.name = "synthetic/r64FrozenSerialize/" + ptag;
                e.description =
                    "synthetic_bench.cpp r64FrozenSerialize: preload a "
                    "bitmap, run-optimise and shrink it, then time one "
                    "roaring64_bitmap_frozen_serialize() call per "
                    "iteration.";
                e.setup = [count, step]() -> void * {
                    auto *s = new serState;
                    s->r = roaring64_bitmap_create();
                    for (size_t i = 0; i < count; ++i)
                        roaring64_bitmap_add(s->r, i * step);
                    roaring64_bitmap_run_optimize(s->r);
                    roaring64_bitmap_shrink_to_fit(s->r);
                    s->buf.resize(roaring64_bitmap_frozen_size_in_bytes(s->r));
                    return s;
                };
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<serState *>(sv);
                    return static_cast<int64_t>(
                        roaring64_bitmap_frozen_serialize(s->r, s->buf.data()));
                };
                e.teardown = [](void *sv) {
                    auto *s = static_cast<serState *>(sv);
                    roaring64_bitmap_free(s->r);
                    delete s;
                };
                e.ops_per_run = 1;
                e.inner_reps = frozen_reps(count, step);
                e.reusable_state = true;
                g_benchmarks.push_back(std::move(e));
            }

            arms::for_each_frsr64<synthetic_frsr_PortableSerialize_registrar>(count, step, ptag);

            arms::for_each_frsr64<synthetic_frsr_FrozenSerialize_registrar>(count, step, ptag);

            // cppPortableSerialize
            // ported from deps/croaring/benchmarks/benchmark.cpp:3933-3963
            {
                Entry e;
                e.name = "synthetic/cppPortableSerialize/" + ptag;
                e.description =
                    "synthetic_bench.cpp cppPortableSerialize: "
                    "Roaring64Map.write(portable=true) into a preallocated "
                    "buffer.";
                e.setup = [count, step]() -> void * {
                    auto *s = new serStateCpp;
                    s->r = new Roaring64Map();
                    for (size_t i = 0; i < count; ++i) s->r->add(i * step);
                    s->size = s->r->getSizeInBytes(/*portable=*/true);
                    s->buf.resize(s->size);
                    return s;
                };
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<serStateCpp *>(sv);
                    return static_cast<int64_t>(
                        s->r->write(s->buf.data(), /*portable=*/true));
                };
                e.teardown = [](void *sv) {
                    auto *s = static_cast<serStateCpp *>(sv);
                    delete s->r;
                    delete s;
                };
                e.ops_per_run = 1;
                e.inner_reps = 5;
                e.reusable_state = true;
                g_benchmarks.push_back(std::move(e));
            }

            // cppFrozenSerialize
            // ported from deps/croaring/benchmarks/benchmark.cpp:3964-3994
            {
                Entry e;
                e.name = "synthetic/cppFrozenSerialize/" + ptag;
                e.description =
                    "synthetic_bench.cpp cppFrozenSerialize: "
                    "Roaring64Map.writeFrozen() into a 64-byte aligned "
                    "buffer.";
                e.setup = [count, step]() -> void * {
                    auto *s = new serStateCppFrozen;
                    s->r = new Roaring64Map();
                    for (size_t i = 0; i < count; ++i) s->r->add(i * step);
                    s->r->runOptimize();
                    s->r->shrinkToFit();
                    s->size = s->r->getFrozenSizeInBytes();
                    s->buf = static_cast<char *>(roaring_aligned_malloc(64, s->size));
                    return s;
                };
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<serStateCppFrozen *>(sv);
                    return static_cast<int64_t>(s->r->writeFrozen(s->buf));
                };
                e.teardown = [](void *sv) {
                    auto *s = static_cast<serStateCppFrozen *>(sv);
                    roaring_aligned_free(s->buf);
                    delete s->r;
                    delete s;
                };
                e.ops_per_run = 1;
                e.inner_reps = frozen_reps(count, step);
                e.reusable_state = true;
                g_benchmarks.push_back(std::move(e));
            }

            // r64PortableDeserialize
            // ported from deps/croaring/benchmarks/benchmark.cpp:3996-4033
            {
                Entry e;
                e.name = "synthetic/r64PortableDeserialize/" + ptag;
                e.description =
                    "synthetic_bench.cpp r64PortableDeserialize: preload "
                    "+ serialize to a buffer once in setup, then time "
                    "roaring64_bitmap_portable_deserialize_safe(buf, size) "
                    "+ free per iteration.";
                e.setup = [count, step]() -> void * {
                    auto *s = new serState;
                    s->r = roaring64_bitmap_create();
                    for (size_t i = 0; i < count; ++i)
                        roaring64_bitmap_add(s->r, i * step);
                    s->buf.resize(
                        roaring64_bitmap_portable_size_in_bytes(s->r));
                    roaring64_bitmap_portable_serialize(s->r, s->buf.data());
                    return s;
                };
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<serState *>(sv);
                    roaring64_bitmap_t *r2 =
                        roaring64_bitmap_portable_deserialize_safe(
                            s->buf.data(), s->buf.size());
                    int64_t ok = r2 ? 1 : 0;
                    if (r2) roaring64_bitmap_free(r2);
                    return ok;
                };
                e.teardown = [](void *sv) {
                    auto *s = static_cast<serState *>(sv);
                    roaring64_bitmap_free(s->r);
                    delete s;
                };
                e.ops_per_run = 1;
                e.inner_reps = 3;
                e.reusable_state = true;
                g_benchmarks.push_back(std::move(e));
            }

            // r64FrozenDeserialize
            // ported from deps/croaring/benchmarks/benchmark.cpp:4034-4074
            {
                Entry e;
                e.name = "synthetic/r64FrozenDeserialize/" + ptag;
                e.description =
                    "synthetic_bench.cpp r64FrozenDeserialize: setup "
                    "produces a 64-byte aligned frozen buffer; timed "
                    "region calls roaring64_bitmap_frozen_view() + free "
                    "per iteration (view construction + teardown, no "
                    "container copy).";
                e.setup = [count, step]() -> void * {
                    auto *s = new serStateFrozen;
                    s->r = roaring64_bitmap_create();
                    for (size_t i = 0; i < count; ++i)
                        roaring64_bitmap_add(s->r, i * step);
                    roaring64_bitmap_run_optimize(s->r);
                    roaring64_bitmap_shrink_to_fit(s->r);
                    s->size = roaring64_bitmap_frozen_size_in_bytes(s->r);
                    s->buf = static_cast<char *>(
                        roaring_aligned_malloc(64, s->size));
                    roaring64_bitmap_frozen_serialize(s->r, s->buf);
                    return s;
                };
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<serStateFrozen *>(sv);
                    roaring64_bitmap_t *r2 =
                        roaring64_bitmap_frozen_view(s->buf, s->size);
                    int64_t ok = r2 ? 1 : 0;
                    if (r2) roaring64_bitmap_free(r2);
                    return ok;
                };
                e.teardown = [](void *sv) {
                    auto *s = static_cast<serStateFrozen *>(sv);
                    roaring_aligned_free(s->buf);
                    roaring64_bitmap_free(s->r);
                    delete s;
                };
                e.ops_per_run = 1;
                e.inner_reps = frozen_reps(count, step);
                e.reusable_state = true;
                g_benchmarks.push_back(std::move(e));
            }

            arms::for_each_frsr64<synthetic_frsr_PortableDeserialize_registrar>(count, step, ptag);

            arms::for_each_frsr64<synthetic_frsr_FrozenDeserialize_registrar>(count, step, ptag);

            // cppPortableDeserialize
            // ported from deps/croaring/benchmarks/benchmark.cpp:4075-4107
            {
                Entry e;
                e.name = "synthetic/cppPortableDeserialize/" + ptag;
                e.description =
                    "synthetic_bench.cpp cppPortableDeserialize: "
                    "Roaring64Map::read() on a portable buffer prepared "
                    "once in setup.";
                e.setup = [count, step]() -> void * {
                    auto *s = new serStateCpp;
                    s->r = new Roaring64Map();
                    for (size_t i = 0; i < count; ++i) s->r->add(i * step);
                    s->size = s->r->getSizeInBytes(/*portable=*/true);
                    s->buf.resize(s->size);
                    s->r->write(s->buf.data(), /*portable=*/true);
                    return s;
                };
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<serStateCpp *>(sv);
                    Roaring64Map r2 =
                        Roaring64Map::read(s->buf.data(), /*portable=*/true);
                    return static_cast<int64_t>(r2.cardinality());
                };
                e.teardown = [](void *sv) {
                    auto *s = static_cast<serStateCpp *>(sv);
                    delete s->r;
                    delete s;
                };
                e.ops_per_run = 1;
                e.inner_reps = 3;
                e.reusable_state = true;
                g_benchmarks.push_back(std::move(e));
            }

            // cppFrozenDeserialize
            // ported from deps/croaring/benchmarks/benchmark.cpp:4108-4139
            {
                Entry e;
                e.name = "synthetic/cppFrozenDeserialize/" + ptag;
                e.description =
                    "synthetic_bench.cpp cppFrozenDeserialize: "
                    "Roaring64Map::frozenView() on a frozen buffer "
                    "prepared once in setup.";
                e.setup = [count, step]() -> void * {
                    auto *s = new serStateCppFrozen;
                    s->r = new Roaring64Map();
                    for (size_t i = 0; i < count; ++i) s->r->add(i * step);
                    s->r->runOptimize();
                    s->r->shrinkToFit();
                    s->size = s->r->getFrozenSizeInBytes();
                    s->buf = static_cast<char *>(roaring_aligned_malloc(64, s->size));
                    s->r->writeFrozen(s->buf);
                    return s;
                };
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<serStateCppFrozen *>(sv);
                    Roaring64Map r2 = Roaring64Map::frozenView(s->buf, s->size);
                    return static_cast<int64_t>(r2.cardinality());
                };
                e.teardown = [](void *sv) {
                    auto *s = static_cast<serStateCppFrozen *>(sv);
                    roaring_aligned_free(s->buf);
                    delete s->r;
                    delete s;
                };
                e.ops_per_run = 1;
                e.inner_reps = frozen_reps(count, step);
                e.reusable_state = true;
                g_benchmarks.push_back(std::move(e));
            }
        }
    }
}

#endif // FRSR_ROARING_HAS_CROARING

} // namespace synthetic
// ported from deps/croaring/benchmarks/benchmark.cpp:4144-4297

#if FRSR_ROARING_HAS_CROARING

namespace density_contains {

constexpr size_t kSyntheticCount = 10000;
constexpr uint32_t kSyntheticUniverse = 1u << 18;
constexpr uint32_t kSyntheticBlockSize = 1u << 16;
constexpr uint32_t kSyntheticBlockCount =
    kSyntheticUniverse / kSyntheticBlockSize;
constexpr size_t kWarmRepeats = 1000;
constexpr size_t kWarmBitmaps = kSyntheticCount / kWarmRepeats;

struct Data {
    std::vector<roaring_bitmap_t *> low;
    std::vector<roaring_bitmap_t *> mod;
    std::vector<roaring_bitmap_t *> high;
    std::vector<uint32_t> cold_queries;
    std::vector<uint32_t> cold_order;  // the order the cold bands visit the bitmaps in, the same for every arm
    std::vector<uint32_t> warm_queries;

    ~Data() {
        for (auto *b : low)  { roaring_bitmap_free(b); }
        for (auto *b : mod)  { roaring_bitmap_free(b); }
        for (auto *b : high) { roaring_bitmap_free(b); }
    }
};

// ported from deps/croaring/benchmarks/benchmark.cpp:4174-4196
static std::vector<roaring_bitmap_t *> build_bitmaps(double density,
                                                      uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::poisson_distribution<int> poisson(density * kSyntheticBlockSize);
    std::uniform_int_distribution<uint32_t> within_block(
        0, kSyntheticBlockSize - 1);
    std::vector<roaring_bitmap_t *> out(kSyntheticCount);
    for (size_t i = 0; i < kSyntheticCount; ++i) {
        out[i] = roaring_bitmap_create();
        for (uint32_t b = 0; b < kSyntheticBlockCount; ++b) {
            int n = poisson(rng);
            if (n < 0) n = 0;
            if (n > (int)kSyntheticBlockSize) n = (int)kSyntheticBlockSize;
            uint32_t base = b * kSyntheticBlockSize;
            for (int k = 0; k < n; ++k) {
                roaring_bitmap_add(out[i], base + within_block(rng));
            }

        }
        roaring_bitmap_run_optimize(out[i]);
        roaring_bitmap_shrink_to_fit(out[i]);
    }
    return out;
}

template <class Arm>
static std::vector<typename Arm::bitmap> clone_to_frsr(std::vector<roaring_bitmap_t *> const & src) {
    std::vector<typename Arm::bitmap> out;
    out.reserve(src.size());
    for (auto const * bm : src) {
        auto const card = static_cast<std::size_t>(roaring_bitmap_get_cardinality(bm));
        std::vector<std::uint32_t> values(card);
        roaring_bitmap_to_uint32_array(bm, values.data());
        out.emplace_back(values);
    }
    return out;
}

// Single shared dataset used by all entries in this namespace; built lazily
// on first setup() call, freed by release_data() after all scenarios run.
// ported from deps/croaring/benchmarks/benchmark.cpp:4198-4214
static Data *g_data = nullptr;

static Data *get_data() {
    if (g_data != nullptr) { return g_data; }
    g_data = new Data;
    g_data->low = build_bitmaps(0.001, 0xC0FFEE0001ULL);
    g_data->mod = build_bitmaps(0.01, 0xC0FFEE0002ULL);
    g_data->high = build_bitmaps(0.1, 0xC0FFEE0003ULL);
    std::mt19937_64 rng(0xDEADBEEFULL);
    std::uniform_int_distribution<uint32_t> dist(0, kSyntheticUniverse - 1);
    g_data->cold_queries.resize(kSyntheticCount);
    for (size_t i = 0; i < kSyntheticCount; ++i) { g_data->cold_queries[i] = dist(rng); }
    g_data->warm_queries.resize(kWarmRepeats);
    for (size_t i = 0; i < kWarmRepeats; ++i) { g_data->warm_queries[i] = dist(rng); }
    g_data->cold_order.resize(kSyntheticCount);
    std::iota(g_data->cold_order.begin(), g_data->cold_order.end(), 0U);
    std::shuffle(g_data->cold_order.begin(), g_data->cold_order.end(), rng);
    return g_data;
}

static std::vector<void (*)()> g_frsr_releasers;
static void release_data() {
    for (auto const release : g_frsr_releasers) { release(); }
    g_frsr_releasers.clear();
    delete g_data;
    g_data = nullptr;
}

// The warm bands probe with the one query stream shifted by a different amount on every pass over a bitmap, in every
// run: a stream repeated as it is would be a history of probes a branch predictor could learn.
[[nodiscard]] static std::uint32_t warm_query_shift(std::uint32_t const pass) { return pass * 2654435761U; }

enum class Density { Low, Mod, High };

// The CRoaring fixture for one density; the frsr arms clone from these same sets.
// ported from deps/croaring/benchmarks/benchmark.cpp:4217-4225
static const std::vector<roaring_bitmap_t *> &pick(Data *const d, Density const density) {
    switch (density) {
        case Density::Low: return d->low;
        case Density::Mod: return d->mod;
        default          : return d->high;
    }
}

// Both CRoaring arms probe the one shared fixture. A membership query copies
// nothing, so the arms differ only in the copy-on-write flag, which lives on the
// bitmap and is stamped here, in untimed setup.
template <class Arm>
static void *stamped_data() {
    auto *const d = get_data();
    for (auto *const set : { &d->low, &d->mod, &d->high }) {
        for (auto *const bm : *set) { roaring_bitmap_set_copy_on_write(bm, Arm::cow); }
    }
    return d;
}

// The frsr side of the shared dataset, one instance per arm, built lazily from
// the same CRoaring source sets so every arm probes identical bitmaps and the
// identical query stream.
template <class Arm>
struct FrsrData {
    Data *base{};
    std::vector<typename Arm::bitmap> low, mod, high;
    std::vector<typename Arm::bitmap> const &pick(Density const d) const {
        return d == Density::Low ? low : d == Density::Mod ? mod : high;
    }
};

template <class Arm>
static FrsrData<Arm> *get_frsr_data() {
    static FrsrData<Arm> *data = nullptr;
    if (data == nullptr) {
        data = new FrsrData<Arm>;
        data->base = get_data();
        data->low  = clone_to_frsr<Arm>(data->base->low);
        data->mod  = clone_to_frsr<Arm>(data->base->mod);
        data->high = clone_to_frsr<Arm>(data->base->high);
        g_frsr_releasers.push_back([] { delete data; data = nullptr; });
    }
    return data;
}

template <class Arm>
struct add_cold_frsr_registrar {
    static void run(const char *op, const char *density_label, Density const d) {
        Entry e;
        e.name = std::string("synthetic/") + Arm::label() + op;
        e.description =
            std::string(Arm::label()) + " variant of the ContainsCold band at " + density_label +
            " density over identical pre-generated bitmaps and query stream.";
        e.setup = []() -> void * { return get_frsr_data<Arm>(); };
        e.run = [d, pass = std::make_shared<std::uint32_t>(0U)](void *sv) -> int64_t {
            auto *fd = static_cast<FrsrData<Arm> *>(sv);
            auto const &bms = fd->pick(d);
            int64_t marker = 0;
            auto const shift = warm_query_shift(( *pass )++);
            for (size_t i = 0; i < kSyntheticCount; ++i) {
                marker += bms[fd->base->cold_order[i]].contains((fd->base->cold_queries[i] + shift) & (kSyntheticUniverse - 1)) ? 1 : 0;
            }
            return marker;
        };
        e.teardown = nullptr;
        e.ops_per_run = static_cast<int64_t>(kSyntheticCount);
        e.inner_reps = 1;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};

template <class Arm>
struct add_warm_frsr_registrar {
    static void run(const char *op, const char *density_label, Density const d) {
        Entry e;
        e.name = std::string("synthetic/") + Arm::label() + op;
        e.description =
            std::string(Arm::label()) + " variant of the ContainsWarm band at " + density_label +
            " density over identical pre-generated bitmaps and query stream.";
        e.setup = []() -> void * { return get_frsr_data<Arm>(); };
        e.run = [d, pass = std::make_shared<std::uint32_t>(0U)](void *sv) -> int64_t {
            auto *fd = static_cast<FrsrData<Arm> *>(sv);
            auto const &bms = fd->pick(d);
            int64_t marker = 0;
            for (size_t i = 0; i < kWarmBitmaps; ++i) {
                auto const &b = bms[i];
                auto const shift = warm_query_shift(( *pass )++);
                for (size_t r = 0; r < kWarmRepeats; ++r) {
                    marker += b.contains((fd->base->warm_queries[r] + shift) & (kSyntheticUniverse - 1)) ? 1 : 0;
                }
            }
            return marker;
        };
        e.teardown = nullptr;
        e.ops_per_run = static_cast<int64_t>(kWarmBitmaps * kWarmRepeats);
        e.inner_reps = 1;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};

// ported from deps/croaring/benchmarks/benchmark.cpp:4227-4254
template <class Arm>
struct add_cold_cpp_registrar {
    static void run(const char *op, const char *density_label, Density const d) {
        Entry e;
        e.name = std::string("synthetic/") + Arm::label() + op;
        e.description =
            std::string(Arm::label()) + ": 10,000 bitmaps over [0, 2^18) at " + density_label +
            " density (per-block cardinality drawn from Poisson(density*2^16), "
            "values placed uniformly within each 2^16 block). Cold variant: "
            "issues one uniformly-random membership query against each of the "
            "10,000 bitmaps in turn, visited in a fixed shuffled order (not the "
            "order they were allocated in) with a different query for every "
            "bitmap on every pass, so every probe touches a fresh bitmap and "
            "the previous one is evicted from cache before its next access. "
            "Reported cost is per query.";
        e.setup = []() -> void * { return stamped_data<Arm>(); };
        e.run = [d, pass = std::make_shared<std::uint32_t>(0U)](void *sv) -> int64_t {
            auto *data = static_cast<Data *>(sv);
            const auto &bms = pick(data, d);
            int64_t marker = 0;
            auto const shift = warm_query_shift(( *pass )++);
            for (size_t i = 0; i < kSyntheticCount; ++i) {
                marker += roaring_bitmap_contains(bms[data->cold_order[i]], (data->cold_queries[i] + shift) & (kSyntheticUniverse - 1));
            }
            return marker;
        };
        e.teardown = nullptr;
        e.ops_per_run = static_cast<int64_t>(kSyntheticCount);
        e.inner_reps = 1;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};

// ported from deps/croaring/benchmarks/benchmark.cpp:4256-4286
template <class Arm>
struct add_warm_cpp_registrar {
    static void run(const char *op, const char *density_label, Density const d) {
        Entry e;
        e.name = std::string("synthetic/") + Arm::label() + op;
        e.description =
            std::string(Arm::label()) + ": 10,000 bitmaps over [0, 2^18) at " + density_label +
            " density (per-block cardinality drawn from Poisson(density*2^16), "
            "values placed uniformly within each 2^16 block). Warm variant: "
            "probes the first 10 bitmaps 1,000 random times each, so every "
            "bitmap is fully cache-resident for all but the first probe. The "
            "total probe count (10,000) matches the cold variant, so per-query "
            "times are directly comparable.";
        e.setup = []() -> void * { return stamped_data<Arm>(); };
        e.run = [d, pass = std::make_shared<std::uint32_t>(0U)](void *sv) -> int64_t {
            auto *data = static_cast<Data *>(sv);
            const auto &bms = pick(data, d);
            int64_t marker = 0;
            for (size_t i = 0; i < kWarmBitmaps; ++i) {
                roaring_bitmap_t *b = bms[i];
                auto const shift = warm_query_shift(( *pass )++);
                for (size_t r = 0; r < kWarmRepeats; ++r) {
                    marker += roaring_bitmap_contains(b, (data->warm_queries[r] + shift) & (kSyntheticUniverse - 1));
                }
            }
            return marker;
        };
        e.teardown = nullptr;
        e.ops_per_run = static_cast<int64_t>(kWarmBitmaps * kWarmRepeats);
        e.inner_reps = 1;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};

// ported from deps/croaring/benchmarks/benchmark.cpp:4288-4297
static void register_benchmarks() {
    arms::for_each_croaring<add_cold_cpp_registrar>("ContainsColdLow", "low (0.001)", Density::Low);
    arms::for_each_croaring<add_cold_cpp_registrar>("ContainsColdMod", "moderate (0.01)", Density::Mod);
    arms::for_each_croaring<add_cold_cpp_registrar>("ContainsColdHigh", "high (0.1)", Density::High);
    arms::for_each_croaring<add_warm_cpp_registrar>("ContainsWarmLow", "low (0.001)", Density::Low);
    arms::for_each_croaring<add_warm_cpp_registrar>("ContainsWarmMod", "moderate (0.01)", Density::Mod);
    arms::for_each_croaring<add_warm_cpp_registrar>("ContainsWarmHigh", "high (0.1)", Density::High);
    arms::for_each_frsr<add_cold_frsr_registrar>("ContainsColdLow", "low (0.001)", Density::Low);
    arms::for_each_frsr<add_cold_frsr_registrar>("ContainsColdMod", "moderate (0.01)", Density::Mod);
    arms::for_each_frsr<add_cold_frsr_registrar>("ContainsColdHigh", "high (0.1)", Density::High);
    arms::for_each_frsr<add_warm_frsr_registrar>("ContainsWarmLow", "low (0.001)", Density::Low);
    arms::for_each_frsr<add_warm_frsr_registrar>("ContainsWarmMod", "moderate (0.01)", Density::Mod);
    arms::for_each_frsr<add_warm_frsr_registrar>("ContainsWarmHigh", "high (0.1)", Density::High);
    // Patch the last entry with a teardown that frees the shared dataset so its
    // ~96 MB of CRoaring bitmaps are returned to the allocator before the
    // set_ops scenarios (which allocate large working sets) begin.
    g_benchmarks.back().teardown = [](void *) { release_data(); };
}

} // namespace density_contains

// ========================================================================
// set_ops benchmark family
// Apples-to-apples comparison of set operations across all four backends:
//   frsr  = frsr::roaring::bitmap<uint32_t>
//   cpp   = CRoaring 32-bit C API (roaring_bitmap_t)
//   r64   = CRoaring 64-bit C API (roaring64_bitmap_t) with widened values
//   set   = std::set<uint64_t>
//
// [croaring-ref] deps/croaring/benchmarks/benchmark.cpp:SuccessiveOrBenchmark
// [croaring-ref] deps/croaring/benchmarks/benchmark.cpp:TotalUnion
// ========================================================================

namespace set_ops {

// Scenario dimensions:
//   count   ∈ {1'000, 100'000}
//   overlap ∈ {high (~75%), mid (~50%), low (~10%)}
//
// Bitmap A = [0, count)
// Bitmap B = [offset, offset + count)   where offset controls overlap:
//   high  → offset = count / 4          overlap ≈ 75 %
//   mid   → offset = count / 2          overlap ≈ 50 %
//   low   → offset = 9 * count / 10     overlap ≈ 10 %
//
// N-way union uses K=64 bitmaps, each shifted by count/K from the previous.

static constexpr std::size_t kCounts[]        = {1'000, 100'000};
static constexpr std::size_t kNWayFanout      = 64;
static constexpr int         kBinaryInnerReps = 20;
static constexpr int         kNWayInnerReps   = 5;

struct OverlapSpec {
    const char *label;   // "high"/"mid"/"low"
    // offset = count * num / den  (integer arithmetic, no FP)
    std::size_t num;
    std::size_t den;
};

static constexpr OverlapSpec kOverlaps[] = {
    { "high", 1, 4  },
    { "mid",  1, 2  },
    { "low",  9, 10 },
};

// ---- helper: bench name fragment ----
static std::string fmt_so(const char *lib, const char *op,
                           std::size_t count, const char *overlap) {
    char buf[128];
    snprintf(buf, sizeof(buf),
             "set_ops/%s%s/count=%zu/overlap=%s",
             lib, op, count, overlap);
    return buf;
}

// ========== frsr (32-bit) binary ops ==========

template <class Arm>
struct FrsrBinaryState {
    using TestBitmap32 = typename Arm::bitmap;
    TestBitmap32 a;
    TestBitmap32 b;
    TestBitmap32 scratch;
};

template <class Arm>
struct register_frsr_binary_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t count, std::size_t offset,
                                  const char *overlap) {
    // setup shared across the six frsr binary variants for this (count,overlap)
    auto make_state = [count, offset]() -> void * {
        auto *s = new FrsrBinaryState<Arm>;
        for (std::size_t i = 0; i < count; ++i) { std::ignore = s->a.add(static_cast<std::uint32_t>(i)); }
        for (std::size_t i = 0; i < count; ++i) { std::ignore = s->b.add(static_cast<std::uint32_t>(i + offset)); }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<FrsrBinaryState<Arm> *>(sv); };

    // frsr Union  (operator|)
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "Union", count, overlap);
        e.description = "frsr::roaring::bitmap<uint32_t> operator| (materialised union). "
                        "Checksum = result cardinality.";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrBinaryState<Arm> *>(sv);
            TestBitmap32 r = s->a | s->b;
            return static_cast<int64_t>(r.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // frsr Intersection  (operator&)
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "Intersection", count, overlap);
        e.description = "frsr::roaring::bitmap<uint32_t> operator& (materialised intersection).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrBinaryState<Arm> *>(sv);
            TestBitmap32 r = s->a & s->b;
            return static_cast<int64_t>(r.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // frsr Difference  (operator-)
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "Difference", count, overlap);
        e.description = "frsr::roaring::bitmap<uint32_t> operator- (materialised difference a\\b).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrBinaryState<Arm> *>(sv);
            TestBitmap32 r = s->a - s->b;
            return static_cast<int64_t>(r.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // frsr UnionInplace  (operator|=)
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "UnionInplace", count, overlap);
        e.description = "frsr::roaring::bitmap<uint32_t> operator|= (in-place union, copies a first).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrBinaryState<Arm> *>(sv);
            TestBitmap32 tmp = s->a;
            tmp |= s->b;
            return static_cast<int64_t>(tmp.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // frsr IntersectionInplace  (operator&=)
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "IntersectionInplace", count, overlap);
        e.description = "frsr::roaring::bitmap<uint32_t> operator&= (in-place intersection, copies a first).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrBinaryState<Arm> *>(sv);
            TestBitmap32 tmp = s->a;
            tmp &= s->b;
            return static_cast<int64_t>(tmp.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // frsr DifferenceInplace  (operator-=)
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "DifferenceInplace", count, overlap);
        e.description = "frsr::roaring::bitmap<uint32_t> operator-= (in-place difference, copies a first).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrBinaryState<Arm> *>(sv);
            TestBitmap32 tmp = s->a;
            tmp -= s->b;
            return static_cast<int64_t>(tmp.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // frsr SymmetricDifference  (operator^)
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "Xor", count, overlap);
        e.description = "frsr::roaring::bitmap<uint32_t> operator^ (materialised symmetric difference).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrBinaryState<Arm> *>(sv);
            TestBitmap32 r = s->a ^ s->b;
            return static_cast<int64_t>(r.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // frsr XorInplace  (operator^=)
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "XorInplace", count, overlap);
        e.description = "frsr::roaring::bitmap<uint32_t> operator^= (in-place symmetric difference, copies a first).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrBinaryState<Arm> *>(sv);
            TestBitmap32 tmp = s->a;
            tmp ^= s->b;
            return static_cast<int64_t>(tmp.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // frsr XorCardinality  (xor_cardinality — nothing materialised)
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "XorCardinality", count, overlap);
        e.description = "frsr::roaring::bitmap<uint32_t> xor_cardinality (size of the symmetric difference, no result built).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrBinaryState<Arm> *>(sv);
            return static_cast<int64_t>(s->a.xor_cardinality(s->b));
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // frsr UnionScratch  (union_into — allocation-free path)
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "UnionScratch", count, overlap);
        e.description = "frsr::roaring::bitmap<uint32_t> union_into(b, scratch) — "
                        "reuses scratch storage to avoid allocations per call. "
                        "frsr-only: no backend twin. "
                        "Checksum = result cardinality.";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrBinaryState<Arm> *>(sv);
            s->a.union_into(s->b, s->scratch);
            return static_cast<int64_t>(s->scratch.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
}};
template <class Arm> static void register_frsr_binary(std::size_t count, std::size_t offset,
                                  const char *overlap) { register_frsr_binary_registrar<Arm>::run(count, offset, overlap); }


// ========== cpp (CRoaring 32-bit C API) binary ops ==========

template <class Arm>
struct CppBinaryState {
    roaring_bitmap_t *a{};
    roaring_bitmap_t *b{};

    ~CppBinaryState() {
        roaring_bitmap_free(a);
        roaring_bitmap_free(b);
    }
};

template <class Arm>
struct register_cpp_binary_registrar {
    static void run(std::size_t count, std::size_t offset,
                                  const char *overlap) {
    auto make_state = [count, offset]() -> void * {
        auto *s = new CppBinaryState<Arm>;
        s->a = Arm::create();
        s->b = Arm::create();
        for (std::size_t i = 0; i < count; ++i) { roaring_bitmap_add(s->a, static_cast<uint32_t>(i)); }
        for (std::size_t i = 0; i < count; ++i) { roaring_bitmap_add(s->b, static_cast<uint32_t>(i + offset)); }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<CppBinaryState<Arm> *>(sv); };

    // cpp Union
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "Union", count, overlap);
        e.description = "CRoaring roaring_bitmap_or() (materialised union). Checksum = cardinality.";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s   = static_cast<CppBinaryState<Arm> *>(sv);
            auto *r   = roaring_bitmap_or(s->a, s->b);
            int64_t c = static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // cpp Intersection
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "Intersection", count, overlap);
        e.description = "CRoaring roaring_bitmap_and() (materialised intersection).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s   = static_cast<CppBinaryState<Arm> *>(sv);
            auto *r   = roaring_bitmap_and(s->a, s->b);
            int64_t c = static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // cpp Difference
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "Difference", count, overlap);
        e.description = "CRoaring roaring_bitmap_andnot() (materialised difference a\\b).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s   = static_cast<CppBinaryState<Arm> *>(sv);
            auto *r   = roaring_bitmap_andnot(s->a, s->b);
            int64_t c = static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // cpp UnionInplace
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "UnionInplace", count, overlap);
        e.description = "CRoaring roaring_bitmap_or_inplace() (copies a first, then |= b).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<CppBinaryState<Arm> *>(sv);
            auto *tmp = Arm::copy(s->a);
            roaring_bitmap_or_inplace(tmp, s->b);
            int64_t c = static_cast<int64_t>(roaring_bitmap_get_cardinality(tmp));
            roaring_bitmap_free(tmp);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // cpp IntersectionInplace
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "IntersectionInplace", count, overlap);
        e.description = "CRoaring roaring_bitmap_and_inplace() (copies a first, then &= b).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<CppBinaryState<Arm> *>(sv);
            auto *tmp = Arm::copy(s->a);
            roaring_bitmap_and_inplace(tmp, s->b);
            int64_t c = static_cast<int64_t>(roaring_bitmap_get_cardinality(tmp));
            roaring_bitmap_free(tmp);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // cpp DifferenceInplace
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "DifferenceInplace", count, overlap);
        e.description = "CRoaring roaring_bitmap_andnot_inplace() (copies a first, then -= b).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<CppBinaryState<Arm> *>(sv);
            auto *tmp = Arm::copy(s->a);
            roaring_bitmap_andnot_inplace(tmp, s->b);
            int64_t c = static_cast<int64_t>(roaring_bitmap_get_cardinality(tmp));
            roaring_bitmap_free(tmp);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
    // cpp Xor
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "Xor", count, overlap);
        e.description = "CRoaring roaring_bitmap_xor() (materialised symmetric difference). Checksum = cardinality.";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s   = static_cast<CppBinaryState<Arm> *>(sv);
            auto *r   = roaring_bitmap_xor(s->a, s->b);
            int64_t c = static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // cpp XorInplace
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "XorInplace", count, overlap);
        e.description = "CRoaring roaring_bitmap_xor_inplace() (copies a first, then ^= b).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<CppBinaryState<Arm> *>(sv);
            auto *tmp = Arm::copy(s->a);
            roaring_bitmap_xor_inplace(tmp, s->b);
            int64_t c = static_cast<int64_t>(roaring_bitmap_get_cardinality(tmp));
            roaring_bitmap_free(tmp);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // cpp XorCardinality
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "XorCardinality", count, overlap);
        e.description = "CRoaring roaring_bitmap_xor_cardinality() (size of the symmetric difference, no result built).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<CppBinaryState<Arm> *>(sv);
            return static_cast<int64_t>(roaring_bitmap_xor_cardinality(s->a, s->b));
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
}};
template <class Arm> static void register_cpp_binary(std::size_t count, std::size_t offset,
                                  const char *overlap) { register_cpp_binary_registrar<Arm>::run(count, offset, overlap); }


// ========== r64 (CRoaring 64-bit C API) binary ops ==========
// Values widened to uint64_t (same numeric range, just stored 64-bit).

struct R64BinaryState {
    roaring64_bitmap_t *a{};
    roaring64_bitmap_t *b{};

    ~R64BinaryState() {
        roaring64_bitmap_free(a);
        roaring64_bitmap_free(b);
    }
};

static void register_r64_binary(std::size_t count, std::size_t offset,
                                  const char *overlap) {
    auto make_state = [count, offset]() -> void * {
        auto *s = new R64BinaryState;
        s->a = roaring64_bitmap_create();
        s->b = roaring64_bitmap_create();
        for (std::size_t i = 0; i < count; ++i) { roaring64_bitmap_add(s->a, static_cast<uint64_t>(i)); }
        for (std::size_t i = 0; i < count; ++i) { roaring64_bitmap_add(s->b, static_cast<uint64_t>(i + offset)); }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<R64BinaryState *>(sv); };

    // r64 Union
    {
        Entry e;
        e.name        = fmt_so("r64", "Union", count, overlap);
        e.description = "CRoaring roaring64_bitmap_or() (materialised union, 64-bit).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s   = static_cast<R64BinaryState *>(sv);
            auto *r   = roaring64_bitmap_or(s->a, s->b);
            int64_t c = static_cast<int64_t>(roaring64_bitmap_get_cardinality(r));
            roaring64_bitmap_free(r);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // r64 Intersection
    {
        Entry e;
        e.name        = fmt_so("r64", "Intersection", count, overlap);
        e.description = "CRoaring roaring64_bitmap_and() (materialised intersection, 64-bit).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s   = static_cast<R64BinaryState *>(sv);
            auto *r   = roaring64_bitmap_and(s->a, s->b);
            int64_t c = static_cast<int64_t>(roaring64_bitmap_get_cardinality(r));
            roaring64_bitmap_free(r);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // r64 Difference
    {
        Entry e;
        e.name        = fmt_so("r64", "Difference", count, overlap);
        e.description = "CRoaring roaring64_bitmap_andnot() (materialised difference, 64-bit).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s   = static_cast<R64BinaryState *>(sv);
            auto *r   = roaring64_bitmap_andnot(s->a, s->b);
            int64_t c = static_cast<int64_t>(roaring64_bitmap_get_cardinality(r));
            roaring64_bitmap_free(r);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // r64 UnionInplace
    {
        Entry e;
        e.name        = fmt_so("r64", "UnionInplace", count, overlap);
        e.description = "CRoaring roaring64_bitmap_or_inplace() (copies a first, 64-bit).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s   = static_cast<R64BinaryState *>(sv);
            auto *tmp = roaring64_bitmap_copy(s->a);
            roaring64_bitmap_or_inplace(tmp, s->b);
            int64_t c = static_cast<int64_t>(roaring64_bitmap_get_cardinality(tmp));
            roaring64_bitmap_free(tmp);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // r64 IntersectionInplace
    {
        Entry e;
        e.name        = fmt_so("r64", "IntersectionInplace", count, overlap);
        e.description = "CRoaring roaring64_bitmap_and_inplace() (copies a first, 64-bit).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s   = static_cast<R64BinaryState *>(sv);
            auto *tmp = roaring64_bitmap_copy(s->a);
            roaring64_bitmap_and_inplace(tmp, s->b);
            int64_t c = static_cast<int64_t>(roaring64_bitmap_get_cardinality(tmp));
            roaring64_bitmap_free(tmp);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // r64 DifferenceInplace
    {
        Entry e;
        e.name        = fmt_so("r64", "DifferenceInplace", count, overlap);
        e.description = "CRoaring roaring64_bitmap_andnot_inplace() (copies a first, 64-bit).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s   = static_cast<R64BinaryState *>(sv);
            auto *tmp = roaring64_bitmap_copy(s->a);
            roaring64_bitmap_andnot_inplace(tmp, s->b);
            int64_t c = static_cast<int64_t>(roaring64_bitmap_get_cardinality(tmp));
            roaring64_bitmap_free(tmp);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // r64 Xor
    {
        Entry e;
        e.name        = fmt_so("r64", "Xor", count, overlap);
        e.description = "CRoaring roaring64_bitmap_xor() (materialised symmetric difference, 64-bit).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s   = static_cast<R64BinaryState *>(sv);
            auto *r   = roaring64_bitmap_xor(s->a, s->b);
            int64_t c = static_cast<int64_t>(roaring64_bitmap_get_cardinality(r));
            roaring64_bitmap_free(r);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // r64 XorInplace
    {
        Entry e;
        e.name        = fmt_so("r64", "XorInplace", count, overlap);
        e.description = "CRoaring roaring64_bitmap_xor_inplace() (copies a first, 64-bit).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s   = static_cast<R64BinaryState *>(sv);
            auto *tmp = roaring64_bitmap_copy(s->a);
            roaring64_bitmap_xor_inplace(tmp, s->b);
            int64_t c = static_cast<int64_t>(roaring64_bitmap_get_cardinality(tmp));
            roaring64_bitmap_free(tmp);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // r64 XorCardinality
    {
        Entry e;
        e.name        = fmt_so("r64", "XorCardinality", count, overlap);
        e.description = "CRoaring roaring64_bitmap_xor_cardinality() (64-bit, no result built).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<R64BinaryState *>(sv);
            return static_cast<int64_t>(roaring64_bitmap_xor_cardinality(s->a, s->b));
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
}

// ========== set (std::set<uint64_t>) binary ops ==========

struct SetBinaryState {
    std::set<uint64_t> a;
    std::set<uint64_t> b;
};

static void register_set_binary(std::size_t count, std::size_t offset,
                                  const char *overlap) {
    auto make_state = [count, offset]() -> void * {
        auto *s = new SetBinaryState;
        for (std::size_t i = 0; i < count; ++i) { s->a.insert(static_cast<uint64_t>(i)); }
        for (std::size_t i = 0; i < count; ++i) { s->b.insert(static_cast<uint64_t>(i + offset)); }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<SetBinaryState *>(sv); };

    // set Union
    {
        Entry e;
        e.name        = fmt_so("set", "Union", count, overlap);
        e.description = "std::set<uint64_t> std::set_union into a temporary vector; checksum = result size.";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<SetBinaryState *>(sv);
            std::vector<uint64_t> out;
            out.reserve(s->a.size() + s->b.size());
            std::set_union(s->a.begin(), s->a.end(),
                           s->b.begin(), s->b.end(),
                           std::back_inserter(out));
            return static_cast<int64_t>(out.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // set Intersection
    {
        Entry e;
        e.name        = fmt_so("set", "Intersection", count, overlap);
        e.description = "std::set<uint64_t> std::set_intersection into a temporary vector.";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<SetBinaryState *>(sv);
            std::vector<uint64_t> out;
            out.reserve(std::min(s->a.size(), s->b.size()));
            std::set_intersection(s->a.begin(), s->a.end(),
                                  s->b.begin(), s->b.end(),
                                  std::back_inserter(out));
            return static_cast<int64_t>(out.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // set Difference
    {
        Entry e;
        e.name        = fmt_so("set", "Difference", count, overlap);
        e.description = "std::set<uint64_t> std::set_difference (a\\b) into a temporary vector.";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<SetBinaryState *>(sv);
            std::vector<uint64_t> out;
            out.reserve(s->a.size());
            std::set_difference(s->a.begin(), s->a.end(),
                                s->b.begin(), s->b.end(),
                                std::back_inserter(out));
            return static_cast<int64_t>(out.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // set UnionInplace
    {
        Entry e;
        e.name        = fmt_so("set", "UnionInplace", count, overlap);
        e.description = "std::set<uint64_t> copy a, then insert all of b (in-place union analogue).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<SetBinaryState *>(sv);
            std::set<uint64_t> tmp = s->a;
            tmp.insert(s->b.begin(), s->b.end());
            return static_cast<int64_t>(tmp.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // set IntersectionInplace
    {
        Entry e;
        e.name        = fmt_so("set", "IntersectionInplace", count, overlap);
        e.description = "std::set<uint64_t> copy a, erase elements not in b (in-place intersection analogue).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<SetBinaryState *>(sv);
            std::set<uint64_t> tmp = s->a;
            for (auto it = tmp.begin(); it != tmp.end(); ) {
                if (s->b.find(*it) == s->b.end()) {
                    it = tmp.erase(it);
                } else {
                    ++it;
                }
            }
            return static_cast<int64_t>(tmp.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // set DifferenceInplace
    {
        Entry e;
        e.name        = fmt_so("set", "DifferenceInplace", count, overlap);
        e.description = "std::set<uint64_t> copy a, erase all elements of b (in-place difference analogue).";
        e.setup    = make_state;
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<SetBinaryState *>(sv);
            std::set<uint64_t> tmp = s->a;
            for (auto const &v : s->b) { tmp.erase(v); }
            return static_cast<int64_t>(tmp.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
}

// ========== N-way UnionMany ==========

template <class Arm>
struct FrsrNWayState {
    using TestBitmap32 = typename Arm::bitmap;
    std::vector<TestBitmap32>       bitmaps;
    std::vector<TestBitmap32 const *> ptrs;
    TestBitmap32                    accumulator;
};

template <class Arm>
struct CppNWayState {
    std::vector<roaring_bitmap_t *> bitmaps;
    std::vector<roaring_bitmap_t const *> ptrs;

    ~CppNWayState() {
        for (auto *b : bitmaps) { roaring_bitmap_free(b); }
    }
};

struct R64NWayState {
    std::vector<roaring64_bitmap_t *> bitmaps;

    ~R64NWayState() {
        for (auto *b : bitmaps) { roaring64_bitmap_free(b); }
    }
};

struct SetNWayState {
    std::vector<std::set<uint64_t>> bitmaps;
};

template <class Arm>
struct register_nway_union_frsr_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t count) {
    char name_buf[64];
    snprintf(name_buf, sizeof(name_buf), "count=%zu", count);
    std::string ptag(name_buf);

    // Each bitmap k covers [k*shift, k*shift + count) where shift = count/K.
    // That gives moderate pairwise overlap (~(K-1)/K unique total = ~(1-1/K)*count*K).
    std::size_t const shift = std::max(std::size_t{1}, count / kNWayFanout);

    // frsr UnionMany  (or_many_in_place)
    {
        Entry e;
        e.name        = std::string("set_ops/") + Arm::label() + "UnionMany/" + ptag;
        e.description = "frsr::roaring::bitmap<uint32_t> or_many_in_place() over K=64 operands. "
                        "[croaring-ref] deps/croaring/benchmarks/benchmark.cpp:TotalUnion";
        e.setup    = [count, shift]() -> void * {
            auto *s = new FrsrNWayState<Arm>;
            s->bitmaps.resize(kNWayFanout);
            s->ptrs.resize(kNWayFanout);
            for (std::size_t k = 0; k < kNWayFanout; ++k) {
                for (std::size_t i = 0; i < count; ++i) {
                    std::ignore = s->bitmaps[k].add(static_cast<std::uint32_t>(k * shift + i));
                }
                s->ptrs[k] = &s->bitmaps[k];
            }
            return s;
        };
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrNWayState<Arm> *>(sv);
            s->accumulator = TestBitmap32{};
            s->accumulator.or_many_in_place({ s->ptrs.data(), s->ptrs.size() });
            return static_cast<int64_t>(s->accumulator.size());
        };
        e.teardown      = [](void *sv) { delete static_cast<FrsrNWayState<Arm> *>(sv); };
        e.ops_per_run   = static_cast<int64_t>(kNWayFanout);
        e.inner_reps    = kNWayInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    }
};

template <class Arm>
struct register_nway_union_cpp_registrar {
    static void run(std::size_t count) {
    char name_buf[64];
    snprintf(name_buf, sizeof(name_buf), "count=%zu", count);
    std::string ptag(name_buf);

    // Each bitmap k covers [k*shift, k*shift + count) where shift = count/K.
    // That gives moderate pairwise overlap (~(K-1)/K unique total = ~(1-1/K)*count*K).
    std::size_t const shift = std::max(std::size_t{1}, count / kNWayFanout);


    // cpp UnionMany  (roaring_bitmap_or_many)
    {
        Entry e;
        e.name        = std::string("set_ops/") + Arm::label() + "UnionMany/" + ptag;
        e.description = "CRoaring roaring_bitmap_or_many() over K=64 operands. "
                        "[croaring-ref] deps/croaring/benchmarks/benchmark.cpp:TotalUnion";
        e.setup    = [count, shift]() -> void * {
            auto *s = new CppNWayState<Arm>;
            s->bitmaps.resize(kNWayFanout);
            s->ptrs.resize(kNWayFanout);
            for (std::size_t k = 0; k < kNWayFanout; ++k) {
                s->bitmaps[k] = Arm::create();
                for (std::size_t i = 0; i < count; ++i) {
                    roaring_bitmap_add(s->bitmaps[k], static_cast<uint32_t>(k * shift + i));
                }
                s->ptrs[k] = s->bitmaps[k];
            }
            return s;
        };
        e.run      = [](void *sv) -> int64_t {
            auto *s   = static_cast<CppNWayState<Arm> *>(sv);
            auto *r   = roaring_bitmap_or_many(kNWayFanout, s->ptrs.data());
            int64_t c = static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
            return c;
        };
        e.teardown      = [](void *sv) { delete static_cast<CppNWayState<Arm> *>(sv); };
        e.ops_per_run   = static_cast<int64_t>(kNWayFanout);
        e.inner_reps    = kNWayInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    }
};

static void register_nway_union(std::size_t count) {
    char name_buf[64];
    snprintf(name_buf, sizeof(name_buf), "count=%zu", count);
    std::string ptag(name_buf);

    // Each bitmap k covers [k*shift, k*shift + count) where shift = count/K.
    // That gives moderate pairwise overlap (~(K-1)/K unique total = ~(1-1/K)*count*K).
    std::size_t const shift = std::max(std::size_t{1}, count / kNWayFanout);

    arms::for_each_frsr<register_nway_union_frsr_registrar>(count);

#if FRSR_ROARING_HAS_CROARING
    arms::for_each_croaring<register_nway_union_cpp_registrar>(count);
#endif

    // r64 UnionMany  (successive roaring64_bitmap_or_inplace — no or_many in r64 API)
    {
        Entry e;
        e.name        = "set_ops/r64" "UnionMany/" + ptag;
        e.description = "CRoaring 64-bit: successive roaring64_bitmap_or_inplace() over K=64 operands "
                        "(r64 has no or_many equivalent). "
                        "[croaring-ref] deps/croaring/benchmarks/benchmark.cpp:SuccessiveOrBenchmark";
        e.setup    = [count, shift]() -> void * {
            auto *s = new R64NWayState;
            s->bitmaps.resize(kNWayFanout);
            for (std::size_t k = 0; k < kNWayFanout; ++k) {
                s->bitmaps[k] = roaring64_bitmap_create();
                for (std::size_t i = 0; i < count; ++i) {
                    roaring64_bitmap_add(s->bitmaps[k], static_cast<uint64_t>(k * shift + i));
                }
            }
            return s;
        };
        e.run      = [](void *sv) -> int64_t {
            auto *s   = static_cast<R64NWayState *>(sv);
            auto *acc = roaring64_bitmap_copy(s->bitmaps[0]);
            for (std::size_t k = 1; k < kNWayFanout; ++k) {
                roaring64_bitmap_or_inplace(acc, s->bitmaps[k]);
            }
            int64_t c = static_cast<int64_t>(roaring64_bitmap_get_cardinality(acc));
            roaring64_bitmap_free(acc);
            return c;
        };
        e.teardown      = [](void *sv) { delete static_cast<R64NWayState *>(sv); };
        e.ops_per_run   = static_cast<int64_t>(kNWayFanout);
        e.inner_reps    = kNWayInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }

    // set UnionMany  (std::set fold)
    {
        Entry e;
        e.name        = "set_ops/set" "UnionMany/" + ptag;
        e.description = "std::set<uint64_t>: fold K=64 sets via insert-range (union-all). "
                        "[croaring-ref] deps/croaring/benchmarks/benchmark.cpp:SuccessiveOrBenchmark";
        e.setup    = [count, shift]() -> void * {
            auto *s = new SetNWayState;
            s->bitmaps.resize(kNWayFanout);
            for (std::size_t k = 0; k < kNWayFanout; ++k) {
                for (std::size_t i = 0; i < count; ++i) {
                    s->bitmaps[k].insert(static_cast<uint64_t>(k * shift + i));
                }
            }
            return s;
        };
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<SetNWayState *>(sv);
            std::set<uint64_t> acc = s->bitmaps[0];
            for (std::size_t k = 1; k < kNWayFanout; ++k) {
                acc.insert(s->bitmaps[k].begin(), s->bitmaps[k].end());
            }
            return static_cast<int64_t>(acc.size());
        };
        e.teardown      = [](void *sv) { delete static_cast<SetNWayState *>(sv); };
        e.ops_per_run   = static_cast<int64_t>(kNWayFanout);
        e.inner_reps    = kNWayInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
}

// ========== sparse (many-chunk) variants ==========
//
// The dense scenarios above use contiguous value ranges, which collapse to a handful of
// bitset chunks — so they never exercise the many-chunk key-merge walk (the AoS-vs-SoA
// lever) nor the per-chunk dispatch over many small containers. These sparse variants
// spread each operand's `count` values kSparsePerChunk-per-chunk across many chunks (each
// a small ARRAY container), which is the regime that matches a downstream engine's real
// (sparse) index data and the only regime where the SoA `keys[]` walk can show a win.

static constexpr std::size_t kSparsePerChunk = 4;

// value at logical index `i` for an operand whose chunk range starts at `chunk_base`.
static inline std::uint32_t sparse_value(std::size_t chunk_base, std::size_t i) {
    std::size_t const chunk = chunk_base + i / kSparsePerChunk;
    std::size_t const low   = i % kSparsePerChunk;
    return static_cast<std::uint32_t>(chunk * std::size_t{ 65536 } + low);
}

template <class Arm>
struct register_frsr_binary_sparse_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t count, std::size_t b_chunk_offset) {
    auto make_state = [count, b_chunk_offset]() -> void * {
        auto *s = new FrsrBinaryState<Arm>;
        for (std::size_t i = 0; i < count; ++i) { std::ignore = s->a.add(sparse_value(0,             i)); }
        for (std::size_t i = 0; i < count; ++i) { std::ignore = s->b.add(sparse_value(b_chunk_offset, i)); }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<FrsrBinaryState<Arm> *>(sv); };

    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "Union", count, "sparse");
        e.description  = "frsr::roaring::bitmap<uint32_t> operator| over many small array chunks.";
        e.setup        = make_state;
        e.run          = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrBinaryState<Arm> *>(sv);
            TestBitmap32 r = s->a | s->b;
            return static_cast<int64_t>(r.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "Intersection", count, "sparse");
        e.description  = "frsr::roaring::bitmap<uint32_t> operator& over many small array chunks.";
        e.setup        = make_state;
        e.run          = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrBinaryState<Arm> *>(sv);
            TestBitmap32 r = s->a & s->b;
            return static_cast<int64_t>(r.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "Difference", count, "sparse");
        e.description  = "frsr::roaring::bitmap<uint32_t> operator- over many small array chunks.";
        e.setup        = make_state;
        e.run          = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrBinaryState<Arm> *>(sv);
            TestBitmap32 r = s->a - s->b;
            return static_cast<int64_t>(r.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "DifferenceInplace", count, "sparse");
        e.description  = "frsr::roaring::bitmap<uint32_t> operator-= over many small array chunks (copies a first).";
        e.setup        = make_state;
        e.run          = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrBinaryState<Arm> *>(sv);
            TestBitmap32 tmp = s->a;
            tmp -= s->b;
            return static_cast<int64_t>(tmp.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "Xor", count, "sparse");
        e.description  = "frsr::roaring::bitmap<uint32_t> operator^ over many small array chunks.";
        e.setup        = make_state;
        e.run          = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrBinaryState<Arm> *>(sv);
            TestBitmap32 r = s->a ^ s->b;
            return static_cast<int64_t>(r.size());
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
}};
template <class Arm> static void register_frsr_binary_sparse(std::size_t count, std::size_t b_chunk_offset) { register_frsr_binary_sparse_registrar<Arm>::run(count, b_chunk_offset); }


template <class Arm>
struct register_cpp_binary_sparse_registrar {
    static void run(std::size_t count, std::size_t b_chunk_offset) {
    auto make_state = [count, b_chunk_offset]() -> void * {
        auto *s = new CppBinaryState<Arm>;
        s->a = Arm::create();
        s->b = Arm::create();
        for (std::size_t i = 0; i < count; ++i) { roaring_bitmap_add(s->a, sparse_value(0,             i)); }
        for (std::size_t i = 0; i < count; ++i) { roaring_bitmap_add(s->b, sparse_value(b_chunk_offset, i)); }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<CppBinaryState<Arm> *>(sv); };

    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "Union", count, "sparse");
        e.description  = "CRoaring roaring_bitmap_or() over many small array containers.";
        e.setup        = make_state;
        e.run          = [](void *sv) -> int64_t {
            auto *s   = static_cast<CppBinaryState<Arm> *>(sv);
            auto *r   = roaring_bitmap_or(s->a, s->b);
            int64_t c = static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "Intersection", count, "sparse");
        e.description  = "CRoaring roaring_bitmap_and() over many small array containers.";
        e.setup        = make_state;
        e.run          = [](void *sv) -> int64_t {
            auto *s   = static_cast<CppBinaryState<Arm> *>(sv);
            auto *r   = roaring_bitmap_and(s->a, s->b);
            int64_t c = static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "Difference", count, "sparse");
        e.description  = "CRoaring roaring_bitmap_andnot() over many small array containers.";
        e.setup        = make_state;
        e.run          = [](void *sv) -> int64_t {
            auto *s   = static_cast<CppBinaryState<Arm> *>(sv);
            auto *r   = roaring_bitmap_andnot(s->a, s->b);
            int64_t c = static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "DifferenceInplace", count, "sparse");
        e.description  = "CRoaring roaring_bitmap_andnot_inplace() over many small array containers (copies a first).";
        e.setup        = make_state;
        e.run          = [](void *sv) -> int64_t {
            auto *s = static_cast<CppBinaryState<Arm> *>(sv);
            auto *r = Arm::copy(s->a);
            roaring_bitmap_andnot_inplace(r, s->b);
            int64_t c = static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
    {
        Entry e;
        e.name        = fmt_so(Arm::label(), "Xor", count, "sparse");
        e.description  = "CRoaring roaring_bitmap_xor() over many small array containers.";
        e.setup        = make_state;
        e.run          = [](void *sv) -> int64_t {
            auto *s = static_cast<CppBinaryState<Arm> *>(sv);
            auto *r = roaring_bitmap_xor(s->a, s->b);
            int64_t c = static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
            return c;
        };
        e.teardown      = free_state;
        e.ops_per_run   = 1;
        e.inner_reps    = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
}};
template <class Arm> static void register_cpp_binary_sparse(std::size_t count, std::size_t b_chunk_offset) { register_cpp_binary_sparse_registrar<Arm>::run(count, b_chunk_offset); }


template <class Arm>
struct register_nway_union_sparse_frsr_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t count) {
    char name_buf[64];
    snprintf(name_buf, sizeof(name_buf), "count=%zu", count);
    std::string ptag(name_buf);

    // Each operand k covers nchunks chunks starting at chunk k*chunk_shift, kSparsePerChunk
    // values per chunk — so the K=64 folds interleave across thousands of small array chunks.
    std::size_t const nchunks     = std::max(std::size_t{ 1 }, count / kSparsePerChunk);
    std::size_t const chunk_shift = std::max(std::size_t{ 1 }, nchunks / kNWayFanout);

    {
        Entry e;
        e.name        = std::string("set_ops/") + Arm::label() + "UnionManySparse/" + ptag;
        e.description = "frsr::roaring::bitmap<uint32_t> or_many_in_place() over K=64 sparse "
                        "(many small array chunk) operands.";
        e.setup    = [count, chunk_shift]() -> void * {
            auto *s = new FrsrNWayState<Arm>;
            s->bitmaps.resize(kNWayFanout);
            s->ptrs.resize(kNWayFanout);
            for (std::size_t k = 0; k < kNWayFanout; ++k) {
                for (std::size_t i = 0; i < count; ++i) {
                    std::ignore = s->bitmaps[k].add(sparse_value(k * chunk_shift, i));
                }
                s->ptrs[k] = &s->bitmaps[k];
            }
            return s;
        };
        e.run      = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrNWayState<Arm> *>(sv);
            s->accumulator = TestBitmap32{};
            s->accumulator.or_many_in_place({ s->ptrs.data(), s->ptrs.size() });
            return static_cast<int64_t>(s->accumulator.size());
        };
        e.teardown      = [](void *sv) { delete static_cast<FrsrNWayState<Arm> *>(sv); };
        e.ops_per_run   = static_cast<int64_t>(kNWayFanout);
        e.inner_reps    = kNWayInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
    }
};

template <class Arm>
struct register_nway_union_sparse_cpp_registrar {
    static void run(std::size_t count) {
    char name_buf[64];
    snprintf(name_buf, sizeof(name_buf), "count=%zu", count);
    std::string ptag(name_buf);

    // Each operand k covers nchunks chunks starting at chunk k*chunk_shift, kSparsePerChunk
    // values per chunk — so the K=64 folds interleave across thousands of small array chunks.
    std::size_t const nchunks     = std::max(std::size_t{ 1 }, count / kSparsePerChunk);
    std::size_t const chunk_shift = std::max(std::size_t{ 1 }, nchunks / kNWayFanout);


    {
        Entry e;
        e.name        = std::string("set_ops/") + Arm::label() + "UnionManySparse/" + ptag;
        e.description = "CRoaring roaring_bitmap_or_many() over K=64 sparse operands.";
        e.setup    = [count, chunk_shift]() -> void * {
            auto *s = new CppNWayState<Arm>;
            s->bitmaps.resize(kNWayFanout);
            s->ptrs.resize(kNWayFanout);
            for (std::size_t k = 0; k < kNWayFanout; ++k) {
                s->bitmaps[k] = Arm::create();
                for (std::size_t i = 0; i < count; ++i) {
                    roaring_bitmap_add(s->bitmaps[k], sparse_value(k * chunk_shift, i));
                }
                s->ptrs[k] = s->bitmaps[k];
            }
            return s;
        };
        e.run      = [](void *sv) -> int64_t {
            auto *s   = static_cast<CppNWayState<Arm> *>(sv);
            auto *r   = roaring_bitmap_or_many(kNWayFanout, s->ptrs.data());
            int64_t c = static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
            return c;
        };
        e.teardown      = [](void *sv) { delete static_cast<CppNWayState<Arm> *>(sv); };
        e.ops_per_run   = static_cast<int64_t>(kNWayFanout);
        e.inner_reps    = kNWayInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
    }
};

static void register_nway_union_sparse(std::size_t count) {
    char name_buf[64];
    snprintf(name_buf, sizeof(name_buf), "count=%zu", count);
    std::string ptag(name_buf);

    // Each operand k covers nchunks chunks starting at chunk k*chunk_shift, kSparsePerChunk
    // values per chunk — so the K=64 folds interleave across thousands of small array chunks.
    std::size_t const nchunks     = std::max(std::size_t{ 1 }, count / kSparsePerChunk);
    std::size_t const chunk_shift = std::max(std::size_t{ 1 }, nchunks / kNWayFanout);

    arms::for_each_frsr<register_nway_union_sparse_frsr_registrar>(count);

#if FRSR_ROARING_HAS_CROARING
    arms::for_each_croaring<register_nway_union_sparse_cpp_registrar>(count);
#endif

}

// ---- OrManySparse: the union of many sparse bitmaps that stays sparse ----------
// `count` bitmaps, each with 5 random values in each of 1024 chunks: the union holds about 5 * count values per
// chunk (200 to 4000), so each of its containers is accumulated as a bitset and turned back into an array at the
// end, the conversion the kernel BitsetToArray bands time alone.
// OrManySingle: `count` bitmaps of one random value each, all in one chunk or spread over `chunks`: next to nothing
// to merge per operand, so what an operand costs whatever it holds.
static constexpr std::uint32_t kOrManySparseChunks{ 1024 };
static constexpr std::size_t   kOrManySparsePer   { 5 };

struct OrManySparseShape {
    std::size_t   count;
    std::uint32_t single_chunks{ 0 };   // 0: OrManySparse
};

static std::vector<std::vector<std::uint32_t>> or_many_sparse_values(OrManySparseShape const shape) {
    std::mt19937_64 rng{ 0x0E3A + shape.count };
    std::vector<std::vector<std::uint32_t>> bitmaps(shape.count);
    for (auto &values : bitmaps) {
        if (shape.single_chunks != 0) {
            values.emplace_back(static_cast<std::uint32_t>(rng() % (std::uint64_t{ shape.single_chunks } << 16)));
            continue;
        }
        for (std::uint32_t chunk = 0; chunk < kOrManySparseChunks; ++chunk) {
            for (std::size_t j = 0; j < kOrManySparsePer; ++j) {
                values.emplace_back((chunk << 16) | static_cast<std::uint32_t>(rng() & 0xFFFF));
            }
        }
    }
    return bitmaps;
}

static std::string or_many_sparse_name(char const *const label, OrManySparseShape const shape) {
    auto const count{ "/count=" + std::to_string(shape.count) };
    return std::string("set_ops/") + label + (shape.single_chunks != 0
        ? "OrManySingle" + count + "/chunks=" + std::to_string(shape.single_chunks)
        : "OrManySparse" + count + "/per="    + std::to_string(kOrManySparsePer));
}

static std::string or_many_sparse_description(char const *const call, OrManySparseShape const shape) {
    return std::string(call) + " over `count` bitmaps of " + (shape.single_chunks != 0
        ? "one random value in one of `chunks` chunks."
        : "5 random values in each of 1024 chunks. [croaring-ref] deps/croaring/microbenchmarks/bitset_to_array_bench.cpp:OrMany");
}

template <class Arm>
struct register_frsr_or_many_sparse_registrar {
    static void run(OrManySparseShape const shape) {
        Entry e;
        e.name        = or_many_sparse_name(Arm::label(), shape);
        e.description = or_many_sparse_description("frsr::roaring::bitmap<uint32_t> or_many_in_place() into an empty bitmap", shape);
        e.setup = [shape]() -> void * {
            auto *s = new FrsrNWayState<Arm>;
            for (auto const &values : or_many_sparse_values(shape)) { s->bitmaps.emplace_back().add_many(values); }
            for (auto const &bm : s->bitmaps) { s->ptrs.emplace_back(&bm); }
            return s;
        };
        e.run = [](void *sv) -> int64_t {
            auto *s = static_cast<FrsrNWayState<Arm> *>(sv);
            s->accumulator = typename Arm::bitmap{};
            s->accumulator.or_many_in_place({ s->ptrs.data(), s->ptrs.size() });
            return static_cast<int64_t>(s->accumulator.size());
        };
        e.teardown       = [](void *sv) { delete static_cast<FrsrNWayState<Arm> *>(sv); };
        e.ops_per_run    = static_cast<int64_t>(shape.count);
        e.inner_reps     = 1;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};

#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct register_cpp_or_many_sparse_registrar {
    static void run(OrManySparseShape const shape) {
        Entry e;
        e.name        = or_many_sparse_name(Arm::label(), shape);
        e.description = or_many_sparse_description("CRoaring roaring_bitmap_or_many()", shape);
        e.setup = [shape]() -> void * {
            auto *s = new CppNWayState<Arm>;
            for (auto const &values : or_many_sparse_values(shape)) {
                auto *const bm{ s->bitmaps.emplace_back(Arm::create()) };
                roaring_bitmap_add_many(bm, values.size(), values.data());
                s->ptrs.emplace_back(bm);
            }
            return s;
        };
        e.run = [](void *sv) -> int64_t {
            auto *s   = static_cast<CppNWayState<Arm> *>(sv);
            auto *r   = roaring_bitmap_or_many(s->ptrs.size(), s->ptrs.data());
            int64_t c = static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
            return c;
        };
        e.teardown       = [](void *sv) { delete static_cast<CppNWayState<Arm> *>(sv); };
        e.ops_per_run    = static_cast<int64_t>(shape.count);
        e.inner_reps     = 1;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};
#endif

// ========================================================================
// Run-heavy repeated intersection
//
// The Union/Intersection/Difference families above build each operand from a
// SINGLE contiguous add() range, which collapses to exactly one run per
// operand — never exercising the run-container merge (intersect_run_run)
// under realistic call volume. That gap is precisely what let a regression
// (container_handle::payload_data_raw() re-deriving the spilled payload
// pointer through std::launder on every `.runs[i]` index, instead of once
// before the loop) slip past this suite while still causing a large
// regression on multiple downstream workloads — real workloads intersect
// run-encoded, interval-like sets at high call volume, not once per
// benchmark iteration.
//
// This family rebuilds each operand from kRunHeavyNumRuns DISJOINT closed
// ranges (moderate run count, matching the finding), forces run-container
// encoding via optimize()/run_optimize(), and calls intersect() `count` times
// in a tight loop inside a single timed run() — i.e. `count` is the repeated
// small-intersect call volume, not an operand cardinality. B's ranges are
// offset by half the run LENGTH so each of B's runs overlaps the
// corresponding run of A by half its length (~50% overlap): the merge walk
// does real work instead of a trivial all-hit/all-miss short-circuit.
// ========================================================================

static constexpr std::size_t kRunHeavyNumRuns   = 1000;
static constexpr std::size_t kRunHeavyRunLength = 30;
static constexpr std::size_t kRunHeavyStride    = 60;
static constexpr int         kRunHeavyInnerReps = 5;

template <class BM>
static void add_run_heavy_ranges_frsr(BM &bitmap, std::size_t start_offset) {
    for (std::size_t run = 0; run < kRunHeavyNumRuns; ++run) {
        auto const begin = static_cast<std::uint32_t>(start_offset + run * kRunHeavyStride);
        auto const end   = static_cast<std::uint32_t>(begin + kRunHeavyRunLength - 1);
        bitmap.add_closed_range(begin, end);
    }
}

static void add_run_heavy_ranges_cpp(roaring_bitmap_t *bitmap, std::size_t start_offset) {
    for (std::size_t run = 0; run < kRunHeavyNumRuns; ++run) {
        auto const begin = static_cast<std::uint32_t>(start_offset + run * kRunHeavyStride);
        auto const end   = static_cast<std::uint32_t>(begin + kRunHeavyRunLength - 1);
        roaring_bitmap_add_range_closed(bitmap, begin, end);
    }
}

template <class Arm>
struct FrsrRunHeavyState {
    using TestBitmap32 = typename Arm::bitmap;
    TestBitmap32 a;
    TestBitmap32 b;
};

template <class Arm>
struct register_frsr_run_heavy_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new FrsrRunHeavyState<Arm>;
        add_run_heavy_ranges_frsr(s->a, 0);
        // Offset by half the RUN LENGTH (not half the stride — the gap between
        // consecutive runs is stride - run_length, so a half-stride shift lands
        // in that gap and produces zero overlap): this way each of B's runs
        // overlaps the corresponding run of A by exactly half its length.
        add_run_heavy_ranges_frsr(s->b, kRunHeavyRunLength / 2);
        s->a.optimize();
        s->b.optimize();
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<FrsrRunHeavyState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "RunHeavyIntersect", repeat, "runs");
    e.description = "frsr::roaring::bitmap<uint32_t> operator& over run-encoded, disjoint-range "
                     "operands (" + std::to_string(kRunHeavyNumRuns) + " runs/operand), called " +
                     std::to_string(repeat) + " times per timed run — reproduces the "
                     "intersect_run_run repeated-payload-pointer-derivation regression (2026-07-12).";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<FrsrRunHeavyState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            TestBitmap32 r = s->a & s->b;
            checksum += static_cast<int64_t>(r.size());
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kRunHeavyInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_run_heavy(std::size_t repeat) { register_frsr_run_heavy_registrar<Arm>::run(repeat); }


template <class Arm>
struct CppRunHeavyState {
    roaring_bitmap_t *a{};
    roaring_bitmap_t *b{};

    ~CppRunHeavyState() {
        roaring_bitmap_free(a);
        roaring_bitmap_free(b);
    }
};

template <class Arm>
struct register_cpp_run_heavy_registrar {
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new CppRunHeavyState<Arm>;
        s->a = Arm::create();
        s->b = Arm::create();
        add_run_heavy_ranges_cpp(s->a, 0);
        add_run_heavy_ranges_cpp(s->b, kRunHeavyRunLength / 2);
        roaring_bitmap_run_optimize(s->a);
        roaring_bitmap_run_optimize(s->b);
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<CppRunHeavyState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "RunHeavyIntersect", repeat, "runs");
    e.description = "CRoaring roaring_bitmap_and() over run-encoded, disjoint-range operands — "
                     "apples-to-apples counterpart of the frsr RunHeavyIntersect scenario.";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<CppRunHeavyState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            auto *r = roaring_bitmap_and(s->a, s->b);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kRunHeavyInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_run_heavy(std::size_t repeat) { register_cpp_run_heavy_registrar<Arm>::run(repeat); }


// ========================================================================
// Run-heavy N-way AND fold (array accumulator ∩ run operands)
//
// Reproduces the shape a downstream N-way AND fold hits that the plain
// binary-op families miss: a fold where the accumulator holds
// ARRAY containers and the operands hold RUN containers over clustered ID
// ranges — the encoding optimize()/run_optimize() produces at storage time
// for contiguous member-ID ranges. A differential A/B on a downstream
// workload put the whole remaining gap under this call site: the reference
// implementation walks each run once and block-copies the covered array
// slice, while a per-VALUE intersect_array_run steps every accumulator
// element past the run list.
//
// Two variants:
//  - ArrayRunAndFold: the first AND materializes a fresh (sole-owned)
//    accumulator, the remaining K-1 fold in place at rc==1 — the steady
//    state of a fold over unique bitmaps.
//  - ArrayRunAndFoldShared: the accumulator is seeded as a shallow
//    copy-on-write copy of a persistent bitmap (rc > 1 on first touch), so
//    the write-barrier/clone cost of folding over SHARED containers is
//    measured too, exactly as a downstream engine's fold starts from a
//    copied first operand. The CRoaring arm enables copy_on_write for parity.
//
// Operand k's runs are offset by a few values so every fold step trims the
// accumulator (real work, no all-hit short circuit), while the accumulator
// stays array-encoded end to end.
// ========================================================================

static constexpr std::size_t kArrayRunFoldNumRuns   = 100;
static constexpr std::size_t kArrayRunFoldRunLength = 60;
static constexpr std::size_t kArrayRunFoldStride    = 120;
static constexpr std::size_t kArrayRunFoldSeedStep  = 3;    // 4000 values < 4096 => stays array
static constexpr std::size_t kArrayRunFoldOperands  = 4;
static constexpr std::size_t kArrayRunFoldOpShift   = 7;    // per-operand run offset
static constexpr int         kArrayRunFoldInnerReps = 5;

template <class Arm>
struct FrsrArrayRunFoldState {
    using TestBitmap32 = typename Arm::bitmap;
    TestBitmap32 seed;
    TestBitmap32 ops[kArrayRunFoldOperands];
};

template <class Arm>
struct CppArrayRunFoldState {
    roaring_bitmap_t *seed{};
    roaring_bitmap_t *ops[kArrayRunFoldOperands]{};

    ~CppArrayRunFoldState() {
        roaring_bitmap_free(seed);
        for (auto *op : ops) {
            roaring_bitmap_free(op);
        }
    }
};

template <class Arm>
static void *make_frsr_array_run_fold_state() {
    auto *s = new FrsrArrayRunFoldState<Arm>;
    auto const domain = kArrayRunFoldNumRuns * kArrayRunFoldStride;
    for (std::size_t v = 0; v < domain; v += kArrayRunFoldSeedStep) {
        (void)s->seed.add(static_cast<std::uint32_t>(v));   // individual adds keep array encoding
    }
    for (std::size_t k = 0; k < kArrayRunFoldOperands; ++k) {
        for (std::size_t run = 0; run < kArrayRunFoldNumRuns; ++run) {
            auto const begin = static_cast<std::uint32_t>(k * kArrayRunFoldOpShift + run * kArrayRunFoldStride);
            s->ops[k].add_closed_range(begin, static_cast<std::uint32_t>(begin + kArrayRunFoldRunLength - 1));
        }
        s->ops[k].optimize();   // force run encoding, as storage-time optimize does
    }
    return s;
}

template <class Arm>
static void *make_cpp_array_run_fold_state() {
    auto *s = new CppArrayRunFoldState<Arm>;
    s->seed = roaring_bitmap_create();
    auto const domain = kArrayRunFoldNumRuns * kArrayRunFoldStride;
    for (std::size_t v = 0; v < domain; v += kArrayRunFoldSeedStep) {
        roaring_bitmap_add(s->seed, static_cast<std::uint32_t>(v));
    }
    for (std::size_t k = 0; k < kArrayRunFoldOperands; ++k) {
        s->ops[k] = roaring_bitmap_create();
        for (std::size_t run = 0; run < kArrayRunFoldNumRuns; ++run) {
            auto const begin = static_cast<std::uint32_t>(k * kArrayRunFoldOpShift + run * kArrayRunFoldStride);
            roaring_bitmap_add_range_closed(s->ops[k], begin, static_cast<std::uint32_t>(begin + kArrayRunFoldRunLength - 1));
        }
        roaring_bitmap_run_optimize(s->ops[k]);
    }
    return s;
}

// ========================================================================
// Lazy-union promotion band — the array/bitset form decision and what it
// costs DOWNSTREAM.
//
// CRoaring promotes a lazy array∪array union result to a bitset once the
// union exceeds ARRAY_LAZY_LOWERBOUND (1024), a quarter of its array/bitset
// threshold (containers/perfparameters.h, mixed_union.c). The rationale
// (CRoaring's own comment) is not about the union: it is that an accumulated
// union is subsequently INTERSECTED against many operands, and array∩bitset
// (one direct bit test per element of the small side) is markedly cheaper
// than array∩array (a two-sided merge).
//
// A union-only benchmark therefore prefers arrays and picks the wrong
// threshold — the whole payoff is in the consumers. These benchmarks exist
// so that trap is measured rather than reasoned about:
//
//   * AndSmallVsBand — the cost model in isolation: small array ∩ a
//     container of cardinality `band`, held as an array vs as a bitset.
//   * LazyUnionFold  — the end-to-end shape: lazily accumulate a union,
//     then fold many small operands against it.
//
// Both are parameterised by cardinality band, with the interesting window
// (1024–4096, where the two libraries' policies disagree) bracketed by two
// bands where they agree — below 1024 both hold arrays, above 4096 both
// hold bitsets. Those two are controls: a change that moves them is a
// change to something other than the promotion policy.
// ========================================================================

namespace band_fold {

static constexpr std::size_t kChunks    { 64 };   // distinct 2^16 chunks touched
static constexpr std::size_t kOperands  { 16 };   // bitmaps lazily OR-ed into the accumulator
static constexpr std::size_t kProbes    { 32 };   // small operands folded against it
static constexpr std::size_t kProbeCard { 64 };   // elements per chunk in each probe (the small side)
static const std::int64_t kInnerReps{ []{
    if (char const *s = std::getenv("FRSR_BENCH_BAND_REPS")) { return static_cast<std::int64_t>(std::strtoll(s, nullptr, 10)); }
    return std::int64_t{ 200 };
}() };

// Values are strided across each chunk so the operands stay array/bitset
// shaped and never collapse into run containers (which would measure a
// different kernel entirely).
static std::uint32_t band_value(std::size_t chunk, std::size_t band, std::size_t index) {
    auto const stride = 65536U / static_cast<std::uint32_t>(band);
    return static_cast<std::uint32_t>(chunk) * 65536U + static_cast<std::uint32_t>(index) * stride;
}

template <class Arm>
struct FrsrState {
    using TestBitmap32 = typename Arm::bitmap;
    std::vector<TestBitmap32> sources;
    std::vector<TestBitmap32> probes;
    TestBitmap32              target;   // AndSmallVsBand only: the pre-built band container
};

// Source k owns every kOperands-th element of the band, so the K-way union
// covers the band exactly and each individual operand stays sparse.
template <class Arm>
static void fill_frsr_sources(FrsrState<Arm> &s, std::size_t band) {
    s.sources.resize(kOperands);
    for (std::size_t k = 0; k < kOperands; ++k) {
        for (std::size_t c = 0; c < kChunks; ++c) {
            for (std::size_t i = k; i < band; i += kOperands) {
                std::ignore = s.sources[k].add(band_value(c, band, i));
            }
        }
    }
}

// Probes hit elements that are present in the union, so the intersection is
// non-degenerate; each probe picks a different offset into the band.
template <class Arm>
static void fill_frsr_probes(FrsrState<Arm> &s, std::size_t band) {
    s.probes.resize(kProbes);
    auto const step = std::max<std::size_t>(1, band / kProbeCard);
    for (std::size_t p = 0; p < kProbes; ++p) {
        for (std::size_t c = 0; c < kChunks; ++c) {
            for (std::size_t j = 0; j < kProbeCard; ++j) {
                std::ignore = s.probes[p].add(band_value(c, band, (j * step + p) % band));
            }
        }
    }
}

} // namespace band_fold

// --- A: the cost model in isolation -------------------------------------
// Identical contents, identical operation; the ONLY difference is whether the
// right-hand operand is held as an array or as a bitset. `as_bitset` forces the
// promotion explicitly via promote_large_arrays(), isolating the form's cost from
// any question of which build path would choose it.
template <class Arm>
struct register_frsr_and_small_vs_band_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t band, bool as_bitset) {
    using namespace band_fold;
    Entry e;
    char buf[128];
    snprintf(buf, sizeof(buf), "set_ops/%sAndSmallVsBand/band=%zu/form=%s", Arm::label(),
             band, as_bitset ? "bitset" : "array");
    e.name        = buf;
    e.description = std::string("frsr small-array ∩ cardinality-") + std::to_string(band) +
                    " container held as " + (as_bitset ? "a bitset" : "an array") +
                    ". Isolates the downstream cost that sets the lazy-union promotion point "
                    "([croaring-ref] deps/croaring/src/containers/mixed_union.c:"
                    "array_array_container_lazy_union, ARRAY_LAZY_LOWERBOUND).";
    e.setup       = [band, as_bitset]() -> void * {
        auto *s = new FrsrState<Arm>;
        for (std::size_t c = 0; c < kChunks; ++c) {
            for (std::size_t i = 0; i < band; ++i) {
                std::ignore = s->target.add(band_value(c, band, i));
            }
        }
        if (as_bitset) {
            s->target.promote_large_arrays(1);   // force every chunk to bitset form
        }
        fill_frsr_probes(*s, band);
        return s;
    };
    e.run         = [](void *sv) -> int64_t {
        auto *s = static_cast<FrsrState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t p = 0; p < kProbes; ++p) {
            TestBitmap32 probe = s->probes[p];
            probe &= s->target;
            checksum += static_cast<int64_t>(probe.size());
        }
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<FrsrState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>(kProbes * kChunks);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_and_small_vs_band(std::size_t band, bool as_bitset) { register_frsr_and_small_vs_band_registrar<Arm>::run(band, as_bitset); }


// --- B: the end-to-end shape --------------------------------------------
// Lazily accumulate a K-way union, then fold small operands against it — the
// shape whose form decision the promotion threshold governs. Measured
// end-to-end on purpose: the union phase pays for the promotion and the fold
// phase collects on it, and only their sum says whether it was worth it.
template <class Arm>
struct register_frsr_lazy_union_fold_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t band) {
    using namespace band_fold;
    Entry e;
    char buf[128];
    snprintf(buf, sizeof(buf), "set_ops/%sLazyUnionFold/band=%zu", Arm::label(), band);
    e.name        = buf;
    e.description = "frsr lazy K-way union accumulate (bulk_or_intermediate + "
                    "bulk_or_finish_keep_bitsets) then AND-fold of " + std::to_string(kProbes) +
                    " small operands, per-chunk union cardinality ~" + std::to_string(band) + ".";
    e.setup       = [band]() -> void * {
        auto *s = new FrsrState<Arm>;
        fill_frsr_sources(*s, band);
        fill_frsr_probes (*s, band);
        return s;
    };
    e.run         = [](void *sv) -> int64_t {
        auto *s = static_cast<FrsrState<Arm> *>(sv);
        TestBitmap32 acc;
        for (auto const &src : s->sources) {
            acc.bulk_or_intermediate(src);
        }
        acc.bulk_or_finish_keep_bitsets();
        int64_t checksum = static_cast<int64_t>(acc.size());
        for (std::size_t p = 0; p < kProbes; ++p) {
            TestBitmap32 probe = s->probes[p];
            probe &= acc;
            checksum += static_cast<int64_t>(probe.size());
        }
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<FrsrState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>((kOperands + kProbes) * kChunks);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_lazy_union_fold(std::size_t band) { register_frsr_lazy_union_fold_registrar<Arm>::run(band); }


// The two halves of LazyUnionFold, timed apart. LazyUnionFold deliberately
// prices the sum, because the accumulate phase pays for the promotion and the
// fold phase collects on it; but a ratio on the sum cannot say which half a
// gap lives in, and above the promotion threshold — where both libraries hold
// bitsets and there is no form difference left to explain one — that is the
// only question worth asking. Their times add up to the combined band's, so a
// discrepancy between the split pair and the sum is itself a signal.
template <class Arm>
struct register_frsr_lazy_union_accum_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t band) {
    using namespace band_fold;
    Entry e;
    char buf[128];
    snprintf(buf, sizeof(buf), "set_ops/%sLazyUnionAccum/band=%zu", Arm::label(), band);
    e.name        = buf;
    e.description = "frsr lazy K-way union accumulate only (bulk_or_intermediate + "
                    "bulk_or_finish_keep_bitsets), no fold — the promotion-paying half of "
                    "LazyUnionFold, per-chunk union cardinality ~" + std::to_string(band) + ".";
    e.setup       = [band]() -> void * {
        auto *s = new FrsrState<Arm>;
        fill_frsr_sources(*s, band);
        return s;
    };
    e.run         = [](void *sv) -> int64_t {
        auto *s = static_cast<FrsrState<Arm> *>(sv);
        TestBitmap32 acc;
        for (auto const &src : s->sources) {
            acc.bulk_or_intermediate(src);
        }
        acc.bulk_or_finish_keep_bitsets();
        return static_cast<int64_t>(acc.size());
    };
    e.teardown       = [](void *sv) { delete static_cast<FrsrState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>(kOperands * kChunks);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_lazy_union_accum(std::size_t band) { register_frsr_lazy_union_accum_registrar<Arm>::run(band); }

template <class Arm>
struct register_frsr_lazy_fold_only_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t band) {
    using namespace band_fold;
    Entry e;
    char buf[128];
    snprintf(buf, sizeof(buf), "set_ops/%sLazyFoldOnly/band=%zu", Arm::label(), band);
    e.name        = buf;
    e.description = "frsr AND-fold of " + std::to_string(kProbes) + " small operands against an "
                    "already-accumulated lazy union, no accumulate — the collecting half of "
                    "LazyUnionFold, per-chunk union cardinality ~" + std::to_string(band) + ".";
    e.setup       = [band]() -> void * {
        auto *s = new FrsrState<Arm>;
        fill_frsr_sources(*s, band);
        fill_frsr_probes (*s, band);
        for (auto const &src : s->sources) {
            s->target.bulk_or_intermediate(src);
        }
        s->target.bulk_or_finish_keep_bitsets();
        s->sources.clear();
        return s;
    };
    e.run         = [](void *sv) -> int64_t {
        auto *s = static_cast<FrsrState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t p = 0; p < kProbes; ++p) {
            TestBitmap32 probe = s->probes[p];
            probe &= s->target;
            checksum += static_cast<int64_t>(probe.size());
        }
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<FrsrState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>(kProbes * kChunks);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_lazy_fold_only(std::size_t band) { register_frsr_lazy_fold_only_registrar<Arm>::run(band); }


// Same shape, but finishing through optimize() — the finish an index-building
// caller actually performs. optimize() re-decides array-vs-bitset at
// array_to_bitset_threshold and so discards a lazy union's promotion below it,
// where optimize_keep_bitsets() (CRoaring's run_optimize semantics) does not.
// This variant, not the one above, is the regression guard: it should track
// the keep-bitsets variant, and any divergence at band=2048 while the 512 and
// 8192 controls stay level is that down-conversion coming back.
template <class Arm>
struct register_frsr_lazy_union_fold_optimized_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t band, bool keep_bitsets) {
    using namespace band_fold;
    Entry e;
    char buf[128];
    snprintf(buf, sizeof(buf), "set_ops/%sLazyUnionFoldOptimize/band=%zu/finish=%s", Arm::label(),
             band, keep_bitsets ? "keep_bitsets" : "optimize");
    e.name        = buf;
    e.description = std::string("frsr lazy K-way union accumulate then ") +
                    (keep_bitsets ? "optimize_keep_bitsets()" : "optimize()") +
                    ", then AND-fold of " + std::to_string(kProbes) +
                    " small operands, per-chunk union cardinality ~" + std::to_string(band) +
                    " — the index-build finish path.";
    e.setup       = [band]() -> void * {
        auto *s = new FrsrState<Arm>;
        fill_frsr_sources(*s, band);
        fill_frsr_probes (*s, band);
        return s;
    };
    e.run         = [keep_bitsets](void *sv) -> int64_t {
        auto *s = static_cast<FrsrState<Arm> *>(sv);
        TestBitmap32 acc;
        for (auto const &src : s->sources) {
            acc.bulk_or_intermediate(src);
        }
        acc.bulk_or_finish_keep_bitsets();
        if (keep_bitsets) { acc.optimize_keep_bitsets(); } else { acc.optimize(); }
        int64_t checksum = static_cast<int64_t>(acc.size());
        for (std::size_t p = 0; p < kProbes; ++p) {
            TestBitmap32 probe = s->probes[p];
            probe &= acc;
            checksum += static_cast<int64_t>(probe.size());
        }
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<FrsrState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>((kOperands + kProbes) * kChunks);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_lazy_union_fold_optimized(std::size_t band, bool keep_bitsets) { register_frsr_lazy_union_fold_optimized_registrar<Arm>::run(band, keep_bitsets); }


#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct CppBandState {
    std::vector<roaring_bitmap_t *> sources;
    std::vector<roaring_bitmap_t *> probes;
    roaring_bitmap_t *              target{ nullptr };   // the pre-built right-hand side: AndSmallVsBand's band container, LazyFoldOnly's accumulated union
    ~CppBandState() {
        for (auto *b : sources) { roaring_bitmap_free(b); }
        for (auto *b : probes ) { roaring_bitmap_free(b); }
        if (target) { roaring_bitmap_free(target); }
    }
};

// Shared fill for every CRoaring band-fold variant — the same contents the frsr
// side builds through fill_frsr_sources / fill_frsr_probes.
template <class Arm>
static void fill_cpp_band_sources(CppBandState<Arm> &s, std::size_t band) {
    using namespace band_fold;
    s.sources.resize(kOperands);
    for (std::size_t k = 0; k < kOperands; ++k) {
        s.sources[k] = Arm::create();
        for (std::size_t c = 0; c < kChunks; ++c) {
            for (std::size_t i = k; i < band; i += kOperands) {
                roaring_bitmap_add(s.sources[k], band_value(c, band, i));
            }
        }
    }
}

template <class Arm>
static void fill_cpp_band_probes(CppBandState<Arm> &s, std::size_t band) {
    using namespace band_fold;
    s.probes.resize(kProbes);
    auto const step = std::max<std::size_t>(1, band / kProbeCard);
    for (std::size_t p = 0; p < kProbes; ++p) {
        s.probes[p] = Arm::create();
        for (std::size_t c = 0; c < kChunks; ++c) {
            for (std::size_t j = 0; j < kProbeCard; ++j) {
                roaring_bitmap_add(s.probes[p], band_value(c, band, (j * step + p) % band));
            }
        }
    }
}

// CRoaring counterpart of the form-cost band. Only one form per band exists
// here: the frsr side forces array-vs-bitset through a call CRoaring's public
// API has no equivalent of, so the reference arm can only ever hold the form
// CRoaring picks for itself around its 4096-element array limit.
template <class Arm>
struct register_cpp_and_small_vs_band_registrar {
    static void run(std::size_t band, bool as_bitset) {
    using namespace band_fold;
    Entry e;
    char buf[128];
    snprintf(buf, sizeof(buf), "set_ops/%sAndSmallVsBand/band=%zu/form=%s", Arm::label(),
             band, as_bitset ? "bitset" : "array");
    e.name        = buf;
    e.description = std::string("CRoaring small-array ∩ cardinality-") + std::to_string(band) +
                    " container, which CRoaring holds as " + (as_bitset ? "a bitset" : "an array") +
                    " of its own accord at this cardinality.";
    e.setup       = [band]() -> void * {
        auto *s   = new CppBandState<Arm>;
        s->target = Arm::create();
        for (std::size_t c = 0; c < kChunks; ++c) {
            for (std::size_t i = 0; i < band; ++i) {
                roaring_bitmap_add(s->target, band_value(c, band, i));
            }
        }
        fill_cpp_band_probes(*s, band);
        return s;
    };
    e.run         = [](void *sv) -> int64_t {
        auto *s = static_cast<CppBandState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t p = 0; p < kProbes; ++p) {
            auto *probe = Arm::copy(s->probes[p]);
            roaring_bitmap_and_inplace(probe, s->target);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(probe));
            roaring_bitmap_free(probe);
        }
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<CppBandState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>(kProbes * kChunks);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_and_small_vs_band(std::size_t band, bool as_bitset) { register_cpp_and_small_vs_band_registrar<Arm>::run(band, as_bitset); }


// CRoaring counterpart. Note the finish differs by necessity:
// roaring_bitmap_repair_after_lazy() down-converts any bitset at or below
// DEFAULT_MAX_SIZE back to an array, so CRoaring's public API undoes its own
// lazy promotion at finish time; frsr's bulk_or_finish_keep_bitsets() does
// not. The comparison is therefore between each library's natural bulk-union
// idiom, which is what a caller actually gets.
template <class Arm>
struct register_cpp_lazy_union_fold_registrar {
    static void run(std::size_t band) {
    using namespace band_fold;
    Entry e;
    char buf[128];
    snprintf(buf, sizeof(buf), "set_ops/%sLazyUnionFold/band=%zu", Arm::label(), band);
    e.name        = buf;
    e.description = "CRoaring lazy K-way union accumulate (roaring_bitmap_lazy_or_inplace + "
                    "roaring_bitmap_repair_after_lazy) then AND-fold of " + std::to_string(kProbes) +
                    " small operands, per-chunk union cardinality ~" + std::to_string(band) + ".";
    e.setup       = [band]() -> void * {
        auto *s = new CppBandState<Arm>;
        fill_cpp_band_sources(*s, band);
        fill_cpp_band_probes (*s, band);
        return s;
    };
    e.run         = [](void *sv) -> int64_t {
        auto *s   = static_cast<CppBandState<Arm> *>(sv);
        auto *acc = Arm::create();
        for (auto *src : s->sources) {
            roaring_bitmap_lazy_or_inplace(acc, src, true /* bitset conversion */);
        }
        roaring_bitmap_repair_after_lazy(acc);
        int64_t checksum = static_cast<int64_t>(roaring_bitmap_get_cardinality(acc));
        for (std::size_t p = 0; p < kProbes; ++p) {
            auto *probe = Arm::copy(s->probes[p]);
            roaring_bitmap_and_inplace(probe, acc);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(probe));
            roaring_bitmap_free(probe);
        }
        roaring_bitmap_free(acc);
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<CppBandState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>((kOperands + kProbes) * kChunks);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_lazy_union_fold(std::size_t band) { register_cpp_lazy_union_fold_registrar<Arm>::run(band); }

// CRoaring counterparts of the two halves — see the frsr split's note for why
// the sum is not enough. The finish is repair_after_lazy() here, exactly as in
// the combined band, so the accumulator each half operates on is the form
// CRoaring's own bulk-union idiom produces.
template <class Arm>
struct register_cpp_lazy_union_accum_registrar {
    static void run(std::size_t band) {
    using namespace band_fold;
    Entry e;
    char buf[128];
    snprintf(buf, sizeof(buf), "set_ops/%sLazyUnionAccum/band=%zu", Arm::label(), band);
    e.name        = buf;
    e.description = "CRoaring lazy K-way union accumulate only (roaring_bitmap_lazy_or_inplace + "
                    "roaring_bitmap_repair_after_lazy), no fold.";
    e.setup       = [band]() -> void * {
        auto *s = new CppBandState<Arm>;
        fill_cpp_band_sources(*s, band);
        return s;
    };
    e.run         = [](void *sv) -> int64_t {
        auto *s   = static_cast<CppBandState<Arm> *>(sv);
        auto *acc = Arm::create();
        for (auto *src : s->sources) {
            roaring_bitmap_lazy_or_inplace(acc, src, true /* bitset conversion */);
        }
        roaring_bitmap_repair_after_lazy(acc);
        int64_t const checksum = static_cast<int64_t>(roaring_bitmap_get_cardinality(acc));
        roaring_bitmap_free(acc);
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<CppBandState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>(kOperands * kChunks);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_lazy_union_accum(std::size_t band) { register_cpp_lazy_union_accum_registrar<Arm>::run(band); }

// Lazy union of run containers into a bitset accumulator: a dense seed makes every accumulator chunk a bitset,
// then kRunOperands operands, each holding kRunsPerChunk runs per chunk, are OR-ed into it. The other band_fold
// shapes keep every operand an array or a bitset; here the operands are runs, the pair that the reference
// (container_lazy_ior, bitset with run) folds into the accumulator's own block.
namespace band_fold {
static constexpr std::size_t kRunOperands  { 16 };
static constexpr std::size_t kRunsPerChunk {  4 };
static constexpr std::uint32_t kRunLength  { 1024 };

static std::uint32_t run_begin(std::size_t operand, std::size_t run) {
    return static_cast<std::uint32_t>((operand * 4099U + run * 16411U) % (65536U - kRunLength));
}
} // namespace band_fold

template <class Arm>
struct register_frsr_lazy_union_runs_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t band) {
    using namespace band_fold;
    Entry e;
    char buf[128];
    snprintf(buf, sizeof(buf), "set_ops/%sLazyUnionRuns/band=%zu", Arm::label(), band);
    e.name        = buf;
    e.description = "frsr lazy union (bulk_or_intermediate + bulk_or_finish_keep_bitsets) of " + std::to_string(kRunOperands) +
                    " run-container operands into an accumulator whose chunks are bitsets of cardinality " + std::to_string(band) + ".";
    e.setup       = [band]() -> void * {
        auto *s = new FrsrState<Arm>;
        s->sources.resize(1 + kRunOperands);
        for (std::size_t c = 0; c < kChunks; ++c) {
            for (std::size_t i = 0; i < band; ++i) {
                std::ignore = s->sources[0].add(band_value(c, band, i));
            }
        }
        for (std::size_t k = 0; k < kRunOperands; ++k) {
            for (std::size_t c = 0; c < kChunks; ++c) {
                for (std::size_t r = 0; r < kRunsPerChunk; ++r) {
                    auto const begin = static_cast<std::uint32_t>(c * 65536U) + run_begin(k, r);
                    s->sources[1 + k].add_closed_range(begin, begin + kRunLength - 1);
                }
            }
            s->sources[1 + k].optimize();
        }
        return s;
    };
    e.run         = [](void *sv) -> int64_t {
        auto *s = static_cast<FrsrState<Arm> *>(sv);
        TestBitmap32 acc;
        for (auto const &src : s->sources) {
            acc.bulk_or_intermediate(src);
        }
        acc.bulk_or_finish_keep_bitsets();
        return static_cast<int64_t>(acc.size());
    };
    e.teardown       = [](void *sv) { delete static_cast<FrsrState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>((1 + kRunOperands) * kChunks);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_lazy_union_runs(std::size_t band) { register_frsr_lazy_union_runs_registrar<Arm>::run(band); }

template <class Arm>
struct register_cpp_lazy_union_runs_registrar {
    static void run(std::size_t band) {
    using namespace band_fold;
    Entry e;
    char buf[128];
    snprintf(buf, sizeof(buf), "set_ops/%sLazyUnionRuns/band=%zu", Arm::label(), band);
    e.name        = buf;
    e.description = "CRoaring lazy union (roaring_bitmap_lazy_or_inplace + roaring_bitmap_repair_after_lazy) of " +
                    std::to_string(kRunOperands) + " run-container operands into an accumulator whose chunks are bitsets of cardinality " +
                    std::to_string(band) + ".";
    e.setup       = [band]() -> void * {
        auto *s = new CppBandState<Arm>;
        s->sources.resize(1 + kRunOperands);
        s->sources[0] = Arm::create();
        for (std::size_t c = 0; c < kChunks; ++c) {
            for (std::size_t i = 0; i < band; ++i) {
                roaring_bitmap_add(s->sources[0], band_value(c, band, i));
            }
        }
        for (std::size_t k = 0; k < kRunOperands; ++k) {
            s->sources[1 + k] = Arm::create();
            for (std::size_t c = 0; c < kChunks; ++c) {
                for (std::size_t r = 0; r < kRunsPerChunk; ++r) {
                    auto const begin = static_cast<std::uint32_t>(c * 65536U) + run_begin(k, r);
                    roaring_bitmap_add_range_closed(s->sources[1 + k], begin, begin + kRunLength - 1);
                }
            }
            roaring_bitmap_run_optimize(s->sources[1 + k]);
        }
        return s;
    };
    e.run         = [](void *sv) -> int64_t {
        auto *s   = static_cast<CppBandState<Arm> *>(sv);
        auto *acc = Arm::create();
        for (auto *src : s->sources) {
            roaring_bitmap_lazy_or_inplace(acc, src, true /* bitset conversion */);
        }
        roaring_bitmap_repair_after_lazy(acc);
        int64_t const checksum = static_cast<int64_t>(roaring_bitmap_get_cardinality(acc));
        roaring_bitmap_free(acc);
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<CppBandState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>((1 + kRunOperands) * kChunks);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_lazy_union_runs(std::size_t band) { register_cpp_lazy_union_runs_registrar<Arm>::run(band); }

template <class Arm>
struct register_cpp_lazy_fold_only_registrar {
    static void run(std::size_t band) {
    using namespace band_fold;
    Entry e;
    char buf[128];
    snprintf(buf, sizeof(buf), "set_ops/%sLazyFoldOnly/band=%zu", Arm::label(), band);
    e.name        = buf;
    e.description = "CRoaring AND-fold of " + std::to_string(kProbes) + " small operands against an "
                    "already-accumulated lazy union, no accumulate.";
    e.setup       = [band]() -> void * {
        auto *s = new CppBandState<Arm>;
        fill_cpp_band_sources(*s, band);
        fill_cpp_band_probes (*s, band);
        s->target = Arm::create();
        for (auto *src : s->sources) {
            roaring_bitmap_lazy_or_inplace(s->target, src, true /* bitset conversion */);
        }
        roaring_bitmap_repair_after_lazy(s->target);
        for (auto *src : s->sources) { roaring_bitmap_free(src); }
        s->sources.clear();
        return s;
    };
    e.run         = [](void *sv) -> int64_t {
        auto *s = static_cast<CppBandState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t p = 0; p < kProbes; ++p) {
            auto *probe = Arm::copy(s->probes[p]);
            roaring_bitmap_and_inplace(probe, s->target);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(probe));
            roaring_bitmap_free(probe);
        }
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<CppBandState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>(kProbes * kChunks);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_lazy_fold_only(std::size_t band) { register_cpp_lazy_fold_only_registrar<Arm>::run(band); }

// CRoaring counterpart of the index-build finish. roaring_bitmap_run_optimize()
// stands in for frsr's optimize(): both re-decide the container encoding once
// the union is complete. `keep_bitsets` only names the cell — CRoaring has a
// single finish, and repair_after_lazy() has already demoted whatever it is
// going to demote before run_optimize() ever sees the accumulator.
template <class Arm>
struct register_cpp_lazy_union_fold_optimize_registrar {
    static void run(std::size_t band, bool keep_bitsets) {
    using namespace band_fold;
    Entry e;
    char buf[128];
    snprintf(buf, sizeof(buf), "set_ops/%sLazyUnionFoldOptimize/band=%zu/finish=%s", Arm::label(),
             band, keep_bitsets ? "keep_bitsets" : "optimize");
    e.name        = buf;
    e.description = "CRoaring lazy K-way union accumulate (roaring_bitmap_lazy_or_inplace + "
                    "roaring_bitmap_repair_after_lazy) finished through roaring_bitmap_run_optimize(), "
                    "then AND-fold of " + std::to_string(kProbes) +
                    " small operands, per-chunk union cardinality ~" + std::to_string(band) +
                    " — the index-build finish path.";
    e.setup       = [band]() -> void * {
        auto *s = new CppBandState<Arm>;
        fill_cpp_band_sources(*s, band);
        fill_cpp_band_probes (*s, band);
        return s;
    };
    e.run         = [](void *sv) -> int64_t {
        auto *s   = static_cast<CppBandState<Arm> *>(sv);
        auto *acc = Arm::create();
        for (auto *src : s->sources) {
            roaring_bitmap_lazy_or_inplace(acc, src, true /* bitset conversion */);
        }
        roaring_bitmap_repair_after_lazy(acc);
        std::ignore = roaring_bitmap_run_optimize(acc);
        int64_t checksum = static_cast<int64_t>(roaring_bitmap_get_cardinality(acc));
        for (std::size_t p = 0; p < kProbes; ++p) {
            auto *probe = Arm::copy(s->probes[p]);
            roaring_bitmap_and_inplace(probe, acc);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(probe));
            roaring_bitmap_free(probe);
        }
        roaring_bitmap_free(acc);
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<CppBandState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>((kOperands + kProbes) * kChunks);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_lazy_union_fold_optimize(std::size_t band, bool keep_bitsets) { register_cpp_lazy_union_fold_optimize_registrar<Arm>::run(band, keep_bitsets); }

#endif // FRSR_ROARING_HAS_CROARING

template <class Arm>
struct register_frsr_array_run_and_fold_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t repeat) {
    Entry e;
    e.name        = fmt_so(Arm::label(), "ArrayRunAndFold", repeat, "arrayXruns");
    e.description = "frsr N-way AND fold: array-encoded accumulator &= " +
                     std::to_string(kArrayRunFoldOperands) + " run-encoded operands "
                     "(clustered ranges), sole-owned accumulator — a downstream N-way AND fold shape.";
    e.setup       = make_frsr_array_run_fold_state<Arm>;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<FrsrArrayRunFoldState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            TestBitmap32 acc = s->seed & s->ops[0];
            for (std::size_t k = 1; k < kArrayRunFoldOperands; ++k) {
                acc &= s->ops[k];
            }
            checksum += static_cast<int64_t>(acc.size());
        }
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<FrsrArrayRunFoldState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>(repeat * kArrayRunFoldOperands);
    e.inner_reps     = kArrayRunFoldInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_array_run_and_fold(std::size_t repeat) { register_frsr_array_run_and_fold_registrar<Arm>::run(repeat); }


template <class Arm>
struct register_frsr_array_run_and_fold_shared_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t repeat) {
    Entry e;
    e.name        = fmt_so(Arm::label(), "ArrayRunAndFoldShared", repeat, "arrayXruns");
    e.description = "frsr N-way AND fold over a SHARED accumulator: shallow copy-on-write "
                     "copy of a persistent bitmap (rc > 1), first &= pays the write "
                     "barrier/clone — a downstream engine's fold-from-copied-first-operand shape.";
    e.setup       = make_frsr_array_run_fold_state<Arm>;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<FrsrArrayRunFoldState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            TestBitmap32 acc{ s->seed };   // shallow COW copy, containers shared
            for (std::size_t k = 0; k < kArrayRunFoldOperands; ++k) {
                acc &= s->ops[k];
            }
            checksum += static_cast<int64_t>(acc.size());
        }
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<FrsrArrayRunFoldState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>(repeat * kArrayRunFoldOperands);
    e.inner_reps     = kArrayRunFoldInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_array_run_and_fold_shared(std::size_t repeat) { register_frsr_array_run_and_fold_shared_registrar<Arm>::run(repeat); }


template <class Arm>
struct register_cpp_array_run_and_fold_registrar {
    static void run(std::size_t repeat) {
    Entry e;
    e.name        = fmt_so(Arm::label(), "ArrayRunAndFold", repeat, "arrayXruns");
    e.description = "CRoaring apples-to-apples counterpart of the frsr ArrayRunAndFold "
                     "scenario (roaring_bitmap_and + and_inplace fold).";
    e.setup       = make_cpp_array_run_fold_state<Arm>;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<CppArrayRunFoldState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            auto *acc = roaring_bitmap_and(s->seed, s->ops[0]);
            for (std::size_t k = 1; k < kArrayRunFoldOperands; ++k) {
                roaring_bitmap_and_inplace(acc, s->ops[k]);
            }
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(acc));
            roaring_bitmap_free(acc);
        }
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<CppArrayRunFoldState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>(repeat * kArrayRunFoldOperands);
    e.inner_reps     = kArrayRunFoldInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_array_run_and_fold(std::size_t repeat) { register_cpp_array_run_and_fold_registrar<Arm>::run(repeat); }


template <class Arm>
struct register_cpp_array_run_and_fold_shared_registrar {
    static void run(std::size_t repeat) {
    Entry e;
    e.name        = fmt_so(Arm::label(), "ArrayRunAndFoldShared", repeat, "arrayXruns");
    e.description = "CRoaring counterpart of ArrayRunAndFoldShared: copy_on_write enabled, "
                     "accumulator = roaring_bitmap_copy (shallow), and_inplace fold.";
    e.setup       = []() -> void * {
        auto *s = static_cast<CppArrayRunFoldState<Arm> *>(make_cpp_array_run_fold_state<Arm>());
        roaring_bitmap_set_copy_on_write(s->seed, true);
        return s;
    };
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<CppArrayRunFoldState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            auto *acc = Arm::copy(s->seed);   // COW-shallow
            for (std::size_t k = 0; k < kArrayRunFoldOperands; ++k) {
                roaring_bitmap_and_inplace(acc, s->ops[k]);
            }
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(acc));
            roaring_bitmap_free(acc);
        }
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<CppArrayRunFoldState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>(repeat * kArrayRunFoldOperands);
    e.inner_reps     = kArrayRunFoldInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_array_run_and_fold_shared(std::size_t repeat) { register_cpp_array_run_and_fold_shared_registrar<Arm>::run(repeat); }


// ========================================================================
// Shared run-encoded accumulator, single AND (run∩array / run∩bitset)
//
// The complement of ArrayRunAndFold above: a downstream engine's N-way AND
// fold seeds its accumulator as a shallow COW copy of a STORAGE-OPTIMIZE()D
// bitmap, so the hot pair has the RUN container on the LEFT (accumulator)
// side — probe counts on the run-heavy witness model put run×array and
// run×bitset AND at ~30x the array×run volume. Each repeat copies the shared seed (rc > 1) and
// performs ONE in-place AND, so the run-left pair is exercised every
// iteration (a fold would convert the accumulator to array after step one).
// ========================================================================

template <class Arm>
struct FrsrRunAccumState {
    using TestBitmap32 = typename Arm::bitmap;
    TestBitmap32 seed;      // run-encoded after optimize()
    TestBitmap32 array_op;  // sparse -> array-encoded
    TestBitmap32 bitset_op; // dense  -> bitset-encoded
};

template <class Arm>
struct CppRunAccumState {
    roaring_bitmap_t *seed{};
    roaring_bitmap_t *array_op{};
    roaring_bitmap_t *bitset_op{};

    ~CppRunAccumState() {
        roaring_bitmap_free(seed);
        roaring_bitmap_free(array_op);
        roaring_bitmap_free(bitset_op);
    }
};

template <class Arm>
static void *make_frsr_run_accum_state() {
    auto *s = new FrsrRunAccumState<Arm>;
    auto const domain = kArrayRunFoldNumRuns * kArrayRunFoldStride;
    for (std::size_t run = 0; run < kArrayRunFoldNumRuns; ++run) {
        auto const begin = static_cast<std::uint32_t>(run * kArrayRunFoldStride + 7);
        s->seed.add_closed_range(begin, static_cast<std::uint32_t>(begin + kArrayRunFoldRunLength - 1));
    }
    s->seed.optimize();
    for (std::size_t v = 0; v < domain; v += 3) {
        (void)s->array_op.add(static_cast<std::uint32_t>(v));
    }
    for (std::size_t v = 0; v < domain; v += 2) {
        (void)s->bitset_op.add(static_cast<std::uint32_t>(v));
    }
    return s;
}

template <class Arm>
static void *make_cpp_run_accum_state() {
    auto *s = new CppRunAccumState<Arm>;
    s->seed      = roaring_bitmap_create();
    s->array_op  = roaring_bitmap_create();
    s->bitset_op = roaring_bitmap_create();
    auto const domain = kArrayRunFoldNumRuns * kArrayRunFoldStride;
    for (std::size_t run = 0; run < kArrayRunFoldNumRuns; ++run) {
        auto const begin = static_cast<std::uint32_t>(run * kArrayRunFoldStride + 7);
        roaring_bitmap_add_range_closed(s->seed, begin, static_cast<std::uint32_t>(begin + kArrayRunFoldRunLength - 1));
    }
    roaring_bitmap_run_optimize(s->seed);
    roaring_bitmap_set_copy_on_write(s->seed, true);
    for (std::size_t v = 0; v < domain; v += 3) {
        roaring_bitmap_add(s->array_op, static_cast<std::uint32_t>(v));
    }
    for (std::size_t v = 0; v < domain; v += 2) {
        roaring_bitmap_add(s->bitset_op, static_cast<std::uint32_t>(v));
    }
    return s;
}

template <class Arm, typename Arm::bitmap FrsrRunAccumState<Arm>::*Operand>
static int64_t run_frsr_run_accum(void *sv, std::size_t const repeat) {
    auto *s = static_cast<FrsrRunAccumState<Arm> *>(sv);
    int64_t checksum = 0;
    for (std::size_t i = 0; i < repeat; ++i) {
        typename Arm::bitmap acc{ s->seed };   // shallow COW copy: run-left, rc > 1
        acc &= s->*Operand;
        checksum += static_cast<int64_t>(acc.size());
    }
    return checksum;
}

template <class Arm, roaring_bitmap_t *CppRunAccumState<Arm>::*Operand>
static int64_t run_cpp_run_accum(void *sv, std::size_t const repeat) {
    auto *s = static_cast<CppRunAccumState<Arm> *>(sv);
    int64_t checksum = 0;
    for (std::size_t i = 0; i < repeat; ++i) {
        auto *acc = Arm::copy(s->seed);   // COW-shallow
        roaring_bitmap_and_inplace(acc, s->*Operand);
        checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(acc));
        roaring_bitmap_free(acc);
    }
    return checksum;
}

template <class Arm>
struct register_run_accum_and_frsr_registrar {
    static void run(std::size_t repeat) {
        struct Variant { const char *op; const char *overlap; int64_t (*run)(void *, std::size_t); };
        static constexpr Variant variants[]{
            { "RunArrayAndShared",  "runXarray",  run_frsr_run_accum<Arm, &FrsrRunAccumState<Arm>::array_op>  },
            { "RunBitsetAndShared", "runXbitset", run_frsr_run_accum<Arm, &FrsrRunAccumState<Arm>::bitset_op> },
        };
        for (auto const &v : variants) {
            Entry e;
            e.name        = fmt_so(Arm::label(), v.op, repeat, v.overlap);
            e.description = std::string(Arm::label()) + " single in-place AND per iteration from a shared "
                             "(COW, rc > 1) run-encoded accumulator — a downstream N-way AND fold seed shape.";
            e.setup       = make_frsr_run_accum_state<Arm>;
            e.run         = [run = v.run, repeat](void *sv) -> int64_t { return run(sv, repeat); };
            e.teardown    = [](void *sv) { delete static_cast<FrsrRunAccumState<Arm> *>(sv); };
            e.ops_per_run    = static_cast<int64_t>(repeat);
            e.inner_reps     = kArrayRunFoldInnerReps;
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }
    }
};

#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct register_run_accum_and_cpp_registrar {
    static void run(std::size_t repeat) {
        struct Variant { const char *op; const char *overlap; int64_t (*run)(void *, std::size_t); };
        static constexpr Variant variants[]{
            { "RunArrayAndShared",  "runXarray",  run_cpp_run_accum<Arm, &CppRunAccumState<Arm>::array_op>  },
            { "RunBitsetAndShared", "runXbitset", run_cpp_run_accum<Arm, &CppRunAccumState<Arm>::bitset_op> },
        };
        for (auto const &v : variants) {
            Entry e;
            e.name        = fmt_so(Arm::label(), v.op, repeat, v.overlap);
            e.description = std::string(Arm::label()) + " single in-place AND per iteration from a shared "
                             "(COW, rc > 1) run-encoded accumulator — a downstream N-way AND fold seed shape.";
            e.setup       = make_cpp_run_accum_state<Arm>;
            e.run         = [run = v.run, repeat](void *sv) -> int64_t { return run(sv, repeat); };
            e.teardown    = [](void *sv) { delete static_cast<CppRunAccumState<Arm> *>(sv); };
            e.ops_per_run    = static_cast<int64_t>(repeat);
            e.inner_reps     = kArrayRunFoldInnerReps;
            e.reusable_state = true;
            g_benchmarks.push_back(std::move(e));
        }
    }
};
#endif

static void register_run_accum_and(std::size_t repeat) {
    arms::for_each_frsr<register_run_accum_and_frsr_registrar>(repeat);
#if FRSR_ROARING_HAS_CROARING
    arms::for_each_croaring<register_run_accum_and_cpp_registrar>(repeat);
#endif
}


// ========================================================================
// Skewed-size repeated intersection
//
// The Union/Intersection/Difference families above always build BOTH operands
// at the same `count` — array∩array is always size-balanced there. Real
// downstream workloads (a differential profiling investigation) intersect a
// small selection/filter array (tens of elements) against a large near-
// array_to_bitset_threshold-sized array container (thousands of elements) at
// very high call volume — e.g. one downstream workload calls
// combine_array_array_into a very large number of times for bit_and alone, with a
// meaningful fraction of those calls at a small:large size ratio >= 64 (CRoaring's own array-vs-array
// skewed-intersection gate, `array_container_intersection`,
// deps/croaring/src/containers/array.c). A balanced-size bench never exercises
// that shape, so it never caught frsr lacking CRoaring's
// intersect_skewed_uint16 binary-search fast path (O(small*log(large)) vs the
// O(small+large) linear merge frsr always ran) — this family closes that gap.
//
// Large operand = a single contiguous run of kSkewedLargeSize values (kept as
// an ARRAY container, not run-encoded: TestBitmap32's default
// run_selection_eager only auto-run-encodes via the smallest-serialized-size
// estimate at container-build time, and a plain array under the
// array_to_bitset_threshold beats a 1-run encoding on that estimate here).
// Small operand = kSkewedSmallSize values drawn across TWICE the large
// operand's range, so roughly half fall inside (real matches, non-trivial
// merge work) and half fall outside (misses) — not a degenerate all-hit
// membership test. The runs take kSkewedDraws such operands in turn, so the
// search outcomes of one operand do not repeat run after run.
// ========================================================================

static constexpr std::size_t kSkewedLargeSize  = 4'000;   // just under the 4096 array/bitset threshold
static constexpr std::size_t kSkewedSmallSize  = 40;      // ratio = 100, well above the 64 skew gate
static constexpr int         kSkewedInnerReps  = 5;
static constexpr std::size_t kSkewedDraws      = 4096;

static std::vector<std::vector<std::uint32_t>> const & skewed_small_draws() {
    static auto const draws{ [] {
        std::mt19937_64 rng{ 0x5eed'5ca1'ab1eULL };
        std::vector<std::vector<std::uint32_t>> result( kSkewedDraws );
        for ( auto & draw : result ) {
            while ( draw.size() < kSkewedSmallSize ) {
                auto const value{ static_cast<std::uint32_t>( rng() % ( 2 * kSkewedLargeSize ) ) };
                if ( std::ranges::find( draw, value ) == draw.end() ) { draw.push_back( value ); }
            }
            std::ranges::sort( draw );
        }
        return result;
    }() };
    return draws;
}

template <class Arm>
struct FrsrSkewedState {
    using TestBitmap32 = typename Arm::bitmap;
    TestBitmap32 large;
    std::vector<TestBitmap32> small;
    std::size_t turn{};
};

template <class Arm>
struct register_frsr_skewed_intersect_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new FrsrSkewedState<Arm>;
        for (std::size_t i = 0; i < kSkewedLargeSize; ++i) {
            std::ignore = s->large.add(static_cast<std::uint32_t>(i));
        }
        for (auto const & draw : skewed_small_draws()) {
            auto & small = s->small.emplace_back();
            for (auto const value : draw) { std::ignore = small.add(value); }
        }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<FrsrSkewedState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "SkewedIntersect", repeat, "skew100x");
    e.description = "frsr::roaring::bitmap<uint32_t> operator& between a " +
                     std::to_string(kSkewedLargeSize) + "-element array and a " +
                     std::to_string(kSkewedSmallSize) + "-element array (ratio " +
                     std::to_string(kSkewedLargeSize / kSkewedSmallSize) +
                     "x), called " + std::to_string(repeat) + " times per timed run — "
                     "reproduces a downstream real-workload array-intersect size shape "
                     "(differential-profiling finding).";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<FrsrSkewedState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            TestBitmap32 r = s->small[s->turn] & s->large;
            s->turn = s->turn + 1 == s->small.size() ? 0 : s->turn + 1;
            checksum += static_cast<int64_t>(r.size());
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kSkewedInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_skewed_intersect(std::size_t repeat) { register_frsr_skewed_intersect_registrar<Arm>::run(repeat); }


#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct CppSkewedState {
    roaring_bitmap_t *large{};
    std::vector<roaring_bitmap_t *> small;
    std::size_t turn{};

    ~CppSkewedState() {
        roaring_bitmap_free(large);
        for (auto * const bitmap : small) { roaring_bitmap_free(bitmap); }
    }
};

template <class Arm>
struct register_cpp_skewed_intersect_registrar {
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new CppSkewedState<Arm>;
        s->large = Arm::create();
        // Individual adds, NOT add_range_closed: add_range materializes a RUN
        // container, which routes roaring_bitmap_and through the trivial
        // run∩array path instead of the skewed array∩array kernel this bench
        // exists to compare (found 2026-07: the run-container cpp arm looked
        // ~3.7x faster on M1 than frsr's array∩array — a representation
        // mismatch, not a kernel gap).
        for (std::size_t i = 0; i < kSkewedLargeSize; ++i) {
            roaring_bitmap_add(s->large, static_cast<std::uint32_t>(i));
        }
        for (auto const & draw : skewed_small_draws()) {
            auto * const small = s->small.emplace_back(Arm::create());
            for (auto const value : draw) { roaring_bitmap_add(small, value); }
        }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<CppSkewedState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "SkewedIntersect", repeat, "skew100x");
    e.description = "CRoaring roaring_bitmap_and() — apples-to-apples counterpart of the "
                     "frsr SkewedIntersect scenario (exercises CRoaring's own "
                     "array_container_intersection skewed/binary-search gate).";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<CppSkewedState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            auto *r = roaring_bitmap_and(s->small[s->turn], s->large);
            s->turn = s->turn + 1 == s->small.size() ? 0 : s->turn + 1;
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kSkewedInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_skewed_intersect(std::size_t repeat) { register_cpp_skewed_intersect_registrar<Arm>::run(repeat); }

#endif // FRSR_ROARING_HAS_CROARING

// ========================================================================
// Mid-skew array∩array repeated intersection (the kSimdArrayIntersect shape)
//
// The SkewedIntersect family above covers the >=64x ratio that resolves via the
// binary-search fast path. A shape probe on a downstream engine's live workload
// showed the dominant array∩array population is different: a large volume of
// bit_and calls with a mid-size, moderately-skewed operand profile (few-hundred
// vs few-thousand elements — below the skew gate), i.e. it rides the linear
// merge / SSE4.2 kernel path. The scalar merge loop alone was a large fraction
// of that workload's self time; this family pins that shape so
// kSimdArrayIntersect decisions are measured on it (enabling the kernel gave a
// large win on x86).
// ========================================================================

static constexpr std::size_t kMidSkewLargeSize = 1'600;
static constexpr std::size_t kMidSkewSmallSize = 600;    // ratio ~2.7, well below the 64 skew gate
static constexpr int         kMidSkewInnerReps = 5;

template <class Arm>
struct FrsrMidSkewState {
    using TestBitmap32 = typename Arm::bitmap;
    TestBitmap32 large;
    TestBitmap32 small;
};

template <class Arm>
struct register_frsr_midskew_intersect_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new FrsrMidSkewState<Arm>;
        for (std::size_t i = 0; i < kMidSkewLargeSize; ++i) {
            std::ignore = s->large.add(static_cast<std::uint32_t>(i * 2));  // strided: array-encoded, not run-friendly
        }
        std::size_t const stride = (2 * 2 * kMidSkewLargeSize) / kMidSkewSmallSize;
        for (std::size_t i = 0; i < kMidSkewSmallSize; ++i) {
            std::ignore = s->small.add(static_cast<std::uint32_t>(i * stride));  // ~half land inside the large range
        }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<FrsrMidSkewState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "MidSkewIntersect", repeat, "skew3x");
    e.description = "frsr::roaring::bitmap<uint32_t> operator& between a " +
                     std::to_string(kMidSkewLargeSize) + "-element array and a " +
                     std::to_string(kMidSkewSmallSize) + "-element array (ratio ~3x, below the "
                     "skew gate — rides the linear/SSE4.2 merge), called " +
                     std::to_string(repeat) + " times per timed run — reproduces the dominant "
                     "downstream array-intersect shape.";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<FrsrMidSkewState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            TestBitmap32 r = s->small & s->large;
            checksum += static_cast<int64_t>(r.size());
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kMidSkewInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_midskew_intersect(std::size_t repeat) { register_frsr_midskew_intersect_registrar<Arm>::run(repeat); }


#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct CppMidSkewState {
    roaring_bitmap_t *large{};
    roaring_bitmap_t *small{};

    ~CppMidSkewState() {
        roaring_bitmap_free(large);
        roaring_bitmap_free(small);
    }
};

template <class Arm>
struct register_cpp_midskew_intersect_registrar {
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new CppMidSkewState<Arm>;
        s->large = Arm::create();
        s->small = Arm::create();
        for (std::size_t i = 0; i < kMidSkewLargeSize; ++i) {
            roaring_bitmap_add(s->large, static_cast<std::uint32_t>(i * 2));
        }
        std::size_t const stride = (2 * 2 * kMidSkewLargeSize) / kMidSkewSmallSize;
        for (std::size_t i = 0; i < kMidSkewSmallSize; ++i) {
            roaring_bitmap_add(s->small, static_cast<std::uint32_t>(i * stride));
        }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<CppMidSkewState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "MidSkewIntersect", repeat, "skew3x");
    e.description = "CRoaring roaring_bitmap_and() — apples-to-apples counterpart of the "
                     "frsr MidSkewIntersect scenario (CRoaring routes it through its "
                     "intersect_vector16 SIMD kernel).";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<CppMidSkewState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            auto *r = roaring_bitmap_and(s->small, s->large);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kMidSkewInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_midskew_intersect(std::size_t repeat) { register_cpp_midskew_intersect_registrar<Arm>::run(repeat); }

#endif // FRSR_ROARING_HAS_CROARING

// ========================================================================
// Mixed array/bitset repeated intersection (filter_array_bitset kernel)
//
// The Union/Intersection/Difference families above never force a bitset
// container on one side while keeping an array container on the other — both
// operands always cross the array_to_bitset_threshold together. Real
// downstream workloads (a differential-profiling investigation) hit
// exactly this shape at high call volume: a dense dimension/date range
// (bitset-encoded) intersected against a small selection/filter array. This
// family pins the array∩bitset membership-test kernel (filter_array_bitset /
// CRoaring's array_bitset_container_intersection) directly, catching the
// mispredicting-branch regression that investigation found and fixed
// (frsr gated the output write behind an `if`; CRoaring's own kernel
// deliberately avoids that branch with an unconditional store + arithmetic
// advance — see mixed_intersection.c's inline comment on the same kernel).
// ========================================================================

static constexpr std::size_t kMixedBitsetDenseSize = 32'768;  // half of a 65536 chunk: well past the 4096 array/bitset threshold
static constexpr std::size_t kMixedArraySmallSize  = 64;      // stays array-encoded; strided across the dense range for an unpredictable hit/miss pattern
static constexpr int         kMixedInnerReps       = 5;

template <class Arm>
struct FrsrMixedArrayBitsetState {
    using TestBitmap32 = typename Arm::bitmap;
    TestBitmap32 dense;
    TestBitmap32 sparse;
};

template <class Arm>
struct register_frsr_mixed_array_bitset_intersect_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new FrsrMixedArrayBitsetState<Arm>;
        for (std::size_t i = 0; i < kMixedBitsetDenseSize; ++i) {
            std::ignore = s->dense.add(static_cast<std::uint32_t>(2 * i));  // every other value -> bitset container, ~50% hit rate for the array side
        }
        std::size_t const stride = (2 * kMixedBitsetDenseSize) / kMixedArraySmallSize;
        for (std::size_t i = 0; i < kMixedArraySmallSize; ++i) {
            std::ignore = s->sparse.add(static_cast<std::uint32_t>(i * stride));
        }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<FrsrMixedArrayBitsetState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "MixedArrayBitsetIntersect", repeat, "arrayXbitset");
    e.description = "frsr::roaring::bitmap<uint32_t> operator& between a " +
                     std::to_string(kMixedArraySmallSize) + "-element array and a " +
                     std::to_string(kMixedBitsetDenseSize) + "-element bitset-encoded operand, "
                     "called " + std::to_string(repeat) + " times per timed run — reproduces a "
                     "downstream real-workload array-vs-bitset intersect shape "
                     "(differential-profiling finding, filter_array_bitset kernel).";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<FrsrMixedArrayBitsetState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            TestBitmap32 r = s->sparse & s->dense;
            checksum += static_cast<int64_t>(r.size());
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kMixedInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_mixed_array_bitset_intersect(std::size_t repeat) { register_frsr_mixed_array_bitset_intersect_registrar<Arm>::run(repeat); }


// ===================== PER-CHUNK ENVELOPE =====================
// Isolates the cost of PRODUCING A RESULT BITMAP from the cost of the kernels
// that fill it. Profiling put 84% of the array x bitset gap outside the kernel
// (result construct/teardown, the grow chain) and cycle-weighting on two
// platforms puts each library's OWN envelope code at frsr 1.5-1.9x CRoaring
// while frsr's libc allocator time is 0.75x — but every existing band mixes
// that envelope with real kernel work, so neither half can be moved without
// the other's noise.
//
// The shape: both operands hold `chunks` distinct 2^16 chunks, and each chunk
// holds only kEnvelopePerChunkCard elements, of which one matches. The kernel
// therefore does almost nothing per chunk while the walk still emits a chunk,
// so ns/chunk is dominated by: allocate/claim a result container, write one
// value, append the key+handle to the result's parallel arrays, and later tear
// the whole result down. That is exactly the envelope.
//
// Each result also pays a fixed cost that does not scale with chunks (the
// result bitmap, its chunk table, the intersect prologue), so a single chunk
// count mixes the two. The band is therefore registered over a sweep of chunk
// counts, each timed run producing about the same number of result chunks
// (kChunkResultsPerRun), so every point gets comparable timed work. Read a
// band's ns per chunk (ops_per_run = chunks x results) across the sweep as
// time_per_result(chunks) = intercept + slope * chunks: the slope is the
// per-chunk envelope this band exists to measure, the intercept the per-result
// fixed cost (bench/tools/band_slope.py fits both per arm). Compare frsr and
// CRoaring on the slope and intercept rather than on one chunk count, and on
// ratios rather than absolutes, which are allocator-dependent.
namespace envelope {

static constexpr std::size_t kCard               { 4 };     // elements per chunk per side
static constexpr std::size_t kChunkResultsPerRun { 4096 };  // result chunks produced per timed run
static constexpr int         kInnerReps          { 1000 };

// Results per timed run for a chunk count: as many as fit kChunkResultsPerRun, at least one.
[[nodiscard]] static constexpr std::size_t results_per_run(std::size_t const chunks) noexcept {
    return std::max<std::size_t>(1, kChunkResultsPerRun / std::max<std::size_t>(1, chunks));
}

template <class Arm>
struct FrsrState {
    using TestBitmap32 = typename Arm::bitmap;
    TestBitmap32 a, b;
};

template <class Arm>
struct register_frsr_envelope_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t chunks) {
    Entry e;
    char buf[128];
    snprintf(buf, sizeof(buf), "set_ops/%sEnvelopePerChunk/chunks=%zu", Arm::label(), chunks);
    e.name        = buf;
    e.description = "frsr per-chunk result-envelope cost: intersect two bitmaps spanning " +
                    std::to_string(chunks) + " chunks holding " + std::to_string(kCard) +
                    " elements each (one matching), so the per-chunk kernel work is negligible and "
                    "the time is result container allocation, key+handle append and teardown.";
    e.setup       = [chunks]() -> void * {
        auto *s = new FrsrState<Arm>;
        for (std::size_t c = 0; c < chunks; ++c) {
            auto const base = static_cast<std::uint32_t>(c) * 65536U;
            for (std::size_t i = 0; i < kCard; ++i) {
                std::ignore = s->a.add(base + static_cast<std::uint32_t>(i) * 3U);
                std::ignore = s->b.add(base + static_cast<std::uint32_t>(i) * 5U);   // only i==0 coincides
            }
        }
        return s;
    };
    e.run         = [results = results_per_run(chunks)](void *sv) -> int64_t {
        auto *s = static_cast<FrsrState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < results; ++i) {
            TestBitmap32 r = s->a & s->b;      // fresh result: the whole envelope, per chunk
            checksum += static_cast<int64_t>(r.size());
        }                                       // ... and its teardown
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<FrsrState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>(chunks * results_per_run(chunks));
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_envelope(std::size_t chunks) { register_frsr_envelope_registrar<Arm>::run(chunks); }

#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct CppState { roaring_bitmap_t *a{ nullptr }, *b{ nullptr };
                  ~CppState() { if (a) roaring_bitmap_free(a); if (b) roaring_bitmap_free(b); } };

template <class Arm>
struct register_cpp_envelope_registrar {
    static void run(std::size_t chunks) {
    Entry e;
    char buf[128];
    snprintf(buf, sizeof(buf), "set_ops/%sEnvelopePerChunk/chunks=%zu", Arm::label(), chunks);
    e.name        = buf;
    e.description = "CRoaring counterpart of the per-chunk result-envelope band.";
    e.setup       = [chunks]() -> void * {
        auto *s = new CppState<Arm>;
        s->a = Arm::create(); s->b = Arm::create();
        for (std::size_t c = 0; c < chunks; ++c) {
            auto const base = static_cast<std::uint32_t>(c) * 65536U;
            for (std::size_t i = 0; i < kCard; ++i) {
                roaring_bitmap_add(s->a, base + static_cast<std::uint32_t>(i) * 3U);
                roaring_bitmap_add(s->b, base + static_cast<std::uint32_t>(i) * 5U);
            }
        }
        return s;
    };
    e.run         = [results = results_per_run(chunks)](void *sv) -> int64_t {
        auto *s = static_cast<CppState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < results; ++i) {
            auto *r = roaring_bitmap_and(s->a, s->b);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
        }
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<CppState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>(chunks * results_per_run(chunks));
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_envelope(std::size_t chunks) { register_cpp_envelope_registrar<Arm>::run(chunks); }
#endif

} // namespace envelope


// Clustered counterpart of the intersect scenario above: the strided 64-key shape
// has exactly one key per 64-bit bitset word (zero word reuse — worst case for the
// word-cached filter kernel), while real downstream arrays are hundreds-to-thousands
// of keys over a chunk with dense bitset regions. This shape pins the win case:
// 4096 keys at stride 16 (4 keys share each word) against a bitset whose lower
// half is a solid range (all-ones words -> bulk-copy shortcut) and upper half is
// empty (zero words -> bulk-skip shortcut).
static constexpr std::size_t kMixedClusteredArraySize = 4'096;

template <class Arm>
struct register_frsr_mixed_array_bitset_intersect_clustered_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new FrsrMixedArrayBitsetState<Arm>;
        for (std::size_t i = 0; i < kMixedBitsetDenseSize; ++i) {
            std::ignore = s->dense.add(static_cast<std::uint32_t>(i));  // solid [0, 32768) -> all-ones words below, zero words above
        }
        for (std::size_t i = 0; i < kMixedClusteredArraySize; ++i) {
            std::ignore = s->sparse.add(static_cast<std::uint32_t>(i * 16));  // 4 keys per word, spans [0, 65536)
        }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<FrsrMixedArrayBitsetState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "MixedArrayBitsetIntersectClustered", repeat, "wordreuse");
    e.description = "frsr::roaring::bitmap<uint32_t> operator& between a " +
                     std::to_string(kMixedClusteredArraySize) + "-element stride-16 array and a "
                     "solid-range bitset-encoded operand — word-reuse + all-ones/zero-word "
                     "shortcut shape of the word-cached array-vs-bitset filter kernel.";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<FrsrMixedArrayBitsetState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            TestBitmap32 r = s->sparse & s->dense;
            checksum += static_cast<int64_t>(r.size());
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kMixedInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_mixed_array_bitset_intersect_clustered(std::size_t repeat) { register_frsr_mixed_array_bitset_intersect_clustered_registrar<Arm>::run(repeat); }


// Small-run ∩ bitset: a run-encoded operand of modest cardinality against a
// bitset-encoded operand — pins the extract_small_run_bitset ctz-walk arm of
// combine_containers (result emitted as an array container) vs the previous
// full-word_array bitset materialization, and vs CRoaring's run×bitset path.
static constexpr std::size_t kRunBitsetNumRuns   = 64;
static constexpr std::size_t kRunBitsetRunLength = 32;   // 64 runs x 32 = 2048 values, well under the 4096 array threshold
static constexpr std::size_t kRunBitsetStride    = 1'024; // spans [0, 65536) — one chunk

template <class Arm>
struct register_frsr_run_bitset_intersect_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new FrsrMixedArrayBitsetState<Arm>;
        for (std::size_t i = 0; i < kMixedBitsetDenseSize; ++i) {
            std::ignore = s->dense.add(static_cast<std::uint32_t>(i));  // solid [0, 32768) -> bitset container
        }
        for (std::size_t run = 0; run < kRunBitsetNumRuns; ++run) {
            auto const begin = static_cast<std::uint32_t>(run * kRunBitsetStride);
            s->sparse.add_closed_range(begin, static_cast<std::uint32_t>(begin + kRunBitsetRunLength - 1));
        }
        s->sparse.optimize();  // force run encoding
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<FrsrMixedArrayBitsetState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "RunBitsetIntersect", repeat, "runXbitset");
    e.description = "frsr::roaring::bitmap<uint32_t> operator& between a run-encoded operand "
                     "(" + std::to_string(kRunBitsetNumRuns) + " runs x " +
                     std::to_string(kRunBitsetRunLength) + " values) and a " +
                     std::to_string(kMixedBitsetDenseSize) + "-element bitset-encoded operand — "
                     "small-run-vs-bitset combine arm (array-result ctz extraction).";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<FrsrMixedArrayBitsetState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            TestBitmap32 r = s->sparse & s->dense;
            checksum += static_cast<int64_t>(r.size());
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kMixedInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_run_bitset_intersect(std::size_t repeat) { register_frsr_run_bitset_intersect_registrar<Arm>::run(repeat); }


// array\bitset (andnot) counterpart of the intersect scenario above: same operands,
// same combine_containers array∩bitset arm, but keep_matches == false — pins the
// difference route of the D2a direct-fill path (filter_array_bitset_into into the
// result payload, no scratch + no scratch→payload copy).
template <class Arm>
struct register_frsr_mixed_array_bitset_andnot_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new FrsrMixedArrayBitsetState<Arm>;
        for (std::size_t i = 0; i < kMixedBitsetDenseSize; ++i) {
            std::ignore = s->dense.add(static_cast<std::uint32_t>(2 * i));
        }
        std::size_t const stride = (2 * kMixedBitsetDenseSize) / kMixedArraySmallSize;
        for (std::size_t i = 0; i < kMixedArraySmallSize; ++i) {
            std::ignore = s->sparse.add(static_cast<std::uint32_t>(i * stride));
        }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<FrsrMixedArrayBitsetState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "MixedArrayBitsetAndnot", repeat, "arrayXbitset");
    e.description = "frsr::roaring::bitmap<uint32_t> operator- (array \\ bitset) between a " +
                     std::to_string(kMixedArraySmallSize) + "-element array and a " +
                     std::to_string(kMixedBitsetDenseSize) + "-element bitset-encoded operand, "
                     "called " + std::to_string(repeat) + " times per timed run — the andnot route "
                     "of the D2a array∩bitset direct-fill combine arm.";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<FrsrMixedArrayBitsetState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            TestBitmap32 r = s->sparse - s->dense;
            checksum += static_cast<int64_t>(r.size());
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kMixedInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_mixed_array_bitset_andnot(std::size_t repeat) { register_frsr_mixed_array_bitset_andnot_registrar<Arm>::run(repeat); }


// In-place operator&= counterpart: exercises the same array∩bitset combine arm via
// the bitmap's in-place intersect fallthrough (combine_containers_for_policy), the
// other live caller of the D2a path in real downstream filtering.
template <class Arm>
struct register_frsr_mixed_array_bitset_intersect_inplace_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new FrsrMixedArrayBitsetState<Arm>;
        for (std::size_t i = 0; i < kMixedBitsetDenseSize; ++i) {
            std::ignore = s->dense.add(static_cast<std::uint32_t>(2 * i));
        }
        std::size_t const stride = (2 * kMixedBitsetDenseSize) / kMixedArraySmallSize;
        for (std::size_t i = 0; i < kMixedArraySmallSize; ++i) {
            std::ignore = s->sparse.add(static_cast<std::uint32_t>(i * stride));
        }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<FrsrMixedArrayBitsetState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "MixedArrayBitsetIntersectInplace", repeat, "arrayXbitset");
    e.description = "frsr::roaring::bitmap<uint32_t> operator&= (in-place array∩bitset) — copies "
                     "the sparse array operand then intersects the dense bitset in place, " +
                     std::to_string(repeat) + " times per timed run; pins the operator&= "
                     "fallthrough route of the D2a array∩bitset combine arm.";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<FrsrMixedArrayBitsetState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            TestBitmap32 r = s->sparse;
            r &= s->dense;
            checksum += static_cast<int64_t>(r.size());
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kMixedInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_mixed_array_bitset_intersect_inplace(std::size_t repeat) { register_frsr_mixed_array_bitset_intersect_inplace_registrar<Arm>::run(repeat); }


// Sole-referent (rc==1) in-place array\bitset — the operator-= twin of the D1a
// fast path below. The sparse array sits on ODD values while the dense bitset
// holds EVEN ones, so `sparse -= dense` removes nothing: idempotent, repeatable,
// and alloc-free on the rc==1 branch while still walking the full filter kernel
// with keep_matches == false.
template <class Arm>
struct register_frsr_mixed_array_bitset_subtract_unique_inplace_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new FrsrMixedArrayBitsetState<Arm>;
        for (std::size_t i = 0; i < kMixedBitsetDenseSize; ++i) {
            std::ignore = s->dense.add(static_cast<std::uint32_t>(2 * i));
        }
        std::size_t const stride = (2 * kMixedBitsetDenseSize) / kMixedArraySmallSize;
        for (std::size_t i = 0; i < kMixedArraySmallSize; ++i) {
            std::ignore = s->sparse.add(static_cast<std::uint32_t>(i * stride + 1));  // odd ⇒ disjoint from dense
        }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<FrsrMixedArrayBitsetState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "MixedArrayBitsetSubtractUniqueInplace", repeat, "arrayXbitset");
    e.description = "frsr::roaring::bitmap<uint32_t> operator-= on a UNIQUELY-OWNED (rc==1) " +
                     std::to_string(kMixedArraySmallSize) + "-element array minus a " +
                     std::to_string(kMixedBitsetDenseSize) + "-element bitset (disjoint, idempotent), " +
                     std::to_string(repeat) + " times per timed run — isolates the sole-referent "
                     "in-place array\\bitset filter (zero allocation, no fresh container_handle).";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<FrsrMixedArrayBitsetState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            s->sparse -= s->dense;  // sole-owned, disjoint → rc==1 in-place, alloc-free
            checksum += static_cast<int64_t>(s->sparse.size());
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kMixedInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_mixed_array_bitset_subtract_unique_inplace(std::size_t repeat) { register_frsr_mixed_array_bitset_subtract_unique_inplace_registrar<Arm>::run(repeat); }


// Sole-referent (rc==1) in-place array∩bitset — the D1a fast path. The array is
// uniquely owned (never copied ⇒ no CoW clone) and sparse ⊂ dense, so `sparse &=
// dense` is idempotent and compacts in place with ZERO allocation, repeatable
// across reps. Contrast MixedArrayBitsetIntersectInplace above, whose `r = sparse`
// shares the payload (rc==2) and forces the one-time clone-on-write path.
template <class Arm>
struct register_frsr_mixed_array_bitset_filter_unique_inplace_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new FrsrMixedArrayBitsetState<Arm>;
        for (std::size_t i = 0; i < kMixedBitsetDenseSize; ++i) {
            std::ignore = s->dense.add(static_cast<std::uint32_t>(2 * i));
        }
        std::size_t const stride = (2 * kMixedBitsetDenseSize) / kMixedArraySmallSize;
        for (std::size_t i = 0; i < kMixedArraySmallSize; ++i) {
            std::ignore = s->sparse.add(static_cast<std::uint32_t>(i * stride));  // sparse ⊂ dense ⇒ &= is idempotent
        }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<FrsrMixedArrayBitsetState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "MixedArrayBitsetFilterUniqueInplace", repeat, "arrayXbitset");
    e.description = "frsr::roaring::bitmap<uint32_t> operator&= on a UNIQUELY-OWNED (rc==1) " +
                     std::to_string(kMixedArraySmallSize) + "-element array intersected with a " +
                     std::to_string(kMixedBitsetDenseSize) + "-element bitset (sparse ⊂ dense, "
                     "idempotent), " + std::to_string(repeat) + " times per timed run — isolates the "
                     "D1a sole-referent in-place filter (zero allocation, no fresh container_handle).";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<FrsrMixedArrayBitsetState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            s->sparse &= s->dense;  // sole-owned, idempotent → rc==1 in-place, alloc-free
            checksum += static_cast<int64_t>(s->sparse.size());
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kMixedInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_mixed_array_bitset_filter_unique_inplace(std::size_t repeat) { register_frsr_mixed_array_bitset_filter_unique_inplace_registrar<Arm>::run(repeat); }


#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct CppMixedArrayBitsetState {
    roaring_bitmap_t *dense{};
    roaring_bitmap_t *sparse{};

    ~CppMixedArrayBitsetState() {
        roaring_bitmap_free(dense);
        roaring_bitmap_free(sparse);
    }
};

template <class Arm>
struct register_cpp_mixed_array_bitset_intersect_clustered_registrar {
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new CppMixedArrayBitsetState<Arm>;
        s->dense  = Arm::create();
        s->sparse = Arm::create();
        for (std::size_t i = 0; i < kMixedBitsetDenseSize; ++i) {
            roaring_bitmap_add(s->dense, static_cast<std::uint32_t>(i));
        }
        for (std::size_t i = 0; i < kMixedClusteredArraySize; ++i) {
            roaring_bitmap_add(s->sparse, static_cast<std::uint32_t>(i * 16));
        }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<CppMixedArrayBitsetState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "MixedArrayBitsetIntersectClustered", repeat, "wordreuse");
    e.description = "CRoaring roaring_bitmap_and() — apples-to-apples counterpart of the "
                     "frsr MixedArrayBitsetIntersectClustered scenario.";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<CppMixedArrayBitsetState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            auto *r = roaring_bitmap_and(s->sparse, s->dense);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kMixedInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_mixed_array_bitset_intersect_clustered(std::size_t repeat) { register_cpp_mixed_array_bitset_intersect_clustered_registrar<Arm>::run(repeat); }


template <class Arm>
struct register_cpp_run_bitset_intersect_registrar {
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new CppMixedArrayBitsetState<Arm>;
        s->dense  = Arm::create();
        s->sparse = Arm::create();
        for (std::size_t i = 0; i < kMixedBitsetDenseSize; ++i) {
            roaring_bitmap_add(s->dense, static_cast<std::uint32_t>(i));
        }
        for (std::size_t run = 0; run < kRunBitsetNumRuns; ++run) {
            auto const begin = static_cast<std::uint32_t>(run * kRunBitsetStride);
            roaring_bitmap_add_range_closed(s->sparse, begin, static_cast<std::uint32_t>(begin + kRunBitsetRunLength - 1));
        }
        roaring_bitmap_run_optimize(s->sparse);
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<CppMixedArrayBitsetState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "RunBitsetIntersect", repeat, "runXbitset");
    e.description = "CRoaring roaring_bitmap_and() — apples-to-apples counterpart of the "
                     "frsr RunBitsetIntersect scenario.";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<CppMixedArrayBitsetState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            auto *r = roaring_bitmap_and(s->sparse, s->dense);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kMixedInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_run_bitset_intersect(std::size_t repeat) { register_cpp_run_bitset_intersect_registrar<Arm>::run(repeat); }


template <class Arm>
struct register_cpp_mixed_array_bitset_intersect_registrar {
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new CppMixedArrayBitsetState<Arm>;
        s->dense  = Arm::create();
        s->sparse = Arm::create();
        for (std::size_t i = 0; i < kMixedBitsetDenseSize; ++i) {
            roaring_bitmap_add(s->dense, static_cast<std::uint32_t>(2 * i));
        }
        roaring_bitmap_run_optimize(s->dense);  // no-op here (not run-shaped), kept for parity with real usage patterns
        std::size_t const stride = (2 * kMixedBitsetDenseSize) / kMixedArraySmallSize;
        for (std::size_t i = 0; i < kMixedArraySmallSize; ++i) {
            roaring_bitmap_add(s->sparse, static_cast<std::uint32_t>(i * stride));
        }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<CppMixedArrayBitsetState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "MixedArrayBitsetIntersect", repeat, "arrayXbitset");
    e.description = "CRoaring roaring_bitmap_and() — apples-to-apples counterpart of the "
                     "frsr MixedArrayBitsetIntersect scenario (exercises CRoaring's own "
                     "array_bitset_container_intersection kernel).";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<CppMixedArrayBitsetState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            auto *r = roaring_bitmap_and(s->sparse, s->dense);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kMixedInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_mixed_array_bitset_intersect(std::size_t repeat) { register_cpp_mixed_array_bitset_intersect_registrar<Arm>::run(repeat); }


template <class Arm>
struct register_cpp_mixed_array_bitset_andnot_registrar {
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new CppMixedArrayBitsetState<Arm>;
        s->dense  = Arm::create();
        s->sparse = Arm::create();
        for (std::size_t i = 0; i < kMixedBitsetDenseSize; ++i) {
            roaring_bitmap_add(s->dense, static_cast<std::uint32_t>(2 * i));
        }
        roaring_bitmap_run_optimize(s->dense);
        std::size_t const stride = (2 * kMixedBitsetDenseSize) / kMixedArraySmallSize;
        for (std::size_t i = 0; i < kMixedArraySmallSize; ++i) {
            roaring_bitmap_add(s->sparse, static_cast<std::uint32_t>(i * stride));
        }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<CppMixedArrayBitsetState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "MixedArrayBitsetAndnot", repeat, "arrayXbitset");
    e.description = "CRoaring roaring_bitmap_andnot() — apples-to-apples counterpart of the "
                     "frsr MixedArrayBitsetAndnot scenario.";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<CppMixedArrayBitsetState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            auto *r = roaring_bitmap_andnot(s->sparse, s->dense);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kMixedInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_mixed_array_bitset_andnot(std::size_t repeat) { register_cpp_mixed_array_bitset_andnot_registrar<Arm>::run(repeat); }


template <class Arm>
struct register_cpp_mixed_array_bitset_intersect_inplace_registrar {
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new CppMixedArrayBitsetState<Arm>;
        s->dense  = Arm::create();
        s->sparse = Arm::create();
        for (std::size_t i = 0; i < kMixedBitsetDenseSize; ++i) {
            roaring_bitmap_add(s->dense, static_cast<std::uint32_t>(2 * i));
        }
        roaring_bitmap_run_optimize(s->dense);
        std::size_t const stride = (2 * kMixedBitsetDenseSize) / kMixedArraySmallSize;
        for (std::size_t i = 0; i < kMixedArraySmallSize; ++i) {
            roaring_bitmap_add(s->sparse, static_cast<std::uint32_t>(i * stride));
        }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<CppMixedArrayBitsetState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "MixedArrayBitsetIntersectInplace", repeat, "arrayXbitset");
    e.description = "CRoaring roaring_bitmap_and_inplace() on a copy of the sparse array — "
                     "apples-to-apples counterpart of the frsr MixedArrayBitsetIntersectInplace scenario.";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<CppMixedArrayBitsetState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            auto *r = Arm::copy(s->sparse);
            roaring_bitmap_and_inplace(r, s->dense);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kMixedInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_mixed_array_bitset_intersect_inplace(std::size_t repeat) { register_cpp_mixed_array_bitset_intersect_inplace_registrar<Arm>::run(repeat); }


template <class Arm>
struct register_cpp_mixed_array_bitset_subtract_unique_inplace_registrar {
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new CppMixedArrayBitsetState<Arm>;
        s->dense  = Arm::create();
        s->sparse = Arm::create();
        for (std::size_t i = 0; i < kMixedBitsetDenseSize; ++i) {
            roaring_bitmap_add(s->dense, static_cast<std::uint32_t>(2 * i));
        }
        roaring_bitmap_run_optimize(s->dense);
        std::size_t const stride = (2 * kMixedBitsetDenseSize) / kMixedArraySmallSize;
        for (std::size_t i = 0; i < kMixedArraySmallSize; ++i) {
            roaring_bitmap_add(s->sparse, static_cast<std::uint32_t>(i * stride + 1));  // odd ⇒ disjoint from dense
        }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<CppMixedArrayBitsetState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "MixedArrayBitsetSubtractUniqueInplace", repeat, "arrayXbitset");
    e.description = "CRoaring roaring_bitmap_andnot_inplace() on a sole-owned sparse array (idempotent, "
                     "sparse disjoint from dense) — apples-to-apples counterpart of the frsr "
                     "MixedArrayBitsetSubtractUniqueInplace scenario.";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<CppMixedArrayBitsetState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            roaring_bitmap_andnot_inplace(s->sparse, s->dense);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(s->sparse));
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kMixedInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_mixed_array_bitset_subtract_unique_inplace(std::size_t repeat) { register_cpp_mixed_array_bitset_subtract_unique_inplace_registrar<Arm>::run(repeat); }


template <class Arm>
struct register_cpp_mixed_array_bitset_filter_unique_inplace_registrar {
    static void run(std::size_t repeat) {
    auto make_state = []() -> void * {
        auto *s = new CppMixedArrayBitsetState<Arm>;
        s->dense  = Arm::create();
        s->sparse = Arm::create();
        for (std::size_t i = 0; i < kMixedBitsetDenseSize; ++i) {
            roaring_bitmap_add(s->dense, static_cast<std::uint32_t>(2 * i));
        }
        roaring_bitmap_run_optimize(s->dense);
        std::size_t const stride = (2 * kMixedBitsetDenseSize) / kMixedArraySmallSize;
        for (std::size_t i = 0; i < kMixedArraySmallSize; ++i) {
            roaring_bitmap_add(s->sparse, static_cast<std::uint32_t>(i * stride));
        }
        return s;
    };
    auto free_state = [](void *sv) { delete static_cast<CppMixedArrayBitsetState<Arm> *>(sv); };

    Entry e;
    e.name        = fmt_so(Arm::label(), "MixedArrayBitsetFilterUniqueInplace", repeat, "arrayXbitset");
    e.description = "CRoaring roaring_bitmap_and_inplace() on a sole-owned sparse array (idempotent, "
                     "sparse ⊂ dense) — apples-to-apples counterpart of the frsr "
                     "MixedArrayBitsetFilterUniqueInplace scenario.";
    e.setup       = make_state;
    e.run         = [repeat](void *sv) -> int64_t {
        auto *s = static_cast<CppMixedArrayBitsetState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < repeat; ++i) {
            roaring_bitmap_and_inplace(s->sparse, s->dense);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(s->sparse));
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(repeat);
    e.inner_reps     = kMixedInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_mixed_array_bitset_filter_unique_inplace(std::size_t repeat) { register_cpp_mixed_array_bitset_filter_unique_inplace_registrar<Arm>::run(repeat); }

#endif // FRSR_ROARING_HAS_CROARING

// ========================================================================
// Cold/streaming heap-scale working set (array x bitset AND / ANDNOT)
//
// Every family above hot-loops the SAME 1-64 operand pairs (reusable_state
// keeps `state` fixed across every timed call), so the whole working set
// stays L1/L2-resident for the life of the run. A downstream workload's real
// access pattern is the opposite: set-operation calls stream a very large
// number of small, DISTINCT operand pairs scattered across a multi-gigabyte
// live heap, touching most containers once (or a handful of times) rather
// than looping the same few forever — mostly COLD accesses, not hot ones.
//
// This facility builds a working set of N individually heap-allocated
// array/bitset operand pairs sized off a target byte budget, then drives a
// SHUFFLED (never sequential) traversal over them. Sequential traversal of a
// big contiguous array is bandwidth-friendly and defeats the point — real
// hardware prefetchers happily stream it, understating the real cost of
// scattered first-touch access. A shuffled index order over individually-
// `new`-allocated pair objects gives the prefetcher nothing to lock onto.
// ========================================================================
namespace cold_heap {

// Weighted cardinality bucket: draw a count in [lo, hi] with relative weight
// `weight`. Lets a band mix several size classes instead of one fixed size.
struct CardinalityBucket {
    std::size_t lo;
    std::size_t hi;
    double      weight;
};

static std::size_t sample_bucket(std::mt19937_64 &rng, std::span<CardinalityBucket const> buckets) {
    double total = 0.0;
    for (auto const &b : buckets) total += b.weight;
    double const r = std::uniform_real_distribution<double>(0.0, total)(rng);
    double acc = 0.0;
    for (auto const &b : buckets) {
        acc += b.weight;
        if (r <= acc) {
            return b.lo + (b.hi > b.lo ? static_cast<std::size_t>(rand_u64(rng) % (b.hi - b.lo + 1)) : 0);
        }
    }
    return buckets.back().lo;
}

// Shape distributions for the array x bitset AND / ANDNOT band: the small
// operand skews heavily toward tiny cardinalities; the dense operand is
// large and roughly fixed-cost once it is bitset-encoded regardless of its
// exact count. These weights encode a generic "small filter array against a
// dense range/dimension operand" shape, not any specific dataset.
static constexpr CardinalityBucket kArrayBuckets[] = {
    { 1,     16,    0.33 },
    { 17,    64,    0.14 },
    { 65,    256,   0.18 },
    { 257,   1024,  0.22 },
    { 1025,  4096,  0.13 },
};
static constexpr CardinalityBucket kBitsetBuckets[] = {
    { 4097,  16384, 0.61 },
    { 16385, 65536, 0.33 },
};

// Nominal average pair footprint, used only to size N pairs from a byte
// budget: ~1 KiB average array payload (weighted mean of kArrayBuckets) plus
// a ~8 KiB fixed-size bitset container plus small wrapper/object overhead.
static constexpr std::size_t kNominalPairBytes = 10 * 1024;

// Sweep points: fits-in-L2, near/above a typical LLC, and two heap-scale
// tiers well past any cache. The point of the sweep is to see WHERE behavior
// changes as the working set crosses cache boundaries, not any one number.
static constexpr std::size_t kWorkingSetSizes[] = {
    std::size_t{1}   << 20,               // ~1 MiB
    std::size_t{30}  << 20,               // ~30 MiB
    std::size_t{500} << 20,               // ~500 MiB
    std::size_t{2}   << 30,               // ~2 GiB
};

static constexpr std::size_t kOpsPerRun  = 20'000;  // pair-touches per timed run()
static constexpr int         kInnerReps  = 1;       // repetition is driven externally (fresh process per rep)

// Build a shuffled traversal order over [0, n).
static std::vector<std::uint32_t> make_shuffled_order(std::size_t n, std::uint64_t seed) {
    std::vector<std::uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::mt19937_64 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    return order;
}

template <class Arm>
struct FrsrArrayBitsetPair {
    using TestBitmap32 = typename Arm::bitmap;
    TestBitmap32 arr;   // small, skewed-cardinality operand (stays array-encoded)
    TestBitmap32 bmp;   // dense operand (bitset-encoded)
};

template <class Arm>
struct FrsrColdHeapState {
    using TestBitmap32 = typename Arm::bitmap;
    std::vector<FrsrArrayBitsetPair<Arm> *> pairs;   // individually-allocated: NOT one contiguous vector<Pair>
    std::vector<std::uint32_t>         order;
};

template <class Arm>
static FrsrColdHeapState<Arm> *make_frsr_cold_heap(std::size_t working_set_bytes, std::uint64_t seed) {
    auto *s = new FrsrColdHeapState<Arm>;
    std::size_t const n = std::max<std::size_t>(2, working_set_bytes / kNominalPairBytes);
    s->pairs.reserve(n);
    std::mt19937_64 rng(seed);
    for (std::size_t i = 0; i < n; ++i) {
        auto *pair = new FrsrArrayBitsetPair<Arm>;   // scattered heap allocation, not a slab
        std::size_t const bcount = sample_bucket(rng, kBitsetBuckets);
        for (std::size_t v = 0; v < bcount; ++v) {
            std::ignore = pair->bmp.add(static_cast<std::uint32_t>(v));
        }
        std::size_t const acount = sample_bucket(rng, kArrayBuckets);
        // Strided across TWICE the dense range so roughly half the small
        // operand's values land inside the dense one (real hits) and half
        // miss — not a degenerate all-hit/all-miss membership test.
        std::size_t const span   = 2 * bcount;
        std::size_t const stride = std::max<std::size_t>(1, span / std::max<std::size_t>(acount, 1));
        for (std::size_t v = 0; v < acount; ++v) {
            std::ignore = pair->arr.add(static_cast<std::uint32_t>(v * stride));
        }
        s->pairs.push_back(pair);
    }
    s->order = make_shuffled_order(n, seed ^ 0x5eed5eedULL);
    return s;
}

template <class Arm>
static void free_frsr_cold_heap(FrsrColdHeapState<Arm> *s) {
    for (auto *p : s->pairs) delete p;
    delete s;
}

#if FRSR_ROARING_HAS_CROARING
struct CppArrayBitsetPair {
    roaring_bitmap_t *arr{};
    roaring_bitmap_t *bmp{};

    ~CppArrayBitsetPair() {
        roaring_bitmap_free(arr);
        roaring_bitmap_free(bmp);
    }
};

template <class Arm>
struct CppColdHeapState {
    std::vector<CppArrayBitsetPair *> pairs;
    std::vector<std::uint32_t>        order;
};

template <class Arm>
static CppColdHeapState<Arm> *make_cpp_cold_heap(std::size_t working_set_bytes, std::uint64_t seed) {
    auto *s = new CppColdHeapState<Arm>;
    std::size_t const n = std::max<std::size_t>(2, working_set_bytes / kNominalPairBytes);
    s->pairs.reserve(n);
    std::mt19937_64 rng(seed);
    for (std::size_t i = 0; i < n; ++i) {
        auto *pair = new CppArrayBitsetPair;
        pair->arr = roaring_bitmap_create();
        pair->bmp = roaring_bitmap_create();
        std::size_t const bcount = sample_bucket(rng, kBitsetBuckets);
        for (std::size_t v = 0; v < bcount; ++v) {
            roaring_bitmap_add(pair->bmp, static_cast<std::uint32_t>(v));
        }
        std::size_t const acount = sample_bucket(rng, kArrayBuckets);
        std::size_t const span   = 2 * bcount;
        std::size_t const stride = std::max<std::size_t>(1, span / std::max<std::size_t>(acount, 1));
        for (std::size_t v = 0; v < acount; ++v) {
            roaring_bitmap_add(pair->arr, static_cast<std::uint32_t>(v * stride));
        }
        s->pairs.push_back(pair);
    }
    s->order = make_shuffled_order(n, seed ^ 0x5eed5eedULL);
    return s;
}

template <class Arm>
static void free_cpp_cold_heap(CppColdHeapState<Arm> *s) {
    for (auto *p : s->pairs) delete p;
    delete s;
}
#endif // FRSR_ROARING_HAS_CROARING

static std::string fmt_cold(const char *lib, const char *op, std::size_t ws_bytes) {
    char label[32];
    if (ws_bytes >= (std::size_t{1} << 30)) {
        snprintf(label, sizeof(label), "%zug", ws_bytes >> 30);
    } else {
        snprintf(label, sizeof(label), "%zum", ws_bytes >> 20);
    }
    char buf[128];
    snprintf(buf, sizeof(buf), "cold_heap/%s%s/ws=%s", lib, op, label);
    return buf;
}

template <class Arm>
struct register_frsr_cold_array_bitset_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t ws_bytes, bool andnot) {
    auto make_state = [ws_bytes]() -> void * {
        return make_frsr_cold_heap<Arm>(ws_bytes, 0x9e3779b97f4a7c15ULL ^ ws_bytes);
    };
    auto free_state = [](void *sv) { free_frsr_cold_heap(static_cast<FrsrColdHeapState<Arm> *>(sv)); };

    Entry e;
    e.name        = fmt_cold(Arm::label(), andnot ? "ColdArrayBitsetAndnot" : "ColdArrayBitsetIntersect", ws_bytes);
    e.description = std::string("frsr::roaring::bitmap<uint32_t> array ") + (andnot ? "\\" : "&") +
                     " bitset over a working set of individually heap-allocated operand pairs "
                     "spread across ~" + std::to_string(ws_bytes >> 20) + " MiB total, visited in a "
                     "shuffled (non-sequential) order each timed run — models a downstream "
                     "workload's access pattern of many small, scattered, mostly-cold set "
                     "operations across a large live heap, in contrast to the cache-resident "
                     "hot-loop bands above.";
    e.setup       = make_state;
    e.run         = [andnot](void *sv) -> int64_t {
        auto *s = static_cast<FrsrColdHeapState<Arm> *>(sv);
        std::size_t const n = s->pairs.size();
        int64_t checksum = 0;
        for (std::size_t k = 0; k < kOpsPerRun; ++k) {
            auto *p = s->pairs[s->order[k % n]];
            TestBitmap32 r = andnot ? (p->arr - p->bmp) : (p->arr & p->bmp);
            checksum += static_cast<int64_t>(r.size());
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(kOpsPerRun);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_cold_array_bitset(std::size_t ws_bytes, bool andnot) { register_frsr_cold_array_bitset_registrar<Arm>::run(ws_bytes, andnot); }


#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct register_cpp_cold_array_bitset_registrar {
    static void run(std::size_t ws_bytes, bool andnot) {
    auto make_state = [ws_bytes]() -> void * {
        return make_cpp_cold_heap<Arm>(ws_bytes, 0x9e3779b97f4a7c15ULL ^ ws_bytes);
    };
    auto free_state = [](void *sv) { free_cpp_cold_heap(static_cast<CppColdHeapState<Arm> *>(sv)); };

    Entry e;
    e.name        = fmt_cold(Arm::label(), andnot ? "ColdArrayBitsetAndnot" : "ColdArrayBitsetIntersect", ws_bytes);
    e.description = "CRoaring roaring_bitmap_and()/andnot() — apples-to-apples counterpart of the "
                     "frsr ColdArrayBitset scenario over the same scattered, heap-scale working set.";
    e.setup       = make_state;
    e.run         = [andnot](void *sv) -> int64_t {
        auto *s = static_cast<CppColdHeapState<Arm> *>(sv);
        std::size_t const n = s->pairs.size();
        int64_t checksum = 0;
        for (std::size_t k = 0; k < kOpsPerRun; ++k) {
            auto *p = s->pairs[s->order[k % n]];
            auto *r = andnot ? roaring_bitmap_andnot(p->arr, p->bmp) : roaring_bitmap_and(p->arr, p->bmp);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
        }
        return checksum;
    };
    e.teardown       = free_state;
    e.ops_per_run    = static_cast<int64_t>(kOpsPerRun);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_cold_array_bitset(std::size_t ws_bytes, bool andnot) { register_cpp_cold_array_bitset_registrar<Arm>::run(ws_bytes, andnot); }

#endif // FRSR_ROARING_HAS_CROARING

// ---- fixed-cardinality diagnostic variant: same scattered-pair machinery,
// but every pair uses one fixed array cardinality against a fixed 8192-value
// bitset operand — isolates WHICH cardinality regime a mixed-band delta
// comes from.
static constexpr std::size_t kFixedBitsetCount = 8'192;
static constexpr std::size_t kFixedWs          = std::size_t{1} << 20;

template <typename State, typename Pair, typename AddArr, typename AddBmp>
static State *make_fixed_cold_heap(std::size_t acard, std::uint64_t seed, AddArr add_arr, AddBmp add_bmp) {
    auto *s = new State;
    std::size_t const n = std::max<std::size_t>(2, kFixedWs / kNominalPairBytes);
    s->pairs.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        auto *pair = new Pair;
        for (std::size_t v = 0; v < kFixedBitsetCount; ++v) {
            add_bmp(*pair, static_cast<std::uint32_t>(v));
        }
        std::size_t const span   = 2 * kFixedBitsetCount;
        std::size_t const stride = std::max<std::size_t>(1, span / std::max<std::size_t>(acard, 1));
        for (std::size_t v = 0; v < acard; ++v) {
            add_arr(*pair, static_cast<std::uint32_t>(v * stride));
        }
        s->pairs.push_back(pair);
    }
    s->order = make_shuffled_order(n, seed ^ 0x5eed5eedULL);
    return s;
}

template <class Arm>
struct register_frsr_cold_card_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t acard, bool andnot) {
    Entry e;
    char buf[128];
    snprintf(buf, sizeof(buf), "cold_card/%sColdCard%s/acard=%zu", Arm::label(),
             andnot ? "Andnot" : "Intersect", acard);
    e.name        = buf;
    e.description = "fixed-cardinality diagnostic of the cold_heap Andnot/Intersect delta";
    e.setup       = [acard]() -> void * {
        return make_fixed_cold_heap<FrsrColdHeapState<Arm>, FrsrArrayBitsetPair<Arm>>(
            acard, 0x9e3779b97f4a7c15ULL ^ acard,
            [](FrsrArrayBitsetPair<Arm> &p, std::uint32_t v) { std::ignore = p.arr.add(v); },
            [](FrsrArrayBitsetPair<Arm> &p, std::uint32_t v) { std::ignore = p.bmp.add(v); });
    };
    e.run         = [andnot](void *sv) -> int64_t {
        auto *s = static_cast<FrsrColdHeapState<Arm> *>(sv);
        std::size_t const n = s->pairs.size();
        int64_t checksum = 0;
        for (std::size_t k = 0; k < kOpsPerRun; ++k) {
            auto *p = s->pairs[s->order[k % n]];
            TestBitmap32 r = andnot ? (p->arr - p->bmp) : (p->arr & p->bmp);
            checksum += static_cast<int64_t>(r.size());
        }
        return checksum;
    };
    e.teardown       = [](void *sv) { free_frsr_cold_heap(static_cast<FrsrColdHeapState<Arm> *>(sv)); };
    e.ops_per_run    = static_cast<int64_t>(kOpsPerRun);
    e.inner_reps     = 200;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_cold_card(std::size_t acard, bool andnot) { register_frsr_cold_card_registrar<Arm>::run(acard, andnot); }


#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct register_cpp_cold_card_registrar {
    static void run(std::size_t acard, bool andnot) {
    Entry e;
    char buf[128];
    snprintf(buf, sizeof(buf), "cold_card/%sColdCard%s/acard=%zu", Arm::label(),
             andnot ? "Andnot" : "Intersect", acard);
    e.name        = buf;
    e.description = "CRoaring counterpart of the fixed-cardinality cold_heap diagnostic";
    e.setup       = [acard]() -> void * {
        return make_fixed_cold_heap<CppColdHeapState<Arm>, CppArrayBitsetPair>(
            acard, 0x9e3779b97f4a7c15ULL ^ acard,
            [](CppArrayBitsetPair &p, std::uint32_t v) {
                if (p.arr == nullptr) p.arr = Arm::create();
                roaring_bitmap_add(p.arr, v);
            },
            [](CppArrayBitsetPair &p, std::uint32_t v) {
                if (p.bmp == nullptr) p.bmp = Arm::create();
                roaring_bitmap_add(p.bmp, v);
            });
    };
    e.run         = [andnot](void *sv) -> int64_t {
        auto *s = static_cast<CppColdHeapState<Arm> *>(sv);
        std::size_t const n = s->pairs.size();
        int64_t checksum = 0;
        for (std::size_t k = 0; k < kOpsPerRun; ++k) {
            auto *p = s->pairs[s->order[k % n]];
            auto *r = andnot ? roaring_bitmap_andnot(p->arr, p->bmp) : roaring_bitmap_and(p->arr, p->bmp);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
        }
        return checksum;
    };
    e.teardown       = [](void *sv) { free_cpp_cold_heap(static_cast<CppColdHeapState<Arm> *>(sv)); };
    e.ops_per_run    = static_cast<int64_t>(kOpsPerRun);
    e.inner_reps     = 200;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_cold_card(std::size_t acard, bool andnot) { register_cpp_cold_card_registrar<Arm>::run(acard, andnot); }

#endif // FRSR_ROARING_HAS_CROARING

} // namespace cold_heap

// ========================================================================
// Saturated-bitset band — bitset operand at/near the 65536-per-chunk domain
// maximum, against a small array probe. Every AND/ANDNOT band above tops out
// at a 50%-full bitset operand; a downstream workload's bitset operands are
// occasionally saturated (all-ones) or near-saturated, a shape this suite
// never exercised. Held as a plain bitset (no run_optimize()) so both arms
// pay the same array/bitset combine kernel — the "form" question (whether a
// full container should collapse to a run) is Part B's concern, not this
// band's.
// ========================================================================
namespace saturated_bitset {

static constexpr std::size_t kChunkDomain   = 65'536;
static constexpr std::size_t kArraySize     = 64;      // stays array-encoded
static constexpr std::size_t kRepeat        = 100'000;
static constexpr int         kInnerReps     = 5;

template <class Arm>
struct FrsrState {
    using TestBitmap32 = typename Arm::bitmap;
    TestBitmap32 dense;    // saturated / near-saturated bitset operand
    TestBitmap32 sparse;   // small array probe
};

// fill_fraction in (0, 1]: 1.0 == fully saturated (all 65536 bits).
template <class BM>
static void fill_dense_frsr(BM &dense, double fill_fraction) {
    auto const count = static_cast<std::size_t>(static_cast<double>(kChunkDomain) * fill_fraction);
    for (std::size_t i = 0; i < count; ++i) {
        std::ignore = dense.add(static_cast<std::uint32_t>(i));
    }
}

template <class BM>
static void fill_sparse_frsr(BM &sparse) {
    // Strided across TWICE the domain so roughly half the probe hits.
    std::size_t const stride = std::max<std::size_t>(1, (2 * kChunkDomain) / kArraySize);
    for (std::size_t i = 0; i < kArraySize; ++i) {
        std::ignore = sparse.add(static_cast<std::uint32_t>(i * stride));
    }
}

template <class Arm>
struct register_frsr_saturated_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(double fill_fraction, const char *tag, bool andnot) {
    Entry e;
    char buf[160];
    snprintf(buf, sizeof(buf), "set_ops/%sSaturatedBitset%s/fill=%s", Arm::label(),
             andnot ? "Andnot" : "Intersect", tag);
    e.name        = buf;
    e.description = std::string("frsr::roaring::bitmap<uint32_t> ") + (andnot ? "operator-" : "operator&") +
                     " between a " + std::to_string(kArraySize) + "-element array probe and a bitset "
                     "operand filled to ~" + std::to_string(static_cast<int>(fill_fraction * 100)) +
                     "% of the 65536-per-chunk domain (no run_optimize — plain bitset form), " +
                     std::to_string(kRepeat) + " times per timed run. A downstream workload's "
                     "operands are occasionally saturated or near-saturated, a density this suite's "
                     "other bands (which top out at 50% full) never reach.";
    e.setup       = [fill_fraction]() -> void * {
        auto *s = new FrsrState<Arm>;
        fill_dense_frsr(s->dense, fill_fraction);
        fill_sparse_frsr(s->sparse);
        return s;
    };
    e.run         = [andnot](void *sv) -> int64_t {
        auto *s = static_cast<FrsrState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < kRepeat; ++i) {
            TestBitmap32 r = andnot ? (s->sparse - s->dense) : (s->sparse & s->dense);
            checksum += static_cast<int64_t>(r.size());
        }
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<FrsrState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>(kRepeat);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_saturated(double fill_fraction, const char *tag, bool andnot) { register_frsr_saturated_registrar<Arm>::run(fill_fraction, tag, andnot); }


#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct CppState {
    roaring_bitmap_t *dense{};
    roaring_bitmap_t *sparse{};

    ~CppState() {
        roaring_bitmap_free(dense);
        roaring_bitmap_free(sparse);
    }
};

template <class Arm>
struct register_cpp_saturated_registrar {
    static void run(double fill_fraction, const char *tag, bool andnot) {
    Entry e;
    char buf[160];
    snprintf(buf, sizeof(buf), "set_ops/%sSaturatedBitset%s/fill=%s", Arm::label(),
             andnot ? "Andnot" : "Intersect", tag);
    e.name        = buf;
    e.description = "CRoaring roaring_bitmap_and()/andnot() — apples-to-apples counterpart of the "
                     "frsr SaturatedBitset scenario (plain bitset operand, no run_optimize).";
    e.setup       = [fill_fraction]() -> void * {
        auto *s = new CppState<Arm>;
        s->dense  = Arm::create();
        s->sparse = Arm::create();
        auto const count = static_cast<std::size_t>(static_cast<double>(kChunkDomain) * fill_fraction);
        for (std::size_t i = 0; i < count; ++i) {
            roaring_bitmap_add(s->dense, static_cast<std::uint32_t>(i));
        }
        std::size_t const stride = std::max<std::size_t>(1, (2 * kChunkDomain) / kArraySize);
        for (std::size_t i = 0; i < kArraySize; ++i) {
            roaring_bitmap_add(s->sparse, static_cast<std::uint32_t>(i * stride));
        }
        return s;
    };
    e.run         = [andnot](void *sv) -> int64_t {
        auto *s = static_cast<CppState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < kRepeat; ++i) {
            auto *r = andnot ? roaring_bitmap_andnot(s->sparse, s->dense) : roaring_bitmap_and(s->sparse, s->dense);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
        }
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<CppState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>(kRepeat);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_saturated(double fill_fraction, const char *tag, bool andnot) { register_cpp_saturated_registrar<Arm>::run(fill_fraction, tag, andnot); }

#endif // FRSR_ROARING_HAS_CROARING

static void register_benchmarks() {
    // (fill_fraction, tag): 100% full, and ~95-99% ("near-full", the other
    // half of the real-workload's ">=95%" saturated-bitset bucket).
    static constexpr std::pair<double, const char *> kFills[] = {
        { 1.00, "100pct" },
        { 0.97, "97pct"  },
    };
    for (auto const &[fraction, tag] : kFills) {
        for (bool const andnot : { false, true }) {
            arms::for_each_frsr<register_frsr_saturated_registrar>(fraction, tag, andnot);
#if FRSR_ROARING_HAS_CROARING
#if FRSR_ROARING_HAS_CROARING
            arms::for_each_croaring<register_cpp_saturated_registrar>(fraction, tag, andnot);
#endif
#endif
        }
    }
}

} // namespace saturated_bitset

// ========================================================================
// Large-run band — run operand cardinality swept well above the existing
// RunBitsetIntersect band's fixed 2048 (64 runs x 32 values), against BOTH
// an array and a bitset operand. A downstream workload's run operands skew
// heavily larger: the majority sit above cardinality 4096, and a sizeable
// minority sit near the 65536-per-chunk domain maximum — a shape this suite
// never swept.
//
// Fixed 64 runs, run length = card/64, stride = 1024 (domain/64). The top
// swept point (card=65024, runLength=1016) is intentionally kept STRICTLY
// below runLength==stride==1024: at that equality every run would merge
// into one [0,65535] run, i.e. a FULL container — a different, degenerate
// shape (CRoaring short-circuits via run_container_is_full; frsr does not)
// that would silently skew a "large but not full" band. The genuinely-full
// case is its own separately-named band below (full=true), not folded into
// this sweep.
// ========================================================================
namespace large_run {

static constexpr std::size_t kNumRuns    = 64;
static constexpr std::size_t kStride     = 1'024;   // domain (65536) / kNumRuns
static constexpr std::size_t kArraySize  = 64;
static constexpr std::size_t kBitsetSize = 32'768;
static constexpr std::size_t kRepeat     = 100'000;
static constexpr int         kInnerReps  = 5;

template <class BM>
static void add_runs_frsr(BM &b, std::size_t run_length) {
    for (std::size_t run = 0; run < kNumRuns; ++run) {
        auto const begin = static_cast<std::uint32_t>(run * kStride);
        auto const end   = static_cast<std::uint32_t>(begin + run_length - 1);
        b.add_closed_range(begin, end);
    }
    b.optimize();   // force run encoding
}

static void add_runs_cpp(roaring_bitmap_t *b, std::size_t run_length) {
    for (std::size_t run = 0; run < kNumRuns; ++run) {
        auto const begin = static_cast<std::uint32_t>(run * kStride);
        auto const end   = static_cast<std::uint32_t>(begin + run_length - 1);
        roaring_bitmap_add_range_closed(b, begin, end);
    }
    roaring_bitmap_run_optimize(b);
}

template <class Arm>
struct FrsrState {
    using TestBitmap32 = typename Arm::bitmap;
    TestBitmap32 run_op;
    TestBitmap32 other;   // array or bitset operand
};

template <class Arm>
struct register_frsr_run_vs_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(std::size_t card, bool run_length_full, bool vs_bitset) {
    std::size_t const run_length = run_length_full ? kStride : (card / kNumRuns);
    Entry e;
    char buf[160];
    snprintf(buf, sizeof(buf), "set_ops/%sRunVs%s/card=%zu%s", Arm::label(),
             vs_bitset ? "Bitset" : "Array", card, run_length_full ? "/full=true" : "");
    e.name        = buf;
    e.description = "frsr::roaring::bitmap<uint32_t> operator& between a run-encoded operand "
                     "(" + std::to_string(kNumRuns) + " runs, cardinality ~" + std::to_string(card) +
                     ") and " + (vs_bitset ? "a bitset" : "an array") + " operand, " +
                     std::to_string(kRepeat) + " times per timed run — sweeps run-operand "
                     "cardinality well past the existing fixed-2048 RunBitsetIntersect band.";
    e.setup       = [run_length, vs_bitset]() -> void * {
        auto *s = new FrsrState<Arm>;
        add_runs_frsr(s->run_op, run_length);
        if (vs_bitset) {
            for (std::size_t i = 0; i < kBitsetSize; ++i) {
                std::ignore = s->other.add(static_cast<std::uint32_t>(i));
            }
        } else {
            std::size_t const stride = std::max<std::size_t>(1, (2 * kStride * kNumRuns) / kArraySize);
            for (std::size_t i = 0; i < kArraySize; ++i) {
                std::ignore = s->other.add(static_cast<std::uint32_t>(i * stride));
            }
        }
        return s;
    };
    e.run         = [](void *sv) -> int64_t {
        auto *s = static_cast<FrsrState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < kRepeat; ++i) {
            TestBitmap32 r = s->run_op & s->other;
            checksum += static_cast<int64_t>(r.size());
        }
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<FrsrState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>(kRepeat);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_frsr_run_vs(std::size_t card, bool run_length_full, bool vs_bitset) { register_frsr_run_vs_registrar<Arm>::run(card, run_length_full, vs_bitset); }


#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct CppState {
    roaring_bitmap_t *run_op{};
    roaring_bitmap_t *other{};

    ~CppState() {
        roaring_bitmap_free(run_op);
        roaring_bitmap_free(other);
    }
};

template <class Arm>
struct register_cpp_run_vs_registrar {
    static void run(std::size_t card, bool run_length_full, bool vs_bitset) {
    std::size_t const run_length = run_length_full ? kStride : (card / kNumRuns);
    Entry e;
    char buf[160];
    snprintf(buf, sizeof(buf), "set_ops/%sRunVs%s/card=%zu%s", Arm::label(),
             vs_bitset ? "Bitset" : "Array", card, run_length_full ? "/full=true" : "");
    e.name        = buf;
    e.description = "CRoaring roaring_bitmap_and() — apples-to-apples counterpart of the frsr "
                     "RunVs" + std::string(vs_bitset ? "Bitset" : "Array") + " scenario.";
    e.setup       = [run_length, vs_bitset]() -> void * {
        auto *s = new CppState<Arm>;
        s->run_op = Arm::create();
        s->other  = Arm::create();
        add_runs_cpp(s->run_op, run_length);
        if (vs_bitset) {
            for (std::size_t i = 0; i < kBitsetSize; ++i) {
                roaring_bitmap_add(s->other, static_cast<std::uint32_t>(i));
            }
        } else {
            std::size_t const stride = std::max<std::size_t>(1, (2 * kStride * kNumRuns) / kArraySize);
            for (std::size_t i = 0; i < kArraySize; ++i) {
                roaring_bitmap_add(s->other, static_cast<std::uint32_t>(i * stride));
            }
        }
        return s;
    };
    e.run         = [](void *sv) -> int64_t {
        auto *s = static_cast<CppState<Arm> *>(sv);
        int64_t checksum = 0;
        for (std::size_t i = 0; i < kRepeat; ++i) {
            auto *r = roaring_bitmap_and(s->run_op, s->other);
            checksum += static_cast<int64_t>(roaring_bitmap_get_cardinality(r));
            roaring_bitmap_free(r);
        }
        return checksum;
    };
    e.teardown       = [](void *sv) { delete static_cast<CppState<Arm> *>(sv); };
    e.ops_per_run    = static_cast<int64_t>(kRepeat);
    e.inner_reps     = kInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}};
template <class Arm> static void register_cpp_run_vs(std::size_t card, bool run_length_full, bool vs_bitset) { register_cpp_run_vs_registrar<Arm>::run(card, run_length_full, vs_bitset); }

#endif // FRSR_ROARING_HAS_CROARING

static void register_benchmarks() {
    static constexpr std::size_t kCards[] = { 4'096, 8'192, 16'384, 32'768, 65'024 };
    for (std::size_t const card : kCards) {
        for (bool const vs_bitset : { false, true }) {
            arms::for_each_frsr<register_frsr_run_vs_registrar>(card, /*run_length_full=*/false, vs_bitset);
#if FRSR_ROARING_HAS_CROARING
#if FRSR_ROARING_HAS_CROARING
            arms::for_each_croaring<register_cpp_run_vs_registrar>(card, /*run_length_full=*/false, vs_bitset);
#endif
#endif
        }
    }
    // Separately-named, genuinely-full-domain point (single [0,65535] run) —
    // NOT part of the sweep above; see the namespace comment.
    for (bool const vs_bitset : { false, true }) {
        arms::for_each_frsr<register_frsr_run_vs_registrar>(65'536, /*run_length_full=*/true, vs_bitset);
#if FRSR_ROARING_HAS_CROARING
#if FRSR_ROARING_HAS_CROARING
        arms::for_each_croaring<register_cpp_run_vs_registrar>(65'536, /*run_length_full=*/true, vs_bitset);
#endif
#endif
    }
}

} // namespace large_run

// ---- RemoveManySorted: a sorted batch removal against a populated bitmap ------
// The base holds `count` values strided by 32 (array chunks of 2048, ~49 chunks at
// 100k); the batch removes every `stride`-th of them (overlap=high: 7 of 8,
// mid: 1 of 2, low: 1 of 8). The base is rebuilt in setup for every timed rep.
inline constexpr std::uint32_t kRemoveManyStride = 32;
static std::vector<std::uint32_t> remove_many_batch(std::size_t count, const char *overlap) {
    std::size_t keep_every = 2; std::size_t take = 1;   // mid: remove 1 of every 2
    if (std::string_view{overlap} == "high") { keep_every = 8; take = 7; }
    if (std::string_view{overlap} == "low")  { keep_every = 8; take = 1; }
    std::vector<std::uint32_t> batch;
    for (std::size_t i = 0; i < count; ++i) {
        if (i % keep_every < take) batch.push_back(static_cast<std::uint32_t>(i) * kRemoveManyStride);
    }
    return batch;
}

template <class Arm>
struct register_frsr_remove_many_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    struct S { TestBitmap32 bm; std::vector<std::uint32_t> batch; };
    static void run(std::size_t count, const char *overlap) {
        if (std::string_view{overlap} == "sparse") return;
        Entry e;
        e.name        = fmt_so(Arm::label(), "RemoveManySorted", count, overlap);
        e.description = "frsr::roaring::bitmap<uint32_t> remove_many_sorted() of a sorted batch from a "
                        "populated bitmap (array chunks). Checksum = remaining cardinality.";
        e.setup = [count, overlap]() -> void * {
            auto *s = new S;
            for (std::size_t i = 0; i < count; ++i) { std::ignore = s->bm.add(static_cast<std::uint32_t>(i) * kRemoveManyStride); }
            s->batch = remove_many_batch(count, overlap);
            return s;
        };
        e.run = [](void *sv) -> int64_t {
            auto *s = static_cast<S *>(sv);
            s->bm.remove_many_sorted(std::span<std::uint32_t const>{s->batch});
            return static_cast<int64_t>(s->bm.size());
        };
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = false;
        g_benchmarks.push_back(std::move(e));
    }
};

#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct register_cpp_remove_many_registrar {
    struct S { roaring_bitmap_t *bm{}; std::vector<std::uint32_t> batch; ~S() { if (bm) roaring_bitmap_free(bm); } };
    static void run(std::size_t count, const char *overlap) {
        if (std::string_view{overlap} == "sparse") return;
        Entry e;
        e.name        = fmt_so(Arm::label(), "RemoveManySorted", count, overlap);
        e.description = "CRoaring roaring_bitmap_remove_many() of a sorted batch from a populated bitmap "
                        "(array chunks). Checksum = remaining cardinality.";
        e.setup = [count, overlap]() -> void * {
            auto *s = new S;
            s->bm = Arm::create();
            for (std::size_t i = 0; i < count; ++i) { roaring_bitmap_add(s->bm, static_cast<std::uint32_t>(i) * kRemoveManyStride); }
            s->batch = remove_many_batch(count, overlap);
            return s;
        };
        e.run = [](void *sv) -> int64_t {
            auto *s = static_cast<S *>(sv);
            roaring_bitmap_remove_many(s->bm, s->batch.size(), s->batch.data());
            return static_cast<int64_t>(roaring_bitmap_get_cardinality(s->bm));
        };
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = false;
        g_benchmarks.push_back(std::move(e));
    }
};
#endif

// ---- ToArray: decode a whole bitmap into a uint32 buffer -----------------------
// Three container shapes, since each has its own decode kernel: `array` (a strided
// set that stays under the array threshold per chunk), `bitset` (dense), `runs`
// (contiguous ranges). This is the read path rama's callers take (toArray()).
struct ToArrayShape { char const *label; std::uint32_t stride; std::uint32_t per_chunk; };
static constexpr ToArrayShape kToArrayShapes[]{
    { "array",  16, 2'000 },   // 2k values per chunk, strided -> array containers
    { "bitset",  2, 30'000 },  // 30k per chunk -> bitset containers
    { "runs",    1, 60'000 },  // contiguous -> run containers after optimize()
};
static std::vector<std::uint32_t> to_array_values(ToArrayShape const &shape, std::size_t const chunks) {
    std::vector<std::uint32_t> values;
    for (std::size_t c = 0; c < chunks; ++c) {
        for (std::uint32_t i = 0; i < shape.per_chunk; ++i) {
            values.push_back(static_cast<std::uint32_t>(c) * 65'536U + i * shape.stride);
        }
    }
    return values;
}

// The decode buffer both arms write to, 64-byte aligned: the band measures the decode kernels, and a
// 32-byte vector store that straddles a cache line on every other store (what an allocator's 16-byte
// aligned block gives, depending on what was allocated before it) is a quarter slower once the buffer
// outgrows the L2 cache, for either library.
template <typename T>
struct aligned_buffer {
    struct deleter { void operator()(T *p) const noexcept { ::operator delete( p, std::align_val_t{ 64 } ); } };
    std::unique_ptr<T[], deleter> data_;
    std::size_t size_{};
    void resize(std::size_t const count) {
        data_.reset(static_cast<T *>(::operator new(count * sizeof(T) + 1, std::align_val_t{ 64 })));
        std::fill_n(data_.get(), count, T{});
        size_ = count;
    }
    [[nodiscard]] T *data() const noexcept { return data_.get(); }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
};

template <class Arm>
struct register_frsr_to_array_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    struct S { TestBitmap32 bm; aligned_buffer<std::uint32_t> out; };
    static void run(std::size_t chunks, ToArrayShape const &shape) {
        Entry e;
        char buf[128];
        snprintf(buf, sizeof(buf), "set_ops/%sToArray/chunks=%zu/shape=%s", Arm::label(), chunks, shape.label);
        e.name        = buf;
        e.description = "frsr::roaring::bitmap<uint32_t> to_array_into() over a whole bitmap, into a buffer "
                        "the state owns — as the CRoaring arm does, so the band measures the decode and not "
                        "the first-touch page faults of a fresh allocation. Checksum = decoded count.";
        e.setup = [chunks, shape]() -> void * {
            auto *s = new S;
            for (auto const value : to_array_values(shape, chunks)) { std::ignore = s->bm.add(value); }
            if (std::string_view{shape.label} == "runs") { s->bm.optimize(); }
            s->out.resize(s->bm.size());
            return s;
        };
        e.run = [](void *sv) -> int64_t {
            auto *s = static_cast<S *>(sv);
            return static_cast<int64_t>(s->bm.to_array_into({ s->out.data(), s->out.size() }));
        };
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};

#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct register_cpp_to_array_registrar {
    struct S { roaring_bitmap_t *bm{}; aligned_buffer<std::uint32_t> out; ~S() { if (bm) roaring_bitmap_free(bm); } };
    static void run(std::size_t chunks, ToArrayShape const &shape) {
        Entry e;
        char buf[128];
        snprintf(buf, sizeof(buf), "set_ops/%sToArray/chunks=%zu/shape=%s", Arm::label(), chunks, shape.label);
        e.name        = buf;
        e.description = "CRoaring roaring_bitmap_to_uint32_array() over a whole bitmap. "
                        "[croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_to_uint32_array";
        e.setup = [chunks, shape]() -> void * {
            auto *s = new S;
            s->bm = Arm::create();
            for (auto const value : to_array_values(shape, chunks)) { roaring_bitmap_add(s->bm, value); }
            if (std::string_view{shape.label} == "runs") { roaring_bitmap_run_optimize(s->bm); }
            s->out.resize(roaring_bitmap_get_cardinality(s->bm));
            return s;
        };
        e.run = [](void *sv) -> int64_t {
            auto *s = static_cast<S *>(sv);
            roaring_bitmap_to_uint32_array(s->bm, s->out.data());
            return static_cast<int64_t>(s->out.size());
        };
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};
#endif

// ---- ToArray64: decode a whole 64-bit bitmap into a uint64 buffer --------------
// A million values drawn at random from a universe of 8M (bitset containers of about 8000 values), 2M (bitset
// containers of about 30000) or 100M (array containers of about 650), or a thousand runs of a thousand
// consecutive values (run containers after optimize()), or the sparse bitsets an intersection leaves: 64 chunks of
// two bitsets, the even low values and the odd ones, sharing only the last value of the chunk. The reference's
// in-place intersection demotes such a container to an array, so its arm decodes an array where frsr scans a bitset.
enum class ToArray64Kind { random, runs, sparse_bitsets };
struct ToArray64Shape { char const *label; ToArray64Kind kind; std::uint64_t universe; };
static constexpr ToArray64Shape kToArray64Shapes[]{
    { "universe=8M", ToArray64Kind::random, 8'000'000 },
    { "universe=2M", ToArray64Kind::random, 2'000'000 },
    { "universe=100M", ToArray64Kind::random, 100'000'000 },
    { "runs", ToArray64Kind::runs, 0 },
    { "sparse_bitsets", ToArray64Kind::sparse_bitsets, 0 },
};
static constexpr std::size_t kToArray64Values{ 1'000'000 };
static constexpr std::uint64_t kToArray64SparseChunks{ 64 };

// The operands of the "sparse_bitsets" shape: every even low value of each chunk and the last one, or the odd ones.
template <class Add>
static void to_array64_sparse_operand(bool const odd, Add &&add) {
    for (std::uint64_t chunk = 0; chunk < kToArray64SparseChunks; ++chunk) {
        for (std::uint64_t low = 0; low < 65536; ++low) {
            if ( odd ? low % 2 == 1 : ( low % 2 == 0 || low == 65535 ) ) {
                add((chunk << 16) + low);
            }
        }
    }
}

static std::vector<std::uint64_t> to_array64_values(ToArray64Shape const &shape) {
    std::mt19937_64 rng{ 0x64A7 + shape.universe };
    std::vector<std::uint64_t> values;
    values.reserve(kToArray64Values);
    if (shape.kind == ToArray64Kind::runs) {
        constexpr std::uint64_t run_length{ 1'000 };
        for (std::uint64_t run = 0; run < kToArray64Values / run_length; ++run) {
            auto const first{ run * 100'000 + rng() % ( 100'000 - run_length ) };
            for (std::uint64_t i = 0; i < run_length; ++i) { values.emplace_back(first + i); }
        }
        return values;
    }
    for (std::size_t i = 0; i < kToArray64Values; ++i) { values.emplace_back(rng() % shape.universe); }
    return values;
}

template <class Arm>
struct register_frsr_to_array64_registrar {
    using Bitmap = typename Arm::bitmap;
    struct S { Bitmap bm; aligned_buffer<std::uint64_t> out; };
    static void run(ToArray64Shape const &shape) {
        Entry e;
        e.name        = std::string("set_ops/") + Arm::label() + "ToArray64/" + shape.label;
        e.description = "frsr::roaring::bitmap<uint64_t> to_array_into() over a whole bitmap, into a buffer the state "
                        "owns. Checksum = decoded count.";
        e.setup = [shape]() -> void * {
            auto *s = new S;
            if (shape.kind == ToArray64Kind::sparse_bitsets) {
                Bitmap other;
                to_array64_sparse_operand(false, [&](std::uint64_t const value) { std::ignore = s->bm.add(value); });
                to_array64_sparse_operand(true, [&](std::uint64_t const value) { std::ignore = other.add(value); });
                s->bm &= other;
            } else {
                for (auto const value : to_array64_values(shape)) { std::ignore = s->bm.add(value); }
                if (shape.kind == ToArray64Kind::runs) { s->bm.optimize(); }
            }
            s->out.resize(s->bm.size());
            return s;
        };
        e.run = [](void *sv) -> int64_t {
            auto *s = static_cast<S *>(sv);
            return static_cast<int64_t>(s->bm.to_array_into({ s->out.data(), s->out.size() }));
        };
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};

#if FRSR_ROARING_HAS_CROARING
static void register_r64_to_array64(ToArray64Shape const &shape) {
    struct S { roaring64_bitmap_t *bm{ roaring64_bitmap_create() }; aligned_buffer<std::uint64_t> out; ~S() { roaring64_bitmap_free(bm); } };
    Entry e;
    e.name        = std::string("set_ops/r64ToArray64/") + shape.label;
    e.description = "CRoaring roaring64_bitmap_to_uint64_array() over a whole bitmap. "
                    "[croaring-ref] deps/croaring/src/roaring64.c:roaring64_bitmap_to_uint64_array";
    e.setup = [shape]() -> void * {
        auto *s = new S;
        if (shape.kind == ToArray64Kind::sparse_bitsets) {
            auto *const other{ roaring64_bitmap_create() };
            to_array64_sparse_operand(false, [&](std::uint64_t const value) { roaring64_bitmap_add(s->bm, value); });
            to_array64_sparse_operand(true, [&](std::uint64_t const value) { roaring64_bitmap_add(other, value); });
            roaring64_bitmap_and_inplace(s->bm, other);
            roaring64_bitmap_free(other);
        } else {
            for (auto const value : to_array64_values(shape)) { roaring64_bitmap_add(s->bm, value); }
            if (shape.kind == ToArray64Kind::runs) { roaring64_bitmap_run_optimize(s->bm); }
        }
        s->out.resize(roaring64_bitmap_get_cardinality(s->bm));
        return s;
    };
    e.run = [](void *sv) -> int64_t {
        auto *s = static_cast<S *>(sv);
        roaring64_bitmap_to_uint64_array(s->bm, s->out.data());
        return static_cast<int64_t>(s->out.size());
    };
    e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
    e.ops_per_run    = 1;
    e.inner_reps     = kBinaryInnerReps;
    e.reusable_state = true;
    g_benchmarks.push_back(std::move(e));
}
#endif

// ---- Iterate / ForEach: visit every value of a whole bitmap -------------------
// Value-by-value traversal, per container kind (`array`, `bitset`, `runs`) and `mixed` (the three
// kinds in alternating chunks). Iterate drives the iterator (CRoaring: roaring_uint32_iterator_t),
// ForEach the callback walk (CRoaring: roaring_iterate). The checksum is the sum of the values,
// which keeps the traversal observable and equal across the arms.
static constexpr std::size_t kIterateChunks = 16;
static constexpr char const * kIterateShapes[]{ "array", "bitset", "runs", "mixed" };

static std::vector<std::uint32_t> iterate_values(std::string_view const shape) {
    std::vector<std::uint32_t> values;
    for (std::size_t c = 0; c < kIterateChunks; ++c) {
        auto const & kind = shape == "mixed" ? kToArrayShapes[c % std::size(kToArrayShapes)] : *std::ranges::find_if(kToArrayShapes, [&](ToArrayShape const & candidate) { return shape == candidate.label; });
        for (std::uint32_t i = 0; i < kind.per_chunk; ++i) {
            values.push_back(static_cast<std::uint32_t>(c) * 65'536U + i * kind.stride);
        }
    }
    return values;
}

template <class Arm>
struct register_frsr_iterate_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run(char const * const shape, bool const callback_walk) {
        Entry e;
        char buf[128];
        snprintf(buf, sizeof(buf), "set_ops/%s%s/shape=%s", Arm::label(), callback_walk ? "ForEach" : "Iterate", shape);
        e.name        = buf;
        e.description = callback_walk
            ? "frsr::roaring::bitmap<uint32_t> for_each() over a whole bitmap; checksum = sum of the values."
            : "frsr::roaring::bitmap<uint32_t> const_iterator walk over a whole bitmap; checksum = sum of the values.";
        e.setup = [shape]() -> void * {
            auto * const bm = new TestBitmap32;
            for (auto const value : iterate_values(shape)) { std::ignore = bm->add(value); }
            if (std::string_view{shape} == "runs" || std::string_view{shape} == "mixed") { bm->optimize(); }
            return bm;
        };
        if (callback_walk) {
            e.run = [](void * const sv) -> int64_t {
                std::uint64_t sum{};
                static_cast<TestBitmap32 const *>(sv)->for_each([&sum](std::uint32_t const value) { sum += value; });
                return static_cast<int64_t>(sum);
            };
        } else {
            e.run = [](void * const sv) -> int64_t {
                std::uint64_t sum{};
                for (auto const value : *static_cast<TestBitmap32 const *>(sv)) { sum += value; }
                return static_cast<int64_t>(sum);
            };
        }
        e.teardown       = [](void * const sv) { delete static_cast<TestBitmap32 *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};

#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct register_cpp_iterate_registrar {
    struct S { roaring_bitmap_t * bm{}; ~S() { if (bm) roaring_bitmap_free(bm); } };
    static void run(char const * const shape, bool const callback_walk) {
        Entry e;
        char buf[128];
        snprintf(buf, sizeof(buf), "set_ops/%s%s/shape=%s", Arm::label(), callback_walk ? "ForEach" : "Iterate", shape);
        e.name        = buf;
        e.description = callback_walk
            ? "CRoaring roaring_iterate() over a whole bitmap; checksum = sum of the values. [croaring-ref] deps/croaring/src/roaring.c:roaring_iterate"
            : "CRoaring roaring_uint32_iterator_t walk over a whole bitmap; checksum = sum of the values. [croaring-ref] deps/croaring/src/roaring.c:roaring_uint32_iterator_advance";
        e.setup = [shape]() -> void * {
            auto * const s = new S;
            s->bm = Arm::create();
            for (auto const value : iterate_values(shape)) { roaring_bitmap_add(s->bm, value); }
            if (std::string_view{shape} == "runs" || std::string_view{shape} == "mixed") { roaring_bitmap_run_optimize(s->bm); }
            return s;
        };
        if (callback_walk) {
            e.run = [](void * const sv) -> int64_t {
                std::uint64_t sum{};
                roaring_iterate(static_cast<S *>(sv)->bm, [](std::uint32_t const value, void * const param) noexcept { *static_cast<std::uint64_t *>(param) += value; return true; }, &sum);
                return static_cast<int64_t>(sum);
            };
        } else {
            e.run = [](void * const sv) -> int64_t {
                std::uint64_t sum{};
                roaring_uint32_iterator_t it;
                roaring_iterator_init(static_cast<S *>(sv)->bm, &it);
                while (it.has_value) {
                    sum += it.current_value;
                    roaring_uint32_iterator_advance(&it);
                }
                return static_cast<int64_t>(sum);
            };
        }
        e.teardown       = [](void * const sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};
#endif

// ---- BulkAddRows: the row-insert shape of a bitmap INDEX ----------------------
// A dimension's bitmap index holds one bitmap per value; inserting a batch of table
// rows walks the rows in order and adds each row id to its value's bitmap through a
// bulk context (rama's BitmapIndex insert path). So per bitmap the ids arrive
// ASCENDING but interleaved with other bitmaps' ids, and every add is a separate
// call — the shape no batch API can flatten, and the one the mutation-heavy models
// spend their bitmap time in.
//
// `values` bitmaps are pre-populated with `existing` ids each (the index as it stands
// before the insert), then `fresh` new ids are distributed round-robin over them.
struct BulkAddShape { char const *label; std::size_t values; std::size_t existing; };
static constexpr BulkAddShape kBulkAddShapes[]{
    { "wide",   256,   4'000 },  // many values, arrays and bitsets mixed
    { "narrow",   8, 100'000 },  // few values, all bitsets
};

template <class Arm>
struct register_frsr_bulk_add_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    struct S {
        std::vector<TestBitmap32> index;
        std::vector<std::uint32_t> fresh;
        std::size_t values{};
    };
    static void run(std::size_t fresh_rows, BulkAddShape const &shape) {
        Entry e;
        char buf[160];
        snprintf(buf, sizeof(buf), "set_ops/%sBulkAddRows/rows=%zu/shape=%s", Arm::label(), fresh_rows, shape.label);
        e.name        = buf;
        e.description = "frsr::roaring::bitmap<uint32_t> add_bulk() of ascending row ids into a populated "
                        "per-value index (one bitmap per value, ids round-robin over them) — the row-insert "
                        "shape of a bitmap index. Checksum = rows added.";
        e.setup = [fresh_rows, shape]() -> void * {
            auto *s = new S;
            s->values = shape.values;
            s->index.resize(shape.values);
            std::uint32_t row = 0;
            for (std::size_t i = 0; i < shape.existing; ++i) {
                for (std::size_t v = 0; v < shape.values; ++v) { std::ignore = s->index[v].add(row++); }
            }
            s->fresh.reserve(fresh_rows);
            for (std::size_t i = 0; i < fresh_rows; ++i) { s->fresh.push_back(row++); }
            return s;
        };
        e.run = [](void *sv) -> int64_t {
            auto *s = static_cast<S *>(sv);
            std::vector<typename TestBitmap32::bulk_context> ctx(s->values);
            std::int64_t added = 0;
            for (std::size_t i = 0; i < s->fresh.size(); ++i) {
                auto const v = i % s->values;
                added += s->index[v].add_bulk(ctx[v], s->fresh[i]);
            }
            return added;
        };
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = false;   // each rep inserts fresh ids into a fresh index
        g_benchmarks.push_back(std::move(e));
    }
};

// ---- CopyAndDrop: what one copy-on-write copy of a whole bitmap costs ---------
// A bitmap index is copied wholesale on every read that needs a stable snapshot
// (an aggregate cache scratchpad, a race-free reader copy), so the per-copy cost
// scales with the chunk count and not with the cardinality. The two engines pay
// for it differently: a refcounted container set takes one atomic increment per
// chunk, while a shared-flag design marks the containers shared and copies a
// smaller descriptor with no atomics. This band prices exactly that difference.
//
// Timed region: copy, read the cardinality (so the copy cannot be elided) and
// destroy - the destructor is half the cost and belongs in the measurement.
struct CopyShape { char const *label; std::size_t chunks; std::size_t per_chunk; };
static constexpr CopyShape kCopyShapes[]{
    { "sparse-64",    64, 16 },   // few chunks, array containers
    { "sparse-4096",  4096, 16 }, // an index-sized chunk count
    { "dense-1024",   1024, 8192 },// bitset containers: same descriptor, big payloads
};
static constexpr std::size_t kCopyReps{ 64 };

template <class Arm>
struct register_frsr_copy_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    struct S { TestBitmap32 src; };
    static void run(CopyShape const &shape) {
        Entry e;
        char buf[160];
        snprintf(buf, sizeof(buf), "set_ops/%sCopyAndDrop/shape=%s", Arm::label(), shape.label);
        e.name        = buf;
        e.description = "frsr::roaring::bitmap<uint32_t> copy + cardinality read + destroy, 64 times, of a bitmap "
                        "with a fixed chunk count — the per-copy cost a read-side snapshot pays. Checksum = "
                        "cardinality sum.";
        e.setup = [shape]() -> void * {
            auto *s = new S;
            for (std::size_t c = 0; c < shape.chunks; ++c) {
                auto const base = static_cast<std::uint32_t>(c * 65536u);
                for (std::size_t i = 0; i < shape.per_chunk; ++i) {
                    std::ignore = s->src.add(base + static_cast<std::uint32_t>(i * 7u));
                }
            }
            return s;
        };
        e.run = [](void *sv) -> int64_t {
            auto *s = static_cast<S *>(sv);
            std::int64_t sum = 0;
            for (std::size_t i = 0; i < kCopyReps; ++i) {
                TestBitmap32 const copy{ s->src };
                sum += static_cast<std::int64_t>(copy.size());
            }
            return sum;
        };
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};

#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct register_cpp_copy_registrar {
    struct S {
        roaring_bitmap_t *src{};
        ~S() { if (src) roaring_bitmap_free(src); }
    };
    static void run(CopyShape const &shape) {
        Entry e;
        char buf[160];
        snprintf(buf, sizeof(buf), "set_ops/%sCopyAndDrop/shape=%s", Arm::label(), shape.label);
        e.name        = buf;
        e.description = "CRoaring roaring_bitmap_copy() + cardinality read + free, 64 times, over the same bitmap. "
                        "[croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_copy";
        e.setup = [shape]() -> void * {
            auto *s = new S;
            s->src = Arm::create();
            for (std::size_t c = 0; c < shape.chunks; ++c) {
                auto const base = static_cast<std::uint32_t>(c * 65536u);
                for (std::size_t i = 0; i < shape.per_chunk; ++i) {
                    roaring_bitmap_add(s->src, base + static_cast<std::uint32_t>(i * 7u));
                }
            }
            return s;
        };
        e.run = [](void *sv) -> int64_t {
            auto *s = static_cast<S *>(sv);
            std::int64_t sum = 0;
            for (std::size_t i = 0; i < kCopyReps; ++i) {
                roaring_bitmap_t *copy = roaring_bitmap_copy(s->src);
                sum += static_cast<std::int64_t>(roaring_bitmap_get_cardinality(copy));
                roaring_bitmap_free(copy);
            }
            return sum;
        };
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};
#endif

// ---- CopyThenFirstWrite / CopyThenNoOpMutate / CopyThenRunShapedNoOp: a copy, then a call on it ------
// The two sides of a copy whose chunk table is shared with its source until it
// changes (see bitmap::is_unique). FirstWrite: the copy takes one value into a
// chunk it already holds and is dropped, so the band is what a copy that is then
// written costs whole. NoOpMutate: the copy is subtracted a value it lacks, which
// does not change it, and is dropped: it must cost what CopyAndDrop does, in both
// libraries. RunShapedNoOp (this library only: the reference has no such pass): the
// copy is run-encoded with a bar no chunk meets, which does not change it either.
// (NoOpMutate once held this pass in this library's arm and not in the
// reference's, so the pair measured the cost of the pass as a gap to the reference.)
// Same fixture and repeat count as CopyAndDrop. Checksum = cardinality sum.
enum class CopyThen { first_write, no_op_mutate, run_shaped_no_op };

[[nodiscard]] inline char const * copy_then_label( CopyThen const kind ) {
    switch ( kind ) {
        case CopyThen::first_write:      return "CopyThenFirstWrite";
        case CopyThen::no_op_mutate:     return "CopyThenNoOpMutate";
        case CopyThen::run_shaped_no_op: return "CopyThenRunShapedNoOp";
    }
    return "";
}

// Not a member of the fixture (every value is a multiple of 7), in its first chunk.
static constexpr std::uint32_t kCopyAbsentValue{ 1 };

template <class Arm>
struct register_frsr_copy_then_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    struct S { TestBitmap32 src; TestBitmap32 absent; };
    static void run(CopyShape const &shape, CopyThen const kind) {
        Entry e;
        char buf[160];
        snprintf(buf, sizeof(buf), "set_ops/%s%s/shape=%s", Arm::label(), copy_then_label(kind), shape.label);
        e.name        = buf;
        e.description = kind == CopyThen::first_write
            ? "frsr::roaring::bitmap<uint32_t> copy + add() of one absent value into an existing chunk + destroy, 64 times."
            : kind == CopyThen::no_op_mutate
            ? "frsr::roaring::bitmap<uint32_t> copy + -= of a bitmap the copy does not intersect + destroy, 64 times."
            : "frsr::roaring::bitmap<uint32_t> copy + optimize_run_shaped() with a bar no chunk meets + destroy, 64 times "
              "(no counterpart in the reference).";
        e.setup = [shape]() -> void * {
            auto *s = new S;
            for (std::size_t c = 0; c < shape.chunks; ++c) {
                auto const base = static_cast<std::uint32_t>(c * 65536u);
                for (std::size_t i = 0; i < shape.per_chunk; ++i) {
                    std::ignore = s->src.add(base + static_cast<std::uint32_t>(i * 7u));
                }
            }
            std::ignore = s->absent.add(kCopyAbsentValue);
            return s;
        };
        if (kind == CopyThen::first_write) {
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<S *>(sv);
                std::int64_t sum = 0;
                for (std::size_t i = 0; i < kCopyReps; ++i) {
                    TestBitmap32 copy{ s->src };
                    std::ignore = copy.add(kCopyAbsentValue);
                    sum += static_cast<std::int64_t>(copy.size());
                }
                return sum;
            };
        } else if (kind == CopyThen::no_op_mutate) {
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<S *>(sv);
                std::int64_t sum = 0;
                for (std::size_t i = 0; i < kCopyReps; ++i) {
                    TestBitmap32 copy{ s->src };
                    copy -= s->absent;
                    sum += static_cast<std::int64_t>(copy.size());
                }
                return sum;
            };
        } else {
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<S *>(sv);
                std::int64_t sum = 0;
                for (std::size_t i = 0; i < kCopyReps; ++i) {
                    TestBitmap32 copy{ s->src };
                    copy.optimize_run_shaped(65536u);
                    sum += static_cast<std::int64_t>(copy.size());
                }
                return sum;
            };
        }
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};

#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct register_cpp_copy_then_registrar {
    struct S {
        roaring_bitmap_t *src{};
        roaring_bitmap_t *absent{};
        ~S() {
            if (src) roaring_bitmap_free(src);
            if (absent) roaring_bitmap_free(absent);
        }
    };
    static void run(CopyShape const &shape, CopyThen const kind) {
        Entry e;
        char buf[160];
        snprintf(buf, sizeof(buf), "set_ops/%s%s/shape=%s", Arm::label(), copy_then_label(kind), shape.label);
        e.name        = buf;
        e.description = kind == CopyThen::first_write
            ? "CRoaring roaring_bitmap_copy() + roaring_bitmap_add() of one absent value into an existing container + free, 64 times."
            : "CRoaring roaring_bitmap_copy() + roaring_bitmap_andnot_inplace() of a bitmap the copy does not intersect "
              "+ free, 64 times.";
        e.setup = [shape]() -> void * {
            auto *s = new S;
            s->src = Arm::create();
            for (std::size_t c = 0; c < shape.chunks; ++c) {
                auto const base = static_cast<std::uint32_t>(c * 65536u);
                for (std::size_t i = 0; i < shape.per_chunk; ++i) {
                    roaring_bitmap_add(s->src, base + static_cast<std::uint32_t>(i * 7u));
                }
            }
            s->absent = Arm::create();
            roaring_bitmap_add(s->absent, kCopyAbsentValue);
            return s;
        };
        if (kind == CopyThen::first_write) {
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<S *>(sv);
                std::int64_t sum = 0;
                for (std::size_t i = 0; i < kCopyReps; ++i) {
                    roaring_bitmap_t *copy = roaring_bitmap_copy(s->src);
                    roaring_bitmap_add(copy, kCopyAbsentValue);
                    sum += static_cast<std::int64_t>(roaring_bitmap_get_cardinality(copy));
                    roaring_bitmap_free(copy);
                }
                return sum;
            };
        } else {
            e.run = [](void *sv) -> int64_t {
                auto *s = static_cast<S *>(sv);
                std::int64_t sum = 0;
                for (std::size_t i = 0; i < kCopyReps; ++i) {
                    roaring_bitmap_t *copy = roaring_bitmap_copy(s->src);
                    roaring_bitmap_andnot_inplace(copy, s->absent);
                    sum += static_cast<std::int64_t>(roaring_bitmap_get_cardinality(copy));
                    roaring_bitmap_free(copy);
                }
                return sum;
            };
        }
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};
#endif

// ---- SharedCopyAndDrop / SharedCopyThenFirstWrite / SharedCopyThenNoOpMutate --
// The CopyAndDrop and CopyThen bands through a shared_bitmap handle: a copy of the
// handle takes one count on its bitmap whatever the bitmap holds, its first change
// copies the bitmap (what CopyAndDrop costs) and takes one value, and a change that
// changes nothing (the subtraction of a value it lacks, of a bitmap it does not
// intersect) leaves it shared. Same fixture and repeat count as CopyAndDrop.
// Checksum = cardinality sum.
enum class SharedCopy { drop, first_write, no_op_mutate };

[[nodiscard]] inline char const * shared_copy_label( SharedCopy const kind ) {
    switch (kind) {
        case SharedCopy::drop:        return "SharedCopyAndDrop";
        case SharedCopy::first_write: return "SharedCopyThenFirstWrite";
        default:                      return "SharedCopyThenNoOpMutate";
    }
}

template <class Arm>
struct register_frsr_shared_copy_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    using Handle       = frsr::roaring::shared_bitmap<TestBitmap32>;
    struct S { Handle src; TestBitmap32 absent; };
    static void run(CopyShape const &shape, SharedCopy const kind) {
        Entry e;
        char buf[160];
        snprintf(buf, sizeof(buf), "set_ops/%s%s/shape=%s", Arm::label(), shared_copy_label(kind), shape.label);
        e.name        = buf;
        e.description = kind == SharedCopy::drop
            ? "frsr::roaring::shared_bitmap copy + cardinality read + destroy, 64 times."
            : kind == SharedCopy::first_write
            ? "frsr::roaring::shared_bitmap copy + add() of one absent value into an existing chunk + destroy, 64 times."
            : "frsr::roaring::shared_bitmap copy + remove() of an absent value + -= of a bitmap the copy does not "
              "intersect + destroy, 64 times.";
        e.setup = [shape]() -> void * {
            auto *s = new S;
            TestBitmap32 source;
            for (std::size_t c = 0; c < shape.chunks; ++c) {
                auto const base = static_cast<std::uint32_t>(c * 65536u);
                for (std::size_t i = 0; i < shape.per_chunk; ++i) {
                    std::ignore = source.add(base + static_cast<std::uint32_t>(i * 7u));
                }
            }
            s->src = Handle{ std::move(source) };
            std::ignore = s->absent.add(kCopyAbsentValue);
            return s;
        };
        switch (kind) {
            case SharedCopy::drop:
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<S *>(sv);
                    std::int64_t sum = 0;
                    for (std::size_t i = 0; i < kCopyReps; ++i) {
                        Handle const copy{ s->src };
                        sum += static_cast<std::int64_t>(copy.size());
                    }
                    return sum;
                };
                break;
            case SharedCopy::first_write:
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<S *>(sv);
                    std::int64_t sum = 0;
                    for (std::size_t i = 0; i < kCopyReps; ++i) {
                        Handle copy{ s->src };
                        std::ignore = copy.add(kCopyAbsentValue);
                        sum += static_cast<std::int64_t>(copy.size());
                    }
                    return sum;
                };
                break;
            default:
                e.run = [](void *sv) -> int64_t {
                    auto *s = static_cast<S *>(sv);
                    std::int64_t sum = 0;
                    for (std::size_t i = 0; i < kCopyReps; ++i) {
                        Handle copy{ s->src };
                        std::ignore = copy.remove(kCopyAbsentValue);
                        copy -= s->absent;
                        sum += static_cast<std::int64_t>(copy.size());
                    }
                    return sum;
                };
                break;
        }
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};

// ---- BulkAddRowsGrouped: the same insert, handed over in per-value groups -----
// A bitmap index's insert batch is already grouped by indexed value with the rows
// ascending inside a group, so the row ids of one group can be handed over as one
// sorted span instead of one at a time. That resolves the container (kind switch,
// copy-on-write barrier, header sync) ONCE per group instead of once per value,
// and keeps one bitmap's payload in cache for the whole group rather than
// round-robining across every value's bitmap.
//
// Same fixture and same total row count as BulkAddRows, so the two bands are
// directly comparable: the difference is only how the values are handed over.
static constexpr std::size_t kBulkAddGroup{ 256 };

template <class Arm>
struct register_frsr_bulk_add_grouped_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    struct S {
        std::vector<TestBitmap32> index;
        std::vector<std::uint32_t> fresh;
        std::size_t values{};
    };
    static void run(std::size_t fresh_rows, BulkAddShape const &shape) {
        Entry e;
        char buf[160];
        snprintf(buf, sizeof(buf), "set_ops/%sBulkAddRowsGrouped/rows=%zu/shape=%s", Arm::label(), fresh_rows, shape.label);
        e.name        = buf;
        e.description = "frsr::roaring::bitmap<uint32_t> add_many_sorted() of ascending row ids into a populated "
                        "per-value index, handed over in per-value groups of 256 — the grouped form of the "
                        "row-insert shape. Checksum = rows added.";
        e.setup = [fresh_rows, shape]() -> void * {
            auto *s = new S;
            s->values = shape.values;
            s->index.resize(shape.values);
            std::uint32_t row = 0;
            for (std::size_t i = 0; i < shape.existing; ++i) {
                for (std::size_t v = 0; v < shape.values; ++v) { std::ignore = s->index[v].add(row++); }
            }
            s->fresh.reserve(fresh_rows);
            for (std::size_t i = 0; i < fresh_rows; ++i) { s->fresh.push_back(row++); }
            return s;
        };
        e.run = [](void *sv) -> int64_t {
            auto *s = static_cast<S *>(sv);
            std::vector<std::vector<std::uint32_t>> group(s->values);
            for (auto &g : group) { g.reserve(kBulkAddGroup); }
            std::int64_t added = 0;
            for (std::size_t i = 0; i < s->fresh.size(); ++i) {
                auto &g = group[i % s->values];
                g.push_back(s->fresh[i]);
                if (g.size() == kBulkAddGroup) {
                    s->index[i % s->values].add_many_sorted({ g.data(), g.size() });
                    added += static_cast<std::int64_t>(g.size());
                    g.clear();
                }
            }
            for (std::size_t v = 0; v < s->values; ++v) {
                if (!group[v].empty()) {
                    s->index[v].add_many_sorted({ group[v].data(), group[v].size() });
                    added += static_cast<std::int64_t>(group[v].size());
                }
            }
            return added;
        };
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = false;
        g_benchmarks.push_back(std::move(e));
    }
};

#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct register_cpp_bulk_add_grouped_registrar {
    struct S {
        std::vector<roaring_bitmap_t *> index;
        std::vector<std::uint32_t> fresh;
        std::size_t values{};
        ~S() { for (auto *bm : index) { if (bm) roaring_bitmap_free(bm); } }
    };
    static void run(std::size_t fresh_rows, BulkAddShape const &shape) {
        Entry e;
        char buf[160];
        snprintf(buf, sizeof(buf), "set_ops/%sBulkAddRowsGrouped/rows=%zu/shape=%s", Arm::label(), fresh_rows, shape.label);
        e.name        = buf;
        e.description = "CRoaring roaring_bitmap_add_many() over the same per-value index, same groups of 256. "
                        "[croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_add_many";
        e.setup = [fresh_rows, shape]() -> void * {
            auto *s = new S;
            s->values = shape.values;
            s->index.resize(shape.values);
            for (auto &bm : s->index) { bm = Arm::create(); }
            std::uint32_t row = 0;
            for (std::size_t i = 0; i < shape.existing; ++i) {
                for (std::size_t v = 0; v < shape.values; ++v) { roaring_bitmap_add(s->index[v], row++); }
            }
            s->fresh.reserve(fresh_rows);
            for (std::size_t i = 0; i < fresh_rows; ++i) { s->fresh.push_back(row++); }
            return s;
        };
        e.run = [](void *sv) -> int64_t {
            auto *s = static_cast<S *>(sv);
            std::vector<std::vector<std::uint32_t>> group(s->values);
            for (auto &g : group) { g.reserve(kBulkAddGroup); }
            std::int64_t added = 0;
            for (std::size_t i = 0; i < s->fresh.size(); ++i) {
                auto &g = group[i % s->values];
                g.push_back(s->fresh[i]);
                if (g.size() == kBulkAddGroup) {
                    roaring_bitmap_add_many(s->index[i % s->values], g.size(), g.data());
                    added += static_cast<std::int64_t>(g.size());
                    g.clear();
                }
            }
            for (std::size_t v = 0; v < s->values; ++v) {
                if (!group[v].empty()) {
                    roaring_bitmap_add_many(s->index[v], group[v].size(), group[v].data());
                    added += static_cast<std::int64_t>(group[v].size());
                }
            }
            return added;
        };
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = false;
        g_benchmarks.push_back(std::move(e));
    }
};
#endif

// ------------------------------------------------------------------------
// Sorted batch into a run container: one chunk held as `runs` evenly spaced
// runs (half of each period covered), a batch of ascending values drawn
// uniformly over the chunk - some land inside runs, some in gaps - handed over
// in one add_many_sorted() / roaring_bitmap_add_many() call. Every run starts
// from a copy of the same base, so the copy is part of both arms alike.
// Checksum = values added.
// ------------------------------------------------------------------------
struct RunBatchShape {
    std::uint32_t batch;
    std::uint32_t runs;
};
static constexpr RunBatchShape kRunBatchShapes[] = {
    { 8, 16 }, { 64, 16 }, { 512, 16 },
    { 8, 128 }, { 64, 128 }, { 512, 128 },
    { 8, 1024 }, { 64, 1024 }, { 512, 1024 },
};

static std::vector<std::uint32_t> make_run_batch_values(RunBatchShape const &shape) {
    std::mt19937 rng{ 0xBA7C4U + shape.batch + shape.runs };
    std::set<std::uint32_t> unique;
    while (unique.size() < shape.batch) { unique.insert(rng() & 0xFFFFU); }
    return { unique.begin(), unique.end() };
}

// Values of the batch that fall in a gap of the base: the base covers the first half of every period.
static std::int64_t expected_run_batch_added(RunBatchShape const &shape, std::vector<std::uint32_t> const &batch) {
    std::uint32_t const period = 65'536U / shape.runs;
    std::int64_t added = 0;
    for (auto const v : batch) { added += (v % period) >= period / 2; }
    return added;
}

// Both arms must add what the base's layout says they add, or their timings are of different work.
static void require_run_batch_added(char const *name, std::int64_t got, std::int64_t expected) {
    if (got != expected) {
        fprintf(stderr, "%s: added %lld values, expected %lld\n", name, static_cast<long long>(got), static_cast<long long>(expected));
        std::abort();
    }
}

template <class Arm>
struct register_frsr_run_batch_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    struct S {
        TestBitmap32 base;
        std::vector<std::uint32_t> batch;
    };
    static void run(RunBatchShape const &shape) {
        Entry e;
        char buf[160];
        snprintf(buf, sizeof(buf), "set_ops/%sSortedBatchIntoRuns/batch=%u/runs=%u", Arm::label(), shape.batch, shape.runs);
        e.name        = buf;
        e.description = "frsr::roaring::bitmap<uint32_t> add_many_sorted() of an ascending batch into a copy of a "
                        "single-chunk run container. Checksum = values added.";
        e.setup = [shape]() -> void * {
            auto *s = new S;
            std::uint32_t const period = 65'536U / shape.runs;
            for (std::uint32_t r = 0; r < shape.runs; ++r) {
                s->base.add_closed_range(r * period, r * period + period / 2 - 1);
            }
            s->base.optimize();
            s->batch = make_run_batch_values(shape);
            TestBitmap32 check{ s->base };
            check.add_many_sorted({ s->batch.data(), s->batch.size() });
            require_run_batch_added("frsr run batch", static_cast<std::int64_t>(check.size() - s->base.size()), expected_run_batch_added(shape, s->batch));
            return s;
        };
        e.run = [](void *sv) -> int64_t {
            auto *s = static_cast<S *>(sv);
            TestBitmap32 work{ s->base };
            work.add_many_sorted({ s->batch.data(), s->batch.size() });
            return static_cast<std::int64_t>(work.size() - s->base.size());
        };
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};

#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct register_cpp_run_batch_registrar {
    struct S {
        roaring_bitmap_t *base{};
        std::uint64_t base_cardinality{};
        std::vector<std::uint32_t> batch;
        ~S() { if (base) roaring_bitmap_free(base); }
    };
    static void run(RunBatchShape const &shape) {
        Entry e;
        char buf[160];
        snprintf(buf, sizeof(buf), "set_ops/%sSortedBatchIntoRuns/batch=%u/runs=%u", Arm::label(), shape.batch, shape.runs);
        e.name        = buf;
        e.description = "CRoaring roaring_bitmap_add_many() of the same ascending batch into a copy of the same "
                        "single-chunk run container. [croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_add_many";
        e.setup = [shape]() -> void * {
            auto *s = new S;
            s->base = Arm::create();
            std::uint32_t const period = 65'536U / shape.runs;
            for (std::uint32_t r = 0; r < shape.runs; ++r) {
                roaring_bitmap_add_range_closed(s->base, r * period, r * period + period / 2 - 1);
            }
            roaring_bitmap_run_optimize(s->base);
            s->batch = make_run_batch_values(shape);
            // CRoaring sums the runs on every cardinality query, so the base's is taken once, outside the timed region.
            s->base_cardinality = roaring_bitmap_get_cardinality(s->base);
            auto *check = Arm::copy(s->base);
            roaring_bitmap_add_many(check, s->batch.size(), s->batch.data());
            require_run_batch_added("CRoaring run batch", static_cast<std::int64_t>(roaring_bitmap_get_cardinality(check) - s->base_cardinality), expected_run_batch_added(shape, s->batch));
            roaring_bitmap_free(check);
            return s;
        };
        e.run = [](void *sv) -> int64_t {
            auto *s = static_cast<S *>(sv);
            auto *work = Arm::copy(s->base);
            roaring_bitmap_add_many(work, s->batch.size(), s->batch.data());
            auto const added = static_cast<std::int64_t>(roaring_bitmap_get_cardinality(work) - s->base_cardinality);
            roaring_bitmap_free(work);
            return added;
        };
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};
#endif

// ------------------------------------------------------------------------
// One value at a time into and out of a run container: one chunk held as
// `runs` evenly spaced runs (the first half of each period covered) and
// a list of values spread over them, each of which one add() and one remove()
// change and change back, so that the bitmap is the same after every pair.
//   change=split: the middle of a run is removed (two runs) and added (one).
//   change=end:   the first or last value of a run is removed and added.
//   change=gap:   a run of one value is added in a gap and removed.
//   change=none:  a value held is added, one not held is removed.
// SharedRunAddRemoveOne does each pair on a copy of its own, so a bitmap that
// shares its containers copies the run list first. RunAddRemoveRange does the
// same with one add_closed_range() and one remove_closed_range():
//   change=split: a quarter of a run, inside it, is removed and added.
//   change=gap:   a quarter of a gap, inside it, is added and removed.
//   change=join:  a whole gap is added, which joins two runs, and removed.
// Checksum = values held.
// ------------------------------------------------------------------------
enum class RunChange : std::uint8_t { split, end, gap, none, join };
struct RunChangeShape {
    char const *label;
    RunChange change;
};
static constexpr RunChangeShape kRunChangeShapes[] = {
    { "split", RunChange::split }, { "end", RunChange::end }, { "gap", RunChange::gap }, { "none", RunChange::none },
};
static constexpr RunChangeShape kRunRangeChangeShapes[] = {
    { "split", RunChange::split }, { "gap", RunChange::gap }, { "join", RunChange::join },
};
static constexpr std::uint32_t kRunChangeRuns[] = { 4, 64, 484, 1'500 };
static constexpr std::size_t kRunChangePairs = 256;

struct RunChangeValues {
    std::uint32_t first;    // of the first call of the pair
    std::uint32_t second;   // of the second: the same value, but for change=none
    std::uint32_t length;   // of the range that starts there, for the calls that take one
};

static std::vector<RunChangeValues> make_run_change_values(RunChange const change, std::uint32_t const runs) {
    std::uint32_t const period = 65'536U / runs;
    std::mt19937 rng{ 0x51461EU + runs };
    std::vector<RunChangeValues> values;
    for (std::size_t i = 0; i < kRunChangePairs; ++i) {
        std::uint32_t const begin = (rng() % runs) * period;
        std::uint32_t const middle = begin + period / 4;
        std::uint32_t const gap = begin + period / 2 + period / 4;
        std::uint32_t const part = period / 8;
        switch (change) {
            case RunChange::split: values.push_back({ middle, middle, part }); break;
            case RunChange::end:   { std::uint32_t const at = i % 2 == 0 ? begin : begin + period / 2 - 1; values.push_back({ at, at, 1 }); break; }
            case RunChange::gap:   values.push_back({ gap, gap, part }); break;
            case RunChange::none:  values.push_back({ middle, gap, 1 }); break;
            case RunChange::join:  { std::uint32_t const at = begin + period / 2; values.push_back({ at, at, period - period / 2 }); break; }
        }
    }
    return values;
}

static void require_run_change_undone(char const *name, std::uint64_t const got, std::uint64_t const expected) {
    if (got != expected) {
        fprintf(stderr, "%s: %llu values, expected %llu\n", name, static_cast<unsigned long long>(got), static_cast<unsigned long long>(expected));
        std::abort();
    }
}

static std::string run_change_name(char const *const arm, bool const shared, bool const ranges, RunChangeShape const &shape, std::uint32_t const runs) {
    char buf[160];
    snprintf(buf, sizeof(buf), "set_ops/%s%sRunAddRemove%s/change=%s/runs=%u", arm, shared ? "Shared" : "", ranges ? "Range" : "One", shape.label, runs);
    return buf;
}

template <class Arm, bool ranges>
struct frsr_run_change_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    struct S {
        TestBitmap32 base;
        std::vector<RunChangeValues> values;
    };
    template <RunChange change>
    static void pair(TestBitmap32 &bm, RunChangeValues const &v) {
        if constexpr (ranges) {
            std::uint32_t const last = v.first + v.length - 1;
            if constexpr (change == RunChange::split) {
                bm.remove_closed_range(v.first, last);
                bm.add_closed_range(v.first, last);
            } else {
                bm.add_closed_range(v.first, last);
                bm.remove_closed_range(v.first, last);
            }
        } else if constexpr (change == RunChange::split || change == RunChange::end) {
            std::ignore = bm.remove(v.first);
            std::ignore = bm.add(v.second);
        } else {
            std::ignore = bm.add(v.first);
            std::ignore = bm.remove(v.second);
        }
    }
    template <RunChange change, bool shared>
    static int64_t pairs(void *sv) {
        auto *s = static_cast<S *>(sv);
        std::size_t held = 0;
        for (auto const &v : s->values) {
            if constexpr (shared) {
                TestBitmap32 work{ s->base };
                pair<change>(work, v);
                held += work.size();
            } else {
                pair<change>(s->base, v);
            }
        }
        return static_cast<int64_t>(shared ? held / s->values.size() : s->base.size());
    }
    template <bool shared>
    static int64_t (*pairs_of(RunChange const change))(void *) {
        switch (change) {
            case RunChange::split: return pairs<RunChange::split, shared>;
            case RunChange::end:   return pairs<RunChange::end,   shared>;
            case RunChange::gap:   return pairs<RunChange::gap,   shared>;
            case RunChange::none:  return pairs<RunChange::none,  shared>;
            case RunChange::join:  return pairs<RunChange::join,  shared>;
        }
        std::unreachable();
    }
    static void run(RunChangeShape const &shape, std::uint32_t const runs, bool const shared) {
        Entry e;
        e.name        = run_change_name(Arm::label(), shared, ranges, shape, runs);
        e.description = "frsr::roaring::bitmap<uint32_t> add() and remove() of one value (or of one range) in a single-chunk run container. "
                        "Checksum = values held.";
        e.setup = [shape, runs]() -> void * {
            auto *s = new S;
            std::uint32_t const period = 65'536U / runs;
            for (std::uint32_t r = 0; r < runs; ++r) { s->base.add_closed_range(r * period, r * period + period / 2 - 1); }
            s->base.optimize();
            s->values = make_run_change_values(shape.change, runs);
            std::ignore = pairs_of<false>(shape.change)(s);
            require_run_change_undone("frsr run change", s->base.size(), std::uint64_t{ runs } * (period / 2));
            return s;
        };
        e.run            = shared ? pairs_of<true>(shape.change) : pairs_of<false>(shape.change);
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = kRunChangePairs;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};

#if FRSR_ROARING_HAS_CROARING
template <class Arm, bool ranges>
struct cpp_run_change_registrar {
    struct S {
        roaring_bitmap_t *base{};
        std::uint64_t base_cardinality{};
        std::vector<RunChangeValues> values;
        ~S() { if (base) roaring_bitmap_free(base); }
    };
    template <RunChange change, bool shared>
    static int64_t pairs(void *sv) {
        auto *s = static_cast<S *>(sv);
        for (auto const &v : s->values) {
            auto *const work = shared ? Arm::copy(s->base) : s->base;
            if constexpr (ranges) {
                std::uint32_t const last = v.first + v.length - 1;
                if constexpr (change == RunChange::split) {
                    roaring_bitmap_remove_range_closed(work, v.first, last);
                    roaring_bitmap_add_range_closed(work, v.first, last);
                } else {
                    roaring_bitmap_add_range_closed(work, v.first, last);
                    roaring_bitmap_remove_range_closed(work, v.first, last);
                }
            } else if constexpr (change == RunChange::split || change == RunChange::end) {
                roaring_bitmap_remove(work, v.first);
                roaring_bitmap_add(work, v.second);
            } else {
                roaring_bitmap_add(work, v.first);
                roaring_bitmap_remove(work, v.second);
            }
            if constexpr (shared) { roaring_bitmap_free(work); }
        }
        // CRoaring sums the runs on every cardinality query, so the timed calls return the one taken in setup.
        return static_cast<int64_t>(s->base_cardinality);
    }
    template <bool shared>
    static int64_t (*pairs_of(RunChange const change))(void *) {
        switch (change) {
            case RunChange::split: return pairs<RunChange::split, shared>;
            case RunChange::end:   return pairs<RunChange::end,   shared>;
            case RunChange::gap:   return pairs<RunChange::gap,   shared>;
            case RunChange::none:  return pairs<RunChange::none,  shared>;
            case RunChange::join:  return pairs<RunChange::join,  shared>;
        }
        std::unreachable();
    }
    static void run(RunChangeShape const &shape, std::uint32_t const runs, bool const shared) {
        Entry e;
        e.name        = run_change_name(Arm::label(), shared, ranges, shape, runs);
        e.description = "CRoaring roaring_bitmap_add() and roaring_bitmap_remove() of the same value (or range) in the same run container. "
                        "[croaring-ref] deps/croaring/src/containers/run.c:run_container_add";
        e.setup = [shape, runs]() -> void * {
            auto *s = new S;
            s->base = Arm::create();
            std::uint32_t const period = 65'536U / runs;
            for (std::uint32_t r = 0; r < runs; ++r) { roaring_bitmap_add_range_closed(s->base, r * period, r * period + period / 2 - 1); }
            roaring_bitmap_run_optimize(s->base);
            s->values = make_run_change_values(shape.change, runs);
            s->base_cardinality = roaring_bitmap_get_cardinality(s->base);
            std::ignore = pairs_of<false>(shape.change)(s);
            require_run_change_undone("CRoaring run change", roaring_bitmap_get_cardinality(s->base), std::uint64_t{ runs } * (period / 2));
            return s;
        };
        e.run            = shared ? pairs_of<true>(shape.change) : pairs_of<false>(shape.change);
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = kRunChangePairs;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back(std::move(e));
    }
};
#endif

template <class Arm> using register_frsr_run_change_registrar       = frsr_run_change_registrar<Arm, false>;
template <class Arm> using register_frsr_run_range_change_registrar = frsr_run_change_registrar<Arm, true>;
#if FRSR_ROARING_HAS_CROARING
template <class Arm> using register_cpp_run_change_registrar        = cpp_run_change_registrar<Arm, false>;
template <class Arm> using register_cpp_run_range_change_registrar  = cpp_run_change_registrar<Arm, true>;
#endif

#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct register_cpp_bulk_add_registrar {
    struct S {
        std::vector<roaring_bitmap_t *> index;
        std::vector<std::uint32_t> fresh;
        std::size_t values{};
        ~S() { for (auto *bm : index) { if (bm) roaring_bitmap_free(bm); } }
    };
    static void run(std::size_t fresh_rows, BulkAddShape const &shape) {
        Entry e;
        char buf[160];
        snprintf(buf, sizeof(buf), "set_ops/%sBulkAddRows/rows=%zu/shape=%s", Arm::label(), fresh_rows, shape.label);
        e.name        = buf;
        e.description = "CRoaring roaring_bitmap_add_bulk() over the same per-value index. "
                        "[croaring-ref] deps/croaring/src/roaring.c:add_bulk_impl";
        e.setup = [fresh_rows, shape]() -> void * {
            auto *s = new S;
            s->values = shape.values;
            s->index.resize(shape.values);
            for (auto &bm : s->index) { bm = Arm::create(); }
            std::uint32_t row = 0;
            for (std::size_t i = 0; i < shape.existing; ++i) {
                for (std::size_t v = 0; v < shape.values; ++v) { roaring_bitmap_add(s->index[v], row++); }
            }
            s->fresh.reserve(fresh_rows);
            for (std::size_t i = 0; i < fresh_rows; ++i) { s->fresh.push_back(row++); }
            return s;
        };
        e.run = [](void *sv) -> int64_t {
            auto *s = static_cast<S *>(sv);
            std::vector<roaring_bulk_context_t> ctx(s->values);
            for (auto &c : ctx) { c = roaring_bulk_context_t{}; }
            for (std::size_t i = 0; i < s->fresh.size(); ++i) {
                auto const v = i % s->values;
                roaring_bitmap_add_bulk(s->index[v], &ctx[v], s->fresh[i]);
            }
            return static_cast<int64_t>(s->fresh.size());
        };
        e.teardown       = [](void *sv) { delete static_cast<S *>(sv); };
        e.ops_per_run    = 1;
        e.inner_reps     = kBinaryInnerReps;
        e.reusable_state = false;
        g_benchmarks.push_back(std::move(e));
    }
};
#endif

// ---- IndexBuild: a per-value bitmap index built from a table, window by window ----
// The rows of a table are taken a window of 2^22 consecutive rows (64 chunks) at a time, grouped by their
// value, and each value's rows (ascending) are appended to that value's bitmap in one call, every chunk
// built in its final form with 1024 values as the bitset threshold. From the second window on the bitmaps
// already hold the earlier chunks, so the call appends past them. The reference appends each chunk with
// ra_append; frsr calls add_sorted_many. A shape is how the rows spread over the values: `spread` draws a
// value per row, `blocks` per 64 consecutive rows. Fewer values make the chunks of each bitmap fuller:
// arrays below the threshold, bitsets well above it, the forms the two libraries agree on only from the
// threshold up. Checksum = values held.
//
// Under glibc's allocator the time of a run also depends on whether the heap is trimmed after it. The index a
// run frees coalesces, and once a free reaches the top of the heap glibc hands the memory above its trim
// threshold back to the system, so the next run faults every page of its bitsets in again: two to four times
// the time of a run that reuses them. frsr keeps each container's header in the chunk table, so where the
// chunks are bitsets all a run frees is 8 KiB payload blocks and tables, which coalesce to the top. The
// reference also frees a small header per container; glibc keeps the last few freed blocks of each small size
// in a per-thread cache that never coalesces, and one of them left just below the top keeps the rest of the
// freed heap off it, so nothing is trimmed. Whether one is left there depends on where the heap's blocks
// happen to lie, not on the calls: the reference's two arms make the same allocation calls, and on the spread
// shapes one is trimmed and the other is not. With trimming off (GLIBC_TUNABLES=glibc.malloc.trim_threshold=...)
// both libraries reuse the memory and the frsr arms are the faster; with that cache off
// (glibc.malloc.tcache_count=0) both are trimmed. Under mimalloc, which keeps the freed memory for the next
// run, neither is.
struct IndexBuildShape { char const *label; std::uint32_t values; std::uint32_t block; };
static constexpr IndexBuildShape kIndexBuildShapes[]{
    { "spread/values=200", 200, 1 },
    { "spread/values=40" , 40 , 1 },
    { "spread/values=8"  , 8  , 1 },
    { "blocks/values=40" , 40 , 64 },
};
static constexpr std::uint32_t kIndexBuildWindowRows{ std::uint32_t{ 1 } << 22 };
static constexpr std::uint32_t kIndexBuildWindows  { 3 };
static constexpr std::uint16_t kIndexBuildBitsetThreshold{ 1024 };

// rows[ window ][ value ]: the window's rows of that value, ascending
using IndexBuildRows = std::vector<std::vector<std::vector<std::uint32_t>>>;
static IndexBuildRows index_build_rows( IndexBuildShape const &shape ) {
    std::mt19937_64 rng{ 0x1DB0'1D00ULL + shape.values * 131ULL + shape.block };
    IndexBuildRows rows( kIndexBuildWindows, std::vector<std::vector<std::uint32_t>>( shape.values ) );
    std::uint32_t value{ 0 };
    for ( std::uint32_t row{ 0 }; row < kIndexBuildWindows * kIndexBuildWindowRows; ++row ) {
        if ( row % shape.block == 0 ) {
            value = static_cast<std::uint32_t>( rng() % shape.values );
        }
        rows[ row / kIndexBuildWindowRows ][ value ].push_back( row );
    }
    return rows;
}

template <class Arm>
struct register_frsr_index_build_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    struct S { IndexBuildRows rows; std::uint32_t values{}; };
    static void run( IndexBuildShape const &shape ) {
        Entry e;
        e.name        = std::string( "set_ops/" ) + Arm::label() + "IndexBuild/" + shape.label;
        e.description = "frsr::roaring::bitmap<uint32_t> add_sorted_many( rows, 1024 ) of every value's rows, window "
                        "by window, into that value's bitmap.";
        e.setup = [shape]() -> void * {
            auto *s = new S;
            s->rows   = index_build_rows( shape );
            s->values = shape.values;
            return s;
        };
        e.run = []( void *sv ) -> int64_t {
            auto const *s = static_cast<S const *>( sv );
            std::vector<TestBitmap32> index( s->values );
            for ( auto const &window : s->rows ) {
                for ( std::uint32_t v{ 0 }; v < s->values; ++v ) {
                    index[ v ].add_sorted_many( { window[ v ].data(), window[ v ].size() }, kIndexBuildBitsetThreshold );
                }
            }
            std::int64_t held{ 0 };
            for ( auto const &bm : index ) { held += static_cast<std::int64_t>( bm.size() ); }
            return held;
        };
        e.teardown       = []( void *sv ) { delete static_cast<S *>( sv ); };
        e.ops_per_run    = 1;
        e.inner_reps     = 1;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};

#if FRSR_ROARING_HAS_CROARING
// The reference: each chunk's values appended past the bitmap's last chunk in the form their count calls for.
static void croaring_append_sorted( roaring_bitmap_t *const bm, std::span<std::uint32_t const> const values, std::uint16_t const bitset_threshold ) {
    using namespace roaring::internal;
    auto *const ra{ &bm->high_low_container };
    auto it{ values.begin() };
    while ( it != values.end() ) {
        auto const key{ static_cast<std::uint16_t>( *it >> 16 ) };
        auto group_end{ it };
        while ( group_end != values.end() && static_cast<std::uint16_t>( *group_end >> 16 ) == key ) { ++group_end; }
        auto const group_size{ static_cast<std::int32_t>( group_end - it ) };
        if ( group_size > bitset_threshold ) {
            auto *const bc{ bitset_container_create() };
            for ( auto p{ it }; p != group_end; ++p ) { bitset_container_set( bc, static_cast<std::uint16_t>( *p & 0xFFFF ) ); }
            ra_append( ra, key, bc, BITSET_CONTAINER_TYPE );
        } else {
            auto *const ac{ array_container_create_given_capacity( group_size ) };
            for ( auto p{ it }; p != group_end; ++p ) { ac->array[ ac->cardinality++ ] = static_cast<std::uint16_t>( *p & 0xFFFF ); }
            ra_append( ra, key, ac, ARRAY_CONTAINER_TYPE );
        }
        it = group_end;
    }
}

template <class Arm>
struct register_cpp_index_build_registrar {
    struct S { IndexBuildRows rows; std::uint32_t values{}; };
    static void run( IndexBuildShape const &shape ) {
        Entry e;
        e.name        = std::string( "set_ops/" ) + Arm::label() + "IndexBuild/" + shape.label;
        e.description = "CRoaring: every value's rows, window by window, appended to that value's bitmap a chunk at "
                        "a time, a bitset above 1024 values and an array otherwise. "
                        "[croaring-ref] deps/croaring/src/roaring_array.c:ra_append";
        e.setup = [shape]() -> void * {
            auto *s = new S;
            s->rows   = index_build_rows( shape );
            s->values = shape.values;
            return s;
        };
        e.run = []( void *sv ) -> int64_t {
            auto const *s = static_cast<S const *>( sv );
            std::vector<roaring_bitmap_t *> index( s->values );
            for ( auto &bm : index ) { bm = Arm::create(); }
            for ( auto const &window : s->rows ) {
                for ( std::uint32_t v{ 0 }; v < s->values; ++v ) {
                    croaring_append_sorted( index[ v ], { window[ v ].data(), window[ v ].size() }, kIndexBuildBitsetThreshold );
                }
            }
            std::int64_t held{ 0 };
            for ( auto *const bm : index ) {
                held += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( bm ) );
                roaring_bitmap_free( bm );
            }
            return held;
        };
        e.teardown       = []( void *sv ) { delete static_cast<S *>( sv ); };
        e.ops_per_run    = 1;
        e.inner_reps     = 1;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};
#endif

// ---- IndexUpdate: rows of a per-value bitmap index move to another value ----
// The index of a table (one bitmap per value, over 2^20 rows, built as IndexBuild builds it) is copied, sharing
// its containers, and a batch of rows changes value: each value's bitmap has the rows that left it removed and
// the rows that came to it added, both handed over as one ascending list per value. The rows of a batch are
// drawn at random or are one block of consecutive rows. The reference removes and adds a value's list chunk by
// chunk: a merge into the array, the bits set or cleared in a bitset, a value at a time into a run, and a new
// chunk in the form its count calls for. Both copy the whole index first and let it go after the batch, so every
// container the batch changes is cloned into a block of its own that lives until the end, as in the copy the
// index's user keeps; a copy released value by value would hand each value's clones the blocks the previous
// value's clones just freed, still in cache. Checksum = values held after the batch.
struct IndexUpdateShape { char const *label; std::uint32_t values; std::uint32_t rows; bool block; };
static constexpr IndexUpdateShape kIndexUpdateShapes[]{
    { "values=200/rows=64/random"  , 200, 64  , false },
    { "values=200/rows=4096/random", 200, 4096, false },
    { "values=200/rows=4096/block" , 200, 4096, true  },
    { "values=8/rows=64/random"    , 8  , 64  , false },
    { "values=8/rows=4096/random"  , 8  , 4096, false },
    { "values=8/rows=4096/block"   , 8  , 4096, true  },
};
static constexpr std::uint32_t kIndexUpdateRows{ std::uint32_t{ 1 } << 20 };

struct IndexUpdateData {
    std::vector<std::vector<std::uint32_t>> base;    // per value: its rows, ascending
    std::vector<std::vector<std::uint32_t>> removed; // per value: the rows that leave it, ascending
    std::vector<std::vector<std::uint32_t>> added;   // per value: the rows that come to it, ascending
};
static IndexUpdateData index_update_data( IndexUpdateShape const &shape ) {
    std::mt19937_64 rng{ 0x1DB0'0DA7ULL + shape.values * 131ULL + shape.rows + ( shape.block ? 7ULL : 0ULL ) };
    IndexUpdateData d;
    d.base.resize( shape.values );
    d.removed.resize( shape.values );
    d.added.resize( shape.values );
    std::vector<std::uint32_t> value_of( kIndexUpdateRows );
    for ( std::uint32_t row{ 0 }; row < kIndexUpdateRows; ++row ) {
        value_of[ row ] = static_cast<std::uint32_t>( rng() % shape.values );
        d.base[ value_of[ row ] ].push_back( row );
    }
    std::vector<std::uint32_t> moved;
    if ( shape.block ) {
        auto const first{ static_cast<std::uint32_t>( rng() % ( kIndexUpdateRows - shape.rows ) ) };
        for ( std::uint32_t i{ 0 }; i < shape.rows; ++i ) { moved.push_back( first + i ); }
    } else {
        std::set<std::uint32_t> picked;
        while ( picked.size() < shape.rows ) { picked.insert( static_cast<std::uint32_t>( rng() % kIndexUpdateRows ) ); }
        moved.assign( picked.begin(), picked.end() );
    }
    for ( auto const row : moved ) {
        auto const from{ value_of[ row ] };
        auto const to  { static_cast<std::uint32_t>( ( from + 1 + rng() % ( shape.values - 1 ) ) % shape.values ) };
        d.removed[ from ].push_back( row );
        d.added  [ to   ].push_back( row );
    }
    return d;
}

template <class Arm>
struct register_frsr_index_update_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    struct S { IndexUpdateData d; std::vector<TestBitmap32> index; };
    static void run( IndexUpdateShape const &shape ) {
        Entry e;
        e.name        = std::string( "set_ops/" ) + Arm::label() + "IndexUpdate/" + shape.label;
        e.description = "frsr::roaring::bitmap<uint32_t>: a copy of a per-value index, remove_many_sorted() of the "
                        "rows that leave each value and add_many_sorted() of the rows that come to it.";
        e.setup = [shape]() -> void * {
            auto *s = new S;
            s->d = index_update_data( shape );
            s->index.resize( shape.values );
            for ( std::uint32_t v{ 0 }; v < shape.values; ++v ) {
                s->index[ v ].add_sorted_many( { s->d.base[ v ].data(), s->d.base[ v ].size() }, kIndexBuildBitsetThreshold );
            }
            return s;
        };
        e.run = []( void *sv ) -> int64_t {
            auto const *s = static_cast<S const *>( sv );
            auto copy{ s->index };
            std::int64_t held{ 0 };
            for ( std::size_t v{ 0 }; v < copy.size(); ++v ) {
                copy[ v ].remove_many_sorted( { s->d.removed[ v ].data(), s->d.removed[ v ].size() } );
                copy[ v ].add_many_sorted   ( { s->d.added  [ v ].data(), s->d.added  [ v ].size() } );
                held += static_cast<std::int64_t>( copy[ v ].size() );
            }
            return held;
        };
        e.teardown       = []( void *sv ) { delete static_cast<S *>( sv ); };
        e.ops_per_run    = 1;
        e.inner_reps     = 1;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};

#if FRSR_ROARING_HAS_CROARING
// The reference's sorted batch removal: chunk by chunk, an array merged in place, a bitset's bits cleared (an
// array again at or below the array limit), a run a value at a time; a chunk left empty is dropped.
static void croaring_remove_sorted( roaring_bitmap_t *const bm, std::span<std::uint32_t const> const values ) {
    using namespace roaring::internal;
    auto *const ra{ &bm->high_low_container };
    std::size_t vi{ 0 };
    while ( vi < values.size() ) {
        auto const key{ static_cast<std::uint16_t>( values[ vi ] >> 16 ) };
        auto const group_start{ vi };
        do { ++vi; } while ( vi < values.size() && static_cast<std::uint16_t>( values[ vi ] >> 16 ) == key );
        auto const pos{ ra_get_index( ra, key ) };
        if ( pos < 0 ) { continue; }
        ra_unshare_container_at_index( ra, static_cast<std::uint16_t>( pos ) );
        auto typecode{ ra->typecodes[ pos ] };
        auto *container{ ra->containers[ pos ] };
        if ( typecode == ARRAY_CONTAINER_TYPE ) {
            auto *const ac{ CAST_array( container ) };
            auto *dst{ ac->array };
            auto const *src{ ac->array };
            auto const *const src_end{ ac->array + ac->cardinality };
            auto ri{ group_start };
            while ( src < src_end && ri < vi ) {
                auto const removed{ static_cast<std::uint16_t>( values[ ri ] & 0xFFFF ) };
                if ( *src < removed ) { *dst++ = *src++; }
                else if ( *src == removed ) { ++src; ++ri; }
                else { ++ri; }
            }
            if ( dst != src && src < src_end ) { std::memmove( dst, src, static_cast<std::size_t>( src_end - src ) * sizeof( *src ) ); }
            dst += src_end - src;
            ac->cardinality = static_cast<std::int32_t>( dst - ac->array );
        } else if ( typecode == BITSET_CONTAINER_TYPE ) {
            auto *const bc{ CAST_bitset( container ) };
            for ( auto j{ group_start }; j < vi; ++j ) {
                auto const low{ values[ j ] & 0xFFFF };
                bc->cardinality -= static_cast<std::int32_t>( ( bc->words[ low >> 6 ] >> ( low & 63 ) ) & 1 );
                bc->words[ low >> 6 ] &= ~( UINT64_C( 1 ) << ( low & 63 ) );
            }
            if ( bc->cardinality <= DEFAULT_MAX_SIZE ) {
                auto *const ac{ array_container_from_bitset( bc ) };
                bitset_container_free( bc );
                container = ac;
                typecode  = ARRAY_CONTAINER_TYPE;
                ra->containers[ pos ] = ac;
                ra->typecodes [ pos ] = ARRAY_CONTAINER_TYPE;
            }
        } else {
            for ( auto j{ group_start }; j < vi; ++j ) {
                std::uint8_t new_typecode;
                auto *const new_container{ container_remove( container, static_cast<std::uint16_t>( values[ j ] & 0xFFFF ), typecode, &new_typecode ) };
                if ( new_container != container ) {
                    container_free( container, typecode );
                    ra->containers[ pos ] = new_container;
                    ra->typecodes [ pos ] = new_typecode;
                }
                container = new_container;
                typecode  = new_typecode;
            }
        }
        if ( !container_nonzero_cardinality( container, typecode ) ) {
            container_free( container, typecode );
            ra_remove_at_index( ra, pos );
        }
    }
}

// The reference's sorted batch addition: chunk by chunk, a new chunk an array up to the array limit and a bitset
// past it, an array merged through a stack buffer (a bitset once the sum passes the limit), a bitset's bits set,
// a run a value at a time.
static void croaring_add_sorted( roaring_bitmap_t *const bm, std::span<std::uint32_t const> const values ) {
    using namespace roaring::internal;
    auto *const ra{ &bm->high_low_container };
    auto const set_bits{ []( bitset_container_t *const bc, std::span<std::uint32_t const> const group ) {
        for ( auto const value : group ) {
            auto const low{ value & 0xFFFF };
            if ( !( ( bc->words[ low >> 6 ] >> ( low & 63 ) ) & 1 ) ) {
                bc->words[ low >> 6 ] |= UINT64_C( 1 ) << ( low & 63 );
                ++bc->cardinality;
            }
        }
    } };
    std::size_t vi{ 0 };
    while ( vi < values.size() ) {
        auto const key{ static_cast<std::uint16_t>( values[ vi ] >> 16 ) };
        auto const group_start{ vi };
        do { ++vi; } while ( vi < values.size() && static_cast<std::uint16_t>( values[ vi ] >> 16 ) == key );
        auto const group_size{ static_cast<std::int32_t>( vi - group_start ) };
        auto const group{ values.subspan( group_start, vi - group_start ) };
        auto const pos{ ra_get_index( ra, key ) };
        if ( pos < 0 ) {
            if ( group_size <= DEFAULT_MAX_SIZE ) {
                auto *const ac{ array_container_create_given_capacity( group_size ) };
                for ( auto const value : group ) { ac->array[ ac->cardinality++ ] = static_cast<std::uint16_t>( value & 0xFFFF ); }
                ra_insert_new_key_value_at( ra, -pos - 1, key, ac, ARRAY_CONTAINER_TYPE );
            } else {
                auto *const bc{ bitset_container_create() };
                set_bits( bc, group );
                ra_insert_new_key_value_at( ra, -pos - 1, key, bc, BITSET_CONTAINER_TYPE );
            }
            continue;
        }
        ra_unshare_container_at_index( ra, static_cast<std::uint16_t>( pos ) );
        auto typecode{ ra->typecodes[ pos ] };
        auto *container{ ra->containers[ pos ] };
        if ( typecode == ARRAY_CONTAINER_TYPE ) {
            auto *const ac{ CAST_array( container ) };
            if ( ac->cardinality + group_size > DEFAULT_MAX_SIZE ) {
                auto *const bc{ bitset_container_from_array( ac ) };
                set_bits( bc, group );
                array_container_free( ac );
                ra->containers[ pos ] = bc;
                ra->typecodes [ pos ] = BITSET_CONTAINER_TYPE;
            } else {
                std::uint16_t merged[ DEFAULT_MAX_SIZE ];
                std::int32_t mi{ 0 };
                std::int32_t si{ 0 };
                auto ni{ group_start };
                while ( si < ac->cardinality && ni < vi ) {
                    auto const nv{ static_cast<std::uint16_t>( values[ ni ] & 0xFFFF ) };
                    if ( ac->array[ si ] < nv ) { merged[ mi++ ] = ac->array[ si++ ]; }
                    else {
                        if ( ac->array[ si ] == nv ) { ++si; }
                        merged[ mi++ ] = nv;
                        do { ++ni; } while ( ni < vi && static_cast<std::uint16_t>( values[ ni ] & 0xFFFF ) == nv );
                    }
                }
                while ( si < ac->cardinality ) { merged[ mi++ ] = ac->array[ si++ ]; }
                while ( ni < vi ) {
                    auto const nv{ static_cast<std::uint16_t>( values[ ni ] & 0xFFFF ) };
                    merged[ mi++ ] = nv;
                    do { ++ni; } while ( ni < vi && static_cast<std::uint16_t>( values[ ni ] & 0xFFFF ) == nv );
                }
                if ( mi > ac->capacity ) { array_container_grow( ac, mi, false ); }
                std::memcpy( ac->array, merged, static_cast<std::size_t>( mi ) * sizeof( std::uint16_t ) );
                ac->cardinality = mi;
            }
        } else if ( typecode == BITSET_CONTAINER_TYPE ) {
            set_bits( CAST_bitset( container ), group );
        } else {
            for ( auto const value : group ) {
                std::uint8_t new_typecode;
                auto *const new_container{ container_add( container, static_cast<std::uint16_t>( value & 0xFFFF ), typecode, &new_typecode ) };
                if ( new_container != container ) {
                    container_free( container, typecode );
                    ra->containers[ pos ] = new_container;
                    ra->typecodes [ pos ] = new_typecode;
                }
                container = new_container;
                typecode  = new_typecode;
            }
        }
    }
}

template <class Arm>
struct register_cpp_index_update_registrar {
    struct S {
        IndexUpdateData d;
        std::vector<roaring_bitmap_t *> index;
        ~S() { for ( auto *const bm : index ) { roaring_bitmap_free( bm ); } }
    };
    static void run( IndexUpdateShape const &shape ) {
        Entry e;
        e.name        = std::string( "set_ops/" ) + Arm::label() + "IndexUpdate/" + shape.label;
        e.description = "CRoaring: a copy of the same per-value index, each value's rows removed and added a chunk "
                        "at a time. [croaring-ref] deps/croaring/src/roaring_array.c:ra_get_index";
        e.setup = [shape]() -> void * {
            auto *s = new S;
            s->d = index_update_data( shape );
            for ( std::uint32_t v{ 0 }; v < shape.values; ++v ) {
                s->index.push_back( Arm::create() );
                croaring_append_sorted( s->index.back(), { s->d.base[ v ].data(), s->d.base[ v ].size() }, kIndexBuildBitsetThreshold );
            }
            return s;
        };
        e.run = []( void *sv ) -> int64_t {
            auto const *s = static_cast<S const *>( sv );
            std::int64_t held{ 0 };
            std::vector<roaring_bitmap_t *> copy;
            copy.reserve( s->index.size() );
            for ( auto const *const bm : s->index ) { copy.emplace_back( Arm::copy( bm ) ); }
            for ( std::size_t v{ 0 }; v < copy.size(); ++v ) {
                croaring_remove_sorted( copy[ v ], { s->d.removed[ v ].data(), s->d.removed[ v ].size() } );
                croaring_add_sorted   ( copy[ v ], { s->d.added  [ v ].data(), s->d.added  [ v ].size() } );
                held += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( copy[ v ] ) );
            }
            for ( auto *const bm : copy ) { roaring_bitmap_free( bm ); }
            return held;
        };
        e.teardown       = []( void *sv ) { delete static_cast<S *>( sv ); };
        e.ops_per_run    = 1;
        e.inner_reps     = 1;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};
#endif

// ========== top-level registration ==========

void register_benchmarks() {
    for (std::size_t count : kCounts) {
        for (auto const &ov : kOverlaps) {
            std::size_t const offset = count * ov.num / ov.den;
            arms::for_each_frsr<register_frsr_binary_registrar>(count, offset, ov.label);
#if FRSR_ROARING_HAS_CROARING
            arms::for_each_croaring<register_cpp_binary_registrar>(count, offset, ov.label);
#endif
            arms::for_each_frsr<register_frsr_remove_many_registrar>(count, ov.label);
#if FRSR_ROARING_HAS_CROARING
            arms::for_each_croaring<register_cpp_remove_many_registrar>(count, ov.label);
#endif
            register_r64_binary(count, offset, ov.label);
            register_set_binary(count, offset, ov.label);
        }
        if (count >= 100'000) {
            for (auto const shape : kIterateShapes) {
                for (bool const callback_walk : { false, true }) {
                    arms::for_each_frsr<register_frsr_iterate_registrar>(shape, callback_walk);
    #if FRSR_ROARING_HAS_CROARING
                    arms::for_each_croaring<register_cpp_iterate_registrar>(shape, callback_walk);
    #endif
                }
            }
            for (auto const &shape : kCopyShapes) {
                arms::for_each_frsr<register_frsr_copy_registrar>(shape);
#if FRSR_ROARING_HAS_CROARING
                arms::for_each_croaring<register_cpp_copy_registrar>(shape);
#endif
                for (auto const kind : { CopyThen::first_write, CopyThen::no_op_mutate }) {
                    arms::for_each_frsr<register_frsr_copy_then_registrar>(shape, kind);
#if FRSR_ROARING_HAS_CROARING
                    arms::for_each_croaring<register_cpp_copy_then_registrar>(shape, kind);
#endif
                }
                arms::for_each_frsr<register_frsr_copy_then_registrar>(shape, CopyThen::run_shaped_no_op);
                for (auto const kind : { SharedCopy::drop, SharedCopy::first_write, SharedCopy::no_op_mutate }) {
                    arms::for_each_frsr<register_frsr_shared_copy_registrar>(shape, kind);
                }
            }
            for (auto const &shape : kRunBatchShapes) {
                arms::for_each_frsr<register_frsr_run_batch_registrar>(shape);
#if FRSR_ROARING_HAS_CROARING
                arms::for_each_croaring<register_cpp_run_batch_registrar>(shape);
#endif
            }
            for (bool const shared : { false, true }) {
                for (auto const &shape : kRunChangeShapes) {
                    for (auto const runs : kRunChangeRuns) {
                        arms::for_each_frsr<register_frsr_run_change_registrar>(shape, runs, shared);
#if FRSR_ROARING_HAS_CROARING
                        arms::for_each_croaring<register_cpp_run_change_registrar>(shape, runs, shared);
#endif
                    }
                }
                for (auto const &shape : kRunRangeChangeShapes) {
                    for (auto const runs : kRunChangeRuns) {
                        arms::for_each_frsr<register_frsr_run_range_change_registrar>(shape, runs, shared);
#if FRSR_ROARING_HAS_CROARING
                        arms::for_each_croaring<register_cpp_run_range_change_registrar>(shape, runs, shared);
#endif
                    }
                }
            }
            for (auto const &shape : kBulkAddShapes) {
                arms::for_each_frsr<register_frsr_bulk_add_registrar>(std::size_t{ 200'000 }, shape);
#if FRSR_ROARING_HAS_CROARING
                arms::for_each_croaring<register_cpp_bulk_add_registrar>(std::size_t{ 200'000 }, shape);
#endif
                arms::for_each_frsr<register_frsr_bulk_add_grouped_registrar>(std::size_t{ 200'000 }, shape);
#if FRSR_ROARING_HAS_CROARING
                arms::for_each_croaring<register_cpp_bulk_add_grouped_registrar>(std::size_t{ 200'000 }, shape);
#endif
            }
        }
        for (auto const &shape : kToArrayShapes) {
            arms::for_each_frsr<register_frsr_to_array_registrar>(count >= 100'000 ? std::size_t{ 16 } : std::size_t{ 2 }, shape);
#if FRSR_ROARING_HAS_CROARING
            arms::for_each_croaring<register_cpp_to_array_registrar>(count >= 100'000 ? std::size_t{ 16 } : std::size_t{ 2 }, shape);
#endif
        }
        // sparse many-chunk variant: b shifted by ~half the chunk span for ~50% chunk overlap.
        std::size_t const b_chunk_offset = std::max(std::size_t{ 1 }, count / kSparsePerChunk / 2 );
        arms::for_each_frsr<register_frsr_binary_sparse_registrar>(count, b_chunk_offset);
#if FRSR_ROARING_HAS_CROARING
        arms::for_each_croaring<register_cpp_binary_sparse_registrar>(count, b_chunk_offset);
#endif
    }
    for (auto const &shape : kIndexBuildShapes) {
        arms::for_each_frsr<register_frsr_index_build_registrar>(shape);
#if FRSR_ROARING_HAS_CROARING
        arms::for_each_croaring<register_cpp_index_build_registrar>(shape);
#endif
    }
    for (auto const &shape : kIndexUpdateShapes) {
        arms::for_each_frsr<register_frsr_index_update_registrar>(shape);
#if FRSR_ROARING_HAS_CROARING
        arms::for_each_croaring<register_cpp_index_update_registrar>(shape);
#endif
    }
    for (auto const &shape : kToArray64Shapes) {
        arms::for_each_frsr64<register_frsr_to_array64_registrar>(shape);
#if FRSR_ROARING_HAS_CROARING
        register_r64_to_array64(shape);
#endif
    }
    for (OrManySparseShape const shape : std::initializer_list<OrManySparseShape>{
        { 40 }, { 100 }, { 200 }, { 400 }, { 800 }, { 100, 1 }, { 1000, 1 }, { 20'000, 1 }, { 100, 31 }, { 1000, 31 }, { 20'000, 31 }
    }) {
        arms::for_each_frsr<register_frsr_or_many_sparse_registrar>(shape);
#if FRSR_ROARING_HAS_CROARING
        arms::for_each_croaring<register_cpp_or_many_sparse_registrar>(shape);
#endif
    }
    for (std::size_t count : kCounts) {
        register_nway_union(count);
        register_nway_union_sparse(count);
        arms::for_each_frsr<register_frsr_run_heavy_registrar>(count);
#if FRSR_ROARING_HAS_CROARING
        arms::for_each_croaring<register_cpp_run_heavy_registrar>(count);
#endif
    }
    // Promotion-band sweep: 512 and 8192 are controls (both libraries agree on
    // the form there); 2048 is the window where the policies diverge.
    for (std::size_t band : { std::size_t{512}, std::size_t{2048}, std::size_t{8192} }) {
        arms::for_each_frsr<register_frsr_and_small_vs_band_registrar>(band, /*as_bitset=*/false);
        arms::for_each_frsr<register_frsr_and_small_vs_band_registrar>(band, /*as_bitset=*/true );
        arms::for_each_frsr<register_frsr_lazy_union_fold_registrar>(band);
        arms::for_each_frsr<register_frsr_lazy_union_accum_registrar>(band);
        arms::for_each_frsr<register_frsr_lazy_fold_only_registrar>(band);
        arms::for_each_frsr<register_frsr_lazy_union_fold_optimized_registrar>(band, /*keep_bitsets=*/false);
        arms::for_each_frsr<register_frsr_lazy_union_fold_optimized_registrar>(band, /*keep_bitsets=*/true );
#if FRSR_ROARING_HAS_CROARING
#if FRSR_ROARING_HAS_CROARING
        // CRoaring converts an array container to a bitset above this many
        // elements and converts it back below, so its container form follows
        // the band rather than a caller's request.
        constexpr std::size_t kCroaringArrayLimit{ 4096 };
        // Hence only the form CRoaring chooses here has a reference arm; the
        // opposite form (a bitset at 512 or 2048, an array at 8192) cannot be
        // built through its public API and stays unscoreable.
        arms::for_each_croaring<register_cpp_and_small_vs_band_registrar>(band, /*as_bitset=*/band > kCroaringArrayLimit);
        arms::for_each_croaring<register_cpp_lazy_union_fold_registrar>(band);
        arms::for_each_croaring<register_cpp_lazy_union_accum_registrar>(band);
        arms::for_each_croaring<register_cpp_lazy_fold_only_registrar>(band);
        arms::for_each_croaring<register_cpp_lazy_union_fold_optimize_registrar>(band, /*keep_bitsets=*/false);
        // repair_after_lazy() demotes every bitset at or below that same limit,
        // so the kept-bitsets state is unreachable at 512 and 2048 and those two
        // cells stay unscoreable; at 8192 nothing is demoted and CRoaring's one
        // finish is the reference for both names.
        if (band > kCroaringArrayLimit) {
            arms::for_each_croaring<register_cpp_lazy_union_fold_optimize_registrar>(band, /*keep_bitsets=*/true );
        }
#endif
#endif
    }
    // High-cardinality extension of the same fold shape: a downstream
    // workload's dominant OR shape is bitset x array with the bitset side
    // mostly in 16385-65536, well past the 512/2048/8192 sweep above.
    for (std::size_t band : { std::size_t{16384}, std::size_t{32768}, std::size_t{65536} }) {
        arms::for_each_frsr<register_frsr_lazy_union_fold_registrar>(band);
        arms::for_each_frsr<register_frsr_lazy_union_accum_registrar>(band);
        arms::for_each_frsr<register_frsr_lazy_fold_only_registrar>(band);
#if FRSR_ROARING_HAS_CROARING
#if FRSR_ROARING_HAS_CROARING
        arms::for_each_croaring<register_cpp_lazy_union_fold_registrar>(band);
        arms::for_each_croaring<register_cpp_lazy_union_accum_registrar>(band);
        arms::for_each_croaring<register_cpp_lazy_fold_only_registrar>(band);
#endif
#endif
    }
    arms::for_each_frsr<register_frsr_lazy_union_runs_registrar>(std::size_t{16384});
#if FRSR_ROARING_HAS_CROARING
    arms::for_each_croaring<register_cpp_lazy_union_runs_registrar>(std::size_t{16384});
#endif

    register_run_accum_and(20'000);
    arms::for_each_frsr<register_frsr_array_run_and_fold_registrar>(20'000);
    arms::for_each_frsr<register_frsr_array_run_and_fold_shared_registrar>(20'000);
#if FRSR_ROARING_HAS_CROARING
    arms::for_each_croaring<register_cpp_array_run_and_fold_registrar>(20'000);
#endif
#if FRSR_ROARING_HAS_CROARING
    arms::for_each_croaring<register_cpp_array_run_and_fold_shared_registrar>(20'000);
#endif

    arms::for_each_frsr<register_frsr_skewed_intersect_registrar>(100'000);
#if FRSR_ROARING_HAS_CROARING
#if FRSR_ROARING_HAS_CROARING
    arms::for_each_croaring<register_cpp_skewed_intersect_registrar>(100'000);
#endif
#endif
    arms::for_each_frsr<register_frsr_midskew_intersect_registrar>(100'000);
#if FRSR_ROARING_HAS_CROARING
#if FRSR_ROARING_HAS_CROARING
    arms::for_each_croaring<register_cpp_midskew_intersect_registrar>(100'000);
#endif
#endif
    arms::for_each_frsr<register_frsr_mixed_array_bitset_intersect_registrar>(100'000);
    for (std::size_t chunks : { std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{8}, std::size_t{16}, std::size_t{32}, std::size_t{64}, std::size_t{512} }) {
        arms::for_each_frsr<envelope::register_frsr_envelope_registrar>(chunks);
#if FRSR_ROARING_HAS_CROARING
        arms::for_each_croaring<envelope::register_cpp_envelope_registrar>(chunks);
#endif
    }
    arms::for_each_frsr<register_frsr_mixed_array_bitset_intersect_clustered_registrar>(100'000);
    arms::for_each_frsr<register_frsr_run_bitset_intersect_registrar>(100'000);
    arms::for_each_frsr<register_frsr_mixed_array_bitset_andnot_registrar>(100'000);
    arms::for_each_frsr<register_frsr_mixed_array_bitset_intersect_inplace_registrar>(100'000);
    arms::for_each_frsr<register_frsr_mixed_array_bitset_filter_unique_inplace_registrar>(100'000);
    arms::for_each_frsr<register_frsr_mixed_array_bitset_subtract_unique_inplace_registrar>(100'000);
#if FRSR_ROARING_HAS_CROARING
#if FRSR_ROARING_HAS_CROARING
    arms::for_each_croaring<register_cpp_mixed_array_bitset_intersect_registrar>(100'000);
#endif
#if FRSR_ROARING_HAS_CROARING
    arms::for_each_croaring<register_cpp_mixed_array_bitset_intersect_clustered_registrar>(100'000);
#endif
#if FRSR_ROARING_HAS_CROARING
    arms::for_each_croaring<register_cpp_run_bitset_intersect_registrar>(100'000);
#endif
#if FRSR_ROARING_HAS_CROARING
    arms::for_each_croaring<register_cpp_mixed_array_bitset_andnot_registrar>(100'000);
#endif
#if FRSR_ROARING_HAS_CROARING
    arms::for_each_croaring<register_cpp_mixed_array_bitset_intersect_inplace_registrar>(100'000);
#endif
#if FRSR_ROARING_HAS_CROARING
    arms::for_each_croaring<register_cpp_mixed_array_bitset_filter_unique_inplace_registrar>(100'000);
#endif
#if FRSR_ROARING_HAS_CROARING
    arms::for_each_croaring<register_cpp_mixed_array_bitset_subtract_unique_inplace_registrar>(100'000);
#endif
#endif

    for (std::size_t const ws : cold_heap::kWorkingSetSizes) {
        for (bool const andnot : { false, true }) {
            arms::for_each_frsr<cold_heap::register_frsr_cold_array_bitset_registrar>(ws, andnot);
#if FRSR_ROARING_HAS_CROARING
#if FRSR_ROARING_HAS_CROARING
            arms::for_each_croaring<cold_heap::register_cpp_cold_array_bitset_registrar>(ws, andnot);
#endif
#endif
        }
    }

    for (std::size_t const acard : { std::size_t{4}, std::size_t{16}, std::size_t{64},
                                     std::size_t{256}, std::size_t{1024}, std::size_t{4096} }) {
        for (bool const andnot : { false, true }) {
            arms::for_each_frsr<cold_heap::register_frsr_cold_card_registrar>(acard, andnot);
#if FRSR_ROARING_HAS_CROARING
#if FRSR_ROARING_HAS_CROARING
            arms::for_each_croaring<cold_heap::register_cpp_cold_card_registrar>(acard, andnot);
#endif
#endif
        }
    }

    saturated_bitset::register_benchmarks();
    large_run::register_benchmarks();
}

} // namespace set_ops

#endif // FRSR_ROARING_HAS_CROARING

// Benchmark Execution and Main
// ========================================================================

// FRSR_BENCH_REPS_MULT scales every band's repetition count. Meant for
// profiling: with the default reps a single band's process is dominated by
// fixture construction and startup, not by the operation being timed.
static int64_t reps_multiplier() {
    static const int64_t reps_mult{ []{
        if (char const *s = std::getenv("FRSR_BENCH_REPS_MULT")) { return std::max<int64_t>(1, std::strtoll(s, nullptr, 10)); }
        return int64_t{ 1 };
    }() };
    return reps_mult;
}

// How the selected entries are sequenced.
//   registration: each entry runs to completion (setup, warm pass, every rep, teardown) in registration order.
//   reversed:     the same, in reverse registration order.
//   interleaved:  the arms of one band run side by side: all are set up and warmed first, then each arm's reps are
//                 split into rounds, and every round runs one slice of each arm, the arm order rotated by the round
//                 number (arm (r + i) mod n runs i-th in round r). The round count is --rounds rounded up to a
//                 multiple of the band's arm count, so every arm takes every position equally often. Rotation keeps
//                 each arm's predecessor the same in every round, so carry-over from the arm run just before is not
//                 balanced.
//   shuffled:     as interleaved, with an independent uniformly random arm order per round and exactly --rounds
//                 rounds: positions and predecessors are balanced in expectation only.
// In both side-by-side orders every arm runs at least one rep per round.
enum class run_order { registration, reversed, interleaved, shuffled };

static char const * order_name(run_order const order) {
    switch (order) {
        case run_order::registration: return "registration";
        case run_order::reversed:     return "reversed";
        case run_order::interleaved:  return "interleaved";
        case run_order::shuffled:     return "shuffled";
    }
    return "?";
}

static bool side_by_side(run_order const order) {
    return order == run_order::interleaved || order == run_order::shuffled;
}

struct run_options {
    run_order order = run_order::registration;
    std::uint32_t rounds = 6;
    std::uint64_t seed = 0x6a09e667f3bcc908ULL;
    bool aa = false;             // every selected entry also runs as "<name>#aa"
    bool print_median = false;   // the second column prints the median instead of the mean
    double min_time_ms = 0;      // raise reps so the timed work adds up to at least this long
    FILE *dump = nullptr;        // one line per sample
    bool counters = false;       // each result line also carries the instructions and cycles of the timed run() calls
};

// The band an entry measures is its name with the arm label taken out of the second path segment. The label is that
// segment's leading run of [a-z0-9-] when an uppercase letter follows it: "cpp-cow" in
// "set_ops/cpp-cowEnvelopePerChunk/chunks=8", whose band is "set_ops/EnvelopePerChunk/chunks=8". A name without a
// label is a band of its own. That includes synthetic/Contains{Cold,Warm}{Low,Mod,High}, the CRoaring arms of the
// frsr ContainsCold/ContainsWarm bands: registered without a label, they never run side by side with those arms.
struct band_key {
    std::string_view head;  // up to and including the first '/', or the whole name when unlabeled
    std::string_view tail;  // what follows the label
    bool labeled;

    explicit band_key(std::string_view const name) : head{ name }, tail{}, labeled{ false } {
        auto const slash = name.find('/');
        if (slash == std::string_view::npos) { return; }
        auto label_end = slash + 1;
        while (label_end < name.size() && ((name[label_end] >= 'a' && name[label_end] <= 'z') ||
                                           (name[label_end] >= '0' && name[label_end] <= '9') || name[label_end] == '-')) {
            ++label_end;
        }
        if (label_end == slash + 1 || label_end == name.size() || name[label_end] < 'A' || name[label_end] > 'Z') { return; }
        head = name.substr(0, slash + 1);
        tail = name.substr(label_end);
        labeled = true;
    }

    bool operator==(band_key const &) const = default;

    // FNV-1a: stable across platforms and standard libraries, so a band's shuffled orders depend only on the seed
    // and the band, not on which other entries a filter selected.
    std::uint64_t hash() const {
        std::uint64_t h = 0xcbf29ce484222325ULL;
        auto const mix = [&h](char const c) { h = (h ^ static_cast<unsigned char>(c)) * 0x100000001b3ULL; };
        for (char const c : head) { mix(c); }
        mix(labeled ? '\1' : '\0');
        for (char const c : tail) { mix(c); }
        return h;
    }
};

struct planned_entry {
    Entry const *e;
    bool aa;                  // the A/A duplicate of e
    bool history;             // selected by --history: runs alone and as configured whatever the order
    std::size_t group;        // band number, in order of first appearance in registration order
    std::uint64_t band_hash;
    int64_t configured_reps;  // inner_reps x FRSR_BENCH_REPS_MULT
};

struct run_plan {
    std::vector<planned_entry> entries;
    // Execution units in execution order: the members of a unit are prepared together, run their rounds side by side
    // and are reported together; in registration and reversed order every unit holds a single entry.
    std::vector<std::vector<std::size_t>> units;
};

// selected: indices into g_benchmarks, in registration order; history[i] marks selected[i] as a --history entry, which
// forms a band of its own and gets no A/A duplicate, so that it reproduces the process state it exists to reproduce.
static run_plan make_plan(std::vector<std::size_t> const &selected, std::vector<bool> const &history, run_options const &opts) {
    std::size_t const k = selected.size();
    run_plan plan;
    plan.entries.reserve(opts.aa ? 2 * k : k);

    // Band identity: positions sorted by key hash; within one hash, every position joins the first earlier position
    // with an equal key. Group numbers follow the registration order of each band's first member.
    std::vector<std::uint64_t> hashes(k);
    for (std::size_t i = 0; i < k; ++i) { hashes[i] = band_key{ g_benchmarks[selected[i]].name }.hash(); }
    std::vector<std::size_t> by_hash(k);
    std::iota(by_hash.begin(), by_hash.end(), std::size_t{ 0 });
    std::stable_sort(by_hash.begin(), by_hash.end(), [&hashes](std::size_t const a, std::size_t const b) { return hashes[a] < hashes[b]; });
    std::vector<std::size_t> first_of_band(k);
    for (std::size_t run_begin = 0; run_begin < k;) {
        std::size_t run_end = run_begin + 1;
        while (run_end < k && hashes[by_hash[run_end]] == hashes[by_hash[run_begin]]) { ++run_end; }
        for (std::size_t j = run_begin; j < run_end; ++j) {
            std::size_t const pos = by_hash[j];
            first_of_band[pos] = pos;
            if (history[pos]) { continue; }
            band_key const key{ g_benchmarks[selected[pos]].name };
            for (std::size_t earlier = run_begin; earlier < j; ++earlier) {
                std::size_t const other = by_hash[earlier];
                if (!history[other] && first_of_band[other] == other && band_key{ g_benchmarks[selected[other]].name } == key) {
                    first_of_band[pos] = other;
                    break;
                }
            }
        }
        run_begin = run_end;
    }
    std::vector<std::size_t> group_of(k);
    std::size_t group_count = 0;
    for (std::size_t i = 0; i < k; ++i) {
        group_of[i] = first_of_band[i] == i ? group_count++ : group_of[first_of_band[i]];
    }

    for (std::size_t i = 0; i < k; ++i) {
        Entry const &e = g_benchmarks[selected[i]];
        plan.entries.push_back({ &e, false, history[i], group_of[i], hashes[i], e.inner_reps * reps_multiplier() });
    }
    // The duplicate of original i sits at index aa_of[i]; an original without one keeps no_duplicate.
    constexpr std::size_t no_duplicate = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> aa_of(k, no_duplicate);
    if (opts.aa) {
        for (std::size_t i = 0; i < k; ++i) {
            if (history[i]) { continue; }
            aa_of[i] = plan.entries.size();
            planned_entry dup = plan.entries[i];
            dup.aa = true;
            plan.entries.push_back(dup);
        }
    }

    if (side_by_side(opts.order)) {
        // One unit per band: the originals in registration order, then their duplicates.
        plan.units.resize(group_count);
        for (std::size_t i = 0; i < plan.entries.size(); ++i) { plan.units[plan.entries[i].group].push_back(i); }
        return plan;
    }

    std::vector<std::size_t> sequence(k);
    std::iota(sequence.begin(), sequence.end(), std::size_t{ 0 });
    if (opts.order == run_order::reversed) { std::reverse(sequence.begin(), sequence.end()); }
    // The duplicates of a band run right after the band's last entry in the sequence, i.e. in the positions its last
    // arms run in.
    std::vector<std::vector<std::size_t>> band_members(group_count);
    for (std::size_t const i : sequence) { band_members[group_of[i]].push_back(i); }
    for (std::size_t const i : sequence) {
        plan.units.push_back({ i });
        auto const &members = band_members[group_of[i]];
        if (opts.aa && members.back() == i) {
            for (std::size_t const m : members) {
                if (aa_of[m] != no_duplicate) { plan.units.push_back({ aa_of[m] }); }
            }
        }
    }
    return plan;
}

// A uniform draw from [0, bound): rejection keeps it unbiased, and mt19937_64's output sequence is fixed by the
// standard, so one seed names the same orders on every platform.
static std::uint32_t draw_below(std::mt19937_64 &rng, std::uint32_t const bound) {
    std::uint64_t const threshold = (std::uint64_t{ 0 } - bound) % bound;
    for (;;) {
        std::uint64_t const x = rng();
        if (x >= threshold) { return static_cast<std::uint32_t>(x % bound); }
    }
}

// Rounds a unit of n members runs. Registration and reversed order, and a --history entry, run one; interleaved order
// runs --rounds rounded up to a multiple of n, which is what lets rotation put every member in every position equally
// often; shuffled order runs --rounds. The count depends on nothing a run measures, so --print-plan shows the rounds a
// run will use.
static std::uint32_t unit_rounds(std::size_t const n, bool const history, run_options const &opts) {
    if (!side_by_side(opts.order) || history) { return 1; }
    if (opts.order == run_order::shuffled) { return opts.rounds; }
    auto const width = static_cast<std::uint32_t>(n);
    return (opts.rounds + width - 1) / width * width;
}

// Reps a member runs in a unit of the given rounds: at least one per round, so that a member configured with fewer reps
// than the unit has rounds still runs in every round.
static int64_t unit_reps(int64_t const reps, std::uint32_t const rounds) {
    return std::max<int64_t>(reps, rounds);
}

// Member orders for every round of a unit: orders[r * n + i] is the member that runs i-th in round r. The shuffled
// orders are drawn from --seed and the band alone, so the plan printed ahead of a run and the run itself see the same
// orders.
static void make_orders(std::vector<std::uint32_t> &orders, std::size_t const n, std::uint32_t const rounds, std::uint64_t const band_hash, run_options const &opts) {
    orders.resize(std::size_t{ rounds } * n);
    std::mt19937_64 rng{ opts.seed ^ band_hash };
    for (std::uint32_t r = 0; r < rounds; ++r) {
        auto const row = orders.begin() + std::size_t{ r } * n;
        for (std::size_t i = 0; i < n; ++i) {
            row[i] = static_cast<std::uint32_t>(opts.order == run_order::interleaved ? (r + i) % n : i);
        }
        if (opts.order == run_order::shuffled) {
            for (std::size_t i = n; i > 1; --i) {
                std::swap(row[i - 1], row[draw_below(rng, static_cast<std::uint32_t>(i))]);
            }
        }
    }
}

static int64_t slice_reps(int64_t const reps, std::uint32_t const rounds, std::uint32_t const round) {
    return reps / rounds + (round < reps % rounds ? 1 : 0);
}

static void print_plan(run_plan const &plan, run_options const &opts) {
    printf("# plan order=%s", order_name(opts.order));
    if (side_by_side(opts.order)) { printf(" requested_rounds=%u", opts.rounds); }
    if (opts.order == run_order::shuffled) { printf(" seed=%llu", static_cast<unsigned long long>(opts.seed)); }
    if (opts.min_time_ms > 0) { printf(" (reps shown before --min-time-ms raises them after the warm pass; the rounds stand)"); }
    printf("\n# group\tround\tposition\tentry\treps\n");
    std::vector<std::uint32_t> orders;
    for (auto const &unit : plan.units) {
        std::size_t const n = unit.size();
        planned_entry const &first = plan.entries[unit.front()];
        std::uint32_t const rounds = unit_rounds(n, first.history, opts);
        if (side_by_side(opts.order)) { printf("# group %zu arms=%zu rounds=%u\n", first.group, n, rounds); }
        make_orders(orders, n, rounds, first.band_hash, opts);
        for (std::uint32_t r = 0; r < rounds; ++r) {
            for (std::size_t i = 0; i < n; ++i) {
                planned_entry const &p = plan.entries[unit[orders[std::size_t{ r } * n + i]]];
                printf("%zu\t%u\t%zu\t%s%s\t%lld\n", p.group, r, i, p.e->name.c_str(), p.aa ? "#aa" : "",
                       static_cast<long long>(slice_reps(unit_reps(p.configured_reps, rounds), rounds, r)));
            }
        }
    }
}

// Sample buffers are reserved up to this many samples ahead of a run; an entry that runs more grows its buffer.
inline constexpr int64_t max_reserved_samples = int64_t{ 1 } << 20;

// An entry under measurement: its state between setup and teardown, and every timed run() so far.
struct live_entry {
    planned_entry const *p = nullptr;
    bool valid = false;
    int64_t reps = 0;
    void *state = nullptr;
    std::vector<int64_t> sample_ns;              // one per run() call, in execution order
    std::vector<std::uint32_t> round_position;   // the entry's position in each round's order
    int64_t total_checksum = 0;
    int64_t run_checksum = 0;
    bool checksum_mismatch = false;
    std::int64_t counted_instructions = 0;       // summed over the timed run() calls, the cost of reading the counters taken out
    std::int64_t counted_cycles = 0;
};

// FRSR_BENCH_PAD=n moves where the next entry's fixture lands among the blocks the allocator has handed out: n small
// blocks, in the size classes the containers' payloads come from (a bitset's 8 KB word block, with or without its header,
// and a few others), each kept for the life of the process, are taken before the setup runs. The same n gives both arms
// the same shift, so a cell that differs from the reference only by where its data sits changes with n and one that
// differs by what the code does does not. (The base of the heap itself moves from process to process.) With
// FRSR_BENCH_PAD_REPORT set the addresses the next blocks of two of those classes would get are printed.
static void pad_heap_for_placement() {
    char const *const text = std::getenv("FRSR_BENCH_PAD");
    if (text == nullptr) { return; }
    static constexpr std::size_t classes[] = { 16, 48, 112, 240, 496, 1008, 2032, 4080, 8192, 8256, 10240, 16384 };
    auto const count = std::strtoll(text, nullptr, 10);
    for (int64_t i = 0; i < count; ++i) {
        auto *const block = static_cast<volatile char *>(std::malloc(classes[static_cast<std::size_t>(i) % std::size(classes)]));
        if (block != nullptr) { block[0] = 0; }
    }
    if (std::getenv("FRSR_BENCH_PAD_REPORT") != nullptr) {
        for (std::size_t const size : { std::size_t{ 8192 }, std::size_t{ 8256 } }) {
            void *const probe = std::malloc(size);
            std::fprintf(stderr, "pad=%lld class %zu: next block at %p (mod 64 = %zu, mod 4096 = %zu)\n", static_cast<long long>(count), size, probe,
                         static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(probe) % 64), static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(probe) % 4096));
            std::free(probe);
        }
    }
}

// ------------------------------------------------------------------------
// Instructions and cycles of the timed run() calls alone (--counters).
//
// The totals of a whole process, or of two runs of different length, also hold everything a repetition does outside its timed
// call: for an entry without reusable state that is building a fresh fixture and releasing it, which can cost several times
// the timed call. Here the counters are read just before the first clock read and just after the second one, so exactly what
// the clock covers is counted and nothing the repetition does around it. The setup, the teardown and the warm passes are not.
//
//   Linux  : a perf event group (instructions, cycles) of the calling thread, user mode only, read with the processor's
//            counter instruction where the machine allows it and with a system call otherwise (a system call between
//            the repetitions of a call of some tens of nanoseconds changes its time). A machine that gives no access to the
//            counters (a virtual machine without them, a restrictive perf_event_paranoid) runs without them.
//   macOS  : the instruction and cycle totals of the process from proc_pid_rusage, which need no privileges. They are the
//            process's, so a second thread of the entry would be counted too. Every read is a system call, which changes the
//            time of a call of a few hundred nanoseconds when it falls between two repetitions, so an entry with reusable
//            state is bracketed once per slice of repetitions and what the loop around the calls executes is taken out.
//   others : not available.
//
// Reading the counters executes code of its own between the bracket and the timed call. A bracket around an empty call
// is measured first and its median is taken out of every repetition. Only the calling
// thread is counted on Linux, so an entry that does its work on other threads reports about nothing.
// ------------------------------------------------------------------------
namespace region_counter {

struct reading {
    std::uint64_t instructions = 0;
    std::uint64_t cycles = 0;
};

static bool g_on = false;
static reading g_bracket_cost;   // what one bracket around an empty call reads
// Where every read is a system call (macOS) and a read between two repetitions of a call of a few hundred nanoseconds
// changes their time, an entry with reusable state is bracketed once per slice of repetitions instead. What the loop around
// the calls executes (the clock reads, the sample, the checksum test) is then in the count, and is taken out by what
// the same loop executes around an empty call: g_rep_cost for each repetition, g_slice_cost for the two reads.
static bool g_slice_mode = false;
static reading g_rep_cost;
static reading g_slice_cost;

#if defined(__linux__)
static int g_leader = -1;
static perf_event_mmap_page const * g_page[2]{};   // the events' pages; null when the counters cannot be read from user mode
static bool g_user_mode = false;

// One counter read without a system call, as perf_event_open(2) describes: the page's offset plus the hardware counter, read again if the
// kernel changed the page meanwhile. False when the event is not on a hardware counter at the moment.
static bool read_in_user_mode(perf_event_mmap_page const * const page, std::uint64_t &value) {
#if defined(__x86_64__)
    std::uint32_t seq;
    do {
        seq = __atomic_load_n(&page->lock, __ATOMIC_ACQUIRE);
        auto const index = __atomic_load_n(&page->index, __ATOMIC_RELAXED);
        auto const offset = __atomic_load_n(&page->offset, __ATOMIC_RELAXED);
        auto const width = __atomic_load_n(&page->pmc_width, __ATOMIC_RELAXED);
        if (!page->cap_user_rdpmc || index == 0 || width == 0 || width > 64) { return false; }
        std::uint32_t low, high;
        asm volatile("rdpmc" : "=a"(low), "=d"(high) : "c"(index - 1) : "memory");
        auto const counter = static_cast<std::int64_t>(((std::uint64_t{ high } << 32) | low) << (64 - width)) >> (64 - width);
        value = static_cast<std::uint64_t>(offset + counter);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
    } while (__atomic_load_n(&page->lock, __ATOMIC_RELAXED) != seq);
    return true;
#else
    (void)page; (void)value;
    return false;
#endif
}

static bool open_counters(std::string &why) {
    perf_event_attr attr{};
    attr.type = PERF_TYPE_HARDWARE;
    attr.size = sizeof(attr);
    attr.config = PERF_COUNT_HW_INSTRUCTIONS;
    attr.pinned = 1;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    attr.read_format = PERF_FORMAT_GROUP;
    int const leader = static_cast<int>(syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0));
    if (leader < 0) {
        why = std::string{ "perf_event_open: " } + std::strerror(errno);
        return false;
    }
    attr.config = PERF_COUNT_HW_CPU_CYCLES;
    attr.pinned = 0;
    int const member = static_cast<int>(syscall(SYS_perf_event_open, &attr, 0, -1, leader, 0));
    if (member < 0) {
        why = std::string{ "perf_event_open (cycles): " } + std::strerror(errno);
        ::close(leader);
        return false;
    }
    g_leader = leader;
    // A read of the group is a system call, and the code it runs, the cache lines and the predictor state it displaces change the time of a call
    // that is short enough to be hurt by them (some tens of nanoseconds). Where the hardware counters can be read from user mode that is what is done.
    long const page_size = ::sysconf(_SC_PAGESIZE);
    int const fds[2] = { leader, member };
    for (int i = 0; i < 2; ++i) {
        void * const page = ::mmap(nullptr, static_cast<std::size_t>(page_size), PROT_READ, MAP_SHARED, fds[i], 0);
        g_page[i] = page == MAP_FAILED ? nullptr : static_cast<perf_event_mmap_page const *>(page);
    }
    std::uint64_t probe;
    g_user_mode = g_page[0] != nullptr && g_page[1] != nullptr && read_in_user_mode(g_page[0], probe) && read_in_user_mode(g_page[1], probe);
    return true;
}

static reading read_counters() {
    if (g_user_mode) {
        reading r;
        if (read_in_user_mode(g_page[0], r.instructions) && read_in_user_mode(g_page[1], r.cycles)) { return r; }
    }
    struct { std::uint64_t count; std::uint64_t values[2]; } group{};
    if (::read(g_leader, &group, sizeof(group)) != static_cast<ssize_t>(sizeof(group))) { return {}; }
    return { group.values[0], group.values[1] };
}
#elif defined(__APPLE__)
static bool open_counters(std::string &why) {
    rusage_info_v4 usage{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t *>(&usage)) != 0 || usage.ri_instructions == 0) {
        why = "proc_pid_rusage reports no instruction count";
        return false;
    }
    return true;
}

static reading read_counters() {
    rusage_info_v4 usage{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t *>(&usage)) != 0) { return {}; }
    return { usage.ri_instructions, usage.ri_cycles };
}
#else
static bool open_counters(std::string &why) {
    why = "not available on this platform";
    return false;
}

static reading read_counters() { return {}; }
#endif

// How the counters are read, for the note printed at the start.
static char const * how() {
#if defined(__linux__)
    return g_user_mode ? "read from user mode" : "read with a system call";
#else
    return "read with a system call; an entry with reusable state once per slice of repetitions";
#endif
}

// The reading at one end of a bracket; nothing but a test of a flag when the counters are off.
static reading now() { return g_on ? read_counters() : reading{}; }

// Opens the counters and measures the bracket around an empty call. Returns false, with the reason, when they are not available.
static bool start(std::string &why) {
    if (!open_counters(why)) { return false; }
    g_on = true;
#if defined(__APPLE__)
    g_slice_mode = true;
#endif
    constexpr int brackets = 4001;
    std::function<std::int64_t(void *)> const empty{ [](void *) -> std::int64_t { return 0; } };
    std::vector<std::uint64_t> instructions, cycles;
    volatile std::int64_t sink = 0;
    for (int i = 0; i < brackets; ++i) {
        auto const before = read_counters();
        auto const start_time = Clock::now();
        sink = sink + empty(nullptr);
        auto const end_time = Clock::now();
        auto const after = read_counters();
        sink = sink + (end_time - start_time).count();
        instructions.push_back(after.instructions - before.instructions);
        cycles.push_back(after.cycles - before.cycles);
    }
    auto const median = [](std::vector<std::uint64_t> &v) {
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
        return v[v.size() / 2];
    };
    g_bracket_cost = { median(instructions), median(cycles) };
    why.clear();
    return true;
}

} // namespace region_counter

static void prepare(live_entry &l, std::uint32_t const rounds, run_options const &opts) {
    Entry const &e = *l.p->e;
    pad_heap_for_placement();
    l.reps = l.p->configured_reps;
    l.state = nullptr;
    l.sample_ns.clear();
    l.round_position.clear();
    l.total_checksum = 0;
    l.run_checksum = 0;
    l.checksum_mismatch = false;
    l.counted_instructions = 0;
    l.counted_cycles = 0;

    if (e.reusable_state) {
        l.state = e.setup();
    }

    // One untimed pass first: the first execution of a band pays the process's
    // one-time costs (page faults on freshly allocated payloads, cold code), which
    // at 20 timed repetitions showed up as 50-100x outliers on whichever band a
    // filter happened to run first. Its duration sizes --min-time-ms. For an entry
    // without reusable state the pass is timed with the setup and teardown every
    // rep pays around its run().
    auto const warm_pass = [&e, &l]() -> int64_t {
        auto const start = Clock::now();
        if (e.reusable_state) {
            (void)e.run(l.state);
        } else {
            void *warm = e.setup();
            (void)e.run(warm);
            if (e.teardown) { e.teardown(warm); }
        }
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    };
    int64_t warm_ns = warm_pass();

    // --min-time-ms extrapolates from the warm passes, so the timed work lands near the budget rather than on it. One
    // pass can end within a tick or two of the clock, so more passes follow until they add up to a measurable span. The
    // passes of an entry without reusable state include its setup and teardown, so for that entry the budget covers
    // the whole setup, run and teardown cycle: its wall time stays near the budget however costly the setup, and its
    // timed work alone is not held to the budget.
    if (opts.min_time_ms > 0) {
        constexpr int64_t measurable_ns = 1'000'000;
        constexpr int64_t max_warm_passes = int64_t{ 1 } << 20;
        constexpr int64_t max_reps = 10'000'000;
        int64_t warm_passes = 1;
        while (warm_ns < measurable_ns && warm_passes < max_warm_passes) {
            warm_ns += warm_pass();
            ++warm_passes;
        }
        double const pass_ns = std::max(static_cast<double>(warm_ns) / static_cast<double>(warm_passes), 1.0);
        double const needed = std::ceil(opts.min_time_ms * 1e6 / pass_ns);
        l.reps = std::max(l.reps, needed >= max_reps ? max_reps : static_cast<int64_t>(needed));
    }
    l.reps = unit_reps(l.reps, rounds);
    l.sample_ns.reserve(static_cast<std::size_t>(std::min(l.reps, max_reserved_samples)));
}

static void run_slice(live_entry &l, int64_t const count) {
    Entry const &e = *l.p->e;
    bool const per_slice = region_counter::g_slice_mode && e.reusable_state;
    auto const slice_before = per_slice ? region_counter::read_counters() : region_counter::reading{};
    for (int64_t rep = 0; rep < count; ++rep) {
        if (!e.reusable_state) {
            l.state = e.setup();
        }

        auto const counters_before = per_slice ? region_counter::reading{} : region_counter::now();
        auto start = Clock::now();
        int64_t checksum = e.run(l.state);
        auto end = Clock::now();
        auto const counters_after = per_slice ? region_counter::reading{} : region_counter::now();
        if (region_counter::g_on && !per_slice) {
            l.counted_instructions += static_cast<std::int64_t>(counters_after.instructions - counters_before.instructions - region_counter::g_bracket_cost.instructions);
            l.counted_cycles += static_cast<std::int64_t>(counters_after.cycles - counters_before.cycles - region_counter::g_bracket_cost.cycles);
        }

        if (l.sample_ns.empty()) {
            l.run_checksum = checksum;
        } else if (checksum != l.run_checksum) {
            l.checksum_mismatch = true;
        }
        l.total_checksum += checksum;
        l.sample_ns.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());

        if (!e.reusable_state && e.teardown) {
            e.teardown(l.state);
            l.state = nullptr;
        }
    }
    if (per_slice) {
        auto const slice_after = region_counter::read_counters();
        auto const reps = static_cast<std::uint64_t>(count);
        l.counted_instructions += static_cast<std::int64_t>(slice_after.instructions - slice_before.instructions - reps * region_counter::g_rep_cost.instructions - region_counter::g_slice_cost.instructions);
        l.counted_cycles += static_cast<std::int64_t>(slice_after.cycles - slice_before.cycles - reps * region_counter::g_rep_cost.cycles - region_counter::g_slice_cost.cycles);
    }
}

// Measures what run_slice executes around an empty call, for the entries it brackets once per slice: the same loop at two lengths gives
// the cost of one repetition and, with it, the cost of the two reads.
static void calibrate_slice_cost() {
    if (!region_counter::g_slice_mode) { return; }
    Entry empty;
    empty.run = [](void *) -> int64_t { return 0; };
    empty.reusable_state = true;
    planned_entry const planned{ &empty, false, false, 0, 0, 0 };
    live_entry l;
    l.p = &planned;
    constexpr int64_t short_slice = 1000, long_slice = 5000;
    l.sample_ns.reserve(static_cast<std::size_t>(long_slice));
    auto const raw = [&](int64_t const count) {
        l.sample_ns.clear();
        l.counted_instructions = 0;
        l.counted_cycles = 0;
        run_slice(l, count);
        return region_counter::reading{ static_cast<std::uint64_t>(l.counted_instructions), static_cast<std::uint64_t>(l.counted_cycles) };
    };
    std::vector<std::uint64_t> ri, rc, ai, ac;
    for (int i = 0; i < 9; ++i) {
        auto const shorter = raw(short_slice);
        auto const longer = raw(long_slice);
        ri.push_back((longer.instructions - shorter.instructions) / static_cast<std::uint64_t>(long_slice - short_slice));
        rc.push_back((longer.cycles - shorter.cycles) / static_cast<std::uint64_t>(long_slice - short_slice));
        ai.push_back(shorter.instructions);
        ac.push_back(shorter.cycles);
    }
    auto const median = [](std::vector<std::uint64_t> &v) {
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
        return v[v.size() / 2];
    };
    region_counter::g_rep_cost = { median(ri), median(rc) };
    region_counter::g_slice_cost = { median(ai) - short_slice * region_counter::g_rep_cost.instructions, median(ac) - short_slice * region_counter::g_rep_cost.cycles };
}

static void finish(live_entry &l) {
    Entry const &e = *l.p->e;
    if (e.reusable_state && e.teardown) {
        e.teardown(l.state);
    }
    l.state = nullptr;
}

// Linear interpolation between the closest ranks of an ascending sample.
static double quantile(std::vector<int64_t> const &sorted, double const q) {
    double const rank = q * static_cast<double>(sorted.size() - 1);
    auto const lo = static_cast<std::size_t>(rank);
    if (lo + 1 >= sorted.size()) { return static_cast<double>(sorted.back()); }
    return static_cast<double>(sorted[lo]) + (rank - static_cast<double>(lo)) * static_cast<double>(sorted[lo + 1] - sorted[lo]);
}

static void report(live_entry &l, std::uint32_t const rounds, std::vector<int64_t> &scratch, run_options const &opts) {
    Entry const &e = *l.p->e;
    char const *const suffix = l.p->aa ? "#aa" : "";

    if (opts.dump != nullptr) {
        std::size_t sample = 0;
        for (std::uint32_t r = 0; r < rounds; ++r) {
            for (int64_t s = slice_reps(l.reps, rounds, r); s > 0; --s, ++sample) {
                fprintf(opts.dump, "%s%s\t%s\t%u\t%u\t%zu\t%lld\t%lld\n", e.name.c_str(), suffix, order_name(opts.order), r,
                        l.round_position[r], sample, static_cast<long long>(l.sample_ns[sample]), static_cast<long long>(e.ops_per_run));
            }
        }
    }

    int64_t const total_time_ns = std::accumulate(l.sample_ns.begin(), l.sample_ns.end(), int64_t{ 0 });
    int64_t const inner_reps = l.reps;
    double time_per_op_us = static_cast<double>(total_time_ns) / (inner_reps * e.ops_per_run * 1000.0);
    double const mean_us = time_per_op_us;
    double const ns_to_us_per_op = 1.0 / (e.ops_per_run * 1000.0);

    // Order statistics over the samples; the median absolute deviation is taken over doubled deviations so that a
    // median halfway between two samples stays an integer.
    std::vector<int64_t> &sorted = l.sample_ns;
    std::sort(sorted.begin(), sorted.end());
    double const median_ns = quantile(sorted, 0.5);
    scratch.clear();
    for (int64_t const ns : sorted) {
        scratch.push_back(static_cast<int64_t>(std::llround(std::abs(2.0 * static_cast<double>(ns) - 2.0 * median_ns))));
    }
    std::sort(scratch.begin(), scratch.end());
    double const mad_ns = quantile(scratch, 0.5) / 2;

    if (opts.print_median) { time_per_op_us = median_ns * ns_to_us_per_op; }
    char run_checksum[32];
    if (l.checksum_mismatch) {
        snprintf(run_checksum, sizeof(run_checksum), "MISMATCH");
    } else {
        snprintf(run_checksum, sizeof(run_checksum), "%lld", static_cast<long long>(l.run_checksum));
    }

    // Report results
    // The same 6 decimals mean_us and median_us carry: this is the column the
    // analysis tools read, and at %.4f a sub-microsecond call gives them a ratio
    // over one significant digit - or over a zero, once it rounds to 0.0000.
    printf("%s%s\t%.6f us/op\tchecksum=%ld\tmean_us=%.6f\tmedian_us=%.6f\tp10_us=%.6f\tp90_us=%.6f\tmad_us=%.6f\tsamples=%zu\ttimed_ms=%.3f\trun_checksum=%s\trounds=%u",
           e.name.c_str(), suffix, time_per_op_us, (long)l.total_checksum, mean_us, median_ns * ns_to_us_per_op,
           quantile(sorted, 0.1) * ns_to_us_per_op, quantile(sorted, 0.9) * ns_to_us_per_op, mad_ns * ns_to_us_per_op,
           sorted.size(), static_cast<double>(total_time_ns) / 1e6, run_checksum, rounds);
    // With --counters, per operation like the times: the mean over every timed call.
    if (region_counter::g_on) {
        double const ops = static_cast<double>(inner_reps) * static_cast<double>(e.ops_per_run);
        printf("\tins_per_op=%.3f\tcyc_per_op=%.3f", static_cast<double>(l.counted_instructions) / ops, static_cast<double>(l.counted_cycles) / ops);
    }
    printf("\n");
}

// Runs the plan and returns the number of entries run. The per-member buffers are reserved before the first unit,
// sized for the widest unit, the most rounds and the largest rep count the plan configures (up to
// max_reserved_samples), so nothing is allocated between one entry's timed runs and the next entry's setup unless
// --min-time-ms raises a rep count past them; a buffer grown that way is released once its unit has reported.
static std::size_t execute(run_plan const &plan, run_options const &opts) {
    std::size_t widest = 0;
    std::uint32_t most_rounds = 1;
    int64_t most_reps = 1;
    for (auto const &unit : plan.units) {
        widest = std::max(widest, unit.size());
        most_rounds = std::max(most_rounds, unit_rounds(unit.size(), plan.entries[unit.front()].history, opts));
    }
    for (auto const &p : plan.entries) { most_reps = std::max(most_reps, p.configured_reps); }
    auto const reserved = static_cast<std::size_t>(std::min(unit_reps(most_reps, most_rounds), max_reserved_samples));
    auto const reserve_samples = [reserved](std::vector<int64_t> &samples) {
        if (samples.capacity() > reserved) { std::vector<int64_t>{}.swap(samples); }
        samples.reserve(reserved);
    };
    std::vector<live_entry> live(widest);
    for (auto &l : live) {
        reserve_samples(l.sample_ns);
        l.round_position.reserve(most_rounds);
    }
    std::vector<int64_t> scratch;
    reserve_samples(scratch);
    std::vector<std::uint32_t> orders;
    orders.reserve(widest * most_rounds);

    std::size_t run_count = 0;
    for (auto const &unit : plan.units) {
        std::size_t const n = unit.size();
        std::uint32_t const rounds = unit_rounds(n, plan.entries[unit.front()].history, opts);
        make_orders(orders, n, rounds, plan.entries[unit.front()].band_hash, opts);

        for (std::size_t i = 0; i < n; ++i) {
            live_entry &l = live[i];
            l.p = &plan.entries[unit[i]];
            l.valid = l.p->e->setup != nullptr && l.p->e->run != nullptr;
            if (!l.valid) {
                fprintf(stderr, "ERROR: Benchmark %s missing setup or run\n", l.p->e->name.c_str());
                continue;
            }
            prepare(l, rounds, opts);
        }

        for (std::uint32_t r = 0; r < rounds; ++r) {
            for (std::size_t i = 0; i < n; ++i) {
                live_entry &l = live[orders[std::size_t{ r } * n + i]];
                if (!l.valid) { continue; }
                l.round_position.push_back(static_cast<std::uint32_t>(i));
                run_slice(l, slice_reps(l.reps, rounds, r));
            }
        }

        for (std::size_t i = 0; i < n; ++i) {
            if (live[i].valid) { finish(live[i]); }
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (live[i].valid) { report(live[i], rounds, scratch, opts); }
            ++run_count;
            reserve_samples(live[i].sample_ns);
        }
        reserve_samples(scratch);
    }
    return run_count;
}

// ---------------------------------------------------------------------------
// chunk_probe: isolate the cost/benefit of an IMPLICIT hot-chunk cache inside
// contains(), versus CRoaring's shape (pure read + opt-in bulk context).
//
// Every case here drives a PRECOMPUTED key stream held in a vector, so the
// timed region contains only the lookup — unlike the older *ContainsRandom
// family, which times rand_u64() alongside contains() and so dilutes the very
// difference we are trying to resolve.
//
// The three streams map onto measured reality:
//   Scatter   - chunk key jumps every probe. A downstream engine's dominant
//               pattern: its row streams are ordered by PK coords, so the
//               high-16 chunk key is NOT monotonic (most audited contains()
//               call sites, per an internal audit).
//   Ascending - monotonically increasing keys: the pattern an implicit hot
//               cache is built for. This is the REGRESSION GUARD for removing it.
//   Bulk      - the same ascending stream through the opt-in caller-owned
//               context, i.e. how CRoaring exposes this amortization.
// ---------------------------------------------------------------------------
namespace chunk_probe {

inline constexpr std::uint32_t kChunkSpan{ 65536 };   // keys per chunk for uint32
inline constexpr std::size_t   kKeysPerChunk{ 512 };  // set density inside a chunk
inline constexpr std::size_t   kProbesPerRun{ 1024 }; // batch per timed run()

// Values are strided inside each chunk so that roughly half the probes hit.
static std::vector<std::uint32_t> make_values( std::size_t const chunks ) {
    std::vector<std::uint32_t> values;
    values.reserve( chunks * kKeysPerChunk );
    for ( std::size_t c = 0; c < chunks; ++c ) {
        auto const base{ static_cast<std::uint32_t>( c ) * kChunkSpan };
        for ( std::size_t k = 0; k < kKeysPerChunk; ++k ) {
            values.push_back( base + static_cast<std::uint32_t>( k * 64 ) );
        }
    }
    return values;
}

// Probe stream with a chunk key that jumps on every probe.
static std::vector<std::uint32_t> make_scatter_probes( std::size_t const chunks, std::size_t const n ) {
    std::mt19937_64 rng{ 0x5eed5eedULL + chunks };
    std::vector<std::uint32_t> probes;
    probes.reserve( n );
    for ( std::size_t i = 0; i < n; ++i ) {
        auto const c{ static_cast<std::uint32_t>( rand_u64( rng ) % chunks ) };
        auto const low{ static_cast<std::uint32_t>( rand_u64( rng ) % kChunkSpan ) };
        probes.push_back( c * kChunkSpan + low );
    }
    return probes;
}

// Probe stream that sweeps the whole domain in increasing order, wrapping.
static std::vector<std::uint32_t> make_ascending_probes( std::size_t const chunks, std::size_t const n ) {
    std::vector<std::uint32_t> probes;
    probes.reserve( n );
    auto const domain{ static_cast<std::uint64_t>( chunks ) * kChunkSpan };
    auto const stride{ domain / n == 0 ? 1U : static_cast<std::uint32_t>( domain / n ) };
    std::uint64_t v{ 0 };
    for ( std::size_t i = 0; i < n; ++i ) {
        probes.push_back( static_cast<std::uint32_t>( v % domain ) );
        v += stride;
    }
    return probes;
}

template <class Arm>
struct FrsrState {
    using TestBitmap32 = typename Arm::bitmap;
    TestBitmap32 r;
    std::vector<std::uint32_t> probes;
    std::size_t pos{ 0 };
};

struct R64State {
    roaring_bitmap_t * r;
    std::vector<std::uint32_t> probes;
    std::size_t pos{ 0 };
    ~R64State() { roaring_bitmap_free( r ); }
};

template <class Arm>
struct SharedState {
    using TestBitmap32 = typename Arm::bitmap;
    TestBitmap32 r;                       // probed by every thread at once
    std::vector<TestBitmap32> copies;     // one per thread (the control arm)
    std::vector<std::uint32_t> probes;
    std::size_t threads{ 1 };
};

template <class Arm>
static FrsrState<Arm> * make_frsr_state( std::size_t chunks, bool ascending ) {
    auto * s{ new FrsrState<Arm>{} };
    for ( auto const v : make_values( chunks ) ) { (void)s->r.add( v ); }
    s->probes = ascending ? make_ascending_probes( chunks, 1U << 16 )
                          : make_scatter_probes  ( chunks, 1U << 16 );
    return s;
}

static R64State * make_r64_state( std::size_t chunks, bool ascending ) {
    auto * s{ new R64State{ roaring_bitmap_create(), {}, 0 } };
    for ( auto const v : make_values( chunks ) ) { roaring_bitmap_add( s->r, v ); }
    s->probes = ascending ? make_ascending_probes( chunks, 1U << 16 )
                          : make_scatter_probes  ( chunks, 1U << 16 );
    return s;
}

template <class Arm>
struct registrar {
    using TestBitmap32 = typename Arm::bitmap;
    static void run() {        // 64 and 256 chunks sit under the 512-chunk adaptive-index threshold (a
        // downstream workload's bitmaps typically stay well under it too). 1024
        // crosses it, which is what arms the lazily-built chunk hash map on the
        // read path.
        for ( std::size_t const chunks : { std::size_t{ 64 }, std::size_t{ 256 }, std::size_t{ 1024 } } ) {
            char tag[ 32 ];
            snprintf( tag, sizeof( tag ), "chunks=%zu", chunks );

            struct Variant {
                char const * name;
                bool ascending;
                char const * what;
            };
            for ( auto const & variant : {
                Variant{ "Scatter",   false, "chunk key jumps every probe (a downstream engine's dominant access pattern)" },
                Variant{ "Ascending", true,  "monotonically increasing probes (favours an implicit hot-chunk cache)" },
            } ) {
                {
                    Entry e;
                    e.name = std::string( "chunk_probe/" ) + Arm::label() + variant.name + "/" + tag;
                    e.description = std::string( "frsr bitmap<uint32_t>::contains() over a precomputed key stream: " ) + variant.what;
                    e.setup = [chunks, asc = variant.ascending]() -> void * { return make_frsr_state<Arm>( chunks, asc ); };
                    e.run = []( void * sv ) -> int64_t {
                        auto * s{ static_cast<FrsrState<Arm> *>( sv ) };
                        int64_t hits{ 0 };
                        for ( std::size_t i = 0; i < kProbesPerRun; ++i ) {
                            auto const v{ s->probes[ s->pos ] };
                            s->pos = ( s->pos + 1 ) & ( s->probes.size() - 1 );
                            hits += s->r.contains( v ) ? 1 : 0;
                        }
                        return hits;
                    };
                    e.teardown = []( void * sv ) { delete static_cast<FrsrState<Arm> *>( sv ); };
                    e.ops_per_run = kProbesPerRun;
                    e.inner_reps = 200;
                    e.reusable_state = true;
                    g_benchmarks.push_back( std::move( e ) );
                }
                if constexpr ( std::is_same_v<Arm, arms::FrsrDefault> ) {  // the reference arm registers once
                    {
                        Entry e;
                        e.name = std::string( "chunk_probe/r64" ) + variant.name + "/" + tag;
                        e.description = std::string( "CRoaring roaring_bitmap_contains() reference for the same stream: " ) + variant.what;
                        e.setup = [chunks, asc = variant.ascending]() -> void * { return make_r64_state( chunks, asc ); };
                        e.run = []( void * sv ) -> int64_t {
                            auto * s{ static_cast<R64State *>( sv ) };
                            int64_t hits{ 0 };
                            for ( std::size_t i = 0; i < kProbesPerRun; ++i ) {
                                auto const v{ s->probes[ s->pos ] };
                                s->pos = ( s->pos + 1 ) & ( s->probes.size() - 1 );
                                hits += roaring_bitmap_contains( s->r, v ) ? 1 : 0;
                            }
                            return hits;
                        };
                        e.teardown = []( void * sv ) { delete static_cast<R64State *>( sv ); };
                        e.ops_per_run = kProbesPerRun;
                        e.inner_reps = 200;
                        e.reusable_state = true;
                        g_benchmarks.push_back( std::move( e ) );
                    }
                }
            }

            // Opt-in amortization: the caller owns the cursor. This is the arm that
            // must recover the ascending-stream win once contains() goes pure.
            {
                Entry e;
                e.name = std::string( "chunk_probe/" ) + Arm::label() + "BulkAscending/" + tag;
                e.description = "frsr contains_bulk() with a caller-owned bulk_context over an ascending stream.";
                e.setup = [chunks]() -> void * { return make_frsr_state<Arm>( chunks, true ); };
                e.run = []( void * sv ) -> int64_t {
                    auto * s{ static_cast<FrsrState<Arm> *>( sv ) };
                    typename TestBitmap32::bulk_context ctx{};
                    int64_t hits{ 0 };
                    for ( std::size_t i = 0; i < kProbesPerRun; ++i ) {
                        auto const v{ s->probes[ s->pos ] };
                        s->pos = ( s->pos + 1 ) & ( s->probes.size() - 1 );
                        hits += s->r.contains_bulk( ctx, v ) ? 1 : 0;
                    }
                    return hits;
                };
                e.teardown = []( void * sv ) { delete static_cast<FrsrState<Arm> *>( sv ); };
                e.ops_per_run = kProbesPerRun;
                e.inner_reps = 200;
                e.reusable_state = true;
                g_benchmarks.push_back( std::move( e ) );
            }
            if constexpr ( std::is_same_v<Arm, arms::FrsrDefault> ) {  // the reference arm registers once
                {
                    Entry e;
                    e.name = std::string( "chunk_probe/r64BulkAscending/" ) + tag;
                    e.description = "CRoaring roaring_bitmap_contains_bulk() reference over an ascending stream.";
                    e.setup = [chunks]() -> void * { return make_r64_state( chunks, true ); };
                    e.run = []( void * sv ) -> int64_t {
                        auto * s{ static_cast<R64State *>( sv ) };
                        roaring_bulk_context_t ctx{};
                        int64_t hits{ 0 };
                        for ( std::size_t i = 0; i < kProbesPerRun; ++i ) {
                            auto const v{ s->probes[ s->pos ] };
                            s->pos = ( s->pos + 1 ) & ( s->probes.size() - 1 );
                            hits += roaring_bitmap_contains_bulk( s->r, &ctx, v ) ? 1 : 0;
                        }
                        return hits;
                    };
                    e.teardown = []( void * sv ) { delete static_cast<R64State *>( sv ); };
                    e.ops_per_run = kProbesPerRun;
                    e.inner_reps = 200;
                    e.reusable_state = true;
                    g_benchmarks.push_back( std::move( e ) );
                }
            }
        }

        // Concurrent readers of ONE bitmap. CRoaring's README guarantees this is
        // safe on an unmodified bitmap; an implicit cache written by contains()
        // breaks that guarantee and turns shared reads into cacheline write-sharing.
        // SharedConst vs PerThreadCopy isolates exactly that: identical work, the
        // only difference is whether the readers share one object.
        for ( std::size_t const threads : { std::size_t{ 2 }, std::size_t{ 4 }, std::size_t{ 8 } } ) {
            char tag[ 32 ];
            snprintf( tag, sizeof( tag ), "threads=%zu", threads );
            constexpr std::size_t kChunks{ 256 };
            constexpr std::size_t kProbesPerThread{ 1U << 14 };

            auto make_shared_state = [threads]() -> void * {
                auto * s{ new SharedState<Arm>{} };
                s->threads = threads;
                for ( auto const v : make_values( kChunks ) ) { (void)s->r.add( v ); }
                s->probes = make_scatter_probes( kChunks, 1U << 16 );
                s->copies.assign( threads, s->r ); // copies start with cold caches
                return s;
            };

            {
                Entry e;
                e.name = std::string( "chunk_probe/" ) + Arm::label() + "SharedConst/" + tag;
                e.description =
                    "N threads calling contains() concurrently on ONE shared const bitmap. "
                    "Pure read in the parity shape; write-sharing on the bitmap header if "
                    "contains() maintains an implicit hot-chunk cache.";
                e.setup = make_shared_state;
                e.run = []( void * sv ) -> int64_t {
                    auto * s{ static_cast<SharedState<Arm> *>( sv ) };
                    TestBitmap32 const & shared{ s->r };
                    std::vector<std::thread> pool;
                    std::vector<int64_t> hits( s->threads, 0 );
                    pool.reserve( s->threads );
                    for ( std::size_t t = 0; t < s->threads; ++t ) {
                        pool.emplace_back( [&shared, s, t, &hits]() {
                            std::size_t pos{ ( t * 7919 ) & ( s->probes.size() - 1 ) };
                            int64_t local{ 0 };
                            for ( std::size_t i = 0; i < kProbesPerThread; ++i ) {
                                local += shared.contains( s->probes[ pos ] ) ? 1 : 0;
                                pos = ( pos + 1 ) & ( s->probes.size() - 1 );
                            }
                            hits[ t ] = local;
                        } );
                    }
                    for ( auto & th : pool ) { th.join(); }
                    return std::accumulate( hits.begin(), hits.end(), int64_t{ 0 } );
                };
                e.teardown = []( void * sv ) { delete static_cast<SharedState<Arm> *>( sv ); };
                e.ops_per_run = static_cast<int64_t>( threads * kProbesPerThread );
                e.inner_reps = 20;
                e.reusable_state = true;
                g_benchmarks.push_back( std::move( e ) );
            }
            {
                Entry e;
                e.name = std::string( "chunk_probe/" ) + Arm::label() + "PerThreadCopy/" + tag;
                e.description =
                    "Control for frsrSharedConst: identical work, but each thread probes its "
                    "own copy, so no header is shared. The SharedConst/PerThreadCopy ratio is "
                    "the write-sharing penalty.";
                e.setup = make_shared_state;
                e.run = []( void * sv ) -> int64_t {
                    auto * s{ static_cast<SharedState<Arm> *>( sv ) };
                    std::vector<std::thread> pool;
                    std::vector<int64_t> hits( s->threads, 0 );
                    pool.reserve( s->threads );
                    for ( std::size_t t = 0; t < s->threads; ++t ) {
                        pool.emplace_back( [s, t, &hits]() {
                            auto const & own{ s->copies[ t ] };
                            std::size_t pos{ ( t * 7919 ) & ( s->probes.size() - 1 ) };
                            int64_t local{ 0 };
                            for ( std::size_t i = 0; i < kProbesPerThread; ++i ) {
                                local += own.contains( s->probes[ pos ] ) ? 1 : 0;
                                pos = ( pos + 1 ) & ( s->probes.size() - 1 );
                            }
                            hits[ t ] = local;
                        } );
                    }
                    for ( auto & th : pool ) { th.join(); }
                    return std::accumulate( hits.begin(), hits.end(), int64_t{ 0 } );
                };
                e.teardown = []( void * sv ) { delete static_cast<SharedState<Arm> *>( sv ); };
                e.ops_per_run = static_cast<int64_t>( threads * kProbesPerThread );
                e.inner_reps = 20;
                e.reusable_state = true;
                g_benchmarks.push_back( std::move( e ) );
            }
        }

    }
};

static void register_benchmarks() {
    arms::for_each_frsr<registrar>();
}


} // namespace chunk_probe

#if FRSR_ROARING_HAS_CROARING

// ========================================================================
// Container-kernel bands and random-order contains() probes.
//
// Kernel bands: one body per operation, run through every frsr policy combination
// and both CRoaring arms. Both sides get run-optimized operands (frsr through
// optimize_keep_bitsets(), the CRoaring run_optimize() analog), and every
// operation is reduced to a cardinality checksum so no result is dead code.
//
// Operations that mutate their left operand start each timed iteration from a copy
// of it, on both sides, so the copy is part of the measured work for both; the
// copy_only operation is the control that prices it (copy-on-write arms copy
// shallowly, the others deeply).
//
// Random contains: the existing contains bands walk their keys in ascending order,
// which an implicit last-chunk cache can win. These probe a precomputed random
// permutation, so a cache of the previous chunk cannot help, at a chosen hit rate.
// ========================================================================
namespace kernel_bands {

using values32 = std::vector<std::uint32_t>;
using values64 = std::vector<std::uint64_t>;
using shared_values32 = std::shared_ptr<values32 const>;

// `n` distinct sorted values of one 2^16 chunk.
static std::vector<std::uint16_t> random_lows( std::mt19937_64 & rng, std::size_t const n ) {
    std::vector<bool> taken( 65536 );
    std::vector<std::uint16_t> lows;
    lows.reserve( n );
    while ( lows.size() < n ) {
        auto const v{ static_cast<std::uint16_t>( rng() ) };
        if ( !taken[ v ] ) { taken[ v ] = true; lows.push_back( v ); }
    }
    std::ranges::sort( lows );
    return lows;
}

// Sorted values of `chunks` consecutive chunks starting at `first_chunk`, each holding `per_chunk` random values.
static values32 make_array_chunks( std::mt19937_64 & rng, std::uint32_t const first_chunk, std::size_t const chunks, std::size_t const per_chunk ) {
    values32 values;
    for ( std::size_t c = 0; c < chunks; ++c ) {
        auto const base{ ( first_chunk + static_cast<std::uint32_t>( c ) ) << 16 };
        for ( auto const low : random_lows( rng, per_chunk ) ) { values.push_back( base + low ); }
    }
    return values;
}

// The subtraction that keeps the runs of a run container an array is taken out of (the plain `-=` and `-` give the
// form the reference gives there). A bitmap-level entry of its own, so a band can price both.
template <class Bitmap>
static void subtract_keeping_runs( Bitmap & receiver, Bitmap const & operand ) {
    receiver.subtract_keeping_runs( operand );
}

template <class Bitmap>
[[nodiscard]] static Bitmap difference_keeping_runs( Bitmap const & lhs, Bitmap const & rhs ) {
    Bitmap result;
    lhs.difference_into_keeping_runs( rhs, result );
    return result;
}

enum class bop : std::uint8_t {
    and_op, or_op, andnot_op,
    or_inplace,          // copy of a, then a |= b
    or_inplace_spare,    // copy of a, one extra value added (the array grows past its size), then a |= b
    or_inplace_repeat,   // a |= b on the same a every run: b is already contained after the first, no copy
    flip,                // copy of a, then flip_closed_range
    copy_only,           // the control for the copying operations
    to_array,            // every value of a decoded into a reused buffer
    andnot_inplace,      // copy of a, then a -= b
    and_after_andnot,    // a is first reduced to a - b (untimed), then timed: a & c
    and_inplace_after_andnot,   // the same, timed: a copy of a, then a &= c
    and_inplace,         // copy of a, then a &= b
    back,                // the largest value of a, `repeat` times (a memory barrier per call keeps the compiler from computing it once)
    front,               // the smallest value of a, `repeat` times
};

struct band {
    std::string op_name;
    std::string shape;
    bop op;
    shared_values32 a, b;
    shared_values32 c;                           // the *_after_andnot operations: the operand of the timed intersection
    std::vector<std::pair<shared_values32, shared_values32>> draws;   // further (a, b) pairs of the same shape; the operations take the pairs in turn, so the branch outcomes of one pair do not repeat run after run
    shared_values32 fill;                        // frsr only: built from these values, then reduced to a by removals, which leaves a bitset holding few values
    bool b_run_shaped{};                         // frsr only: b is run-encoded whatever its size (optimize() keeps a run list only when it is smaller than a bitset, which a list of thousands of runs is not); the reference holds it by its size rule
    shared_values32 b_holes;                     // b is one closed range (d.b holds its first and last value) cut by removing these values one at a time, in both arms, with no optimize pass: a run list that a single removal may split past the size at which an optimize would turn it into a bitset
    bool b_optimize{};                           // b goes through optimize() as a run_optimize'd reference operand does: a run list when that is the smallest form
    bool run_encode_a{};                         // a is fully run-optimized (a bitset a stays a run when that is smaller)
    bool keeping_runs{};                         // frsr only: the subtractions keep the runs of a run container an array is taken out of (subtract_keeping_runs)
    std::uint32_t range_first{}, range_last{};   // flip
    std::uint32_t spare_value{};                 // or_inplace_spare
    std::int64_t ops_per_run{ 1 };
    std::size_t repeat{ 1 };                     // operations per timed run
    int inner_reps{ 20 };
    std::string description;
};

[[nodiscard]] static std::string band_name( char const * const label, band const & d ) {
    return "kernel/" + std::string( label ) + d.op_name + "/" + d.shape;
}

template <class Arm>
struct frsr_band_registrar {
    using Bitmap = typename Arm::bitmap;
    struct operands {
        Bitmap a, b;
    };
    struct state {
        std::vector<operands> pairs;
        operands * cursor{};
        operands * last{};
        std::vector<std::uint32_t> out;
        // The cursor is a pointer that steps by one pair and wraps at the end, so a turn costs the same in both arms
        // whatever the size of a pair (an index would divide the length of the pair array by the size of a pair: a
        // multiply for the frsr pair of two bitmaps, a shift for the reference's pair of two pointers).
        void start_turns() noexcept {
            cursor = pairs.data();
            last   = pairs.data() + pairs.size();
        }
        [[nodiscard]] operands & next() noexcept {
            auto & pair{ *cursor };
            ++cursor;
            if ( cursor == last ) { cursor = pairs.data(); }
            return pair;
        }
    };

    static void fill( operands * const s, band const & d, shared_values32 const & a, shared_values32 const & b ) {
        if ( d.fill ) {
            s->a.add_many( *d.fill );
            values32 surplus;
            std::ranges::set_difference( *d.fill, *a, std::back_inserter( surplus ) );
            s->a.remove_many( surplus );
        } else {
            s->a.add_many( *a );
        }
        if ( d.b_holes ) {
            s->b.add_closed_range( b->front(), b->back() );
            s->b.optimize();   // a range is added as words; this is the run it is
            for ( auto const hole : *d.b_holes ) { std::ignore = s->b.remove( hole ); }
        } else if ( b ) {
            s->b.add_many( *b );
        }
        if ( d.run_encode_a ) {
            s->a.optimize();
        } else {
            s->a.optimize_keep_bitsets();
        }
        if ( d.b_holes ) {
            // built as it would be: nothing re-decides after a removal
        } else if ( d.b_optimize ) {
            s->b.optimize();
        } else if ( d.b_run_shaped ) {
            s->b.optimize_run_shaped( 1 );
        } else {
            s->b.optimize_keep_bitsets();
        }
        if ( d.op == bop::and_after_andnot || d.op == bop::and_inplace_after_andnot ) {
            if ( d.keeping_runs ) {
                subtract_keeping_runs( s->a, s->b );
            } else {
                s->a -= s->b;
            }
            s->b = Bitmap{};
            s->b.add_many( *d.c );
            s->b.optimize_keep_bitsets();
        }
    }

    [[nodiscard]] static state * make_state( band const & d ) {
        auto * const s = new state;
        s->pairs = std::vector<operands>( 1 + d.draws.size() );
        fill( &s->pairs.front(), d, d.a, d.b );
        std::size_t largest{ d.a->size() };
        for ( std::size_t i = 0; i < d.draws.size(); ++i ) {
            fill( &s->pairs[ 1 + i ], d, d.draws[ i ].first, d.draws[ i ].second );
            largest = std::max( largest, d.draws[ i ].first->size() );
        }
        s->out.resize( largest );
        s->start_turns();
        return s;
    }

    // The operands are built when the cell runs, not when it is registered: `make_operands( band & )` sets them. A cell
    // registered this way does not change the heap the other cells of a run find.
    template <class MakeOperands>
    static void run( band const & d, MakeOperands const & make_operands ) {
        run( d );
        g_benchmarks.back().setup = [ d, make_operands ]() -> void * {
            auto whole{ d };
            make_operands( whole );
            return make_state( whole );
        };
    }

    static void run( band const & d ) {
        Entry e;
        e.name        = band_name( Arm::label(), d );
        e.description = "frsr::roaring::bitmap<uint32_t>: " + d.description;
        e.setup       = [d]() -> void * { return make_state( d ); };
        e.run = [d]( void * sv ) -> int64_t {
            auto * const all = static_cast<state *>( sv );
            auto & out = all->out;
            std::int64_t checksum = 0;
            for ( std::size_t i = 0; i < d.repeat; ++i ) {
                // every operation takes the next pair: a pair met again at once is one whose branches are known
                auto * const s = &all->next();
                switch ( d.op ) {
                    case bop::and_op:
                    case bop::and_after_andnot: { Bitmap const r{ s->a & s->b }; checksum += static_cast<std::int64_t>( r.size() ); break; }
                    case bop::andnot_inplace:           {
                        Bitmap t{ s->a };
                        if ( d.keeping_runs ) {
                            subtract_keeping_runs( t, s->b );
                        } else {
                            t -= s->b;
                        }
                        checksum += static_cast<std::int64_t>( t.size() );
                        break;
                    }
                    case bop::and_inplace:
                    case bop::and_inplace_after_andnot: { Bitmap t{ s->a }; t &= s->b; checksum += static_cast<std::int64_t>( t.size() ); break; }
                    case bop::or_op:     { Bitmap const r{ s->a | s->b }; checksum += static_cast<std::int64_t>( r.size() ); break; }
                    case bop::andnot_op: {
                        Bitmap const r{
                            d.keeping_runs
                                ? difference_keeping_runs( s->a, s->b )
                                : s->a - s->b
                        };
                        checksum += static_cast<std::int64_t>( r.size() );
                        break;
                    }
                    case bop::or_inplace:        { Bitmap t{ s->a }; t |= s->b; checksum += static_cast<std::int64_t>( t.size() ); break; }
                    case bop::or_inplace_spare:  { Bitmap t{ s->a }; std::ignore = t.add( d.spare_value ); t |= s->b; checksum += static_cast<std::int64_t>( t.size() ); break; }
                    case bop::or_inplace_repeat: { s->a |= s->b; checksum += static_cast<std::int64_t>( s->a.size() ); break; }
                    case bop::flip:      { Bitmap t{ s->a }; t.flip_closed_range( d.range_first, d.range_last ); checksum += static_cast<std::int64_t>( t.size() ); break; }
                    case bop::copy_only: { Bitmap const t{ s->a }; checksum += static_cast<std::int64_t>( t.size() ); break; }
                    case bop::to_array:  { checksum += static_cast<std::int64_t>( s->a.to_array_into( out ) ); break; }
                    case bop::back:      { asm volatile( "" ::: "memory" ); checksum += static_cast<std::int64_t>( s->a.back() ); break; }
                    case bop::front:     { asm volatile( "" ::: "memory" ); checksum += static_cast<std::int64_t>( s->a.front() ); break; }
                }
            }
            return checksum;
        };
        e.teardown       = []( void * sv ) { delete static_cast<state *>( sv ); };
        e.ops_per_run    = d.ops_per_run;
        e.inner_reps     = d.inner_reps;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};

struct croaring_handle {
    roaring_bitmap_t * r{};
    croaring_handle() = default;
    explicit croaring_handle( roaring_bitmap_t * raw ) noexcept : r{ raw } {}
    croaring_handle( croaring_handle const & ) = delete;
    croaring_handle & operator=( croaring_handle const & ) = delete;
    ~croaring_handle() { if ( r != nullptr ) { roaring_bitmap_free( r ); } }
};

template <class Arm>
struct cpp_band_registrar {
    struct operands {
        croaring_handle a, b;
    };
    struct state {
        std::vector<operands> pairs;
        operands * cursor{};
        operands * last{};
        std::vector<std::uint32_t> out;
        // The cursor is a pointer that steps by one pair and wraps at the end, so a turn costs the same in both arms
        // whatever the size of a pair (an index would divide the length of the pair array by the size of a pair: a
        // multiply for the frsr pair of two bitmaps, a shift for the reference's pair of two pointers).
        void start_turns() noexcept {
            cursor = pairs.data();
            last   = pairs.data() + pairs.size();
        }
        [[nodiscard]] operands & next() noexcept {
            auto & pair{ *cursor };
            ++cursor;
            if ( cursor == last ) { cursor = pairs.data(); }
            return pair;
        }
    };

    static void fill( operands * const s, band const & d, shared_values32 const & a, shared_values32 const & b ) {
        s->a.r = Arm::create();
        s->b.r = Arm::create();
        roaring_bitmap_add_many( s->a.r, a->size(), a->data() );
        if ( d.b_holes ) {
            roaring_bitmap_add_range_closed( s->b.r, b->front(), b->back() );
            for ( auto const hole : *d.b_holes ) { roaring_bitmap_remove( s->b.r, hole ); }
        } else if ( b ) {
            roaring_bitmap_add_many( s->b.r, b->size(), b->data() );
        }
        roaring_bitmap_run_optimize( s->a.r );
        if ( !d.b_holes ) {
            roaring_bitmap_run_optimize( s->b.r );
        }
        if ( d.op == bop::and_after_andnot || d.op == bop::and_inplace_after_andnot ) {
            roaring_bitmap_andnot_inplace( s->a.r, s->b.r );
            roaring_bitmap_free( s->b.r );
            s->b.r = Arm::create();
            roaring_bitmap_add_many( s->b.r, d.c->size(), d.c->data() );
            roaring_bitmap_run_optimize( s->b.r );
        }
    }

    [[nodiscard]] static state * make_state( band const & d ) {
        auto * const s = new state;
        s->pairs = std::vector<operands>( 1 + d.draws.size() );
        fill( &s->pairs.front(), d, d.a, d.b );
        std::size_t largest{ d.a->size() };
        for ( std::size_t i = 0; i < d.draws.size(); ++i ) {
            fill( &s->pairs[ 1 + i ], d, d.draws[ i ].first, d.draws[ i ].second );
            largest = std::max( largest, d.draws[ i ].first->size() );
        }
        s->out.resize( largest );
        s->start_turns();
        return s;
    }

    // The operands are built when the cell runs, not when it is registered: `make_operands( band & )` sets them. A cell
    // registered this way does not change the heap the other cells of a run find.
    template <class MakeOperands>
    static void run( band const & d, MakeOperands const & make_operands ) {
        run( d );
        g_benchmarks.back().setup = [ d, make_operands ]() -> void * {
            auto whole{ d };
            make_operands( whole );
            return make_state( whole );
        };
    }

    static void run( band const & d ) {
        Entry e;
        e.name        = band_name( Arm::label(), d );
        e.description = "CRoaring roaring_bitmap_t counterpart: " + d.description;
        e.setup       = [d]() -> void * { return make_state( d ); };
        e.run = [d]( void * sv ) -> int64_t {
            auto * const all = static_cast<state *>( sv );
            auto & out = all->out;
            std::int64_t checksum = 0;
            for ( std::size_t i = 0; i < d.repeat; ++i ) {
                // every operation takes the next pair: a pair met again at once is one whose branches are known
                auto * const s = &all->next();
                switch ( d.op ) {
                    case bop::and_op:
                    case bop::and_after_andnot: { croaring_handle const r{ roaring_bitmap_and( s->a.r, s->b.r ) };    checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( r.r ) ); break; }
                    case bop::andnot_inplace:           { croaring_handle const t{ Arm::copy( s->a.r ) }; roaring_bitmap_andnot_inplace( t.r, s->b.r ); checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( t.r ) ); break; }
                    case bop::and_inplace:
                    case bop::and_inplace_after_andnot: { croaring_handle const t{ Arm::copy( s->a.r ) }; roaring_bitmap_and_inplace( t.r, s->b.r ); checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( t.r ) ); break; }
                    case bop::or_op:     { croaring_handle const r{ roaring_bitmap_or( s->a.r, s->b.r ) };     checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( r.r ) ); break; }
                    case bop::andnot_op: { croaring_handle const r{ roaring_bitmap_andnot( s->a.r, s->b.r ) }; checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( r.r ) ); break; }
                    case bop::or_inplace:        { croaring_handle const t{ Arm::copy( s->a.r ) }; roaring_bitmap_or_inplace( t.r, s->b.r ); checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( t.r ) ); break; }
                    case bop::or_inplace_spare:  { croaring_handle const t{ Arm::copy( s->a.r ) }; roaring_bitmap_add( t.r, d.spare_value ); roaring_bitmap_or_inplace( t.r, s->b.r ); checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( t.r ) ); break; }
                    case bop::or_inplace_repeat: { roaring_bitmap_or_inplace( s->a.r, s->b.r ); checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( s->a.r ) ); break; }
                    case bop::flip:      { croaring_handle const t{ Arm::copy( s->a.r ) }; roaring_bitmap_flip_inplace_closed( t.r, d.range_first, d.range_last ); checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( t.r ) ); break; }
                    case bop::copy_only: { croaring_handle const t{ Arm::copy( s->a.r ) }; checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( t.r ) ); break; }
                    case bop::to_array:  { roaring_bitmap_to_uint32_array( s->a.r, out.data() ); checksum += static_cast<std::int64_t>( out.size() ); break; }
                    case bop::back:      { asm volatile( "" ::: "memory" ); checksum += static_cast<std::int64_t>( roaring_bitmap_maximum( s->a.r ) ); break; }
                    case bop::front:     { asm volatile( "" ::: "memory" ); checksum += static_cast<std::int64_t>( roaring_bitmap_minimum( s->a.r ) ); break; }
                }
            }
            return checksum;
        };
        e.teardown       = []( void * sv ) { delete static_cast<state *>( sv ); };
        e.ops_per_run    = d.ops_per_run;
        e.inner_reps     = d.inner_reps;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};

// `make_operands`: nothing, or the function that builds the operands of the band when a cell of it runs.
template <class... MakeOperands>
static void register_band( band const & d, MakeOperands const &... make_operands ) {
    arms::for_each_frsr<frsr_band_registrar>( d, make_operands... );
    arms::for_each_croaring<cpp_band_registrar>( d, make_operands... );
}

[[nodiscard]] static shared_values32 share( values32 && v ) { return std::make_shared<values32 const>( std::move( v ) ); }

// ---- B1: small array containers decoded into one reused buffer -------------------------------
static void register_small_array_export() {
    // 4096 containers of 1..16 values, sizes from a fixed LCG, values k*97+c.
    constexpr std::size_t containers = 4096;
    values32 values;
    std::uint32_t seed = 12345;
    for ( std::size_t c = 0; c < containers; ++c ) {
        seed = seed * 1103515245u + 12345u;
        auto const card = 1 + ( ( seed >> 16 ) % 16 );
        for ( std::uint32_t k = 0; k < card; ++k ) { values.push_back( ( static_cast<std::uint32_t>( c ) << 16 ) + k * 97 + static_cast<std::uint32_t>( c % 1024 ) ); }
    }
    band d;
    d.op_name = "ArrayExportSmall";
    d.shape = "containers=4096";
    d.op = bop::to_array;
    d.a = share( std::move( values ) );
    d.ops_per_run = static_cast<std::int64_t>( containers );
    d.inner_reps = 20;
    d.description = "4096 array containers of 1 to 16 values each decoded into one reused buffer; cost reported per container.";
    register_band( d );
}

// ---- B2: bitset AND bitset whose result is (mostly) a sparse array ----------------------------
// Appends the two operands of one chunk whose intersection holds `bits` bits per 64-bit word, either in whole
// shared words (clustered) or spread over every word. Outside the shared bits the operands never overlap, and
// each holds at least a quarter of the remaining bits, so both stay bitsets.
static void bitset_pair_chunk( std::mt19937_64 & rng, unsigned const bits, bool const clustered, std::size_t const chunk, values32 & a, values32 & b ) {
    auto const cluster_words = ( bits * 1024U + 32U ) / 64U;
    auto const base = static_cast<std::uint32_t>( chunk ) << 16;
    auto const append = [base]( values32 & out, std::size_t const word_index, std::uint64_t word ) {
        for ( ; word != 0; word &= word - 1 ) { out.push_back( base + static_cast<std::uint32_t>( word_index * 64 + std::countr_zero( word ) ) ); }
    };
    for ( std::size_t i = 0; i < 1024; ++i ) {
        std::uint64_t shared = 0;
        if ( clustered ) {
            shared = i < cluster_words ? ~std::uint64_t{ 0 } : 0;
        } else {
            while ( static_cast<unsigned>( std::popcount( shared ) ) < bits ) { shared |= std::uint64_t{ 1 } << ( rng() % 64 ); }
        }
        auto const split = rng();
        append( a, i, shared | ( ~shared & split ) );
        append( b, i, shared | ( ~shared & ~split & rng() ) );
    }
}

// ---- AND accumulator: an accumulator ANDed with 16 bitmaps, shrinking below the array limit partway ----
// The accumulator starts as 8 chunks of bitsets with half of the bits set; each operand keeps 70% of the bits at random, so the
// accumulator falls below 4096 values per chunk after about six operands and the rest of the ANDs are against a small result.
// With the in-place AND turning a small result into an array those later ANDs are array-against-bitset filters.
namespace and_accumulator {
static constexpr std::size_t kChunks{ 8 };
static constexpr std::size_t kOperands{ 16 };
[[nodiscard]] static std::vector<std::uint32_t> bits( std::uint64_t seed, unsigned const percent ) {
    std::mt19937_64 rng{ seed };
    std::vector<std::uint32_t> values;
    for ( std::uint32_t c = 0; c < kChunks; ++c ) {
        for ( std::uint32_t i = 0; i < 65536; ++i ) {
            if ( rng() % 100 < percent ) { values.push_back( c * 65536U + i ); }
        }
    }
    return values;
}
} // namespace and_accumulator

template <class Arm>
struct register_frsr_and_accumulator_registrar {
    using TestBitmap32 = typename Arm::bitmap;
    struct State { TestBitmap32 acc; std::vector<TestBitmap32> operands; };
    static void run() {
        using namespace and_accumulator;
        Entry e;
        e.name        = std::string( "set_ops/" ) + Arm::label() + "AndAccumulator/operands=16";
        e.description = "frsr accumulator &= 16 bitmaps (in-place AND), the accumulator falling below the array limit partway.";
        e.setup       = []() -> void * {
            auto * s = new State;
            for ( auto const v : bits( 1, 50 ) ) { std::ignore = s->acc.add( v ); }
            for ( std::size_t k = 0; k < kOperands; ++k ) {
                auto & o{ s->operands.emplace_back() };
                for ( auto const v : bits( 100 + k, 70 ) ) { std::ignore = o.add( v ); }
            }
            return s;
        };
        e.run         = []( void * sv ) -> int64_t {
            auto * s = static_cast<State *>( sv );
            TestBitmap32 tmp = s->acc;
            for ( auto const & o : s->operands ) { tmp &= o; }
            return static_cast<int64_t>( tmp.size() );
        };
        e.teardown       = []( void * sv ) { delete static_cast<State *>( sv ); };
        e.ops_per_run    = static_cast<int64_t>( kOperands );
        e.inner_reps     = 20;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};
#if FRSR_ROARING_HAS_CROARING
template <class Arm>
struct register_cpp_and_accumulator_registrar {
    struct State {
        roaring_bitmap_t * acc{};
        std::vector<roaring_bitmap_t *> operands;
        ~State() { roaring_bitmap_free( acc ); for ( auto * o : operands ) { roaring_bitmap_free( o ); } }
    };
    static void run() {
        using namespace and_accumulator;
        Entry e;
        e.name        = std::string( "set_ops/" ) + Arm::label() + "AndAccumulator/operands=16";
        e.description = "CRoaring accumulator roaring_bitmap_and_inplace with 16 bitmaps.";
        e.setup       = []() -> void * {
            auto * s = new State;
            s->acc = Arm::create();
            for ( auto const v : bits( 1, 50 ) ) { roaring_bitmap_add( s->acc, v ); }
            for ( std::size_t k = 0; k < kOperands; ++k ) {
                auto * o{ Arm::create() };
                for ( auto const v : bits( 100 + k, 70 ) ) { roaring_bitmap_add( o, v ); }
                s->operands.push_back( o );
            }
            return s;
        };
        e.run         = []( void * sv ) -> int64_t {
            auto * s = static_cast<State *>( sv );
            auto * tmp = Arm::copy( s->acc );
            for ( auto * o : s->operands ) { roaring_bitmap_and_inplace( tmp, o ); }
            int64_t const c = static_cast<int64_t>( roaring_bitmap_get_cardinality( tmp ) );
            roaring_bitmap_free( tmp );
            return c;
        };
        e.teardown       = []( void * sv ) { delete static_cast<State *>( sv ); };
        e.ops_per_run    = static_cast<int64_t>( kOperands );
        e.inner_reps     = 20;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};
#endif

static void register_bitset_and_to_array() {
    constexpr std::size_t chunks = 8;
    for ( bool const clustered : { false, true } ) {
        for ( unsigned const bits : { 1U, 2U, 4U, 8U, 16U, 32U, 64U } ) {
            std::mt19937_64 rng{ 0xB175E7 + bits };
            values32 a, b;
            for ( std::size_t c = 0; c < chunks; ++c ) { bitset_pair_chunk( rng, bits, clustered, c, a, b ); }
            band d;
            d.op_name = "BitsetAndBitset";
            d.shape = std::string( clustered ? "clustered" : "spread" ) + "/bits_per_word=" + std::to_string( bits );
            d.op = bop::and_op;
            d.a = share( std::move( a ) );
            d.b = share( std::move( b ) );
            d.ops_per_run = static_cast<std::int64_t>( chunks );
            d.inner_reps = 20;
            d.description = "AND of two 8-chunk bitmaps whose containers are bitsets; the result holds " + std::to_string( bits ) +
                " bits per 64-bit word, " + ( clustered ? "in whole shared words" : "spread over every word" ) + " (an array result for 1 to 4, a bitset above). Cost per chunk pair.";
            register_band( d );
        }
    }
}

// ---- B2b: a sparse bitset container turned into an array --------------------------------------
// The conversion every operation pays when it leaves a bitset of at most 4096 values: the repair of a lazy union
// (and so every union of many bitmaps), an intersection, a difference, a removal. `card` values laid out uniformly
// at random over the chunk, at random within its first card * 4 values (clustered), or in runs of 16 at random
// 16-aligned starts. A run converts 1024 distinct containers in turn, too many for the branch predictor to learn (it learns 64),
// and pays for the allocation of each array. Cost per container.
// [croaring-ref] deps/croaring/microbenchmarks/bitset_to_array_bench.cpp:Decode
enum class bitset_layout : std::uint8_t { uniform, clustered, runs };
static constexpr std::size_t kBitsetToArrayInputs = 1024;

[[nodiscard]] static std::vector<std::uint16_t> bitset_layout_values( std::mt19937_64 & rng, std::size_t const card, bitset_layout const layout ) {
    std::vector<std::uint16_t> values;
    if ( layout == bitset_layout::runs ) {
        std::vector<bool> taken( 65536 / 16 );
        while ( values.size() < card ) {
            auto const start = static_cast<std::uint32_t>( rng() % taken.size() );
            if ( taken[ start ] ) {
                continue;
            }
            taken[ start ] = true;
            for ( std::uint32_t i = 0; i < 16 && values.size() < card; ++i ) {
                values.emplace_back( static_cast<std::uint16_t>( start * 16 + i ) );
            }
        }
    } else {
        auto const universe = layout == bitset_layout::clustered ? std::min<std::size_t>( 65536, card * 4 ) : 65536;
        std::vector<std::uint16_t> all( universe );
        std::iota( all.begin(), all.end(), std::uint16_t{ 0 } );
        std::shuffle( all.begin(), all.end(), rng );
        values.assign( all.begin(), all.begin() + static_cast<std::ptrdiff_t>( card ) );
    }
    std::ranges::sort( values );
    return values;
}

[[nodiscard]] static std::vector<std::vector<std::uint16_t>> bitset_to_array_inputs( std::size_t const card, bitset_layout const layout ) {
    std::mt19937_64 rng{ 4321 + card * 7919 + static_cast<std::size_t>( layout ) };
    std::vector<std::vector<std::uint16_t>> inputs;
    for ( std::size_t i = 0; i < kBitsetToArrayInputs; ++i ) {
        inputs.emplace_back( bitset_layout_values( rng, card, layout ) );
    }
    return inputs;
}

[[nodiscard]] static std::string bitset_to_array_name( char const * const label, std::size_t const card, char const * const layout ) {
    return "kernel/" + std::string( label ) + "BitsetToArray/card=" + std::to_string( card ) + "/layout=" + layout;
}

template <class Arm>
struct bitset_to_array_frsr_registrar {
    using Bitmap = typename Arm::bitmap;
    using Layout = typename Bitmap::layout_type;
    using Handle = frsr::roaring::detail::container_handle<Layout, typename Bitmap::cow_policy>;
    static void run( std::size_t const card, bitset_layout const layout, char const * const layout_name ) {
        Entry e;
        e.name        = bitset_to_array_name( Arm::label(), card, layout_name );
        e.description = "frsr::roaring::bitmap<uint32_t>'s bitset-to-array conversion (detail::array_from_bitset) of 1024 "
                        "distinct bitset containers of " + std::to_string( card ) + " values each, in turn; cost per container.";
        e.setup = [card, layout]() -> void * {
            auto * const s = new std::vector<Handle>;
            for ( auto const & values : bitset_to_array_inputs( card, layout ) ) {
                auto & handle = s->emplace_back( Handle::make_bitset_zeroed() );
                auto bits = handle.as_bitset();
                for ( auto const value : values ) {
                    std::ignore = bits.add( value );
                }
            }
            return s;
        };
        e.run = []( void * sv ) -> int64_t {
            std::int64_t checksum = 0;
            for ( auto const & bitset : *static_cast<std::vector<Handle> const *>( sv ) ) {
                auto const array = frsr::roaring::detail::array_from_bitset<Layout, typename Bitmap::cow_policy>( bitset.as_bitset(), bitset.cardinality() );
                auto const & values = array.as_array().values;
                checksum += static_cast<std::int64_t>( values.size() ) + values[ values.size() - 1 ];
            }
            return checksum;
        };
        e.teardown       = []( void * sv ) { delete static_cast<std::vector<Handle> *>( sv ); };
        e.ops_per_run    = static_cast<std::int64_t>( kBitsetToArrayInputs );
        e.inner_reps     = 20;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};

template <class Arm>
struct bitset_to_array_cpp_registrar {
    struct state {
        std::vector<roaring::internal::bitset_container_t *> bitsets;
        ~state() {
            for ( auto * const bitset : bitsets ) {
                roaring::internal::bitset_container_free( bitset );
            }
        }
    };
    static void run( std::size_t const card, bitset_layout const layout, char const * const layout_name ) {
        Entry e;
        e.name        = bitset_to_array_name( Arm::label(), card, layout_name );
        e.description = "CRoaring array_container_from_bitset() (the internal conversion itself, which every public "
                        "operation that leaves a sparse bitset calls) of 1024 distinct bitset containers of " + std::to_string( card ) +
                        " values each, in turn; cost per container. "
                        "[croaring-ref] deps/croaring/src/containers/convert.c:array_container_from_bitset";
        e.setup = [card, layout]() -> void * {
            auto * const s = new state;
            for ( auto const & values : bitset_to_array_inputs( card, layout ) ) {
                auto * const bitset = s->bitsets.emplace_back( roaring::internal::bitset_container_create() );
                for ( auto const value : values ) {
                    roaring::internal::bitset_container_set( bitset, value );
                }
            }
            return s;
        };
        e.run = []( void * sv ) -> int64_t {
            std::int64_t checksum = 0;
            for ( auto const * const bitset : static_cast<state const *>( sv )->bitsets ) {
                auto * const array = roaring::internal::array_container_from_bitset( bitset );
                checksum += array->cardinality + array->array[ array->cardinality - 1 ];
                roaring::internal::array_container_free( array );
            }
            return checksum;
        };
        e.teardown       = []( void * sv ) { delete static_cast<state *>( sv ); };
        e.ops_per_run    = static_cast<std::int64_t>( kBitsetToArrayInputs );
        e.inner_reps     = 20;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};

static void register_bitset_to_array() {
    for ( auto const & [layout, layout_name] : { std::pair{ bitset_layout::uniform, "uniform" }, std::pair{ bitset_layout::clustered, "clustered" }, std::pair{ bitset_layout::runs, "runs" } } ) {
        for ( std::size_t const card : { 16, 64, 128, 256, 512, 768, 1000, 1023, 1024, 2048, 4096 } ) {
            bitset_to_array_frsr_registrar<arms::FrsrShipped>::run( card, layout, layout_name );
            arms::for_each_croaring<bitset_to_array_cpp_registrar>( card, layout, layout_name );
        }
    }
}

// ---- B3: flip of a sparse array ----------------------------------------------------------------
static void register_sparse_flip() {
    for ( std::size_t const card : { std::size_t{ 100 }, std::size_t{ 2046 }, std::size_t{ 4096 } } ) {
        std::mt19937_64 rng{ 0xF11B + card };
        auto const values = make_array_chunks( rng, 0, 1, card );
        for ( bool const multi : { false, true } ) {
            band d;
            d.op_name = "FlipSparseArray";
            d.shape = "card=" + std::to_string( card ) + ( multi ? "/range=three_chunks" : "/range=whole_chunk" );
            d.op = bop::flip;
            d.a = share( values32{ values } );
            d.range_first = 0;
            d.range_last = multi ? 3 * 65536 - 1 : 65535;
            d.inner_reps = 20;
            d.description = "flip_closed_range over " + std::string( multi ? "three chunks" : "the whole chunk" ) + " of a " + std::to_string( card ) +
                "-value array chunk (the operation starts from a copy of the bitmap on both sides).";
            register_band( d );
        }
    }
}

// ---- B4: a big bitmap |= a few keys ------------------------------------------------------------
static void register_big_by_few_or_inplace() {
    constexpr std::uint32_t target_chunks = 1000;
    std::mt19937_64 rng{ 0xB16B };
    values32 target;
    for ( std::uint32_t i = 0; i < target_chunks; ++i ) {
        auto const base = ( 10U + 2 * i ) << 16;
        switch ( i % 4 ) {
            case 0: for ( auto const low : random_lows( rng, 40 ) )   { target.push_back( base + low ); } break;
            case 1: for ( auto const low : random_lows( rng, 5000 ) ) { target.push_back( base + low ); } break;
            case 2: for ( std::uint32_t r = 0; r < 5; ++r ) { for ( std::uint32_t k = 0; k < 150; ++k ) { target.push_back( base + r * 5000 + k ); } } break;
            default: for ( std::uint32_t k = 1000; k < 3000; ++k ) { target.push_back( base + k ); } break;
        }
    }
    auto const shared_target = share( std::move( target ) );
    {
        band d;
        d.op_name = "BigCopyControl";
        d.shape = "target_chunks=1000";
        d.op = bop::copy_only;
        d.a = shared_target;
        d.inner_reps = 20;
        d.description = "copy of the 1000-chunk target alone: the cost the OrInplaceNewKeys bands include.";
        register_band( d );
    }
    for ( std::size_t const keys : { std::size_t{ 1 }, std::size_t{ 4 }, std::size_t{ 16 }, std::size_t{ 32 } } ) {
        for ( bool const existing : { false, true } ) {
            values32 few;
            for ( std::size_t k = 0; k < keys; ++k ) {
                // new keys fall between the target's (odd), existing ones are its own (even).
                auto const key = existing ? 10U + 2 * static_cast<std::uint32_t>( ( k * 31 ) % target_chunks ) : 11U + 2 * static_cast<std::uint32_t>( ( k * 31 ) % target_chunks );
                for ( auto const low : random_lows( rng, 60 ) ) { few.push_back( ( key << 16 ) + low ); }
            }
            std::ranges::sort( few );
            few.erase( std::unique( few.begin(), few.end() ), few.end() );
            band d;
            d.op = existing ? bop::or_inplace_repeat : bop::or_inplace;
            d.op_name = existing ? "OrInplaceExistingKeys" : "OrInplaceNewKeys";
            d.shape = "target_chunks=1000/keys=" + std::to_string( keys );
            d.a = shared_target;
            d.b = share( std::move( few ) );
            d.inner_reps = 20;
            d.description = existing
                ? "a 1000-chunk bitmap |= " + std::to_string( keys ) + " keys it already holds, repeated on the same bitmap (nothing changes after the first run)."
                : "a copy of a 1000-chunk bitmap |= " + std::to_string( keys ) + " keys between its own (subtract BigCopyControl for the union itself).";
            register_band( d );
        }
    }
}

// ---- B5/B6: array with array ------------------------------------------------------------------
// Two single-chunk arrays of `size` values with `overlap_percent` of b taken from a.
static std::pair<values32, values32> array_pair( std::size_t const size, unsigned const overlap_percent, std::uint64_t const seed ) {
    std::mt19937_64 rng{ seed };
    auto const lows_a = random_lows( rng, size );
    auto const shared = size * overlap_percent / 100;
    std::vector<bool> taken( 65536 );
    for ( auto const v : lows_a ) { taken[ v ] = true; }
    auto shuffled = lows_a;
    std::ranges::shuffle( shuffled, rng );
    std::vector<std::uint16_t> lows_b( shuffled.begin(), shuffled.begin() + static_cast<std::ptrdiff_t>( shared ) );
    while ( lows_b.size() < size ) {
        auto const v = static_cast<std::uint16_t>( rng() );
        if ( !taken[ v ] ) { taken[ v ] = true; lows_b.push_back( v ); }
    }
    std::ranges::sort( lows_b );
    values32 a, b;
    constexpr std::uint32_t base = 3U << 16;
    for ( auto const v : lows_a ) { a.push_back( base + v ); }
    for ( auto const v : lows_b ) { b.push_back( base + v ); }
    return { std::move( a ), std::move( b ) };
}

// Further pairs of the same shape as array_pair( size, overlap_percent, seed ), each from its own seed: enough of
// them that a pass over all the pairs takes some hundred thousand data-dependent branches, more than a branch
// predictor learns (it learns the few thousand of 64 short pairs).
static std::vector<std::pair<shared_values32, shared_values32>> array_pair_draws( std::size_t const size, unsigned const overlap_percent, std::uint64_t const seed ) {
    auto const further_pairs = std::clamp<std::size_t>( 131072 / size, 64, 4096 ) - 1;
    std::vector<std::pair<shared_values32, shared_values32>> draws;
    for ( std::size_t i = 1; i <= further_pairs; ++i ) {
        auto [a, b] = array_pair( size, overlap_percent, seed + 0x9E3779B97F4A7C15ULL * i );
        draws.emplace_back( share( std::move( a ) ), share( std::move( b ) ) );
    }
    return draws;
}

static void register_array_array() {
    for ( std::size_t const size : { std::size_t{ 16 }, std::size_t{ 256 }, std::size_t{ 2000 } } ) {
        for ( unsigned const overlap : { 0U, 50U, 100U } ) {
            auto [a, b] = array_pair( size, overlap, 0xA77A7 + size + overlap );
            auto const sa = share( std::move( a ) );
            auto const sb = share( std::move( b ) );
            auto const draws = array_pair_draws( size, overlap, 0xA77A7 + size + overlap );
            std::string const shape = "size=" + std::to_string( size ) + "/overlap=" + std::to_string( overlap );
            for ( bool const spare : { false, true } ) {
                band d;
                d.op = spare ? bop::or_inplace_spare : bop::or_inplace;
                d.op_name = spare ? "ArrayOrInplaceSpare" : "ArrayOrInplace";
                d.shape = shape;
                d.a = sa;
                d.b = sb;
                d.draws = draws;
                d.spare_value = ( 3U << 16 ) + 65535;
                d.inner_reps = 50;
                d.description = std::string( "a copy of a " ) + std::to_string( size ) + "-value array chunk" +
                    ( spare ? ", grown by one extra value (so it holds spare capacity)," : "" ) + " |= another of the same size, " + std::to_string( overlap ) + "% shared.";
                register_band( d );
            }
        }
    }
    // The out-of-place forms across sizes: the vectorized union and the scalar merges.
    for ( std::size_t const size : { std::size_t{ 16 }, std::size_t{ 64 }, std::size_t{ 512 }, std::size_t{ 2048 }, std::size_t{ 4000 } } ) {
        for ( unsigned const overlap : { 0U, 50U } ) {
            auto [a, b] = array_pair( size, overlap, 0xBEEF + size + overlap );
            auto const sa = share( std::move( a ) );
            auto const sb = share( std::move( b ) );
            auto const draws = array_pair_draws( size, overlap, 0xBEEF + size + overlap );
            for ( auto const [op, name] : { std::pair{ bop::or_op, "ArrayOr" }, std::pair{ bop::and_op, "ArrayAnd" }, std::pair{ bop::andnot_op, "ArrayAndNot" } } ) {
                band d;
                d.op = op;
                d.op_name = name;
                d.shape = "size=" + std::to_string( size ) + "/overlap=" + std::to_string( overlap );
                d.a = sa;
                d.b = sb;
                d.draws = draws;
                d.inner_reps = 50;
                d.description = std::string( "out-of-place " ) + name + " of two " + std::to_string( size ) + "-value array chunks, " + std::to_string( overlap ) + "% shared.";
                register_band( d );
            }
        }
    }
}

// ---- run receiver under subtraction -------------------------------------------------------------------
// One chunk holding the single run [0, 59999], minus operands of each kind. A run minus a run or a bitset keeps its
// runs where they are the smallest form, so the later intersections are measured over the kept runs too. A run
// minus an array is the form the reference gives it (a bitset here, as the run holds more values than an array can),
// in both libraries; the KeepingRuns cells of the two array operands take the same arrays out through
// subtract_keeping_runs / difference_into(keep_runs), which keep the runs. A bitset operand is the receiver's
// values but the survivors, plus every second value above the receiver (thousands of runs, so it is a bitset in
// both libraries).
static void register_run_andnot() {
    constexpr std::uint32_t base = 5U << 16;
    constexpr std::uint32_t run_last = 59'999;
    auto const receiver = [&]() { values32 v; for ( std::uint32_t i = 0; i <= run_last; ++i ) { v.push_back( base + i ); } return share( std::move( v ) ); }();
    auto const bitset_leaving = [&]( auto const & survives ) {
        values32 v;
        for ( std::uint32_t i = 0; i < 65536; ++i ) {
            if ( i <= run_last ? !survives( i ) : i % 2U == 0U ) { v.push_back( base + i ); }
        }
        return share( std::move( v ) );
    };
    struct operand { std::string name; shared_values32 values; shared_values32 own_receiver{}; bool array{}; };
    std::vector<operand> operands;
    operands.push_back( { "run_array/holes=4", share( values32{ base + 100, base + 20'000, base + 40'000, base + 59'000 } ), {}, true } );
    {
        values32 v;
        for ( std::uint32_t i = 0; i < 4000; i += 4 ) { v.push_back( base + i ); }
        operands.push_back( { "run_array/holes=1000", share( std::move( v ) ), {}, true } );
    }
    {
        values32 v;
        for ( std::uint32_t i = 1000; i <= 2000; ++i ) { v.push_back( base + i ); }
        operands.push_back( { "run_run/one_cut", share( std::move( v ) ) } );
    }
    operands.push_back( { "run_bitset/residue=one_stretch", bitset_leaving( []( std::uint32_t const i ) { return i >= 100 && i < 40'100; } ) } );
    operands.push_back( { "run_bitset/residue=three_stretches", bitset_leaving( []( std::uint32_t const i ) { return ( i >= 10 && i <= 20 ) || ( i >= 5'000 && i < 5'500 ) || i == run_last; } ) } );
    operands.push_back( { "run_bitset/residue=nine_values", bitset_leaving( []( std::uint32_t const i ) { return i == 3 || i == 12 || i == 13 || i == 70 || i == 71 || i == 4'000 || i == 4'001 || i == 59'000 || i == run_last; } ) } );
    operands.push_back( { "run_bitset/residue=dense", bitset_leaving( []( std::uint32_t const i ) { return i % 3U == 0U; } ) } );
    {
        // The receiver here is [0, 19999]; the operand is a bitset that starts after it.
        values32 shorter;
        for ( std::uint32_t i = 0; i < 20'000; ++i ) { shorter.push_back( base + i ); }
        values32 v;
        for ( std::uint32_t i = 30'000; i < 65536; ++i ) { if ( i % 3U != 0U ) { v.push_back( base + i ); } }
        operands.push_back( { "run_bitset/no_overlap", share( std::move( v ) ), share( std::move( shorter ) ) } );
    }
    // The intersection operand that follows: a run that covers half of the receiver.
    values32 later;
    for ( std::uint32_t i = 15'000; i < 45'000; ++i ) { later.push_back( base + i ); }
    auto const shared_later = share( std::move( later ) );
    for ( auto const & o : operands ) {
        for ( auto const [op, name] : { std::pair{ bop::andnot_inplace, "RunAndNotInplace" }, std::pair{ bop::andnot_op, "RunAndNot" } } ) {
            band d;
            d.op = op;
            d.op_name = name;
            d.shape = o.name;
            d.a = o.own_receiver ? o.own_receiver : receiver;
            d.b = o.values;
            d.run_encode_a = true;
            d.inner_reps = 50;
            d.description = std::string( name ) + ": the one-run chunk [0, 59999] minus an operand (" + o.name + "), " + ( op == bop::andnot_inplace ? "on a copy sharing the runs of the receiver." : "materialized." );
            register_band( d );
            if ( o.array ) {
                auto twin{ d };
                twin.op_name += "KeepingRuns";
                twin.keeping_runs = true;
                twin.description += " The runs are kept (subtract_keeping_runs), where the plain cell gives the reference's form.";
                arms::for_each_frsr<frsr_band_registrar>( twin );
            }
        }
        for ( auto const [op, name] : { std::pair{ bop::and_after_andnot, "AndAfterRunAndNot" }, std::pair{ bop::and_inplace_after_andnot, "AndInplaceAfterRunAndNot" } } ) {
            band d;
            d.op = op;
            d.op_name = name;
            d.shape = o.name;
            d.a = o.own_receiver ? o.own_receiver : receiver;
            d.b = o.values;
            d.c = shared_later;
            d.run_encode_a = true;
            d.inner_reps = 50;
            d.description = std::string( name ) + ": the one-run chunk [0, 59999] minus an operand (" + o.name + ", untimed), then intersected with the run [15000, 44999].";
            register_band( d );
            if ( o.array ) {
                auto twin{ d };
                twin.op_name += "KeepingRuns";
                twin.keeping_runs = true;
                twin.description += " The subtraction keeps the runs (subtract_keeping_runs), where the plain cell gives the reference's form.";
                arms::for_each_frsr<frsr_band_registrar>( twin );
            }
        }
    }
    // Four runs of 10'000 values, minus an array that takes one value out of each and has a thousand in the gap before it.
    {
        values32 runs, v;
        for ( std::uint32_t start = 0; start < 64'000; start += 16'000 ) {
            for ( std::uint32_t i = 0; i < 6'000; i += 6 ) { v.push_back( base + start + i ); }
            v.push_back( base + start + 11'000 );
            for ( std::uint32_t i = 6'000; i < 16'000; ++i ) { runs.push_back( base + start + i ); }
        }
        band d;
        d.op = bop::andnot_inplace;
        d.op_name = "RunAndNotInplaceKeepingRuns";
        d.shape = "run_array/values_in_gaps=4000";
        d.a = share( std::move( runs ) );
        d.b = share( std::move( v ) );
        d.run_encode_a = true;
        d.inner_reps = 50;
        d.keeping_runs = true;
        d.description = "RunAndNotInplaceKeepingRuns: a chunk of four runs minus an array with 4000 values between the runs and one in each, on a copy sharing the runs of the receiver.";
        arms::for_each_frsr<frsr_band_registrar>( d );
    }
}

// The same with a bitset operand that has stretches of whole words of a graded length between words that are partly set:
// full ones (one survivor a stretch) and empty ones (one value taken out a stretch; the receiver ends early so that the
// operand, dense above it, stays a bitset).
static void register_run_andnot_stretches() {
    for ( std::uint32_t const words : { 12U, 20U, 28U, 44U, 76U, 140U } ) {
        for ( bool const full : { true, false } ) {
            auto const make_operands = [ words, full ]( band & d ) {
                constexpr std::uint32_t base = 5U << 16;
                auto const period = 64U * ( words + 1U );
                auto const receiver_size = full ? 60'000U : 50'000U;
                values32 receiver, operand, later;
                for ( std::uint32_t i = 0; i < receiver_size; ++i ) {
                    receiver.push_back( base + i );
                    if ( ( i % period == 3U ) != full ) { operand.push_back( base + i ); }
                }
                for ( std::uint32_t i = receiver_size; i < 65536; ++i ) {
                    if ( full ? i % 2U == 0U : i % 3U != 0U ) { operand.push_back( base + i ); }
                }
                for ( std::uint32_t i = 15'000; i < 45'000; ++i ) { later.push_back( base + i ); }
                d.a = share( std::move( receiver ) );
                d.b = share( std::move( operand ) );
                d.c = share( std::move( later ) );
            };
            for ( auto const [op, name, what] : { std::tuple{ bop::andnot_inplace, "RunAndNotInplace", "on a copy sharing the runs of the receiver." },
                                                  std::tuple{ bop::andnot_op, "RunAndNot", "materialized." },
                                                  std::tuple{ bop::and_after_andnot, "AndAfterRunAndNot", "untimed, then intersected with the run [15000, 44999]." },
                                                  std::tuple{ bop::and_inplace_after_andnot, "AndInplaceAfterRunAndNot", "untimed, then intersected in place with the run [15000, 44999]." } } ) {
                band d;
                d.op = op;
                d.op_name = name;
                d.shape = std::string( full ? "run_bitset/full_stretches=" : "run_bitset/empty_stretches=" ) + std::to_string( words );
                d.run_encode_a = true;
                d.inner_reps = 50;
                d.description = std::string( name ) + ": a chunk of one run minus a bitset with " + ( full ? "full" : "empty" ) + " stretches of " + std::to_string( words ) + " words, " + what;
                register_band( d, make_operands );
            }
        }
    }
}

// ---- batch deletion from a run-heavy bitmap, each round followed by intersections ---------------------
// A bitmap of about a million ids kept mostly as long runs over many chunks (plus bitset-dense and scattered
// chunks) goes through four rounds of batch deletion. The doomed set of a round is one of: scattered singles,
// whole sub-ranges, or bitset-dense chunks (or those in turn). After each round the bitmap is intersected
// with a run-heavy filter (&=) or with all four filters at once (and-many). Every timed run starts from a copy of
// the bitmap, in every arm. Arms: the library as shipped; CRoaring with nothing between the deletion and the
// intersection; CRoaring with roaring_bitmap_run_optimize after each deletion (the best a CRoaring user can do to
// keep what the deletion leaves small). The portable serialized size of the final bitmap is printed once per
// entry, as a "#bytes" line.
// The deletion by `-=` is the plain one: a run container an array is taken out of takes the form the reference gives
// it, in both libraries. Each such cell has a KeepingRuns twin in the frsr arms, whose every `-=` is
// subtract_keeping_runs and which keeps the runs while that is the smallest form (the "#bytes" lines price the two).
namespace keep_runs {

constexpr std::size_t rounds = 4;
constexpr std::size_t filter_count = 4;
constexpr std::uint32_t chunk_span = 192;

using range_list = std::vector<std::pair<std::uint32_t, std::uint32_t>>;   // closed ranges

enum class mode : std::uint8_t {
    remove,              // -= per round
    remove_many,         // remove_many_sorted / roaring_bitmap_remove_many per round
    remove_and,          // -= then &= a filter, per round
    remove_and_many,     // -= then the intersection of the bitmap with all the filters, per round
    and_many_only,       // the intersection of the bitmap the rounds of -= leave (built before the timing) with all the filters
};

struct data {
    shared_values32 base;
    std::vector<shared_values32> doomed;     // per round
    std::vector<range_list> filters;
};

struct band {
    std::string op_name;
    std::string shape;
    mode m;
    std::shared_ptr<data const> d;
    std::string description;
    bool keeping_runs{};                     // frsr only: every -= is subtract_keeping_runs
};

[[nodiscard]] static values32 sorted_unique( values32 && v ) {
    std::ranges::sort( v );
    v.erase( std::unique( v.begin(), v.end() ), v.end() );
    return std::move( v );
}

[[nodiscard]] static values32 make_base( std::mt19937_64 & rng ) {
    values32 v;
    // 64 run chunks: six runs of about two thousand ids.
    for ( std::uint32_t i = 0; i < 64; ++i ) {
        auto const chunk = ( 3U * i ) << 16;
        std::uint32_t start = static_cast<std::uint32_t>( rng() % 3000 );
        for ( int r = 0; r < 6; ++r ) {
            auto const length = 1500U + static_cast<std::uint32_t>( rng() % 1000 );
            for ( std::uint32_t k = 0; k < length; ++k ) {
                v.push_back( chunk + start + k );
            }
            start += length + 6000U + static_cast<std::uint32_t>( rng() % 3000 );
        }
    }
    // Eight bitset chunks: a bit under half of the chunk, at random.
    for ( std::uint32_t i = 0; i < 64; i += 8 ) {
        auto const chunk = ( ( 3U * i ) + 1U ) << 16;
        for ( std::uint32_t k = 0; k < 65536; ++k ) {
            if ( rng() % 100 < 45 ) {
                v.push_back( chunk + k );
            }
        }
    }
    // Sixteen array chunks.
    for ( std::uint32_t i = 0; i < 64; i += 4 ) {
        auto const chunk = ( ( 3U * i ) + 2U ) << 16;
        for ( int k = 0; k < 1500; ++k ) {
            v.push_back( chunk + static_cast<std::uint32_t>( rng() % 65536 ) );
        }
    }
    return sorted_unique( std::move( v ) );
}

enum class shape : std::uint8_t { singles, ranges, dense_chunks };

[[nodiscard]] static values32 make_doomed( std::mt19937_64 & rng, values32 const & base, shape const s ) {
    values32 v;
    switch ( s ) {
        case shape::singles:
            for ( int k = 0; k < 12'000; ++k ) {
                v.push_back( base[ rng() % base.size() ] );
            }
            break;
        case shape::ranges:
            for ( int k = 0; k < 100; ++k ) {
                auto const first = base[ rng() % base.size() ];
                auto const length = 200U + static_cast<std::uint32_t>( rng() % 1300 );
                for ( std::uint32_t i = 0; i < length; ++i ) {
                    v.push_back( first + i );
                }
            }
            break;
        case shape::dense_chunks:
            for ( int k = 0; k < 6; ++k ) {
                // A chunk that holds ids: run chunks and bitset chunks alike.
                auto const chunk = base[ rng() % base.size() ] & ~std::uint32_t{ 0xFFFF };
                for ( std::uint32_t i = 0; i < 65536; ++i ) {
                    if ( rng() % 100 < 55 ) {
                        v.push_back( chunk + i );
                    }
                }
            }
            break;
    }
    return sorted_unique( std::move( v ) );
}

[[nodiscard]] static range_list make_filter( std::size_t const k ) {
    constexpr std::uint32_t period[ filter_count ]{ 7000, 9000, 11000, 13000 };
    auto const p = period[ k ];
    auto const length = p * 88U / 100U;
    range_list ranges;
    for ( std::uint32_t c = 0; c < 3U * chunk_span; ++c ) {
        for ( std::uint32_t start = static_cast<std::uint32_t>( k ) * 1300U; start < 65536; start += p ) {
            auto const last = std::min<std::uint32_t>( start + length, 65536 ) - 1U;
            ranges.emplace_back( ( c << 16 ) + start, ( c << 16 ) + last );
        }
    }
    return ranges;
}

[[nodiscard]] static std::shared_ptr<data const> make_data( std::optional<shape> const fixed ) {
    static auto const base = share( [] { std::mt19937_64 rng{ 20261028 }; return make_base( rng ); }() );
    static auto const filters = [] {
        std::vector<range_list> f;
        for ( std::size_t k = 0; k < filter_count; ++k ) {
            f.push_back( make_filter( k ) );
        }
        return f;
    }();
    std::mt19937_64 rng{ 77U + ( fixed ? static_cast<unsigned>( *fixed ) : 9U ) };
    auto result = std::make_shared<data>();
    result->base = base;
    result->filters = filters;
    for ( std::size_t r = 0; r < rounds; ++r ) {
        auto const s = fixed ? *fixed : std::array{ shape::singles, shape::ranges, shape::dense_chunks, shape::ranges }[ r ];
        result->doomed.push_back( share( make_doomed( rng, *base, s ) ) );
    }
    return result;
}

template <class Arm>
struct frsr_registrar {
    using Bitmap = typename Arm::bitmap;
    struct state {
        Bitmap base;
        Bitmap after;                            // base after every round of -=
        std::vector<Bitmap> doomed;
        std::vector<Bitmap> filters;
    };

    static std::int64_t pipeline( state const & s, band const & b, std::size_t * const bytes ) {
        std::int64_t checksum = 0;
        if ( b.m == mode::and_many_only ) {
            std::vector<Bitmap const *> operands{ &s.after };
            for ( auto const & f : s.filters ) {
                operands.push_back( &f );
            }
            Bitmap const m{ Bitmap::and_many( std::span<Bitmap const * const>{ operands } ) };
            if ( bytes != nullptr ) {
                *bytes = m.portable_size_in_bytes();
            }
            return static_cast<std::int64_t>( m.size() );
        }
        Bitmap cur{ s.base };
        for ( std::size_t r = 0; r < rounds; ++r ) {
            if ( b.m == mode::remove_many ) {
                cur.remove_many_sorted( *b.d->doomed[ r ] );
            } else if ( b.keeping_runs ) {
                subtract_keeping_runs( cur, s.doomed[ r ] );
            } else {
                cur -= s.doomed[ r ];
            }
            if ( b.m == mode::remove_and ) {
                cur &= s.filters[ r ];
            }
            if ( b.m == mode::remove_and_many ) {
                std::vector<Bitmap const *> operands{ &cur };
                for ( auto const & f : s.filters ) {
                    operands.push_back( &f );
                }
                Bitmap const m{ Bitmap::and_many( std::span<Bitmap const * const>{ operands } ) };
                checksum += static_cast<std::int64_t>( m.size() );
            }
        }
        checksum += static_cast<std::int64_t>( cur.size() );
        if ( bytes != nullptr ) {
            *bytes = cur.portable_size_in_bytes();
        }
        return checksum;
    }

    static void run( band const & b ) {
        auto const name = "kernel/" + std::string( Arm::label() ) + b.op_name + "/" + b.shape;
        Entry e;
        e.name        = name;
        e.description = "frsr::roaring::bitmap<uint32_t>: " + b.description;
        e.setup       = [b, name]() -> void * {
            auto * const s = new state;
            s->base.add_many( *b.d->base );
            s->base.optimize();
            for ( auto const & d : b.d->doomed ) {
                Bitmap x;
                x.add_many( *d );
                x.optimize();
                s->doomed.push_back( std::move( x ) );
            }
            for ( auto const & ranges : b.d->filters ) {
                Bitmap f;
                for ( auto const [first, last] : ranges ) {
                    f.add_closed_range( first, last );
                }
                f.optimize();
                s->filters.push_back( std::move( f ) );
            }
            s->after = s->base;
            for ( auto const & d : s->doomed ) {
                if ( b.keeping_runs ) {
                    subtract_keeping_runs( s->after, d );
                } else {
                    s->after -= d;
                }
            }
            std::size_t bytes = 0;
            auto const checksum = pipeline( *s, b, &bytes );
            printf( "#bytes\t%s\t%zu\tchecksum=%lld\n", name.c_str(), bytes, static_cast<long long>( checksum ) );
            return s;
        };
        e.run            = [b]( void * sv ) -> int64_t { return pipeline( *static_cast<state *>( sv ), b, nullptr ); };
        e.teardown       = []( void * sv ) { delete static_cast<state *>( sv ); };
        e.inner_reps     = 10;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};

template <class Arm>
struct cpp_registrar {
    struct state {
        croaring_handle base;
        croaring_handle after;                   // base after every round of the deletion
        std::vector<std::unique_ptr<croaring_handle>> doomed;
        std::vector<std::unique_ptr<croaring_handle>> filters;
    };

    template <bool Optimize>
    static std::int64_t pipeline( state const & s, band const & b, std::size_t * const bytes ) {
        std::int64_t checksum = 0;
        if ( b.m == mode::and_many_only ) {
            croaring_handle const m{ roaring_bitmap_and( s.after.r, s.filters[ 0 ]->r ) };
            for ( std::size_t k = 1; k < s.filters.size(); ++k ) {
                roaring_bitmap_and_inplace( m.r, s.filters[ k ]->r );
            }
            if ( bytes != nullptr ) {
                *bytes = roaring_bitmap_portable_size_in_bytes( m.r );
            }
            return static_cast<std::int64_t>( roaring_bitmap_get_cardinality( m.r ) );
        }
        croaring_handle const cur{ Arm::copy( s.base.r ) };
        for ( std::size_t r = 0; r < rounds; ++r ) {
            if ( b.m == mode::remove_many ) {
                roaring_bitmap_remove_many( cur.r, b.d->doomed[ r ]->size(), b.d->doomed[ r ]->data() );
            } else {
                roaring_bitmap_andnot_inplace( cur.r, s.doomed[ r ]->r );
            }
            if constexpr ( Optimize ) {
                roaring_bitmap_run_optimize( cur.r );
            }
            if ( b.m == mode::remove_and ) {
                roaring_bitmap_and_inplace( cur.r, s.filters[ r ]->r );
            }
            if ( b.m == mode::remove_and_many ) {
                croaring_handle const m{ roaring_bitmap_and( cur.r, s.filters[ 0 ]->r ) };
                for ( std::size_t k = 1; k < s.filters.size(); ++k ) {
                    roaring_bitmap_and_inplace( m.r, s.filters[ k ]->r );
                }
                checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( m.r ) );
            }
        }
        checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( cur.r ) );
        if ( bytes != nullptr ) {
            *bytes = roaring_bitmap_portable_size_in_bytes( cur.r );
        }
        return checksum;
    }

    template <bool Optimize>
    static void run_arm( band const & b ) {
        auto const name = "kernel/" + std::string( Arm::label() ) + ( Optimize ? "-opt" : "" ) + b.op_name + "/" + b.shape;
        Entry e;
        e.name        = name;
        e.description = std::string( "CRoaring roaring_bitmap_t counterpart" ) + ( Optimize ? " with run_optimize after each deletion" : "" ) + ": " + b.description;
        e.setup       = [b, name]() -> void * {
            auto * const s = new state;
            s->base.r = Arm::create();
            roaring_bitmap_add_many( s->base.r, b.d->base->size(), b.d->base->data() );
            roaring_bitmap_run_optimize( s->base.r );
            for ( auto const & d : b.d->doomed ) {
                auto x = std::make_unique<croaring_handle>( Arm::create() );
                roaring_bitmap_add_many( x->r, d->size(), d->data() );
                roaring_bitmap_run_optimize( x->r );
                s->doomed.push_back( std::move( x ) );
            }
            for ( auto const & ranges : b.d->filters ) {
                auto f = std::make_unique<croaring_handle>( Arm::create() );
                for ( auto const [first, last] : ranges ) {
                    roaring_bitmap_add_range_closed( f->r, first, last );
                }
                roaring_bitmap_run_optimize( f->r );
                s->filters.push_back( std::move( f ) );
            }
            s->after.r = Arm::copy( s->base.r );
            for ( auto const & d : s->doomed ) {
                roaring_bitmap_andnot_inplace( s->after.r, d->r );
                if constexpr ( Optimize ) {
                    roaring_bitmap_run_optimize( s->after.r );
                }
            }
            std::size_t bytes = 0;
            auto const checksum = pipeline<Optimize>( *s, b, &bytes );
            printf( "#bytes\t%s\t%zu\tchecksum=%lld\n", name.c_str(), bytes, static_cast<long long>( checksum ) );
            return s;
        };
        e.run            = [b]( void * sv ) -> int64_t { return pipeline<Optimize>( *static_cast<state *>( sv ), b, nullptr ); };
        e.teardown       = []( void * sv ) { delete static_cast<state *>( sv ); };
        e.inner_reps     = 10;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }

    static void run( band const & b ) {
        run_arm<false>( b );
        run_arm<true>( b );
    }
};

static void register_keep_runs_rounds() {
    struct shape_entry { char const * name; std::optional<shape> s; };
    struct mode_entry { char const * op; mode m; char const * what; };
    for ( auto const & [name, s] : { shape_entry{ "singles", shape::singles }, shape_entry{ "ranges", shape::ranges }, shape_entry{ "dense_chunks", shape::dense_chunks }, shape_entry{ "mixed", std::nullopt } } ) {
        auto const d = make_data( s );
        for ( auto const & [op, m, what] : { mode_entry{ "KeepRunsRemove", mode::remove, "batch deletion (-=)" },
                                              mode_entry{ "KeepRunsRemoveMany", mode::remove_many, "batch deletion (remove_many of the sorted doomed ids)" },
                                              mode_entry{ "KeepRunsRemoveAnd", mode::remove_and, "batch deletion, then &= a run-heavy filter" },
                                              mode_entry{ "KeepRunsRemoveAndMany", mode::remove_and_many, "batch deletion, then the intersection with four run-heavy filters" },
                                              mode_entry{ "KeepRunsAndMany", mode::and_many_only, "the intersection with four run-heavy filters of the bitmap four rounds of batch deletion leave (built before the timing, in each arm's own container forms)" } } ) {
            band b;
            b.op_name = op;
            b.shape = name;
            b.m = m;
            b.d = d;
            b.description = std::string( "a run-heavy bitmap of about a million ids, four rounds of " ) + what + "; doomed sets: " + name + ".";
            arms::for_each_frsr<frsr_registrar>( b );
            arms::for_each_croaring<cpp_registrar>( b );
            if ( m != mode::remove_many ) {
                // The same pipeline with the runs kept where an array is taken out of a run container (remove_many keeps them anyway).
                auto twin{ b };
                twin.op_name += "KeepingRuns";
                twin.keeping_runs = true;
                twin.description += " The deletion keeps the runs (subtract_keeping_runs), where the plain cell gives the reference's form.";
                arms::for_each_frsr<frsr_registrar>( twin );
            }
        }
    }
}

} // namespace keep_runs

// ---- many small arrays subtracted in place from a run-shaped bitmap ------------------------------------------
// A bitmap of chunks that are a few hundred runs each (run containers) from which thousands of small arrays are
// taken out one after another in place, every array of a few tens of values, all of them inside the runs of one
// chunk (arrays take their values at random, so a later array can name a value an earlier one already took out).
// In the reference's form the first array turns a run container into a bitset (or into
// an array, when the runs hold fewer values than an array can) and the later arrays clear bits of that; keeping the
// runs rebuilds the run list for every array. The cell is the cost per subtracted array, the copy of the bitmap
// every timed run starts from included. The KeepingRuns cell of the frsr arms takes the arrays out through
// subtract_keeping_runs.
namespace small_subtractions {

constexpr std::uint32_t chunk_count       = 16;
constexpr std::uint32_t runs_per_chunk    = 300;
constexpr std::uint32_t run_stride        = 200;
constexpr std::uint32_t subtraction_count = 2'000;
constexpr std::uint32_t values_per_array  = 40;

struct data {
    shared_values32 base;
    std::vector<shared_values32> arrays;
};

[[nodiscard]] static std::shared_ptr<data const> make_data( std::uint32_t const run_length ) {
    std::mt19937_64 rng{ 0x5A117U + run_length };
    values32 base;
    for ( std::uint32_t chunk{ 0 }; chunk < chunk_count; ++chunk ) {
        for ( std::uint32_t run{ 0 }; run < runs_per_chunk; ++run ) {
            for ( std::uint32_t i{ 0 }; i < run_length; ++i ) {
                base.push_back( ( chunk << 16 ) + run * run_stride + i );
            }
        }
    }
    auto result{ std::make_shared<data>() };
    result->base = share( std::move( base ) );
    for ( std::uint32_t k{ 0 }; k < subtraction_count; ++k ) {
        values32 array;
        auto const chunk{ k % chunk_count };
        while ( array.size() < values_per_array ) {
            auto const run{ static_cast<std::uint32_t>( rng() % runs_per_chunk ) };
            auto const offset{ static_cast<std::uint32_t>( rng() % run_length ) };
            array.push_back( ( chunk << 16 ) + run * run_stride + offset );
            std::ranges::sort( array );
            array.erase( std::unique( array.begin(), array.end() ), array.end() );
        }
        result->arrays.push_back( share( std::move( array ) ) );
    }
    return result;
}

template <class Arm>
struct frsr_registrar {
    using Bitmap = typename Arm::bitmap;
    struct state {
        Bitmap base;
        std::vector<Bitmap> arrays;
    };

    static void run( std::shared_ptr<data const> const & d, std::string const & shape, bool const keeping_runs ) {
        Entry e;
        std::string const band_name{
            keeping_runs
                ? "RunManySmallSubtractionsKeepingRuns/"
                : "RunManySmallSubtractions/"
        };
        std::string const how{ keeping_runs ? "subtract_keeping_runs" : "operator-=" };
        e.name        = "kernel/" + std::string( Arm::label() ) + band_name + shape;
        e.description = "frsr::roaring::bitmap<uint32_t>: " + std::to_string( subtraction_count ) + " arrays of " + std::to_string( values_per_array ) +
            " values subtracted in place, one after another, from a bitmap of " + std::to_string( chunk_count ) + " run containers (" + shape + "), with " +
            how + ". Cost per array.";
        e.setup       = [d]() -> void * {
            auto * const s{ new state };
            s->base.add_many( *d->base );
            s->base.optimize();
            for ( auto const & array : d->arrays ) {
                Bitmap a;
                a.add_many( *array );
                s->arrays.push_back( std::move( a ) );
            }
            return s;
        };
        e.run = [keeping_runs]( void * sv ) -> int64_t {
            auto const & s{ *static_cast<state *>( sv ) };
            Bitmap cur{ s.base };
            for ( auto const & array : s.arrays ) {
                if ( keeping_runs ) {
                    subtract_keeping_runs( cur, array );
                } else {
                    cur -= array;
                }
            }
            return static_cast<std::int64_t>( cur.size() );
        };
        e.teardown       = []( void * sv ) { delete static_cast<state *>( sv ); };
        e.ops_per_run    = subtraction_count;
        e.inner_reps     = 10;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};

template <class Arm>
struct cpp_registrar {
    struct state {
        croaring_handle base;
        std::vector<std::unique_ptr<croaring_handle>> arrays;
    };

    static void run( std::shared_ptr<data const> const & d, std::string const & shape, bool ) {
        Entry e;
        e.name        = "kernel/" + std::string( Arm::label() ) + "RunManySmallSubtractions/" + shape;
        e.description = std::string( "CRoaring roaring_bitmap_andnot_inplace() counterpart: " ) + std::to_string( subtraction_count ) + " arrays of " +
            std::to_string( values_per_array ) + " values subtracted one after another from a bitmap of " + std::to_string( chunk_count ) + " run containers (" + shape + "). Cost per array.";
        e.setup       = [d]() -> void * {
            auto * const s{ new state };
            s->base.r = Arm::create();
            roaring_bitmap_add_many( s->base.r, d->base->size(), d->base->data() );
            roaring_bitmap_run_optimize( s->base.r );
            for ( auto const & array : d->arrays ) {
                auto a{ std::make_unique<croaring_handle>( Arm::create() ) };
                roaring_bitmap_add_many( a->r, array->size(), array->data() );
                s->arrays.push_back( std::move( a ) );
            }
            return s;
        };
        e.run = []( void * sv ) -> int64_t {
            auto const & s{ *static_cast<state *>( sv ) };
            croaring_handle const cur{ Arm::copy( s.base.r ) };
            for ( auto const & array : s.arrays ) {
                roaring_bitmap_andnot_inplace( cur.r, array->r );
            }
            return static_cast<std::int64_t>( roaring_bitmap_get_cardinality( cur.r ) );
        };
        e.teardown       = []( void * sv ) { delete static_cast<state *>( sv ); };
        e.ops_per_run    = subtraction_count;
        e.inner_reps     = 10;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};

static void register_small_subtractions() {
    // 300 runs of 100 values hold 30000 values per chunk (a bitset in the reference's form); 300 runs of 8 hold 2400 (an array).
    for ( auto const run_length : { 100U, 8U } ) {
        auto const d{ make_data( run_length ) };
        auto const shape{ "runs=" + std::to_string( runs_per_chunk ) + "/run_length=" + std::to_string( run_length ) };
        arms::for_each_frsr<frsr_registrar>( d, shape, false );
        arms::for_each_frsr<frsr_registrar>( d, shape, true );
        arms::for_each_croaring<cpp_registrar>( d, shape, false );
    }
}

} // namespace small_subtractions

// ---- a bitset minus a run container, in place ------------------------------------------------------------------
// A bitmap of 16 chunks, every one a bitset, takes a bitmap of 16 run containers out of itself in place (`-=` against
// `roaring_bitmap_andnot_inplace`). The left side of an in-place difference has to be unshared for the clearing to
// happen in its own words, so every timed run copies the bitmap and adds one value per chunk (which clones the
// chunk's payload in both libraries) before it subtracts. The Control cells are the copy and the adds alone, to be set
// against the subtraction cells. Shapes: the result stays a bitset; the result is under the array limit, so every
// chunk becomes an array; the right side is about 500 short runs per chunk against a dense bitset.
// The BitsetAndRunInplace cells are the same bitmaps intersected in place (`&=` against `roaring_bitmap_and_inplace`) with a
// run container per chunk that covers most, a fourth or a fourteenth of it: the bits outside the runs are cleared where they
// lie, counted as they go when the runs cover half of the chunk or more, else counted once after.
namespace bitset_minus_run {

constexpr std::uint32_t chunk_count = 16;
constexpr std::uint32_t touched_low = 65'535;   // absent from both sides: the value each timed run adds per chunk

struct range {
    std::uint32_t first, last;
};

struct data {
    std::string name;
    std::size_t left_per_chunk;
    std::vector<range> runs;   // the right side's runs in every chunk
    bool intersect{ false };   // the right side is intersected with the left (&=), else taken out of it (-=)
};

[[nodiscard]] static std::string cell_name( data const & d, bool const control ) {
    return d.intersect ? ( control ? "BitsetAndRunInplaceControl/" : "BitsetAndRunInplace/" ) + d.name
                       : ( control ? "BitsetMinusRunInplaceControl/" : "BitsetMinusRunInplace/" ) + d.name;
}

template <class Sink>
static void fill_left( data const & d, Sink && add ) {
    std::mt19937_64 rng{ 0xB175E7U + d.left_per_chunk };
    for ( std::uint32_t chunk{ 0 }; chunk < chunk_count; ++chunk ) {
        std::vector<bool> taken( 65'536 );
        taken[ touched_low ] = true;
        for ( std::size_t placed{ 0 }; placed < d.left_per_chunk; ) {
            auto const low{ static_cast<std::uint32_t>( rng() & 0xFFFFU ) };
            if ( !taken[ low ] ) {
                taken[ low ] = true;
                add( ( chunk << 16 ) + low );
                ++placed;
            }
        }
    }
}

template <class Arm>
struct frsr_registrar {
    using Bitmap = typename Arm::bitmap;
    struct state {
        Bitmap left, right;
    };

    static void run( std::shared_ptr<data const> const & d, bool const control ) {
        Entry e;
        e.name        = "kernel/" + std::string( Arm::label() ) + cell_name( *d, control );
        e.description = "frsr::roaring::bitmap<uint32_t>: a copy of " + std::to_string( chunk_count ) + " bitset chunks with one value added per chunk" +
            ( control ? std::string{ "." } : std::string{ d->intersect ? ", then operator&= of " : ", then operator-= of " } + std::to_string( chunk_count ) + " run containers (" + d->name + ")." ) + " Cost per chunk.";
        e.setup       = [d]() -> void * {
            auto * const s{ new state };
            fill_left( *d, [ & ]( std::uint32_t const value ) { std::ignore = s->left.add( value ); } );
            s->left.optimize_keep_bitsets();
            for ( std::uint32_t chunk{ 0 }; chunk < chunk_count; ++chunk ) {
                for ( auto const [ first, last ] : d->runs ) {
                    s->right.add_closed_range( ( chunk << 16 ) + first, ( chunk << 16 ) + last );
                }
            }
            s->right.optimize();
            return s;
        };
        e.run = [control, d]( void * sv ) -> int64_t {
            auto const & s{ *static_cast<state *>( sv ) };
            Bitmap cur{ s.left };
            for ( std::uint32_t chunk{ 0 }; chunk < chunk_count; ++chunk ) {
                std::ignore = cur.add( ( chunk << 16 ) + touched_low );
            }
            if ( !control ) {
                if ( d->intersect ) { cur &= s.right; } else { cur -= s.right; }
            }
            return static_cast<std::int64_t>( cur.size() );
        };
        e.teardown       = []( void * sv ) { delete static_cast<state *>( sv ); };
        e.ops_per_run    = chunk_count;
        e.inner_reps     = 20;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};

template <class Arm>
struct cpp_registrar {
    struct state {
        croaring_handle left, right;
    };

    static void run( std::shared_ptr<data const> const & d, bool const control ) {
        Entry e;
        e.name        = "kernel/" + std::string( Arm::label() ) + cell_name( *d, control );
        e.description = "CRoaring counterpart: a copy of " + std::to_string( chunk_count ) + " bitset chunks with one value added per chunk" +
            ( control ? std::string{ "." } : std::string{ d->intersect ? ", then roaring_bitmap_and_inplace() of " : ", then roaring_bitmap_andnot_inplace() of " } + std::to_string( chunk_count ) + " run containers (" + d->name + ")." ) + " Cost per chunk.";
        e.setup       = [d]() -> void * {
            auto * const s{ new state };
            s->left.r  = Arm::create();
            s->right.r = Arm::create();
            fill_left( *d, [ & ]( std::uint32_t const value ) { roaring_bitmap_add( s->left.r, value ); } );
            roaring_bitmap_run_optimize( s->left.r );
            for ( std::uint32_t chunk{ 0 }; chunk < chunk_count; ++chunk ) {
                for ( auto const [ first, last ] : d->runs ) {
                    roaring_bitmap_add_range_closed( s->right.r, ( chunk << 16 ) + first, ( chunk << 16 ) + last );
                }
            }
            roaring_bitmap_run_optimize( s->right.r );
            return s;
        };
        e.run = [control, d]( void * sv ) -> int64_t {
            auto const & s{ *static_cast<state *>( sv ) };
            croaring_handle const cur{ Arm::copy( s.left.r ) };
            for ( std::uint32_t chunk{ 0 }; chunk < chunk_count; ++chunk ) {
                roaring_bitmap_add( cur.r, ( chunk << 16 ) + touched_low );
            }
            if ( !control ) {
                if ( d->intersect ) { roaring_bitmap_and_inplace( cur.r, s.right.r ); } else { roaring_bitmap_andnot_inplace( cur.r, s.right.r ); }
            }
            return static_cast<std::int64_t>( roaring_bitmap_get_cardinality( cur.r ) );
        };
        e.teardown       = []( void * sv ) { delete static_cast<state *>( sv ); };
        e.ops_per_run    = chunk_count;
        e.inner_reps     = 20;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};

static void register_bitset_minus_run() {
    std::vector<std::shared_ptr<data const>> shapes;
    shapes.push_back( std::make_shared<data const>( data{ "result=bitset", 40'000, { { 1'000, 2'999 }, { 20'000, 23'999 }, { 50'000, 50'999 } } } ) );
    shapes.push_back( std::make_shared<data const>( data{ "result=array", 8'000, { { 0, 40'000 } } } ) );
    {
        data many{ "runs=500", 60'000, {} };
        for ( std::uint32_t run{ 0 }; run < 500; ++run ) {
            many.runs.push_back( { run * 128U, run * 128U + 7U } );
        }
        shapes.push_back( std::make_shared<data const>( std::move( many ) ) );
    }
    {
        // The runs of the intersection cells: one long one that leaves a tenth of the chunk out, a few hundred short ones that cover a fourth,
        // and a hundred that cover a fourteenth (still more than an array can hold).
        data most{ "covered=90%", 60'000, { { 3'000, 61'999 } }, true };
        data fourth{ "covered=25%", 60'000, {}, true };
        for ( std::uint32_t run{ 0 }; run < 500; ++run ) { fourth.runs.push_back( { run * 128U, run * 128U + 31U } ); }
        data fourteenth{ "covered=7%", 60'000, {}, true };
        for ( std::uint32_t run{ 0 }; run < 100; ++run ) { fourteenth.runs.push_back( { run * 640U, run * 640U + 47U } ); }
        for ( auto * const d : { &most, &fourth, &fourteenth } ) { shapes.push_back( std::make_shared<data const>( std::move( *d ) ) ); }
    }
    for ( auto const & d : shapes ) {
        for ( auto const control : { false, true } ) {
            arms::for_each_frsr<frsr_registrar>( d, control );
            arms::for_each_croaring<cpp_registrar>( d, control );
        }
    }
}

} // namespace bitset_minus_run

// ---- a lazy union that converts: the accumulator chunk becomes a bitset at its first fold ---------------------
// N operands folded into an accumulator one after another with the conversion on (the shape of the reference's
// roaring_bitmap_lazy_or_inplace( acc, operand, true ) followed by roaring_bitmap_repair_after_lazy), then the finish.
// The first fold into the empty accumulator brings its chunks as they are, so they are the accumulator's kinds: a run
// accumulator and run operands; a run accumulator and array operands; an array accumulator and run operands; and
// thousands of chunks with a few values each (small arrays, which merge in place). Cost per operand chunk.
namespace lazy_conversion {

enum class chunk_kind { run, array };

struct data {
    std::string name;
    chunk_kind accumulator, operand;
    std::uint32_t chunks;
    std::size_t operands;
    std::uint32_t array_values;   // per array chunk of an operand; the accumulator takes twice as many
};

// One source, chunk by chunk (index 0 is the accumulator, the rest are operands): runs of a few hundred or a thousand
// values at positions that differ per source, or random values.
template <class AddRange, class AddValue>
static void fill_source( data const & d, std::size_t const index, AddRange && add_range, AddValue && add_value ) {
    auto const kind{ index == 0 ? d.accumulator : d.operand };
    std::mt19937_64 rng{ 0x1A2FU * ( index + 1 ) };
    for ( std::uint32_t chunk{ 0 }; chunk < d.chunks; ++chunk ) {
        auto const base{ chunk << 16 };
        if ( kind == chunk_kind::run ) {
            auto const runs{ index == 0 ? 8U : 4U };
            auto const length{ index == 0 ? 512U : 1'024U };
            for ( std::uint32_t run{ 0 }; run < runs; ++run ) {
                auto const first{ static_cast<std::uint32_t>( ( index * 4'099U + run * 16'411U + chunk * 131U ) % ( 65'536U - length ) ) };
                add_range( base + first, base + first + length - 1 );
            }
        } else {
            auto const count{ index == 0 ? 2U * d.array_values : d.array_values };
            for ( std::uint32_t i{ 0 }; i < count; ++i ) {
                add_value( base + static_cast<std::uint32_t>( rng() & 0xFFFFU ) );
            }
        }
    }
}

template <class Arm>
struct frsr_registrar {
    using Bitmap = typename Arm::bitmap;
    struct state {
        std::vector<Bitmap> sources;
    };

    static void run( std::shared_ptr<data const> const & d ) {
        Entry e;
        e.name        = "kernel/" + std::string( Arm::label() ) + "LazyUnionConversion/" + d->name;
        e.description = "frsr lazy union with the bitset conversion (bulk_or_intermediate, then bulk_or_finish_keep_bitsets) of " +
            std::to_string( d->operands ) + " operands into the chunks of the first source (" + d->name + "). Cost per operand chunk.";
        e.setup       = [d]() -> void * {
            auto * const s{ new state };
            s->sources.resize( 1 + d->operands );
            for ( std::size_t index{ 0 }; index < s->sources.size(); ++index ) {
                auto & source{ s->sources[ index ] };
                fill_source( *d, index,
                    [ & ]( std::uint32_t const first, std::uint32_t const last ) { source.add_closed_range( first, last ); },
                    [ & ]( std::uint32_t const value ) { std::ignore = source.add( value ); } );
                source.optimize_keep_bitsets();
            }
            return s;
        };
        e.run = []( void * sv ) -> int64_t {
            auto const & s{ *static_cast<state *>( sv ) };
            Bitmap acc;
            for ( auto const & source : s.sources ) {
                acc.bulk_or_intermediate( source, frsr::roaring::lazy_union_conversion::bitset );
            }
            acc.bulk_or_finish_keep_bitsets();
            return static_cast<std::int64_t>( acc.size() );
        };
        e.teardown       = []( void * sv ) { delete static_cast<state *>( sv ); };
        e.ops_per_run    = static_cast<std::int64_t>( ( 1 + d->operands ) * d->chunks );
        e.inner_reps     = d->chunks > 1'000 ? 5 : 20;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};

template <class Arm>
struct cpp_registrar {
    struct state {
        std::vector<std::unique_ptr<croaring_handle>> sources;
    };

    static void run( std::shared_ptr<data const> const & d ) {
        Entry e;
        e.name        = "kernel/" + std::string( Arm::label() ) + "LazyUnionConversion/" + d->name;
        e.description = "CRoaring lazy union (roaring_bitmap_lazy_or_inplace with bitsetconversion, then roaring_bitmap_repair_after_lazy) of " +
            std::to_string( d->operands ) + " operands into the chunks of the first source (" + d->name + "). Cost per operand chunk.";
        e.setup       = [d]() -> void * {
            auto * const s{ new state };
            for ( std::size_t index{ 0 }; index <= d->operands; ++index ) {
                auto source{ std::make_unique<croaring_handle>( Arm::create() ) };
                fill_source( *d, index,
                    [ & ]( std::uint32_t const first, std::uint32_t const last ) { roaring_bitmap_add_range_closed( source->r, first, last ); },
                    [ & ]( std::uint32_t const value ) { roaring_bitmap_add( source->r, value ); } );
                roaring_bitmap_run_optimize( source->r );
                s->sources.push_back( std::move( source ) );
            }
            return s;
        };
        e.run = []( void * sv ) -> int64_t {
            auto const & s{ *static_cast<state *>( sv ) };
            croaring_handle const acc{ Arm::create() };
            for ( auto const & source : s.sources ) {
                roaring_bitmap_lazy_or_inplace( acc.r, source->r, true );
            }
            roaring_bitmap_repair_after_lazy( acc.r );
            return static_cast<std::int64_t>( roaring_bitmap_get_cardinality( acc.r ) );
        };
        e.teardown       = []( void * sv ) { delete static_cast<state *>( sv ); };
        e.ops_per_run    = static_cast<std::int64_t>( ( 1 + d->operands ) * d->chunks );
        e.inner_reps     = d->chunks > 1'000 ? 5 : 20;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};

static void register_lazy_conversion() {
    constexpr std::uint32_t chunks{ 64 };
    struct combination {
        char const * name;
        chunk_kind accumulator, operand;
    };
    for ( auto const [ name, accumulator, operand ] : {
        combination{ "acc=run/operands=run",   chunk_kind::run,   chunk_kind::run   },
        combination{ "acc=run/operands=array", chunk_kind::run,   chunk_kind::array },
        combination{ "acc=array/operands=run", chunk_kind::array, chunk_kind::run   },
    } ) {
        for ( auto const operands : { std::size_t{ 2 }, std::size_t{ 8 }, std::size_t{ 64 } } ) {
            auto const d{ std::make_shared<data const>( data{ std::string( name ) + "/n=" + std::to_string( operands ), accumulator, operand, chunks, operands, 200 } ) };
            arms::for_each_frsr<frsr_registrar>( d );
            arms::for_each_croaring<cpp_registrar>( d );
        }
    }
    auto const sparse{ std::make_shared<data const>( data{ "sparse/chunks=4096/n=8", chunk_kind::array, chunk_kind::array, 4'096, 8, 2 } ) };
    arms::for_each_frsr<frsr_registrar>( sparse );
    arms::for_each_croaring<cpp_registrar>( sparse );
}

} // namespace lazy_conversion

// ---- optimize: settling every chunk in its smallest form ---------------------------------------------------------
// optimize_keep_bitsets() / optimize() against roaring_bitmap_run_optimize over 64 chunks of one shape. Both arms
// load the same portable bytes, built by CRoaring through single adds, ranges and run_optimize, so every chunk
// starts as the same kind in both. The bands:
//   OptimizeStay/<shape>        the call on a bitmap it has already settled (runs, arrays, bitsets, or the three in
//                               turn): every chunk keeps its kind
//   OptimizeStayShrink/<shape>  the same followed by the footprint trim (shrink_to_fit), as CRoaring's own
//                               microbenchmark finishes a bitmap
//   OptimizeConvert/<shape>     the call on a freshly loaded bitmap whose every chunk changes kind (arrays and
//                               bitsets of a few runs into runs, runs holding scattered values into an array or a
//                               bitset); the load is outside the timing
// The shipped call is optimize_keep_bitsets() (CRoaring's run_optimize analog, /call=keep_bitsets); optimize(),
// which also remakes the array/bitset choice, is the /call=optimize cell. CRoaring has the one call for both cells.
namespace optimize_bands {

constexpr std::uint32_t chunk_count = 64;

using bytes_t = std::vector<char>;

enum class shape : std::uint8_t { runs, arrays, bitsets, mixed, array_to_run, bitset_to_run, run_to_array, run_to_bitset };

[[nodiscard]] static char const * name_of( shape const s ) {
    switch ( s ) {
        case shape::runs         : return "runs";
        case shape::arrays       : return "arrays";
        case shape::bitsets      : return "bitsets";
        case shape::mixed        : return "mixed";
        case shape::array_to_run : return "array_to_run";
        case shape::bitset_to_run: return "bitset_to_run";
        case shape::run_to_array : return "run_to_array";
        case shape::run_to_bitset: return "run_to_bitset";
    }
    return "";
}

// The ranges of one chunk of `s` at `base`, which become run chunks through run_optimize.
static void add_ranges( roaring_bitmap_t * const r, std::mt19937_64 & rng, std::uint32_t const base, shape const s ) {
    switch ( s ) {
        case shape::runs:
            // six runs of about two thousand ids
            for ( std::uint32_t k = 0, start = 0; k < 6; ++k ) {
                auto const length = 1500U + static_cast<std::uint32_t>( rng() % 1000 );
                roaring_bitmap_add_range_closed( r, base + start, base + start + length - 1U );
                start += length + 6000U + static_cast<std::uint32_t>( rng() % 3000 );
            }
            break;
        case shape::run_to_array : roaring_bitmap_add_range_closed( r, base, base + 99U ); break;
        case shape::run_to_bitset: roaring_bitmap_add_range_closed( r, base, base + 29999U ); break;
        default: break;
    }
}

// The single values of one chunk of `s` at `base`, added after run_optimize: a run chunk keeps its kind under them,
// which is how the run_to_* chunks get more runs than they are worth.
static void add_values( roaring_bitmap_t * const r, std::mt19937_64 & rng, std::uint32_t const base, shape const s ) {
    auto const scatter = [ & ]( std::uint32_t const count, std::uint32_t const first, std::uint32_t const last ) {
        for ( std::uint32_t k = 0; k < count; ++k ) {
            roaring_bitmap_add( r, base + first + static_cast<std::uint32_t>( rng() % ( last - first + 1U ) ) );
        }
    };
    auto const runs_of = [ & ]( std::uint32_t const runs, std::uint32_t const length, std::uint32_t const gap ) {
        for ( std::uint32_t k = 0; k < runs; ++k ) {
            for ( std::uint32_t i = 0; i < length; ++i ) {
                roaring_bitmap_add( r, base + k * ( length + gap ) + i );
            }
        }
    };
    switch ( s ) {
        case shape::arrays       : scatter( 1500, 0, 65535 ); break;
        case shape::bitsets      : scatter( 30000, 0, 65535 ); break;
        case shape::array_to_run : runs_of( 20, 50, 1000 ); break;
        case shape::bitset_to_run: runs_of( 10, 3000, 3000 ); break;
        case shape::run_to_array : scatter( 1500, 200, 65535 ); break;
        case shape::run_to_bitset:
            scatter( 5000, 30001, 65535 );
            for ( std::uint32_t k = 0; k < 3000; ++k ) {
                roaring_bitmap_remove( r, base + static_cast<std::uint32_t>( rng() % 30000 ) );
            }
            break;
        default: break;
    }
}

[[nodiscard]] static std::shared_ptr<bytes_t const> make_bytes( shape const s ) {
    std::mt19937_64 rng{ 20261103U + static_cast<unsigned>( s ) };
    croaring_handle const h{ roaring_bitmap_create() };
    auto const of_chunk = [ s ]( std::uint32_t const c ) { return s != shape::mixed ? s : std::array{ shape::runs, shape::arrays, shape::bitsets }[ c % 3 ]; };
    for ( std::uint32_t c = 0; c < chunk_count; ++c ) {
        add_ranges( h.r, rng, c << 16, of_chunk( c ) );
    }
    roaring_bitmap_run_optimize( h.r );
    for ( std::uint32_t c = 0; c < chunk_count; ++c ) {
        add_values( h.r, rng, c << 16, of_chunk( c ) );
    }
    auto out = std::make_shared<bytes_t>( roaring_bitmap_portable_size_in_bytes( h.r ) );
    roaring_bitmap_portable_serialize( h.r, out->data() );
    return out;
}

enum class mode : std::uint8_t { stay, stay_shrink, convert };

struct band {
    char const * op_name;
    mode m;
    shape s;
    std::shared_ptr<bytes_t const> bytes;
};

template <class Arm>
struct frsr_registrar {
    using Bitmap = typename Arm::bitmap;

    [[nodiscard]] static Bitmap load( bytes_t const & bytes ) {
        auto loaded = Bitmap::portable_deserialize( std::as_bytes( std::span{ bytes } ) );
        return std::move( *loaded );
    }

    static void settle( Bitmap & bitmap, bool const keep_bitsets ) {
        if ( keep_bitsets ) {
            bitmap.optimize_keep_bitsets();
        } else {
            bitmap.optimize();
        }
    }

    static void run( band const & b ) {
        for ( bool const keep_bitsets : { true, false } ) {
            Entry e;
            e.name = "kernel/" + std::string( Arm::label() ) + b.op_name + "/" + name_of( b.s ) + ( keep_bitsets ? "/call=keep_bitsets" : "/call=optimize" );
            e.description = std::string( "frsr::roaring::bitmap<uint32_t>: " ) + ( keep_bitsets ? "optimize_keep_bitsets()" : "optimize()" ) + " over 64 chunks of shape " + name_of( b.s ) + ".";
            e.setup = [b, keep_bitsets]() -> void * {
                auto * const s = new Bitmap( load( *b.bytes ) );
                if ( b.m != mode::convert ) {
                    settle( *s, keep_bitsets );
                }
                return s;
            };
            e.run = [b, keep_bitsets]( void * sv ) -> int64_t {
                auto & bitmap = *static_cast<Bitmap *>( sv );
                settle( bitmap, keep_bitsets );
                if ( b.m == mode::stay_shrink ) {
                    std::ignore = bitmap.shrink_to_fit();
                }
                return static_cast<int64_t>( bitmap.size() );
            };
            e.teardown = []( void * sv ) { delete static_cast<Bitmap *>( sv ); };
            e.ops_per_run = chunk_count;
            e.inner_reps = 10;
            e.reusable_state = b.m != mode::convert;
            g_benchmarks.push_back( std::move( e ) );
        }
    }
};

template <class Arm>
struct cpp_registrar {
    [[nodiscard]] static roaring_bitmap_t * load( bytes_t const & bytes ) {
        auto * const r = roaring_bitmap_portable_deserialize_safe( bytes.data(), bytes.size() );
        roaring_bitmap_set_copy_on_write( r, Arm::cow );
        return r;
    }

    static void run( band const & b ) {
        for ( bool const keep_bitsets : { true, false } ) {
            Entry e;
            e.name = "kernel/" + std::string( Arm::label() ) + b.op_name + "/" + name_of( b.s ) + ( keep_bitsets ? "/call=keep_bitsets" : "/call=optimize" );
            e.description = std::string( "CRoaring roaring_bitmap_run_optimize over 64 chunks of shape " ) + name_of( b.s ) + ".";
            e.setup = [b]() -> void * {
                auto * const r = load( *b.bytes );
                if ( b.m != mode::convert ) {
                    roaring_bitmap_run_optimize( r );
                }
                return new croaring_handle( r );
            };
            e.run = [b]( void * sv ) -> int64_t {
                auto * const r = static_cast<croaring_handle *>( sv )->r;
                roaring_bitmap_run_optimize( r );
                if ( b.m == mode::stay_shrink ) {
                    std::ignore = roaring_bitmap_shrink_to_fit( r );
                }
                return static_cast<int64_t>( roaring_bitmap_get_cardinality( r ) );
            };
            e.teardown = []( void * sv ) { delete static_cast<croaring_handle *>( sv ); };
            e.ops_per_run = chunk_count;
            e.inner_reps = 10;
            e.reusable_state = b.m != mode::convert;
            g_benchmarks.push_back( std::move( e ) );
        }
    }
};

static void register_optimize_bands() {
    struct mode_entry { char const * op; mode m; std::array<shape, 4> shapes; };
    for ( auto const & [op, m, shapes] : { mode_entry{ "OptimizeStay", mode::stay, { shape::runs, shape::arrays, shape::bitsets, shape::mixed } },
                                           mode_entry{ "OptimizeStayShrink", mode::stay_shrink, { shape::runs, shape::arrays, shape::bitsets, shape::mixed } },
                                           mode_entry{ "OptimizeConvert", mode::convert, { shape::array_to_run, shape::bitset_to_run, shape::run_to_array, shape::run_to_bitset } } } ) {
        for ( auto const s : shapes ) {
            band const b{ op, m, s, make_bytes( s ) };
            arms::for_each_frsr<frsr_registrar>( b );
            arms::for_each_croaring<cpp_registrar>( b );
        }
    }
}

} // namespace optimize_bands

// ---- portable deserialization of run-heavy bitmaps ----------------------------------------------------------------
// Both arms load the same portable bytes, written by CRoaring from bitmaps whose every chunk is a run container, and
// both end holding one run container per chunk. One op is one load of the whole buffer and the release of what it
// built, the way the PortableDeserialize cells count it. The shapes differ in how many runs a chunk carries:
//   few_long          4 runs of 8192 values
//   medium            200 runs of 64 values
//   many_short        2000 runs of 8 values (a run container stays one up to 2047 runs when it is built by ranges)
//   scattered_singles about 5000 runs, mostly single values: one short range, run-optimized, then values added to the
//                     run container, which keeps its kind however many runs they make (as in the OptimizeConvert cells)
// and the buffer carries 1, 64 or 512 chunks.
namespace deserialize_runs {

using bytes_t = std::vector<char>;

struct shape {
    char const * name;
    std::uint32_t runs;
    std::uint32_t length;
    std::uint32_t gap;
    std::uint32_t singles;   // values scattered over the chunk after the ranges are run-optimized
};

inline constexpr std::array<shape, 4> shapes{ { { "few_long", 4, 8192, 8192, 0 },
                                                { "medium", 200, 64, 192, 0 },
                                                { "many_short", 2000, 8, 24, 0 },
                                                { "scattered_singles", 1, 100, 0, 5000 } } };
inline constexpr std::array<std::uint32_t, 3> chunk_counts{ 1, 64, 512 };

struct band {
    shape s;
    std::uint32_t chunks;
    std::uint64_t cardinality;
    std::shared_ptr<bytes_t const> bytes;
};

[[nodiscard]] static band make_band( shape const & s, std::uint32_t const chunks ) {
    croaring_handle const h{ roaring_bitmap_create() };
    for ( std::uint32_t c = 0; c < chunks; ++c ) {
        for ( std::uint32_t k = 0; k < s.runs; ++k ) {
            auto const first = ( c << 16 ) + k * ( s.length + s.gap );
            roaring_bitmap_add_range_closed( h.r, first, first + s.length - 1U );
        }
    }
    if ( s.singles != 0 ) {
        roaring_bitmap_run_optimize( h.r );
        std::mt19937_64 rng{ 20261208U };
        for ( std::uint32_t c = 0; c < chunks; ++c ) {
            for ( std::uint32_t k = 0; k < s.singles; ++k ) {
                roaring_bitmap_add( h.r, ( c << 16 ) + 200U + static_cast<std::uint32_t>( rng() % 65336U ) );
            }
        }
    }
    auto out = std::make_shared<bytes_t>( roaring_bitmap_portable_size_in_bytes( h.r ) );
    roaring_bitmap_portable_serialize( h.r, out->data() );
    return { s, chunks, roaring_bitmap_get_cardinality( h.r ), std::move( out ) };
}

[[nodiscard]] static std::string entry_name( char const * const label, band const & b ) {
    return "kernel/" + std::string( label ) + "PortableDeserializeRuns/" + b.s.name + "/chunks=" + std::to_string( b.chunks );
}

// Enough repetitions for a sample to span many clock ticks however small the buffer is.
[[nodiscard]] static std::int64_t reps_of( band const & b ) { return std::max<std::int64_t>( 3, 4096 / b.chunks ); }

template <class Arm>
struct frsr_registrar {
    using Bitmap = typename Arm::bitmap;

    static void run( band const & b ) {
        Entry e;
        e.name        = entry_name( Arm::label(), b );
        e.description = "frsr::roaring::bitmap<uint32_t>::portable_deserialize() of a buffer of run containers.";
        e.setup = [b]() -> void * {
            auto const check = Bitmap::portable_deserialize( std::as_bytes( std::span{ *b.bytes } ) );
            if ( !check || check->size() != b.cardinality || check->statistics().run_containers != b.chunks ) {
                std::fprintf( stderr, "%s: the buffer does not load to the expected cardinality and run containers\n", entry_name( Arm::label(), b ).c_str() );
                std::abort();
            }
            return new std::shared_ptr<bytes_t const>( b.bytes );
        };
        e.run = []( void * sv ) -> int64_t {
            auto const & bytes = **static_cast<std::shared_ptr<bytes_t const> *>( sv );
            auto const loaded = Bitmap::portable_deserialize( std::as_bytes( std::span{ bytes } ) );
            return loaded ? static_cast<int64_t>( bytes.size() ) : -1;
        };
        e.teardown       = []( void * sv ) { delete static_cast<std::shared_ptr<bytes_t const> *>( sv ); };
        e.ops_per_run    = 1;
        e.inner_reps     = reps_of( b );
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};

template <class Arm>
struct cpp_registrar {
    static void run( band const & b ) {
        Entry e;
        e.name        = entry_name( Arm::label(), b );
        e.description = "CRoaring roaring_bitmap_portable_deserialize_safe() of a buffer of run containers, then the release of the result.";
        e.setup = [b]() -> void * {
            auto * const check = roaring_bitmap_portable_deserialize_safe( b.bytes->data(), b.bytes->size() );
            roaring_statistics_t stats{};
            if ( check != nullptr ) {
                roaring_bitmap_statistics( check, &stats );
            }
            if ( check == nullptr || roaring_bitmap_get_cardinality( check ) != b.cardinality || stats.n_run_containers != b.chunks ) {
                std::fprintf( stderr, "%s: the buffer does not load to the expected cardinality and run containers\n", entry_name( Arm::label(), b ).c_str() );
                std::abort();
            }
            roaring_bitmap_free( check );
            return new std::shared_ptr<bytes_t const>( b.bytes );
        };
        e.run = []( void * sv ) -> int64_t {
            auto const & bytes = **static_cast<std::shared_ptr<bytes_t const> *>( sv );
            auto * const r = roaring_bitmap_portable_deserialize_safe( bytes.data(), bytes.size() );
            if ( r == nullptr ) {
                return -1;
            }
            roaring_bitmap_set_copy_on_write( r, Arm::cow );
            roaring_bitmap_free( r );
            return static_cast<int64_t>( bytes.size() );
        };
        e.teardown       = []( void * sv ) { delete static_cast<std::shared_ptr<bytes_t const> *>( sv ); };
        e.ops_per_run    = 1;
        e.inner_reps     = reps_of( b );
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};

static void register_deserialize_runs() {
    for ( auto const & s : shapes ) {
        for ( auto const chunks : chunk_counts ) {
            band const b{ make_band( s, chunks ) };
            arms::for_each_frsr<frsr_registrar>( b );
            arms::for_each_croaring<cpp_registrar>( b );
        }
    }
}

} // namespace deserialize_runs

// ---- random-order contains --------------------------------------------------------------------------
struct probe_set {
    values64 stored;                  // sorted
    unsigned hit_percent{};
};

// 65536 probes in random order: `hit_percent` of them stored values, the rest values that are not
// (right after a stored one, in a different place of its chunk, or in the neighbouring chunk).
[[nodiscard]] static values64 make_probes( probe_set const & s, std::uint64_t const seed ) {
    std::mt19937_64 rng{ seed };
    auto const & stored = s.stored;
    // run_end[i]: index just past the run of consecutive stored values that contains stored[i], so the first
    // absent value at or after a stored one is found in one step however long the run is.
    std::vector<std::uint32_t> run_end( stored.size() );
    for ( std::size_t i = stored.size(); i-- > 0; ) {
        run_end[ i ] = ( i + 1 < stored.size() && stored[ i + 1 ] == stored[ i ] + 1 ) ? run_end[ i + 1 ] : static_cast<std::uint32_t>( i + 1 );
    }
    auto const absent_from = [&]( std::uint64_t const v ) {
        auto const it = std::ranges::lower_bound( stored, v );
        if ( it == stored.end() || *it != v ) { return v; }
        return stored[ run_end[ static_cast<std::size_t>( it - stored.begin() ) ] - 1 ] + 1;
    };
    values64 probes;
    probes.reserve( 65536 );
    for ( std::size_t i = 0; i < 65536; ++i ) {
        auto const x = stored[ rng() % stored.size() ];
        if ( rng() % 100 < s.hit_percent ) {
            probes.push_back( x );
        } else {
            switch ( i % 3 ) {
                case 0:  probes.push_back( absent_from( x + 1 ) ); break;
                case 1:  probes.push_back( absent_from( x + 32768 ) ); break;
                default: probes.push_back( absent_from( x + 65536 ) ); break;
            }
        }
    }
    std::ranges::shuffle( probes, rng );
    return probes;
}

template <class Arm>
struct frsr_contains_lib {
    using key = typename Arm::bitmap::key_type;
    using bitmap = typename Arm::bitmap;
    struct state { bitmap bm; };
    static std::string label() { return Arm::label(); }
    static void build( state & s, values64 const & values ) {
        std::vector<key> converted( values.begin(), values.end() );
        s.bm.add_many( converted );
        s.bm.optimize_keep_bitsets();
    }
    static bool contains( state const & s, std::uint64_t const v ) { return s.bm.contains( static_cast<key>( v ) ); }
};

template <class Arm>
struct croaring_contains_lib {
    using key = std::uint32_t;
    struct state { croaring_handle h; };
    static std::string label() { return Arm::label(); }
    static void build( state & s, values64 const & values ) {
        std::vector<std::uint32_t> converted( values.begin(), values.end() );
        s.h.r = Arm::create();
        roaring_bitmap_add_many( s.h.r, converted.size(), converted.data() );
        roaring_bitmap_run_optimize( s.h.r );
    }
    static bool contains( state const & s, std::uint64_t const v ) { return roaring_bitmap_contains( s.h.r, static_cast<std::uint32_t>( v ) ); }
};

struct cpp64_contains_lib {
    struct state { Roaring64Map m; };
    static std::string label() { return "cpp"; }
    static void build( state & s, values64 const & values ) {
        for ( auto const v : values ) { s.m.add( v ); }
        s.m.runOptimize();
    }
    static bool contains( state const & s, std::uint64_t const v ) { return s.m.contains( v ); }
};

struct r64_contains_lib {
    struct handle {
        roaring64_bitmap_t * r = roaring64_bitmap_create();
        handle() = default;
        handle( handle const & ) = delete;
        ~handle() { roaring64_bitmap_free( r ); }
    };
    using state = handle;
    static std::string label() { return "r64"; }
    static void build( state & s, values64 const & values ) {
        for ( auto const v : values ) { roaring64_bitmap_add( s.r, v ); }
        roaring64_bitmap_run_optimize( s.r );
    }
    static bool contains( state const & s, std::uint64_t const v ) { return roaring64_bitmap_contains( s.r, v ); }
};

constexpr std::size_t kContainsProbesPerRun = 1024;

template <class Lib>
struct contains_state {
    typename Lib::state lib;
    values64 probes;
    std::size_t position = 0;
};

// `make_values` builds the sorted stored values when the entry is first set up.
template <class Lib>
static void register_random_contains( std::string const & shape, unsigned const hit_percent, std::function<values64()> make_values ) {
    Entry e;
    e.name        = "synthetic/" + Lib::label() + "ContainsRandom/" + shape + "/hit=" + std::to_string( hit_percent );
    e.description = "contains() on probes taken in a random order from a precomputed permutation (a cache of the previous chunk cannot help), " +
        std::to_string( hit_percent ) + "% of them stored values; cost per probe.";
    e.setup = [make_values, hit_percent]() -> void * {
        auto * const s = new contains_state<Lib>;
        probe_set set;
        set.stored = make_values();
        set.hit_percent = hit_percent;
        Lib::build( s->lib, set.stored );
        s->probes = make_probes( set, 0x5eed + hit_percent );
        return s;
    };
    e.run = []( void * sv ) -> int64_t {
        auto * const s = static_cast<contains_state<Lib> *>( sv );
        std::int64_t checksum = 0;
        auto i = s->position;
        for ( std::size_t k = 0; k < kContainsProbesPerRun; ++k ) {
            checksum += Lib::contains( s->lib, s->probes[ i ] ) ? 1 : 0;
            i = ( i + 1 ) & 65535;
        }
        s->position = i;
        return checksum;
    };
    e.teardown       = []( void * sv ) { delete static_cast<contains_state<Lib> *>( sv ); };
    e.ops_per_run    = static_cast<std::int64_t>( kContainsProbesPerRun );
    e.inner_reps     = 20;
    e.reusable_state = true;
    g_benchmarks.push_back( std::move( e ) );
}

template <class Arm>
struct frsr32_contains_registrar {
    static void run( std::string const & shape, unsigned hit, std::function<values64()> const & make ) { register_random_contains<frsr_contains_lib<Arm>>( shape, hit, make ); }
};
template <class Arm>
struct cpp32_contains_registrar {
    static void run( std::string const & shape, unsigned hit, std::function<values64()> const & make ) { register_random_contains<croaring_contains_lib<Arm>>( shape, hit, make ); }
};
template <class Arm>
struct frsr64_contains_registrar {
    static void run( std::string const & shape, unsigned hit, std::function<values64()> const & make ) { register_random_contains<frsr_contains_lib<Arm>>( shape, hit, make ); }
};

static void register_random_contains_32( std::string const & shape, unsigned const hit, std::function<values64()> const & make ) {
    arms::for_each_frsr<frsr32_contains_registrar>( shape, hit, make );
    arms::for_each_croaring<cpp32_contains_registrar>( shape, hit, make );
}

static void register_random_contains_64( std::string const & shape, unsigned const hit, std::function<values64()> const & make ) {
    arms::for_each_frsr64<frsr64_contains_registrar>( shape, hit, make );
    register_random_contains<cpp64_contains_lib>( shape, hit, make );
    register_random_contains<r64_contains_lib>( shape, hit, make );
}

// Which container kind the chunks of a stored set hold.
enum class chunk_kind : std::uint8_t { arrays, bitsets, runs, mixed };

[[nodiscard]] static char const * kind_name( chunk_kind const k ) {
    switch ( k ) {
        case chunk_kind::arrays:  return "array";
        case chunk_kind::bitsets: return "bitset";
        case chunk_kind::runs:    return "run";
        case chunk_kind::mixed:   return "mixed";
    }
    return "?";
}

// `chunks` chunks whose keys are `chunk_stride` apart, in the given kind.
[[nodiscard]] static values64 make_kind_values( chunk_kind const kind, std::size_t const chunks, std::uint64_t const chunk_stride ) {
    std::mt19937_64 rng{ 0xC0DE + chunks };
    values64 values;
    for ( std::size_t c = 0; c < chunks; ++c ) {
        auto const base = ( static_cast<std::uint64_t>( c ) * chunk_stride ) << 16;
        auto const which = kind == chunk_kind::mixed ? static_cast<chunk_kind>( c % 3 ) : kind;
        switch ( which ) {
            case chunk_kind::arrays:  for ( auto const low : random_lows( rng, 64 ) )   { values.push_back( base + low ); } break;
            case chunk_kind::bitsets: for ( auto const low : random_lows( rng, 5000 ) ) { values.push_back( base + low ); } break;
            default: for ( std::uint32_t r = 0; r < 3; ++r ) { for ( std::uint32_t k = 0; k < 2000; ++k ) { values.push_back( base + r * 20000 + k ); } } break;
        }
    }
    return values;
}

static void register_random_contains_bands() {
    // count x step grid, like the ascending bands. 32-bit keys stop where count * step leaves the key space.
    for ( auto const count : { std::size_t{ 1'000 }, std::size_t{ 100'000 }, std::size_t{ 1'000'000 } } ) {
        for ( auto const step : { std::uint64_t{ 1 }, std::uint64_t{ 65'536 }, std::uint64_t{ 1 } << 32 } ) {
            for ( unsigned const hit : { 100U, 50U, 0U } ) {
                auto const make = [count, step]() { values64 v; v.reserve( count ); for ( std::size_t i = 0; i < count; ++i ) { v.push_back( i * step ); } return v; };
                std::string const shape = "bits=64/count=" + std::to_string( count ) + "/step=" + std::to_string( step );
                register_random_contains_64( shape, hit, make );
                if ( count * step < ( std::uint64_t{ 1 } << 32 ) ) {
                    register_random_contains_32( "bits=32/count=" + std::to_string( count ) + "/step=" + std::to_string( step ), hit, make );
                }
            }
        }
    }
    // container kind x chunk count (below and above the 512-chunk index threshold), half of the probes hitting.
    for ( auto const kind : { chunk_kind::arrays, chunk_kind::bitsets, chunk_kind::runs, chunk_kind::mixed } ) {
        for ( auto const chunks : { std::size_t{ 128 }, std::size_t{ 2048 } } ) {
            auto const make32 = [kind, chunks]() { return make_kind_values( kind, chunks, 1 ); };
            register_random_contains_32( std::string( "bits=32/kind=" ) + kind_name( kind ) + "/chunks=" + std::to_string( chunks ) + "/stride=1", 50, make32 );
            for ( auto const stride : { std::uint64_t{ 1 }, std::uint64_t{ 1 } << 16 } ) {
                auto const make64 = [kind, chunks, stride]() { return make_kind_values( kind, chunks, stride ); };
                register_random_contains_64( std::string( "bits=64/kind=" ) + kind_name( kind ) + "/chunks=" + std::to_string( chunks ) + "/stride=" + std::to_string( stride ), 50, make64 );
            }
        }
    }
}

// ---- B8: the largest and the smallest value of a bitmap whose last (first) chunk holds each container kind -------
// The bitmap is a few array chunks followed (preceded) by the chunk under test, so the chunk walk is part of the
// cost. The small bitset is a frsr shape the reference never holds (its removals turn a bitset with few values
// back into an array), so its reference arm reads the same values from an array.
static void register_back_front() {
    struct shape {
        char const * name;
        char const * description;
        values32 chunk;     // the low 16 bits of the chunk under test
        values32 fill;      // frsr only: the chunk is built from these and reduced to `chunk` by removals
    };
    std::mt19937_64 rng{ 0xBAC4 };
    std::vector<shape> shapes;
    {
        values32 array;
        for ( auto const low : random_lows( rng, 4000 ) ) { array.push_back( low ); }
        shapes.push_back( { "array_4000", "an array container of 4000 values", std::move( array ), {} } );
    }
    {
        values32 dense;
        for ( auto const low : random_lows( rng, 30000 ) ) { dense.push_back( low ); }
        shapes.push_back( { "bitset_30000", "a bitset container of 30000 values", std::move( dense ), {} } );
    }
    {
        values32 runs;
        for ( std::uint32_t r = 0; r < 8; ++r ) { for ( std::uint32_t k = 0; k < 2000; ++k ) { runs.push_back( r * 8000 + k ); } }
        shapes.push_back( { "run_8", "a run container of 8 runs", std::move( runs ), {} } );
    }
    {
        values32 fill( 5000 );
        std::iota( fill.begin(), fill.end(), 0U );
        shapes.push_back( { "small_bitset_word0", "a bitset container holding {3, 5, 7, 9} (all in its first word)", { 3, 5, 7, 9 }, std::move( fill ) } );
    }
    for ( auto const & sh : shapes ) {
        for ( bool const last : { true, false } ) {
            constexpr std::uint32_t others = 16;
            values32 values;
            auto const chunk_index = last ? others : 0U;
            for ( std::uint32_t c = 0; c < others + 1; ++c ) {
                if ( c == chunk_index ) {
                    for ( auto const low : sh.chunk ) { values.push_back( ( c << 16 ) + low ); }
                } else {
                    for ( std::uint32_t k = 0; k < 100; ++k ) { values.push_back( ( c << 16 ) + 10 * k + 1 ); }
                }
            }
            band d;
            d.op_name = last ? "Back" : "Front";
            d.shape = sh.name;
            d.op = last ? bop::back : bop::front;
            d.a = share( std::move( values ) );
            if ( !sh.fill.empty() ) {
                values32 fill;
                for ( std::uint32_t c = 0; c < others + 1; ++c ) {
                    if ( c == chunk_index ) {
                        for ( auto const low : sh.fill ) { fill.push_back( ( c << 16 ) + low ); }
                    } else {
                        for ( std::uint32_t k = 0; k < 100; ++k ) { fill.push_back( ( c << 16 ) + 10 * k + 1 ); }
                    }
                }
                d.fill = share( std::move( fill ) );
            }
            d.run_encode_a = std::string_view{ sh.name }.starts_with( "run" );
            d.repeat = 100000;
            d.ops_per_run = 100000;
            d.inner_reps = 20;
            d.description = std::string( last ? "largest" : "smallest" ) + " value of a 17-chunk bitmap whose " + ( last ? "last" : "first" ) + " chunk is " + sh.description + "; cost per call.";
            register_band( d );
        }
    }
}

// ---- B9: the run-shaped maintenance pass over the chunks a write touched, against the pass over every chunk -----
// Steady state: every chunk holds an array that fails the bar (every other value), so neither pass converts anything
// and a call is repeatable on one bitmap; the cost is the walk and the read-only run counts. The arm "frsr-full"
// is the whole-bitmap pass (optimize_run_shaped( bar )), the baseline the listed pass is measured against; the
// reference library has no listed pass. The "empty" bands list nothing at all.
static void register_run_shaped_listed() {
    using Bitmap = arms::FrsrShipped::bitmap;
    constexpr std::size_t bar = 64;
    struct state {
        Bitmap a;
        Bitmap::touched_chunks touched;
    };
    for ( std::size_t const chunks : { std::size_t{ 1000 }, std::size_t{ 10000 } } ) {
        for ( std::size_t const touched_count : { std::size_t{ 0 }, std::size_t{ 1 }, std::size_t{ 16 }, chunks } ) {
            auto const make_state = [ chunks, touched_count ]() -> void * {
                auto * const st = new state;
                std::vector<std::uint32_t> values;
                values.reserve( chunks * 600 );
                for ( std::uint32_t c = 0; c < chunks; ++c ) {
                    for ( std::uint32_t k = 0; k < 600; ++k ) { values.push_back( ( c << 16 ) + 2 * k ); }
                }
                st->a.add_many( values );
                if ( touched_count == chunks ) {
                    st->touched.add_chunks_of( st->a );
                } else if ( touched_count != 0 ) {
                    std::vector<std::uint32_t> firsts;
                    for ( std::size_t i = 0; i < touched_count; ++i ) {
                        firsts.push_back( static_cast<std::uint32_t>( ( chunks / 2 + i * ( chunks / touched_count ) ) % chunks ) << 16 );
                    }
                    std::ranges::sort( firsts );
                    st->touched.add_values( firsts );
                }
                return st;
            };
            auto const shape = std::string( touched_count == 0 ? "empty" : std::to_string( touched_count ) + "touched" ) + "_of_" + std::to_string( chunks ) + "chunks";
            auto const listed_repeat = std::clamp<std::size_t>( 400000 / std::max<std::size_t>( touched_count, 1 ), 1, 1000000 );
            auto const full_repeat = std::max<std::size_t>( 400000 / chunks, 1 );
            {
                Entry e;
                e.name = "kernel/" + std::string( arms::FrsrShipped::label() ) + "RunShaped/" + shape;
                e.description = "bitmap::optimize_run_shaped( bar, touched ): " + shape + "; cost per call.";
                e.setup = make_state;
                e.run = [ listed_repeat ]( void * sv ) -> int64_t {
                    auto * const st = static_cast<state *>( sv );
                    for ( std::size_t i = 0; i < listed_repeat; ++i ) {
                        asm volatile( "" ::: "memory" );
                        std::as_const( st->a ).optimize_run_shaped( bar, st->touched );
                    }
                    return static_cast<std::int64_t>( st->a.size() );
                };
                e.teardown = []( void * sv ) { delete static_cast<state *>( sv ); };
                e.ops_per_run = static_cast<int64_t>( listed_repeat );
                e.inner_reps = 20;
                e.reusable_state = true;
                g_benchmarks.push_back( std::move( e ) );
            }
            if ( touched_count != 0 ) {
                Entry e;
                e.name = "kernel/frsr-fullRunShaped/" + shape;
                e.description = "bitmap::optimize_run_shaped( bar ), every chunk: " + shape + "; cost per call.";
                e.setup = make_state;
                e.run = [ full_repeat ]( void * sv ) -> int64_t {
                    auto * const st = static_cast<state *>( sv );
                    for ( std::size_t i = 0; i < full_repeat; ++i ) {
                        asm volatile( "" ::: "memory" );
                        st->a.optimize_run_shaped( bar );
                    }
                    return static_cast<std::int64_t>( st->a.size() );
                };
                e.teardown = []( void * sv ) { delete static_cast<state *>( sv ); };
                e.ops_per_run = static_cast<int64_t>( full_repeat );
                e.inner_reps = 20;
                e.reusable_state = true;
                g_benchmarks.push_back( std::move( e ) );
            }
        }
    }
}

// ---- B10: a sparse array chunk against a run chunk -----------------------------------------------------------
// A few array keys against thousands of short runs (the run list is crossed by a gallop, not stepped), and, as
// the guard, a long array against a few long runs (the array side is the one that gallops). Half of the keys lie
// inside a run, half in the gap after one, spread evenly over the runs.
//
// How the run list comes to be matters, because the size rule decides it. Every operation that settles its
// result (optimize, `-=`, the set operations) keeps a run list only when its serialized size, 4 * runs + 2 bytes,
// is the smallest form, which is never the case above 2047 runs (a bitset is 8192 bytes; below the bitset
// threshold an array of the values is smaller). The lists here are therefore built three ways:
//  - 1kruns, 2kruns: the operand as `optimize` leaves it (frsr) and `run_optimize` leaves it (the reference), a run
//    list in both. 2kruns is the longest list the rule keeps (8002 bytes against 8192).
//  - 10kruns: a closed range (run-encoded: the reference adds a range as a run, this library as words that
//    optimize() then turns into one run) cut by single removals, which no library settles, so both arms hold a
//    10000-run list (40 KB, larger than the L1 data cache). Removing values one at a time from a run chunk is how a
//    run chunk comes to hold more runs than the rule keeps; the list is crossed by a gallop here and, in the
//    reference, by a walk over the runs.
//  - 10kruns-optimized: the same values through each library's own optimize, which makes a bitset in both arms (the
//    band is then array against bitset). Forcing run form on one arm only (optimize_run_shaped( 1 )) compared a
//    list the reference never holds with the bitset it does: a harness artefact, not a gap.
static void register_array_run() {
    struct run_list {
        char const * name;
        std::uint32_t first, length, stride, count;
        bool by_removal;   // the operand is a closed range cut by single removals (see above)
    };
    auto const runs_of = [](run_list const & r) {
        values32 out;
        for ( std::uint32_t i = 0; i < r.count; ++i ) {
            for ( std::uint32_t k = 0; k < r.length; ++k ) { out.push_back( ( 3U << 16 ) + r.first + i * r.stride + k ); }
        }
        return out;
    };
    auto const register_ops = [](std::string const & shape, shared_values32 const & array, shared_values32 const & runs, shared_values32 const & holes, std::string const & what) {
        for ( auto const [op, name] : { std::pair{ bop::and_op, "ArrayRunAnd" }, std::pair{ bop::and_inplace, "ArrayRunAndInplace" }, std::pair{ bop::andnot_op, "ArrayRunAndNot" } } ) {
            band d;
            d.op = op;
            d.op_name = name;
            d.shape = shape;
            d.a = array;
            d.b = runs;
            d.b_holes = holes;
            d.b_optimize = true;
            d.repeat = 200;
            d.ops_per_run = 200;
            d.inner_reps = 20;
            d.description = std::string( name ) + ": " + what;
            register_band( d );
        }
    };
    static constexpr run_list lists[]{
        { "1kruns", 100, 20, 60, 1000, false },
        { "2kruns", 2, 3, 6, 2000, false },
        { "10kruns", 2, 3, 6, 10000, true },
        { "10kruns-optimized", 2, 3, 6, 10000, false },
    };
    for ( auto const & list : lists ) {
        auto const values = runs_of( list );
        shared_values32 runs;
        shared_values32 holes;
        if ( list.by_removal ) {
            // the closed range from the first value to the last, and what it loses
            runs = share( values32{ values.front(), values.back() } );
            values32 gaps;
            for ( auto v = values.front(); v <= values.back(); ++v ) {
                if ( !std::ranges::binary_search( values, v ) ) { gaps.push_back( v ); }
            }
            holes = share( std::move( gaps ) );
        } else {
            runs = share( values32{ values } );
        }
        for ( std::uint32_t const keys : { 1U, 4U, 16U, 64U } ) {
            values32 array;
            for ( std::uint32_t i = 0; i < keys; ++i ) {
                // the middle of the i-th of `keys` equal stretches of the run list (a key at the start of its stretch puts the
                // first key at the first run, where the reference's walk from the start of the list ends at once)
                auto const run_index = static_cast<std::uint32_t>( ( static_cast<std::uint64_t>( 2 * i + 1 ) * list.count ) / ( 2 * keys ) );
                auto const start = list.first + run_index * list.stride;
                array.push_back( ( 3U << 16 ) + start + ( i % 2 == 0 ? list.length / 2 : list.length + 1 ) );
            }
            register_ops( std::string( list.name ) + "/keys=" + std::to_string( keys ), share( std::move( array ) ), runs, holes,
                          std::to_string( keys ) + " array keys against a run chunk of " + std::to_string( list.count ) + " runs of " + std::to_string( list.length ) + " values." );
        }
    }
    {
        std::mt19937_64 rng{ 0xA1A1 };
        values32 array;
        for ( auto const low : random_lows( rng, 4000 ) ) { array.push_back( ( 3U << 16 ) + low ); }
        std::ranges::sort( array );
        values32 runs;
        for ( auto const [first, last] : { std::pair{ 1000U, 1999U }, std::pair{ 30000U, 30000U }, std::pair{ 50000U, 65535U } } ) {
            for ( auto v = first; v <= last; ++v ) { runs.push_back( ( 3U << 16 ) + v ); }
        }
        register_ops( "3runs/keys=4000", share( std::move( array ) ), share( std::move( runs ) ), nullptr, "4000 array keys against a run chunk of 3 long runs." );
    }
    // The array values to a run are 4 on average here (a short-list kernel), but they are not spread out: all of them
    // lie in one stretch, either the gap before the first of a thousand short runs or inside one long run among them.
    {
        values32 before;
        for ( std::uint32_t v = 1000; v < 5000; ++v ) { before.push_back( ( 3U << 16 ) + v ); }
        values32 inside;
        for ( std::uint32_t v = 12000; v < 16000; ++v ) { inside.push_back( ( 3U << 16 ) + v ); }
        values32 runs;
        for ( std::uint32_t v = 10000; v < 20000; ++v ) { runs.push_back( ( 3U << 16 ) + v ); }
        for ( std::uint32_t i = 0; i < 999; ++i ) {
            for ( std::uint32_t k = 0; k < 20; ++k ) { runs.push_back( ( 3U << 16 ) + 30000 + i * 30 + k ); }
        }
        auto const shared_runs = share( std::move( runs ) );
        register_ops( "clustered/before", share( std::move( before ) ), shared_runs, nullptr, "4000 consecutive array keys in the gap before the first of 1000 runs." );
        register_ops( "clustered/inside", share( std::move( inside ) ), shared_runs, nullptr, "4000 consecutive array keys inside the first of 1000 runs." );
    }
}

// ---- B11: how many array values a run holds, and how many runs one list has against the other ----------------
// A random array of `keys` values against a run chunk of `runs` runs that cover half of every period, so the
// array values per run run from far below one to hundreds; and, for the run lists, a few long runs against a list
// of many short ones inside them, both ways round (the first list has `runs * ratio` runs, run-optimized, the
// second `runs`, held as runs). The array cells take further random arrays of the same size in turn, as many as
// the array pair bands take pairs (one array's branch outcomes are learned by a predictor), but no more than keep
// the copies of the run chunk, one to an array, within a quarter of a megabyte.
static void register_run_density_sweeps() {
    auto const half_covered = [](std::uint32_t const runs) {
        values32 out;
        auto const period = 65'536U / runs;
        for ( std::uint32_t r = 0; r < runs; ++r ) {
            for ( std::uint32_t k = 0; k < period / 2; ++k ) { out.push_back( ( 3U << 16 ) + r * period + k ); }
        }
        return out;
    };
    for ( std::uint32_t const runs : { 16U, 64U, 256U, 1024U } ) {
        auto const shared_runs = share( half_covered( runs ) );
        for ( std::uint32_t const keys : { 64U, 256U, 1024U, 4000U } ) {
            std::mt19937_64 rng{ 0xD00D + runs + keys };
            auto const random_array = [ & ] {
                values32 drawn;
                for ( auto const low : random_lows( rng, keys ) ) { drawn.push_back( ( 3U << 16 ) + low ); }
                std::ranges::sort( drawn );
                drawn.erase( std::unique( drawn.begin(), drawn.end() ), drawn.end() );
                return drawn;
            };
            auto const array = random_array();
            std::vector<std::pair<shared_values32, shared_values32>> draws;
            auto const arrays = std::min( std::clamp<std::size_t>( 131072 / keys, 64, 4096 ), std::max<std::size_t>( 64, 262144 / ( runs * 4 ) ) );
            for ( auto further = arrays - 1; further != 0; --further ) {
                draws.emplace_back( share( random_array() ), shared_runs );
            }
            for ( auto const [op, name] : { std::pair{ bop::and_op, "ArrayRunDensityAnd" }, std::pair{ bop::and_inplace, "ArrayRunDensityAndInplace" }, std::pair{ bop::andnot_op, "ArrayRunDensityAndNot" } } ) {
                band d;
                d.op = op;
                d.op_name = name;
                d.shape = "runs=" + std::to_string( runs ) + "/keys=" + std::to_string( keys );
                d.a = share( values32{ array } );
                d.b = shared_runs;
                d.draws = draws;
                d.b_run_shaped = true;
                d.repeat = 200;
                d.ops_per_run = 200;
                d.inner_reps = 20;
                d.description = std::string( name ) + ": " + std::to_string( array.size() ) + " random array keys against a run chunk of " + std::to_string( runs ) + " runs covering half of every period.";
                register_band( d );
            }
        }
    }
    for ( std::uint32_t const runs : { 8U, 16U, 32U } ) {
        auto const few = share( half_covered( runs ) );
        for ( std::uint32_t const ratio : { 1U, 2U, 4U, 8U, 16U, 64U } ) {
            if ( runs * ratio > 1'500U ) {
                continue;   // a list this long is a bitset once optimized
            }
            auto const many = share( half_covered( runs * ratio ) );
            for ( bool const many_first : { true, false } ) {
                band d;
                d.op = bop::and_op;
                d.op_name = "RunRunAnd";
                d.shape = std::string( many_first ? "many_first" : "few_first" ) + "/runs=" + std::to_string( runs ) + "/ratio=" + std::to_string( ratio );
                d.a = many_first ? many : few;
                d.b = many_first ? few : many;
                d.run_encode_a = true;
                d.b_run_shaped = true;
                d.repeat = 200;
                d.ops_per_run = 200;
                d.inner_reps = 20;
                d.description = "RunRunAnd: a run chunk of " + std::to_string( runs ) + " runs against one of " + std::to_string( runs * ratio ) + ", " + ( many_first ? "the longer list first." : "the shorter list first." );
                register_band( d );
            }
        }
    }
}

// ---- array with array of very different sizes -------------------------------------------------
// The reference's array merge microbenchmark: a small and a large array in one chunk, the small one holding 1 to 128
// values (and two balanced pairs, which guard the regular merge), the large one 256 to 3500 (or 50, with 1 and 3). OrInplaceIntoSmall, the
// in-place union the other way round (a copy of the small one |= the large one), is not the reference's. Every timed run cycles
// through the same 64 distinct pairs, so the branch predictor cannot learn a single input; the cost is reported per
// pair. The two AndnotInplace operations, a large array of 1 to 4000 values -= one or three values it lacks or holds, are
// not the reference's either. The pairs are drawn in each entry's setup, not at registration, so every other band skips the shuffles.
// [croaring-ref] microbenchmarks/array_merge_bench.cpp
namespace array_skew {

constexpr std::size_t pairs = 64;
// One run crosses every small side with every large side, so that the searches of a run do not repeat a short
// history a branch predictor could learn.
constexpr std::size_t pairings = pairs * pairs;

enum class op : std::uint8_t {
    or_op,                       // small | large
    or_inplace,                  // large |= small, the small one a subset of the large one: the large one never changes
    or_inplace_into_small,       // a copy of small |= large
    andnot_large_minus_small,
    andnot_small_minus_large,
    andnot_inplace_absent,       // large -= small, which shares no value with it: the large one never changes
    andnot_inplace_held,         // large -= small, a subset of it: every run starts from freshly built large sides
    xor_op,                      // small ^ large
    and_op,                      // small & large
    intersects,                  // small.intersects( large )
};

struct band {
    std::string op_name;
    op o;
    std::size_t small, large;
};

struct pair_values {
    std::vector<values32> smalls;
    values32 large;
};

// The in-place union takes a small side that is a subset of its own large side, so it cannot cross the pairs: each
// large side comes with this many subsets instead (a long small side leaves little to search for, and gets one).
[[nodiscard]] static std::size_t subsets_per_large( band const & b ) {
    return b.o != op::or_inplace ? 1 : b.small <= 128 ? pairs : 1;
}

// Whether a small side is drawn from the large side it meets.
[[nodiscard]] static bool small_is_subset( band const & b ) {
    return b.o == op::or_inplace || b.o == op::andnot_inplace_held;
}

// The pairings of one run: a large side that loses values meets one small side only.
[[nodiscard]] static std::size_t pairings_of( band const & b ) {
    return b.o == op::andnot_inplace_held ? pairs : pairings;
}

// The reference's Pairs: `count` values of a shuffle of the whole chunk, sorted; the small sides are subsets of the
// large one for the in-place union and for the difference that removes them. The large sides of the difference that removes
// nothing are even and its small sides odd.
[[nodiscard]] static std::vector<pair_values> make_pairs( band const & b ) {
    std::mt19937 gen{ static_cast<std::uint32_t>( 1234 + b.small * 7919 + b.large ) };
    auto const random_values = [ &gen ]( std::size_t const count ) {
        values32 all( 65536 );
        std::iota( all.begin(), all.end(), 0U );
        std::shuffle( all.begin(), all.end(), gen );
        all.resize( count );
        std::ranges::sort( all );
        return all;
    };
    auto const with_parity = [ &b ]( values32 values, std::uint32_t const parity ) {
        if ( b.o == op::andnot_inplace_absent ) {
            for ( auto & value : values ) { value = ( value & ~1U ) | parity; }
            values.erase( std::ranges::unique( values ).begin(), values.end() );
        }
        return values;
    };
    std::vector<pair_values> result;
    result.reserve( pairs );
    for ( std::size_t p = 0; p < pairs; ++p ) {
        auto large = with_parity( random_values( b.large ), 0 );
        std::vector<values32> smalls;
        if ( small_is_subset( b ) ) {
            for ( std::size_t k = 0; k < subsets_per_large( b ); ++k ) {
                auto small = large;
                std::shuffle( small.begin(), small.end(), gen );
                small.resize( b.small );
                std::ranges::sort( small );
                smalls.push_back( std::move( small ) );
            }
        } else {
            smalls.push_back( with_parity( random_values( b.small ), 1 ) );
        }
        result.emplace_back( std::move( smalls ), std::move( large ) );
    }
    return result;
}

// The small side of the i-th pairing of a run: every one in turn against each large side; for the in-place union,
// the subsets of the large side in turn.
[[nodiscard]] static std::size_t small_of( band const & b, std::size_t const i ) {
    auto const subsets = subsets_per_large( b );
    return small_is_subset( b ) ? ( i % pairs ) * subsets + ( i / pairs ) % subsets : ( i + i / pairs ) % pairs;
}

[[nodiscard]] static std::string band_name( char const * const label, band const & b ) {
    return "kernel/" + std::string( label ) + "ArraySkew" + b.op_name + "/small=" + std::to_string( b.small ) + "/large=" + std::to_string( b.large );
}

[[nodiscard]] static std::string band_description( band const & b ) {
    return b.op_name + " of a " + std::to_string( b.small ) + "-value and a " + std::to_string( b.large ) + "-value array chunk, each of " +
        std::to_string( pairs ) + " small sides against each of " + std::to_string( pairs ) + " large ones; cost per pair.";
}

template <class Arm>
struct frsr_registrar {
    using Bitmap = typename Arm::bitmap;
    struct state {
        std::vector<Bitmap> small, large;
    };

    static void run( band const & b ) {
        Entry e;
        e.name        = band_name( Arm::label(), b );
        e.description = "frsr::roaring::bitmap<uint32_t>: " + band_description( b );
        e.setup       = [b]() -> void * {
            auto * const s = new state;
            for ( auto const & p : make_pairs( b ) ) {
                for ( auto const & small : p.smalls ) {
                    s->small.emplace_back().add_many( small );
                }
                s->large.emplace_back().add_many( p.large );
            }
            return s;
        };
        e.run = [b]( void * sv ) -> int64_t {
            auto * const s = static_cast<state *>( sv );
            std::int64_t checksum = 0;
            for ( std::size_t i = 0; i < pairings_of( b ); ++i ) {
                auto const p = i % pairs;
                auto & small = s->small[ small_of( b, i ) ];
                auto & large = s->large[ p ];
                switch ( b.o ) {
                    case op::or_op:                    { Bitmap const r{ small | large }; checksum += static_cast<std::int64_t>( r.size() ); break; }
                    case op::or_inplace:               { large |= small; checksum += static_cast<std::int64_t>( large.size() ); break; }
                    case op::or_inplace_into_small:    { Bitmap t{ small }; t |= large; checksum += static_cast<std::int64_t>( t.size() ); break; }
                    case op::andnot_large_minus_small: { Bitmap const r{ large - small }; checksum += static_cast<std::int64_t>( r.size() ); break; }
                    case op::andnot_small_minus_large: { Bitmap const r{ small - large }; checksum += static_cast<std::int64_t>( r.size() ); break; }
                    case op::andnot_inplace_absent:
                    case op::andnot_inplace_held:      { large -= small; checksum += static_cast<std::int64_t>( large.size() ); break; }
                    case op::xor_op:                   { Bitmap const r{ small ^ large }; checksum += static_cast<std::int64_t>( r.size() ); break; }
                    case op::and_op:                   { Bitmap const r{ small & large }; checksum += static_cast<std::int64_t>( r.size() ); break; }
                    case op::intersects:               { checksum += small.intersects( large ); break; }
                }
            }
            return checksum;
        };
        e.teardown       = []( void * sv ) { delete static_cast<state *>( sv ); };
        e.ops_per_run    = static_cast<std::int64_t>( pairings_of( b ) );
        e.inner_reps     = 1;
        e.reusable_state = b.o != op::andnot_inplace_held;
        g_benchmarks.push_back( std::move( e ) );
    }
};

template <class Arm>
struct cpp_registrar {
    struct state {
        std::vector<std::unique_ptr<croaring_handle>> small, large;
    };

    static void run( band const & b ) {
        Entry e;
        e.name        = band_name( Arm::label(), b );
        e.description = "CRoaring roaring_bitmap_t counterpart: " + band_description( b );
        e.setup       = [b]() -> void * {
            auto * const s = new state;
            for ( auto const & p : make_pairs( b ) ) {
                for ( auto const & values : p.smalls ) {
                    auto const & small = s->small.emplace_back( std::make_unique<croaring_handle>( Arm::create() ) );
                    roaring_bitmap_add_many( small->r, values.size(), values.data() );
                }
                auto const & large = s->large.emplace_back( std::make_unique<croaring_handle>( Arm::create() ) );
                roaring_bitmap_add_many( large->r, p.large.size(), p.large.data() );
            }
            return s;
        };
        e.run = [b]( void * sv ) -> int64_t {
            auto * const s = static_cast<state *>( sv );
            std::int64_t checksum = 0;
            for ( std::size_t i = 0; i < pairings_of( b ); ++i ) {
                auto const p = i % pairs;
                auto * const small = s->small[ small_of( b, i ) ]->r;
                auto * const large = s->large[ p ]->r;
                switch ( b.o ) {
                    case op::or_op:                    { croaring_handle const r{ roaring_bitmap_or( small, large ) };     checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( r.r ) ); break; }
                    case op::or_inplace:               { roaring_bitmap_or_inplace( large, small ); checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( large ) ); break; }
                    case op::or_inplace_into_small:    { croaring_handle const t{ Arm::copy( small ) }; roaring_bitmap_or_inplace( t.r, large ); checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( t.r ) ); break; }
                    case op::andnot_large_minus_small: { croaring_handle const r{ roaring_bitmap_andnot( large, small ) }; checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( r.r ) ); break; }
                    case op::andnot_small_minus_large: { croaring_handle const r{ roaring_bitmap_andnot( small, large ) }; checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( r.r ) ); break; }
                    case op::andnot_inplace_absent:
                    case op::andnot_inplace_held:      { roaring_bitmap_andnot_inplace( large, small ); checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( large ) ); break; }
                    case op::xor_op:                   { croaring_handle const r{ roaring_bitmap_xor( small, large ) };    checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( r.r ) ); break; }
                    case op::and_op:                   { croaring_handle const r{ roaring_bitmap_and( small, large ) };    checksum += static_cast<std::int64_t>( roaring_bitmap_get_cardinality( r.r ) ); break; }
                    case op::intersects:               { checksum += roaring_bitmap_intersect( small, large ); break; }
                }
            }
            return checksum;
        };
        e.teardown       = []( void * sv ) { delete static_cast<state *>( sv ); };
        e.ops_per_run    = static_cast<std::int64_t>( pairings_of( b ) );
        e.inner_reps     = 1;
        e.reusable_state = b.o != op::andnot_inplace_held;
        g_benchmarks.push_back( std::move( e ) );
    }
};

static void register_array_skew() {
    std::vector<std::pair<std::size_t, std::size_t>> sizes{ { 1, 50 }, { 3, 50 } };
    for ( std::size_t const large : { 256, 2000, 3500 } ) {
        for ( std::size_t const small : { 1, 2, 3, 8, 32, 128 } ) {
            if ( small < large ) {
                sizes.emplace_back( small, large );
            }
        }
    }
    sizes.emplace_back( 500, 2000 );
    sizes.emplace_back( 2000, 2000 );
    constexpr std::pair<op, char const *> ops[]{
        { op::or_op, "Or" },
        { op::or_inplace, "OrInplace" },
        { op::or_inplace_into_small, "OrInplaceIntoSmall" },
        { op::andnot_large_minus_small, "AndnotLargeMinusSmall" },
        { op::andnot_small_minus_large, "AndnotSmallMinusLarge" },
        { op::xor_op, "Xor" },
        { op::and_op, "And" },
        { op::intersects, "Intersects" },
    };
    auto const add_band = []( band const & b ) {
        arms::for_each_frsr<frsr_registrar>( b );
        arms::for_each_croaring<cpp_registrar>( b );
    };
    for ( auto const [o, name] : ops ) {
        for ( auto const [small, large] : sizes ) {
            add_band( { name, o, small, large } );
        }
    }
    for ( std::size_t const large : { 1, 8, 50, 200, 1000, 4000 } ) {
        for ( std::size_t const small : { 1, 3 } ) {
            add_band( { "AndnotInplaceAbsent", op::andnot_inplace_absent, small, large } );
            if ( small <= large ) {
                add_band( { "AndnotInplaceHeld", op::andnot_inplace_held, small, large } );
            }
        }
    }
}

} // namespace array_skew

// ---- the intersection of bitmaps whose chunks meet and share nothing ------------------------
// Two bitmaps of `chunks` array chunks under the same keys, the values of the one even and of the other odd: every pair of
// chunks is intersected and leaves nothing. AndNothingInplace intersects a copy of the left one in place.
namespace and_nothing {

struct band {
    std::size_t chunks, values;
    bool inplace;
};

[[nodiscard]] static values32 side( band const & b, std::uint32_t const parity ) {
    values32 result;
    result.reserve( b.chunks * b.values );
    auto const step = static_cast<std::uint32_t>( 65536 / b.values ) & ~1U;
    for ( std::uint32_t c = 0; c < b.chunks; ++c ) {
        for ( std::uint32_t v = 0; v < b.values; ++v ) { result.push_back( ( c << 16 ) + v * step + parity ); }
    }
    return result;
}

[[nodiscard]] static std::string band_name( char const * const label, band const & b ) {
    return "kernel/" + std::string( label ) + "AndNothing" + ( b.inplace ? "Inplace" : "" ) + "/chunks=" + std::to_string( b.chunks ) + "/values=" + std::to_string( b.values );
}

template <class Arm>
struct frsr_registrar {
    using Bitmap = typename Arm::bitmap;
    struct state { Bitmap left, right; };
    static void run( band const & b ) {
        Entry e;
        e.name        = band_name( Arm::label(), b );
        e.description = "frsr::roaring::bitmap<uint32_t>: the empty intersection of two bitmaps with the same chunk keys.";
        e.setup       = [b]() -> void * {
            auto * const s = new state;
            s->left .add_many( side( b, 0 ) );
            s->right.add_many( side( b, 1 ) );
            return s;
        };
        e.run = b.inplace ? +[]( void * sv ) -> int64_t {
            auto * const s = static_cast<state *>( sv );
            Bitmap t{ s->left };
            t &= s->right;
            return static_cast<std::int64_t>( t.size() );
        } : +[]( void * sv ) -> int64_t {
            auto * const s = static_cast<state *>( sv );
            Bitmap const r{ s->left & s->right };
            return static_cast<std::int64_t>( r.size() );
        };
        e.teardown       = []( void * sv ) { delete static_cast<state *>( sv ); };
        e.ops_per_run    = 1;
        e.inner_reps     = set_ops::kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};

template <class Arm>
struct cpp_registrar {
    struct state { croaring_handle left{ Arm::create() }, right{ Arm::create() }; };
    static void run( band const & b ) {
        Entry e;
        e.name        = band_name( Arm::label(), b );
        e.description = "CRoaring roaring_bitmap_t counterpart: the empty intersection of two bitmaps with the same chunk keys.";
        e.setup       = [b]() -> void * {
            auto * const s = new state;
            auto const left = side( b, 0 ), right = side( b, 1 );
            roaring_bitmap_add_many( s->left .r, left .size(), left .data() );
            roaring_bitmap_add_many( s->right.r, right.size(), right.data() );
            return s;
        };
        e.run = b.inplace ? +[]( void * sv ) -> int64_t {
            auto * const s = static_cast<state *>( sv );
            croaring_handle const t{ Arm::copy( s->left.r ) };
            roaring_bitmap_and_inplace( t.r, s->right.r );
            return static_cast<std::int64_t>( roaring_bitmap_get_cardinality( t.r ) );
        } : +[]( void * sv ) -> int64_t {
            auto * const s = static_cast<state *>( sv );
            croaring_handle const r{ roaring_bitmap_and( s->left.r, s->right.r ) };
            return static_cast<std::int64_t>( roaring_bitmap_get_cardinality( r.r ) );
        };
        e.teardown       = []( void * sv ) { delete static_cast<state *>( sv ); };
        e.ops_per_run    = 1;
        e.inner_reps     = set_ops::kBinaryInnerReps;
        e.reusable_state = true;
        g_benchmarks.push_back( std::move( e ) );
    }
};

static void register_and_nothing() {
    for ( bool const inplace : { false, true } ) {
        for ( std::size_t const chunks : { 1, 16 } ) {
            for ( std::size_t const values : { 10, 100, 2000 } ) {
                arms::for_each_frsr<frsr_registrar>( band{ chunks, values, inplace } );
                arms::for_each_croaring<cpp_registrar>( band{ chunks, values, inplace } );
            }
        }
    }
}

} // namespace and_nothing

static void register_benchmarks() {
    register_run_shaped_listed();
    register_array_run();
    register_run_density_sweeps();
    register_back_front();
    register_small_array_export();
    register_bitset_and_to_array();
    arms::for_each_frsr<register_frsr_and_accumulator_registrar>();
#if FRSR_ROARING_HAS_CROARING
    arms::for_each_croaring<register_cpp_and_accumulator_registrar>();
#endif
    register_bitset_to_array();
    register_sparse_flip();
    register_big_by_few_or_inplace();
    register_array_array();
    register_run_andnot();
    register_run_andnot_stretches();
    keep_runs::register_keep_runs_rounds();
    small_subtractions::register_small_subtractions();
    bitset_minus_run::register_bitset_minus_run();
    lazy_conversion::register_lazy_conversion();
    optimize_bands::register_optimize_bands();
    deserialize_runs::register_deserialize_runs();
    register_random_contains_bands();
    array_skew::register_array_skew();
    and_nothing::register_and_nothing();
}

} // namespace kernel_bands

// ---- select: the value of a given rank ------------------------------------------------------------------------
// roaring_bitmap_select against the select of the ranked frozen image (the mutable bitmap has none). The shapes are
// the ones CRoaring measured its container skipping and its bitset select with: a million random values below 2^23
// (122 bitset chunks), below 2^32 (sparse arrays across every chunk) and in runs, probed at random ranks or at one
// rank deep in the bitmap.
namespace select_bands {

using frsr::roaring::ranked_view;

struct select_state {
    std::vector<std::uint64_t>  storage;
    ranked_view<std::uint32_t>  view;
    roaring_bitmap_t *          reference{};
    std::vector<std::uint32_t>  ranks;
    ~select_state() { roaring_bitmap_free( reference ); }
};

static std::vector<std::uint32_t> select_values( std::string_view const shape ) {
    std::vector<std::uint32_t> values;
    values.reserve( 1'000'000 );
    if ( shape == "runs" ) {
        for ( std::uint32_t start{ 0 }; values.size() < 1'000'000; start += 1'000 ) {
            for ( std::uint32_t i{ 0 }; i < 100; ++i ) {
                values.emplace_back( start + i );
            }
        }
        return values;
    }
    auto const universe{ shape == "universe=8M" ? std::uint64_t{ 1 } << 23 : std::uint64_t{ 1 } << 32 };
    std::mt19937_64 rng{ 0x5E1EC7 };
    for ( std::size_t i{ 0 }; i < 1'000'000; ++i ) {
        values.emplace_back( static_cast<std::uint32_t>( rng() % universe ) );
    }
    std::ranges::sort( values );
    auto const duplicates{ std::ranges::unique( values ) };
    values.erase( duplicates.begin(), duplicates.end() );
    return values;
}

static void register_select( std::string const & shape, bool const deep, bool const frsr ) {
    Entry e;
    e.name = std::string( "select/" ) + ( frsr ? "frsr-ranked" : "cpp" ) + "Select/" + shape + ( deep ? "/rank=deep" : "/rank=random" );
    e.description = "Select over a million values (" + shape + "), " +
        ( deep ? "always the rank 90% into the bitmap" : "256 random ranks" ) +
        ( frsr ? ": ranked_view::select on the ranked frozen image." : ": roaring_bitmap_select." );
    e.setup = [shape, deep]() -> void * {
        auto * const s{ new select_state{} };
        auto const values{ select_values( shape ) };
        frsr::roaring::bitmap<std::uint32_t> table;
        table.add_sorted_many( values );
        table.optimize();
        auto const size{ table.frozen_size_bytes( { .ranked = true } ) };
        s->storage.resize( ( size + 7 ) / 8 );
        auto const bytes{ std::span<std::byte>{ reinterpret_cast<std::byte *>( s->storage.data() ), size } };
        table.frozen_serialize( bytes, { .ranked = true } );
        s->view = ranked_view<std::uint32_t>::from( std::span<std::byte const>{ bytes } );
        s->reference = roaring_bitmap_of_ptr( values.size(), values.data() );
        roaring_bitmap_run_optimize( s->reference );
        std::mt19937_64 rng{ 0x5E1EC7 + values.size() };
        for ( std::size_t i{ 0 }; i < 256; ++i ) {
            auto const rank{ deep ? values.size() * 9 / 10 : rng() % values.size() };
            s->ranks.emplace_back( static_cast<std::uint32_t>( rank ) );
        }
        return s;
    };
    if ( frsr ) {
        e.run = []( void * const sv ) -> int64_t {
            auto const * const s{ static_cast<select_state const *>( sv ) };
            std::int64_t sum{};
            for ( auto const rank : s->ranks ) {
                sum += s->view.select( rank );
            }
            return sum;
        };
    } else {
        e.run = []( void * const sv ) -> int64_t {
            auto const * const s{ static_cast<select_state const *>( sv ) };
            std::int64_t sum{};
            for ( auto const rank : s->ranks ) {
                std::uint32_t value{};
                roaring_bitmap_select( s->reference, rank, &value );
                sum += value;
            }
            return sum;
        };
    }
    e.teardown = []( void * const sv ) { delete static_cast<select_state *>( sv ); };
    e.ops_per_run = 256;
    e.reusable_state = true;
    g_benchmarks.emplace_back( std::move( e ) );
}

static void register_benchmarks() {
    for ( std::string const shape : { "universe=8M", "universe=4G", "runs" } ) {
        for ( auto const deep : { false, true } ) {
            register_select( shape, deep, true );
            register_select( shape, deep, false );
        }
    }
}

} // namespace select_bands

#endif // FRSR_ROARING_HAS_CROARING

} // namespace

int main(int argc, char *argv[]) {
#if FRSR_ROARING_HAS_CROARING
    // Register all benchmarks
    synthetic::register_contains_variants();
    synthetic::register_random_variants();
    synthetic::register_insert_remove();
    synthetic::register_ser_deser();
    density_contains::register_benchmarks();
    set_ops::register_benchmarks();
    chunk_probe::register_benchmarks();
    kernel_bands::register_benchmarks();
    select_bands::register_benchmarks();
#endif

    std::string filter;
    // --history <lo>:<hi> also runs the bands at registration indices [lo, hi) (see --list), in order, ahead of the
    // filtered ones that follow them: reproduces the process state a band inherits inside the full run.
    std::optional<std::pair<std::size_t, std::size_t>> history;
    bool list_only = false;
    std::optional<std::uint64_t> max_count;
    // --exact: the filter must equal the whole entry name, for drivers that run one arm per process.
    bool exact = false;
    // --print-plan: print the execution plan (group, round, position, entry, reps in the slice) and run nothing.
    bool plan_only = false;
    std::string dump_path;
    // --cells-from-stdin: each line is an entry name, run as --exact --filter would, in a fork of this process. Registering
    // the entries takes about a second, far longer than timing one of them; here it happens once for all the lines.
    bool cells_from_stdin = false;
    run_options opts;

    auto const fail = [](char const *const what, std::string const &value) {
        fprintf(stderr, "ERROR: invalid %s: '%s'\n", what, value.c_str());
        return 1;
    };

    // Parse command-line arguments. Each option taking a value accepts "--opt value" and "--opt=value".
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        std::optional<std::string> value;
        auto const takes = [&](std::string_view const option) {
            if (arg == option && i + 1 < argc) {
                value = argv[++i];
                return true;
            }
            if (arg.size() > option.size() && arg.compare(0, option.size(), option) == 0 && arg[option.size()] == '=') {
                value = arg.substr(option.size() + 1);
                return true;
            }
            return false;
        };
        if (arg == "--list") {
            list_only = true;
        } else if (arg == "--exact") {
            exact = true;
        } else if (arg == "--cells-from-stdin") {
            cells_from_stdin = true;
        } else if (arg == "--aa") {
            opts.aa = true;
        } else if (arg == "--counters") {
            opts.counters = true;
        } else if (arg == "--print-plan") {
            plan_only = true;
        } else if (takes("--filter")) {
            filter = *value;
        } else if (arg == "--history" && i + 1 < argc) {
            std::string const range{ argv[++i] };
            auto const colon = range.find(':');
            history.emplace(std::strtoull(range.substr(0, colon).c_str(), nullptr, 10),
                            colon == std::string::npos ? g_benchmarks.size() : std::strtoull(range.c_str() + colon + 1, nullptr, 10));
        } else if (takes("--max-count")) {
            max_count = std::strtoull(value->c_str(), nullptr, 10);
        } else if (takes("--order")) {
            if      (*value == "registration") { opts.order = run_order::registration; }
            else if (*value == "reversed"    ) { opts.order = run_order::reversed;     }
            else if (*value == "interleaved" ) { opts.order = run_order::interleaved;  }
            else if (*value == "shuffled"    ) { opts.order = run_order::shuffled;     }
            else { return fail("--order (registration|reversed|interleaved|shuffled)", *value); }
        } else if (takes("--rounds")) {
            char *end = nullptr;
            auto const rounds = std::strtoll(value->c_str(), &end, 10);
            if (value->empty() || *end != '\0' || rounds < 1 || rounds > 1'000'000) { return fail("--rounds", *value); }
            opts.rounds = static_cast<std::uint32_t>(rounds);
        } else if (takes("--seed")) {
            char *end = nullptr;
            opts.seed = std::strtoull(value->c_str(), &end, 0);
            if (value->empty() || (*value)[0] < '0' || (*value)[0] > '9' || *end != '\0') { return fail("--seed", *value); }
        } else if (takes("--stat")) {
            if      (*value == "mean"  ) { opts.print_median = false; }
            else if (*value == "median") { opts.print_median = true;  }
            else { return fail("--stat (mean|median)", *value); }
        } else if (takes("--min-time-ms")) {
            char *end = nullptr;
            opts.min_time_ms = std::strtod(value->c_str(), &end);
            if (value->empty() || *end != '\0' || !(opts.min_time_ms >= 0)) { return fail("--min-time-ms", *value); }
        } else if (takes("--dump-samples")) {
            dump_path = *value;
        }
    }

    // List or run benchmarks
    if (list_only) {
        printf("Available benchmarks (%zu total):\n", g_benchmarks.size());
        for (const auto &e : g_benchmarks) {
            printf("  %s\n", e.name.c_str());
        }
        return 0;
    }
    if (cells_from_stdin) {
#if defined(__unix__) || defined(__APPLE__)
        bool child = false;
        for (char line[1024]; !child && std::fgets(line, sizeof(line), stdin) != nullptr;) {
            line[std::strcspn(line, "\r\n")] = '\0';
            std::fflush(nullptr);
            auto const pid = fork();
            if (pid < 0) { return fail("--cells-from-stdin (cannot fork for)", line); }
            if (pid == 0) {
                child  = true;
                filter = line;
                exact  = true;
                // leave without the destructors of all the registered entries
                std::atexit([] { std::fflush(nullptr); std::_Exit(0); });
            } else {
                int status = 0;
                waitpid(pid, &status, 0);
                printf("# end\t%s\t%d\n", line, status);
                std::fflush(stdout);
            }
        }
        if (!child) { return 0; }
#else
        return fail("--cells-from-stdin (needs fork)", "");
#endif
    }
    if (exact && filter.empty()) { return fail("--exact (needs --filter <entry name>)", filter); }

    // Select benchmarks, optionally filtered
    size_t skipped_count = 0;
    auto const parse_count = [](std::string const & name) -> std::optional<std::uint64_t> {
        auto const pos = name.find("count=");
        if (pos == std::string::npos) {
            return std::nullopt;
        }
        auto const start = pos + 6;
        auto end = name.find('/', start);
        if (end == std::string::npos) {
            end = name.size();
        }
        auto const slice = name.substr(start, end - start);
        if (slice.empty()) {
            return std::nullopt;
        }
        return std::strtoull(slice.c_str(), nullptr, 10);
    };
    std::vector<std::size_t> selected;
    std::vector<bool> selected_history;
    for (std::size_t index = 0; index < g_benchmarks.size(); ++index) {
        const auto &e = g_benchmarks[index];
        bool const in_history = history.has_value() && index >= history->first && index < history->second;
        // Check if benchmark matches filter
        if (!in_history && (!filter.empty() || history.has_value())) {
            if (filter.empty() || (exact ? e.name != filter : e.name.find(filter) == std::string::npos)) {
                continue;
            }
        }
        if (max_count.has_value()) {
            if (auto const scenario_count = parse_count(e.name); scenario_count.has_value() && *scenario_count > *max_count) {
                ++skipped_count;
                continue;
            }
        }
        selected.push_back(index);
        selected_history.push_back(in_history);
    }

    size_t run_count = 0;
    if (!selected.empty()) {
        run_plan const plan{ make_plan(selected, selected_history, opts) };
        if (plan_only) {
            print_plan(plan, opts);
            return 0;
        }
        if (!dump_path.empty()) {
            opts.dump = std::fopen(dump_path.c_str(), "w");
            if (opts.dump == nullptr) { return fail("--dump-samples (cannot open)", dump_path); }
            fprintf(opts.dump, "# entry\torder\tround\tposition\tsample\tns\tops_per_run\n");
        }
        if (opts.order != run_order::registration) {
            printf("# order=%s", order_name(opts.order));
            if (side_by_side(opts.order)) { printf(" requested_rounds=%u", opts.rounds); }
            if (opts.order == run_order::shuffled) { printf(" seed=%llu", static_cast<unsigned long long>(opts.seed)); }
            if (side_by_side(opts.order)) { printf(" (each result line carries the rounds its band ran)"); }
            printf("\n");
        }
        if (opts.counters) {
            std::string why;
            if (region_counter::start(why)) {
                calibrate_slice_cost();
                fprintf(stderr, "# counters: instructions and cycles of the timed run() calls (%s); one bracket around an empty call costs %llu instructions, %llu cycles (taken out)\n",
                        region_counter::how(), static_cast<unsigned long long>(region_counter::g_bracket_cost.instructions), static_cast<unsigned long long>(region_counter::g_bracket_cost.cycles));
            } else {
                fprintf(stderr, "# counters: not available (%s); running without them\n", why.c_str());
            }
        }
        run_count = execute(plan, opts);
        if (opts.dump != nullptr) { std::fclose(opts.dump); }
    }

    if (run_count == 0) {
        if (!filter.empty()) {
            printf("No benchmarks matched filter: %s\n", filter.c_str());
        } else {
            printf("ERROR: No benchmarks registered (FRSR_ROARING_HAS_CROARING may not be defined)\n");
        }
        return 1;
    }

    printf("\nRan %zu benchmarks", run_count);
    if (max_count.has_value()) {
        printf(" (skipped %zu over max-count=%llu)", skipped_count, static_cast<unsigned long long>(*max_count));
    }
    printf("\n");
    return 0;
}
