#pragma once

// frsr::roaring::bitmap. This header declares the class and defines what has to inline into a caller (one-key
// lookups and updates, the iterators, size queries, and the templates that adapt a caller's range or operand).
// The bodies of the set operations, conversions, merges, range updates, optimization and serialization are
// compiled once into the frsr_roaring library, for the bitmaps declared extern at the end of this file. See the
// README, "Compiled library".

#include <frsr/roaring/allocation_policy.hpp>
#include <frsr/roaring/container_layout.hpp>
#include <frsr/roaring/run_container.hpp>
#include <frsr/roaring/run_selection_policy.hpp>
#include <frsr/roaring/tuning.hpp>
#include <frsr/roaring/operations.hpp>
#include <frsr/roaring/hw_info.hpp>
#include <frsr/roaring/containers.hpp>
#include <frsr/roaring/chunk_store.hpp>
#include <frsr/roaring/interop_operands.hpp>

#include <algorithm>
#include <array>
#ifndef FRSR_ROARING_COMBINE_STATS
#   define FRSR_ROARING_COMBINE_STATS 0
#endif
#if FRSR_ROARING_COMBINE_STATS
#   include <atomic>
#   include <cstdio>
#endif
#include <bit>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>   // the serialized_byte_vector fallback uses std::vector even with psi::vm present
#ifdef FRSR_ROARING_HAS_PSI_VM
#   include <psi/vm/containers/small_vector.hpp>
#   include <psi/vm/containers/lookup.hpp>
#   ifdef FRSR_ROARING_ENABLE_VM_VECTOR_SERIALIZATION
#       include <psi/vm/containers/vm_vector.hpp>
#   endif
    // heap_vector already pulled in via run_container.hpp → psi/vm/containers/heap_vector.hpp
#endif

namespace frsr::roaring {

// Options of the frozen image writer (docs/frozen-format.md). A ranked image carries, per chunk, the data that
// turns count_below / index_of / select into constant-time reads (see ranked_view.hpp); it is format version 2,
// while an unranked image stays byte-identical version 1. A ranked image needs a key type of at most 32 bits and
// fewer than 2^32 values.
struct frozen_options {
    bool ranked{ false };
};

namespace detail {
// Defined by the tests that look at the containers of a bitmap (see tests/view_support.hpp).
template <typename Bitmap>
struct bitmap_test_access;
}

// Defined by ranked_view.hpp: the reader of the frozen image's rank data, a friend of frozen_view.
template <std::unsigned_integral Key, typename Bitmap>
class ranked_view;

// Container-set policy tags. Concrete storage is the type-erased
// detail::container_handle (one 32-byte representation for every kind); these
// types only name the alternatives a bitmap policy admits — the ContainerSet
// typelist that gates run/bitset conversions. run_container doubles as the
// standalone result-builder type the run kernels use.
template <std::unsigned_integral Key>
struct array_container { using layout_type = container_layout<Key>; };

template <std::unsigned_integral Key>
struct bitset_container { using layout_type = container_layout<Key>; };

template <std::unsigned_integral Key>
using default_container_set = std::variant<array_container<Key>, run_container<Key>, bitset_container<Key>>;

namespace detail {

template <typename... Types>
struct unique_types : std::true_type {};

template <typename Type, typename... Rest>
struct unique_types<Type, Rest...>
    : std::bool_constant<(!(std::same_as<Type, Rest>) && ...) && unique_types<Rest...>::value> {};

template <typename Variant, typename Type>
struct variant_contains : std::false_type {};

template <typename... Types, typename Type>
struct variant_contains<std::variant<Types...>, Type> : std::bool_constant<(std::same_as<Types, Type> || ...)> {};

template <typename Key, typename Variant>
struct container_set_validator : std::false_type {};

template <std::unsigned_integral Key, typename... Types>
struct container_set_validator<Key, std::variant<Types...>>
    : std::bool_constant<
          unique_types<Types...>::value &&
          ( ( std::same_as<Types, ::frsr::roaring::array_container<Key>> ||
              std::same_as<Types, ::frsr::roaring::run_container<Key>> ||
              std::same_as<Types, ::frsr::roaring::bitset_container<Key>> ) && ... ) &&
          variant_contains<std::variant<Types...>, ::frsr::roaring::array_container<Key>>::value> {};

template <typename Variant, typename Type>
inline constexpr bool variant_contains_v{ variant_contains<Variant, Type>::value };

template <typename Key, typename Variant>
concept valid_container_set = std::unsigned_integral<Key> && container_set_validator<Key, Variant>::value;

} // namespace detail

// Diagnostic-only combine() telemetry (compile-time gated, default off): a
// per-container-type-pair op histogram + result-form (run-mint) counters +
// per-call operand chunk-count sums, dumped to stderr at process exit. The
// "pathological usage" detector distilled from a downstream incident where an
// accumulate-in-arbitrary-order caller silently degenerated into a run×run
// AND cascade — one instrumented run of this hook answers what previously
// took several bespoke probe cycles (pair mix, operand widths, run minting).
//
// Extended for a coverage census (operation × form-pair × cardinality-band ×
// saturation): bucketed operand-cardinality histograms, an approximate
// operand-payload-bytes tally (array: 2 bytes/element; run: conservatively
// treated like array, i.e. an upper bound, since exact run-count is not
// cheaply available here; bitset: the fixed per-chunk word block), and a
// full/near-full bitset counter for the saturated-bitset→run question. This
// stays a pure aggregate counter set — no per-call logging — so it is safe to
// leave compiled into an instrumented diagnostic build of a large workload.
#ifndef FRSR_ROARING_COMBINE_STATS
#   define FRSR_ROARING_COMBINE_STATS 0
#endif
#if FRSR_ROARING_COMBINE_STATS
namespace detail {
struct combine_stats_t {
    static constexpr char const * kind_names[ 3 ]{ "array", "run", "bitset" };
    static constexpr char const * op_names[ 3 ]{ "and", "andnot", "or" };
    // Power-of-two-ish cardinality bands; the top band is capped at the
    // per-chunk domain size (65536), which is also the "full bitset" mark.
    static constexpr std::uint32_t kBucketHi[ 7 ]{ 16, 64, 256, 1024, 4096, 16384, 65536 };
    static constexpr int kBucketCount{ 7 };
    static int bucket_of( std::uint64_t const card ) noexcept {
        for ( auto i{ 0 }; i < kBucketCount; ++i ) { if ( card <= kBucketHi[ i ] ) return i; }
        return kBucketCount - 1;
    }
    static constexpr std::uint32_t kBitsetFull{ 65536 };
    static constexpr std::uint32_t kBitsetNearFull{ 62259 }; // ~95% of 65536

    std::atomic<std::uint64_t> pairs        [ 3 ][ 3 ][ 3 ]{};   // [left kind][right kind][op: and/andnot/or]
    std::atomic<std::uint64_t> pair_min_card[ 3 ][ 3 ][ 3 ]{};   // Σ min(cardinality): element-volume bound per combo
    std::atomic<std::uint64_t> pair_bytes_l [ 3 ][ 3 ][ 3 ]{};   // Σ approx payload bytes, left operand
    std::atomic<std::uint64_t> pair_bytes_r [ 3 ][ 3 ][ 3 ]{};   // Σ approx payload bytes, right operand
    std::atomic<std::uint64_t> card_hist    [ 3 ][ 3 ][ kBucketCount ]{}; // [op][kind][bucket], both operand sides folded in
    std::atomic<std::uint64_t> results[ 3 ]{};           // result container form at emit
    std::atomic<std::uint64_t> calls{}, left_chunks{}, right_chunks{};
    std::atomic<std::uint64_t> full_bitset_operands{}, near_full_bitset_operands{};

    ~combine_stats_t() {
        std::fprintf( stderr, "[combine-stats] calls=%llu left_chunks=%llu right_chunks=%llu\n",
            (unsigned long long)calls.load(), (unsigned long long)left_chunks.load(), (unsigned long long)right_chunks.load() );
        std::fprintf( stderr, "[combine-stats] full_bitset_operands=%llu near_full_bitset_operands=%llu (>=%u/%u)\n",
            (unsigned long long)full_bitset_operands.load(), (unsigned long long)near_full_bitset_operands.load(),
            kBitsetNearFull, kBitsetFull );
        for ( auto l{ 0 }; l < 3; ++l ) for ( auto r{ 0 }; r < 3; ++r ) for ( auto o{ 0 }; o < 3; ++o ) {
            if ( auto const n{ pairs[ l ][ r ][ o ].load() } ) {
                std::fprintf( stderr, "[combine-stats]   %s x %s %s: %llu min_card_sum=%llu bytes_l=%llu bytes_r=%llu\n",
                    kind_names[ l ], kind_names[ r ], op_names[ o ], (unsigned long long)n,
                    (unsigned long long)pair_min_card[ l ][ r ][ o ].load(),
                    (unsigned long long)pair_bytes_l[ l ][ r ][ o ].load(),
                    (unsigned long long)pair_bytes_r[ l ][ r ][ o ].load() );
            }
        }
        for ( auto o{ 0 }; o < 3; ++o ) for ( auto k{ 0 }; k < 3; ++k ) {
            std::fprintf( stderr, "[combine-stats]   card_hist %s %s:", op_names[ o ], kind_names[ k ] );
            for ( auto b{ 0 }; b < kBucketCount; ++b ) {
                std::fprintf( stderr, " <=%u:%llu", kBucketHi[ b ], (unsigned long long)card_hist[ o ][ k ][ b ].load() );
            }
            std::fprintf( stderr, "\n" );
        }
        for ( auto k{ 0 }; k < 3; ++k ) {
            if ( auto const n{ results[ k ].load() } ) {
                std::fprintf( stderr, "[combine-stats]   result %s: %llu\n", kind_names[ k ], (unsigned long long)n );
            }
        }
    }
    template <typename Handle>
    static int kind_of( Handle const & h ) noexcept { return h.holds_array() ? 0 : h.holds_run() ? 1 : 2; }
    static std::uint64_t approx_bytes( int const kind, std::uint64_t const card ) noexcept {
        // array: 2-byte in-chunk offsets. run: no cheap run-count access here,
        // so treated as an upper bound identical to array (real run containers
        // are never bigger than this). bitset: fixed 65536-bit block.
        return kind == 2 ? std::uint64_t{ 65536 / 8 } : card * 2;
    }
    template <typename Handle>
    void record_pair( Handle const & l, Handle const & r, set_operation const op ) noexcept {
        auto const o{ op == set_operation::bit_and ? 0 : op == set_operation::bit_andnot ? 1 : 2 };
        auto const lk{ kind_of( l ) }, rk{ kind_of( r ) };
        auto const lc{ l.cardinality() }, rc{ r.cardinality() };
        pairs        [ lk ][ rk ][ o ].fetch_add( 1, std::memory_order_relaxed );
        pair_min_card[ lk ][ rk ][ o ].fetch_add( std::min<std::uint64_t>( lc, rc ), std::memory_order_relaxed );
        pair_bytes_l [ lk ][ rk ][ o ].fetch_add( approx_bytes( lk, lc ), std::memory_order_relaxed );
        pair_bytes_r [ lk ][ rk ][ o ].fetch_add( approx_bytes( rk, rc ), std::memory_order_relaxed );
        card_hist[ o ][ lk ][ bucket_of( lc ) ].fetch_add( 1, std::memory_order_relaxed );
        card_hist[ o ][ rk ][ bucket_of( rc ) ].fetch_add( 1, std::memory_order_relaxed );
        if ( lk == 2 ) {
            if      ( lc >= kBitsetFull     ) full_bitset_operands     .fetch_add( 1, std::memory_order_relaxed );
            else if ( lc >= kBitsetNearFull ) near_full_bitset_operands.fetch_add( 1, std::memory_order_relaxed );
        }
        if ( rk == 2 ) {
            if      ( rc >= kBitsetFull     ) full_bitset_operands     .fetch_add( 1, std::memory_order_relaxed );
            else if ( rc >= kBitsetNearFull ) near_full_bitset_operands.fetch_add( 1, std::memory_order_relaxed );
        }
    }
    template <typename Handle>
    void record_result( Handle const & h ) noexcept {
        results[ kind_of( h ) ].fetch_add( 1, std::memory_order_relaxed );
    }
    void record_call( std::uint64_t const lchunks, std::uint64_t const rchunks ) noexcept {
        calls       .fetch_add( 1     , std::memory_order_relaxed );
        left_chunks .fetch_add( lchunks, std::memory_order_relaxed );
        right_chunks.fetch_add( rchunks, std::memory_order_relaxed );
    }
};
inline combine_stats_t & combine_stats() noexcept { static combine_stats_t s; return s; }
} // namespace detail
#endif // FRSR_ROARING_COMBINE_STATS

// RunSelectionPolicy defaults to run_selection_eager (the library's historical,
// unconditional smallest-serialized-size heuristic) so every EXISTING
// instantiation — bitmap<u16>, bitmap<u32>, bitmap<u64>, and the CoW-refcounted
// bitmap<u32, default_container_set<u32>, cow_atomic_refcount> — keeps today's
// behavior byte-for-byte. Opt into run_selection_lazy (CRoaring parity: never
// auto-picks run encoding outside optimize()/optimize_for_storage()) explicitly,
// as a downstream consumer's bitmap wrapper does.
//
// Concurrency. Any number of threads may read one bitmap at the same time as long
// as none of them modifies it, for every key width - the guarantee the reference
// implementation's bitmaps give. A const member function, except optimize_run_shaped( n, touched )
// (see there), stores nothing to the bitmap: point queries (contains, and contains_bulk with a context private to the
// calling thread), cardinality, iteration, conversion to a vector, and
// the set operations that read this bitmap as an operand (the result is a new
// bitmap owned by the caller). Copying a const bitmap is such a read, and so is a
// set operation whose result shares chunk payloads with its operands, for the
// value-semantics and the atomic-refcount CowPolicy (a copy takes an atomic count
// on the shared chunk table); the unsynchronized-refcount policy updates a plain
// shared count on both, so there those need one thread at a time. Anything that
// can modify the bitmap - every non-const member - needs
// exclusive access, and a bulk_context is the caller's own state: it is not shared
// between threads.
// The chunk table is therefore always kept sorted and is searched, never cached or
// indexed lazily from a const path; a lookup accelerator may be added only if all of
// its state is repaired inside non-const operations.
template <
    std::unsigned_integral Key,
    typename ContainerSet = default_container_set<Key>,
    typename CowPolicy = cow_value_semantics,
    typename RunSelectionPolicy = run_selection_eager
>
    requires detail::valid_container_set<Key, ContainerSet>
class bitmap {
public:
    using key_type = Key;
    using container_set_type = ContainerSet;
    using cow_policy = CowPolicy;
    using run_selection_policy = RunSelectionPolicy;
    using layout_type = detail::default_layout<key_type>;
    using chunk_type = typename layout_type::chunk_type;
    using low_type = typename layout_type::low_type;
    using size_type = std::size_t;
    using array_container_type = array_container<key_type>;
    using run_container_type = run_container<key_type>;
    using bitset_container_type = bitset_container<key_type>;
    using default_container_set_type = default_container_set<key_type>;

private:
    using handle_type      = detail::container_handle<layout_type, CowPolicy>;
    using chunk_store_type = detail::chunk_store<layout_type, CowPolicy>;
    using chunk_cursor     = typename chunk_store_type::cursor;

    // Whether a copy shares the chunk table (see is_unique).
    static constexpr bool table_sharing{ chunk_store_type::table_sharing };

    // Whether add_bulk may write through the slot a context holds, where a copy shares the chunk table: only a context
    // add_impl filled may (add_impl made the table this bitmap's own, and no copy is taken while a context is alive); a
    // context contains_bulk filled (payload_private is false) takes the add_impl path once. The build that tests the
    // sharing counts every table as shared at the start of every call, which a context cannot know. (A template, so that
    // the compiled instantiations of value semantics hold no code for it.)
    template <typename Context>
    [[nodiscard]] [[gnu::always_inline]] bool context_writes( Context const & ctx ) noexcept {
#if FRSR_ROARING_TEST_SHARE_EVERY_TABLE
        return ctx.payload_private && !chunks_.must_unshare();
#else
        return ctx.payload_private;
#endif
    }

public:

    // The first cardinality a chunk holds as a bitset, one past the largest array (layout_type::array_max_cardinality);
    // every decision of a container's kind compares against it (a bitset from it, an array below it). For 16-bit lows
    // the largest array is the byte-parity point, as the reference has it (DEFAULT_MAX_SIZE).
    static constexpr size_type array_to_bitset_threshold{ layout_type::array_max_cardinality + 1 };

    struct container_statistics {
        size_type array_containers{};
        size_type run_containers{};
        size_type bitset_containers{};

        [[nodiscard]] constexpr size_type container_count() const noexcept {
            return array_containers + run_containers + bitset_containers;
        }
    };

    // What `!bitmap` is: the complement of a bitmap as an operand (see complement in interop_operands.hpp).
    using inverse_proxy = complement<bitmap>;

    // Caches the chunk a sequence of add_bulk()/contains_bulk() calls is working
    // on. `payload_private` records that this chunk's payload has already been
    // made private for this sequence, so the run's remaining adds skip the
    // copy-on-write barrier - the reference implementation's bulk context does
    // the same ([croaring-ref] deps/croaring/src/roaring.c:add_bulk_impl adds to
    // its cached container directly, having unshared it once on the miss path).
    //
    // Precondition, shared with that reference: no copy of the bitmap may be
    // taken while a context on it is alive. A copy is what re-shares a payload
    // (and, under a refcounted policy, the chunk table the context points into),
    // and a writer that has already made one private would then mutate the
    // copy's data. Callers already have to guarantee this - a copy taken during
    // any in-place write sequence would observe a half-applied one anyway - and
    // in practice it falls out of the lock discipline: writers hold the
    // exclusive lock, readers copy under a shared one. Under a refcounted policy the
    // bitmap may not be an operand of a set operation then either: a chunk that only
    // one operand holds is shared with the result, as a copy shares it. view_of( bitmap )
    // is read without that and may be an operand; reset() ends the sequence.
    //
    // A context belongs to the bitmap it was filled from. It holds the resolved slot
    // itself, as the reference caches its container, together with the chunk table's
    // generation at the time: any call that restructures the table (a chunk added or
    // removed, a set operation, a swap, a move) advances the generation, the context is then
    // stale, and the next call locates the chunk again. The slot pointer and the cursor
    // are never dereferenced before the generation has been compared.
    struct bulk_context {
        chunk_type chunk{};
        chunk_cursor at{};
        handle_type const * slot{ nullptr };   // nullptr: nothing is cached
        std::uint32_t generation{ 0 };
        bool payload_private{ false };

        void reset() noexcept { slot = nullptr; payload_private = false; }
    };

    // The context of a sequence of contains_bulk() calls on a bitmap that does not change meanwhile. Beside the chunk it
    // keeps the last answer and the range of keys that have the same answer: the run the last key was in, or the gap
    // between two runs, two array values or two chunks. A call inside that range costs a subtraction and a compare and
    // reads nothing of the bitmap. A bitset gives no range: while the chunk is one, the context keeps its words and a
    // call tests a bit.
    //
    // It pays when most keys lie in the range of the key before them, or in one bitset: a walk over ascending keys through
    // long runs and wide gaps. A key inside the range takes 0.1 to 0.3 of the time it takes with a bulk_context,
    // a key in the bitset 0.4 to 0.85 of it. A key outside the range takes longer than with a bulk_context, because the
    // range is looked for along with the answer: up to 1.8 times as long (2.3 times over runs shorter than the step from
    // key to key), and 2 to 4 times for keys in random order in a chunk of one run (x86-64,
    // bench/bulk_membership_bench.cpp). Ascending keys lose as well when each has a range of its own, as the values of an
    // array have. For such keys use a bulk_context, or contains() for random ones.
    //
    // It is valid as an iterator is: until the bitmap is destroyed or a member that can change it is called, even one
    // that finds nothing to change (and optimize_run_shaped( .., touched ), although it is const). The exceptions are a
    // move and a swap: the context then belongs to the bitmap that holds the keys afterwards. It is not valid for a copy
    // of the bitmap. A default-constructed context (or one it is assigned from) starts anew, on any bitmap.
    //
    // Nothing notices a context that is used when it is not valid: the call may give an old answer, and it may read
    // memory that has been freed. A build with FRSR_ROARING_CHECK_BULK_CONTEXTS (Debug and DevRelease by default) ends
    // the program at that call instead. A bulk_context, which notices a restructured chunk table, is the one for a
    // sequence that also writes.
    struct const_bulk_context {
        key_type            first{};           // `answer` holds for [first, first + length); length 0: no range is kept
        key_type            length{};
        std::uint64_t const * words{ nullptr }; // of the container of `chunk` if it is a bitset, else nullptr
        handle_type const * slot{ nullptr };   // the container of `chunk`, at `at` in the table; nullptr: none is held
        chunk_cursor        at{};
        chunk_type          chunk{};
        bool                answer{ false };
#if FRSR_ROARING_CHECK_BULK_CONTEXTS
        std::uint64_t       version{ 0 };      // of the chunk table when the context was last used
#endif

        // Takes the range [from, to] of keys with the answer. All keys of the type are one more than `length` can count: the
        // last of them is then left out, and asks again.
        bool keep( key_type const from, key_type const to, bool const present ) noexcept {
            auto const beyond_first{ static_cast<key_type>( to - from ) };
            first  = from;
            length = static_cast<key_type>( beyond_first + ( beyond_first != std::numeric_limits<key_type>::max() ) );
            answer = present;
            return present;
        }
    };

    // Reads the bitmap it was taken from: a call of any non-const member of that bitmap, a move or a swap of it, and
    // optimize_run_shaped( n, touched ) end the life of all its iterators. To remove keys while visiting them, collect them
    // and call remove_many().
    class const_iterator {
    public:
        using value_type = key_type;
        using difference_type = std::ptrdiff_t;
        using iterator_category = std::forward_iterator_tag;
        using iterator_concept = std::forward_iterator_tag;

        const_iterator() = default;

        [[nodiscard]] value_type operator*() const noexcept { return current_value_; }

        const_iterator & operator++() {
            advance();
            return *this;
        }

        const_iterator operator++( int ) {
            auto copy{ *this };
            ++( *this );
            return copy;
        }

        [[nodiscard]] friend bool operator==( const_iterator const & lhs, const_iterator const & rhs ) noexcept {
            return lhs.owner_ == rhs.owner_ && lhs.chunk_ == rhs.chunk_ && lhs.current_low_ == rhs.current_low_;
        }

    private:
        friend class bitmap;

        explicit const_iterator( bitmap const * owner, bool at_begin ) : owner_{ owner } {
            if ( owner_ == nullptr ) {
                return;
            }
            if ( at_begin ) {
                seek_first();
            } else {
                finish();
            }
        }

        void finish() noexcept {
            owner_ = nullptr;
            chunk_ = chunk_cursor{};
            current_low_ = {};
            position_ = 0;
            current_value_ = {};
        }

        void seek_first() noexcept {
            chunk_ = owner_->chunks_.begin();
            current_low_ = detail::container_first( owner_->chunks_.slot( chunk_ ) );
            position_ = 0;
            current_value_ = layout_type::compose( owner_->chunks_.key( chunk_ ), current_low_ );
        }

        void advance() noexcept {
            if ( owner_ == nullptr ) {
                return;
            }

            if ( auto const next_low{ detail::container_next_after( owner_->chunks_.slot( chunk_ ), current_low_, position_ ) }; next_low != layout_type::no_next ) {
                current_low_ = static_cast<low_type>( next_low );
                current_value_ = layout_type::compose( owner_->chunks_.key( chunk_ ), current_low_ );
                return;
            }

            ++chunk_;
            if ( chunk_ != owner_->chunks_.end() ) {
                current_low_ = detail::container_first( owner_->chunks_.slot( chunk_ ) );
                position_ = 0;
                current_value_ = layout_type::compose( owner_->chunks_.key( chunk_ ), current_low_ );
                return;
            }

            finish();
        }

        bitmap const * owner_{};
        chunk_cursor chunk_{};
        low_type current_low_{};
        std::uint32_t position_{};  // where current_low_ sits in its container (see container_next_after)
        value_type current_value_{};
    };

    bitmap() = default;

    bitmap( bitmap const & ) noexcept( detail::allocation_failure_terminates ) = default;

    // The moved-from bitmap is empty and can be used as a new one, and a bulk_context on it is stale.
    bitmap( bitmap && other ) noexcept : bitmap{} { swap( other ); }

    bitmap & operator=( bitmap const & other ) noexcept( detail::allocation_failure_terminates ) {
        if ( this != &other ) [[likely]] {
            bitmap copy{ other };
            swap( copy );
        }
        return *this;
    }

    // As the move construction; what this bitmap held is released here. Moving a bitmap into itself changes nothing.
    bitmap & operator=( bitmap && other ) noexcept {
        bitmap moved{ std::move( other ) };
        swap( moved );
        return *this;
    }

    ~bitmap() = default;

    // The !same_as<bitmap> constraint keeps this greedy template from hijacking
    // copies from NON-CONST lvalues (bitmap models input_range of key_type, so
    // without it `bitmap c{ mutable_src }` would prefer Range&& over
    // bitmap const & and rebuild every container element-by-element —
    // O(cardinality) decode + fresh payload allocations instead of a zero-alloc
    // CoW copy).
    template <std::ranges::input_range Range>
        requires std::convertible_to<std::ranges::range_reference_t<Range>, key_type>
              && ( !std::same_as<std::remove_cvref_t<Range>, bitmap> )
    explicit bitmap( Range && values ) noexcept( detail::allocation_failure_terminates && detail::nothrow_key_range<Range, key_type> ) {
        add_many( std::forward<Range>( values ) );
    }

    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    // In a build with table sharing on (FRSR_ROARING_TABLE_SHARING=1, table_sharing_policy.hpp), under a refcounted
    // CowPolicy a copy of a bitmap whose chunk keys are 16 bits wide (a key of up to 32 bits) shares the chunk table
    // with the bitmap it was copied from instead of copying it: a copy costs one count on the table.
    // The first call that changes either of them gives it a table of its own (copying the table then, as a copy did
    // before), and a call that would change nothing leaves the table shared. Whether no other bitmap holds this
    // bitmap's table:
    // (Templates, so that the library's compiled instantiations hold no code for them.)
    template <typename Self>
    [[nodiscard]] bool is_unique( this Self const & self ) noexcept { return !self.chunks_.shared(); }
    // Whether this bitmap and `other` hold the same chunk table (they are then equal).
    template <typename Self>
    [[nodiscard]] bool shares_storage_with( this Self const & self, bitmap const & other ) noexcept { return self.chunks_.shares_storage_with( other.chunks_ ); }

    // How many chunks (containers) the bitmap holds. (A template, so that the compiled instantiations hold no code
    // for it.)
    template <typename Self>
    [[nodiscard]] size_type container_count( this Self const & self ) noexcept { return self.chunks_.size(); }

    [[nodiscard]] bool test( key_type const value ) const noexcept { return contains( value ); }
    // Not meaningful while the bitmap is in the middle of a lazy fold (see bulk_or_intermediate).
    [[nodiscard]] size_type size() const noexcept { assert( !counts_deferred() ); return size_; }
    [[nodiscard]] size_type byte_size() const noexcept;

    // Administrative charge per chunk in data_byte_size(), fixed at the reference
    // format's descriptor width rather than at this implementation's handle width.
    static constexpr size_type chunk_descriptor_bytes{ 8 };

    // Size estimate for ordering a multi-way fold: the set data each chunk holds,
    // plus one fixed descriptor charge per chunk so that a bitmap made of many
    // nearly empty chunks is not judged free.
    //
    // Deliberately excludes the container handles. A handle is 32 bytes of index
    // belonging to this implementation — four times the descriptor charge — so
    // counting it makes a sparse many-chunk bitmap look several times heavier than
    // the data it actually holds, which reorders a smallest-data-first fold away
    // from the smallest data. byte_size() answers the other question, how much
    // memory the bitmap occupies, and is the wrong key for a cost heuristic.
    [[nodiscard]] size_type data_byte_size() const noexcept;
    // data_byte_size() read off at most eight evenly spaced chunks and scaled to the chunk count: a cost
    // key for ordering a fold when the operands' chunk tables are too long to walk once per call. Exact for
    // a bitmap of up to eight chunks. Constant time for the flat (16-bit key) table; a wide-key bitmap
    // has no random access to its chunks and answers with data_byte_size().
    [[nodiscard]] size_type estimated_data_byte_size() const noexcept;
    // Has to be called, and to return nullptr, before any other use of a bitmap loaded from bytes of unknown origin, in any
    // of the formats: the loaders check bounds only. Runs that touch are among what it refuses, as the reference does: no
    // operation leaves them, and none expects them.
    //
    // Checks the structural invariants the set operations and the portable format rely on, and returns a
    // short description of the first one that does not hold, or nullptr when they all do. The portable
    // format tells an array from a bitset by cardinality alone, so an array above the array limit is not a
    // legal container however its values are ordered. A bitmap in the middle of a bulk_or_intermediate
    // fold carries stale bitset cardinalities and size by design and is reported as broken until it is
    // finished. With canonical_kinds, a bitset at or below the array limit is reported too: the kind a
    // result of a set operation settles in is then a function of its cardinality, not of the operation's
    // path. Linear in the bitmap's size: a debugging and testing aid, never a hot-path check, and the
    // check of a bitmap that portable_deserialize() loaded from bytes of unknown origin, which
    // leaves the checks of the values and their counts to it (the reference's roaring_bitmap_internal_validate).
    [[nodiscard]] char const * validate( bool const canonical_kinds = false ) const noexcept;

    [[nodiscard]] container_statistics statistics() const noexcept;
    [[nodiscard]] key_type front() const noexcept { return *begin(); }
    [[nodiscard]] key_type back() const noexcept;

    void clear() noexcept {
        chunks_.clear();
        size_ = 0;
    }
    // Scratch reuse (CRoaring persistent-dst analog): logically empty, but the
    // container payloads are retired for chunk_store::take_retired() reuse by
    // the next materializing run instead of being freed (and immediately
    // reallocated) on every *_into combine.
    void clear_keep_capacity() noexcept {
        chunks_.clear_retiring_slots();
        size_ = 0;
    }
    // clear_keep_capacity() for the operation that fills the scratch afresh on every call (union_into).
    [[ gnu::always_inline ]] void clear_keep_capacity_in_place() noexcept {
        chunks_.clear_retiring_slots_in_place();
        size_ = 0;
    }

public:

    // A pure binary search over the chunk keys, nothing written, so concurrent readers of one
    // bitmap are safe. [croaring-ref] roaring_bitmap_contains -> containerptr_roaring is
    // likewise a read-only container lookup; amortization is opt-in through
    // roaring_bitmap_contains_bulk, mirrored here by contains_bulk.
    [[nodiscard]] [[gnu::always_inline]] bool contains( key_type const value ) const noexcept {
        auto const chunk{ layout_type::chunk_key( value ) };
        auto const at{ chunks_.find( chunk ) };
        if ( at == chunks_.end() ) { return false; }
        return detail::container_contains( chunks_.slot( at ), layout_type::low_key( value ) );
    }

    [[nodiscard]] bool contains_bulk( bulk_context & ctx, key_type const value ) const noexcept;

    // The two lookups for a caller that knows the order of its keys (lookup_order.hpp): pass lookup_order::random for keys in
    // random order. (Templates, so that the compiled instantiations hold no code for them.)
    template <typename Self>
    [[ nodiscard, gnu::always_inline ]] bool contains( this Self const & self, key_type const value, lookup_order const order ) noexcept {
        auto const at{ self.chunks_.find( layout_type::chunk_key( value ) ) };
        return at != self.chunks_.end() && detail::container_contains( self.chunks_.slot( at ), layout_type::low_key( value ), order );
    }
    template <typename Self>
    [[ nodiscard, gnu::always_inline ]] bool contains_bulk( this Self const & self, bulk_context & ctx, key_type const value, lookup_order const order ) noexcept {
        return order == lookup_order::random
            ? self.template contains_bulk_as<lookup_order::random   >( ctx, value )
            : self.template contains_bulk_as<lookup_order::ascending>( ctx, value );
    }

    [[nodiscard]] [[gnu::always_inline]] bool contains_bulk( const_bulk_context & ctx, key_type const value ) const noexcept {
#if FRSR_ROARING_CHECK_BULK_CONTEXTS
        if ( ( ctx.length != 0 || ctx.slot != nullptr ) && ctx.version != chunks_.version() ) [[unlikely]] {
            assert( !"a const_bulk_context was used after its bitmap changed, or on another bitmap" );
            std::abort();   // where assertions are off
        }
        ctx.version = chunks_.version();
#endif
#if FRSR_ROARING_ENABLE_BULK_ANSWER_RANGE
        if ( static_cast<key_type>( value - ctx.first ) < ctx.length ) [[likely]] { return ctx.answer; }
        if ( ctx.words != nullptr && ctx.chunk == layout_type::chunk_key( value ) ) {
            auto const low{ layout_type::low_key( value ) };
            return ( ( ctx.words[ low / 64U ] >> ( low % 64U ) ) & 1U ) != 0;
        }
#endif
        return contains_outside_range( ctx, value );
    }

    [[nodiscard]] bool add( key_type const value ) noexcept( detail::allocation_failure_terminates ) {
        FRSR_ROARING_WRITE_SCOPE;
        return add_impl( value, nullptr );
    }

    // The context-hit lane is the whole function for a run of adds into one
    // chunk, as the reference's add_bulk_impl is: the cached chunk is checked
    // and the value goes straight into its container. Everything else (a new
    // chunk) is the shared add_impl.
    // [croaring-ref] deps/croaring/src/roaring.c:add_bulk_impl
    [[nodiscard]] bool add_bulk( bulk_context & ctx, key_type const value ) noexcept( detail::allocation_failure_terminates );

    [[nodiscard]] bool remove( key_type const value ) noexcept( detail::allocation_failure_terminates ) {
        FRSR_ROARING_WRITE_SCOPE;
        if constexpr ( table_sharing ) {
            if ( unchanged_while_shared( [ this, value ] { return !contains( value FRSR_ROARING_ASCENDING_ARGUMENT ); } ) ) {
                return false;
            }
        }
        auto const chunk{ layout_type::chunk_key( value ) };
        auto const low{ layout_type::low_key( value ) };
        auto const at{ chunks_.lower_bound( chunk ) };
        if ( at == chunks_.end() || chunks_.key( at ) != chunk ) { return false; }
        if ( !detail::container_remove( chunks_.slot( at ), low ) ) { return false; }

        --size_;
        if ( detail::container_size( chunks_.slot( at ) ) == 0 ) {
            // [croaring-ref] deps/croaring/src/roaring_array.c:ra_remove_at_index
            chunks_.erase( at );
        }
        return true;
    }

    [[nodiscard]] bool try_add( key_type const value ) noexcept( detail::allocation_failure_terminates ) { return add( value ); }
    [[nodiscard]] bool try_remove( key_type const value ) noexcept( detail::allocation_failure_terminates ) { return remove( value ); }

    [[nodiscard]] bool intersects( bitmap const & other ) const noexcept;

    // ---- operations against operands that are not bitmaps: keys in a span or any range, std::bitset and
    // dynamic bit-sets, raw bit words, key intervals. See interop_operands.hpp for the operand kinds and
    // interop.hpp for how they are applied. Keys of an operand that key_type cannot hold are not members.
    //
    // and_with / or_with / andnot_with (and &= |= -=) update this bitmap; they accept a bitmap too, so that
    // the name works for every operand.

    template <interop_operand Operand>
    bitmap & and_with( Operand const & operand ) noexcept( detail::allocation_failure_terminates && detail::interop_nothrow_v<Operand> ) { interop_dispatch<detail::interop_op::and_with>( *this, operand ); return *this; }
    template <interop_operand Operand>
    bitmap & or_with( Operand const & operand ) noexcept( detail::allocation_failure_terminates && detail::interop_nothrow_v<Operand> ) { interop_dispatch<detail::interop_op::or_with>( *this, operand ); return *this; }
    template <interop_operand Operand>
    bitmap & andnot_with( Operand const & operand ) noexcept( detail::allocation_failure_terminates && detail::interop_nothrow_v<Operand> ) { interop_dispatch<detail::interop_op::andnot_with>( *this, operand ); return *this; }
    // Keeps the keys that are in exactly one of this bitmap and the operand. With a key_range this is the flip of
    // the interval.
    template <interop_operand Operand>
    bitmap & xor_with( Operand const & operand ) noexcept( detail::allocation_failure_terminates && detail::interop_nothrow_v<Operand> ) { interop_dispatch<detail::interop_op::xor_with>( *this, operand ); return *this; }
    bitmap & and_with   ( bitmap const & other ) noexcept( detail::allocation_failure_terminates ) { return *this &= other; }
    bitmap & or_with    ( bitmap const & other ) noexcept( detail::allocation_failure_terminates ) { return *this |= other; }
    bitmap & andnot_with( bitmap const & other ) noexcept( detail::allocation_failure_terminates ) { return *this -= other; }
    bitmap & xor_with   ( bitmap const & other ) noexcept( detail::allocation_failure_terminates ) { return *this ^= other; }

    template <interop_operand Operand>
    bitmap & operator&=( Operand const & operand ) noexcept( detail::allocation_failure_terminates && detail::interop_nothrow_v<Operand> ) { return and_with( operand ); }
    template <interop_operand Operand>
    bitmap & operator|=( Operand const & operand ) noexcept( detail::allocation_failure_terminates && detail::interop_nothrow_v<Operand> ) { return or_with( operand ); }
    template <interop_operand Operand>
    bitmap & operator-=( Operand const & operand ) noexcept( detail::allocation_failure_terminates && detail::interop_nothrow_v<Operand> ) { return andnot_with( operand ); }
    template <interop_operand Operand>
    bitmap & operator^=( Operand const & operand ) noexcept( detail::allocation_failure_terminates && detail::interop_nothrow_v<Operand> ) { return xor_with( operand ); }

    // Whether this bitmap and the operand share a key.
    template <interop_operand Operand>
    [[nodiscard]] bool intersects( Operand const & operand ) const noexcept( detail::interop_nothrow_v<Operand> ) { return interop_dispatch<detail::interop_op::intersects>( *this, operand ); }
    // How many keys this bitmap and the operand share (each key once, whatever the operand repeats).
    template <interop_operand Operand>
    [[nodiscard]] size_type and_cardinality( Operand const & operand ) const noexcept( detail::interop_nothrow_v<Operand> ) { return interop_dispatch<detail::interop_op::and_cardinality>( *this, operand ); }
    [[nodiscard]] size_type and_cardinality( bitmap const & other ) const;
    // How many keys are in exactly one of this bitmap and the operand.
    template <interop_operand Operand>
    [[nodiscard]] size_type xor_cardinality( Operand const & operand ) const noexcept( detail::interop_nothrow_v<Operand> ) { return interop_dispatch<detail::interop_op::xor_cardinality>( *this, operand ); }
    // Whether every key of this bitmap is in the operand.
    template <interop_operand Operand>
    [[nodiscard]] bool is_subset_of( Operand const & operand ) const noexcept( detail::interop_nothrow_v<Operand> ) { return interop_dispatch<detail::interop_op::is_subset_of>( *this, operand ); }
    [[nodiscard]] bool is_subset_of( bitmap const & other ) const;
    // Whether every key of the operand is in this bitmap.
    template <interop_operand Operand>
    [[nodiscard]] bool is_superset_of( Operand const & operand ) const noexcept( detail::interop_nothrow_v<Operand> ) { return interop_dispatch<detail::interop_op::is_superset_of>( *this, operand ); }
    [[nodiscard]] bool is_superset_of( bitmap const & other ) const { return other.is_subset_of( *this ); }
    // Whether this bitmap and the operand hold the same keys.
    template <interop_operand Operand>
    [[nodiscard]] bool equals( Operand const & operand ) const noexcept( detail::interop_nothrow_v<Operand> ) { return interop_dispatch<detail::interop_op::equals>( *this, operand ); }
    [[nodiscard]] bool equals( bitmap const & other ) const { return size_ == other.size_ && is_subset_of( other ); }

    // ---- against the complement of an operand (`!x`, `complement_of( x )`; see interop_operands.hpp). Each of these
    // is the operation it is rewritten to; none builds the complement.
    // The result of a union or an exclusive-or with a complement is the rest of the key space and is wanted for
    // no operand but an interval, and the queries that would walk the whole complement are not offered.
#if defined( __cpp_deleted_function ) && __cpp_deleted_function >= 202403L
#   define FRSR_ROARING_DELETED_COMPLEMENT( WHY ) delete( WHY )
#else
#   define FRSR_ROARING_DELETED_COMPLEMENT( WHY ) delete
#endif
    template <complementable Operand>
    bitmap & and_with( complement<Operand> const & c ) noexcept( detail::allocation_failure_terminates && detail::complement_mutation_nothrow_v<Operand> ) { return andnot_with( c.operand ); }
    template <complementable Operand>
    bitmap & andnot_with( complement<Operand> const & c ) noexcept( detail::allocation_failure_terminates && detail::complement_mutation_nothrow_v<Operand> ) { return and_with( c.operand ); }
    // The two intervals outside the interval.
    bitmap & or_with( complement<key_range> const & c ) noexcept( detail::allocation_failure_terminates ) {
        auto const [ below, above ]{ detail::outside( c.operand ) };
        or_with( below );
        return or_with( above );
    }
    bitmap & xor_with( complement<key_range> const & c ) noexcept( detail::allocation_failure_terminates ) {
        auto const [ below, above ]{ detail::outside( c.operand ) };
        xor_with( below );
        return xor_with( above );
    }
    template <typename Operand>
    bitmap & or_with( complement<Operand> const & ) = FRSR_ROARING_DELETED_COMPLEMENT( "the union with the complement of an operand is the rest of the key space: only the complement of a key_range is offered" );
    template <typename Operand>
    bitmap & xor_with( complement<Operand> const & ) = FRSR_ROARING_DELETED_COMPLEMENT( "the exclusive-or with the complement of an operand is the rest of the key space: only the complement of a key_range is offered" );

    template <complementable Operand>
    bitmap & operator&=( complement<Operand> const & c ) noexcept( detail::allocation_failure_terminates && detail::complement_mutation_nothrow_v<Operand> ) { return and_with( c ); }
    template <complementable Operand>
    bitmap & operator-=( complement<Operand> const & c ) noexcept( detail::allocation_failure_terminates && detail::complement_mutation_nothrow_v<Operand> ) { return andnot_with( c ); }
    bitmap & operator|=( complement<key_range> const & c ) noexcept( detail::allocation_failure_terminates ) { return or_with( c ); }
    bitmap & operator^=( complement<key_range> const & c ) noexcept( detail::allocation_failure_terminates ) { return xor_with( c ); }
    template <typename Operand>
    bitmap & operator|=( complement<Operand> const & ) = FRSR_ROARING_DELETED_COMPLEMENT( "the union with the complement of an operand is the rest of the key space: only the complement of a key_range is offered" );
    template <typename Operand>
    bitmap & operator^=( complement<Operand> const & ) = FRSR_ROARING_DELETED_COMPLEMENT( "the exclusive-or with the complement of an operand is the rest of the key space: only the complement of a key_range is offered" );

    // Whether this bitmap has a key outside the operand; how many.
    template <complementable Operand>
    [[nodiscard]] bool intersects( complement<Operand> const & c ) const noexcept( detail::complement_query_nothrow_v<Operand> ) { return !is_subset_of( c.operand ); }
    template <complementable Operand>
    [[nodiscard]] size_type and_cardinality( complement<Operand> const & c ) const noexcept( detail::complement_query_nothrow_v<Operand> ) { return size() - and_cardinality( c.operand ); }
    // Whether no key of this bitmap is in the operand.
    template <complementable Operand>
    [[nodiscard]] bool is_subset_of( complement<Operand> const & c ) const noexcept( detail::complement_query_nothrow_v<Operand> ) { return !intersects( c.operand ); }
    template <typename Operand>
    [[nodiscard]] size_type xor_cardinality( complement<Operand> const & ) const = FRSR_ROARING_DELETED_COMPLEMENT( "the complement of an operand is the rest of the key space: its exclusive-or cardinality is not offered" );
    template <typename Operand>
    [[nodiscard]] bool is_superset_of( complement<Operand> const & ) const = FRSR_ROARING_DELETED_COMPLEMENT( "the complement of an operand is the rest of the key space: no bitmap is expected to hold it" );
    template <typename Operand>
    [[nodiscard]] bool equals( complement<Operand> const & ) const = FRSR_ROARING_DELETED_COMPLEMENT( "the complement of an operand is the rest of the key space: no bitmap is expected to equal it" );
#undef FRSR_ROARING_DELETED_COMPLEMENT

    // ---- sizes of combinations and the strict subset, without building the combination (the operand is a bitmap, a
    // view of one or an interval where its size is needed; both sides are finished bitmaps).
    // How many keys of this bitmap are not in the operand. [croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_andnot_cardinality
    template <complementable Operand>
    [[nodiscard]] size_type andnot_cardinality( Operand const & operand ) const noexcept( detail::complement_query_nothrow_v<Operand> ) { return size() - and_cardinality( operand ); }
    // How many keys of this bitmap are in the operand's complement: the ones the operand has.
    template <complementable Operand>
    [[nodiscard]] size_type andnot_cardinality( complement<Operand> const & c ) const noexcept( detail::complement_query_nothrow_v<Operand> ) { return and_cardinality( c.operand ); }
    // How many keys are in this bitmap or the operand. [croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_or_cardinality
    // (An interval that holds every 64-bit key has a size no size_type can hold: not a valid operand here.)
    template <typename Operand>
        requires ( std::same_as<Operand, bitmap> || std::same_as<Operand, typed_view<bitmap>> || std::same_as<Operand, key_range> )
    [[nodiscard]] size_type or_cardinality( Operand const & operand ) const noexcept( detail::complement_query_nothrow_v<Operand> ) {
        return size() + operand_size( operand ) - and_cardinality( operand );
    }
    // |this & operand| / |this | operand|, NaN for two empty sets, as the reference. [croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_jaccard_index
    template <typename Operand>
        requires ( std::same_as<Operand, bitmap> || std::same_as<Operand, typed_view<bitmap>> || std::same_as<Operand, key_range> )
    [[nodiscard]] double jaccard_index( Operand const & operand ) const noexcept( detail::complement_query_nothrow_v<Operand> ) {
        auto const common{ and_cardinality( operand ) };
        return static_cast<double>( common ) / ( static_cast<double>( size() ) + operand_size_as_double( operand ) - static_cast<double>( common ) );
    }
    // Whether every key of this bitmap is in the operand and the operand has more. [croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_is_strict_subset
    template <typename Operand>
        requires ( std::same_as<Operand, bitmap> || std::same_as<Operand, typed_view<bitmap>> || std::same_as<Operand, key_range> )
    [[nodiscard]] bool is_strict_subset_of( Operand const & operand ) const noexcept( detail::complement_query_nothrow_v<Operand> ) {
        return operand_has_more_than( operand, size() ) && is_subset_of( operand );
    }
    template <interop_operand Operand>
        requires ( !std::same_as<Operand, typed_view<bitmap>> && !std::same_as<Operand, key_range> )
    [[nodiscard]] bool is_strict_subset_of( Operand const & operand ) const noexcept( detail::interop_nothrow_v<Operand> ) {
        return is_subset_of( operand ) && !equals( operand );
    }

    // The half-open interval [lo, hi) (empty if hi <= lo); the whole key space and intervals that run to the
    // largest key are key_range::all() / key_range::from( lo ), through the operations above.
    [[nodiscard]] bool      intersects_range    ( key_type const lo, key_type const hi ) const noexcept { return intersects( key_range::half_open( lo, hi ) ); }
    // Whether every key of [lo, hi) is in this bitmap (true for an empty interval).
    [[nodiscard]] bool      contains_range      ( key_type const lo, key_type const hi ) const noexcept { return is_superset_of( key_range::half_open( lo, hi ) ); }
    [[nodiscard]] size_type cardinality_in_range( key_type const lo, key_type const hi ) const noexcept { return and_cardinality( key_range::half_open( lo, hi ) ); }
    // Keeps only the keys of [lo, hi).
    bitmap &                and_range           ( key_type const lo, key_type const hi )       noexcept( detail::allocation_failure_terminates ) { return and_with( key_range::half_open( lo, hi ) ); }


    [[ gnu::hot ]] void add_many_sorted( std::span<key_type const> const sorted_values ) noexcept( detail::allocation_failure_terminates );

    // Removes the values, which must be in ascending order; a value may repeat. Out-of-order input is a precondition
    // violation: it is asserted in debug builds and in release builds the result is unspecified (values that follow
    // a larger one may be missed). remove_many() takes any order.
    [[ gnu::hot ]] void remove_many_sorted( std::span<key_type const> const sorted_values ) noexcept( detail::allocation_failure_terminates );

    // The values in any order, possibly repeated; a contiguous range of key_type reaches these through add_many /
    // remove_many, and the cost of the sort and the merge is paid in the library, not in the caller.
    [[ gnu::hot ]] void add_many_unsorted( std::span<key_type const> values ) noexcept( detail::allocation_failure_terminates );
    [[ gnu::hot ]] void remove_many_unsorted( std::span<key_type const> values ) noexcept( detail::allocation_failure_terminates );

    template <std::ranges::input_range Range>
        requires std::convertible_to<std::ranges::range_reference_t<Range>, key_type>
    [[ gnu::hot ]] void add_many( Range && values ) noexcept( detail::allocation_failure_terminates && detail::nothrow_key_range<Range, key_type> ) {
        FRSR_ROARING_WRITE_SCOPE;
        if constexpr ( detail::contiguous_key_values<Range, key_type> ) {
            add_many_unsorted( std::span<key_type const>{ std::ranges::data( values ), static_cast<std::size_t>( std::ranges::size( values ) ) } );
            return;
        }
        if ( try_add_many_single_chunk_dense( values ) ) {
            return;
        }

        detail::heap_vector<key_type> sorted_values;
        if constexpr ( requires { std::ranges::size( values ); } ) {
            sorted_values.reserve( static_cast<std::uint32_t>( std::ranges::size( values ) ) );
        }
        for ( auto && value : values ) {
            sorted_values.push_back( static_cast<key_type>( value ) );
        }
        std::ranges::sort( sorted_values );
        if ( empty() ) {
            add_sorted_many( sorted_values );
        } else {
            add_many_sorted( sorted_values );
        }
    }

    template <std::ranges::input_range Range>
        requires std::convertible_to<std::ranges::range_reference_t<Range>, key_type>
    [[ gnu::hot ]] void remove_many( Range && values ) noexcept( detail::allocation_failure_terminates && detail::nothrow_key_range<Range, key_type> ) {
        if constexpr ( detail::contiguous_key_values<Range, key_type> ) {
            remove_many_unsorted( std::span<key_type const>{ std::ranges::data( values ), static_cast<std::size_t>( std::ranges::size( values ) ) } );
            return;
        }
        detail::heap_vector<key_type> sorted_values;
        if constexpr ( requires { std::ranges::size( values ); } ) {
            sorted_values.reserve( static_cast<std::uint32_t>( std::ranges::size( values ) ) );
        }
        for ( auto && value : values ) {
            sorted_values.push_back( static_cast<key_type>( value ) );
        }
        std::ranges::sort( sorted_values );
        remove_many_sorted( sorted_values );
    }

    // Adds ascending keys (a key may be repeated). The chunks past the last one held are appended, each built in its final
    // form at once: a bitset from `bitset_threshold` keys on, which is at most the default.
    void add_sorted_many(
        std::span<key_type const> const sorted_values,
        std::uint16_t const bitset_threshold = static_cast<std::uint16_t>( array_to_bitset_threshold )
    );

    void add_closed_range( key_type const begin_value, key_type const end_value ) noexcept( detail::allocation_failure_terminates );

    void remove_closed_range( key_type const begin_value, key_type const end_value ) noexcept( detail::allocation_failure_terminates );

    void flip_closed_range( key_type const begin_value, key_type const end_value ) noexcept( detail::allocation_failure_terminates );

    // f( value ) for every value, in ascending order.
    template <typename F>
    void for_each( F && f ) const {
        for ( auto at{ chunks_.begin() }; at != chunks_.end(); ++at ) {
            auto const chunk_key{ chunks_.key( at ) };
            detail::container_for_each( chunks_.slot( at ), chunk_key, f );
        }
    }

    // f( first, last ) for every range of consecutive values, both ends included, in ascending order. The ranges are the
    // longest there are: two that touch, across the border of two chunks as well, are given as one.
    // [croaring-ref] deps/croaring/src/roaring.c:roaring_uint32_iterator_read_ranges
    template <typename F>
    void for_each_range( F && f ) const {
        auto at{ chunks_.begin() };
        if ( at == chunks_.end() ) {
            return;
        }
        // The range being put together is [ first, next ), empty at the start and so ready to be joined by the first value.
        // Only the largest key makes `next` wrap to 0, and nothing follows it.
        auto first{ layout_type::compose( chunks_.key( at ), detail::container_first( chunks_.slot( at ) ) ) };
        auto next { first };
        for ( ; at != chunks_.end(); ++at ) {
            detail::container_for_each_range( chunks_.slot( at ), chunks_.key( at ), [ & ]( key_type const from, key_type const to ) {
                if ( from != next ) {
                    f( first, static_cast<key_type>( next - 1U ) );
                    first = from;
                }
                next = static_cast<key_type>( to + 1U );
            } );
        }
        f( first, static_cast<key_type>( next - 1U ) );
    }

    // Decodes into a CALLER-OWNED buffer (which must hold size() values) and returns
    // how many were written. The buffer-owning form is the primitive: a caller that
    // decodes repeatedly — a read path handing values out to its own consumer — keeps
    // one buffer instead of paying an allocation and, more expensively, the first-touch
    // page faults of a fresh one on every call.
    // [croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_to_uint32_array
    // Placed on a 4 KiB boundary, so that its loop over the chunks lies within one page wherever the linker puts it. With a
    // page boundary inside that loop, a Zen 5 core decodes small array containers 8% slower, and 25% slower while its other
    // hardware thread is busy.
    [[ gnu::hot, gnu::aligned( 4096 ) ]] std::size_t to_array_into( std::span<key_type> const out ) const;

    // The keys in a vector. A bitmap can hold more keys than the vector's size type counts (2^32 of them or more, where
    // the vector counts in 32 bits, as psi::vm's does): the call then fails the way an allocation does. to_array_into()
    // has no such limit.
    [[nodiscard]] detail::heap_vector<key_type> to_vector() const;
    [[nodiscard]] detail::heap_vector<key_type> to_array() const { return to_vector(); }

#if defined(FRSR_ROARING_HAS_PSI_VM) && defined(FRSR_ROARING_ENABLE_VM_VECTOR_SERIALIZATION)
    using serialized_byte_vector = psi::vm::vm_vector<std::byte, std::uint32_t>;
#else
    using serialized_byte_vector = std::vector<std::byte>;
#endif

    struct serialized_header {
        std::uint32_t magic{};
        std::uint16_t key_bits{};
        std::uint16_t reserved{};
        std::uint64_t value_count{};
    };

    struct frozen_header {
        std::uint32_t magic{};
        std::uint16_t key_bits{};
        std::uint16_t version{};   // frozen_format_version; the format is a compatibility surface (persistent_bitmap)
        std::uint32_t chunk_count{};
        std::uint64_t value_count{};
    };

    struct frozen_chunk_index {
        std::uint64_t chunk{};
        std::uint32_t payload_offset{};
        std::uint32_t payload_bytes{};
        std::uint32_t payload_count{};
        std::uint32_t cardinality{};
        std::uint8_t container_kind{};
        std::uint8_t reserved[ 3 ]{};
        std::uint32_t base{};   // version 2: the number of values in all earlier chunks; zero in version 1
    };

    enum class frozen_container_kind : std::uint8_t {
        array = 1,
        run = 2,
        bitset = 3
    };

    class frozen_view {
    public:
        frozen_view() = default;

        // The result of a rank lookup in one chunk: the number of values below the probe, and whether the probe is present.
        struct position {
            std::uint32_t below;
            bool          present;
        };

        [[nodiscard]] explicit operator bool() const noexcept { return header_ != nullptr; }
        // Whether the image carries the rank data (format version 2).
        [[nodiscard]] bool ranked() const noexcept { return header_ != nullptr && header_->version == frozen_ranked_format_version; }
        // The bytes of the image up to the end of its last payload (and rank block), for either version: the span the
        // view was opened on may be longer.
        [[nodiscard]] std::size_t byte_size() const noexcept { return bytes_; }
        [[nodiscard]] std::size_t size() const noexcept {
            return header_ == nullptr ? 0U : static_cast<std::size_t>( header_->value_count );
        }
        [[nodiscard]] bool empty() const noexcept { return size() == 0U; }

        [[nodiscard]] bool contains( key_type const value ) const noexcept;

        // A bitmap with storage of its own. An image of unknown origin: see frozen_view_from().
        [[nodiscard]] bitmap materialize() const;

        // f( key ) for every value >= `first`, in key order.
        template <typename F>
        void for_each_from( key_type const first, F && f ) const {
            if ( header_ == nullptr || header_->chunk_count == 0U ) {
                return;
            }
            auto const first_chunk{ static_cast<std::uint64_t>( layout_type::chunk_key( first ) ) };
            auto const first_low{ layout_type::low_key( first ) };
            auto const index_span{ std::span<frozen_chunk_index const>{ index_, static_cast<std::size_t>( header_->chunk_count ) } };
            auto at{ std::ranges::lower_bound( index_span, first_chunk, {}, &frozen_chunk_index::chunk ) };
            for ( ; at != index_span.end(); ++at ) {
                auto const & entry{ *at };
                auto const kind{ static_cast<frozen_container_kind>( entry.container_kind ) };
                auto const chunk_key{ static_cast<chunk_type>( entry.chunk ) };
                // only the chunk of `first` can hold values below it
                auto const from_low{ entry.chunk == first_chunk ? first_low : low_type{} };
                auto const emit{ [ & ]( low_type const low ) { f( layout_type::compose( chunk_key, low ) ); } };
                if ( from_low != 0 && kind == frozen_container_kind::bitset ) {
                    // a bitset starts at the word of `from_low`
                    auto const * const words{ reinterpret_cast<std::uint64_t const *>( data_ + entry.payload_offset ) };
                    auto word_at{ static_cast<std::size_t>( from_low ) >> 6U };
                    auto word{ words[ word_at ] & ( ~std::uint64_t{} << ( from_low & 63U ) ) };
                    for ( ;; ) {
                        while ( word != 0 ) {
                            emit( static_cast<low_type>( word_at * 64U + static_cast<unsigned>( std::countr_zero( word ) ) ) );
                            word &= word - 1U;
                        }
                        if ( ++word_at == layout_type::word_count ) {
                            break;
                        }
                        word = words[ word_at ];
                    }
                    continue;
                }
                auto const container{ detail::container_handle<layout_type, CowPolicy>::make_borrowed(
                    container_kind_of( kind ),
                    data_ + entry.payload_offset,
                    entry.payload_count,
                    entry.cardinality
                ) };
                detail::container_for_each( container, chunk_type{}, [ & ]( key_type const value ) {
                    auto const low{ static_cast<low_type>( value ) };
                    if ( low >= from_low ) {
                        emit( low );
                    }
                } );
            }
        }
        template <typename F>
        void for_each( F && f ) const { for_each_from( key_type{}, std::forward<F>( f ) ); }

        // The zero-copy sibling of materialize(): rebuilds `out` with container
        // handles that BORROW the frozen payloads in place (the mmap-master /
        // CoW-scratchpad seed). No payload copy — only the two SoA chunk arrays
        // are built. The viewed buffer must outlive `out` and every bitmap
        // copied from it; mutating `out` CoW-clones the touched containers into
        // private storage and never writes the viewed bytes. (Under value semantics the
        // allocation of such a clone ends the program when it fails.) An image of unknown
        // origin: see frozen_view_from().
        void borrow_into( bitmap & out ) const;

    private:
        friend class bitmap;
        template <std::unsigned_integral, typename>
        friend class ranked_view;

        frozen_view(
            frozen_header const * header,
            frozen_chunk_index const * index,
            std::byte const * data,
            std::size_t const bytes
        ) noexcept
            : header_{ header }, index_{ index }, data_{ data }, bytes_{ bytes } {}

        // The first of the `count` index entries whose chunk is >= `chunk`; index + count when there is none. The chunk
        // table of a frozen image is searched by the chunk key in the index itself (the image owns no chunk array).
        [[nodiscard, gnu::always_inline]] static frozen_chunk_index const * lower_bound_entry(
            frozen_chunk_index const * const index,
            std::size_t const count,
            std::uint64_t const chunk
        ) noexcept {
            auto const index_span{ std::span<frozen_chunk_index const>{ index, count } };
            return index + ( std::ranges::lower_bound( index_span, chunk, {}, &frozen_chunk_index::chunk ) - index_span.begin() );
        }

        // The number of values below `value` (the insertion point) in a sorted array payload.
        [[nodiscard]] static std::int32_t array_lower_bound(
            low_type const * values,
            std::size_t const count,
            low_type const value
        ) noexcept;

        // The block of an array payload (16 values each, the last value of a block as its key) that holds the insertion
        // point of `value`; `num_blocks` when it lies in the tail.
        [[nodiscard, gnu::always_inline]] static std::int32_t array_block_search(
            low_type const * values,
            std::int32_t num_blocks,
            low_type value
        ) noexcept;

        [[nodiscard]] static bool array_contains_payload(
            low_type const * values,
            std::size_t const count,
            low_type const value
        ) noexcept;

        // Rank of `value` in a run payload whose per-run cumulative counts are `run_ranks` (the ranked image's rank block).
        [[nodiscard]] static position run_position(
            typename run_container_type::run const * runs,
            std::uint16_t const * run_ranks,
            std::int32_t const count,
            low_type const value
        ) noexcept;

        [[nodiscard]] static bool run_contains_payload(
            typename run_container_type::run const * runs,
            int32_t const count,
            low_type const value
        ) noexcept;

        frozen_header const * header_{};
        frozen_chunk_index const * index_{};
        std::byte const * data_{};
        std::size_t bytes_{};
    };

    static constexpr std::uint32_t serialization_magic{ 0x314D4252U }; // "RBM1"
    static constexpr std::uint32_t frozen_serialization_magic{ 0x31464252U }; // "RBF1"
    // Bump on any layout change to frozen_header / frozen_chunk_index / the
    // payload encodings; spec: docs/frozen-format.md.
    static constexpr std::uint16_t frozen_format_version{ 1 };
    // The version of an image that carries the rank data (frozen_options::ranked); readers accept both.
    static constexpr std::uint16_t frozen_ranked_format_version{ 2 };

    [[nodiscard]] std::size_t serialized_size_bytes() const noexcept;

    [[nodiscard]] std::size_t frozen_size_bytes( frozen_options options = {} ) const;

    // The keys one after another behind a small header. Fails the way an allocation does when the image is too large
    // for the vector (4 GiB, where the vector counts in 32 bits), and so may to_vector(), which it goes through.
    void serialize_to_vm_vector( serialized_byte_vector & out ) const;

    // The frozen image (docs/frozen-format.md), whose 32-bit offsets limit it to 4 GiB: fails the way an allocation does
    // when frozen_size_bytes() is more.
    void serialize_frozen_to_vm_vector( serialized_byte_vector & out, frozen_options options = {} ) const;

    // The frozen image written into caller storage, which needs
    // `out.size() >= frozen_size_bytes()` and an 8-byte aligned `out.data()` (the image's
    // offsets are relative to its start; a programming error otherwise) and need not
    // be zeroed; returns the bytes written (== frozen_size_bytes( options )), or 0, with nothing written, when the image
    // would be larger than the 4 GiB its offsets can address.
    std::size_t frozen_serialize( std::span<std::byte> out, frozen_options options = {} ) const;

    // Empty when the header or the size is wrong. The keys are added as they come, and must be ascending: an image that
    // may not be one serialize_to_vm_vector() wrote has to be checked with validate() before anything else is asked of
    // the bitmap.
    [[nodiscard]] static bitmap deserialize_from_vm_vector( serialized_byte_vector const & in );

    [[nodiscard]] static frozen_view frozen_view_from_vm_vector( serialized_byte_vector const & in );

    // The validating reader over caller-owned bytes (a flat buffer, a mapped file): null if the image is malformed. It
    // checks the bounds, not the payloads: a bitmap loaded from bytes of unknown origin is checked with validate().
    // `image.data()` must be 8-byte aligned, and the bytes must outlive the view.
    [[nodiscard]] static frozen_view frozen_view_from( std::span<std::byte const> image );

    [[nodiscard]] static bitmap deserialize_frozen_from_vm_vector( serialized_byte_vector const & in );

    // The standard Roaring portable format (https://github.com/RoaringBitmap/RoaringFormatSpec):
    // 32-bit key bitmaps are byte-compatible with roaring_bitmap_portable_serialize,
    // 64-bit key bitmaps with roaring64_bitmap_portable_serialize (u64 bucket count,
    // then per distinct high 32 bits: the u32 key and a 32-bit portable bitmap of the
    // low 32 bits). Work is O(containers + payload bytes): array and bitset payloads
    // are copied whole, run payloads are re-encoded (begin,end) <-> (begin,length-1)
    // per run; no value is visited. Little-endian hosts only.
    //
    // portable_serialize() needs `out.size() >= portable_size_in_bytes()` (programming
    // error otherwise) and returns the number of bytes written (== the size query).
    // portable_deserialize() reads what the reference's roaring_bitmap_portable_deserialize_safe
    // reads, and looks at the values of no more than what its containers' memory safety needs:
    // every length is checked against `in` before it is read, the chunk keys must be strictly
    // increasing (the chunk table is built on it, and the reference asks it of 64-bit input), a
    // run must end within its chunk, and the declared cardinality of a run container must be what
    // its runs hold. It returns nullopt on any violation; bytes after the encoded bitmap are
    // ignored.
    //
    // It does not look at the values themselves: an array that is not strictly ascending, and runs
    // that overlap, touch or are out of order load as they are, and the
    // cardinality a bitset declares is taken as written, not counted against its bits. All of that
    // is validate()'s. As with the reference, a bitmap loaded from bytes that did not come from a
    // trusted writer MUST be validated before it is used for anything. A bitmap that fails
    // validate() answers meaninglessly, may write outside its own memory when its values are
    // listed (a bitset's declared count is what sizes the buffer they are written to), and must
    // not be changed or combined with another.
    [[nodiscard]] std::size_t portable_size_in_bytes() const requires ( std::numeric_limits<Key>::digits >= 32 );

    std::size_t portable_serialize( std::span<std::byte> out ) const requires ( std::numeric_limits<Key>::digits >= 32 );

    [[nodiscard]] static std::optional<bitmap> portable_deserialize( std::span<std::byte const> in ) requires ( std::numeric_limits<Key>::digits >= 32 );

    // f( value ) for every value, in ascending order, until f returns false; whether every call returned true (so true for
    // an empty bitmap).
    // [croaring-ref] deps/croaring/src/roaring.c:roaring_iterate
    template <typename F>
    [[nodiscard]] bool iterate( F && f ) const {
        for ( auto at{ chunks_.begin() }; at != chunks_.end(); ++at ) {
            if ( !detail::container_iterate( chunks_.slot( at ), chunks_.key( at ), f ) ) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] const_iterator begin() const noexcept {
        if ( empty() ) {
            return end();
        }
        return const_iterator{ this, true };
    }

    [[nodiscard]] const_iterator end() const noexcept {
        return const_iterator{ this, false };
    }

    void swap( bitmap & other ) noexcept {
        chunks_.swap( other.chunks_ );
        std::swap( size_, other.size_ );
    }

    // Defined here, not with the other large members: it is a thin forwarder to the out-of-line merge walk, and a
    // caller that hands it a fresh scratch bitmap lets the compiler drop the clearing of that scratch.
    [[ gnu::hot ]] void intersect_into( bitmap const & other, bitmap & scratch ) const noexcept( detail::allocation_failure_terminates ) {
        FRSR_ROARING_WRITE_SCOPE;
        assert( &scratch != this && &scratch != &other );
        if ( this == &other ) {
            scratch = *this;
            return;
        }

        scratch.clear_keep_capacity();

        // Materializing mode never mutates *this (the spine's in-place arms are
        // gated on out == nullptr), so the const_cast is only formal.
        const_cast<bitmap*>(this)->template combine<detail::set_operation::bit_and, false>( other, &scratch );
    }

    [[ gnu::hot ]] void union_into( bitmap const & other, bitmap & scratch ) const noexcept( detail::allocation_failure_terminates );

    [[ gnu::hot ]] void difference_into( bitmap const & other, bitmap & scratch ) const noexcept( detail::allocation_failure_terminates );

    // difference_into with the form of subtract_keeping_runs: a run container that an array is taken out of stays
    // run-encoded whenever that is the smallest of its forms.
    [[ gnu::hot ]] void difference_into_keeping_runs( bitmap const & other, bitmap & scratch ) const noexcept( detail::allocation_failure_terminates );

    // The body of difference_into and difference_into_keeping_runs.
    template <detail::difference_form Form>
    [[ gnu::hot ]] void difference_into_as( bitmap const & other, bitmap & scratch ) const noexcept( detail::allocation_failure_terminates );

    // Unites `right_container` into `left_container`, the containers of one key (the result replaces
    // the left one). A shared left payload is not cloned and then mutated: the union is written
    // straight into a fresh (or retired, from `store`) payload, as CRoaring's container_or does for a
    // SHARED container: the clone is a full read+write of the payload that the materializing combine
    // never pays. Same rule as the general spine's mutate_left (combine()). When `lazy`, bitset
    // cardinalities are left stale (see union_merge).
    [[ gnu::always_inline ]] inline void union_same_key(
        detail::chunk_store<layout_type, CowPolicy> & store,
        handle_type & left_container,
        handle_type const & right_container,
        bool const lazy,
        detail::small_array_values<low_type> & array_union_scratch
    );

    // `|=` of a bitmap with far fewer chunks than this one: each of the other's keys is found by
    // galloping through our chunk table, the containers of the keys we hold are united in place, and
    // the keys we lack are inserted into the table in one go (see chunk_store::insert_absent_from),
    // where the merge would visit and move every chunk we hold.
    // [croaring-ref] deps/croaring/src/roaring.c:roaring_inplace_union_few
    template <bool Lazy>
    [[ gnu::hot ]] bitmap & union_few( bitmap const & other );

    // Shared union merge. When `lazy` is true, same-key bitset×bitset chunks are
    // OR'd without recomputing cardinality and `size_` is left invalid — the
    // caller MUST call repair_cardinality() afterwards. The N-way bulk-union path
    // uses this so the per-bitset popcount runs once at the end instead of K
    // times (CRoaring lazy-OR + repair). LTO folds `lazy` at each call site, so
    // operator|= keeps its eager codegen. The container_size(rhs)!=0 empty-skip
    // checks are kept in both modes — they read operand cardinalities, which are
    // always valid (only the accumulator's bitsets are lazily dirtied).
    template <bool Lazy>
    [[ gnu::hot ]] bitmap & union_merge( bitmap const & other );

    [[ gnu::hot ]] bitmap & operator|=( bitmap const & other ) noexcept( detail::allocation_failure_terminates );

    // Recomputes every chunk's cardinality when a nocard lazy word kernel left it
    // stale, and rebuilds size_. Card-updating bulk OR clears the stale flag, so a
    // dense K-way union finishes by summing headers instead of re-scanning every
    // saturated 8 KB bitset (CRoaring's repair is cheap on the same shape because
    // TO_FULL converted those to runs — we keep bitsets but skip the redundant
    // popcount when the header is already live).
    // Where a copy shares the chunk table, a table a copy holds is made this bitmap's own first, which allocates.
    void repair_cardinality() noexcept( !table_sharing || detail::allocation_failure_terminates );
    // Makes the count of a bitset exact when a nocard lazy word kernel left it stale: counts its words.
    static void settle_bitset_cardinality( handle_type & slot ) noexcept;

    // The state a lazy fold leaves: size_ and the counts of the bitsets it dirtied are not known. size_ then
    // holds a value no size can reach (the top bit; the half below it absorbs what operations subtract), so that an operation which adds to it or subtracts from it keeps it
    // recognizable, and empty() is false whatever the fold held. repair_cardinality() ends it.
    static constexpr size_type size_deferred{ size_type{ 1 } << ( std::numeric_limits<size_type>::digits - 1 ) };
    [[nodiscard]] bool counts_deferred() const noexcept { return size_ >= size_deferred / 2; }
    // The entry of an in-place operation that reads container counts: ends a deferred state first.
    void settle_counts() noexcept( !table_sharing || detail::allocation_failure_terminates ) { if ( counts_deferred() ) [[unlikely]] { repair_cardinality(); } }

    // The shared in-place merge-walk spine behind operator&= (op == bit_and) and
    // operator-= (op == bit_andnot) — ONE copy of the forward-compacting chunk walk
    // and its bookkeeping instead of two monomorphized spines (a differential
    // profile on a downstream workload: the three separate walk spines' combined
    // self-time ran ~2x CRoaring's single shared merge-walk spine — an
    // i-cache/layout cost, matching the general "erasure wins on size at speed
    // parity" rule).
    // op is loop-invariant, so the per-arm op branches predict perfectly; the only
    // structural difference between the two callers is the unmatched-left policy
    // (bit_and drops, bit_andnot keeps) and the array∩array kernel (scratch-based
    // intersect vs in-place difference).
    //
    // True in-place: every surviving key already exists at position >= write in our
    // own store, so the walk forward-compacts keys/slots without a scratch store
    // (no per-call allocation — the dominant cost at count=1000).
    // The ONE shared merge-walk spine for pairwise intersect/subtract combines:
    // out == nullptr → in-place, forward-compacting walk over
    // our own chunk table (operator&= / operator-=); out != nullptr → materializing,
    // *this is only read and matched results are appended to *out (intersect_into).
    // bit_andnot keeps unmatched left chunks; bit_and drops them (and early-outs
    // once the right side is exhausted). Materializing bit_andnot is unsupported
    // (no caller; the array-by-array arm is in-place only).
    // `Form` is the form of a run container minus an array, for bit_andnot (see detail::difference_form); no other
    // operation reads it.
    template <detail::set_operation Op, bool InPlace, detail::difference_form Form = detail::difference_form::reference>
    [[ gnu::hot ]] bitmap & combine( bitmap const & other, bitmap * const out );

    // The body of operator-= and subtract_keeping_runs.
    template <detail::difference_form Form>
    [[ gnu::hot ]] bitmap & subtract_as( bitmap const & other ) noexcept( detail::allocation_failure_terminates );

    [[ gnu::hot ]] bitmap & operator&=( bitmap const & other ) noexcept( detail::allocation_failure_terminates );

    // this -= other. A run container that an array is taken out of becomes what the reference makes of it: an
    // array up to the array limit, a bitset above it that turns into an array when it ends up below the limit.
    [[ gnu::hot ]] bitmap & operator-=( bitmap const & other ) noexcept( detail::allocation_failure_terminates );

    // this -= other, where a run container that an array is taken out of stays run-encoded whenever that is the
    // smallest of its forms. For a bitmap whose run containers are kept on purpose (an index that is subtracted
    // from over and over). Every other pair gives the result operator-= gives.
    [[ gnu::hot ]] bitmap & subtract_keeping_runs( bitmap const & other ) noexcept( detail::allocation_failure_terminates );

    bitmap & operator+=( bitmap const & other ) noexcept( detail::allocation_failure_terminates ) { return ( *this |= other ); }

    bitmap & operator^=( bitmap const & other ) noexcept( detail::allocation_failure_terminates ) { return xor_merge( other ); }

    // In-place N-way bulk-union step (mirrors CRoaring roaring_bitmap_lazy_or_inplace):
    // OR `other` into our existing chunk vector WITHOUT rebuilding it — same-key
    // containers are OR'd in place, this-only keys stay untouched (no move), other-only
    // keys are spliced in, and the tail is appended. cardinality is left STALE (the caller
    // must repair_cardinality()). This avoids the per-fold chunk-store allocation + full
    // chunk-move that union_merge(…, /*lazy*/true) incurs on every one of the K folds — the
    // profiler-confirmed core-bound / per-call-alloc cost that dominated the N-way union.
    // [croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_lazy_or_inplace
    // With lazy_union_conversion::bitset a run accumulator chunk, and an array accumulator chunk that meets a run
    // operand chunk, becomes a bitset at its first same-key fold (see lazy_union_conversion).
    // `further_operands` is how many operands the caller will fold after this one (0 when it does not know): an array chunk
    // that grows with every operand is then made a bitset at once, rather than merged into once for each of them.
    [[ gnu::hot ]] void bulk_or_inplace( bitmap const & other, lazy_union_conversion conversion = lazy_union_conversion::none, std::size_t further_operands = 0 ) noexcept( detail::allocation_failure_terminates );

    // Lazy accumulation step: OR `other` in, deferring the per-bitset popcount.
    // The bitmap is then deferred until a finisher counts it. Meanwhile further folds, every in-place update
    // (add, remove, ranges, add_many/remove_many, the set-operation assignments and *_with, optimize*) and contains
    // are allowed and leave a correct bitmap; anything that needs a size or a count (size, iteration,
    // cardinalities, equals, serialization, using it as an operand) needs the finished bitmap. docs/lazy-folds.md.
    [[ gnu::hot ]] void bulk_or_intermediate( bitmap const & other, lazy_union_conversion const conversion = lazy_union_conversion::none ) noexcept( detail::allocation_failure_terminates ) { bulk_or_inplace( other, conversion ); }
    // Reshapes with the bitmap's AMBIENT RunSelectionPolicy, not a forced eager
    // one: this finishes an ordinary (lazy-accumulated) merge result, so it must
    // NOT reintroduce eager run-selection under run_selection_lazy — that's
    // exactly the "merge results" case this policy targets. Deliberately does not
    // call the public optimize() (which forces run_selection_eager, mirroring
    // CRoaring's explicit run_optimize() and must stay caller-requested-only).
    void bulk_or_finish() noexcept( detail::allocation_failure_terminates );
    // Forces the eager run re-decision, exactly as bulk_or_repair_after_lazy()
    // does for its run slots: a lazily accumulated merge can carry run containers
    // in verbatim from its operands, and under the ambient lazy policy a run can
    // never be re-chosen, so every such container would be materialized out and
    // re-encoded on the caller's next optimize().
    void bulk_or_finish_keep_bitsets() noexcept( detail::allocation_failure_terminates );

    // Exact CRoaring repair_after_lazy contract: compute deferred bitset
    // cardinalities, demote bitsets at/below the array ceiling, re-decide only
    // pre-existing run containers, and leave arrays untouched. This is narrower
    // than bulk_or_finish(), which applies the ambient storage policy to every
    // slot and needlessly scans dense bitsets for run encoding.
    void bulk_or_repair_after_lazy() noexcept( detail::allocation_failure_terminates );

    // `this |= *others[ 0 ] |= ...`, with the counts deferred to the end. Null entries are skipped. If an allocation
    // fails the bitmap is valid and holds the union of the operands folded so far, and possibly part of the next.
    [[ gnu::hot ]] void or_many_in_place( std::span<bitmap const * const> const others ) noexcept( detail::allocation_failure_terminates );

    // or_many_in_place with the largest operands first. The span is reordered; null entries are skipped (they end up
    // after the operands).
    [[ gnu::hot ]] void or_many_sorted_in_place( std::span<bitmap const *> others ) noexcept( detail::allocation_failure_terminates );

    // or_many_sorted_in_place under the name the reference gives its heap-driven form.
    void or_many_heap_in_place( std::span<bitmap const *> others ) noexcept( detail::allocation_failure_terminates );

    // ---- exclusive-or (symmetric difference) --------------------------------------------------------------
    //
    // Unlike the other set operations the result can lose a chunk the operands hold (two equal containers cancel)
    // and gains the chunks only the other operand holds, so the walks are the union's with empty results dropped.
    // A result is an array below array_to_bitset_threshold values and a bitset from it, as the reference has it.
    // [croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_xor, roaring_bitmap_xor_inplace

    [[nodiscard]] static handle_type xor_result_for_policy( handle_type container );

    [[nodiscard]] static handle_type xor_containers_for_policy( handle_type const & lhs, handle_type const & rhs );

    // A bitset result in its final form (see detail::settle_xor_bitset); the vacated payload of a demotion is
    // parked in `store` for the next result to take. Parking is only a reuse of the memory: a table that cannot
    // grow to hold it frees it instead, so the demotion that has been made is not undone by the failure.
    [[nodiscard]] static handle_type settle_xor_bitset( handle_type && container, detail::chunk_store<layout_type, CowPolicy> & store );

    // `lhs ^ rhs` of the containers of one key, as a new container; neither operand is touched.
    [[nodiscard]] static handle_type xor_pair( detail::chunk_store<layout_type, CowPolicy> & store, handle_type const & lhs, handle_type const & rhs );

    // `left ^= right` of the containers of one key. A payload nobody else holds is changed where it stands when
    // that is the cheaper form: a bitset takes a bitset, the values of an array or the runs of a run container
    // by flipping the bits in its own words, with the cardinality kept exact. Everything else is computed into
    // a new container.
    // [croaring-ref] deps/croaring/src/containers/containers.c:container_ixor
    [[ gnu::always_inline ]] inline void xor_same_key(
        detail::chunk_store<layout_type, CowPolicy> & store,
        handle_type & left_container,
        handle_type const & right_container
    );

    // `this ^ other` into `scratch` (whose previous contents are discarded; its payloads are reused).
    [[ gnu::hot ]] void xor_into( bitmap const & other, bitmap & scratch ) const noexcept( detail::allocation_failure_terminates );

    // Keeps `size_` equal to the sum of the containers' sizes across an exclusive-or of one container, whether it
    // returns or throws (a container is replaced only by a finished result, so one that is left is whole).
    struct size_reconciliation {
        size_type &          total;
        handle_type const &  container;
        size_type            before;
        size_reconciliation( size_type & total_, handle_type const & container_ ) noexcept
            : total{ total_ }, container{ container_ }, before{ detail::container_size( container_ ) } {}
        size_reconciliation( size_reconciliation const & ) = delete;
        ~size_reconciliation() { total = total - before + detail::container_size( container ); }
    };

    // The containers of shared keys are exclusive-ored in place while the walk finds no key the other bitmap
    // holds and this one lacks, and no container that cancels out; from the first of either the rest of the
    // table is rebuilt. If an allocation fails the bitmap is left valid but with unspecified contents (the
    // containers the walk had already combined are changed, and once the table is being rebuilt it is emptied).
    // [croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_xor_inplace
    [[ gnu::hot ]] bitmap & xor_merge( bitmap const & other );

    // How many keys are in exactly one of the two bitmaps.
    // [croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_xor_cardinality
    [[nodiscard]] size_type xor_cardinality( bitmap const & other ) const { return size_ + other.size_ - 2 * and_cardinality( other ); }

    // One fold of xor_many_in_place: `other` is exclusive-ored into the chunk table without rebuilding
    // it (shared keys in place, keys only this holds untouched, keys only `other` holds spliced in), and
    // the cardinalities of the bitsets it dirties are left stale for bulk_xor_repair_after_lazy().
    // [croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_lazy_xor_inplace
    [[ gnu::hot ]] void bulk_xor_intermediate( bitmap const & other ) noexcept( detail::allocation_failure_terminates );

    // `left ^= right` of the containers of one key, leaving a bitset's cardinality stale where that saves its
    // count: a bitset against a bitset, an array or runs; two arrays that grow past what an array merge is worth
    // become a bitset, as does an array against a bitset. Anything else is computed whole.
    // [croaring-ref] deps/croaring/src/containers/containers.c:container_lazy_ixor
    void lazy_xor_same_key(
        detail::chunk_store<layout_type, CowPolicy> & store,
        handle_type & left_container,
        handle_type const & right_container
    );

    // Puts the bitmap right after a fold of bulk_xor_intermediate() steps: the deferred bitset cardinalities are
    // counted, bitsets that fell to the array limit become arrays, run containers get their form decided again,
    // and the containers that cancelled out are dropped.
    // [croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_repair_after_lazy
    void bulk_xor_repair_after_lazy() noexcept( detail::allocation_failure_terminates );

    // `this ^= *others[ 0 ] ^= ...`: the fold of the exclusive-or over many bitmaps, which defers the
    // bitsets' cardinality counts to the end. Null entries are skipped.
    // [croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_xor_many
    [[ gnu::hot ]] void xor_many_in_place( std::span<bitmap const * const> const others ) noexcept( detail::allocation_failure_terminates );

    [[nodiscard]] static bitmap xor_many( std::span<bitmap const * const> const operands ) noexcept( detail::allocation_failure_terminates );

    // `this &= *others[ 0 ] &= ...` with the smallest operands first. The span is reordered; null entries are skipped
    // (they end up after the operands).
    [[ gnu::hot ]] void and_many_sorted_in_place( std::span<bitmap const *> others ) noexcept( detail::allocation_failure_terminates );

    // `this -= ( *others[ 0 ] | *others[ 1 ] | ... )` and `this &= ( *others[ 0 ] | *others[ 1 ] | ... )`, without making
    // the union as a bitmap: only the chunks this bitmap holds are looked at in the operands, and a chunk is done as soon as
    // nothing of it is left (andnot) or all of it is covered (and). Null entries are skipped, an entry may be this bitmap
    // itself, and with no entries andnot changes nothing and and leaves nothing. The operands must be finished (not in the
    // middle of a fold) and are only read, their reference counts included, so other threads may read them at the same time.
    // A run container stays one where the operands hold ranges, or few values, and runs are the smallest form of what is left;
    // where they hold many single values and no range, it becomes a bitset or an array, as with `-=` and `&=`. If an
    // allocation fails the bitmap is valid, holds no key it did not hold, and still holds every key of the result.
    [[ gnu::hot ]] void andnot_many_in_place( std::span<bitmap const * const> others ) noexcept( detail::allocation_failure_terminates );
    [[ gnu::hot ]] void and_any_in_place    ( std::span<bitmap const * const> const others ) noexcept( detail::allocation_failure_terminates );

    // ---- n-way AND ------------------------------------------------------------------------------
    //
    // The AND of N bitmaps, answered one chunk at a time. Operands are only read: never reordered,
    // copied or mutated, and neither is the span that names them. The walk writes nothing the
    // operands own, whatever the key width (no reference count, container header or chunk table), so
    // any number of threads may walk the same operands at once, and a result never keeps one of
    // their containers. Operands must be finalized, i.e. not in the middle of a bulk_or_intermediate
    // fold: the walk reads cardinalities straight from the container headers.
    //
    // The chunk tables are walked together, leapfrogging from the operand with the fewest chunks, so
    // a chunk any operand lacks costs a gallop and no container is opened. Where every operand has
    // the chunk its containers meet in ascending order of their exact cardinalities - read from the
    // headers, so the ordering is free and involves no estimate - which makes the accumulator start
    // as the smallest container and only ever shrink, runs the cheap array probes before the dense
    // word-wise steps, and ends the chunk at the first empty accumulator. The accumulator lives in a
    // few scratch containers; no intermediate bitmap or chunk table exists.
    struct and_many_scratch {
        handle_type array_acc;
        handle_type array_alt;
        handle_type bitset_acc;
        handle_type bitset_alt;
        handle_type run_acc;
        handle_type run_alt;
    };

    // The values common to every operand, ascending, handed over in blocks. A block is a run of
    // consecutive result values inside one chunk: the first 256 values of the chunk's result, the next
    // 256, and so on, the last one shorter. The cut points are a function of the result SET alone, not
    // of the container kinds it passed through, so a reduction written inside f groups its operands the
    // same way whatever the result's representation - which a per-value callback cannot promise once
    // the compiler reassociates a floating-point sum across the loop around it.
    template <typename F>
    static void and_many_for_each_block( std::span<bitmap const * const> const operands, F && f, and_many_scratch & scratch ) {
        and_many_walk( operands, [ & ]( chunk_type const key, std::span<handle_type const * const> const ordered ) {
            bool owned{ false };
            if ( auto const * const acc{ and_chunk( ordered, scratch, owned ) } ) {
                using callable = std::remove_reference_t<F>;
                and_many_emit_blocks( *acc, key, block_sink{
                    static_cast<void *>( const_cast<std::remove_cv_t<callable> *>( &f ) ),
                    []( void * const context, std::span<key_type const> const block ) { ( *static_cast<callable *>( context ) )( block ); }
                } );
            }
            return true;
        } );
    }
    template <typename F>
    static void and_many_for_each_block( std::span<bitmap const * const> const operands, F && f ) {
        and_many_scratch scratch;
        and_many_for_each_block( operands, std::forward<F>( f ), scratch );
    }

    // One call per common value, in ascending order. The grouping of a floating-point reduction fused
    // into f is unspecified; use and_many_for_each_block where it matters.
    template <typename F>
    static void and_many_for_each( std::span<bitmap const * const> const operands, F && f ) {
        and_many_for_each_block( operands, [ & ]( std::span<key_type const> const block ) {
            for ( auto const value : block ) { f( value ); }
        } );
    }

    [[nodiscard]] static size_type and_many_cardinality( std::span<bitmap const * const> const operands );

    // Whether the operands have any value in common. Stops at the first chunk that does: the last
    // container of that chunk is only tested against the accumulator, not combined with it.
    [[nodiscard]] static bool and_many_intersects( std::span<bitmap const * const> const operands );
    [[nodiscard]] static bool and_many_intersects( std::span<bitmap const * const> const operands, bitmap const & other );

    // The AND as a bitmap. A result bitset that fell to array size is stored as an array.
    [[nodiscard]] static bitmap and_many( std::span<bitmap const * const> const operands );

    // A copy of the viewed bitmap that shares its payloads without counting them: each spilled container of the copy
    // is a borrowed alias of the viewed one (a small one is copied by value), so making the copy writes nothing to the
    // viewed bitmap, where a copy of a bitmap under a counting policy writes one reference count per container. The first
    // update of a container of the copy clones it into private storage, so the copy is as mutable as any bitmap and the
    // viewed bitmap is never changed by it.
    // Unlike everything else that reads through a view, the result DOES refer to the viewed bitmap, and so does every bitmap
    // that takes a container of it by copying its handle: a copy of it (`bitmap{ copy }`, which stays borrowed under every
    // policy), an assignment from it, and the receiver of `x |= copy` or `x ^= copy` (the containers x lacks) and of
    // `x &= copy` (a full chunk), as a bitmap served from a mapped file does (see persistent_bitmap). All of them must be
    // dropped, or have every container written once, before the viewed bitmap is changed or destroyed. Through a VIEW of the
    // copy nothing is adopted: `x |= view_of( copy )` is a copy of the viewed contents that outlives the master, as is any
    // other operation that takes a view.
    // The cost is one pass over the chunk table, a 32-byte handle per container and no payload copy.
    [[nodiscard]] static bitmap borrowed_copy( typed_view<bitmap> const view ) noexcept( detail::allocation_failure_terminates );

    // The AND written into `out`, which is cleared first (its chunk table keeps its capacity). `out` is none of the operands.
    static void and_many_into( std::span<bitmap const * const> const operands, bitmap & out ) noexcept( detail::allocation_failure_terminates );

    // The same over views of finished bitmaps (see typed_view): the walk is the one above, it writes nothing the
    // viewed bitmaps own, and the result keeps none of their containers.
    template <typename F>
    static void and_many_for_each_block( std::span<typed_view<bitmap> const> const views, F && f, and_many_scratch & scratch ) {
        with_view_pointers( views, [ & ]( auto const operands ) { and_many_for_each_block( operands, std::forward<F>( f ), scratch ); } );
    }
    template <typename F>
    static void and_many_for_each_block( std::span<typed_view<bitmap> const> const views, F && f ) {
        with_view_pointers( views, [ & ]( auto const operands ) { and_many_for_each_block( operands, std::forward<F>( f ) ); } );
    }
    template <typename F>
    static void and_many_for_each( std::span<typed_view<bitmap> const> const views, F && f ) {
        with_view_pointers( views, [ & ]( auto const operands ) { and_many_for_each( operands, std::forward<F>( f ) ); } );
    }
    [[nodiscard]] static size_type and_many_cardinality( std::span<typed_view<bitmap> const> const views ) {
        return with_view_pointers( views, []( auto const operands ) { return and_many_cardinality( operands ); } );
    }
    [[nodiscard]] static bool and_many_intersects( std::span<typed_view<bitmap> const> const views ) {
        return with_view_pointers( views, []( auto const operands ) { return and_many_intersects( operands ); } );
    }
    [[nodiscard]] static bitmap and_many( std::span<typed_view<bitmap> const> const views ) noexcept( detail::allocation_failure_terminates ) {
        return with_view_pointers( views, []( auto const operands ) { return and_many( operands ); } );
    }
    static void and_many_into( std::span<typed_view<bitmap> const> const views, bitmap & out ) noexcept( detail::allocation_failure_terminates ) {
        with_view_pointers( views, [ & ]( auto const operands ) { and_many_into( operands, out ); } );
    }


    // `*this & view` into `out` (cleared first, its parked payloads reused), as intersect_into does for a bitmap, without sharing a
    // container of the view or of this bitmap: only the chunks both hold are visited, and what is kept is built in `out`.
    void intersect_into( typed_view<bitmap> const view, bitmap & out ) const noexcept( detail::allocation_failure_terminates );
    // `*this - view` into `out`, built the same way: only the chunks that are kept are built.
    void difference_into( typed_view<bitmap> const view, bitmap & out ) const noexcept( detail::allocation_failure_terminates );

private:
    static constexpr std::size_t and_many_inline_operands{ 16 };
    static constexpr std::size_t and_many_block_values{ 256 };

    template <typename F>
    static decltype( auto ) with_view_pointers( std::span<typed_view<bitmap> const> const views, F && f ) {
        FRSR_ROARING_INDETERMINATE and_many_buffer<bitmap const *> pointers{ views.size() };
        for ( std::size_t i{ 0 }; i != views.size(); ++i ) { pointers.data[ i ] = &views[ i ].get(); }
        return f( std::span<bitmap const * const>{ pointers.data, views.size() } );
    }

    template <typename T>
    struct and_many_buffer {
        std::array<T, and_many_inline_operands> inline_;
        std::unique_ptr<T[]>                    heap_;
        T *                                     data;
        explicit and_many_buffer( std::size_t const n )
            : data{ n <= inline_.size() ? inline_.data() : ( heap_ = std::make_unique<T[]>( n ), heap_.get() ) } {}
    };

    // Calls chunk( key, handles ) for every chunk key every operand holds a live container for, in
    // ascending key order, with `handles` ordered by ascending container cardinality. chunk returns
    // false to stop the walk.
    template <typename Chunk>
    static void and_many_walk( std::span<bitmap const * const> const operands, Chunk && chunk ) {
        std::size_t count{ 0 };
        for ( auto const * const operand : operands ) {
            count += operand != nullptr;
        }
        if ( count == 0 ) {
            return;
        }
        FRSR_ROARING_INDETERMINATE and_many_buffer<bitmap const *>      ops    { count };
        FRSR_ROARING_INDETERMINATE and_many_buffer<chunk_cursor>         cursors{ count };
        FRSR_ROARING_INDETERMINATE and_many_buffer<handle_type const *> handles{ count };
        count = 0;
        for ( auto const * const operand : operands ) {
            if ( operand == nullptr ) {
                continue;
            }
            if ( operand->chunks_.size() == 0 ) {
                return;
            }
            ops.data[ count ]     = operand;
            cursors.data[ count ] = operand->chunks_.begin();
            ++count;
        }

        // The driver has the fewest chunks; only keys inside every operand's key range can match.
        std::size_t driver{ 0 };
        auto lowest { std::numeric_limits<chunk_type>::lowest() };
        auto highest{ std::numeric_limits<chunk_type>::max() };
        for ( std::size_t j{ 0 }; j < count; ++j ) {
            auto const & chunks{ ops.data[ j ]->chunks_ };
            if ( chunks.size() < ops.data[ driver ]->chunks_.size() ) { driver = j; }
            lowest  = std::max( lowest , chunks.key( chunks.begin() ) );
            highest = std::min( highest, chunks.key( chunks.last() ) );
        }
        if ( highest < lowest ) {
            return;
        }

        auto const & driving{ *ops.data[ driver ] };
        auto at{ driving.chunks_.lower_bound( lowest, driving.chunks_.begin() ) };
        while ( at != driving.chunks_.end() ) {
            auto const key{ driving.chunks_.key( at ) };
            if ( highest < key ) {
                break;
            }
            bool all_present{ true };
            for ( std::size_t j{ 0 }; j < count; ++j ) {
                auto const & bm{ *ops.data[ j ] };
                auto const   found_at{ bm.chunks_.lower_bound( key, cursors.data[ j ] ) };
                cursors.data[ j ] = found_at;
                if ( found_at == bm.chunks_.end() ) {
                    return;  // nothing at or above this key in this operand: nothing further can intersect
                }
                auto const found{ bm.chunks_.key( found_at ) };
                if ( found != key ) {
                    // leapfrog: the driver jumps to the operand's next key
                    at = driving.chunks_.lower_bound( found, at );
                    all_present = false;
                    break;
                }
                handles.data[ j ] = &bm.chunks_.slot( found_at );
            }
            if ( !all_present ) {
                continue;
            }
            for ( std::size_t i{ 1 }; i < count; ++i ) {  // ascending cardinality, insertion sort
                auto const * const moving{ handles.data[ i ] };
                auto j{ i };
                for ( ; j > 0 && moving->cardinality() < handles.data[ j - 1 ]->cardinality(); --j ) {
                    handles.data[ j ] = handles.data[ j - 1 ];
                }
                handles.data[ j ] = moving;
            }
            if ( !chunk( key, std::span<handle_type const * const>{ handles.data, count } ) ) {
                return;
            }
            ++at;
        }
    }

    // The operands of andnot_many_in_place and and_any_in_place (src/union_of_many.hpp).
    class union_of_many;
    [[nodiscard]] std::optional<std::size_t> chunks_of_operands( std::span<bitmap const * const> others ) const noexcept;

    static void and_many_seed_bitset( and_many_scratch & scratch, handle_type const & source );

    // The accumulator of a chunk whose smallest container is a run container stays a run container
    // while the operands met are run containers (the intersection of two run lists is a run list, a few
    // runs for a few runs); an array or a bitset operand turns it into that kind, as the pairwise
    // intersection does. and_many_run_step is one such step, out of place into a scratch handle.
    [[nodiscard]] static handle_type * and_many_run_step( handle_type const & run, handle_type const & other, and_many_scratch & scratch );
    // The run accumulator as the smallest of runs, array and bitset (the choice of the pairwise
    // intersection): itself when the runs are smallest, else its values in the array or bitset scratch.
    [[nodiscard]] static handle_type * and_many_settle_run( handle_type * acc, and_many_scratch & scratch );
    [[nodiscard]] static handle_type * and_many_expand_run( handle_type const & run, and_many_scratch & scratch );

    // The AND of the containers of one chunk, ascending by cardinality, as a handle: a view of the only
    // container when there is just one operand, otherwise one of the scratch handles (owned = true).
    // nullptr when the intersection is empty.
    // |acc ∩ last| without storing it. Two arrays are the exception: their kernel is the materializing
    // one, so the intersection is written to scratch and measured there.
    [[nodiscard]] static size_type and_many_count_pair( handle_type const & acc, handle_type const & last, and_many_scratch & scratch );

    [[nodiscard]] static handle_type const * and_chunk( std::span<handle_type const * const> const ordered, and_many_scratch & scratch, bool & owned );

    // Hands the values of an accumulator over in blocks of and_many_block_values, cut by count from the
    // start of the chunk. A bitset is decoded a slice of words at a time with the library's vector
    // extractor and the surplus over whole blocks is carried to the front of the buffer; a scalar
    // one-bit-at-a-time loop here would cost more than building and decoding an array result.
    // The consumer of those blocks, type-erased so that the walk that fills them (a bitset is decoded with the library's
    // vector extractor) is compiled in the library whatever callable the caller passes.
    struct block_sink {
        void * context;
        void ( * emit )( void *, std::span<key_type const> );
        void operator()( std::span<key_type const> const block ) const { emit( context, block ); }
    };
    static void and_many_emit_blocks( handle_type const & acc, chunk_type const chunk, block_sink const & f );

public:

    // Gives back every byte the bitmap holds beyond its contents: each container's
    // payload slack, the parked scratch payloads, and the chunk arrays' spare
    // capacity. Returns the bytes freed. Explicit and cold — the growth slack and
    // the scratch pool are what make the mutation paths cheap, so this belongs
    // next to a caller-requested compaction (optimize()) or before a long idle
    // period, never inside a set operation.
    // [croaring-ref] deps/croaring/src/roaring.c:roaring_bitmap_shrink_to_fit
    [[ gnu::cold ]] std::size_t shrink_to_fit() noexcept( detail::allocation_failure_terminates );

    void promote_large_arrays( std::uint16_t const threshold = static_cast<std::uint16_t>( array_to_bitset_threshold ) ) noexcept( detail::allocation_failure_terminates );

    // Explicit, caller-requested compaction: every chunk takes its smallest serialized
    // form, decided as CRoaring's run_optimize() decides it — from the chunk's
    // cardinality and run count (runs: 2 + 4 bytes per run, array: 2 per value,
    // bitset: its words), the kind it already holds keeping a tie — and on top of
    // that the array/bitset choice at array_to_bitset_threshold. A chunk that keeps
    // its kind is left as it is: no allocation, and a payload shared with a copy
    // stays shared. Always reconsiders run encoding (forces run_selection_eager)
    // regardless of the bitmap's ambient RunSelectionPolicy, exactly like CRoaring
    // never run-encodes except through an explicit run_optimize() call.
    void optimize() noexcept( detail::allocation_failure_terminates );

    // CRoaring's roaring_bitmap_run_optimize(): run encoding is reconsidered exactly
    // as in optimize(), but an existing bitset is never down-converted to an array.
    // A bitset becomes runs only when they are smaller; one held below the array
    // limit (a lazy fold's promotion, which CRoaring demotes before run_optimize sees
    // it) only when they are smaller than its array form too.
    void optimize_keep_bitsets() noexcept( detail::allocation_failure_terminates );

    // Selective run-encoding: convert exactly the containers whose mean run length
    // (cardinality / number of maximal runs) is at least `min_mean_run_length`, and
    // touch nothing else — no representation re-decision for the other containers
    // and no payload access beyond a read-only run count (an array is scanned in
    // place, a bitset is counted from its words, both with the count capped at the
    // first value that already fails the test). Under a refcounted CowPolicy a
    // shared payload is therefore never cloned unless it is the one being replaced.
    // Run containers already satisfy the test and are left as they are.
    //
    // This is the maintenance pass for data whose ordinary mutations degrade run
    // shapes over time: unlike optimize()/optimize_keep_bitsets(), which reconsider
    // every container by serialized size, only strongly run-shaped containers move
    // — a marginal run container costs more in consumers' run×array/run×bitset
    // kernels than it saves in bytes, so the caller sets the bar.
    void optimize_run_shaped( std::size_t const min_mean_run_length ) noexcept( detail::allocation_failure_terminates );

    // The chunks a write may have changed, as a set the caller only fills and hands back: what a chunk key is (its
    // width differs between key types) never shows. Kept as ascending distinct chunk keys; every add appends and
    // merges only when its keys do not all land above the last one, so the common ascending sequence of adds costs
    // one append per new chunk. An add that runs out of memory leaves the set as it was.
    class touched_chunks {
    public:
        // The chunks of `sorted_values` (non-descending).
        void add_values( std::span<key_type const> sorted_values ) noexcept( detail::allocation_failure_terminates );
        // The chunks of the values [first, last], both included. Costs a step per chunk spanned.
        void add_range( key_type first, key_type last ) noexcept( detail::allocation_failure_terminates );
        // The chunks `other` holds.
        void add_chunks_of( bitmap const & other ) noexcept( detail::allocation_failure_terminates );

        [[nodiscard]] bool empty() const noexcept { return chunks_.empty(); }

        [[nodiscard]] friend bool operator==( touched_chunks const & lhs, touched_chunks const & rhs ) noexcept {
            return lhs.chunks_ == rhs.chunks_;
        }

    private:
        friend class bitmap;

        // Appends `chunk` unless it is the last one held.
        void push( chunk_type chunk ) noexcept( detail::allocation_failure_terminates );
        // Merges the keys appended after the first `old_size` into the set.
        void merge( std::size_t old_size ) noexcept;
        // Runs `append` (which pushes) and merges what it pushed; when it throws, the set is what it was before.
        template <typename Append>
        void append_and_merge( Append const & append ) noexcept( detail::allocation_failure_terminates );

        std::vector<chunk_type> chunks_; // ascending, distinct
    };

    // The maintenance pass of a bitmap a write has degraded: optimize_run_shaped( min_mean_run_length ) restricted to
    // the `touched` chunks, the others keep the shape they have. One galloping walk of the chunk table visits the
    // touched chunks that exist (the others are skipped); a chunk costs a read-only run count and, only when it
    // qualifies, the conversion: a shared payload is peeked, never cloned, and the converted chunk replaces just its
    // own handle, so a copy of this bitmap keeps the payload it shares. An empty `touched` is no work.
    //
    // Const because it changes no value and no observable state of the bitmap, so that a caller holding the
    // published, shared bitmap by const reference can call it. It does write the chunk table, though: it is a
    // mutation for the purpose of concurrency (no other thread may use THIS object meanwhile, copies sharing its
    // payloads are unaffected), and the bitmap object must not have been defined const.
    void optimize_run_shaped( std::size_t min_mean_run_length, touched_chunks const & touched ) const noexcept( detail::allocation_failure_terminates );

    void optimize_for_storage() noexcept( detail::allocation_failure_terminates ) { optimize(); }
    void optimize_for_speed( std::uint16_t const threshold = static_cast<std::uint16_t>( array_to_bitset_threshold ) ) noexcept( detail::allocation_failure_terminates );
    [[nodiscard]] inverse_proxy operator!() const noexcept { return inverse_proxy{ *this }; }

    [[nodiscard]] friend bitmap operator|( bitmap const & lhs, bitmap const & rhs ) noexcept( detail::allocation_failure_terminates ) {
        bitmap result;
        lhs.union_into( rhs, result );
        return result;
    }

    [[nodiscard]] friend bitmap operator+( bitmap const & lhs, bitmap const & rhs ) noexcept( detail::allocation_failure_terminates ) {
        return lhs | rhs;
    }

    [[nodiscard]] friend bitmap operator&( bitmap const & lhs, bitmap const & rhs ) noexcept( detail::allocation_failure_terminates ) {
        bitmap result;
        lhs.intersect_into( rhs, result );
        return result;
    }

    // Against a bitmap or a view, materializes straight into the result, exactly as the operator- below
    // does: only the chunks that are kept are built. Against any other operand it copies lhs and subtracts
    // from the copy, which under a refcounting CowPolicy writes one count per container of lhs and then
    // clones every payload the in-place difference touches, because the copy left them shared.
    template <complementable Operand>
    [[nodiscard]] friend bitmap operator&( bitmap const & lhs, complement<Operand> const & rhs ) noexcept( detail::allocation_failure_terminates && detail::complement_mutation_nothrow_v<Operand> ) {
        if constexpr ( std::same_as<Operand, bitmap> ) {
            bitmap result;
            lhs.difference_into( rhs.operand, result );
            return result;
        } else if constexpr ( std::same_as<Operand, typed_view<bitmap>> ) {
            bitmap result;
            lhs.difference_into( rhs.operand, result );
            return result;
        } else {
            bitmap result{ lhs };
            result.andnot_with( rhs.operand );
            return result;
        }
    }
    template <complementable Operand>
    [[nodiscard]] friend bitmap operator&( complement<Operand> const & lhs, bitmap const & rhs ) noexcept( noexcept( rhs & lhs ) ) { return rhs & lhs; }
    template <complementable Operand>
    [[nodiscard]] friend bitmap operator&( typed_view<bitmap> const lhs, complement<Operand> const & rhs ) noexcept( detail::allocation_failure_terminates && detail::complement_mutation_nothrow_v<Operand> ) {
        bitmap result;
        if constexpr ( std::same_as<Operand, bitmap> || std::same_as<Operand, typed_view<bitmap>> ) {
            lhs.get().difference_into( typed_view<bitmap>{ rhs.operand }, result );
        } else {
            result |= lhs;
            result.andnot_with( rhs.operand );
        }
        return result;
    }
    template <complementable Operand>
    [[nodiscard]] friend bitmap operator&( complement<Operand> const & lhs, typed_view<bitmap> const rhs ) noexcept( noexcept( rhs & lhs ) ) { return rhs & lhs; }

    [[nodiscard]] friend bitmap operator-( bitmap const & lhs, bitmap const & rhs ) noexcept( detail::allocation_failure_terminates ) {
        bitmap result;
        lhs.difference_into( rhs, result );
        return result;
    }

    [[nodiscard]] friend bitmap operator^( bitmap const & lhs, bitmap const & rhs ) noexcept( detail::allocation_failure_terminates ) {
        bitmap result;
        lhs.xor_into( rhs, result );
        return result;
    }

    // The set operations with a view on either side, materialized like the ones between bitmaps. Nothing of a
    // view is shared with the result.
    [[nodiscard]] friend bitmap operator&( typed_view<bitmap> const lhs, typed_view<bitmap> const rhs ) noexcept( detail::allocation_failure_terminates ) {
        bitmap result;
        lhs.get().intersect_into( rhs, result );
        return result;
    }
    [[nodiscard]] friend bitmap operator&( bitmap const & lhs, typed_view<bitmap> const rhs ) noexcept( detail::allocation_failure_terminates ) {
        bitmap result;
        lhs.intersect_into( rhs, result );
        return result;
    }
    [[nodiscard]] friend bitmap operator&( typed_view<bitmap> const lhs, bitmap const & rhs ) noexcept( detail::allocation_failure_terminates ) { return rhs & lhs; }
    [[nodiscard]] friend bitmap operator|( typed_view<bitmap> const lhs, typed_view<bitmap> const rhs ) noexcept( detail::allocation_failure_terminates ) {
        bitmap result;
        result |= lhs;
        result |= rhs;
        return result;
    }
    [[nodiscard]] friend bitmap operator|( bitmap const & lhs, typed_view<bitmap> const rhs ) noexcept( detail::allocation_failure_terminates ) {
        bitmap result{ lhs };
        result |= rhs;
        return result;
    }
    [[nodiscard]] friend bitmap operator|( typed_view<bitmap> const lhs, bitmap const & rhs ) noexcept( detail::allocation_failure_terminates ) { return rhs | lhs; }
    [[nodiscard]] friend bitmap operator^( typed_view<bitmap> const lhs, typed_view<bitmap> const rhs ) noexcept( detail::allocation_failure_terminates ) {
        bitmap result;
        result |= lhs;
        result ^= rhs;
        return result;
    }
    [[nodiscard]] friend bitmap operator^( bitmap const & lhs, typed_view<bitmap> const rhs ) noexcept( detail::allocation_failure_terminates ) {
        bitmap result{ lhs };
        result ^= rhs;
        return result;
    }
    [[nodiscard]] friend bitmap operator^( typed_view<bitmap> const lhs, bitmap const & rhs ) noexcept( detail::allocation_failure_terminates ) { return rhs ^ lhs; }
    [[nodiscard]] friend bitmap operator-( typed_view<bitmap> const lhs, typed_view<bitmap> const rhs ) noexcept( detail::allocation_failure_terminates ) {
        bitmap result;
        lhs.get().difference_into( rhs, result );
        return result;
    }
    [[nodiscard]] friend bitmap operator-( bitmap const & lhs, typed_view<bitmap> const rhs ) noexcept( detail::allocation_failure_terminates ) {
        bitmap result;
        lhs.difference_into( rhs, result );
        return result;
    }
    [[nodiscard]] friend bitmap operator-( typed_view<bitmap> const lhs, bitmap const & rhs ) noexcept( detail::allocation_failure_terminates ) {
        bitmap result;
        lhs.get().difference_into( view_of( rhs ), result );
        return result;
    }

    [[nodiscard]] friend bool operator==( bitmap const & lhs, bitmap const & rhs ) {
        return lhs.equals( rhs );
    }

private:
    // The run count of a chunk that is not a run container yet but would be one under the bar: its mean run length
    // (cardinality / runs) is at least `min_mean_run_length`; zero for every other chunk. Read-only: an array is
    // scanned in place, a bitset is counted from its words, the count capped at the first value that already fails.
    // Inlined into the passes: called once a chunk, and a call of its own costs a twentieth of a pass over arrays.
    [[nodiscard, gnu::always_inline]] static std::size_t run_shaped_run_count( handle_type const & chunk, std::size_t min_mean_run_length ) noexcept;
    // The one chunk step of both run-shaped passes.
    static void run_encode_if_run_shaped( handle_type & chunk, std::size_t min_mean_run_length ) noexcept( detail::allocation_failure_terminates );

    // An optimizing pass (`pass` applied to a bitmap) on a shared table: the pass runs on a copy with a table of its own,
    // which replaces this bitmap only when the pass changed the kind of a container; otherwise the table stays shared
    // (the pass changed nothing). The copy costs what making the table this bitmap's own would. Whether it ran.
    template <typename Pass>
    [[nodiscard]] bool ran_aside_while_shared( Pass const & pass ) {
        if ( !chunks_.must_unshare() ) [[likely]] {
            return false;
        }
        bitmap aside{ *this };
        aside.chunks_.make_unique();
        pass( aside );
        auto const before{ std::as_const( chunks_ ).slots() };
        auto const after { std::as_const( aside.chunks_ ).slots() };
        if ( !std::ranges::equal( before, after, {}, &handle_type::kind, &handle_type::kind ) ) {
            swap( aside );
        }
        return true;
    }

    static constexpr bool uses_default_container_set{ std::same_as<container_set_type, default_container_set_type> };
    static constexpr bool supports_run_container{
        detail::variant_contains_v<container_set_type, run_container_type>
    };
    static constexpr bool supports_bitset_container{
        detail::variant_contains_v<container_set_type, bitset_container_type>
    };

    [[nodiscard]] static constexpr std::size_t align_up(
        std::size_t const offset,
        std::size_t const alignment
    ) noexcept {
        return ( offset + alignment - 1U ) & ~( alignment - 1U );
    }

    [[nodiscard]] static std::pair<std::size_t, std::size_t> frozen_payload_layout(
        handle_type const & container
    ) noexcept;

    // The bytes of the rank block that follows a payload in a ranked image: a u16 per word of a bitset (the values in the
    // earlier words) and a u16 per run of a run container (the values in the earlier runs); none for an array, whose
    // position is its rank.
    [[nodiscard]] static constexpr std::size_t frozen_rank_bytes( frozen_container_kind const kind, std::size_t const payload_count ) noexcept {
        switch ( kind ) {
            case frozen_container_kind::array : return 0U;
            case frozen_container_kind::run   : return payload_count * sizeof( std::uint16_t );
            case frozen_container_kind::bitset: return static_cast<std::size_t>( layout_type::word_count ) * sizeof( std::uint16_t );
        }
        return 0U;
    }

    [[nodiscard]] static std::size_t frozen_rank_bytes( handle_type const & container ) noexcept {
        switch ( container.kind() ) {
            case detail::container_kind::array : return 0U;
            case detail::container_kind::run   : return frozen_rank_bytes( frozen_container_kind::run, container.count() );
            case detail::container_kind::bitset: return frozen_rank_bytes( frozen_container_kind::bitset, layout_type::word_count );
        }
        std::unreachable();
    }

    [[nodiscard]] static constexpr detail::container_kind container_kind_of( frozen_container_kind const kind ) noexcept {
        switch ( kind ) {
            case frozen_container_kind::array : return detail::container_kind::array ;
            case frozen_container_kind::run   : return detail::container_kind::run   ;
            case frozen_container_kind::bitset: return detail::container_kind::bitset;
        }
        std::unreachable();
    }

    // What a reader of the rank data indexes with, checked when a ranked image is opened (O(1) per chunk): the counts
    // that size the payload and the rank block agree with the cardinality, so no read of either leaves its block.
    // The contents of the rank blocks and the cardinalities of bitset and run payloads are not read here.
    [[nodiscard]] static constexpr bool frozen_ranked_counts_match( frozen_chunk_index const & entry ) noexcept {
        if ( entry.cardinality == 0U || entry.cardinality > layout_type::low_domain_size ) {
            return false;
        }
        switch ( static_cast<frozen_container_kind>( entry.container_kind ) ) {
            case frozen_container_kind::array : return entry.payload_count == entry.cardinality;
            case frozen_container_kind::run   : return entry.payload_count != 0U && entry.payload_count <= entry.cardinality;   // a run holds a value at least
            case frozen_container_kind::bitset: return true;   // see frozen_payload_is_legal()
        }
        return false;
    }

    // Whether an index entry describes a payload a container can have: aligned for its elements, with the bytes for its count,
    // and of a count that is possible. A bitset is a whole block of words, and a chunk holds fewer runs than values, so that a
    // run count fits 16 bits. validate() compares the counts with the cardinality.
    // Opening an image runs this for every chunk. Each term is zero when its condition holds, so that a kind takes one
    // branch for all of them: x ^ y for x == y, and x / y for x < y.
    [[nodiscard]] static constexpr bool frozen_payload_is_legal( frozen_chunk_index const & entry ) noexcept {
        using run = typename run_container_type::run;
        std::size_t const at   { entry.payload_offset };
        std::size_t const bytes{ entry.payload_bytes };
        std::size_t const count{ entry.payload_count };
        switch ( static_cast<frozen_container_kind>( entry.container_kind ) ) {
            case frozen_container_kind::array:
                return ( ( at % alignof( low_type ) ) | ( bytes ^ ( count * sizeof( low_type ) ) ) ) == 0;
            case frozen_container_kind::run:
                return ( ( at % alignof( run ) ) | ( bytes ^ ( count * sizeof( run ) ) ) | ( count / layout_type::low_domain_size ) ) == 0;
            case frozen_container_kind::bitset:
                return ( ( at % alignof( std::uint64_t ) ) | ( bytes ^ ( layout_type::word_count * sizeof( std::uint64_t ) ) ) | ( count ^ layout_type::word_count ) ) == 0;
        }
        return false;
    }

    // ---- portable (standard Roaring) format helpers; defined in serialization.hpp ----
    struct portable_plan {
        std::uint32_t containers{};   // non-empty containers in the range
        bool          has_run{};
        std::size_t   header_bytes{};
        std::size_t   payload_bytes{};
    };
    [[nodiscard]] portable_plan portable_plan_for( chunk_cursor first, chunk_cursor last ) const noexcept;
    std::byte * portable_write_32( chunk_cursor first, chunk_cursor last, std::uint32_t count, std::byte * out ) const noexcept;
    [[nodiscard]] static bool portable_read_32(
        std::byte const * & cursor, std::byte const * end, chunk_type high_bits, bitmap & result, std::size_t & total
    );


    // contains_bulk() for a key outside the range (and the bitset) its context holds.
    [[nodiscard]] [[gnu::noinline]] bool contains_outside_range( const_bulk_context & ctx, key_type value ) const noexcept;

    // lower_bound() out of line, for call sites whose fast path is something else
    // (a bulk context hit): keeps the search loop out of their hot code.
    [[nodiscard, gnu::noinline]] chunk_cursor lower_bound_outlined( chunk_type const chunk ) const noexcept {
        return chunks_.lower_bound( chunk );
    }

    // Whether the entry next to (or before) `at` holds `chunk`: the sequential-access
    // probe of a bulk context. On success `at` moves onto it. `at` must not be end().
    [[nodiscard]] bool try_adjacent_chunk( chunk_type const chunk, chunk_cursor & at ) const noexcept {
        auto const current_key{ chunks_.key( at ) };
        if ( chunk > current_key ) {
            auto following{ at };
            ++following;
            if ( following != chunks_.end() && chunks_.key( following ) == chunk ) {
                at = following;
                return true;
            }
        } else if ( chunk < current_key && at != chunks_.begin() ) {
            auto const before{ chunks_.prev( at ) };
            if ( chunks_.key( before ) == chunk ) {
                at = before;
                return true;
            }
        }
        return false;
    }

    // contains_bulk( ctx, value ) with the search of a run container fixed at compile time, another chunk than the one before
    // included. The compiled function spells the same steps out: made from this template it is not the same object code.
    template <lookup_order order>
    [[nodiscard]] [[gnu::always_inline]] bool contains_bulk_as( bulk_context & ctx, key_type const value ) const noexcept {
        auto const chunk{ layout_type::chunk_key( value ) };
        auto const low  { layout_type::low_key( value ) };
        if ( ctx.slot != nullptr && ctx.generation == chunks_.generation() ) [[likely]] {
            if ( ctx.chunk == chunk ) {
                return order == default_lookup_order ? detail::container_contains( *ctx.slot, low ) : detail::container_contains( *ctx.slot, low, order );
            }
            if ( try_adjacent_chunk( chunk, ctx.at ) ) {
                ctx.chunk           = chunk;
                ctx.slot            = &chunks_.slot( ctx.at );
                ctx.payload_private = false;
                return order == default_lookup_order ? detail::container_contains( *ctx.slot, low ) : detail::container_contains( *ctx.slot, low, order );
            }
        }
        auto const at{ lower_bound_outlined( chunk ) };
        if ( at == chunks_.end() || chunks_.key( at ) != chunk ) {
            ctx.reset();
            return false;
        }
        ctx.chunk           = chunk;
        ctx.at              = at;
        ctx.slot            = &chunks_.slot( at );
        ctx.generation      = chunks_.generation();
        ctx.payload_private = false;
        return order == default_lookup_order ? detail::container_contains( *ctx.slot, low ) : detail::container_contains( *ctx.slot, low, order );
    }

    // Fast container creation from an owned array handle: skips run detection for hot
    // binary-op paths. Run conversion (if desired) is deferred to optimize_for_storage()
    // / bulk_or_finish().
    [[nodiscard, gnu::always_inline]] static handle_type
    make_fast_container( handle_type && array_handle ) noexcept( detail::allocation_failure_terminates ) {
        if constexpr ( supports_bitset_container ) {
            if ( array_handle.count() >= array_to_bitset_threshold ) {
                auto const values{ std::as_const( array_handle ).as_array().values };
                return detail::bitset_handle_from_sorted_values<layout_type, CowPolicy>( { values.data(), values.size() } );
            }
        }
        return std::move( array_handle );
    }

    // Whether merging up to `incoming` values into `slot` may take an array past its limit, where the allocation of the
    // bitset it then becomes may fail: such a merge is made by merge_past_array_limit().
    [[nodiscard, gnu::always_inline]] static bool
    may_fail_past_array_limit( [[maybe_unused]] handle_type const & slot, [[maybe_unused]] std::size_t const incoming ) noexcept {
        if constexpr ( supports_bitset_container && !detail::allocation_failure_terminates ) {
            return slot.holds_array() && slot.count() + incoming >= array_to_bitset_threshold;
        }
        return false;
    }

    // `merge` adds the values to the array in `slot`. The block of the bitset that an array past its limit becomes is
    // allocated before that, while the array is still as it was, so that the conversion cannot fail once the values are
    // in; it is freed again when the array stays within the limit.
    template <typename Merge>
    [[gnu::noinline]] static void merge_past_array_limit( handle_type & slot, Merge const & merge ) {
        auto block{ handle_type::make_bitset_uninitialized() };
        merge();
        if ( slot.count() >= array_to_bitset_threshold ) {
            auto const values{ std::as_const( slot ).as_array().values };
            slot = detail::bitset_handle_from_sorted_values<layout_type, CowPolicy>( { values.data(), values.size() }, std::move( block ) );
        }
    }

    // Fast container creation from a scratch span: copies values and skips run detection.
    // Preserves the scratch buffer's capacity for reuse across loop iterations.
    [[nodiscard, gnu::always_inline]] static handle_type
    make_fast_container_from_scratch( detail::small_array_values<low_type> const & values ) {
        if constexpr ( supports_bitset_container ) {
            if ( values.size() >= array_to_bitset_threshold ) {
                return detail::bitset_handle_from_sorted_values<layout_type, CowPolicy>( { values.data(), values.size() } );
            }
        }
        return handle_type::make_array_from_sorted( { values.data(), values.size() } );
    }

    // Reuse-aware twin of make_fast_container_from_scratch: the result is
    // rebuilt into a retired scratch payload of the matching kind when one is
    // available (scratch-reuse path), allocating only on a miss.
    [[nodiscard]] static handle_type make_fast_container_from_scratch_reusing(
        detail::chunk_store<layout_type, CowPolicy> & store,
        detail::small_array_values<low_type> const & values
    );

    // array ∪ array as a result container, decided on the operands' total the way
    // the reference decides it: a total below the bitset threshold bounds the
    // result below it too, so the union is merged straight into a retired (or
    // fresh) array payload — the kernel sizes that payload for its own worst case,
    // store slack included. A larger total may well be a bitset, so both arrays are
    // scattered straight into one (demoted to an array if the shared values leave
    // it below the limit). A retired payload is only ever a sole-owned one, so it
    // never aliases an operand the kernel is still reading.
    // [croaring-ref] deps/croaring/src/containers/mixed_union.c:array_array_container_union
    [[nodiscard]] static handle_type make_array_union_container_reusing(
        detail::chunk_store<layout_type, CowPolicy> & store,
        detail::array_cref<layout_type, CowPolicy> const lhs,
        detail::array_cref<layout_type, CowPolicy> const rhs,
        detail::small_array_values<low_type> & scratch
    );

    // ForcedRunSelectionPolicy defaults to the bitmap's own ambient RunSelectionPolicy
    // (used by every ordinary insert/merge call site below) but can be overridden
    // explicitly — the public, caller-requested optimize()/optimize_for_storage()
    // API forces ForcedRunSelectionPolicy = run_selection_eager regardless of the
    // ambient policy, exactly mirroring CRoaring's explicit run_optimize().
    template <typename ForcedRunSelectionPolicy = RunSelectionPolicy>
    [[nodiscard]] static handle_type make_policy_container_from_sorted_vector(
        detail::small_array_values<low_type> && sorted_values,
        std::uint16_t const bitset_threshold
    );

    template <typename ForcedRunSelectionPolicy = RunSelectionPolicy>
    [[nodiscard]] static handle_type make_policy_container_from_sorted_values(
        std::span<low_type const> const sorted_values,
        std::uint16_t const bitset_threshold
    );

    // One chunk's values as given to add_sorted_many (whole keys, ascending, duplicates allowed).
    [[nodiscard]] static handle_type make_policy_container_from_sorted_keys(
        std::span<key_type const> const sorted_keys,
        std::uint16_t const bitset_threshold
    );

    template <typename ForcedRunSelectionPolicy = RunSelectionPolicy>
    // (Flattened: GCC otherwise calls the functions that find that a container stays as it is.)
    [[nodiscard, gnu::flatten]] static handle_type optimize_container_for_policy(
        handle_type && container
    ) {
        if constexpr ( uses_default_container_set ) {
            return detail::optimize_container_for_storage<layout_type, CowPolicy, ForcedRunSelectionPolicy>(
                std::move( container ),
                array_to_bitset_threshold
            );
        } else {
            auto values{ detail::sorted_values_from_container<layout_type>( container ) };
            detail::small_array_values<low_type> normalized_values;
            normalized_values.assign( values.begin(), values.end() );
            return make_policy_container_from_sorted_vector<ForcedRunSelectionPolicy>(
                std::move( normalized_values ),
                static_cast<std::uint16_t>( array_to_bitset_threshold )
            );
        }
    }

    template <typename ForcedRunSelectionPolicy = RunSelectionPolicy>
    [[nodiscard]] static handle_type optimize_container_keep_bitsets_for_policy(
        handle_type && container
    ) {
        if constexpr ( uses_default_container_set ) {
            return detail::optimize_container_keep_bitsets<layout_type, CowPolicy, ForcedRunSelectionPolicy>(
                std::move( container ),
                array_to_bitset_threshold
            );
        } else {
            if constexpr ( supports_bitset_container ) {
                if ( container.holds_bitset() ) {
                    return container;
                }
            }
            return optimize_container_for_policy<ForcedRunSelectionPolicy>( std::move( container ) );
        }
    }

    [[nodiscard]] static handle_type make_container_from_words_for_policy(
        detail::word_array<layout_type> const & words
    );

    // The state of a merge walk and what it does with a matched pair of chunks (defined with combine()).
    template <detail::set_operation Op, bool InPlace, detail::difference_form Form>
    class combine_walk;

    template <detail::difference_form Form = detail::difference_form::reference>
    [[nodiscard]] static handle_type combine_containers_for_policy(
        handle_type const & lhs,
        handle_type const & rhs,
        detail::set_operation const op
    );

    // Demote a bitset result that falls below the threshold to an array (an empty one to an
    // empty container), retiring the vacated 8 KB payload for take_retired reuse and filling
    // a retired array payload when one is offered. The reference leaves a difference's bitset
    // an array up to DEFAULT_MAX_SIZE values, so chained operations run array kernels instead
    // of full word loops; doing the demotion inside the kernel instead destroyed the adopted
    // scratch bitset (breaking the chunk_store scratch cycle) and regressed the fold-heavy
    // witness up to +14% — hence spine-side, with retirement. The container is demoted where
    // it lies, so a result already in its slot (an in-place kernel's) is neither moved out nor
    // back when it stays a bitset.
    static void demote_sparse_bitset( handle_type & container, chunk_store_type & store );
    // The demotion itself: the bitset holds fewer values than an array can.
    [[gnu::noinline]] static void demote_bitset( handle_type & container, chunk_store_type & store );

    // Same-key bitset×bitset materialized combine, bypassing the 2-D std::visit in
    // combine_containers (whose bitset×bitset arm just forwards to combine_bitset_bitset_into
    // with no array-downgrade, so this is identical minus the dispatch). The dense
    // count=100k scenarios are bitset×bitset, so this is the hot materialized arm —
    // the materialized analog of the in-place fast path in union_merge/operator&=/-=.
    // Out of line: a call is nothing next to 8 KB of words, and the arms for short arrays share the caller's registers.
    [[nodiscard, gnu::noinline]] static handle_type combine_bitset_bitset_for_policy(
        detail::bitset_cref<layout_type, CowPolicy> const lhs,
        detail::bitset_cref<layout_type, CowPolicy> const rhs,
        detail::set_operation const op,
        handle_type && reuse = {}
    );

    // Policy wrapper for the combine spine's run∩bitset arm — same contract as
    // combine_bitset_bitset_for_policy above (identical minus the kernel).
    [[nodiscard]] static handle_type intersect_run_bitset_for_policy(
        detail::run_cref<layout_type, CowPolicy> const runs,
        detail::bitset_cref<layout_type, CowPolicy> const bitset,
        handle_type && reuse = {}
    );

    // `run_side ∩ bitset_side` by the kernel the coverage of the runs calls for, written into a payload `store` retired.
    // The one place that picks among the run∩bitset kernels; the walk of bitmap against bitmap and the streams of
    // interop.hpp both come here.
    template <typename Store>
    [[nodiscard]] static handle_type intersect_run_bitset_by_coverage( handle_type const & run_side, handle_type const & bitset_side, Store & store );

    template <std::ranges::input_range Range>
        requires std::convertible_to<std::ranges::range_reference_t<Range>, key_type>
    [[nodiscard]] bool try_add_many_single_chunk_dense( Range && values ) {
        if constexpr ( !std::ranges::forward_range<Range> || !requires { std::ranges::size( values ); } ) {
            return false;
        } else {
            if ( !chunks_.empty() ) {
                return false;
            }

            auto const count{ std::ranges::size( values ) };
            if ( count < array_to_bitset_threshold ) {
                return false;
            }

            auto it{ std::ranges::begin( values ) };
            auto const last{ std::ranges::end( values ) };
            if ( it == last ) {
                return true;
            }

            auto const first_value{ static_cast<key_type>( *it ) };
            auto const chunk{ layout_type::chunk_key( first_value ) };
            auto bitset_handle{ handle_type::make_bitset_zeroed() };
            auto bitset{ bitset_handle.as_bitset() };
            auto min_low{ layout_type::low_key( first_value ) };
            auto max_low{ min_low };

            for ( ; it != last; ++it ) {
                auto const value{ static_cast<key_type>( *it ) };
                if ( layout_type::chunk_key( value ) != chunk ) {
                    return false;
                }

                auto const low{ layout_type::low_key( value ) };
                static_cast<void>( bitset.add( low ) );
                min_low = std::min( min_low, low );
                max_low = std::max( max_low, low );
            }

            auto const bitset_cardinality{ bitset_handle.cardinality() };
            if ( bitset_cardinality == 0 ) {
                return true;
            }

            auto const span{ static_cast<std::size_t>( max_low ) - static_cast<std::size_t>( min_low ) + 1U };
            if ( bitset_cardinality == span ) {
                // Implicit run-creation site (a fully contiguous range within one
                // chunk from an ordinary add_many call) — gated by RunSelectionPolicy
                // like every other "should sorted/added values become a run"
                // decision. Under run_selection_lazy this falls through to the
                // bitset-cardinality check below, same as for container sets that
                // don't support run containers at all.
                if constexpr ( supports_run_container && RunSelectionPolicy::eager ) {
                    detail::run_container<layout_type> run;
                    run.runs.push_back( frsr::roaring::run<low_type>{ min_low, max_low } );
                    run.cardinality = static_cast<typename detail::run_container<layout_type>::cardinality_type>( bitset_cardinality );
                    chunks_.push_back( chunk, detail::handle_from_run_container<layout_type, CowPolicy>( run ) );
                    size_ = bitset_cardinality;
                    return true;
                } else if constexpr ( !supports_bitset_container ) {
                    return false;
                }
            }

            auto const array_bytes{ bitset_cardinality * sizeof( low_type ) };
            auto const bitset_bytes{ layout_type::word_count * sizeof( std::uint64_t ) };
            if constexpr ( supports_bitset_container ) {
                if ( bitset_cardinality >= array_to_bitset_threshold && bitset_bytes <= array_bytes ) {
                    chunks_.push_back( chunk, std::move( bitset_handle ) );   // counted once it is in: an append that fails adds nothing
                    size_ = bitset_cardinality;
                    return true;
                }
            }

            return false;
        }
    }

    // Calls process( chunk, keys, lows ) for every chunk the ascending `sorted_values` touch, in chunk order, with that
    // chunk's values as they were given (`keys`, duplicates kept) and `lows()`, which hands over their low parts with the
    // duplicates dropped, in a buffer that is reused from chunk to chunk. A bitset takes the keys as they are (a value
    // met twice sets or clears its bit twice); the other kinds ask for the low parts.
    template <typename Process>
    static void for_each_chunk_group( std::span<key_type const> const sorted_values, Process && process ) {
        // A chunk's values are found first. The low parts are copied only when asked for, with the duplicates counted on
        // the side (a duplicate equals the value before it), so the copy has no dependency from one value to the next;
        // the copy is compacted only when it holds duplicates.
        auto const * const keys{ sorted_values.data() };
        auto const size{ sorted_values.size() };
        detail::small_array_values<low_type> lows;
        std::size_t begin{ 0 };
        while ( begin < size ) {
            auto const chunk{ layout_type::chunk_key( keys[ begin ] ) };
            auto end{ begin + 1 };
            while ( end < size && layout_type::chunk_key( keys[ end ] ) == chunk ) {
                ++end;
            }
            auto const count{ end - begin };
            auto const * const group{ keys + begin };
            auto const low_parts{ [ & ]() -> std::span<low_type const> {
                if ( lows.size() < count ) {
                    detail::resize_uninitialized( lows, static_cast<std::uint32_t>( count ) );
                }
                auto * const out{ lows.data() };
                auto repeats{ std::uint32_t{ 0 } };
                out[ 0 ] = layout_type::low_key( group[ 0 ] );
                for ( std::size_t i{ 1 }; i < count; ++i ) {
                    out[ i ]  = layout_type::low_key( group[ i ] );
                    repeats  += static_cast<std::uint32_t>( group[ i ] == group[ i - 1U ] );
                }
                auto const kept{ repeats == 0 ? count : static_cast<std::size_t>( std::unique( out, out + count ) - out ) };
                return { out, kept };
            } };
            process( chunk, std::span<key_type const>{ group, count }, low_parts );
            begin = end;
        }
    }

    [[nodiscard]] bool add_impl( key_type const value, bulk_context * const ctx ) {
        // A detach makes room for the chunk the add may insert, so the insertion does not reallocate the table again.
        if constexpr ( table_sharing ) {
            // A context that add_impl filled for this table, still current, says the table is this bitmap's own: no
            // copy is taken while a context is alive. The build that tests the sharing checks every call.
#if FRSR_ROARING_TEST_SHARE_EVERY_TABLE
            bool const known_own{ false };
#else
            bool const known_own{ ctx != nullptr && ctx->slot != nullptr && ctx->payload_private && ctx->generation == chunks_.generation() };
#endif
            if ( !known_own && unchanged_while_shared( [ this, value ] { return contains( value FRSR_ROARING_ASCENDING_ARGUMENT ); }, chunks_.size() + 1 ) ) {
                return false;
            }
        }
        auto const chunk{ layout_type::chunk_key( value ) };
        auto const low{ layout_type::low_key( value ) };

        // A new chunk enters the table empty and is given its value there. Where one value does not fit the handle (no
        // inline buffer) its container is given the value first, so that a failed allocation leaves no empty chunk.
        constexpr bool value_fits_handle{ handle_type::template inline_capacity<low_type> != 0 };
        auto const with_value{ [ low ] [[ gnu::always_inline ]] () {
            handle_type container;
            if constexpr ( !value_fits_handle ) {
                std::ignore = detail::container_add( container, low );
            }
            return container;
        } };
        // One comparison with the last chunk decides the three cases that need no search (the reference's
        // ra_get_index probes the same key first): the chunk of an ascending run of adds is the last one, and a
        // chunk above it is an append.
        // [croaring-ref] deps/croaring/src/roaring_array.c:ra_get_index
        auto const append{ [ & ] [[ gnu::always_inline ]] () {
            chunks_.push_back( chunk, with_value() );
            return chunks_.last();
        } };
        auto at{ chunks_.end() };
        bool new_chunk{ false };
        if ( chunks_.empty() ) {
            at = append();
            new_chunk = true;
        } else {
            auto const last{ chunks_.last() };
            auto const last_chunk{ chunks_.key( last ) };
            if ( chunk == last_chunk ) {
                at = last;
            } else if ( chunk > last_chunk ) {
                at = append();
                new_chunk = true;
            } else {
                at = chunks_.lower_bound( chunk );
                assert( at != chunks_.end() );   // the last chunk is above this one
                if ( chunks_.key( at ) != chunk ) {
                    at = chunks_.insert( at, chunk, with_value() );
                    new_chunk = true;
                }
            }
        }

        bool const added{ ( !value_fits_handle && new_chunk ) || detail::container_add( chunks_.slot( at ), low ) };
        // The context is filled after the add, which makes the payload private or finds it so, and no copy can intervene
        // before the next call on this context. An add that throws may leave the payload shared with a copy.
        if ( ctx != nullptr ) {
            ctx->chunk           = chunk;
            ctx->at              = at;
            ctx->slot            = &chunks_.slot( at );
            ctx->generation      = chunks_.generation();
            ctx->payload_private = true;
        }
        if ( !added ) { return false; }

        ++size_;
        promote_if_needed( chunks_.slot( at ) );
        return true;
    }

    // The first thing a call that may change the bitmap does, after opening its write_scope: when the chunk table is
    // shared, the call asks `unchanged` (a read of this bitmap and the operands only) whether it would change
    // anything, and returns at once when it would not (true); otherwise the table is made this bitmap's own, with room
    // for `min_capacity` entries, and the call goes on as for a table of its own (false). Under value semantics, and
    // for a table of its own, it is nothing at all.
    template <typename Unchanged>
    [[nodiscard]] [[gnu::always_inline]] bool unchanged_while_shared( Unchanged const & unchanged, std::size_t const min_capacity = 0 ) {
        if constexpr ( table_sharing ) {
            if ( chunks_.must_unshare() ) [[unlikely]] {
                return unchanged_or_unshared( unchanged, min_capacity );
            }
        } else {
            (void)unchanged;
            (void)min_capacity;
        }
        return false;
    }
    // The shared arm of unchanged_while_shared, out of the line of the call it guards.
    template <typename Unchanged>
    [[nodiscard]] [[gnu::cold, gnu::noinline]] bool unchanged_or_unshared( Unchanged const & unchanged, std::size_t const min_capacity ) requires( table_sharing ) {
        if ( unchanged() ) {
            return true;
        }
        chunks_.make_unique( min_capacity );
        return false;
    }

    // `this &= other` or `this -= other` on a shared table: the result is built as the materializing operators build it,
    // into a table of its own, which takes the place of the shared one only when it holds a different number of keys
    // (both operations can only remove keys, so the same number is the same keys). The shared table is never copied, and
    // is left shared when the call changes nothing.
    template <detail::set_operation Op, detail::difference_form Form = detail::difference_form::reference>
    [[gnu::cold, gnu::noinline]] bitmap & combine_while_shared( bitmap const & other ) requires( table_sharing ) {
        static_assert( Op == detail::set_operation::bit_and || Op == detail::set_operation::bit_andnot );
        bitmap result;
        if constexpr ( Op == detail::set_operation::bit_and ) {
            intersect_into( other, result );
        } else {
            difference_into_as<Form>( other, result );
        }
        if ( result.size_ != size_ ) {
            chunks_.swap_tables_with( result.chunks_ );
            size_ = result.size_;
        }
        return *this;
    }

    // Whether every key of `values` is held, and whether any is: the questions a batch of keys asks of a shared table, which
    // stop at the first key that answers them.
    [[nodiscard]] bool holds_all( std::span<key_type const> const values ) const noexcept requires( table_sharing ) {
        return std::ranges::all_of( values, [ this ]( key_type const value ) { return contains( value FRSR_ROARING_ASCENDING_ARGUMENT ); } );
    }
    [[nodiscard]] bool holds_any( std::span<key_type const> const values ) const noexcept requires( table_sharing ) {
        return std::ranges::any_of( values, [ this ]( key_type const value ) { return contains( value FRSR_ROARING_ASCENDING_ARGUMENT ); } );
    }

    // For a call that changes the bitmap whatever it is given: the chunk table is made this bitmap's own.
    [[gnu::always_inline]] void unshare() requires( table_sharing ) {
        if constexpr ( table_sharing ) {
            if ( chunks_.must_unshare() ) [[unlikely]] {
                chunks_.make_unique();
            }
        }
    }

    // The threshold test is the inline part (two loads on the handle line the
    // add just touched); the conversion itself is one cold call per 4096 adds.
    [[gnu::always_inline]] void promote_if_needed( handle_type & slot ) {
        if ( slot.holds_array() && slot.count() >= array_to_bitset_threshold ) [[unlikely]] {
            promote_array( slot );
        }
    }
    [[gnu::cold, gnu::noinline]] void promote_array( handle_type & slot );

    void apply_closed_range_operation(
        key_type const begin_value,
        key_type const end_value,
        detail::range_operation const operation
    );

    void apply_chunk_range_operation(
        chunk_type const chunk,
        low_type const low_begin,
        low_type const low_end,
        detail::range_operation const operation
    );

    // The interop operations against the operands the library holds compiled (see interop_operands.hpp) reach
    // these three through a type-erased view; any other operand is applied by the engine itself.
    void interop_mutate( detail::interop_op op, detail::operand_view const & operand ) noexcept( detail::allocation_failure_terminates );
    [[nodiscard]] size_type interop_count( detail::interop_op op, detail::operand_view const & operand ) const;
    [[nodiscard]] bool interop_test( detail::interop_op op, detail::operand_view const & operand ) const;
    // interop_test( intersects ) for declared sorted keys: for a few keys the choice of the operation and the operand would
    // cost as much as the lookups.
    [[nodiscard]] bool intersects_sorted( std::span<key_type const> keys ) const noexcept;

    // The number of keys of an operand whose size is known (the keys of an interval that the key type can hold).
    [[nodiscard]] static size_type operand_size( bitmap const & operand ) noexcept { return operand.size(); }
    [[nodiscard]] static size_type operand_size( typed_view<bitmap> const operand ) noexcept { return operand.size(); }
    [[nodiscard]] static size_type operand_size( key_range const operand ) noexcept {
        if ( !operand_interval_holds_keys( operand ) ) { return 0; }
        auto const count{ interval_keys_after_first( operand ) + 1 };
        assert( count != 0 && "an interval of every 64-bit key has no size" );
        return static_cast<size_type>( count );
    }

    // The sizes where an interval of every 64-bit key (which has none a size_type holds) is a legal operand: the comparison
    // with a count and the size as a double.
    [[nodiscard]] static bool operand_has_more_than( bitmap const & operand, size_type const count ) noexcept { return operand.size() > count; }
    [[nodiscard]] static bool operand_has_more_than( typed_view<bitmap> const operand, size_type const count ) noexcept { return operand.size() > count; }
    [[nodiscard]] static bool operand_has_more_than( key_range const operand, size_type const count ) noexcept {
        return operand_interval_holds_keys( operand ) && count <= interval_keys_after_first( operand );
    }
    [[nodiscard]] static double operand_size_as_double( bitmap const & operand ) noexcept { return static_cast<double>( operand.size() ); }
    [[nodiscard]] static double operand_size_as_double( typed_view<bitmap> const operand ) noexcept { return static_cast<double>( operand.size() ); }
    [[nodiscard]] static double operand_size_as_double( key_range const operand ) noexcept {
        return operand_interval_holds_keys( operand ) ? static_cast<double>( interval_keys_after_first( operand ) ) + 1.0 : 0.0;
    }
    [[nodiscard]] static bool operand_interval_holds_keys( key_range const operand ) noexcept {
        return !operand.empty() && operand.first <= static_cast<std::uint64_t>( std::numeric_limits<key_type>::max() );
    }
    // the keys of a non-empty interval, clipped to the key type, but the first (one less than its size, which cannot wrap)
    [[nodiscard]] static std::uint64_t interval_keys_after_first( key_range const operand ) noexcept {
        return std::min( operand.last, static_cast<std::uint64_t>( std::numeric_limits<key_type>::max() ) ) - operand.first;
    }

    // Whether the interop operation `Op` would leave `self` as it is (asked of a shared table only). An operand that can
    // be read only once is not read ahead of the operation.
    template <detail::interop_op Op, typename Operand>
    [[nodiscard]] static bool interop_leaves_unchanged( bitmap const & self, Operand const & operand ) {
        if constexpr ( detail::key_sequence<Operand> && !std::ranges::forward_range<Operand const> ) {
            return false;
        } else if constexpr ( Op == detail::interop_op::and_with ) {
            return self.is_subset_of( operand );
        } else if constexpr ( Op == detail::interop_op::or_with ) {
            return self.is_superset_of( operand );
        } else if constexpr ( Op == detail::interop_op::andnot_with ) {
            return !self.intersects( operand );
        } else {
            return false;   // an exclusive-or changes the bitmap unless the operand is empty, which it is rarely
        }
    }

    template <detail::interop_op Op, typename Self, typename Operand>
    static decltype( auto ) interop_dispatch( Self & self, Operand const & operand ) {
        constexpr bool mutating{ Op == detail::interop_op::and_with || Op == detail::interop_op::or_with
                              || Op == detail::interop_op::andnot_with || Op == detail::interop_op::xor_with };
        FRSR_ROARING_WRITE_SCOPE;
        if constexpr ( mutating ) {
            self.settle_counts();
        }
        if constexpr ( detail::is_typed_view_v<Operand> ) {
            static_assert( std::same_as<typename Operand::bitmap_type, bitmap>, "a view is an operand of bitmaps of its own instantiation" );
            if constexpr ( mutating ) {
                // the table that is read is the table that is rewritten (or a table holding the same keys): the answer is
                // known without reading it
                if constexpr ( table_sharing ) {
                    if ( self.shares_storage_with( operand.get() ) ) {
                        if constexpr ( Op == detail::interop_op::andnot_with || Op == detail::interop_op::xor_with ) { self.clear(); }
                        return;
                    }
                }
                if ( &operand.get() == &self ) {
                    if constexpr ( Op == detail::interop_op::andnot_with || Op == detail::interop_op::xor_with ) { self.clear(); }
                    return;
                }
            }
        }
        if constexpr ( mutating ) {
            if constexpr ( table_sharing ) {
                // table_sharing_policy::key_list_checks_first: whether the call would change the bitmap is asked first;
                // otherwise the table is made the bitmap's own whatever the operand is.
                if constexpr ( detail::table_sharing_policy::key_list_checks_first ) {
                if ( self.unchanged_while_shared( [ &self, &operand ] { return interop_leaves_unchanged<Op>( self, operand ); } ) ) {
                    return;
                }
                } else {
                    self.unshare();
                }
            }
        }
        if constexpr ( detail::interop_erasable<Operand, bitmap> ) {
            auto const view{ detail::make_operand_view( operand ) };
            if constexpr ( Op == detail::interop_op::and_with || Op == detail::interop_op::or_with
                        || Op == detail::interop_op::andnot_with || Op == detail::interop_op::xor_with ) {
                self.interop_mutate( Op, view );
            } else if constexpr ( Op == detail::interop_op::and_cardinality || Op == detail::interop_op::xor_cardinality ) {
                return self.interop_count( Op, view );
            } else if constexpr ( Op == detail::interop_op::intersects && detail::is_sorted_keys_v<Operand> ) {
                return self.intersects_sorted( operand.keys );
            } else {
                return self.interop_test( Op, view );
            }
        } else {
            return detail::interop_engine<bitmap>::template run<Op>( self, operand );
        }
    }

    friend struct detail::interop_engine<bitmap>;
    friend struct detail::bitmap_test_access<bitmap>;
    template <typename> friend class typed_view;

    chunk_store_type chunks_;
    size_type size_{};
};

} // namespace frsr::roaring

// The walks of a bitmap against an operand the library holds no compiled form for are templates that the program
// instantiates; they call the library for everything below the operand.
#include <frsr/roaring/interop.hpp>

// The bitmaps the library holds compiled: every key width, copy-on-write policy and run selection policy
// over the default container set. The set is closed: any other bitmap has no definitions to link against.
#define FRSR_ROARING_EXTERN_BITMAP( KEY, COW, RUN_SELECTION ) \
    extern template class bitmap<KEY, default_container_set<KEY>, COW, RUN_SELECTION>; \
    extern template bitmap<KEY, default_container_set<KEY>, COW, RUN_SELECTION> & \
    bitmap<KEY, default_container_set<KEY>, COW, RUN_SELECTION>::combine<detail::set_operation::bit_and, false>( \
        bitmap const &, bitmap * );
#define FRSR_ROARING_EXTERN_BITMAP_RUN( KEY, COW ) \
    FRSR_ROARING_EXTERN_BITMAP( KEY, COW, run_selection_eager ) \
    FRSR_ROARING_EXTERN_BITMAP( KEY, COW, run_selection_lazy )
#define FRSR_ROARING_EXTERN_BITMAP_COW( KEY ) \
    FRSR_ROARING_EXTERN_BITMAP_RUN( KEY, cow_value_semantics ) \
    FRSR_ROARING_EXTERN_BITMAP_RUN( KEY, cow_atomic_refcount ) \
    FRSR_ROARING_EXTERN_BITMAP_RUN( KEY, cow_unsynchronized_refcount )

namespace frsr::roaring {
FRSR_ROARING_EXTERN_BITMAP_COW( std::uint16_t )
FRSR_ROARING_EXTERN_BITMAP_COW( std::uint32_t )
FRSR_ROARING_EXTERN_BITMAP_COW( std::uint64_t )
} // namespace frsr::roaring

#undef FRSR_ROARING_EXTERN_BITMAP_COW
#undef FRSR_ROARING_EXTERN_BITMAP_RUN
#undef FRSR_ROARING_EXTERN_BITMAP

#include <frsr/roaring/library_configuration.hpp>
