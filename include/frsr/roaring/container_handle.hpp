#pragma once

// The concrete, storage-owning container representation replacing
// std::variant<array_container, run_container, bitset_container>.
//
// A container_handle is a fixed 32-byte (½ cacheline) trivially-relocatable
// value: a 16-byte header { count, cardinality, [min,max] endpoints, kind,
// ownership, flags } + a 16-byte body holding either the payload elements
// inline (small arrays / runs) or a spilled { data, capacity } record
// (large arrays / runs, and always the 8 KB bitset word block).
//
// - count / cardinality / [min,max] live in the header so the merge walk and
//   the value-search reject (v < min || v > max) never dereference the body.
// - Ownership carries the CoW / mmap-borrow dimension from birth: `unique`
//   deep-owned (Model 1 value semantics), `shared` refcounted born-shared
//   (Models 2/3), `borrowed` aliasing read-only mapped bytes with no refcount
//   word — copies stay borrowed under every policy and the write barrier
//   clones to private storage on first mutable access.
// - Typed access goes through array_ref / run_ref / bitset_ref proxies which
//   expose the same payload members (.values / .runs / .words) and the same
//   membership / mutation algorithms the former standalone container types
//   had, keeping header fields in sync.
//
// See the container-representation design notes.

#include <frsr/roaring/sorted_search.hpp>
#include <frsr/roaring/tuning.hpp>
#include <frsr/roaring/container_layout.hpp>
#include <frsr/roaring/allocation_policy.hpp>
#include <frsr/roaring/cow_policy.hpp>
#include <frsr/roaring/hw_info.hpp>
#include <frsr/roaring/run.hpp>
#include <frsr/roaring/run_container.hpp>

// Payload allocator backend. Host projects that route their allocations through
// mimalloc (signalled by psi::vm's PSI_VM_HAS_MIMALLOC, or explicitly via
// FRSR_ROARING_HAS_MIMALLOC) get the container payloads there too. This matters
// beyond consistency: on macOS a statically linked mimalloc does not interpose
// the global operator new, so without this the per-container payload traffic
// lands on Apple's (slower for this pattern) system zone allocator while the
// rest of the host's allocations use mimalloc.
#ifndef FRSR_ROARING_HAS_MIMALLOC
#   ifdef PSI_VM_HAS_MIMALLOC
#       define FRSR_ROARING_HAS_MIMALLOC PSI_VM_HAS_MIMALLOC
#   else
#       define FRSR_ROARING_HAS_MIMALLOC 0
#   endif
#endif
#if FRSR_ROARING_HAS_MIMALLOC
#   include <mimalloc.h>
#endif

// Diagnostic-only payload-allocation attribution (counts per originating site
// + size histogram, dumped to stderr at exit). Compile-time gated, default off.
#ifndef FRSR_ROARING_PAYLOAD_ALLOC_STATS
#   define FRSR_ROARING_PAYLOAD_ALLOC_STATS 0
#endif
#if FRSR_ROARING_PAYLOAD_ALLOC_STATS
#   include <atomic>
#   include <cstdio>
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cassert>
#include <cstring>
#include <functional>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#if defined(_M_X64) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

// A program built without mimalloc can still run on it (preloaded, or linked in
// by the host); it is then found by name at run time.
#if !FRSR_ROARING_HAS_MIMALLOC && !defined( _WIN32 ) && __has_include( <dlfcn.h> )
#   include <dlfcn.h>
#   define FRSR_ROARING_FINDS_MIMALLOC 1
#else
#   define FRSR_ROARING_FINDS_MIMALLOC 0
#endif

namespace frsr::roaring::detail {

// The size of the block the allocator hands out for a request of this many
// bytes, where the allocator can be asked; the request itself otherwise.
// Makes one trial allocation, so callers keep the answer.
[[nodiscard]] inline std::size_t allocator_block_bytes( std::size_t const bytes ) noexcept {
#if FRSR_ROARING_HAS_MIMALLOC
    return mi_good_size( bytes );
#elif FRSR_ROARING_FINDS_MIMALLOC
    auto * const good_size{ reinterpret_cast<std::size_t (*)( std::size_t )>( ::dlsym( RTLD_DEFAULT, "mi_good_size"         ) ) };
    auto * const in_heap  { reinterpret_cast<bool (*)( void const * )      >( ::dlsym( RTLD_DEFAULT, "mi_is_in_heap_region" ) ) };
    if ( !good_size || !in_heap ) {
        return bytes;
    }
    // mimalloc being present does not mean operator new goes to it.
    auto * const trial{ ::operator new( bytes, std::nothrow ) };
    auto const from_mimalloc{ trial != nullptr && in_heap( trial ) };
    ::operator delete( trial );
    return from_mimalloc ? good_size( bytes ) : bytes;
#else
    return bytes;
#endif
}

#if FRSR_ROARING_HAS_MIMALLOC
// Container payloads allocate from a DEDICATED per-thread mimalloc heap rather
// than the thread's default heap. mimalloc retires-and-reuses an emptied page
// only while it is the SOLE page in its size-bin queue (_mi_page_retire); in
// the default heap any long-lived co-tenant allocation that lands in the same
// size bin defeats that protection, and the hot intermediate-payload stream
// then cycles a fresh OS page every few allocations (measured on a downstream
// Apple-Silicon workload: a large number of fresh pages and a large amount of
// touched memory, and a large CPU regression, triggered purely by an unrelated
// struct changing size bins). A payload-only
// heap restores the single-page fast path by construction instead of by
// bin-tenancy luck. Frees stay heap-agnostic (mi_free resolves the owning page
// from the address) so payloads may be freed from any thread; mi_heap_delete
// at thread exit migrates still-live blocks to the default heap.
// Split into a POD fast path + cold-outlined creation: a non-trivial
// thread_local (guarded init + registered dtor) costs a guard check on every
// access on top of the TLS resolution itself — on Darwin, where every access
// already pays the _tlv_get_addr thunk, the guarded form measured ~58% dearer
// than a POD slot, and the guard/creation code inlined into payload_heap()
// defeated allocate_payload's own inlining at its call sites. The POD cached
// pointer is zero-initialized (no guard, no thunk beyond the base TLS cost);
// heap creation and end-of-thread cleanup live in the cold path only (the
// lifetime-managing holder there is touched once per thread). A mi_heap_new
// failure leaves the cache null: the cold path is then re-entered on every
// allocation, each falling back to the default heap (same fallback semantics
// as before, failure case only).
[[nodiscard, gnu::cold, gnu::noinline]] inline mi_heap_t * create_payload_heap() noexcept {
    struct holder_t {
        mi_heap_t * const heap{ mi_heap_new() };
        ~holder_t() noexcept { if ( heap ) { mi_heap_delete( heap ); } }
    };
    static thread_local holder_t const holder;
    return holder.heap;
}
[[nodiscard]] inline mi_heap_t * payload_heap() noexcept {
    static thread_local mi_heap_t * cached; // POD/zero-init: guard-free access
    if ( cached == nullptr ) [[unlikely]] {
        cached = create_payload_heap();
    }
    return cached;
}
#endif // FRSR_ROARING_HAS_MIMALLOC

enum class container_kind : std::uint8_t { array = 0, run = 1, bitset = 2 };

enum class storage_ownership : std::uint8_t { unique = 0, shared = 1, borrowed = 2 };

template <typename Layout, typename CowPolicy = cow_value_semantics> class array_ref;
template <typename Layout, typename CowPolicy = cow_value_semantics> class array_cref;
template <typename Layout, typename CowPolicy = cow_value_semantics> class run_ref;
template <typename Layout, typename CowPolicy = cow_value_semantics> class run_cref;
template <typename Layout, typename CowPolicy = cow_value_semantics> class bitset_ref;
template <typename Layout, typename CowPolicy = cow_value_semantics> class bitset_cref;

template <typename Layout, typename CowPolicy = cow_value_semantics>
class container_handle {
public:
    using cow_policy = CowPolicy;

    // Bytes reserved before a spilled payload for its refcount word. 0 under the
    // value-semantics default (no refcount word); the copy path deep-clones.
    static constexpr std::size_t rc_prefix_bytes{ CowPolicy::rc_prefix_bytes };

    using low_type  = typename Layout::low_type;
    using run_type  = ::frsr::roaring::run<low_type>;
    using word_array = std::array<std::uint64_t, Layout::word_count>;

    static constexpr std::size_t handle_size{ 32 };
    static constexpr std::size_t body_size{ 16 };

    // MEASUREMENT KNOB, default off. The reference implementation has no
    // small-buffer optimization anywhere: every container payload and every
    // roaring_array_t array is a bare heap pointer. So a benchmark that lets this
    // library keep values inline is not comparing like with like - it is scoring
    // an advantage the reference cannot have. FRSR_ROARING_NO_SBO forces every
    // payload to spill, which is what an equal-terms comparison needs.
    // The handle layout is deliberately NOT changed: only the usable inline
    // capacity goes to zero, so nothing about size or alignment moves and the
    // knob isolates the SBO alone.
    template <typename E>
    static constexpr std::uint32_t inline_capacity{
        FRSR_ROARING_NO_SBO ? 0U : static_cast<std::uint32_t>( body_size / sizeof( E ) ) };

    // Empty inline array. The fields are initialized here rather than by default
    // member initializers: the copy and move constructors take every byte from
    // their source, and member initializers would first store zeros they then
    // overwrite — stores the compiler cannot drop, because the source might alias
    // the object under construction.
    constexpr container_handle() noexcept
        : count_{ 0 }, cardinality_{ 0 }, min_{ 0 }, max_{ 0 },
          kind_{ container_kind::array }, owner_{ storage_ownership::unique }, flags_{ 0 }, reserved_{ 0 } {}

    container_handle( container_handle const & other ) { clone_from( other ); }

    // Field-wise (not whole-*this memcpy) so locally-built handles stay
    // SROA-able — a memcpy over `this` forces every stack-constructed result
    // through memory.
    container_handle( container_handle && other ) noexcept { adopt_fields_from( other ); }

    container_handle & operator=( container_handle const & other ) {
        if ( this != &other ) [[likely]] {
            release_payload();
            clone_from( other );
        }
        return *this;
    }

    container_handle & operator=( container_handle && other ) noexcept {
        if ( this != &other ) [[likely]] {
            release_payload();
            adopt_fields_from( other );
        }
        return *this;
    }

    ~container_handle() noexcept { release_payload(); }

    // psi::vm relocation opt-in: the spilled pointer is not self-referential and
    // inline payloads are POD element arrays, so memcpy + skip-source-destroy is
    // a correct move+destroy.
    static constexpr bool is_trivially_moveable{ true };

    [[nodiscard]] container_kind    kind () const noexcept { return kind_ ; }
    [[nodiscard]] storage_ownership owner() const noexcept { return owner_; }

    [[nodiscard]] bool holds_array () const noexcept { return kind_ == container_kind::array ; }
    [[nodiscard]] bool holds_run   () const noexcept { return kind_ == container_kind::run   ; }
    [[nodiscard]] bool holds_bitset() const noexcept { return kind_ == container_kind::bitset; }

    // Element count in the payload's own unit: array #values, run #runs, bitset word_count.
    [[nodiscard]] std::uint32_t count      () const noexcept { return count_      ; }
    // The exact element count. A bitset left by a lazy word kernel carries a stale count until a repair
    // counts its words (see cardinality_valid): reading it then is a programming error, so a debug build
    // asserts. A consumer that can meet such a bitset settles it first, or reads stored_cardinality().
    [[nodiscard]] std::uint32_t cardinality() const noexcept { assert( cardinality_valid() ); return cardinality_; }
    [[nodiscard]] bool          empty      () const noexcept { assert( cardinality_valid() ); return cardinality_ == 0; }
    // The header count as stored, exact or not. Only for a count that is adjusted by the bits changed
    // (adjust_cardinality) or recounted, never for a decision.
    [[nodiscard]] std::uint32_t stored_cardinality() const noexcept { return cardinality_; }

    // Valid iff !empty(): smallest / largest value present. Enables the
    // header-only reject (v < min || v > max) without touching the payload.
    // LAZY for bitsets: the bulk word kernels mark the endpoints stale instead
    // of paying an endpoint scan per combine (nothing consumes them mid-merge);
    // the first read recomputes them. Arrays/runs keep them exact for free.
    [[nodiscard]] low_type min_value() const noexcept { ensure_endpoints(); return min_; }
    [[nodiscard]] low_type max_value() const noexcept { return ensure_endpoints(), max_; }

    [[nodiscard]] bool endpoints_valid() const noexcept { return ( flags_ & endpoints_stale_flag ) == 0; }
    void mark_endpoints_stale() noexcept { flags_ |= endpoints_stale_flag; }

    // Bitset cardinality is exact unless a nocard lazy word kernel dirtied it.
    // repair_cardinality() only re-popcounts when this is set — card-updating
    // bulk OR (and ordinary add/remove) leave it clear so a dense K-way union
    // does not re-scan every saturated 8 KB block at finish.
    [[nodiscard]] bool cardinality_valid() const noexcept { return ( flags_ & cardinality_stale_flag ) == 0; }
    // A stale count is never above the true one, which is what lets the count stand in for "at least this
    // many" (the full-container shortcut) while a fold runs. A kernel that only adds bits keeps the count it
    // had and marks it stale; one that may clear bits makes it unknown, which is zero.
    void mark_cardinality_stale  () noexcept { flags_ |= cardinality_stale_flag; }
    void mark_cardinality_unknown() noexcept { cardinality_ = 0; flags_ |= cardinality_stale_flag; }

    [[nodiscard]] bool spilled() const noexcept { return ( flags_ & spilled_flag ) != 0; }

    // ---- typed access ------------------------------------------------------
    //
    // The non-const accessors are the CoW write barrier: under a refcounted
    // policy they first make the payload sole-referent (clone if rc > 1), and
    // under EVERY policy they clone a borrowed (read-only-mapping) payload to
    // private storage, so a mutable ref can never alias another handle's — or
    // a mapping's — payload. Hence they are the only sanctioned way to obtain
    // a mutating view of a possibly-shared or borrowed handle. They can
    // allocate: throwing under a refcounted policy, terminating on allocation
    // failure under the non-refcounted ones (kept noexcept so the Model-1 hot
    // path does not grow exception edges).

    [[nodiscard]] array_ref <Layout, CowPolicy> as_array ()       noexcept( !CowPolicy::refcounted || detail::allocation_failure_terminates );
    [[nodiscard]] array_cref<Layout, CowPolicy> as_array () const noexcept;
    [[nodiscard]] run_ref   <Layout, CowPolicy> as_run   ()       noexcept( !CowPolicy::refcounted || detail::allocation_failure_terminates );
    [[nodiscard]] run_cref  <Layout, CowPolicy> as_run   () const noexcept;
    [[nodiscard]] bitset_ref <Layout, CowPolicy> as_bitset()       noexcept( !CowPolicy::refcounted || detail::allocation_failure_terminates );
    [[nodiscard]] bitset_cref<Layout, CowPolicy> as_bitset() const noexcept;

    template <typename F> decltype( auto ) visit( F && f );
    template <typename F> decltype( auto ) visit( F && f ) const;
    // visit() for a caller that runs once a value (an iterator's step): always inlined, so the step is the
    // dispatch on the kind and the container's own few instructions, with no call.
    template <typename F> [[ gnu::always_inline ]] decltype( auto ) visit_inline( F && f ) const {
        switch ( kind_ ) {
            case container_kind::array : return f( as_array () );
            case container_kind::run   : return f( as_run   () );
            case container_kind::bitset: return f( as_bitset() );
        }
        std::unreachable();
    }

    // ---- factories ---------------------------------------------------------

    [[nodiscard]] static container_handle make_array() noexcept { return {}; }

    [[nodiscard]] static container_handle make_array_from_sorted( std::span<low_type const> sorted_values );

    [[nodiscard]] static container_handle make_run() noexcept {
        container_handle handle;
        handle.kind_ = container_kind::run;
        return handle;
    }

    // An array or run container holding `count` elements that the caller is about to write in full: the payload is one
    // allocation of exactly that size (none when the elements fit the handle's own body), with no growth step and no
    // copy of the empty payload it replaces. The header (cardinality, endpoints) is the caller's to set.
    [[nodiscard]] static container_handle make_array_uninitialized( std::uint32_t const count ) { return make_payload_uninitialized<low_type>( container_kind::array, count ); }
    [[nodiscard]] static container_handle make_run_uninitialized  ( std::uint32_t const count ) { return make_payload_uninitialized<run_type>( container_kind::run, count ); }

    // Zero-initialized word block, cardinality 0.
    [[nodiscard]] static container_handle make_bitset_zeroed() {
        auto handle{ make_bitset_uninitialized() };
        std::memset( handle.payload_data_raw(), 0, sizeof( word_array ) );
        return handle;
    }

    // Uninitialized word block: the caller must overwrite every word and then
    // restore the header invariants (cardinality + endpoints).
    [[nodiscard]] static container_handle make_bitset_uninitialized() {
        container_handle handle;
        handle.kind_  = container_kind::bitset;
        handle.count_ = static_cast<std::uint32_t>( Layout::word_count );
        handle.mark_endpoints_stale();
#if FRSR_ROARING_PAYLOAD_ALLOC_STATS
        payload_alloc_stats().bitset_spill.fetch_add( 1, std::memory_order_relaxed );
#endif
        handle.spill_to( allocate_payload( sizeof( word_array ) ), static_cast<std::uint32_t>( Layout::word_count ) );
        return handle;
    }

    [[nodiscard]] static container_handle make_bitset_from_words( word_array const & words );

    // A handle whose payload aliases caller-owned read-only bytes (an mmapped
    // frozen buffer): always spilled, carries no refcount word, and is never
    // freed by the handle — the mapped bytes must outlive every handle (and
    // every copy of it) borrowing them. Copies alias the same bytes and stay
    // borrowed under every CoW policy; the first mutable access
    // (as_array / as_run / as_bitset) clones the payload to private storage.
    // `count` and `cardinality` follow the usual header semantics; the
    // endpoints are derived from the payload (arrays / runs eagerly, bitsets
    // lazily via the stale flag).
    [[nodiscard]] static container_handle make_borrowed(
        container_kind const kind,
        void const * const payload,
        std::uint32_t const count,
        std::uint32_t const cardinality
    ) noexcept {
        container_handle handle;
        handle.kind_        = kind;
        handle.count_       = count;
        handle.cardinality_ = cardinality;
        // Immutable payload ⇒ capacity == count; growth always goes through the
        // write-barrier clone first.
        handle.body_.spilled = spilled_rep{ const_cast<void *>( payload ), count };
        handle.flags_ = spilled_flag;
        handle.owner_ = storage_ownership::borrowed;
        switch ( kind ) {
            case container_kind::array:
                if ( count != 0 ) {
                    auto const * const values{ static_cast<low_type const *>( payload ) };
                    handle.set_endpoints( values[ 0 ], values[ count - 1 ] );
                }
                break;
            case container_kind::run:
                if ( count != 0 ) {
                    auto const * const runs{ static_cast<run_type const *>( payload ) };
                    handle.set_endpoints( runs[ 0 ].begin, runs[ count - 1 ].end );
                }
                break;
            case container_kind::bitset:
                handle.mark_endpoints_stale();
                break;
        }
        return handle;
    }

    // ---- header maintenance (used by refs and by direct-write call sites) ---

    void set_count      ( std::uint32_t const n ) noexcept { count_       = n; }
    // Stores an exact count, which makes a stale one exact.
    void set_cardinality( std::uint32_t const n ) noexcept {
        cardinality_ = n;
        flags_ &= static_cast<std::uint8_t>( ~cardinality_stale_flag );
    }
    // Makes a stale bitset count exact by counting the payload's words; a no-op on an exact one.
    void settle_cardinality() noexcept {
        if ( !cardinality_valid() ) [[unlikely]] {
            auto const * const words{ payload_data<std::uint64_t>() };
            std::uint32_t count{ 0 };
            for ( std::size_t i{ 0 }; i < Layout::word_count; ++i ) {
                count += static_cast<std::uint32_t>( std::popcount( words[ i ] ) );
            }
            set_cardinality( count );
        }
    }
    // Moves the count by the number of bits a mutation changed. A stale count stays stale, and so is still
    // recounted by the repair, where storing the adjusted value would have declared it exact.
    void adjust_cardinality( std::int32_t const delta ) noexcept {
        cardinality_ += static_cast<std::uint32_t>( delta );
    }
    void set_endpoints  ( low_type const min, low_type const max ) noexcept {
        min_ = min;
        max_ = max;
        flags_ &= static_cast<std::uint8_t>( ~endpoints_stale_flag );
    }
    // Raises the upper endpoint only (an append past the current maximum);
    // requires the endpoints to be valid already.
    void set_max_value  ( low_type const max ) noexcept {
        assert( endpoints_valid() );
        max_ = max;
    }

    // ---- scratch payload reuse (CRoaring persistent-dst analog) -------------
    //
    // A scratch bitmap's clear_keep_capacity() retires its slots instead of
    // destroying them, and the in-place combine walk retires each consumed
    // slot; the next materializing site rebuilds its result into a retired
    // payload via chunk_store::take_retired(), so the per-combine
    // free-everything/reallocate-everything churn collapses to in-place writes
    // — the same buffer-reuse CRoaring gets from growing a persistent dst
    // container (array_container_grow) instead of allocating fresh ones.

    // True when this handle solely owns a spilled payload of `kind` that a
    // rebuilt result may overwrite in place. Sole ownership (unique, or shared
    // with rc == 1) naturally excludes retired pass-through entries that still
    // co-own a live source bitmap's payload.
    [[nodiscard]] bool offers_reusable_payload( container_kind const kind ) const noexcept {
        if ( !spilled() || kind_ != kind ) {
            return false;
        }
        switch ( owner_ ) {
            case storage_ownership::unique  : return true;
            case storage_ownership::shared  :
                if constexpr ( CowPolicy::refcounted ) {
                    return CowPolicy::rc_load( rc_slot_of( spill().data ) ) == 1;
                }
                return false;
            case storage_ownership::borrowed: return false;
        }
        return false; // unreachable
    }

    // True when a mutating accessor would not have to clone: the payload is
    // inline, uniquely owned, or shared with nobody else left holding it. The
    // same three checks make_payload_unique() performs, exposed so a caller can
    // choose to compute a fresh result instead of cloning-then-mutating.
    [[nodiscard]] bool payload_is_unshared() const noexcept {
        if ( owner_ == storage_ownership::borrowed ) [[unlikely]] {
            return false;
        }
        if constexpr ( CowPolicy::refcounted ) {
            if ( spilled() && CowPolicy::rc_load( rc_slot_of( spill().data ) ) != 1 ) {
                return false;
            }
        }
        return true;
    }

    // A handle on the same contents as `master`, which it aliases without touching it: a spilled payload is borrowed
    // (as a mapped one is: copies alias it too, nothing is counted or freed, and the first mutable access clones it
    // into private storage), an inline payload is copied by value. The header, cardinality and endpoints included,
    // is the master's, so nothing has to be derived again; the capacity is the count (a payload that is never
    // written in place is never grown in place). Reads the master's header and payload pointer, writes nothing of it.
    // The master's payload must outlive every handle made from it, and be left unchanged.
    [[nodiscard]] static container_handle make_borrowed_alias( container_handle const & master ) noexcept {
        container_handle handle;
        handle.copy_fields_from( master );
        if ( master.spilled() ) {
            handle.owner_ = storage_ownership::borrowed;
            handle.spill().capacity = master.count_;
        }
        return handle;
    }

    // Whether both handles are spilled onto the very same payload (a copy of a handle under a refcounted
    // policy, or a borrowed alias of it). Inline payloads are values and never shared.
    [[nodiscard]] bool shares_payload_with( container_handle const & other ) const noexcept {
        return spilled() && other.spilled() && spill().data == other.spill().data;
    }

    // Starts fetching, for writing, the count of a counted payload, ahead of the copy or the release of this handle that
    // writes it: a walk over many handles then overlaps the misses on their counts. Nothing for any other payload.
    void prefetch_payload_count() const noexcept {
        if constexpr ( CowPolicy::refcounted ) {
            if ( spilled() && owner_ != storage_ownership::borrowed ) {
                __builtin_prefetch( rc_slot_of( spill().data ), 1 );
            }
        }
    }

    // The reference count of a spilled payload under a refcounted policy; 0 for an inline payload, for a
    // borrowed one, and under a policy without counts. A diagnostic for tests that pin down which operations
    // leave a published payload's count alone.
    [[nodiscard]] std::uint32_t payload_refcount() const noexcept {
        if constexpr ( CowPolicy::refcounted ) {
            if ( spilled() && owner_ != storage_ownership::borrowed ) { return CowPolicy::rc_load( rc_slot_of( spill().data ) ); }
        }
        return 0;
    }

    // Header resets for a payload handed back by take_retired(): the storage
    // (and ownership/refcount word) stays, the logical contents restart empty.
    void reset_for_array_reuse() noexcept {
        count_       = 0;
        cardinality_ = 0;
        flags_       = spilled_flag;
    }
    // Bitsets restart as a full uninitialized word block (the reuse sites
    // overwrite every word, mirroring make_bitset_uninitialized).
    void reset_for_bitset_reuse() noexcept {
        count_       = static_cast<std::uint32_t>( Layout::word_count );
        cardinality_ = 0;
        flags_       = spilled_flag | endpoints_stale_flag;
    }

    // ---- raw payload plumbing (used by the ref proxies) ---------------------

    [[nodiscard]] void       * payload_data_raw()       noexcept { return spilled() ? spill().data : body_.inline_bytes; }
    [[nodiscard]] void const * payload_data_raw() const noexcept { return spilled() ? spill().data : body_.inline_bytes; }

    template <typename E> [[nodiscard]] E       * payload_data()       noexcept { return static_cast<E       *>( payload_data_raw() ); }
    template <typename E> [[nodiscard]] E const * payload_data() const noexcept { return static_cast<E const *>( payload_data_raw() ); }

    template <typename E>
    [[nodiscard]] std::uint32_t payload_capacity() const noexcept {
        return spilled() ? spill().capacity : inline_capacity<E>;
    }

    // Grows the payload to hold at least `required` elements of E, preserving
    // the first count() elements. Never shrinks. The grow path is outlined cold:
    // it inlines rc-header allocation + memcpy + release, and the combine kernels
    // call ensure-capacity from several resize sites — inlining the slow path at
    // each bloated those kernels ~10x vs their CRoaring counterparts (I-cache
    // footprint measured off the real Release binary in the round-6 asm pass).
    template <typename E>
    [[gnu::always_inline]] void ensure_payload_capacity( std::uint32_t const required ) {
        if ( required <= payload_capacity<E>() ) [[likely]] {
            return;
        }
        grow_payload_capacity<E>( required );
    }

    // Returns the payload to the allocator at its actual size, for the explicit
    // compaction call (bitmap::shrink_to_fit) — never on a mutation path, which
    // wants the slack it grew. Returns the bytes given back.
    //
    // Only a SOLE-OWNED spilled payload shrinks: reallocating a shared one would
    // clone it (more memory, not less) and leave the other owners on the old
    // block. Doubling leaves a payload up to 2x oversized, so the guard is that
    // the smaller block at least halves the allocation — a marginal shrink
    // reallocates within the same allocator size class and returns nothing.
    template <typename E>
    [[using gnu: cold, noinline]] std::size_t shrink_payload_to_fit() {
        if ( !spilled() || count_ == 0 || !payload_is_unshared() ) {
            return 0;
        }
        auto const capacity{ spill().capacity };
        if ( count_ >= capacity ) {
            return 0;
        }
        auto const old_bytes{ rc_prefix_bytes + std::size_t{ capacity } * sizeof( E ) };
        auto const new_bytes{ rc_prefix_bytes + std::size_t{ count_   } * sizeof( E ) };
        if ( new_bytes * 2 > old_bytes ) {
            return 0;
        }
        auto * const fresh{ allocate_payload( std::size_t{ count_ } * sizeof( E ) ) };
        std::memcpy( fresh, payload_data_raw(), std::size_t{ count_ } * sizeof( E ) );
        free_payload( spill().data, std::size_t{ capacity } * sizeof( E ) );
        spill_to( fresh, count_ );
        return old_bytes - new_bytes;
    }

    // The block a payload of E moves into when it must hold `required` elements: at least that many, and at
    // least double the current capacity. The caller fills it and hands it to adopt_grown_payload(); until then
    // the current payload is untouched, so a caller that rewrites the payload anyway can write its result
    // straight into the block instead of copying the payload across first.
    template <typename E>
    struct grown_payload {
        E *           data;
        std::uint32_t capacity;
    };

    template <typename E>
    [[using gnu: cold]] grown_payload<E> allocate_grown_payload( std::uint32_t const required ) {
#if FRSR_ROARING_PAYLOAD_ALLOC_STATS
        ( spilled() ? payload_alloc_stats().grow_chain : payload_alloc_stats().grow_first ).fetch_add( 1, std::memory_order_relaxed );
#endif
        auto const grown{ std::max( required, payload_capacity<E>() * 2U ) };
        return { static_cast<E *>( allocate_payload( std::size_t{ grown } * sizeof( E ) ) ), grown };
    }

    // A block of `capacity` elements for a caller that rewrites the payload into a block of its own - the
    // copy-on-write clone and the rewrite in one, where the barrier's clone would be copied over at once.
    template <typename E>
    [[using gnu: cold]] grown_payload<E> allocate_replacement_payload( std::uint32_t const capacity ) {
#if FRSR_ROARING_PAYLOAD_ALLOC_STATS
        payload_alloc_stats().cow_clone.fetch_add( 1, std::memory_order_relaxed );
#endif
        return { static_cast<E *>( allocate_payload( std::size_t{ capacity } * sizeof( E ) ) ), capacity };
    }

    // Makes the block the payload and lets go of the previous one: freed when this handle was its only owner, else
    // (shared with a copy, or borrowed from a mapping) only this handle's claim on it is dropped. count() is the
    // caller's to set.
    template <typename E>
    [[gnu::always_inline]] void adopt_grown_payload( grown_payload<E> const grown ) noexcept {
        if ( spilled() ) {
            release_payload_of( std::size_t{ spill().capacity } * sizeof( E ) );
        }
        spill_to( grown.data, grown.capacity );
    }

    template <typename E>
    [[using gnu: cold, noinline]] void grow_payload_capacity( std::uint32_t const required ) {
        auto const grown{ allocate_grown_payload<E>( required ) };
        // memmove, not memcpy: g++ lowers a variable-length memcpy inline to a string-move instruction, which costs a few
        // tens of cycles even for no bytes, and the first growth of a fresh container copies none
        std::memmove( grown.data, payload_data_raw(), std::size_t{ count_ } * sizeof( E ) );
        adopt_grown_payload<E>( grown );
    }

private:
    template <typename E>
    [[nodiscard]] static container_handle make_payload_uninitialized( container_kind const kind, std::uint32_t const count ) {
        container_handle handle;
        handle.kind_  = kind;
        handle.count_ = count;
        if ( count > inline_capacity<E> ) {
#if FRSR_ROARING_PAYLOAD_ALLOC_STATS
            payload_alloc_stats().grow_first.fetch_add( 1, std::memory_order_relaxed );
#endif
            handle.spill_to( allocate_payload( std::size_t{ count } * sizeof( E ) ), count );
        }
        return handle;
    }

    static constexpr std::uint8_t spilled_flag          { 0x01 };
    static constexpr std::uint8_t endpoints_stale_flag  { 0x02 };
    static constexpr std::uint8_t cardinality_stale_flag{ 0x04 };

    // Recomputes stale [min,max] from the payload (bitset word scan; arrays and
    // runs keep them exact eagerly). Header-only mutation, hence the mutable
    // endpoint fields.
    void ensure_endpoints() const noexcept;

    struct spilled_rep {
        void        * data;
        std::uint32_t capacity;   // in elements of the payload's element type
    };

    // The two alternatives ever held in a handle's inline body: raw bytes for
    // small in-body payloads (arrays/runs staying within SBO capacity), or the
    // { data, capacity } record once the payload spills to a separate
    // allocation. Per [class.union]/[basic.life], writing a named union member
    // and later reading that SAME named member is well-defined without
    // std::launder — laundering is only required when a raw byte buffer is
    // reinterpret_cast to a different type, which a union member access never
    // does. Both alternatives are trivially copyable, so the union itself is
    // trivially copyable/relocatable — whole-object memcpy over `body_`
    // (copy_fields_from / clone_borrowed_payload) stays exactly as safe as it
    // was over the raw byte array.
    union body_union_t {
        std::byte   inline_bytes[ body_size ];
        spilled_rep spilled;
    };

    [[nodiscard]] spilled_rep       & spill()       noexcept { return body_.spilled; }
    [[nodiscard]] spilled_rep const & spill() const noexcept { return body_.spilled; }

    void spill_to( void * const data, std::uint32_t const capacity ) noexcept {
        body_.spilled = spilled_rep{ data, capacity };
        flags_ |= spilled_flag;
        if constexpr ( CowPolicy::refcounted ) {
            // Born shared (rc == 1), never promoted in place later: copies only
            // ever touch the refcount, so they cannot disturb concurrent readers
            // of the source handle. Invariant under a refcounted policy:
            // owner == shared ⟺ spilled.
            owner_ = storage_ownership::shared;
        } else {
            owner_ = storage_ownership::unique;
        }
    }

    // Payloads carry an rc_prefix_bytes-wide refcount word immediately before
    // the returned pointer ([ rc ][ payload ] in one allocation); the returned
    // pointer addresses the payload so accessors never see the prefix. Under the
    // value-semantics default rc_prefix_bytes == 0 and both reduce to a plain
#if FRSR_ROARING_PAYLOAD_ALLOC_STATS
    // Diagnostic-only (compile-time gated, default off): attributes payload
    // allocations to their originating site + a size histogram, printed to
    // stderr at process exit. Counts only — do not use for timing.
    struct payload_alloc_stats_t {
        std::atomic<std::uint64_t> total{}, cls448{}, bitset_spill{}, grow_first{}, grow_chain{}, cow_clone{}, borrowed_clone{};
        std::atomic<std::uint64_t> size_log2[ 24 ]{};
        ~payload_alloc_stats_t() {
            std::fprintf( stderr, "[payload-alloc] total=%llu cls(432,448]=%llu bitset_spill=%llu grow_first=%llu grow_chain=%llu cow_clone=%llu borrowed_clone=%llu\n",
                (unsigned long long)total.load(), (unsigned long long)cls448.load(), (unsigned long long)bitset_spill.load(),
                (unsigned long long)grow_first.load(), (unsigned long long)grow_chain.load(),
                (unsigned long long)cow_clone.load(), (unsigned long long)borrowed_clone.load() );
            for ( auto i{ 0U }; i < 24U; ++i ) {
                if ( auto const n{ size_log2[ i ].load() } ) {
                    std::fprintf( stderr, "[payload-alloc]   size<=%u B: %llu\n", 1U << i, (unsigned long long)n );
                }
            }
        }
    };
    static payload_alloc_stats_t & payload_alloc_stats() { static payload_alloc_stats_t s; return s; }
#endif

    // new/delete. free_payload always rebases by the *compile-time* offset (not
    // runtime owner) so a demoted-to-unique shared payload still frees its base.
    //
    // A bitset word block is allocated so that the WORDS start on a cache line,
    // as the reference's roaring_aligned_malloc places them: the word kernels
    // move whole 64-byte vectors, and a block whose words begin 8 bytes into a
    // line (the refcount word's width) splits every load and store across two
    // lines. The refcount word keeps its place immediately before the payload.
    //
    // A refcounted word block comes from a plain allocation one line larger
    // than the words, and the words start at the first line boundary that
    // leaves room for the refcount word: an allocation that asks the
    // allocator for the alignment costs more than this one does (glibc
    // over-allocates and trims for it). The two bytes before the refcount
    // word hold the distance from the allocation's base to the words, for
    // the free side.
    //
    // A size-class allocator places blocks of this size at a regular spacing
    // (mimalloc: 10240 bytes), so the refcount words of all the word blocks
    // of a bitmap fall into a few dozen cache sets. A walk that only touches
    // the refcounts (a copy, a release) of more blocks than those sets hold
    // then misses the cache on every one. Where the allocator can say how
    // large the block it hands out really is, the words start a whole number
    // of lines further into it, a number picked from the block's address, so
    // the refcount words spread over many more sets. Only bytes the allocator
    // would leave unused anyway are taken.
    static constexpr std::size_t payload_line_bytes{ 64 };
    static constexpr std::size_t payload_colour_limit{ 16 };
    [[nodiscard]] static constexpr bool line_aligned_payload( std::size_t const bytes ) noexcept {
        return bytes == sizeof( word_array );
    }
    // A refcounted word block: placed by allocate_word_block.
    [[nodiscard]] static constexpr bool placed_payload( std::size_t const bytes ) noexcept {
        return line_aligned_payload( bytes ) && rc_prefix_bytes != 0;
    }
    using word_block_offset = std::uint16_t;
    // What sits between the base of a word block's allocation and its words at the least: the offset and the
    // refcount word. Allocations are aligned to at least this, so the words start within a line of the base.
    static constexpr std::size_t word_block_head_bytes{ 16 };
    static_assert( rc_prefix_bytes + sizeof( word_block_offset ) <= word_block_head_bytes );
    static_assert( __STDCPP_DEFAULT_NEW_ALIGNMENT__ >= word_block_head_bytes );
    struct word_block_shape {
        std::size_t bytes;   // the size to ask the allocator for
        std::size_t colours; // how many starting lines the words may take (a power of two)
    };
    [[nodiscard]] static word_block_shape word_block() noexcept {
        // Kept as one word, the colours in its low byte: a thread sees either nothing yet, and works the shape
        // out for itself, or all of it. A local static of two fields would rely on the build guarding its
        // initialisation, and a build may turn those guards off.
        static std::atomic<std::size_t> packed{ 0 };
        static_assert( payload_colour_limit < 256 );
        auto shape{ packed.load( std::memory_order_relaxed ) };
        if ( shape == 0 ) [[unlikely]] {
            auto const needed{ payload_line_bytes + sizeof( word_array ) };
            auto const given { allocator_block_bytes( needed ) };
            auto const spare { ( given - needed ) / payload_line_bytes };
            auto const colours{ std::min( std::bit_floor( spare + 1 ), payload_colour_limit ) };
            shape = ( ( colours > 1 ? given : needed ) << 8U ) | colours;
            packed.store( shape, std::memory_order_relaxed );
        }
        return word_block_shape{ shape >> 8U, shape & 0xFFU };
    }
    [[nodiscard]] static std::size_t payload_colour( std::byte const * const base, std::size_t const colours ) noexcept {
        auto const line{ reinterpret_cast<std::uintptr_t>( base ) / payload_line_bytes };
        return static_cast<std::size_t>( ( static_cast<std::uint64_t>( line ) * 0x9E3779B97F4A7C15ULL ) >> 32 ) & ( colours - 1 );
    }
    [[nodiscard]] static std::byte * word_block_offset_slot( std::byte * const data ) noexcept {
        return data - rc_prefix_bytes - sizeof( word_block_offset );
    }
    // The word blocks a thread freed last wait here, in a ring, for its next bitsets (how many: spare_word_blocks,
    // see tuning.hpp). An operation that makes bitsets and drops them, or drops some and makes others, then goes
    // round the allocator, whose path for a block of this size is long, and the blocks it gets back are still in
    // the cache. The block kept longest is taken first. They are freed when the thread ends, and a block freed
    // after that goes straight to the allocator.
    struct spare_word_block {
        void *        words[ spare_word_blocks ]{};
        std::uint32_t first{ 0 }; // the block freed longest ago: the next to be taken
        std::uint32_t count{ 0 };
        bool          gone { false };
        [[nodiscard]] void * take() noexcept {
            auto * const data{ words[ first ] };
            first = ( first + 1 ) & ( spare_word_blocks - 1 );
            --count;
            return data;
        }
        void keep( void * const data ) noexcept {
            words[ ( first + count++ ) & ( spare_word_blocks - 1 ) ] = data;
        }
        ~spare_word_block() noexcept {
            while ( count != 0 ) {
                release_word_block( take() );
            }
            gone = true;
        }
    };
    [[nodiscard]] static spare_word_block & spare_block() noexcept {
        static thread_local spare_word_block spare;
        return spare;
    }
    // Out of line: a call is nothing next to the 8 KB it hands out, and its callers stay small.
    [[nodiscard, gnu::noinline]] static void * allocate_word_block() {
        if ( auto & spare{ spare_block() }; spare.count != 0 ) {
            auto * const data{ static_cast<std::byte *>( spare.take() ) };
            if constexpr ( CowPolicy::refcounted ) {
                CowPolicy::rc_construct( data - rc_prefix_bytes );
            }
            return data;
        }
        auto const shape{ word_block() };
#if FRSR_ROARING_HAS_MIMALLOC
        void * raw;
        if ( auto * const heap{ payload_heap() } ) [[likely]] {
            raw = mi_heap_malloc( heap, shape.bytes );
            if ( raw == nullptr ) [[unlikely]] { throw std::bad_alloc{}; }
        } else { // mi_heap_new failure fallback: default heap, mi_new OOM semantics
            raw = mi_new( shape.bytes );
        }
        auto * const base{ static_cast<std::byte *>( raw ) };
#else
        auto * const base{ static_cast<std::byte *>( ::operator new( shape.bytes ) ) };
#endif
        auto const address{ reinterpret_cast<std::uintptr_t>( base ) };
        auto const to_line{ ( ( address + word_block_head_bytes + payload_line_bytes - 1 ) & ~std::uintptr_t{ payload_line_bytes - 1 } ) - address };
        auto const colour { shape.colours > 1 ? payload_colour( base, shape.colours ) : std::size_t{ 0 } };
        auto const offset { static_cast<word_block_offset>( to_line + colour * payload_line_bytes ) };
        auto * const data { base + offset };
        std::memcpy( word_block_offset_slot( data ), &offset, sizeof( offset ) );
        if constexpr ( CowPolicy::refcounted ) {
            CowPolicy::rc_construct( data - rc_prefix_bytes );
        }
        return data;
    }

    [[nodiscard]] static void * allocate_payload( std::size_t const bytes ) {
        if ( placed_payload( bytes ) ) {
            return allocate_word_block();
        }
        auto const prefix{ rc_prefix_bytes };
        auto const total { prefix + bytes };
#if FRSR_ROARING_PAYLOAD_ALLOC_STATS
        {
            auto & s{ payload_alloc_stats() };
            auto const sz{ rc_prefix_bytes + bytes };
            s.total.fetch_add( 1, std::memory_order_relaxed );
            if ( sz > 432 && sz <= 448 ) { s.cls448.fetch_add( 1, std::memory_order_relaxed ); }
            auto bucket{ 0U }; while ( ( std::size_t{ 1 } << bucket ) < sz && bucket < 23U ) { ++bucket; }
            s.size_log2[ bucket ].fetch_add( 1, std::memory_order_relaxed );
        }
#endif
#if FRSR_ROARING_HAS_MIMALLOC
        void * raw;
        if ( auto * const heap{ payload_heap() } ) [[likely]] {
            raw = line_aligned_payload( bytes )
                ? mi_heap_malloc_aligned( heap, total, payload_line_bytes )
                : mi_heap_malloc        ( heap, total );
            if ( raw == nullptr ) [[unlikely]] { throw std::bad_alloc{}; }
        } else { // mi_heap_new failure fallback: default heap, mi_new OOM semantics
            raw = line_aligned_payload( bytes )
                ? mi_new_aligned( total, payload_line_bytes )
                : mi_new        ( total );
        }
        auto * const base{ static_cast<std::byte *>( raw ) };
#else
        auto * const base{ static_cast<std::byte *>( line_aligned_payload( bytes )
            ? ::operator new( total, std::align_val_t{ payload_line_bytes } )
            : ::operator new( total ) ) };
#endif
        auto * const data{ base + prefix };
        if constexpr ( CowPolicy::refcounted ) {
            CowPolicy::rc_construct( data - rc_prefix_bytes );
        }
        return data;
    }

    // `bytes` must be the size the payload was allocated with (capacity, not count).
    static void free_payload( void * const data, std::size_t const bytes ) noexcept {
        if ( placed_payload( bytes ) ) {
            free_word_block( data );
            return;
        }
        auto * const base{ static_cast<std::byte *>( data ) - rc_prefix_bytes };
#if FRSR_ROARING_HAS_MIMALLOC
        mi_free( base );
#else
        if ( line_aligned_payload( bytes ) ) {
            ::operator delete( base, std::align_val_t{ payload_line_bytes } );
        } else {
            ::operator delete( base );
        }
#endif
    }
    // Out of line, as allocate_word_block is.
    [[gnu::noinline]] static void free_word_block( void * const data ) noexcept {
        if ( auto & spare{ spare_block() }; spare.count != spare_word_blocks && !spare.gone ) {
            spare.keep( data );
            return;
        }
        release_word_block( data );
    }
    static void release_word_block( void * const data ) noexcept {
        auto * const words{ static_cast<std::byte *>( data ) };
        word_block_offset offset;
        std::memcpy( &offset, word_block_offset_slot( words ), sizeof( offset ) );
#if FRSR_ROARING_HAS_MIMALLOC
        mi_free( words - offset );
#else
        ::operator delete( words - offset );
#endif
    }
    void free_payload( void * const data ) const noexcept {
        free_payload( data, std::size_t{ spill().capacity } * element_size() );
    }

    [[nodiscard]] static void * rc_slot_of( void * const payload ) noexcept {
        return static_cast<std::byte *>( payload ) - rc_prefix_bytes;
    }

    void release_payload() noexcept {
        if ( spilled() ) {
            release_payload_of( std::size_t{ spill().capacity } * element_size() );
        }
    }

    // Drops this handle's claim on its payload, which was allocated with `bytes`: freed when this handle was its
    // only owner; left to the other holders when shared; untouched when borrowed.
    void release_payload_of( std::size_t const bytes ) noexcept {
        assert( spilled() );
        if constexpr ( CowPolicy::refcounted ) {
            if ( owner_ == storage_ownership::shared ) {
                if ( CowPolicy::rc_decrement_is_last( rc_slot_of( spill().data ) ) ) {
                    free_payload( spill().data, bytes );
                }
                return;
            }
        }
        if ( owner_ == storage_ownership::unique ) {
            free_payload( spill().data, bytes );
        }
    }

    // CoW write barrier: makes the payload private before handing out a mutable
    // view. A borrowed payload (read-only mapping, no refcount word — reading
    // one would stray outside the mapping) clones under EVERY policy; a shared
    // one only when co-owned. rc == 1 (the common case for a handle that was
    // never copied, or already cloned) mutates in place; rc > 1 clones to a
    // fresh born-shared payload and drops this handle's reference to the old
    // one. Under a non-refcounted policy this reduces to the single
    // predictably-never-taken borrowed check.
    // Only the DECISION lives here: the whole body is on the path of every single-value
    // mutation (an add through container_add re-acquires the mutable view per value), so
    // it has to inline into its callers. The clone arms are outlined for exactly that
    // reason — inline, their allocate + copy + release code exceeds the inliner's budget
    // and the barrier is emitted as an out-of-line call per mutation, which is how it
    // came to hold its own line in a downstream profile.
    void make_payload_unique() noexcept( !CowPolicy::refcounted || detail::allocation_failure_terminates ) {
        if ( owner_ == storage_ownership::borrowed ) [[unlikely]] {
            clone_borrowed_payload();
            return;
        }
        if constexpr ( CowPolicy::refcounted ) {
            if ( !spilled() ) {
                return;
            }
            if ( CowPolicy::rc_load( rc_slot_of( spill().data ) ) == 1 ) [[likely]] {
                return;   // sole referent — mutate in place
            }
            clone_shared_payload();
        }
    }

    // The co-owned arm of the write barrier: clone to a fresh born-shared payload and
    // drop this handle's reference to the old one. Cold by construction — a handle is
    // only co-owned between a copy and the first write through either side.
    [[gnu::noinline, gnu::cold]] void clone_shared_payload() noexcept( !CowPolicy::refcounted || detail::allocation_failure_terminates )
        requires( CowPolicy::refcounted )
    {
        auto * const old_payload{ spill().data };
#if FRSR_ROARING_PAYLOAD_ALLOC_STATS
        payload_alloc_stats().cow_clone.fetch_add( 1, std::memory_order_relaxed );
#endif
        auto * const fresh{ allocate_payload( std::size_t{ spill().capacity } * element_size() ) };
        std::memcpy( fresh, old_payload, std::size_t{ count_ } * element_size() );
        if ( CowPolicy::rc_decrement_is_last( rc_slot_of( old_payload ) ) ) {
            free_payload( old_payload );
        }
        spill().data = fresh;
    }

    // Clones a borrowed payload into private storage: inline when it fits the
    // body (small arrays / runs — no allocation), else a fresh exact-capacity
    // allocation (born shared under a refcounted policy, unique otherwise).
    // The mapped source bytes are only read. noexcept-shaped like the barrier:
    // under a non-refcounted policy an allocation failure here terminates
    // rather than widening every Model-1 mutable accessor into a throwing one.
    [[gnu::cold]] void clone_borrowed_payload() noexcept( !CowPolicy::refcounted || detail::allocation_failure_terminates ) {
        auto const bytes{ std::size_t{ count_ } * element_size() };
        void const * const source{ spill().data };
        // inline where the build has inline storage and the payload fits it (bitsets, the 8 KB block, never do): the
        // inline capacity of the element type is what payload_capacity() reports for a payload that is not spilled
        if ( !FRSR_ROARING_NO_SBO && bytes <= body_size ) {
            flags_ &= static_cast<std::uint8_t>( ~spilled_flag );
            owner_ = storage_ownership::unique;
            std::memcpy( body_.inline_bytes, source, bytes );
        } else {
#if FRSR_ROARING_PAYLOAD_ALLOC_STATS
            payload_alloc_stats().borrowed_clone.fetch_add( 1, std::memory_order_relaxed );
#endif
            auto * const fresh{ allocate_payload( bytes ) };
            std::memcpy( fresh, source, bytes );
            spill_to( fresh, count_ );
        }
    }

    void reset_to_empty() noexcept {
        count_       = 0;
        cardinality_ = 0;
        kind_        = container_kind::array;
        owner_       = storage_ownership::unique;
        flags_       = 0;
    }

    [[nodiscard]] std::size_t element_size() const noexcept {
        switch ( kind_ ) {
            case container_kind::array : return sizeof( low_type );
            case container_kind::run   : return sizeof( run_type );
            case container_kind::bitset: return sizeof( std::uint64_t );
        }
        return 0; // unreachable
    }

    void copy_fields_from( container_handle const & other ) noexcept {
        // One whole-object byte copy: every field is trivially copyable (the body is a
        // union of trivially-copyable alternatives) and the class is trivially
        // moveable, so this is the move — two vector moves instead of seven field
        // copies and a memcpy, on the path every emitted result chunk takes.
        std::memcpy( static_cast<void *>( this ), static_cast<void const *>( &other ), sizeof( container_handle ) );
    }

    void adopt_fields_from( container_handle & other ) noexcept {
        copy_fields_from( other );
        other.reset_to_empty();
    }

    void clone_from( container_handle const & other ) {
        copy_fields_from( other );
        if ( owner_ == storage_ownership::borrowed ) {
            // Borrowed payloads live in a read-only mapping with no refcount
            // word: the copy aliases the same mapped bytes and stays borrowed
            // (zero-copy under every policy — this is what makes copying an
            // all-borrowed mmapped master a pure SoA-array memcpy); the write
            // barrier clones on first mutation.
            return;
        }
        if constexpr ( CowPolicy::refcounted ) {
            // Spilled payloads are shared by refcount (owner_ == shared came over
            // with the fields); inline bodies were value-copied by the memcpy.
            if ( other.spilled() ) {
                CowPolicy::rc_increment( rc_slot_of( spill().data ) );
            }
        } else {
            owner_ = storage_ownership::unique;
            if ( other.spilled() ) {
                auto const bytes{ std::size_t{ other.spill().capacity } * other.element_size() };
                auto * const fresh{ allocate_payload( bytes ) };
                std::memcpy( fresh, other.spill().data, std::size_t{ other.count_ } * other.element_size() );
                spill().data = fresh;
            }
        }
    }

    friend class array_ref <Layout, CowPolicy>;
    friend class array_cref<Layout, CowPolicy>;
    friend class run_ref   <Layout, CowPolicy>;
    friend class run_cref  <Layout, CowPolicy>;
    friend class bitset_ref <Layout, CowPolicy>;
    friend class bitset_cref<Layout, CowPolicy>;

private:
    std::uint32_t             count_;
    std::uint32_t             cardinality_;
    mutable low_type          min_;
    mutable low_type          max_;
    container_kind            kind_;
    storage_ownership         owner_;
    mutable std::uint8_t      flags_;
    std::uint8_t              reserved_;
    alignas( 8 ) body_union_t body_;
};

// ---- payload vector proxy ----------------------------------------------------
//
// A vector-like view over a handle's payload for element type E. Mutators keep
// the handle's `count` in sync; the algorithm-level header fields (cardinality,
// endpoints) are maintained by the typed refs / explicit sync at direct-write
// call sites.

template <typename Layout, typename E, typename CowPolicy = cow_value_semantics>
class payload_vector {
public:
    using value_type = E;

    explicit payload_vector( container_handle<Layout, CowPolicy> & handle ) noexcept : handle_{ &handle } {}

    [[nodiscard]] E       * data()       noexcept { return handle_->template payload_data<E>(); }
    [[nodiscard]] E const * data() const noexcept { return std::as_const( *handle_ ).template payload_data<E>(); }

    [[nodiscard]] std::uint32_t size    () const noexcept { return handle_->count(); }
    [[nodiscard]] bool          empty   () const noexcept { return size() == 0; }
    [[nodiscard]] std::uint32_t capacity() const noexcept { return handle_->template payload_capacity<E>(); }

    [[nodiscard]] E       * begin()       noexcept { return data(); }
    [[nodiscard]] E const * begin() const noexcept { return data(); }
    [[nodiscard]] E       * end  ()       noexcept { return data() + size(); }
    [[nodiscard]] E const * end  () const noexcept { return data() + size(); }

    [[nodiscard]] E       & operator[]( std::size_t const i )       noexcept { return data()[ i ]; }
    [[nodiscard]] E const & operator[]( std::size_t const i ) const noexcept { return data()[ i ]; }

    [[nodiscard]] E       & front()       noexcept { return data()[ 0 ]; }
    [[nodiscard]] E const & front() const noexcept { return data()[ 0 ]; }
    [[nodiscard]] E       & back ()       noexcept { return data()[ size() - 1 ]; }
    [[nodiscard]] E const & back () const noexcept { return data()[ size() - 1 ]; }

    void reserve( std::uint32_t const n ) { handle_->template ensure_payload_capacity<E>( n ); }

    void push_back( E const value ) {
        auto const n{ size() };
        handle_->template ensure_payload_capacity<E>( n + 1U );
        data()[ n ] = value;
        handle_->set_count( n + 1U );
    }

    // Grows with zero-fill (std::vector semantics for these POD payloads) or
    // shrinks by dropping the tail.
    void resize( std::uint32_t const n ) {
        auto const old_size{ size() };
        resize_uninitialized( n );
        if ( n > old_size ) {
            std::memset( data() + old_size, 0, std::size_t{ n - old_size } * sizeof( E ) );
        }
    }

    void resize_uninitialized( std::uint32_t const n ) {
        handle_->template ensure_payload_capacity<E>( n );
        handle_->set_count( n );
    }

    void assign( std::span<E const> const values ) {
        resize_uninitialized( static_cast<std::uint32_t>( values.size() ) );
        std::memcpy( data(), values.data(), values.size_bytes() );
    }

    void clear() noexcept { handle_->set_count( 0 ); }

private:
    container_handle<Layout, CowPolicy> * handle_;
};

template <typename Layout, typename E, typename CowPolicy = cow_value_semantics>
class payload_vector_const_view {
public:
    using value_type = E;

    // Re-derives the payload pointer + count from the handle on every
    // data()/size() call rather than caching them at construction. A cached
    // copy is unsound: a const view's own members can't be mutated, but the
    // *handle it wraps* can be — the two-container combine algorithms
    // (array_ops.hpp / run_ops.hpp / bitset_ops.hpp) build a mutable ref for
    // one operand and a const view for the other from what may be the SAME
    // handle (in-place self-union/self-combine), so growing the mutable side
    // can reallocate the payload out from under an already-cached pointer on
    // the const side. payload_data_raw() (container_handle.hpp) is now a
    // plain `body_.spilled`/`body_.inline_bytes` union-member read — an
    // ordinary, cheap, hoistable/CSE-able struct field access, not the
    // std::launder-guarded derivation this view used to work around — so
    // re-deriving per call costs nothing and closes the dangling-pointer
    // window entirely.
    explicit payload_vector_const_view( container_handle<Layout, CowPolicy> const & handle ) noexcept
        : handle_{ &handle } {}

    [[nodiscard]] E const * data () const noexcept { return handle_->template payload_data<E>(); }
    [[nodiscard]] std::uint32_t size() const noexcept { return handle_->count(); }
    [[nodiscard]] bool  empty() const noexcept { return size() == 0; }
    [[nodiscard]] E const * begin() const noexcept { return data(); }
    [[nodiscard]] E const * end  () const noexcept { return data() + size(); }
    [[nodiscard]] E const & operator[]( std::size_t const i ) const noexcept { return data()[ i ]; }
    [[nodiscard]] E const & front() const noexcept { return data()[ 0 ]; }
    [[nodiscard]] E const & back () const noexcept { return data()[ size() - 1 ]; }

private:
    container_handle<Layout, CowPolicy> const * handle_;
};

// Assignable / incrementable view of the handle's header cardinality, so ref
// proxies can expose `.cardinality` with the same syntax the former standalone
// container types had.
template <typename Layout, typename CowPolicy = cow_value_semantics>
class header_cardinality_proxy {
public:
    explicit header_cardinality_proxy( container_handle<Layout, CowPolicy> & handle ) noexcept : handle_{ &handle } {}

    [[nodiscard]] operator std::uint32_t() const noexcept { return handle_->cardinality(); }

    header_cardinality_proxy & operator= ( std::uint32_t const n ) noexcept { handle_->set_cardinality( n ); return *this; }
    header_cardinality_proxy & operator+=( std::uint32_t const n ) noexcept { handle_->adjust_cardinality( static_cast<std::int32_t>( n ) ); return *this; }
    header_cardinality_proxy & operator-=( std::uint32_t const n ) noexcept { handle_->adjust_cardinality( -static_cast<std::int32_t>( n ) ); return *this; }
    header_cardinality_proxy & operator++() noexcept { return *this += 1U; }
    header_cardinality_proxy & operator--() noexcept { return *this -= 1U; }

private:
    container_handle<Layout, CowPolicy> * handle_;
};

// ---- shared payload algorithms -----------------------------------------------

// SIMD block + branchless binary-search membership test over a sorted array.
// Algorithm by Daniel Lemire, "You can beat the binary search"
// (https://lemire.me/blog/2026/04/27/you-can-beat-the-binary-search/);
// reference code lemire/Code-used-on-Daniel-Lemire-s-blog/extra/simd/binsearch/simdbinsearch16.c
// (public domain). [lemire-ref] simdbinsearch16.c
template <typename E>
[[nodiscard]] [[gnu::hot]] [[gnu::always_inline]] inline bool sorted_array_contains(
    E const * const carr,
    std::uint32_t const size,
    E const value
) noexcept {
    const int32_t gap = 16;
    auto const cardinality{ static_cast<int32_t>( size ) };
    if ( cardinality < gap ) {
        for ( int32_t j = 0; j < cardinality; ++j ) {
            if ( carr[ j ] >= value ) {
                return carr[ j ] == value;
            }
        }
        return false;
    }

    auto const num_blocks{ cardinality / gap };
    int32_t base = 0;
    int32_t n = num_blocks;
    while ( n > 3 ) {
        auto const quarter{ n >> 2 };
        auto const k1{ carr[ ( base + quarter + 1 ) * gap - 1 ] };
        auto const k2{ carr[ ( base + 2 * quarter + 1 ) * gap - 1 ] };
        auto const k3{ carr[ ( base + 3 * quarter + 1 ) * gap - 1 ] };
        auto const c1{ k1 < value };
        auto const c2{ k2 < value };
        auto const c3{ k3 < value };
        base += ( c1 + c2 + c3 ) * quarter;
        n -= 3 * quarter;
    }
    while ( n > 1 ) {
        auto const half{ n >> 1 };
        base = ( carr[ ( base + half + 1 ) * gap - 1 ] < value ) ? base + half : base;
        n -= half;
    }

    auto const lo{ ( carr[ ( base + 1 ) * gap - 1 ] < value ) ? base + 1 : base };
    if ( lo < num_blocks ) {
        auto const * blk{ carr + static_cast<std::ptrdiff_t>( lo * gap ) };
        // The whole point of the block search is to end on a BRANCHLESS 16-element
        // probe: the scalar fallback below is an early-exit loop whose per-element
        // compare is data-dependent and essentially unpredictable (~8 mispredicts
        // per lookup), which costs more than the branchy binary search this
        // algorithm is meant to beat. Every SIMD ISA we build for therefore needs
        // its own arm here — leaving one on the scalar path silently makes that
        // platform slower than plain binary search, which is exactly what happened
        // on AArch64 (array-container contains ran 1.6-3.0x the CRoaring arm,
        // while x86 sat at parity and dense/run-container shapes were unaffected).
#if ( defined(_M_X64) || defined(__x86_64__) || defined(__i386__) )
        if constexpr ( sizeof( E ) == 2 ) {
            __m128i const needle{ _mm_set1_epi16( static_cast<short>( value ) ) };
            __m128i const v0{ _mm_loadu_si128( reinterpret_cast<__m128i const *>( blk ) ) };
            __m128i const v1{ _mm_loadu_si128( reinterpret_cast<__m128i const *>( blk + 8 ) ) };
            __m128i const hit{ _mm_or_si128( _mm_cmpeq_epi16( v0, needle ), _mm_cmpeq_epi16( v1, needle ) ) };
            return _mm_movemask_epi8( hit ) != 0;
        }
#elif ( defined(__aarch64__) || defined(_M_ARM64) )
        if constexpr ( sizeof( E ) == 2 ) {
            // Mirrors the SSE2 arm: two 8-lane compares, OR'd, then a horizontal
            // "any lane set" reduction. vmaxvq_u16 yields 0xFFFF iff some lane
            // matched (vceqq produces all-ones lanes), and is AArch64-only --
            // hence the __aarch64__/_M_ARM64 guard rather than __ARM_NEON.
            uint16x8_t const needle{ vdupq_n_u16( static_cast<std::uint16_t>( value ) ) };
            uint16x8_t const v0{ vld1q_u16( reinterpret_cast<std::uint16_t const *>( blk ) ) };
            uint16x8_t const v1{ vld1q_u16( reinterpret_cast<std::uint16_t const *>( blk + 8 ) ) };
            uint16x8_t const hit{ vorrq_u16( vceqq_u16( v0, needle ), vceqq_u16( v1, needle ) ) };
            return vmaxvq_u16( hit ) != 0;
        }
#endif
        for ( int32_t j = 0; j < gap; ++j ) {
            if ( blk[ j ] >= value ) {
                return blk[ j ] == value;
            }
        }
        return false;
    }

    for ( int32_t j = num_blocks * gap; j < cardinality; ++j ) {
        auto const v{ carr[ j ] };
        if ( v >= value ) {
            return v == value;
        }
    }
    return false;
}

// ---- array refs ---------------------------------------------------------------
//
// Arrays are sorted value lists: cardinality == count and the endpoints are
// front()/back(), so header sync after a mutation is O(1) (sync_header()).

template <typename Layout, typename CowPolicy>
class array_cref {
public:
    using low_type = typename Layout::low_type;

    explicit array_cref( container_handle<Layout, CowPolicy> const & handle ) noexcept : values{ handle } {}

    [[nodiscard]] [[gnu::hot]] [[gnu::always_inline]] bool contains( low_type const value ) const noexcept {
        return sorted_array_contains( values.data(), values.size(), value );
    }

    [[nodiscard]] std::size_t size() const noexcept { return values.size(); }

    [[nodiscard]] low_type first() const noexcept {
        assert( !values.empty() );
        return values.front();
    }

    [[nodiscard]] low_type last() const noexcept {
        assert( !values.empty() );
        return values.back();
    }

    // The value after `value`, or Layout::no_next. `position` is the cursor of a walk: where
    // `value` sits in the container (0 for first()), left at the position of the value returned.
    // A walk keeps its cursor, so a step costs no search; the container must not change between
    // the steps of a walk.
    [[nodiscard]] typename Layout::next_type next_after( [[maybe_unused]] low_type const value, std::uint32_t & position ) const noexcept {
        assert( position < values.size() && values[ position ] == value );
        auto const next{ position + 1U };
        if ( next == values.size() ) {
            return Layout::no_next;
        }
        position = next;
        return values[ next ];
    }

    // f( whole value ) for every value, in order; `base` is the first value of the chunk `chunk`. How the whole value is
    // formed depends on the target, measured with a callback that adds the values together. AArch64 widens a 16-bit
    // value one step at a time, so base and value are added in the key type, as CRoaring's array iteration does, and
    // only the sum is widened. On x86-64 the 64-bit sum of the two widened parts takes fewer instructions, which is
    // what the compiler makes of the chunk and the value composed in the loop.
    template <typename F>
    void for_each( [[ maybe_unused ]] typename Layout::chunk_type const chunk, [[ maybe_unused ]] typename Layout::key_type const base, F && f ) const {
#if defined( __aarch64__ ) || defined( _M_ARM64 )
        for ( auto const value : values ) {
            f( static_cast<typename Layout::key_type>( base + value ) );
        }
#else
        for ( auto const value : values ) {
            f( Layout::compose( chunk, value ) );
        }
#endif
    }

    payload_vector_const_view<Layout, low_type, CowPolicy> values;
};

// Where a backward in-place merge stands: data[ 0, held ) not yet moved, data[ out, end ) merged.
struct backward_merge_cursor {
    std::ptrdiff_t held;
    std::ptrdiff_t out;
};

// The first index in [ 0, hi ) from which every value of the sorted `keys` is above `value`, found by galloping down
// from `hi`.
template <typename T>
[[ nodiscard ]] inline std::ptrdiff_t first_above_galloping_down( T const * const keys, std::ptrdiff_t const hi, T const value ) noexcept {
    if ( hi == 0 || !( value < keys[ hi - 1 ] ) ) {
        return hi;
    }
    auto known_above{ hi - 1 };
    auto step{ std::ptrdiff_t{ 1 } };
    auto probe{ known_above - step };
    while ( probe >= 0 && value < keys[ probe ] ) {
        known_above = probe;
        step *= 2;
        probe = known_above - step;
    }
    // keys[known_above] is above the value; keys[probe] is not, or the probe fell before the first key.
    auto const not_above{ std::max( probe, std::ptrdiff_t{ -1 } ) };
    return static_cast<std::ptrdiff_t>( first_not_below_in_window(
        static_cast<std::size_t>( not_above ), static_cast<std::size_t>( known_above - not_above ),
        [ = ]( std::size_t const at ) noexcept { return !( value < keys[ at ] ); }
    ) );
}

// The skewed forms of union_sorted_inplace, out of line so that its merge form stays small enough to be inlined into
// the loops that union one chunk's few values after another. Few incoming values: the held values above each one
// move up as one block.
template <typename T>
[[ gnu::noinline ]] inline backward_merge_cursor place_few_incoming( T * const data, backward_merge_cursor at, T const * const incoming, std::ptrdiff_t next ) noexcept {
    for ( ; next != 0; --next ) {
        auto const value{ incoming[ next - 1 ] };
        auto const above{ first_above_galloping_down( data, at.held, value ) };
        at.out -= at.held - above;
        std::memmove( data + at.out, data + above, static_cast<std::size_t>( at.held - above ) * sizeof( T ) );
        at.held = above;
        if ( at.held != 0 && data[ at.held - 1 ] == value ) {
            --at.held;
        }
        data[ --at.out ] = value;
    }
    return at;
}

// Few held values: the incoming values above each one are copied in as one block. The room between the merged part
// and the unmoved held values is at least the count of incoming values still to place, so a block never reaches them.
template <typename T>
[[ gnu::noinline ]] inline backward_merge_cursor place_few_held( T * const data, backward_merge_cursor at, T const * const incoming, std::ptrdiff_t next ) noexcept {
    for ( ; at.held != 0; --at.held ) {
        auto const value{ data[ at.held - 1 ] };
        auto const above{ first_above_galloping_down( incoming, next, value ) };
        at.out -= next - above;
        std::memcpy( data + at.out, incoming + above, static_cast<std::size_t>( next - above ) * sizeof( T ) );
        next = above;
        if ( next != 0 && incoming[ next - 1 ] == value ) {
            --next;
        }
        data[ --at.out ] = value;
    }
    at.out -= next;
    std::memcpy( data + at.out, incoming, static_cast<std::size_t>( next ) * sizeof( T ) );
    return at;
}

// In-place union of the `held_count` sorted values at data[ 0, held_count ) with the `n` sorted `incoming` ones, into
// the room the caller has made at data[ 0, held_count + n ): one backward pass, in which a value both sides hold is
// placed once and the room such values leave unused is closed by one move at the end. Returns how many incoming
// values were new. When either side is few against the other (kSkewedMergeRatio, as in the array merges), its values
// are placed by galloping through the other side, whose values between two of them move as one block.
// [croaring-ref] deps/croaring/src/containers/mixed_union.c:array_array_container_inplace_union
template <typename T>
[[ gnu::hot ]] inline std::size_t union_sorted_inplace( T * const data, std::size_t const held_count, T const * const incoming, std::size_t const n ) noexcept {
    backward_merge_cursor at{ static_cast<std::ptrdiff_t>( held_count ), static_cast<std::ptrdiff_t>( held_count + n ) };
    auto next{ static_cast<std::ptrdiff_t>( n ) };
    if ( shorter_by( kSkewedMergeRatio, n, held_count ) ) {
        at = place_few_incoming( data, at, incoming, next );
    } else if ( shorter_by( kSkewedMergeRatio, held_count, n ) ) {
        at = place_few_held( data, at, incoming, next );
    } else {
        while ( at.held != 0 && next != 0 ) {
            auto const value{ incoming[ next - 1 ] };
            if ( data[ at.held - 1 ] > value ) {
                data[ --at.out ] = data[ --at.held ];
            } else if ( value > data[ at.held - 1 ] ) {
                data[ --at.out ] = value;
                --next;
            } else {
                data[ --at.out ] = data[ --at.held ];
                --next;
            }
        }
        while ( next != 0 ) {
            data[ --at.out ] = incoming[ --next ];
        }
    }
    auto const added{ n - static_cast<std::size_t>( at.out - at.held ) };
    if ( at.out != at.held ) {
        std::memmove( data + at.held, data + at.out, static_cast<std::size_t>( static_cast<std::ptrdiff_t>( held_count + n ) - at.out ) * sizeof( T ) );
    }
    return added;
}

template <typename Layout, typename CowPolicy>
class array_ref {
public:
    using low_type = typename Layout::low_type;

    explicit array_ref( container_handle<Layout, CowPolicy> & handle ) noexcept : values{ handle }, handle_{ &handle } {}

    [[nodiscard]] operator array_cref<Layout, CowPolicy>() const noexcept { return array_cref<Layout, CowPolicy>{ *handle_ }; }

    [[nodiscard]] [[gnu::hot]] [[gnu::always_inline]] bool contains( low_type const value ) const noexcept {
        return sorted_array_contains( values.data(), values.size(), value );
    }

    // The in-order append alone, inline, as the reference's array_container_try_add
    // takes it: a value above the current maximum into a payload with room. Only
    // the count and the upper endpoint move (the reference stores the count alone).
    // Anything else — an empty or full payload, an out-of-order value — is add().
    [[nodiscard]] [[gnu::always_inline]] bool try_append( low_type const value ) noexcept {
        auto const cardinality{ values.size() };
        if ( cardinality != 0 && values.back() < value && cardinality < values.capacity() ) [[likely]] {
            values.data()[ cardinality ] = value;
            handle_->set_count      ( cardinality + 1U );
            handle_->set_cardinality( cardinality + 1U );
            handle_->set_max_value  ( value );
            return true;
        }
        return false;
    }

    [[nodiscard]] [[gnu::always_inline]] bool add( low_type const value ) {
        if ( try_append( value ) ) [[likely]] { return true; }
        return add_out_of_order( value );
    }

    // Everything but the in-order append into a payload with room: the first value, a payload that must grow, an
    // out-of-order value. Out of line, as the reference's array_container_add is.
    [[nodiscard]] [[gnu::noinline]] bool add_out_of_order( low_type const value ) {
        auto const cardinality{ values.size() };
        if ( cardinality == 0 || values.back() < value ) {
            // Append into a payload that must first grow (or is empty).
            values.push_back( value );
            handle_->set_cardinality( cardinality + 1U );
            if ( cardinality == 0 ) {
                handle_->set_endpoints( value, value );
            } else {
                handle_->set_max_value( value );
            }
            return true;
        }

        auto const * const begin{ values.data() };
        auto const loc{ std::lower_bound( begin, begin + static_cast<std::ptrdiff_t>( cardinality ), value ) };
        if ( loc != begin + static_cast<std::ptrdiff_t>( cardinality ) && *loc == value ) {
            return false;
        }
        auto const insert_idx{ static_cast<std::size_t>( loc - begin ) };
        values.resize_uninitialized( cardinality + 1 );
        auto * const data{ values.data() };
        std::memmove(
            data + insert_idx + 1,
            data + insert_idx,
            ( cardinality - insert_idx ) * sizeof( low_type )
        );
        data[ insert_idx ] = value;
        sync_header();
        return true;
    }

    [[nodiscard]] bool remove( low_type const value ) {
        auto const cardinality{ values.size() };
        if ( cardinality == 0 || values.back() < value ) {
            return false;
        }
        auto * const begin{ values.data() };
        auto * const end{ begin + static_cast<std::ptrdiff_t>( cardinality ) };
        auto * const loc{ std::lower_bound( begin, end, value ) };
        if ( loc == end || *loc != value ) {
            return false;
        }
        auto const remove_idx{ static_cast<std::size_t>( loc - begin ) };
        std::memmove(
            begin + remove_idx,
            begin + remove_idx + 1,
            ( cardinality - remove_idx - 1 ) * sizeof( low_type )
        );
        values.resize_uninitialized( cardinality - 1 );
        sync_header();
        return true;
    }

    // Adds every value of the sorted, duplicate-free `sorted_values` that is not
    // already present, resolving the payload ONCE for the whole group instead of
    // once per value. Returns the number of values actually added.
    //
    // The append-only case - every incoming value above the container's maximum,
    // which is what inserting a batch of ascending table rows looks like - is a
    // single resize and memcpy. Otherwise the group is merged in place, backward
    // from the end (union_sorted_inplace).
    // [croaring-ref] deps/croaring/src/containers/array.c:array_container_append
    std::size_t add_sorted( std::span<low_type const> const sorted_values ) {
        if ( sorted_values.empty() ) {
            return 0;
        }
        auto const cardinality{ values.size() };
        if ( cardinality == 0 || values.back() < sorted_values.front() ) {
            values.resize_uninitialized( static_cast<std::uint32_t>( cardinality + sorted_values.size() ) );
            std::memcpy(
                values.data() + cardinality,
                sorted_values.data(),
                sorted_values.size() * sizeof( low_type )
            );
            sync_header();
            return sorted_values.size();
        }

        auto const incoming{ sorted_values.size() };
        values.resize_uninitialized( static_cast<std::uint32_t>( cardinality + incoming ) );
        auto const added{ union_sorted_inplace( values.data(), cardinality, sorted_values.data(), incoming ) };
        if ( added != incoming ) {
            values.resize_uninitialized( static_cast<std::uint32_t>( cardinality + added ) );
        }
        sync_header();
        return added;
    }

    // Removes every value of the sorted, duplicate-free `sorted_values` that is
    // present, in one merge walk that compacts the survivors in place: O(card +
    // removals) instead of a lower_bound + memmove per value. Returns the number
    // of values actually removed.
    std::size_t remove_sorted( std::span<low_type const> const sorted_values ) {
        auto const cardinality{ values.size() };
        if ( cardinality == 0 || sorted_values.empty() || values.back() < sorted_values.front() ) {
            return 0;
        }
        auto       * const begin{ values.data() };
        auto       * const end  { begin + static_cast<std::ptrdiff_t>( cardinality ) };
        auto       * src{ std::lower_bound( begin, end, sorted_values.front() ) };  // prefix below the first removal is untouched
        auto       * dst{ src };
        auto const * rm    { sorted_values.data() };
        auto const * rm_end{ rm + sorted_values.size() };
        if ( sorted_values.size() * kSkewedIntersectRatioThreshold < cardinality ) {
            // Few removals against many values (as in add_sorted): the values below each removal move down as one
            // block, found by galloping up from the last one kept.
            for ( ; rm != rm_end && src != end; ++rm ) {
                auto const value{ *rm };
                auto * at{ src };
                if ( *at < value ) {
                    auto known_below{ at };
                    auto step{ std::ptrdiff_t{ 1 } };
                    while ( end - known_below > step && known_below[ step ] < value ) {
                        known_below += step;
                        step        *= 2;
                    }
                    at = begin + first_not_below_in_window(
                        static_cast<std::size_t>( known_below - begin ), static_cast<std::size_t>( std::min( step, static_cast<std::ptrdiff_t>( end - known_below ) ) ),
                        [ = ]( std::size_t const index ) noexcept { return begin[ index ] < value; }
                    );
                }
                if ( dst != src ) {
                    std::memmove( dst, src, static_cast<std::size_t>( at - src ) * sizeof( low_type ) );
                }
                dst += at - src;
                src  = at;
                if ( src != end && *src == value ) {
                    ++src;
                }
            }
        } else {
            // Line-aligned: under one cache line long, but on Zen it runs slower when it straddles a 64-byte boundary.
            FRSR_ROARING_LOOP_ALIGN while ( src != end && rm != rm_end ) {
                if      ( *src < *rm ) { *dst++ = *src++; }
                else if ( *src == *rm ) { ++src; ++rm; }
                else                   { ++rm; }  // removal value not present
            }
        }
        auto const removed{ static_cast<std::size_t>( src - dst ) };
        if ( removed != 0 ) {
            std::memmove( dst, src, static_cast<std::size_t>( end - src ) * sizeof( low_type ) );
            values.resize_uninitialized( static_cast<std::uint32_t>( cardinality - removed ) );
            sync_header();
        }
        return removed;
    }

    [[nodiscard]] std::size_t size() const noexcept { return values.size(); }

    [[nodiscard]] low_type first() const noexcept {
        assert( !values.empty() );
        return values.front();
    }

    [[nodiscard]] typename Layout::next_type next_after( low_type const value, std::uint32_t & position ) const noexcept {
        return array_cref<Layout, CowPolicy>{ *handle_ }.next_after( value, position );
    }

    template <typename F>
    void for_each( typename Layout::chunk_type const chunk, typename Layout::key_type const base, F && f ) const {
        array_cref<Layout, CowPolicy>{ *handle_ }.for_each( chunk, base, std::forward<F>( f ) );
    }

    // Restores the header invariants (cardinality == count, endpoints ==
    // front/back) after any direct mutation of `values`. Every raw-payload
    // write site (resize_uninitialized + fill, assign, …) must end with this.
    // Three stores, inlined into every array mutation that ends with it, whatever that mutation's own size.
    [[ gnu::always_inline ]] void sync_header() noexcept {
        auto const n{ values.size() };
        handle_->set_cardinality( n );
        if ( n != 0 ) {
            handle_->set_endpoints( values.front(), values.back() );
        }
    }

    // sync_header() for a caller that knows the first and the last value without reading them back: a load of a
    // value a vector store has just written waits for that store.
    [[ gnu::always_inline ]] void sync_header( low_type const first, low_type const last ) noexcept {
        assert( !values.empty() && values.front() == first && values.back() == last );
        handle_->set_cardinality( values.size() );
        handle_->set_endpoints( first, last );
    }

    payload_vector<Layout, low_type, CowPolicy> values;

private:
    container_handle<Layout, CowPolicy> * handle_;
};

// ---- run refs -------------------------------------------------------------------
//
// Runs are sorted, coalesced, non-adjacent closed intervals; count == #runs,
// cardinality == Σ run lengths, endpoints == front().begin / back().end.

template <typename Layout, typename CowPolicy>
class run_cref {
public:
    using low_type = typename Layout::low_type;
    using run_type = ::frsr::roaring::run<low_type>;

    explicit run_cref( container_handle<Layout, CowPolicy> const & handle ) noexcept : runs{ handle }, handle_{ &handle } {}

    [[nodiscard]] [[gnu::hot]] [[gnu::always_inline]] bool contains( low_type const value ) const noexcept {
        // interleaved_binary_search returns the run index when value exactly equals a run's
        // begin, else -(insertion_point + 1). A run covers the closed interval [begin, end],
        // so on an inexact match we must still test the run immediately before the insertion
        // point (the last run with begin < value) against its end.
        // [croaring-ref] deps/croaring/src/containers/run.c:run_container_contains
        auto index{ ::frsr::roaring::interleaved_binary_search( runs.data(), static_cast<int32_t>( runs.size() ), value ) };
        if ( index >= 0 ) {
            return true;
        }
        index = -index - 2;
        if ( index < 0 ) {
            return false;
        }
        return value <= runs[ static_cast<std::uint32_t>( index ) ].end;
    }

    [[nodiscard]] std::size_t size() const noexcept { return handle_->cardinality(); }

    [[nodiscard]] low_type first() const noexcept {
        assert( !runs.empty() );
        return runs.front().begin;
    }

    [[nodiscard]] low_type last() const noexcept {
        assert( !runs.empty() );
        return runs.back().end;
    }

    // The value after `value`, or Layout::no_next. `position` is the cursor of a walk: where
    // `value` sits in the container (0 for first()), left at the position of the value returned.
    // A walk keeps its cursor, so a step costs no search; the container must not change between
    // the steps of a walk.
    [[nodiscard]] typename Layout::next_type next_after( low_type const value, std::uint32_t & position ) const noexcept {
        assert( position < runs.size() && runs[ position ].begin <= value && value <= runs[ position ].end );
        if ( value < runs[ position ].end ) {
            return static_cast<low_type>( value + 1U );
        }
        auto const next{ position + 1U };
        if ( next == runs.size() ) {
            return Layout::no_next;
        }
        position = next;
        return runs[ next ].begin;
    }

    // f( base + value ) for every value, in order. Each run is walked as a count of steps from its first value in the key
    // type (the loop of CRoaring's run container), so the 16-bit position never wraps inside the loop and the loop has
    // a trip count the compiler can vectorize.
    template <typename F>
    void for_each( typename Layout::chunk_type, typename Layout::key_type const base, F && f ) const {
        using key_type = typename Layout::key_type;
        for ( auto const & current : runs ) {
            auto const first { static_cast<key_type>( base + current.begin ) };
            auto const length{ static_cast<key_type>( current.end - current.begin ) };
            for ( key_type step{}; ; ++step ) {
                f( static_cast<key_type>( first + step ) );
                if ( step == length ) {
                    break;
                }
            }
        }
    }

    payload_vector_const_view<Layout, run_type, CowPolicy> runs;

private:
    container_handle<Layout, CowPolicy> const * handle_;
};

template <typename Layout, typename CowPolicy>
class run_ref {
public:
    using low_type = typename Layout::low_type;
    using run_type = ::frsr::roaring::run<low_type>;
    using cref     = run_cref<Layout, CowPolicy>;

    explicit run_ref( container_handle<Layout, CowPolicy> & handle ) noexcept
        : runs{ handle }, cardinality{ handle }, handle_{ &handle } {}

    [[nodiscard]] operator cref() const noexcept { return cref{ *handle_ }; }

    [[nodiscard]] bool contains( low_type const value ) const noexcept {
        return cref{ *handle_ }.contains( value );
    }

    [[nodiscard]] bool add( low_type const value ) {
        auto const previous_size{ handle_->cardinality() };
        add_closed_range( value, value );
        return handle_->cardinality() != previous_size;
    }

    // std::partition_point for a position expected near the front: probes at doubling distances from `first`
    // and bisects only the span the last probe bracketed, so the cost follows the distance moved rather than
    // the length of the range (a forward walk over a monotone sequence of queries then costs O(1) per step
    // when the steps are short and O(log n) when they are long).
    template <typename It, typename Pred>
    [[nodiscard]] static It gallop_partition_point( It first, It const last, Pred const pred ) noexcept {
        auto step{ std::ptrdiff_t{ 1 } };
        while ( first != last && pred( *first ) ) {
            ++first;
            auto const remaining{ last - first };
            if ( remaining <= step ) {
                return std::partition_point( first, last, pred );
            }
            if ( !pred( first[ step - 1 ] ) ) {
                return std::partition_point( first, first + step - 1, pred );
            }
            first += step;
            step  *= 2;
        }
        return first;
    }

    // The group form of add(): one forward merge of the sorted, duplicate-free batch into the run list.
    // Runs before the batch's first value stay where they are; the rest of the list is moved up by the
    // number of runs the batch can open, and the merge then writes from the front of that gap while it
    // reads behind the write position, so the payload grows at most once per batch (and not at all when
    // its capacity already holds the result). Adjacent and overlapping runs coalesce as they are written.
    // The caller owns any kind change the result calls for. The payload need not be private (see
    // as_run_for_merge): one shared with a copy, or borrowed, is only read, its result is written into a
    // block of its own, and it stays as it was when nothing is added. Returns how many values were new.
    // Precondition: sorted_values is strictly ascending (sorted and duplicate-free).
    std::size_t add_sorted( std::span<low_type const> const sorted_values ) {
        assert( std::ranges::adjacent_find( sorted_values, std::greater_equal<>{} ) == sorted_values.end() );
        if ( sorted_values.empty() ) {
            return 0;
        }

        auto const batch_front{ sorted_values.front() };
        auto const batch_back { sorted_values.back () };
        auto const run_count  { runs.size() };

        // The first run that is not strictly separated from the batch's first value.
        auto const first_touched{ static_cast<std::uint32_t>( std::partition_point(
            runs.begin(), runs.end(),
            [ batch_front ]( run_type const & current ) noexcept {
                return static_cast<std::size_t>( current.end ) + 1U < static_cast<std::size_t>( batch_front );
            }
        ) - runs.begin() ) };

        // Values between two members of one run are in that run.
        if ( first_touched != run_count && runs[ first_touched ].begin <= batch_front && batch_back <= runs[ first_touched ].end ) {
            return 0;
        }

        // How many runs the batch opens, at most one per maximal consecutive group that does not lie wholly inside
        // an existing run (one forward pass over the groups, each located in the run list by binary search from the
        // previous). The count only decides how the result is stored, so it stops as soon as that is settled: once
        // the runs opened outnumber the spare capacity the payload grows, and when the groups alone cannot take the
        // result past the doubled capacity, the grown size does not depend on the exact count either.
        auto groups{ std::uint32_t{ 1 } };
        for ( auto index{ std::size_t{ 1 } }; index < sorted_values.size(); ++index ) {
            groups += static_cast<std::uint32_t>( std::size_t{ sorted_values[ index ] } != std::size_t{ sorted_values[ index - 1 ] } + 1U );
        }
        auto const capacity  { runs.capacity() };
        auto const stop_after{ std::uint64_t{ run_count } + groups <= std::uint64_t{ capacity } * 2U ? capacity - run_count : std::numeric_limits<std::uint32_t>::max() };
        auto opened{ std::uint32_t{ 0 } };
        {
            auto cursor{ std::size_t{ first_touched } };
            for ( auto batch{ sorted_values.begin() }; batch != sorted_values.end() && opened <= stop_after; ) {
                auto const group_begin{ std::size_t{ *batch } };
                auto group_end{ group_begin };
                for ( ++batch; batch != sorted_values.end() && std::size_t{ *batch } == group_end + 1U; ++batch ) {
                    group_end = *batch;
                }
                cursor = static_cast<std::size_t>( gallop_partition_point(
                    runs.begin() + static_cast<std::ptrdiff_t>( cursor ), runs.end(),
                    [ group_begin ]( run_type const & current ) noexcept { return std::size_t{ current.end } < group_begin; }
                ) - runs.begin() );
                opened += static_cast<std::uint32_t>( !( cursor != run_count && std::size_t{ runs[ cursor ].begin } <= group_begin && group_end <= std::size_t{ runs[ cursor ].end } ) );
            }
        }
        if ( opened == 0 ) {
            return 0;
        }

        // The merge reads the original runs from `source` and writes the result to `data`. Within the payload
        // the suffix is first moved up by the number of runs the batch opens. When that does not fit, the
        // result is written straight into the larger block the payload moves to, so the runs are copied once
        // (a reserve would copy them all across, and the merge would then move the suffix again).
        auto const suffix_count{ run_count - first_touched };
        auto grown{ typename container_handle<Layout, CowPolicy>::template grown_payload<run_type>{} };
        run_type * data;
        run_type const * source;
        auto const fits    { run_count + opened <= capacity };
        auto const in_place{ fits && handle_->payload_is_unshared() };
        if ( in_place ) {
            data = runs.data();
            std::memmove( data + first_touched + opened, data + first_touched, std::size_t{ suffix_count } * sizeof( run_type ) );
            source = data + opened;
        } else {
            grown  = fits
                ? handle_->template allocate_replacement_payload<run_type>( capacity )
                : handle_->template allocate_grown_payload<run_type>( run_count + ( opened > stop_after ? groups : opened ) );
            data   = grown.data;
            source = runs.data();
            std::memcpy( data, source, std::size_t{ first_touched } * sizeof( run_type ) );
        }

        auto read { std::size_t{ first_touched } };
        auto const read_end{ std::size_t{ run_count } };
        auto write{ std::size_t{ first_touched } };
        auto added{ std::size_t{ 0 } };

        auto const overlap{ []( std::size_t const begin, std::size_t const end, run_type const & current ) noexcept {
            auto const low { std::max( begin, std::size_t{ current.begin } ) };
            auto const high{ std::min( end  , std::size_t{ current.end   } ) };
            return high >= low ? high - low + 1U : std::size_t{ 0 };
        } };

        // One maximal consecutive group of the batch at a time: the runs strictly before it move as one block,
        // and the group joins every run it touches (the previous output run included, which an earlier group
        // may have stretched over it).
        auto batch{ sorted_values.begin() };
        auto const batch_end{ sorted_values.end() };
        while ( batch != batch_end ) {
            auto const group_begin{ std::size_t{ *batch } };
            auto group_end{ group_begin };
            for ( ++batch; batch != batch_end && std::size_t{ *batch } == group_end + 1U; ++batch ) {
                group_end = *batch;
            }

            auto const block_end{ static_cast<std::size_t>( gallop_partition_point(
                source + read, source + read_end,
                [ group_begin ]( run_type const & current ) noexcept { return std::size_t{ current.end } + 1U < group_begin; }
            ) - source ) };
            std::memmove( data + write, source + read, ( block_end - read ) * sizeof( run_type ) );
            write += block_end - read;
            read   = block_end;

            auto merged_begin{ group_begin };
            auto merged_end  { group_end   };
            auto already_present{ std::size_t{ 0 } };
            auto const absorb{ [ & ]( run_type const & current ) noexcept {
                already_present += overlap( group_begin, group_end, current );
                merged_begin = std::min( merged_begin, std::size_t{ current.begin } );
                merged_end   = std::max( merged_end  , std::size_t{ current.end   } );
            } };
            if ( write != 0 && std::size_t{ data[ write - 1 ].end } + 1U >= group_begin ) {
                absorb( data[ --write ] );
            }
            while ( read != read_end && std::size_t{ source[ read ].begin } <= merged_end + 1U ) {
                absorb( source[ read++ ] );
            }
            added += group_end - group_begin + 1U - already_present;
            data[ write++ ] = run_type{ static_cast<low_type>( merged_begin ), static_cast<low_type>( merged_end ) };
        }

        // The runs after the last group are untouched.
        std::memmove( data + write, source + read, ( read_end - read ) * sizeof( run_type ) );
        write += read_end - read;

        if ( !in_place ) {
            handle_->template adopt_grown_payload<run_type>( grown );
        }

        runs.resize_uninitialized( static_cast<std::uint32_t>( write ) );
        handle_->adjust_cardinality( static_cast<std::int32_t>( added ) );
        handle_->set_endpoints( data[ 0 ].begin, data[ write - 1 ].end );
        return added;
    }

    [[nodiscard]] bool remove( low_type const value ) {
        auto const previous_size{ handle_->cardinality() };
        remove_closed_range( value, value );
        return handle_->cardinality() != previous_size;
    }

    void add_closed_range( low_type const begin, low_type const end ) {
        if ( begin > end ) {
            return;
        }

        ::frsr::roaring::detail::heap_vector<run_type> merged;
        merged.reserve( static_cast<std::uint32_t>( runs.size() + 1U ) );

        auto new_begin{ begin };
        auto new_end{ end };
        auto inserted{ false };
        auto const separated_before{ []( run_type const & current, low_type const next_begin ) noexcept {
            return static_cast<std::size_t>( current.end ) + 1U < static_cast<std::size_t>( next_begin );
        } };
        auto const separated_after{ []( low_type const previous_end, run_type const & current ) noexcept {
            return static_cast<std::size_t>( previous_end ) + 1U < static_cast<std::size_t>( current.begin );
        } };

        for ( auto const & current : runs ) {
            if ( separated_before( current, begin ) ) {
                merged.push_back( current );
                continue;
            }
            if ( separated_after( end, current ) ) {
                if ( !inserted ) {
                    merged.push_back( run_type{ new_begin, new_end } );
                    inserted = true;
                }
                merged.push_back( current );
                continue;
            }
            new_begin = std::min( new_begin, current.begin );
            new_end = std::max( new_end, current.end );
        }

        if ( !inserted ) {
            merged.push_back( run_type{ new_begin, new_end } );
        }

        runs.assign( { merged.data(), merged.size() } );
        sync_header();
    }

    void remove_closed_range( low_type const begin, low_type const end ) {
        if ( begin > end || runs.empty() ) {
            return;
        }

        ::frsr::roaring::detail::heap_vector<run_type> updated;
        updated.reserve( static_cast<std::uint32_t>( runs.size() + 1U ) );
        for ( auto const & current : runs ) {
            if ( current.end < begin || end < current.begin ) {
                updated.push_back( current );
                continue;
            }

            if ( current.begin < begin ) {
                updated.push_back( run_type{ current.begin, static_cast<low_type>( begin - 1U ) } );
            }
            if ( end < current.end && end != std::numeric_limits<low_type>::max() ) {
                updated.push_back( run_type{ static_cast<low_type>( end + 1U ), current.end } );
            }
        }

        runs.assign( { updated.data(), updated.size() } );
        sync_header();
    }

    [[nodiscard]] std::size_t size() const noexcept { return handle_->cardinality(); }

    [[nodiscard]] low_type first() const noexcept { return cref{ *handle_ }.first(); }

    [[nodiscard]] typename Layout::next_type next_after( low_type const value, std::uint32_t & position ) const noexcept {
        return cref{ *handle_ }.next_after( value, position );
    }

    template <typename F>
    void for_each( typename Layout::chunk_type const chunk, typename Layout::key_type const base, F && f ) const { cref{ *handle_ }.for_each( chunk, base, std::forward<F>( f ) ); }

    void from_sorted_values( std::span<low_type const> const sorted_values ) {
        runs.clear();
        if ( sorted_values.empty() ) {
            sync_header();
            return;
        }

        auto current_begin{ sorted_values.front() };
        auto current_end{ current_begin };
        for ( auto index{ std::size_t{ 1 } }; index < sorted_values.size(); ++index ) {
            auto const value{ sorted_values[ index ] };
            if ( value == current_end || ( current_end != std::numeric_limits<low_type>::max() && value == static_cast<low_type>( current_end + 1U ) ) ) {
                current_end = value;
                continue;
            }
            runs.push_back( run_type{ current_begin, current_end } );
            current_begin = value;
            current_end = value;
        }
        runs.push_back( run_type{ current_begin, current_end } );
        sync_header();
    }

    // Restores the header invariants (cardinality == Σ run lengths, endpoints
    // == front().begin / back().end) after any direct mutation of `runs`.
    void sync_header() noexcept {
        auto total{ std::uint32_t{ 0 } };
        for ( auto const & current : runs ) {
            total += static_cast<std::uint32_t>(
                static_cast<std::size_t>( current.end ) - static_cast<std::size_t>( current.begin ) + 1U
            );
        }
        handle_->set_cardinality( total );
        if ( !runs.empty() ) {
            handle_->set_endpoints( runs.front().begin, runs.back().end );
        }
    }

    payload_vector<Layout, run_type, CowPolicy> runs;
    header_cardinality_proxy<Layout, CowPolicy> cardinality;

private:
    container_handle<Layout, CowPolicy> * handle_;
};

// ---- bitset refs ------------------------------------------------------------------
//
// The word block is always spilled (8 KB for the u16 layout); count ==
// word_count. Single add/remove maintain cardinality and endpoints in O(1)
// amortized; bulk kernels write words directly and then restore the header
// via set_cardinality + sync_endpoints.

template <typename Layout, typename CowPolicy = cow_value_semantics>
class bitset_words_view {
public:
    using word_array = std::array<std::uint64_t, Layout::word_count>;

    explicit bitset_words_view( container_handle<Layout, CowPolicy> & handle ) noexcept
        : words_{ handle.template payload_data<std::uint64_t>() } {}

    [[nodiscard]] std::uint64_t & operator[]( std::size_t const i ) noexcept { return words_[ i ]; }
    [[nodiscard]] std::uint64_t const & operator[]( std::size_t const i ) const noexcept { return words_[ i ]; }

    [[nodiscard]] static constexpr std::size_t size() noexcept { return Layout::word_count; }

    [[nodiscard]] std::uint64_t       * begin()       noexcept { return words_; }
    [[nodiscard]] std::uint64_t const * begin() const noexcept { return words_; }
    [[nodiscard]] std::uint64_t       * end  ()       noexcept { return words_ + size(); }
    [[nodiscard]] std::uint64_t const * end  () const noexcept { return words_ + size(); }

    // The payload block is exactly word_count u64s, so viewing it as the
    // std::array the word-level kernels take is layout-safe.
    [[nodiscard]] word_array       & as_array()       noexcept { return *reinterpret_cast<word_array       *>( words_ ); }
    [[nodiscard]] word_array const & as_array() const noexcept { return *reinterpret_cast<word_array const *>( words_ ); }

private:
    std::uint64_t * words_;
};

template <typename Layout, typename CowPolicy = cow_value_semantics>
class bitset_words_cview {
public:
    using word_array = std::array<std::uint64_t, Layout::word_count>;

    explicit bitset_words_cview( container_handle<Layout, CowPolicy> const & handle ) noexcept
        : words_{ handle.template payload_data<std::uint64_t>() } {}

    [[nodiscard]] std::uint64_t const & operator[]( std::size_t const i ) const noexcept { return words_[ i ]; }

    [[nodiscard]] static constexpr std::size_t size() noexcept { return Layout::word_count; }

    [[nodiscard]] std::uint64_t const * begin() const noexcept { return words_; }
    [[nodiscard]] std::uint64_t const * end  () const noexcept { return words_ + size(); }

    [[nodiscard]] word_array const & as_array() const noexcept { return *reinterpret_cast<word_array const *>( words_ ); }

private:
    std::uint64_t const * words_;
};

template <typename Layout, typename CowPolicy>
class bitset_cref {
public:
    using low_type = typename Layout::low_type;

    explicit bitset_cref( container_handle<Layout, CowPolicy> const & handle ) noexcept : words{ handle }, handle_{ &handle } {}

    // Matches array_cref::contains / run_cref::contains: this is the hot per-element
    // membership test inside filter_array_bitset's array∩bitset / array-andnot-bitset
    // loop, and must be force-inlined there for the same reason those are — without it,
    // the call crosses a real function boundary (bitset_words_cview::operator[] +
    // container_handle::payload_data indirection re-derived per call) instead of
    // collapsing to a single word load + mask.
    [[nodiscard]] [[gnu::hot]] [[gnu::always_inline]] bool contains( low_type const value ) const noexcept {
        auto const word_index{ static_cast<std::size_t>( value ) >> 6U };
        auto const bit_index{ static_cast<unsigned>( value ) & 63U };
        return ( words[ word_index ] & ( std::uint64_t{ 1 } << bit_index ) ) != 0;
    }

    [[nodiscard]] std::size_t size() const noexcept { return handle_->cardinality(); }

    [[nodiscard]] low_type first() const noexcept {
        for ( std::size_t index{ 0 }; index < words.size(); ++index ) {
            auto const word{ words[ index ] };
            if ( word != 0 ) {
                return static_cast<low_type>( ( index << 6U ) + static_cast<std::size_t>( std::countr_zero( word ) ) );
            }
        }
        std::unreachable();
    }

    // The top-down word scan reads word 0 as well: a bitset whose values all lie in its first word has its last one there.
    [[nodiscard]] low_type last() const noexcept {
        for ( std::size_t index{ words.size() }; index-- != 0; ) {
            auto const word{ words[ index ] };
            if ( word != 0 ) {
                return static_cast<low_type>( ( index << 6U ) + ( 63U - static_cast<unsigned>( std::countl_zero( word ) ) ) );
            }
        }
        std::unreachable();
    }

    // The scan restarts from the word of `value`, which is its own position: `position` is not used.
    [[nodiscard]] typename Layout::next_type next_after( low_type const value, std::uint32_t & ) const noexcept {
        auto word_index{ static_cast<std::size_t>( value ) >> 6U };
        if ( word_index >= words.size() ) {
            return Layout::no_next;
        }

        auto bit_index{ static_cast<unsigned>( value ) & 63U };
        auto word{ words[ word_index ] };
        auto const consumed_mask{
            bit_index == 63U
                ? std::numeric_limits<std::uint64_t>::max()
                : ( std::uint64_t{ 1 } << ( bit_index + 1U ) ) - 1U
        };
        word &= ~consumed_mask;
        if ( word != 0 ) {
            return static_cast<typename Layout::next_type>( ( word_index << 6U ) + static_cast<std::size_t>( std::countr_zero( word ) ) );
        }

        for ( ++word_index; word_index < words.size(); ++word_index ) {
            word = words[ word_index ];
            if ( word != 0 ) {
                return static_cast<typename Layout::next_type>( ( word_index << 6U ) + static_cast<std::size_t>( std::countr_zero( word ) ) );
            }
        }
        return Layout::no_next;
    }

    // f( base + value ) for every value, in order. The base of the word is added once per word, so each value costs the
    // bit scan and one addition.
    template <typename F>
    void for_each( typename Layout::chunk_type, typename Layout::key_type const base, F && f ) const {
        using key_type = typename Layout::key_type;
        for ( std::size_t index{ 0 }; index < words.size(); ++index ) {
            auto word{ words[ index ] };
            auto const word_base{ static_cast<key_type>( base + ( index << 6U ) ) };
            while ( word != 0 ) {
                f( static_cast<key_type>( word_base + static_cast<key_type>( std::countr_zero( word ) ) ) );
                word &= word - 1U;
            }
        }
    }

    bitset_words_cview<Layout, CowPolicy> words;

private:
    container_handle<Layout, CowPolicy> const * handle_;
};

template <typename Layout, typename CowPolicy>
class bitset_ref {
public:
    using low_type = typename Layout::low_type;
    using cref     = bitset_cref<Layout, CowPolicy>;

    explicit bitset_ref( container_handle<Layout, CowPolicy> & handle ) noexcept
        : words{ handle }, cardinality{ handle }, handle_{ &handle } {}

    [[nodiscard]] operator cref() const noexcept { return cref{ *handle_ }; }

    [[nodiscard]] bool contains( low_type const value ) const noexcept {
        return cref{ *handle_ }.contains( value );
    }

    [[nodiscard]] bool add( low_type const value ) noexcept {
        auto const word_index{ static_cast<std::size_t>( value ) >> 6U };
        auto const bit_index{ static_cast<unsigned>( value ) & 63U };
        auto & word{ words[ word_index ] };
        auto const mask{ std::uint64_t{ 1 } << bit_index };
        if ( ( word & mask ) != 0 ) {
            return false;
        }
        word |= mask;
        // Count stays exact (the reference keeps only that); the endpoints are
        // marked stale like the bulk word kernels do, and the first read
        // recomputes them — cheaper than two compares and two stores per bit.
        handle_->adjust_cardinality( 1 );
        handle_->mark_endpoints_stale();
        return true;
    }

    // The group form of add(): the words are set in one pass and the header's
    // cardinality and endpoints are written ONCE for the whole group, instead of
    // a read-modify-write of both per value. The values are sorted and are either low parts or whole keys of this
    // chunk (a value given twice sets its bit once and is counted once).
    template <typename Value>
    std::size_t add_sorted( std::span<Value const> const sorted_values ) noexcept {
        std::size_t additions{ 0 };
        for ( auto const value : sorted_values ) {
            auto const   low{ Layout::low_key( static_cast<typename Layout::key_type>( value ) ) };
            auto       & word{ words[ static_cast<std::size_t>( low ) >> 6U ] };
            auto const   mask{ std::uint64_t{ 1 } << ( static_cast<unsigned>( low ) & 63U ) };
            additions += ( ( word & mask ) == 0 );
            word |= mask;
        }
        if ( additions == 0 ) {
            return 0;
        }
        auto const front{ Layout::low_key( static_cast<typename Layout::key_type>( sorted_values.front() ) ) };
        auto const back { Layout::low_key( static_cast<typename Layout::key_type>( sorted_values.back () ) ) };
        auto const was_empty{ handle_->cardinality_valid() && handle_->stored_cardinality() == 0 };
        handle_->adjust_cardinality( static_cast<std::int32_t>( additions ) );
        if ( was_empty ) {
            handle_->set_endpoints( front, back );
        } else if ( handle_->endpoints_valid() ) {
            handle_->set_endpoints( std::min( handle_->min_value(), front ), std::max( handle_->max_value(), back ) );
        }
        return additions;
    }

    // The group form of remove(): the bits are cleared in one pass over the sorted batch (low parts or whole keys of
    // this chunk; a value given twice is cleared once and counted once) and the header's cardinality and endpoints
    // are written once. Returns how many values were present.
    template <typename Value>
    std::size_t remove_sorted( std::span<Value const> const sorted_values ) noexcept {
        // The caller drops a container that this empties, which the count must be able to tell; it is settled
        // before the bits change, since settling counts them.
        handle_->settle_cardinality();
        std::size_t removals{ 0 };
        for ( auto const value : sorted_values ) {
            auto const   low{ Layout::low_key( static_cast<typename Layout::key_type>( value ) ) };
            auto       & word{ words[ static_cast<std::size_t>( low ) >> 6U ] };
            auto const   mask{ std::uint64_t{ 1 } << ( static_cast<unsigned>( low ) & 63U ) };
            removals += ( ( word & mask ) != 0 );
            word &= ~mask;
        }
        if ( removals != 0 ) {
            handle_->adjust_cardinality( -static_cast<std::int32_t>( removals ) );
            // Only a removal that reaches an endpoint can move it.
            if (
                handle_->endpoints_valid() &&
                ( Layout::low_key( static_cast<typename Layout::key_type>( sorted_values.front() ) ) <= handle_->min_value() ||
                  Layout::low_key( static_cast<typename Layout::key_type>( sorted_values.back () ) ) >= handle_->max_value() )
            ) {
                handle_->mark_endpoints_stale();
            }
        }
        return removals;
    }

    [[nodiscard]] bool remove( low_type const value ) noexcept {
        auto const word_index{ static_cast<std::size_t>( value ) >> 6U };
        auto const bit_index{ static_cast<unsigned>( value ) & 63U };
        auto & word{ words[ word_index ] };
        auto const mask{ std::uint64_t{ 1 } << bit_index };
        if ( ( word & mask ) == 0 ) {
            return false;
        }
        // The caller drops a container that this empties, which the count must be able to tell.
        handle_->settle_cardinality();
        word &= ~mask;
        handle_->adjust_cardinality( -1 );
        if (
            handle_->endpoints_valid() &&
            ( value == handle_->min_value() || value == handle_->max_value() )
        ) {
            handle_->mark_endpoints_stale();
        }
        return true;
    }

    [[nodiscard]] std::size_t size() const noexcept { return handle_->cardinality(); }

    [[nodiscard]] low_type first() const noexcept { return cref{ *handle_ }.first(); }

    [[nodiscard]] typename Layout::next_type next_after( low_type const value, std::uint32_t & position ) const noexcept {
        return cref{ *handle_ }.next_after( value, position );
    }

    template <typename F>
    void for_each( typename Layout::chunk_type const chunk, typename Layout::key_type const base, F && f ) const { cref{ *handle_ }.for_each( chunk, base, std::forward<F>( f ) ); }

    // Marks the header endpoints stale after bulk word writes; the next
    // min_value()/max_value() read recomputes them.
    void mark_endpoints_stale() noexcept { handle_->mark_endpoints_stale(); }

    // Marks cardinality unknown after a nocard lazy word OR (repair must popcount).
    void mark_cardinality_stale  () noexcept { handle_->mark_cardinality_stale  (); }
    void mark_cardinality_unknown() noexcept { handle_->mark_cardinality_unknown(); }
    [[nodiscard]] bool cardinality_valid() const noexcept { return handle_->cardinality_valid(); }
    [[nodiscard]] std::uint32_t stored_cardinality() const noexcept { return handle_->stored_cardinality(); }

    // Eagerly recomputes the [min,max] header endpoints from the word block.
    void sync_endpoints() noexcept {
        if ( handle_->cardinality() == 0 ) {
            return;
        }
        auto const & w{ words };
        std::size_t front{ 0 };
        while ( w[ front ] == 0 ) {
            ++front;
        }
        std::size_t back{ w.size() - 1 };
        while ( w[ back ] == 0 ) {
            --back;
        }
        handle_->set_endpoints(
            static_cast<low_type>( ( front << 6U ) + static_cast<unsigned>( std::countr_zero( w[ front ] ) ) ),
            static_cast<low_type>( ( back  << 6U ) + ( 63U - static_cast<unsigned>( std::countl_zero( w[ back ] ) ) ) )
        );
    }

    bitset_words_view<Layout, CowPolicy>        words;
    header_cardinality_proxy<Layout, CowPolicy> cardinality;

private:
    container_handle<Layout, CowPolicy> * handle_;
};

// ---- deferred container_handle member definitions ---------------------------------

// Mutable views that SKIP the copy-on-write barrier. Only for a caller that has
// already made this payload private within the current write sequence and knows
// no copy can have intervened since - which is what a bulk_context is
// ([croaring-ref] deps/croaring/src/roaring.c:add_bulk_impl caches its container
// the same way and adds to it directly, unshared once on the miss path).
template <typename Layout, typename CowPolicy>
[[nodiscard]] array_ref<Layout, CowPolicy> as_array_already_private( container_handle<Layout, CowPolicy> & handle ) noexcept {
    return array_ref<Layout, CowPolicy>{ handle };
}
template <typename Layout, typename CowPolicy>
[[nodiscard]] run_ref<Layout, CowPolicy> as_run_already_private( container_handle<Layout, CowPolicy> & handle ) noexcept {
    return run_ref<Layout, CowPolicy>{ handle };
}
template <typename Layout, typename CowPolicy>
[[nodiscard]] bitset_ref<Layout, CowPolicy> as_bitset_already_private( container_handle<Layout, CowPolicy> & handle ) noexcept {
    return bitset_ref<Layout, CowPolicy>{ handle };
}

// A mutable run view that does not make the payload private, for run_ref::add_sorted alone: it reads a payload
// shared with a copy (or borrowed from a mapping) and writes its result into a block of its own, so the barrier's
// clone would be a copy made only to be copied over - and leaves a shared payload untouched when nothing is added.
template <typename Layout, typename CowPolicy>
[[nodiscard]] run_ref<Layout, CowPolicy> as_run_for_merge( container_handle<Layout, CowPolicy> & handle ) noexcept {
    return run_ref<Layout, CowPolicy>{ handle };
}

template <typename Layout, typename CowPolicy>
array_ref<Layout, CowPolicy> container_handle<Layout, CowPolicy>::as_array() noexcept( !CowPolicy::refcounted || detail::allocation_failure_terminates ) {
    make_payload_unique();
    return array_ref<Layout, CowPolicy>{ *this };
}
template <typename Layout, typename CowPolicy>
array_cref<Layout, CowPolicy> container_handle<Layout, CowPolicy>::as_array() const noexcept { return array_cref<Layout, CowPolicy>{ *this }; }
template <typename Layout, typename CowPolicy>
run_ref<Layout, CowPolicy> container_handle<Layout, CowPolicy>::as_run() noexcept( !CowPolicy::refcounted || detail::allocation_failure_terminates ) {
    make_payload_unique();
    return run_ref<Layout, CowPolicy>{ *this };
}
template <typename Layout, typename CowPolicy>
run_cref<Layout, CowPolicy> container_handle<Layout, CowPolicy>::as_run() const noexcept { return run_cref<Layout, CowPolicy>{ *this }; }
template <typename Layout, typename CowPolicy>
bitset_ref<Layout, CowPolicy> container_handle<Layout, CowPolicy>::as_bitset() noexcept( !CowPolicy::refcounted || detail::allocation_failure_terminates ) {
    make_payload_unique();
    return bitset_ref<Layout, CowPolicy>{ *this };
}
template <typename Layout, typename CowPolicy>
bitset_cref<Layout, CowPolicy> container_handle<Layout, CowPolicy>::as_bitset() const noexcept { return bitset_cref<Layout, CowPolicy>{ *this }; }

template <typename Layout, typename CowPolicy>
template <typename F>
decltype( auto ) container_handle<Layout, CowPolicy>::visit( F && f ) {
    switch ( kind_ ) {
        case container_kind::array : return f( as_array () );
        case container_kind::run   : return f( as_run   () );
        case container_kind::bitset: return f( as_bitset() );
    }
    std::unreachable();
}

template <typename Layout, typename CowPolicy>
template <typename F>
decltype( auto ) container_handle<Layout, CowPolicy>::visit( F && f ) const {
    switch ( kind_ ) {
        case container_kind::array : return f( as_array () );
        case container_kind::run   : return f( as_run   () );
        case container_kind::bitset: return f( as_bitset() );
    }
    std::unreachable();
}

template <typename Layout, typename CowPolicy>
container_handle<Layout, CowPolicy> container_handle<Layout, CowPolicy>::make_array_from_sorted( std::span<low_type const> const sorted_values ) {
    container_handle handle;
    auto array{ handle.as_array() };
    array.values.assign( sorted_values );
    array.sync_header();
    return handle;
}

template <typename Layout, typename CowPolicy>
container_handle<Layout, CowPolicy> container_handle<Layout, CowPolicy>::make_bitset_from_words( word_array const & words ) {
    auto handle{ make_bitset_uninitialized() };
    std::memcpy( handle.payload_data_raw(), words.data(), sizeof( word_array ) );
    auto cardinality{ std::uint32_t{ 0 } };
    for ( auto const word : words ) {
        cardinality += static_cast<std::uint32_t>( std::popcount( word ) );
    }
    handle.set_cardinality( cardinality );
    handle.mark_endpoints_stale();
    return handle;
}

template <typename Layout, typename CowPolicy>
void container_handle<Layout, CowPolicy>::ensure_endpoints() const noexcept {
    if ( endpoints_valid() || ( cardinality_valid() && cardinality_ == 0 ) ) {
        return;
    }
    // Only bitsets go stale (bulk word kernels defer the scan); array/run
    // mutation keeps the endpoints exact. A bitset whose count is stale as well, one in the middle of a lazy
    // fold, may have lost every bit: the count cannot say, so the words are scanned bounded.
    auto const * const words{ payload_data<std::uint64_t>() };
    std::size_t front{ 0 };
    while ( front < Layout::word_count && words[ front ] == 0 ) {
        ++front;
    }
    if ( front == Layout::word_count ) {
        min_ = max_ = 0;
        flags_ &= static_cast<std::uint8_t>( ~endpoints_stale_flag );
        return;
    }
    std::size_t back{ Layout::word_count - 1 };
    while ( words[ back ] == 0 ) {
        --back;
    }
    min_ = static_cast<low_type>( ( front << 6U ) + static_cast<unsigned>( std::countr_zero( words[ front ] ) ) );
    max_ = static_cast<low_type>( ( back  << 6U ) + ( 63U - static_cast<unsigned>( std::countl_zero( words[ back ] ) ) ) );
    flags_ &= static_cast<std::uint8_t>( ~endpoints_stale_flag );
}

// Two-container dispatch as one flat switch( lhs_kind * 3 + rhs_kind ) — the 2-D
// analog of visit() (replaces the former 2-D std::visit). A single function (not
// nested visit() calls) so the 9 arms are all dependent on both refs.
template <typename Layout, typename CowPolicy, typename F>
decltype( auto ) visit_container_pair(
    F && f,
    container_handle<Layout, CowPolicy> const & lhs,
    container_handle<Layout, CowPolicy> const & rhs
) {
    auto const combined{ static_cast<unsigned>( lhs.kind() ) * 3U + static_cast<unsigned>( rhs.kind() ) };
    switch ( combined ) {
        case 0: return f( lhs.as_array (), rhs.as_array () );
        case 1: return f( lhs.as_array (), rhs.as_run   () );
        case 2: return f( lhs.as_array (), rhs.as_bitset() );
        case 3: return f( lhs.as_run   (), rhs.as_array () );
        case 4: return f( lhs.as_run   (), rhs.as_run   () );
        case 5: return f( lhs.as_run   (), rhs.as_bitset() );
        case 6: return f( lhs.as_bitset(), rhs.as_array () );
        case 7: return f( lhs.as_bitset(), rhs.as_run   () );
        case 8: return f( lhs.as_bitset(), rhs.as_bitset() );
    }
    std::unreachable();
}

static_assert( sizeof( container_handle<default_layout<std::uint32_t>> ) == container_handle<default_layout<std::uint32_t>>::handle_size );
static_assert( sizeof( container_handle<default_layout<std::uint64_t>> ) == container_handle<default_layout<std::uint64_t>>::handle_size );
#if !FRSR_ROARING_NO_SBO
static_assert( container_handle<default_layout<std::uint32_t>>::inline_capacity<std::uint16_t> >= 8 ); // the sparse-regime SBO win — HARD constraint
#endif
static_assert( container_handle<default_layout<std::uint32_t>>::is_trivially_moveable );

// The CoW policy shapes only the payload prefix and copy behavior — never the handle itself.
static_assert( sizeof( container_handle<default_layout<std::uint32_t>, cow_atomic_refcount        > ) == 32 );
static_assert( sizeof( container_handle<default_layout<std::uint32_t>, cow_unsynchronized_refcount> ) == 32 );
static_assert( container_handle<default_layout<std::uint32_t>, cow_atomic_refcount>::is_trivially_moveable );

} // namespace frsr::roaring::detail

