// Copy-on-write semantics of container_handle under the refcounted policies
// (Models 2 and 3) plus the Model-1 value-semantics baseline.
//
// The primary correctness gate is allocation accounting: this TU replaces the
// global operator new/delete with counting versions (and, with mimalloc linked in,
// installs the same accounting in the hooks of allocation_hooks.hpp), so sharing
// (copy without allocation), the write barrier (exactly one clone allocation), and
// last-owner release (live-allocation balance) are asserted directly rather than
// inferred.
//
// Under ThreadSanitizer the counting harness is disabled: TSan's runtime ships
// its own global replacement operators (duplicate-symbol link error otherwise),
// and it intercepts allocation itself. The payload-pointer-identity assertions
// and the threaded race test — the parts TSan is for — remain active.
//
// The same operators carry the allocation-failure injection of allocation_fault.hpp.

#include "bitmap_definitions.hpp"
#include "allocation_fault.hpp"
#ifdef _WIN32
#   include <malloc.h>
#endif

#include <frsr/roaring/container_handle.hpp>

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstdlib>
#include <new>
#include <thread>
#include <tuple>
#include <vector>

namespace {

constexpr bool allocation_counting_enabled{ FRSR_TESTS_COUNT_ALLOCATIONS != 0 };

// Allocation-count assertion, inert when the counting harness is disabled
// (TSan builds — the pointer-identity and race assertions still run there).
#define FRSR_EXPECT_ALLOC_EQ( actual, expected ) \
    do { if ( allocation_counting_enabled ) { EXPECT_EQ( actual, expected ); } } while ( false )

std::atomic<std::size_t> g_total_allocations{ 0 };
std::atomic<std::size_t> g_live_allocations { 0 };

// Blocks a test asks not to be counted: what a std::thread allocates for itself when it is made. The C++ runtime
// frees part of that when the thread ends, and in some builds (a link-time optimized program on macOS) that free does
// not come through the operators replaced below, so counting those blocks would leave the count off by one a thread.
// A block allocated inside an uncounted_scope is remembered here and left out when it is allocated and when it is freed.
[[maybe_unused]] thread_local unsigned t_uncounted_depth{ 0 }; // only read where allocations are counted

struct uncounted_scope {
    uncounted_scope() noexcept { ++t_uncounted_depth; }
    ~uncounted_scope() noexcept { --t_uncounted_depth; }
    uncounted_scope( uncounted_scope const & ) = delete;
    uncounted_scope & operator=( uncounted_scope const & ) = delete;
};

#if FRSR_TESTS_COUNT_ALLOCATIONS
std::atomic_flag g_uncounted_lock;
std::atomic<unsigned> g_uncounted_held{ 0 };
std::array<void *, 64> g_uncounted{};

// Whether `p` was put aside as uncounted (`remember`), or was one and is now forgotten (`!remember`).
[[nodiscard]] bool uncounted_block( void * const p, bool const remember ) noexcept {
    if ( !remember && g_uncounted_held.load( std::memory_order_relaxed ) == 0 ) {
        return false;
    }
    while ( g_uncounted_lock.test_and_set( std::memory_order_acquire ) ) {}
    auto found{ false };
    for ( auto & slot : g_uncounted ) {
        if ( slot == ( remember ? nullptr : p ) ) {
            slot  = remember ? p : nullptr;
            found = true;
            break;
        }
    }
    if ( found ) {
        g_uncounted_held.fetch_add( remember ? 1U : ~0U, std::memory_order_relaxed );
    }
    g_uncounted_lock.clear( std::memory_order_release );
    return found;
}

// What every allocation goes through, whichever allocator serves it: false means this one is to fail.
[[nodiscard]] bool allocation_allowed() {
    if ( auto const hook{ frsr::roaring::kernel_test::alloc_fault::on_allocate } ) {
        hook();
    }
    return !frsr::roaring::kernel_test::alloc_fault::should_fail();
}

void count_allocation( void * const p ) noexcept {
    // A block the C++ runtime freed behind the operators leaves its entry here, and the address is handed out again:
    // a stale entry must not make the new block's free look uncounted.
    static_cast<void>( uncounted_block( p, false ) );
    if ( t_uncounted_depth != 0 && uncounted_block( p, true ) ) {
        return;
    }
    g_total_allocations.fetch_add( 1, std::memory_order_relaxed );
    g_live_allocations .fetch_add( 1, std::memory_order_relaxed );
}

void count_free( void * const p ) noexcept {
    if ( !uncounted_block( p, false ) ) {
        g_live_allocations.fetch_sub( 1, std::memory_order_relaxed );
    }
}

[[nodiscard]] void * counted_allocate( std::size_t const size ) {
    auto * const p{ allocation_allowed() ? std::malloc( size ? size : 1 ) : nullptr };
    if ( !p ) {
        throw std::bad_alloc{};
    }
    count_allocation( p );
    return p;
}

void counted_free( void * const p ) noexcept {
    if ( p ) {
        count_free( p );
        std::free( p );
    }
}

[[nodiscard]] void * counted_allocate( std::size_t const size, std::align_val_t const alignment ) {
    auto const align{ static_cast<std::size_t>( alignment ) };
    auto const bytes{ ( ( size ? size : 1 ) + align - 1 ) & ~( align - 1 ) }; // aligned_alloc wants a multiple
    void * p{ nullptr };
    if ( allocation_allowed() ) {
#   ifdef _WIN32
        p = ::_aligned_malloc( bytes, align );
#   else
        p = std::aligned_alloc( align, bytes );
#   endif
    }
    if ( !p ) {
        throw std::bad_alloc{};
    }
    count_allocation( p );
    return p;
}

void counted_free( void * const p, std::align_val_t ) noexcept {
    if ( p ) {
        count_free( p );
#   ifdef _WIN32
        ::_aligned_free( p );
#   else
        std::free( p );
#   endif
    }
}

#   if FRSR_ROARING_TEST_ALLOCATION_HOOKS && ( FRSR_ROARING_HAS_MIMALLOC || PSI_VM_HAS_MIMALLOC )
[[maybe_unused]] bool const g_hooks_installed{ [] noexcept {
    namespace hooks = frsr::roaring::kernel_test::allocation_hooks;
    hooks::allowed   = &allocation_allowed;
    hooks::allocated = []( void * const p ) { count_allocation( p ); };
    hooks::freed     = &count_free;
    return true;
}() };
#   endif
#endif // FRSR_TESTS_COUNT_ALLOCATIONS

} // anonymous namespace

#if FRSR_TESTS_COUNT_ALLOCATIONS
void * operator new  ( std::size_t const size ) { return counted_allocate( size ); }
void * operator new[]( std::size_t const size ) { return counted_allocate( size ); }
void operator delete  ( void * const p ) noexcept { counted_free( p ); }
void operator delete[]( void * const p ) noexcept { counted_free( p ); }
void operator delete  ( void * const p, std::size_t ) noexcept { counted_free( p ); }
void operator delete[]( void * const p, std::size_t ) noexcept { counted_free( p ); }
// The non-throwing forms are replaced too: a library allocating with operator new( size, nothrow ) (the temporary buffer
// of std::stable_sort) would otherwise get a sanitizer allocation that the replaced operator delete releases with free.
void * operator new  ( std::size_t const size, std::nothrow_t const & ) noexcept {
    try {
        return counted_allocate( size );
    } catch ( ... ) {
        return nullptr;
    }
}
void * operator new[]( std::size_t const size, std::nothrow_t const & ) noexcept {
    try {
        return counted_allocate( size );
    } catch ( ... ) {
        return nullptr;
    }
}
void operator delete  ( void * const p, std::nothrow_t const & ) noexcept { counted_free( p ); }
void operator delete[]( void * const p, std::nothrow_t const & ) noexcept { counted_free( p ); }
// The aligned forms: a bitset's words that carry no refcount are allocated with them.
void * operator new  ( std::size_t const size, std::align_val_t const alignment ) { return counted_allocate( size, alignment ); }
void * operator new[]( std::size_t const size, std::align_val_t const alignment ) { return counted_allocate( size, alignment ); }
void operator delete  ( void * const p, std::align_val_t const alignment ) noexcept { counted_free( p, alignment ); }
void operator delete[]( void * const p, std::align_val_t const alignment ) noexcept { counted_free( p, alignment ); }
void operator delete  ( void * const p, std::size_t, std::align_val_t const alignment ) noexcept { counted_free( p, alignment ); }
void operator delete[]( void * const p, std::size_t, std::align_val_t const alignment ) noexcept { counted_free( p, alignment ); }
void * operator new  ( std::size_t const size, std::align_val_t const alignment, std::nothrow_t const & ) noexcept {
    try {
        return counted_allocate( size, alignment );
    } catch ( ... ) {
        return nullptr;
    }
}
void * operator new[]( std::size_t const size, std::align_val_t const alignment, std::nothrow_t const & ) noexcept {
    try {
        return counted_allocate( size, alignment );
    } catch ( ... ) {
        return nullptr;
    }
}
void operator delete  ( void * const p, std::align_val_t const alignment, std::nothrow_t const & ) noexcept { counted_free( p, alignment ); }
void operator delete[]( void * const p, std::align_val_t const alignment, std::nothrow_t const & ) noexcept { counted_free( p, alignment ); }
#endif // FRSR_TESTS_COUNT_ALLOCATIONS

namespace {

using namespace frsr::roaring;
using namespace frsr::roaring::detail;

using layout = default_layout<std::uint32_t>;

template <typename CowPolicy>
using handle_t = container_handle<layout, CowPolicy>;

using low_type = layout::low_type;

// Enough values to force the payload off the 16-byte inline body.
template <typename CowPolicy>
[[nodiscard]] handle_t<CowPolicy> make_spilled_array( std::uint32_t const size = 64 ) {
    std::vector<low_type> values;
    values.reserve( size );
    for ( std::uint32_t i{ 0 }; i < size; ++i ) {
        values.push_back( static_cast<low_type>( i * 3U ) );
    }
    return handle_t<CowPolicy>::make_array_from_sorted( { values.data(), values.size() } );
}

// A run container of `runs` two-value runs spaced four apart.
template <typename CowPolicy>
[[nodiscard]] handle_t<CowPolicy> make_spilled_run( std::uint32_t const runs = 40 ) {
    auto handle{ handle_t<CowPolicy>::make_run() };
    auto run{ handle.as_run() };
    for ( std::uint32_t i{ 0 }; i < runs; ++i ) {
        run.add_closed_range( static_cast<low_type>( i * 4U ), static_cast<low_type>( i * 4U + 1U ) );
    }
    return handle;
}

[[nodiscard]] void const * payload_of( auto const & handle ) noexcept { return handle.payload_data_raw(); }

template <typename CowPolicy>
class RefcountedCow : public ::testing::Test {};

using refcounted_policies = ::testing::Types<cow_atomic_refcount, cow_unsynchronized_refcount>;
TYPED_TEST_SUITE( RefcountedCow, refcounted_policies );

TYPED_TEST( RefcountedCow, SpilledHandleIsBornShared ) {
    auto const handle{ make_spilled_array<TypeParam>() };
    EXPECT_TRUE( handle.spilled() );
    EXPECT_EQ( handle.owner(), storage_ownership::shared );
}

TYPED_TEST( RefcountedCow, CopySharesWithoutAllocating ) {
    auto const original{ make_spilled_array<TypeParam>() };
    auto const allocations_before{ g_total_allocations.load() };
    auto const copy{ original };
    FRSR_EXPECT_ALLOC_EQ( g_total_allocations.load(), allocations_before );
    EXPECT_EQ( payload_of( copy ), payload_of( original ) );
    EXPECT_EQ( copy.cardinality(), original.cardinality() );
    EXPECT_TRUE( copy.as_array().contains( low_type{ 63 } ) );
}

TYPED_TEST( RefcountedCow, WriteBarrierClonesSharedPayload ) {
    auto original{ make_spilled_array<TypeParam>() };
    auto copy{ original };

    auto const allocations_before{ g_total_allocations.load() };
    auto mutable_copy{ copy.as_array() };
    FRSR_EXPECT_ALLOC_EQ( g_total_allocations.load(), allocations_before + 1 );
    EXPECT_NE( payload_of( copy ), payload_of( original ) );

    ASSERT_TRUE( mutable_copy.add( low_type{ 1 } ) );
    EXPECT_TRUE ( copy    .as_array().contains( low_type{ 1 } ) );
    EXPECT_FALSE( std::as_const( original ).as_array().contains( low_type{ 1 } ) );
    EXPECT_EQ( original.cardinality(), 64U );
    EXPECT_EQ( copy    .cardinality(), 65U );
}

// A batch merged into a run payload shared with a copy is written into one new block - the shared payload is not
// cloned first and then replaced - and the other holder keeps its payload and contents.
TYPED_TEST( RefcountedCow, MergeIntoSharedRunAllocatesOnce ) {
    auto const live_before{ g_live_allocations.load() };
    {
        auto original{ make_spilled_run<TypeParam>() };
        auto copy{ original };
        ASSERT_EQ( payload_of( copy ), payload_of( original ) );

        // 3, 7, 11, ... fill the gaps between the runs, which are full to capacity, so the payload must grow.
        std::vector<low_type> batch;
        for ( std::uint32_t i{ 0 }; i < 40; ++i ) {
            batch.push_back( static_cast<low_type>( i * 4U + 3U ) );
        }
        auto const allocations_before{ g_total_allocations.load() };
        EXPECT_EQ( as_run_for_merge( copy ).add_sorted( { batch.data(), batch.size() } ), batch.size() );
        FRSR_EXPECT_ALLOC_EQ( g_total_allocations.load(), allocations_before + 1 );

        EXPECT_NE( payload_of( copy ), payload_of( original ) );
        EXPECT_EQ( original.cardinality(), 80U );
        EXPECT_EQ( copy    .cardinality(), 120U );
        EXPECT_FALSE( std::as_const( original ).as_run().template contains<frsr::roaring::lookup_order::ascending>( low_type{ 3 } ) );
        EXPECT_TRUE ( std::as_const( copy     ).as_run().template contains<frsr::roaring::lookup_order::ascending>( low_type{ 3 } ) );
    }
    FRSR_EXPECT_ALLOC_EQ( g_live_allocations.load(), live_before );
}

TYPED_TEST( RefcountedCow, SoleReferentMutatesInPlace ) {
    auto handle{ make_spilled_array<TypeParam>() };
    auto const * const payload_before{ payload_of( handle ) };
    auto const allocations_before{ g_total_allocations.load() };
    auto mutable_ref{ handle.as_array() };
    FRSR_EXPECT_ALLOC_EQ( g_total_allocations.load(), allocations_before );
    EXPECT_EQ( payload_of( handle ), payload_before );
    ASSERT_TRUE( mutable_ref.remove( low_type{ 0 } ) );
    EXPECT_EQ( handle.cardinality(), 63U );
}

// A difference written to a new bitmap makes one payload for all the arrays it empties, however many they are.
TYPED_TEST( RefcountedCow, ArraysADifferenceEmptiesShareOnePayload ) {
    using bitmap_type = bitmap<std::uint32_t, default_container_set<std::uint32_t>, TypeParam>;
    auto const allocations_of{ []( std::uint32_t const chunks ) {
        bitmap_type left;
        for ( std::uint32_t i{ 0 }; i < chunks * 64U; ++i ) {
            std::ignore = left.add( ( i / 64U ) * 65'536U + ( i % 64U ) * 3U );
        }
        bitmap_type right{ left };
        std::ignore = right.add( chunks * 65'536U );   // so that the two do not share a table
        auto const allocations_before{ g_total_allocations.load() };
        auto const difference{ left - right };
        EXPECT_TRUE( difference.empty() );
        return g_total_allocations.load() - allocations_before;
    } };
    FRSR_EXPECT_ALLOC_EQ( allocations_of( 200 ), allocations_of( 20 ) );
}

// What is taken out of a bitmap in place is freed, not parked: a receiver that loses its last chunk allocates nothing,
// whichever kind of container it lost.
TYPED_TEST( RefcountedCow, ChunksEmptiedInPlaceAreFreedAndAllocateNothing ) {
    using bitmap_type = bitmap<std::uint32_t, default_container_set<std::uint32_t>, TypeParam>;
    for ( std::uint32_t const count : { 1U, 3U, 64U, 5'000U } ) {
        bitmap_type left, right;
        for ( std::uint32_t i{ 0 }; i < count; ++i ) {
            std::ignore = left .add( i * 5 );
            std::ignore = right.add( i * 5 );
        }
        std::ignore = right.add( 65'536U );
        auto const allocations_before{ g_total_allocations.load() };
        auto const live_before{ g_live_allocations.load() };
        left -= right;
        EXPECT_TRUE( left.empty() );
#if !FRSR_ROARING_TEST_SHARE_EVERY_TABLE   // a table counted as shared is copied before it is changed
        FRSR_EXPECT_ALLOC_EQ( g_total_allocations.load(), allocations_before );
        EXPECT_LE( g_live_allocations.load(), live_before );
#else
        std::ignore = allocations_before;
        std::ignore = live_before;
#endif
    }
}

// An intersection makes one payload for all the chunks of arrays that have nothing in common, however many they are and
// whichever bitmap the result goes to. For chunks of runs it makes at most one each.
TYPED_TEST( RefcountedCow, ChunksWithNothingInCommonShareOnePayload ) {
    using bitmap_type = bitmap<std::uint32_t, default_container_set<std::uint32_t>, TypeParam>;
    auto const allocations_of{ []( std::uint32_t const chunks, bool const runs, bool const in_place ) {
        bitmap_type left, right;
        for ( std::uint32_t chunk{ 0 }; chunk < chunks; ++chunk ) {
            for ( std::uint32_t i{ 0 }; i < 64; ++i ) {
                auto const first{ chunk * 65'536U + i * 32U };
                left .add_closed_range( first     , first      + ( runs ? 9U : 0U ) );
                right.add_closed_range( first + 16, first + 16 + ( runs ? 9U : 0U ) );
            }
        }
        left .optimize();
        right.optimize();
        auto const other_holder{ left };   // so that the receiver of &= cannot be filtered where it lies
        auto receiver{ left };
        std::ignore = receiver.add( chunks * 65'536U );   // its table is its own
        auto const allocations_before{ g_total_allocations.load() };
        if ( in_place ) {
            receiver &= right;
            EXPECT_TRUE( receiver.empty() );
        } else {
            EXPECT_TRUE( ( left & right ).empty() );
        }
        return g_total_allocations.load() - allocations_before;
    } };
    for ( bool const in_place : { false, true } ) {
        FRSR_EXPECT_ALLOC_EQ( allocations_of( 200, false, in_place ), allocations_of( 20, false, in_place ) );
        EXPECT_LE( allocations_of( 200, true, in_place ), allocations_of( 20, true, in_place ) + 180 );
    }
}

// The payload of an intersection that came out empty is not given to a much smaller one after it, which would keep it.
TYPED_TEST( RefcountedCow, ASmallIntersectionDoesNotKeepThePayloadOfALargeEmptyOne ) {
    using bitmap_type = bitmap<std::uint32_t, default_container_set<std::uint32_t>, TypeParam>;
    bitmap_type left, right;
    for ( std::uint32_t i{ 0 }; i < 4000; ++i ) {
        std::ignore = left .add( i * 4 );
        std::ignore = right.add( i * 4 + 2 );
    }
    for ( std::uint32_t i{ 0 }; i < 100; ++i ) {
        std::ignore = left .add( 65'536 + i * 3 );
        std::ignore = right.add( 65'536 + i * 3 );
    }
    auto common{ left & right };
    EXPECT_EQ( common.size(), 100U );
    auto const allocations_before{ g_total_allocations.load() };
    for ( std::uint32_t i{ 100 }; i < 1100; ++i ) {
        std::ignore = common.add( 65'536 + i * 3 );
    }
    auto const grew{ g_total_allocations.load() != allocations_before };
    FRSR_EXPECT_ALLOC_EQ( grew, true );
}

// The small array after an array of 4000 values that is emptied does not get the payload of the large one: it has no room
// for 1000 more values.
TYPED_TEST( RefcountedCow, ASmallDifferenceDoesNotKeepThePayloadOfALargeEmptiedArray ) {
    using bitmap_type = bitmap<std::uint32_t, default_container_set<std::uint32_t>, TypeParam>;
    bitmap_type left, right;
    for ( std::uint32_t i{ 0 }; i < 4000; ++i ) {
        std::ignore = left .add( i * 3 );
        std::ignore = right.add( i * 3 );
    }
    for ( std::uint32_t i{ 0 }; i < 100; ++i ) {
        std::ignore = left.add( 65'536 + i * 3 );
    }
    std::ignore = right.add( 65'536 );
    auto difference{ left - right };
    EXPECT_EQ( difference.size(), 99U );
    auto const allocations_before{ g_total_allocations.load() };
    for ( std::uint32_t i{ 100 }; i < 1100; ++i ) {
        std::ignore = difference.add( 65'536 + i * 3 );
    }
    auto const grew{ g_total_allocations.load() != allocations_before };
    FRSR_EXPECT_ALLOC_EQ( grew, true );
}

// A payload too small for the array after the one it was made for is not grown for it: growing at least doubles it, and the
// result would keep that.
TYPED_TEST( RefcountedCow, AnArrayAfterASmallerEmptiedOneGetsTheRoomItNeeds ) {
    using bitmap_type = bitmap<std::uint32_t, default_container_set<std::uint32_t>, TypeParam>;
    // 110 values do not fit the payload made for 100; 104 do, but not with the room a vector kernel of 16 values asks for
    for ( std::uint32_t const count : { 110U, 104U } ) {
        auto const check{ [ count ]( bitmap_type result, char const * const what ) {
            SCOPED_TRACE( ::testing::Message() << what << " of " << count );
            EXPECT_EQ( result.size(), count );
            auto const allocations_before{ g_total_allocations.load() };
            for ( std::uint32_t i{ count }; i < count + 40; ++i ) {
                std::ignore = result.add( 65'536 + i * 3 );
            }
            auto const grew{ g_total_allocations.load() != allocations_before };
            FRSR_EXPECT_ALLOC_EQ( grew, true );
        } };
        bitmap_type left, same_then_other, other_then_same;   // `left` holds 100 values in the first chunk and `count` in the second
        for ( std::uint32_t i{ 0 }; i < 100 + count; ++i ) {
            auto const first { i < 100 };
            auto const value{ first ? i * 3 : 65'536 + ( i - 100 ) * 3 };
            std::ignore = left           .add( value );
            std::ignore = same_then_other.add( value + ( first ? 0 : 1 ) );
            std::ignore = other_then_same.add( value + ( first ? 1 : 0 ) );
        }
        check( left - same_then_other, "difference" );
        check( left & other_then_same, "intersection" );
    }
}

// Adding values an array holds, or removing values it does not hold, neither allocates nor ends the sharing.
TYPED_TEST( RefcountedCow, ARangeThatChangesNothingAllocatesNothing ) {
    auto const original{ make_spilled_array<TypeParam>( 300 ) };   // 0, 3, ..., 897
    auto copy{ original };

    auto const allocations_before{ g_total_allocations.load() };
    copy = apply_range_to_container<layout, TypeParam>( std::move( copy ), low_type{ 1 }, low_type{ 2 }, range_operation::remove, 4096 );
    copy = apply_range_to_container<layout, TypeParam>( std::move( copy ), low_type{ 898 }, low_type{ 2'000 }, range_operation::remove, 4096 );
    copy = apply_range_to_container<layout, TypeParam>( std::move( copy ), low_type{ 3 }, low_type{ 3 }, range_operation::add, 4096 );
    FRSR_EXPECT_ALLOC_EQ( g_total_allocations.load(), allocations_before );

    EXPECT_EQ( payload_of( copy ), payload_of( original ) );
    EXPECT_EQ( copy.cardinality(), 300U );
}

TYPED_TEST( RefcountedCow, LastOwnerFreesPayload ) {
    auto const live_before{ g_live_allocations.load() };
    {
        auto const original{ make_spilled_array<TypeParam>() };
        auto first_copy { original };
        auto const second_copy{ original };
        std::ignore = first_copy.as_array().add( low_type{ 1 } );   // clone under rc == 3
        auto const third_copy{ first_copy };                        // reshare the clone
        std::ignore = third_copy;
        std::ignore = second_copy;
    }
    FRSR_EXPECT_ALLOC_EQ( g_live_allocations.load(), live_before );
}

// A container made for a payload the caller writes in full is one allocation of exactly that many elements (none while
// they fit the handle's own body), and what is written through the payload pointer is what the container then holds.
TYPED_TEST( RefcountedCow, AnUninitializedContainerIsOneExactAllocation ) {
    using handle = handle_t<TypeParam>;
    using run    = typename handle::run_type;
    auto const live_before{ g_live_allocations.load() };
    for ( std::uint32_t const count : { 1U, 2U, 3U, 4U, 5U, 8U, 9U, 64U, 4000U } ) {
        {
            auto const before{ g_total_allocations.load() };
            auto array{ handle::make_array_uninitialized( count ) };
            auto const allocations{ count > handle::template inline_capacity<low_type> ? 1U : 0U };
            FRSR_EXPECT_ALLOC_EQ( g_total_allocations.load() - before, allocations );
            ASSERT_EQ( array.spilled(), allocations != 0 ) << count;
            ASSERT_EQ( array.count(), count );
            if ( array.spilled() ) {
                EXPECT_EQ( array.template payload_capacity<low_type>(), count );
            }
            auto * const values{ static_cast<low_type *>( array.payload_data_raw() ) };
            for ( std::uint32_t i{ 0 }; i < count; ++i ) { values[ i ] = static_cast<low_type>( 3U * i ); }
            array.set_cardinality( count );
            array.set_endpoints( values[ 0 ], values[ count - 1 ] );
            EXPECT_EQ( array.cardinality(), count );
            EXPECT_EQ( array.max_value(), static_cast<low_type>( 3U * ( count - 1U ) ) );
            EXPECT_TRUE( std::as_const( array ).as_array().contains( static_cast<low_type>( 3U * ( count - 1U ) ) ) ) << count;
            EXPECT_FALSE( std::as_const( array ).as_array().contains( static_cast<low_type>( 3U * ( count - 1U ) + 1U ) ) ) << count;
        }
        {
            auto const before{ g_total_allocations.load() };
            auto runs{ handle::make_run_uninitialized( count ) };
            auto const allocations{ count > handle::template inline_capacity<run> ? 1U : 0U };
            FRSR_EXPECT_ALLOC_EQ( g_total_allocations.load() - before, allocations );
            ASSERT_EQ( runs.spilled(), allocations != 0 ) << count;
            ASSERT_EQ( runs.count(), count );
            if ( runs.spilled() ) {
                EXPECT_EQ( runs.template payload_capacity<run>(), count );
            }
            auto * const pairs{ static_cast<run *>( runs.payload_data_raw() ) };
            for ( std::uint32_t i{ 0 }; i < count; ++i ) { pairs[ i ] = { static_cast<low_type>( 4U * i ), static_cast<low_type>( 4U * i + 1U ) }; }
            runs.set_cardinality( 2U * count );
            runs.set_endpoints( pairs[ 0 ].begin, pairs[ count - 1 ].end );
            EXPECT_EQ( runs.cardinality(), 2U * count );
            EXPECT_TRUE( std::as_const( runs ).as_run().template contains<frsr::roaring::lookup_order::ascending>( static_cast<low_type>( 4U * ( count - 1U ) + 1U ) ) ) << count;
            EXPECT_FALSE( std::as_const( runs ).as_run().template contains<frsr::roaring::lookup_order::ascending>( static_cast<low_type>( 4U * ( count - 1U ) + 2U ) ) ) << count;
        }
    }
    FRSR_EXPECT_ALLOC_EQ( g_live_allocations.load(), live_before );
}

TYPED_TEST( RefcountedCow, InlinePayloadCopiesByValue ) {
    if constexpr ( FRSR_ROARING_NO_SBO ) { GTEST_SKIP() << "asserts inline-payload behaviour; FRSR_ROARING_NO_SBO deliberately removes it"; }
    low_type const values[]{ 1, 2, 3, 4 };
    auto const original{ handle_t<TypeParam>::make_array_from_sorted( values ) };
    ASSERT_FALSE( original.spilled() );

    auto const allocations_before{ g_total_allocations.load() };
    auto copy{ original };
    FRSR_EXPECT_ALLOC_EQ( g_total_allocations.load(), allocations_before );

    ASSERT_TRUE( copy.as_array().add( low_type{ 5 } ) );
    EXPECT_EQ( original.cardinality(), 4U );
    EXPECT_EQ( copy    .cardinality(), 5U );
}

TYPED_TEST( RefcountedCow, BitsetCopySharesAndBarrierClones ) {
    auto original{ handle_t<TypeParam>::make_bitset_zeroed() };
    for ( low_type value{ 0 }; value < 200; ++value ) {
        ASSERT_TRUE( original.as_bitset().add( value ) );
    }

    auto copy{ original };
    EXPECT_EQ( payload_of( copy ), payload_of( original ) );

    ASSERT_TRUE( copy.as_bitset().add( low_type{ 1000 } ) );
    EXPECT_NE( payload_of( copy ), payload_of( original ) );
    EXPECT_FALSE( std::as_const( original ).as_bitset().contains( low_type{ 1000 } ) );
    EXPECT_EQ( original.cardinality(), 200U );
    EXPECT_EQ( copy    .cardinality(), 201U );
}

// ---- the word blocks a thread keeps for its next bitsets ------------------------
//
// A word block (the 8 KB payload of a bitset) freed by a thread waits in a small ring of that thread for the
// next bitset it makes, up to spare_word_blocks of them; the rest go back to the allocator.

template <typename CowPolicy>
void add_zeroed_bitsets( std::vector<handle_t<CowPolicy>> & bitsets, std::size_t const count ) {
    for ( std::size_t i{ 0 }; i < count; ++i ) {
        bitsets.push_back( handle_t<CowPolicy>::make_bitset_zeroed() );
    }
}

#if FRSR_ROARING_ENABLE_SPARE_WORD_BLOCKS
TYPED_TEST( RefcountedCow, WordBlocksFreedByAThreadServeItsNextBitsets ) {
    constexpr std::size_t kept{ spare_word_blocks };
    std::vector<handle_t<TypeParam>> bitsets;
    bitsets.reserve( 2 * kept );

    add_zeroed_bitsets( bitsets, 2 * kept );
    bitsets.clear(); // the first `kept` blocks wait in the ring, the other `kept` go back to the allocator

    auto allocations_before{ g_total_allocations.load() };
    add_zeroed_bitsets( bitsets, kept );
    FRSR_EXPECT_ALLOC_EQ( g_total_allocations.load(), allocations_before ); // every block came from the ring
    bitsets.clear();

    allocations_before = g_total_allocations.load();
    add_zeroed_bitsets( bitsets, 2 * kept );
    FRSR_EXPECT_ALLOC_EQ( g_total_allocations.load(), allocations_before + kept ); // the ring gave `kept`, the allocator the rest
}
#endif // FRSR_ROARING_ENABLE_SPARE_WORD_BLOCKS

#if FRSR_ROARING_ENABLE_SPARE_WORD_BLOCKS
// The blocks come back in the order they were freed: an operation that repeats gets the same block for each chunk.
// Frees the handles first to last. clear() leaves the order to the standard library, and the libraries differ.
template <typename Handle>
void drop_first_to_last( std::vector<Handle> & handles ) {
    for ( auto & handle : handles ) {
        [[maybe_unused]] Handle const dropped{ std::move( handle ) };
    }
    handles.clear();
}

TYPED_TEST( RefcountedCow, WordBlocksComeBackInTheOrderTheyWereFreed ) {
    constexpr std::size_t kept{ spare_word_blocks };
    std::vector<handle_t<TypeParam>> bitsets;
    bitsets.reserve( kept );

    for ( auto round{ 0U }; round < 3U; ++round ) { // more than one round: the ring turns past its first block
        add_zeroed_bitsets( bitsets, kept );
        std::vector<void const *> blocks;
        for ( auto const & bitset : bitsets ) {
            blocks.push_back( payload_of( bitset ) );
        }
        drop_first_to_last( bitsets );
        add_zeroed_bitsets( bitsets, kept );
        for ( std::size_t i{ 0 }; i < kept; ++i ) {
            EXPECT_EQ( payload_of( bitsets[ i ] ), blocks[ i ] ) << "round " << round << " chunk " << i;
        }
        drop_first_to_last( bitsets );
    }
}
#endif // FRSR_ROARING_ENABLE_SPARE_WORD_BLOCKS

#if FRSR_ROARING_ENABLE_SPARE_WORD_BLOCKS
// The ring is one for each thread and size of block: a bitset of another key width or refcount policy takes the
// blocks the last one freed.
TEST( RefcountedCowRing, WordBlocksFreedByOneHandleTypeServeAnother ) {
    constexpr std::size_t kept{ spare_word_blocks };
    using other_handle = container_handle<default_layout<std::uint64_t>, cow_unsynchronized_refcount>;

    std::vector<handle_t<cow_atomic_refcount>> bitsets;
    bitsets.reserve( kept );
    add_zeroed_bitsets( bitsets, kept );
    std::vector<void const *> blocks;
    for ( auto const & bitset : bitsets ) {
        blocks.push_back( payload_of( bitset ) );
    }
    drop_first_to_last( bitsets );

    std::vector<other_handle> others;
    others.reserve( kept );
    for ( std::size_t i{ 0 }; i < kept; ++i ) {
        others.push_back( other_handle::make_bitset_zeroed() );
        EXPECT_EQ( payload_of( others.back() ), blocks[ i ] ) << i;
        EXPECT_EQ( others.back().cardinality(), 0U );
    }
}
#endif // FRSR_ROARING_ENABLE_SPARE_WORD_BLOCKS

#if FRSR_ROARING_ENABLE_SPARE_WORD_BLOCKS
// A block that comes back from the ring is a new, unshared, zeroed bitset: nothing of its last use is left, and
// copying and writing it behave as for any other.
TYPED_TEST( RefcountedCow, WordBlockTakenFromTheRingIsAFreshBitset ) {
    constexpr std::size_t kept{ spare_word_blocks };
    std::vector<handle_t<TypeParam>> bitsets;
    bitsets.reserve( kept );

    add_zeroed_bitsets( bitsets, kept );
    for ( auto & bitset : bitsets ) {
        for ( std::uint32_t value{ 0 }; value < 65536U; value += 3U ) {
            ASSERT_TRUE( bitset.as_bitset().add( static_cast<low_type>( value ) ) );
        }
    }
    bitsets.clear();

    add_zeroed_bitsets( bitsets, kept );
    for ( auto & bitset : bitsets ) {
        EXPECT_EQ( bitset.cardinality(), 0U );
        for ( std::uint32_t value{ 0 }; value < 65536U; ++value ) {
            ASSERT_FALSE( std::as_const( bitset ).as_bitset().contains( static_cast<low_type>( value ) ) ) << value;
        }
        ASSERT_TRUE( bitset.as_bitset().add( low_type{ 7 } ) );
        auto copy{ bitset };
        EXPECT_EQ( payload_of( copy ), payload_of( bitset ) );
        ASSERT_TRUE( copy.as_bitset().add( low_type{ 9 } ) );
        EXPECT_NE( payload_of( copy ), payload_of( bitset ) );
        EXPECT_EQ( bitset.cardinality(), 1U );
        EXPECT_EQ( copy  .cardinality(), 2U );
        EXPECT_FALSE( std::as_const( bitset ).as_bitset().contains( low_type{ 9 } ) );
    }
    // every block a different one: two live bitsets never share a payload
    for ( std::size_t i{ 1 }; i < bitsets.size(); ++i ) {
        EXPECT_NE( payload_of( bitsets[ i ] ), payload_of( bitsets[ i - 1 ] ) );
    }
}
#endif // FRSR_ROARING_ENABLE_SPARE_WORD_BLOCKS

TYPED_TEST( RefcountedCow, MoveTransfersWithoutRefcountTraffic ) {
    auto source{ make_spilled_array<TypeParam>() };
    auto const * const payload_before{ payload_of( source ) };
    auto const allocations_before{ g_total_allocations.load() };
    auto const live_before{ g_live_allocations.load() };

    auto const destination{ std::move( source ) };
    FRSR_EXPECT_ALLOC_EQ( g_total_allocations.load(), allocations_before );
    FRSR_EXPECT_ALLOC_EQ( g_live_allocations .load(), live_before );
    EXPECT_EQ( payload_of( destination ), payload_before );
    EXPECT_TRUE( source.empty() );
    EXPECT_FALSE( source.spilled() );
}

TYPED_TEST( RefcountedCow, AssignmentOverASharingPairStaysBalanced ) {
    auto const live_before{ g_live_allocations.load() };
    {
        auto const original{ make_spilled_array<TypeParam>() };
        auto other{ original };            // share
        other = original;                  // reassign over the same shared payload
        EXPECT_EQ( payload_of( other ), payload_of( original ) );
        other = make_spilled_array<TypeParam>( 32 );
        EXPECT_NE( payload_of( other ), payload_of( original ) );
    }
    FRSR_EXPECT_ALLOC_EQ( g_live_allocations.load(), live_before );
}

TEST( ValueSemanticsCow, AFailedAssignmentChangesNothing ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    auto const original{ make_spilled_array<cow_value_semantics>() };
    auto destination{ make_spilled_array<cow_value_semantics>( 100 ) };
    {
        frsr::roaring::kernel_test::alloc_fault::armed const fail_every{ 1 };
        EXPECT_THROW( destination = original, std::bad_alloc );
    }
    EXPECT_EQ( destination.cardinality(), 100U );
    EXPECT_FALSE( destination.shares_payload_with( original ) );
    destination = original;
    EXPECT_EQ( destination.cardinality(), original.cardinality() );
}

TEST( ValueSemanticsCow, CopyDeepClones ) {
    auto const original{ make_spilled_array<cow_value_semantics>() };
    EXPECT_EQ( original.owner(), storage_ownership::unique );

    auto const allocations_before{ g_total_allocations.load() };
    auto const copy{ original };
    FRSR_EXPECT_ALLOC_EQ( g_total_allocations.load(), allocations_before + 1 );
    EXPECT_NE( payload_of( copy ), payload_of( original ) );
}

// An assignment that cannot get the block for its copy leaves the target as it was: it must not be left holding the
// source's payload, which both would then free.
TEST( ValueSemanticsCow, AFailedCopyAssignmentLeavesBothSidesAsTheyWere ) {
    FRSR_TESTS_NEED_FAILING_ALLOCATIONS();
    auto const live_before{ g_live_allocations.load() };
    {
        auto const source{ make_spilled_array<cow_value_semantics>() };
        auto target{ make_spilled_array<cow_value_semantics>( 32 ) };
        auto const * const payload_before{ payload_of( target ) };
        {
            frsr::roaring::kernel_test::alloc_fault::armed const armed{ 1 };
            EXPECT_THROW( target = source, std::bad_alloc );
        }
        EXPECT_EQ( payload_of( target ), payload_before );
        EXPECT_EQ( target.cardinality(), 32U );
        EXPECT_EQ( source.cardinality(), 64U );
    }
    EXPECT_EQ( g_live_allocations.load(), live_before );
}

// ---- borrowed (mmap-master) ownership — Phase 3 ------------------------------
//
// A borrowed handle aliases caller-owned read-only bytes. Under EVERY policy:
// construction and copies allocate nothing and alias the master bytes; the
// write barrier clones to private storage (master bytes untouched); teardown
// frees nothing.

template <typename CowPolicy>
class BorrowedPayload : public ::testing::Test {};

using all_policies = ::testing::Types<cow_value_semantics, cow_atomic_refcount, cow_unsynchronized_refcount>;
TYPED_TEST_SUITE( BorrowedPayload, all_policies );

// A stand-in for an mmapped frozen payload: a plain sorted value buffer.
[[nodiscard]] std::vector<low_type> make_master_values( std::uint32_t const size = 64 ) {
    std::vector<low_type> values;
    values.reserve( size );
    for ( std::uint32_t i{ 0 }; i < size; ++i ) {
        values.push_back( static_cast<low_type>( i * 3U ) );
    }
    return values;
}

TYPED_TEST( BorrowedPayload, BorrowAliasesWithoutAllocating ) {
    auto const master{ make_master_values() };
    auto const allocations_before{ g_total_allocations.load() };
    auto const handle{ handle_t<TypeParam>::make_borrowed(
        container_kind::array, master.data(), 64U, 64U
    ) };
    FRSR_EXPECT_ALLOC_EQ( g_total_allocations.load(), allocations_before );
    EXPECT_EQ( handle.owner(), storage_ownership::borrowed );
    EXPECT_TRUE( handle.spilled() );
    EXPECT_EQ( payload_of( handle ), master.data() );
    EXPECT_EQ( handle.cardinality(), 64U );
    EXPECT_EQ( handle.min_value(), low_type{ 0 } );
    EXPECT_EQ( handle.max_value(), low_type{ 189 } );
    EXPECT_TRUE ( std::as_const( handle ).as_array().contains( low_type{ 63 } ) );
    EXPECT_FALSE( std::as_const( handle ).as_array().contains( low_type{ 62 } ) );
}

TYPED_TEST( BorrowedPayload, CopyOfBorrowedStaysBorrowedZeroCopy ) {
    auto const master{ make_master_values() };
    auto const original{ handle_t<TypeParam>::make_borrowed(
        container_kind::array, master.data(), 64U, 64U
    ) };
    auto const allocations_before{ g_total_allocations.load() };
    auto const copy{ original };
    FRSR_EXPECT_ALLOC_EQ( g_total_allocations.load(), allocations_before );
    EXPECT_EQ( copy.owner(), storage_ownership::borrowed );
    EXPECT_EQ( payload_of( copy ), master.data() );
}

TYPED_TEST( BorrowedPayload, WriteBarrierClonesAndMasterBytesStayIntact ) {
    auto const master{ make_master_values() };
    auto const master_snapshot{ master };
    auto handle{ handle_t<TypeParam>::make_borrowed(
        container_kind::array, master.data(), 64U, 64U
    ) };

    auto const allocations_before{ g_total_allocations.load() };
    auto mutable_ref{ handle.as_array() };   // the barrier: clone-to-private
    FRSR_EXPECT_ALLOC_EQ( g_total_allocations.load(), allocations_before + 1 );
    EXPECT_NE( handle.owner(), storage_ownership::borrowed );
    EXPECT_NE( payload_of( handle ), master.data() );

    ASSERT_TRUE( mutable_ref.add( low_type{ 1 } ) );
    EXPECT_EQ( master, master_snapshot );   // the master is never written
    EXPECT_EQ( handle.cardinality(), 65U );
}

TYPED_TEST( BorrowedPayload, SmallBorrowedPayloadClonesInline ) {
    if constexpr ( FRSR_ROARING_NO_SBO ) { GTEST_SKIP() << "asserts inline-payload behaviour; FRSR_ROARING_NO_SBO deliberately removes it"; }
    low_type const master[]{ 1, 2, 3, 4 };
    auto handle{ handle_t<TypeParam>::make_borrowed(
        container_kind::array, master, 4U, 4U
    ) };
    auto const allocations_before{ g_total_allocations.load() };
    ASSERT_TRUE( handle.as_array().add( low_type{ 5 } ) );
    FRSR_EXPECT_ALLOC_EQ( g_total_allocations.load(), allocations_before );
    EXPECT_FALSE( handle.spilled() );
    EXPECT_EQ( handle.owner(), storage_ownership::unique );
    EXPECT_EQ( handle.cardinality(), 5U );
    EXPECT_EQ( master[ 3 ], low_type{ 4 } );
}

// A small borrowed payload that is cloned and then shrunk: the clone is held in the handle's body only where the build has inline
// capacity, so the capacity the handle reports is never below the elements it holds.
TYPED_TEST( BorrowedPayload, SmallBorrowedPayloadShrinksAfterTheClone ) {
    low_type const master[]{ 1, 2, 3, 4 };
    auto handle{ handle_t<TypeParam>::make_borrowed( container_kind::array, master, 4U, 4U ) };
    ASSERT_TRUE( handle.as_array().remove( low_type{ 2 } ) );
    EXPECT_GE( handle.template payload_capacity<low_type>(), handle.count() );
    EXPECT_EQ( handle.cardinality(), 3U );
    auto const values{ std::as_const( handle ).as_array().values };
    ASSERT_EQ( values.size(), 3U );
    EXPECT_EQ( values[ 0 ], low_type{ 1 } );
    EXPECT_EQ( values[ 1 ], low_type{ 3 } );
    EXPECT_EQ( values[ 2 ], low_type{ 4 } );
    EXPECT_EQ( master[ 1 ], low_type{ 2 } );
}

TYPED_TEST( BorrowedPayload, TeardownFreesNothing ) {
    auto const master{ make_master_values() };
    auto const live_before{ g_live_allocations.load() };
    {
        auto const original{ handle_t<TypeParam>::make_borrowed(
            container_kind::array, master.data(), 64U, 64U
        ) };
        auto const copy{ original };
        std::ignore = copy;
    }
    FRSR_EXPECT_ALLOC_EQ( g_live_allocations.load(), live_before );
    EXPECT_EQ( master.front(), low_type{ 0 } );
}

TYPED_TEST( BorrowedPayload, BorrowedBitsetBarrierClones ) {
    // A master word block with bits 3 and 500 set.
    auto master{ std::vector<std::uint64_t>( layout::word_count, 0U ) };
    master[ 0 ] = std::uint64_t{ 1 } << 3U;
    master[ 500U >> 6U ] = std::uint64_t{ 1 } << ( 500U & 63U );
    auto const master_snapshot{ master };

    auto handle{ handle_t<TypeParam>::make_borrowed(
        container_kind::bitset, master.data(), static_cast<std::uint32_t>( layout::word_count ), 2U
    ) };
    EXPECT_TRUE ( std::as_const( handle ).as_bitset().contains( low_type{ 3 } ) );
    EXPECT_FALSE( std::as_const( handle ).as_bitset().contains( low_type{ 4 } ) );
    EXPECT_EQ( handle.min_value(), low_type{ 3 } );     // lazy endpoint recompute path
    EXPECT_EQ( handle.max_value(), low_type{ 500 } );

    ASSERT_TRUE( handle.as_bitset().add( low_type{ 1000 } ) );
    EXPECT_NE( payload_of( handle ), master.data() );
    EXPECT_EQ( master, master_snapshot );
    EXPECT_EQ( handle.cardinality(), 3U );
}

// What making, running and joining an empty std::thread does to the live count. It is not zero where the C++ runtime
// library allocates through other operators than it frees through (macOS, AddressSanitizer, Apple's linker: the block
// std::__thread_struct keeps is freed here but was never counted). A test that runs threads expects this once a thread.
[[nodiscard]] std::size_t live_change_of_a_thread() {
    auto const live_before{ g_live_allocations.load() };
    {
        uncounted_scope const thread_bookkeeping;
        std::thread thread{ [] {} };
        thread.join();
    }
    return g_live_allocations.load() - live_before;
}

// The TSan target (gates on Linux): concurrent copy-a-shared-handle +
// mutate-your-own-copy + destroy, against one long-lived shared original.
TEST( AtomicCowThreaded, CopyMutateDestroyRace ) {
    auto const per_thread{ live_change_of_a_thread() };
    auto const live_before{ g_live_allocations.load() };
    constexpr unsigned thread_count{ 8 };
    {
        auto const original{ make_spilled_array<cow_atomic_refcount>() };

        constexpr unsigned iterations  { 2000 };
        std::vector<std::thread> threads;
        threads.reserve( thread_count );
        for ( unsigned t{ 0 }; t < thread_count; ++t ) {
            uncounted_scope const thread_bookkeeping;
            threads.emplace_back( [&original, t] {
                for ( unsigned i{ 0 }; i < iterations; ++i ) {
                    auto copy{ original };
                    std::ignore = copy.as_array().add( static_cast<low_type>( 1 + t ) );
                }
            } );
        }
        for ( auto & thread : threads ) {
            thread.join();
        }

        EXPECT_EQ( original.cardinality(), 64U );
        EXPECT_FALSE( std::as_const( original ).as_array().contains( low_type{ 1 } ) );
    }
    FRSR_EXPECT_ALLOC_EQ( g_live_allocations.load(), live_before + thread_count * per_thread );
}

// Copies of one run payload merged into and dropped concurrently: the merge reads the shared payload and releases its
// claim on it, so the original must come out unchanged and every block freed.
TEST( AtomicCowThreaded, CopyMergeDestroyRace ) {
    auto const per_thread{ live_change_of_a_thread() };
    auto const live_before{ g_live_allocations.load() };
    constexpr unsigned thread_count{ 8 };
    {
        auto const original{ make_spilled_run<cow_atomic_refcount>() };

        constexpr unsigned iterations  { 2000 };
        std::vector<std::thread> threads;
        threads.reserve( thread_count );
        for ( unsigned t{ 0 }; t < thread_count; ++t ) {
            uncounted_scope const thread_bookkeeping;
            threads.emplace_back( [&original, t] {
                std::array<low_type, 2> const batch{ static_cast<low_type>( 2 + 4 * t ), static_cast<low_type>( 3 + 4 * t ) };
                for ( unsigned i{ 0 }; i < iterations; ++i ) {
                    auto copy{ original };
                    std::ignore = as_run_for_merge( copy ).add_sorted( { batch.data(), batch.size() } );
                }
            } );
        }
        for ( auto & thread : threads ) {
            thread.join();
        }

        EXPECT_EQ( original.cardinality(), 80U );
        EXPECT_FALSE( std::as_const( original ).as_run().template contains<frsr::roaring::lookup_order::ascending>( low_type{ 2 } ) );
    }
    FRSR_EXPECT_ALLOC_EQ( g_live_allocations.load(), live_before + thread_count * per_thread );
}

#if FRSR_ROARING_ENABLE_SPARE_WORD_BLOCKS
// The blocks a thread keeps are released when it ends - including blocks that another thread made - so that
// nothing stays allocated behind a finished thread.
TEST( AtomicCowThreaded, WordBlocksKeptByAnEndedThreadAreReleased ) {
    constexpr std::size_t kept{ spare_word_blocks };
    using handle = handle_t<cow_atomic_refcount>;

    std::vector<handle> bitsets;
    bitsets.reserve( 2 * kept );
    add_zeroed_bitsets( bitsets, 2 * kept );
    bitsets.clear(); // this thread's ring is now full: `kept` blocks, counted as allocated
    add_zeroed_bitsets( bitsets, kept ); // all of them taken out of the ring again, to be freed by the other thread
    auto const per_thread{ live_change_of_a_thread() };
    auto const live_before{ g_live_allocations.load() };

    {
        uncounted_scope const thread_bookkeeping;
        std::thread thread{ [ & ] {
            std::vector<handle> own;
            own.reserve( 2 * kept );
            add_zeroed_bitsets( own, 2 * kept );
            own.clear();      // the thread's ring is full
            bitsets.clear();  // the blocks of the other thread: the ring has no room, they go back to the allocator
            add_zeroed_bitsets( own, kept - 1 ); // and the thread ends holding some, with a block left in its ring
        } };
        thread.join();
    }
    // the other thread's blocks and everything it kept are gone: none of its blocks stays allocated
    FRSR_EXPECT_ALLOC_EQ( g_live_allocations.load() + kept, live_before + per_thread );
}

// A thread_local object made before the thread's first bitset outlives what the thread keeps for its bitsets: the
// ones it holds are freed, and any it makes in its destructor are made and freed, without that.
struct outlives_the_ring {
    std::vector<handle_t<cow_atomic_refcount>> bitsets;
    bool                                       makes_more{ false };
    ~outlives_the_ring() {
        bitsets.clear();
        if ( makes_more ) {
            add_zeroed_bitsets( bitsets, 3 );
            bitsets.clear();
        }
    }
};
thread_local outlives_the_ring bitsets_until_the_end;

TEST( AtomicCowThreaded, BitsetsThatOutliveTheKeptWordBlocksAreFreed ) {
    for ( auto const makes_more : { false, true } ) {
        SCOPED_TRACE( makes_more );
        auto const per_thread{ live_change_of_a_thread() };
        auto const live_before{ g_live_allocations.load() };
        for ( int round{ 0 }; round < 20; ++round ) {
            uncounted_scope const thread_bookkeeping;
            std::thread thread{ [ makes_more ] {
                bitsets_until_the_end.makes_more = makes_more;
                add_zeroed_bitsets( bitsets_until_the_end.bitsets, 3 );
                std::vector<handle_t<cow_atomic_refcount>> freed_before_the_end;
                add_zeroed_bitsets( freed_before_the_end, 3 );
            } };
            thread.join();
        }
        FRSR_EXPECT_ALLOC_EQ( g_live_allocations.load(), live_before + 20 * per_thread );
    }
}
#endif // FRSR_ROARING_ENABLE_SPARE_WORD_BLOCKS

#if FRSR_ROARING_HAS_MIMALLOC && FRSR_ROARING_ENABLE_PAYLOAD_HEAP
// The same for the heap the payloads of a thread come from: once it is deleted the thread's payloads come from the
// default one.
struct outlives_the_payload_heap {
    std::atomic<bool> * default_heap{ nullptr };
    ~outlives_the_payload_heap() { if ( default_heap != nullptr ) { default_heap->store( payload_heap() == nullptr ); } }
};
thread_local outlives_the_payload_heap asks_for_the_heap_at_the_end;

TEST( PayloadHeap, IsNotUsedOnceItIsDeleted ) {
    std::atomic<bool> default_heap{ false };
    std::thread{ [ & ] {
        asks_for_the_heap_at_the_end.default_heap = &default_heap;
        EXPECT_NE( payload_heap(), nullptr );
    } }.join();
    EXPECT_TRUE( default_heap.load() );
}
#endif // FRSR_ROARING_HAS_MIMALLOC && FRSR_ROARING_ENABLE_PAYLOAD_HEAP

} // anonymous namespace
