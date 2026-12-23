#pragma once

// Lets the tests see, count and fail the allocations of a build with mimalloc linked in.
//
// Such a build takes its blocks from mimalloc's own functions, which the replacement global operator new of the
// test binary (tests/cow_semantics.cpp) never sees. With FRSR_ROARING_TEST_ALLOCATION_HOOKS on, CMake includes
// this header ahead of every source file of the library and of the programs linked to it, and the calls of those
// functions go through the hooks below. A program that installs no hooks allocates as before. Without mimalloc
// the header declares nothing.

#if defined( FRSR_ROARING_HAS_MIMALLOC )
#   define FRSR_TESTS_HOOK_MIMALLOC FRSR_ROARING_HAS_MIMALLOC
#elif defined( PSI_VM_HAS_MIMALLOC )
#   define FRSR_TESTS_HOOK_MIMALLOC PSI_VM_HAS_MIMALLOC
#else
#   define FRSR_TESTS_HOOK_MIMALLOC 0
#endif

#if FRSR_TESTS_HOOK_MIMALLOC
#include <mimalloc.h>

#include <cstddef>
#include <new>

namespace frsr::roaring::kernel_test::allocation_hooks {

// All three are set together, before main(), or not at all.
inline bool ( *allowed   )() { nullptr };                  // false: this allocation is to fail
inline void ( *allocated )( void * ) { nullptr };
inline void ( *freed     )( void * ) noexcept { nullptr };

[[nodiscard]] inline bool may_allocate() { return allowed == nullptr || allowed(); }

[[nodiscard]] inline void * note( void * const block ) {
    if ( block != nullptr && allocated != nullptr ) {
        allocated( block );
    }
    return block;
}

} // namespace frsr::roaring::kernel_test::allocation_hooks

// The C forms fail by returning null, mi_new and mi_new_aligned by throwing.
[[nodiscard]] inline void * frsr_tests_mi_malloc( std::size_t const size ) {
    namespace hooks = frsr::roaring::kernel_test::allocation_hooks;
    return hooks::may_allocate() ? hooks::note( mi_malloc( size ) ) : nullptr;
}
[[nodiscard]] inline void * frsr_tests_mi_malloc_aligned( std::size_t const size, std::size_t const alignment ) {
    namespace hooks = frsr::roaring::kernel_test::allocation_hooks;
    return hooks::may_allocate() ? hooks::note( mi_malloc_aligned( size, alignment ) ) : nullptr;
}
[[nodiscard]] inline void * frsr_tests_mi_heap_malloc( mi_heap_t * const heap, std::size_t const size ) {
    namespace hooks = frsr::roaring::kernel_test::allocation_hooks;
    return hooks::may_allocate() ? hooks::note( mi_heap_malloc( heap, size ) ) : nullptr;
}
[[nodiscard]] inline void * frsr_tests_mi_heap_malloc_aligned( mi_heap_t * const heap, std::size_t const size, std::size_t const alignment ) {
    namespace hooks = frsr::roaring::kernel_test::allocation_hooks;
    return hooks::may_allocate() ? hooks::note( mi_heap_malloc_aligned( heap, size, alignment ) ) : nullptr;
}
[[nodiscard]] inline void * frsr_tests_mi_new( std::size_t const size ) {
    namespace hooks = frsr::roaring::kernel_test::allocation_hooks;
    if ( !hooks::may_allocate() ) {
        throw std::bad_alloc{};
    }
    return hooks::note( mi_new( size ) );
}
[[nodiscard]] inline void * frsr_tests_mi_new_aligned( std::size_t const size, std::size_t const alignment ) {
    namespace hooks = frsr::roaring::kernel_test::allocation_hooks;
    if ( !hooks::may_allocate() ) {
        throw std::bad_alloc{};
    }
    return hooks::note( mi_new_aligned( size, alignment ) );
}
inline void frsr_tests_mi_free( void * const block ) noexcept {
    namespace hooks = frsr::roaring::kernel_test::allocation_hooks;
    if ( block != nullptr && hooks::freed != nullptr ) {
        hooks::freed( block );
    }
    mi_free( block );
}

// Function-like, so that only calls are redirected.
#define mi_malloc( ... )              frsr_tests_mi_malloc( __VA_ARGS__ )
#define mi_malloc_aligned( ... )      frsr_tests_mi_malloc_aligned( __VA_ARGS__ )
#define mi_heap_malloc( ... )         frsr_tests_mi_heap_malloc( __VA_ARGS__ )
#define mi_heap_malloc_aligned( ... ) frsr_tests_mi_heap_malloc_aligned( __VA_ARGS__ )
#define mi_new( ... )                 frsr_tests_mi_new( __VA_ARGS__ )
#define mi_new_aligned( ... )         frsr_tests_mi_new_aligned( __VA_ARGS__ )
#define mi_free( ... )                frsr_tests_mi_free( __VA_ARGS__ )
#endif // FRSR_TESTS_HOOK_MIMALLOC
