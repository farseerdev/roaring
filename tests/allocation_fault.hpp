#pragma once

// Allocation failures on demand for tests. The binary's global operator new (tests/cow_semantics.cpp), and in a
// build with mimalloc linked in the hooks of allocation_hooks.hpp, consult this: while a thread is armed, every
// `period`-th allocation of that thread fails. Disarmed (the default) it costs one thread-local load.
//
// Under ThreadSanitizer the global operators are the runtime's own, defined as one object of its static
// archive, so replacing any of them is a link error (multiple definition); nothing is injected there:
// FRSR_TESTS_COUNT_ALLOCATIONS is 0 and tests that need failures skip. Those tests are single-threaded, so
// the skip loses no race coverage; the failure paths run under AddressSanitizer and the plain builds.

#include <cstdint>

#if defined( __SANITIZE_THREAD__ )
#   define FRSR_TESTS_COUNT_ALLOCATIONS 0
#elif defined( __has_feature )
#   if __has_feature( thread_sanitizer )
#       define FRSR_TESTS_COUNT_ALLOCATIONS 0
#   endif
#endif
#ifndef FRSR_TESTS_COUNT_ALLOCATIONS
#   define FRSR_TESTS_COUNT_ALLOCATIONS 1
#endif

#if FRSR_TESTS_COUNT_ALLOCATIONS && ( FRSR_ROARING_HAS_MIMALLOC || PSI_VM_HAS_MIMALLOC ) && !FRSR_ROARING_TEST_ALLOCATION_HOOKS
#   error "With mimalloc linked in the tests see no allocation without FRSR_ROARING_TEST_ALLOCATION_HOOKS: configure with it ON."
#endif

namespace frsr::roaring::kernel_test::alloc_fault {

inline thread_local std::uint32_t period { 0 };
inline thread_local std::uint32_t counter{ 0 };
// Called by every allocation of the thread while set: lets a test pause a thread at an allocation.
inline thread_local void ( *on_allocate )() { nullptr };

[[nodiscard]] inline bool should_fail() noexcept { return period != 0 && ++counter % period == 0; }

struct armed {
    explicit armed( std::uint32_t const every ) noexcept { period = every; }
    armed( armed const & ) = delete;
    ~armed() { period = 0; }
};

} // namespace frsr::roaring::kernel_test::alloc_fault
