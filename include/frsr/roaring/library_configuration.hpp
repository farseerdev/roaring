#pragma once

// The options that change the code of a bitmap member (the small-buffer containers, the combine statistics, the
// allocation failure policy, psi::vm containers, file-mapped serialization, the allocator of the payloads, the table
// sharing knobs, the machinery switches, the values of tuning.hpp and of the test builds that have macros, and the
// check of the bulk contexts) are visible to the library only when it is compiled. A program that sets any of them
// differently from the library it links would run instantiations laid out and behaving otherwise than it expects; the
// program therefore refers to a symbol that only a library built with the same settings defines, and fails to link
// against any other.

#include <frsr/roaring/allocation_policy.hpp>
#include <frsr/roaring/container_handle.hpp>   // FRSR_ROARING_HAS_MIMALLOC, FRSR_ROARING_PAYLOAD_ALLOC_STATS
#include <frsr/roaring/hw_info.hpp>
#include <frsr/roaring/machinery_switches.hpp>
#include <frsr/roaring/table_sharing_policy.hpp>
#include <frsr/roaring/tuning.hpp>

#ifndef FRSR_ROARING_COMBINE_STATS
#   define FRSR_ROARING_COMBINE_STATS 0
#endif
#ifndef FRSR_ROARING_CHECK_BULK_CONTEXTS
#   define FRSR_ROARING_CHECK_BULK_CONTEXTS 0
#endif

namespace frsr::roaring::detail {

template <bool SmallBuffers, bool CombineStats, bool AllocationFailureTerminates, bool PsiVm, bool VmSerialization, std::uint64_t TableSharing, std::uint32_t Machinery, std::uint64_t PayloadsAndTuning, bool CheckBulkContexts>
struct library_configuration {
    static int const witness;
};

#ifdef FRSR_ROARING_HAS_PSI_VM
inline constexpr bool configured_psi_vm{ true };
#else
inline constexpr bool configured_psi_vm{ false };
#endif

#ifdef FRSR_ROARING_ENABLE_VM_VECTOR_SERIALIZATION
inline constexpr bool configured_vm_serialization{ true };
#else
inline constexpr bool configured_vm_serialization{ false };
#endif

// What the inline code of a program and the library have to agree on besides: who allocates and frees the payloads, how
// many word blocks a thread keeps (the size of an object both use), and the macros that change the code of either.
inline constexpr std::uint64_t configured_payloads_and_tuning{
      ( std::uint64_t{ FRSR_ROARING_HAS_MIMALLOC         != 0 ? 1U : 0U } << 0U )
    | ( std::uint64_t{ FRSR_ROARING_PAYLOAD_ALLOC_STATS  != 0 ? 1U : 0U } << 1U )
#if FRSR_ROARING_TEST_SHARE_EVERY_TABLE
    | ( std::uint64_t{ 1U } << 2U )
#endif
#ifdef FRSR_ROARING_PORTABLE_NODE_SCAN
    | ( std::uint64_t{ 1U } << 3U )
#endif
    | ( std::uint64_t{ FRSR_ROARING_X86_V4              != 0 ? 1U : 0U } << 4U )
    | ( std::uint64_t{ count_prefetch_distance } <<  8U )
    | ( std::uint64_t{ spare_word_blocks       } << 32U )
};

#define FRSR_ROARING_LIBRARY_CONFIGURATION_ARGUMENTS \
    !FRSR_ROARING_NO_SBO, FRSR_ROARING_COMBINE_STATS != 0, ::frsr::roaring::detail::allocation_failure_terminates, \
    ::frsr::roaring::detail::configured_psi_vm, ::frsr::roaring::detail::configured_vm_serialization, \
    ::frsr::roaring::detail::table_sharing_policy::signature, ::frsr::roaring::detail::machinery_switches::signature, \
    ::frsr::roaring::detail::configured_payloads_and_tuning, FRSR_ROARING_CHECK_BULK_CONTEXTS != 0

using this_library_configuration = library_configuration<FRSR_ROARING_LIBRARY_CONFIGURATION_ARGUMENTS>;

#ifndef FRSR_ROARING_DEFINES_LIBRARY_CONFIGURATION
#if __has_cpp_attribute( gnu::retain )
[[ gnu::retain ]]   // an ELF linker that drops unused sections would drop this one, and the reference with it
#endif
[[ gnu::used ]] inline int const * const library_configuration_witness{ &this_library_configuration::witness };
#endif

} // namespace frsr::roaring::detail
