#include "container_handle_definitions.hpp"

// The mutators of the containers of the library's bitmaps: every key width and copy-on-write policy.
namespace frsr::roaring::detail {
template class array_ref<default_layout<std::uint16_t>, cow_value_semantics>;
template class array_ref<default_layout<std::uint16_t>, cow_atomic_refcount>;
template class array_ref<default_layout<std::uint16_t>, cow_unsynchronized_refcount>;
template class array_ref<default_layout<std::uint32_t>, cow_value_semantics>;
template class array_ref<default_layout<std::uint32_t>, cow_atomic_refcount>;
template class array_ref<default_layout<std::uint32_t>, cow_unsynchronized_refcount>;
template class array_ref<default_layout<std::uint64_t>, cow_value_semantics>;
template class array_ref<default_layout<std::uint64_t>, cow_atomic_refcount>;
template class array_ref<default_layout<std::uint64_t>, cow_unsynchronized_refcount>;
template class run_ref<default_layout<std::uint16_t>, cow_value_semantics>;
template class run_ref<default_layout<std::uint16_t>, cow_atomic_refcount>;
template class run_ref<default_layout<std::uint16_t>, cow_unsynchronized_refcount>;
template class run_ref<default_layout<std::uint32_t>, cow_value_semantics>;
template class run_ref<default_layout<std::uint32_t>, cow_atomic_refcount>;
template class run_ref<default_layout<std::uint32_t>, cow_unsynchronized_refcount>;
template class run_ref<default_layout<std::uint64_t>, cow_value_semantics>;
template class run_ref<default_layout<std::uint64_t>, cow_atomic_refcount>;
template class run_ref<default_layout<std::uint64_t>, cow_unsynchronized_refcount>;
}
