#include "chunk_tree_definitions.hpp"

// The chunk tables of the 64-bit bitmaps: a key wider than 16 bits is held in a tree, whatever the policy.
template class frsr::roaring::detail::chunk_tree<frsr::roaring::detail::container_handle<frsr::roaring::detail::default_layout<std::uint64_t>, frsr::roaring::detail::cow_value_semantics>>;
template class frsr::roaring::detail::chunk_tree<frsr::roaring::detail::container_handle<frsr::roaring::detail::default_layout<std::uint64_t>, frsr::roaring::detail::cow_atomic_refcount>>;
template class frsr::roaring::detail::chunk_tree<frsr::roaring::detail::container_handle<frsr::roaring::detail::default_layout<std::uint64_t>, frsr::roaring::detail::cow_unsynchronized_refcount>>;
