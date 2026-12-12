#pragma once

// Explicit instantiation definitions of the bitmaps that bitmap.hpp declares extern. Each translation unit of
// the library instantiates one of them, so that the library builds in parallel and a program links only the
// instantiations it uses.

#define FRSR_ROARING_DEFINES_LIBRARY_CONFIGURATION 1
#include <frsr/roaring/bitmap.hpp>
#include "bitmap_definitions.hpp"

// The container makers that take the run selection policy as a template argument, for both policies.
#define FRSR_ROARING_INSTANTIATE_MAKERS( POLICY, ... ) \
    template auto __VA_ARGS__::make_policy_container_from_sorted_vector<frsr::roaring::detail::POLICY>( \
        frsr::roaring::detail::small_array_values<low_type> &&, std::uint16_t ) -> handle_type; \
    template auto __VA_ARGS__::make_policy_container_from_sorted_values<frsr::roaring::detail::POLICY>( \
        std::span<low_type const>, std::uint16_t ) -> handle_type;

#define FRSR_ROARING_INSTANTIATE( KEY, COW, RUN_SELECTION ) \
    template class frsr::roaring::bitmap< \
        KEY, \
        frsr::roaring::default_container_set<KEY>, \
        frsr::roaring::detail::COW, \
        frsr::roaring::detail::RUN_SELECTION \
    >; \
    template auto frsr::roaring::bitmap< \
        KEY, \
        frsr::roaring::default_container_set<KEY>, \
        frsr::roaring::detail::COW, \
        frsr::roaring::detail::RUN_SELECTION \
    >::combine<frsr::roaring::detail::set_operation::bit_and, false>( bitmap const &, bitmap * ) -> bitmap &; \
    FRSR_ROARING_INSTANTIATE_MAKERS( run_selection_lazy, \
        frsr::roaring::bitmap<KEY, frsr::roaring::default_container_set<KEY>, frsr::roaring::detail::COW, frsr::roaring::detail::RUN_SELECTION> ) \
    FRSR_ROARING_INSTANTIATE_MAKERS( run_selection_eager, \
        frsr::roaring::bitmap<KEY, frsr::roaring::default_container_set<KEY>, frsr::roaring::detail::COW, frsr::roaring::detail::RUN_SELECTION> ) \
       template struct frsr::roaring::detail::interop_engine<         frsr::roaring::bitmap<             KEY,             frsr::roaring::default_container_set<KEY>,             frsr::roaring::detail::COW,             frsr::roaring::detail::RUN_SELECTION         >     >
