#pragma once

#include <frsr/roaring/machinery_switches.hpp>

#include <cstdint>

// The order argument of a lookup the library makes itself, written after the value: contains( value FRSR_ROARING_ASCENDING_ARGUMENT ).
// Nothing where the ordinary search is the default, so that such a lookup is a plain call. (A function that only forwards the call
// changes what GCC inlines in its callers.)
#if FRSR_ROARING_ENABLE_BRANCHLESS_RUN_LOOKUP
#   define FRSR_ROARING_ASCENDING_ARGUMENT , ::frsr::roaring::lookup_order::ascending
#else
#   define FRSR_ROARING_ASCENDING_ARGUMENT
#endif

namespace frsr::roaring {

// The order in which a caller looks its keys up: contains( key, order ) and contains_bulk( context, key, order ). The answer
// is the same for every order; only the search in a run container differs.
//
//   ascending   a binary search that branches on each compare, as the reference has it. The branches go the same way for a key
//               near the previous one, so the processor guesses them and continues with the next lookup early.
//   random      a search without a branch on a compare, so without wrong guesses; the other search loses the time of a wrong
//               guess on about every second compare when the keys come in random order.
//
// Pass a constant: the choice is then made by the compiler. contains( key ), contains_bulk( context, key ) and the frozen
// view's contains( key ) take default_lookup_order; the lookups the library makes itself are always ascending.
enum class lookup_order : std::uint8_t { ascending, random };

inline constexpr lookup_order default_lookup_order{ FRSR_ROARING_ENABLE_BRANCHLESS_RUN_LOOKUP != 0 ? lookup_order::random : lookup_order::ascending };

} // namespace frsr::roaring
