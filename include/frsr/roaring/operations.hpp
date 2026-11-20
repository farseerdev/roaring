#pragma once

#include <cstdint>

namespace frsr::roaring::detail {

enum class range_operation : std::uint8_t { add, remove, flip };
enum class set_operation : std::uint8_t { bit_or, bit_and, bit_andnot, bit_xor };

// The form a run container takes when an array is taken out of it: the one the reference gives (an array up to
// the array limit, a bitset above it that falls back to an array once it is small enough) or runs, kept while
// that is the smallest form.
enum class difference_form : std::uint8_t { reference, keep_runs };

} // namespace frsr::roaring::detail
