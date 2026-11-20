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

namespace frsr::roaring {

// What a lazy union step (bitmap::bulk_or_intermediate) does with an accumulator chunk that is not a bitset when
// the operand has the same chunk. `none` merges a run accumulator with the operand into runs; `bitset` turns the
// accumulator chunk into a bitset first and then ORs the operand into it in place, as CRoaring's
// roaring_bitmap_lazy_or_inplace does with its `bitsetconversion` argument, which pays when the accumulator keeps
// growing over many operands. Chunks that only one side has are never converted.
enum class lazy_union_conversion : std::uint8_t { none, bitset };

} // namespace frsr::roaring
