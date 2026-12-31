# roaring

Modern C++26 roaring bitmaps for Farseer.

## Status

This repository is the bootstrap of a from-scratch C++ roaring-bitmap implementation in `frsr::roaring`. The first slice intentionally focuses on:

- a clean standalone + embedded CMake shape,
- a generic `bitmap<Key>` API,
- public array + bitset containers,
- iterator/value-semantic operators,
- CRoaring-backed cross-check tests.

It is **not** yet a full CRoaring replacement. Run containers, deeper policy configurability, CoW, richer range adaptors, and the remaining consumer-specific low-level optimizations are planned follow-up work.

## Data-model reference

The current design follows the container model described in the Roaring bitmap literature, especially:

- **Daniel Lemire, Leonid Boytsov, Nathan Kurz — _Roaring Bitmaps: Efficient Compressed Bitmap Indexes_**
- **Daniel Lemire et al. — _CRoaring: A Fast Integer Set Library with Roaring Bitmaps_**

The library intentionally keeps those container types visible in the public API.

## Public container types

The current public container surface is:

- `frsr::roaring::array_container<Key>`
- `frsr::roaring::run_container<Key>`
- `frsr::roaring::bitset_container<Key>`
- `frsr::roaring::default_container_set<Key>`

Users can construct and manipulate these types directly today, and `bitmap<Key, ContainerSet>` accepts any `std::variant` composed from those public containers for the same `Key`.

For example, to instantiate a bitmap that only uses array + bitset containers:

```cpp
using array_bitset_set = std::variant<
    frsr::roaring::array_container<std::uint32_t>,
    frsr::roaring::bitset_container<std::uint32_t>
>;

frsr::roaring::bitmap<std::uint32_t, array_bitset_set> bitmap;
```

## Combining with plain data

A bitmap can be and-ed, or-ed, and-not-ed, xor-ed, tested for intersection, subset, superset and equality with key
spans and ranges, `std::bitset`, dynamic bit-sets, raw bit words and key intervals directly, without building
a temporary bitmap:

```cpp
frsr::roaring::bitmap<std::uint32_t> bitmap;
std::vector<std::uint32_t> keys{ 3, 70000, 70001 };

bitmap.and_with( keys );                                  // keep these keys
bitmap.or_with( frsr::roaring::bits_at( std::bitset<4096>{ 0xF0F0 }, 65536 ) );
bool any = bitmap.intersects( frsr::roaring::key_range::half_open( 100, 200 ) );
auto n = bitmap.cardinality_in_range( 0, 1000 );
```

A finished bitmap is also an operand through a view, and the complement of an operand through `!x` /
`complement_of( x )`, without a copy or a temporary:

```cpp
bitmap.and_with( keys );
bitmap &= !frsr::roaring::view_of( other );            // the keys of bitmap that other lacks
bitmap |= frsr::roaring::view_of( other );             // other is only read
bitmap -= frsr::roaring::complement_of( std::span<std::uint32_t const>{ keys } );
auto common = bitmap.and_cardinality( !frsr::roaring::key_range::closed( 5, 9 ) );
```

See [docs/interop.md](docs/interop.md).

## Walking a bitmap

`for_each( f )` calls `f( value )` for every value in ascending order. `iterate( f )` also stops as soon as `f` returns
false; Clang does not vectorize a loop with that exit, so on arrays it can take 2.6-2.9 times as long as `for_each()`.
`for_each_range( f )` calls `f( first, last )` for every longest range of consecutive values and cannot stop. It is much
faster than joining the values of `for_each()` when they lie in runs; on arrays it is about the same, and a callback that
only counts the ranges is up to 4 times slower there than counting over `for_each()` with Clang.

## Reading stored bitmaps

`portable_deserialize` and the readers of the frozen format check that nothing outside the given bytes is read. They do
not look at the values. A bitmap read from bytes of unknown origin has to pass `validate()` before anything else is
asked of it: that refuses values and runs that are out of order, runs that overlap, runs that touch and should have been
one, and counts that are not those of the values. See [docs/frozen-format.md](docs/frozen-format.md).

## Many operands at once

`or_many_in_place`, `xor_many_in_place` and `and_many_sorted_in_place` apply a whole list of bitmaps. Two more calls
take the union of a list without making it as a bitmap:

```cpp
bitmap const * const operands[]{ &a, &b, &c };
rows.andnot_many_in_place( operands );   // rows -= ( a | b | c )
rows.and_any_in_place( operands );       // rows &= ( a | b | c )
```

They look only at the chunks that `rows` holds, and leave a chunk as soon as nothing of it is left or all of it is
covered. For each chunk they apply the operands' containers one after the other or gather them in one block on the stack
first, whichever costs less. `bench/union_of_many_bench.cpp` compares them with subtracting one by one and with making
the union first.

## Exceptions

An operation that can allocate (`add`, `add_many`, the set operations and their `_with` forms, `optimize`, copying)
is declared `noexcept( detail::allocation_failure_terminates )`: in a build where a failed allocation is an exception
(the default) it is not `noexcept` and throws `std::bad_alloc`; in a build where an allocation cannot fail, or must end
the program, it is `noexcept`, which lets the caller's own operations be `noexcept` at no cost and takes the
unwinding paths out of the generated code. (The exception: a bitmap of value semantics that borrows its containers, from
a frozen image or by `borrowed_copy`, copies a container before the first change of it, and ends the program when that
copy cannot be allocated.) The policy is the allocator's, spelled `PSI_NOEXCEPT_EXCEPT_BADALLOC` when
psi::vm is in use (`noexcept` or empty); a build without it can define `FRSR_ROARING_NOEXCEPT_EXCEPT_BADALLOC` to
`noexcept` or to nothing. `add_many` and `remove_many` of a range of keys walk the caller's range and stay
non-`noexcept` unless the range is contiguous storage of keys; for the `_with` forms see [docs/interop.md](docs/interop.md).

What never allocates is always `noexcept`: `clear`, `swap`, moves, the destructor, the queries (`contains`,
`size`, `intersects`, `validate`, ...) and the interop queries against a `key_range`, bit words or a bit-set of up to
131072 bits.

When an allocation does throw, a bitmap stays valid. A materializing set operation never touches its operands. An
in-place set operation that fails part way (`|=`, `&=`, `-=`, `or_with`, `and_with`, `andnot_with`) leaves its left
side with the operation applied to part of it: a union still holds every key it held, an intersection or a difference
holds no key it did not hold. `or_many_in_place`, `andnot_many_in_place`, `and_any_in_place` and the operations that add
or remove a list of keys or a range do the same. An in-place `^=`, `xor_with` or `xor_many_in_place`, and a flip of a
range, leave the bitmap valid with unspecified contents. An operation that only changes the form of the containers
(`optimize` and its variants) leaves the keys as they were.

`add_closed_range` and `remove_closed_range` change a chunk's container only once every allocation its result needs has
succeeded (a range over several chunks can still stop between two of them). A change of the container's form that only
saves space, made on the side, is left out when it cannot be allocated, and the call succeeds; `optimize` and its
variants report that failure. With a container set of your own the conversion into its forms is not optional, and can
fail with the range applied.

## Copies

A copy of a bitmap shares its containers' payloads under a refcounted copy-on-write policy (`cow_atomic_refcount`,
`cow_unsynchronized_refcount`): it takes one count on each, and the first change of a container makes that one its
own. Under value semantics a copy copies everything.

A build can have copies share the chunk table as well (`FRSR_ROARING_TABLE_SHARING=1`, off by default; see the knobs
below). Then under a refcounted policy a copy of a bitmap whose keys are up to 32 bits wide shares the whole chunk table
with the bitmap it was copied from: it takes one count on the table and touches nothing else, and dropping it gives the
count back. The first call that changes either bitmap gives that bitmap a table of its own, which costs what copying the
table cost before (one allocation, and one count on each payload, which stays shared until it is written); a call that
would change nothing (`remove` of an absent key, `&=` with a superset, `-=` of a disjoint operand, an `optimize` that
converts nothing, ...) finds that out on the shared table and leaves it shared. A `|=` with a bitmap is, by default, the
exception: it makes the table its own whatever it adds (a `|=` with a view, keys or a range still asks first).
`is_unique()` tells whether another bitmap holds the table and `shares_storage_with( other )` whether two bitmaps hold
the same one. A table with room for only a few chunks is copied instead (see the knobs below), and so is the chunk table
of a bitmap of 64-bit keys; both copies share the payloads.

A call that changes nothing on a shared table leaves its containers as they are, where on a table of its own some such
calls re-encode a container they rewrite (an `&=` with a superset may turn a run into an array, for instance): the keys
are the same either way. `byte_size()` counts a shared table in full for each bitmap that holds it.

Copying a bitmap is a read of it: under the atomic policy any number of threads may copy a bitmap that others read, and
each copy is its holder's own to change.

### Shared handles

`frsr::roaring::shared_bitmap<Bitmap>` (`<frsr/roaring/shared_bitmap.hpp>`) is a counted handle to a bitmap of any
policy, for keeping many bitmaps that copies of a structure share (one per indexed value, say) without copying them:

```cpp
using bitmap = frsr::roaring::bitmap<std::uint32_t>;
frsr::roaring::shared_bitmap<bitmap> rows{ bitmap{ std::vector<std::uint32_t>{ 1, 5, 9 } } };

auto snapshot{ rows };                      // one count, whatever the bitmap holds
bool const removed{ snapshot.remove( 2 ) }; // 2 is absent: the bitmap stays shared, nothing is copied
bool const added{ rows.add( 70000 ) };      // copies the bitmap first: `snapshot` keeps what it held
{
    auto editor{ rows.edit() };             // anything else: the bitmap made the handle's own
    editor->add_closed_range( 100, 200 );
    editor->optimize();
}
bool const alone{ rows.is_unique() };
```

- A copy of a handle takes one count on the bitmap and shares it; a dropped handle gives the count back. The first change
  through a handle that shares its bitmap copies the bitmap first (as a copy of the bitmap would), unless the change
  would leave it as it is: `add` of a held key, `remove` of an absent one, `|=` with a subset (an empty operand, a
  handle that shares the same bitmap), `&=` with a superset, `-=` of a disjoint bitmap. A change that empties the handle
  (`&=` with an empty operand, `-=` / `^=` with a handle that shares the same bitmap) gives the bitmap up without
  copying it, as `clear()` does, and a handle that holds nothing takes the bitmap of the handle it is united or
  exclusive-ored with. An operand may be the handle's own bitmap.
- `edit()` makes the bitmap the handle's own and hands out an editor for any other change. While an editor is alive the
  handle is not copied, and the edit leaves no lazy fold unfinished.
- `get()`, `*` and `->` read the bitmap; `size()` and `empty()` read the cardinality the handle holds next to its
  pointer (a shared bitmap does not change, and a handle refreshes it when it changes its own); `container_count()`,
  `is_unique()` and `shares_storage_with()` tell about the bitmap and its sharing.
- The count is atomic, unless the bitmap's policy is `cow_unsynchronized_refcount` (one thread at a time): then threads
  may copy, read, change and drop handles that share a bitmap, each using its own handle objects.
- A change that copies the bitmap and fails to leaves the handle as it was, still sharing; past the copy the bitmap's own
  guarantees apply. A default-constructed or moved-from handle reads as an empty bitmap and allocates nothing.
- A handle is two words (the pointer and the cardinality), and copying one costs one count, whether the bitmap's chunk
  table is shared (above) or not.

### Sharing knobs

The parts of the sharing that trade one cost for another are compile-time knobs, all in
`include/frsr/roaring/table_sharing_policy.hpp`, set with macros (and CMake cache variables) of the names below. They
change the compiled bitmaps, so a program must be built with the values of the library it links (a mismatch fails to
link). None of them changes anything under value semantics, and with sharing off a refcounted bitmap compiles to what
it is without the sharing. The supported configurations are sharing off (the default), sharing on with the other
defaults, and sharing on with one knob set to another tested value (a small-table capacity of 0 or 16, a prefetch
distance of 8, a flag flipped); `tests/table_sharing_matrix.sh` builds and tests each, and any other combination does
not compile.

| knob | default | what it trades |
|---|---|---|
| `FRSR_ROARING_TABLE_SHARING` | 0 | 1: a copy shares the chunk table (above); 0: a copy copies the table and counts every payload |
| `FRSR_ROARING_TABLE_SHARING_SMALL_CAPACITY` | 4 | a table with room for at most this many chunks carries no count and is copied: for a table of a few chunks a copy costs less than the first change of a shared one, which pays for a table of its own out of line (0: share every table) |
| `FRSR_ROARING_TABLE_SHARING_UNION_CHECKS_FIRST` | 0 | 1: `a \|= b` on a shared table asks whether `b` adds anything and stays shared when it does not; costs a read of both bitmaps when it does add |
| `FRSR_ROARING_TABLE_SHARING_SUBTRACT_CHECKS_FIRST` | 1 | `a -= b` on a shared table asks whether they intersect (stopping at the first common key) and stays shared when they do not; 0 builds the difference aside, copying every container `a` keeps, and keeps it only when it lost keys |
| `FRSR_ROARING_TABLE_SHARING_KEY_LIST_CHECKS_FIRST` | 1 | `and_with` / `or_with` / `andnot_with` of keys, ranges and views on a shared table ask whether they change anything first; 0 makes the table the bitmap's own straight away |
| `FRSR_ROARING_TABLE_SHARING_OPTIMIZE_ASIDE` | 1 | `optimize()` / `optimize_keep_bitsets()` on a shared table run on a private copy that replaces the bitmap only when a container changed its kind; 0 makes the table the bitmap's own and runs in place |
| `FRSR_ROARING_TABLE_SHARING_PREFETCH_DISTANCE` | 0 | how far ahead the walks that write payload counts (the copy that gives a bitmap a table of its own, the release of a table's last holder) fetch those counts; under the atomic policy each count is taken with a locked instruction that waits for the fetches before it, and fetching ahead measured slower |

### Machinery switches

Some code in the library has no counterpart in the reference (CRoaring): vector kernels it does not have, a per-thread
ring of freed word blocks, allocator-specific placement. Each is behind a compile-time switch,
`FRSR_ROARING_ENABLE_<NAME>` (a macro, and a CMake cache variable of the same name), that defaults to on, but for
`FRSR_ROARING_ENABLE_BRANCHLESS_RUN_LOOKUP` ([below](#lookups-in-random-order)), which defaults to off.
`-DFRSR_ROARING_PLAIN=ON` turns them all off; a switch given a value next to it keeps that value. Two more pieces of
machinery have macros of their own and CMake switches here (`FRSR_ROARING_ENABLE_NODE_SCAN`: off defines
`FRSR_ROARING_PORTABLE_NODE_SCAN`, the portable chunk-key scans; `FRSR_ROARING_ENABLE_COUNT_PREFETCH`: off defines
`FRSR_ROARING_COUNT_PREFETCH_DISTANCE=0`). `include/frsr/roaring/machinery_switches.hpp` lists
the switches and what each one is. They change the compiled bitmaps, so a program has to be built with the values of
the library it links (a mismatch fails to link). `tests/machinery_switches_matrix.sh` builds and tests the plain build
and each switch alone on top of it.

### Lookups in random order

`contains( key )` searches a run container with a binary search that branches on every compare. For keys that come in
ascending order, or close to the previous one, the processor guesses those branches and the search is fast. For keys in
random order about every second guess is wrong, and the wrong guesses are most of the time of a lookup. A caller that knows
its keys come in random order can say so:

```cpp
using frsr::roaring::lookup_order;

bitmap.contains( key, lookup_order::random );
bitmap.contains_bulk( context, key, lookup_order::random );
```

A run container is then searched without a branch on a compare, so without wrong guesses. The answer is the same, and
lookups in array and bitset containers do not change. Pass the order as a constant: the compiler then makes the choice,
and the code of lookups without an order argument is what it would be without the option.

To change the lookups without an order argument (`contains( key )`, `contains_bulk( context, key )` and the frozen
view's `contains( key )`), build the library and the program with
`-DFRSR_ROARING_ENABLE_BRANCHLESS_RUN_LOOKUP=ON`. A caller can still name `lookup_order::ascending`. The frozen view has
no lookup that takes an order; it follows this switch only. The lookups the library makes itself, those of set
operations included, search as without the switch.

Nanoseconds for one `contains` of a 32-bit key on Zen 5, without an order / with `lookup_order::random`. "Independent"
lookups can overlap; each "dependent" one waits for the answer of the one before. All keys are in one chunk, about half
of them are present (Clang 23, `bench/run_lookup_bench.cpp`):

| keys | runs in the container | independent | dependent |
|---|---|---|---|
| random | 3 | 6.0 / 2.5 | 6.0 / 4.0 |
| random | 36 | 21.5 / 4.9 | 21.4 / 8.3 |
| random | 484 | 37.4 / 9.4 | 37.4 / 14.9 |
| ascending | 3 | 2.3 / 2.5 | 2.1 / 3.9 |
| ascending | 36 | 3.5 / 4.9 | 3.7 / 8.3 |
| ascending | 484 | 5.4 / 9.4 | 5.7 / 14.9 |

One chunk is the case with the largest gain. With random keys spread over 64 chunks, dependent lookups in containers of
3 runs and more gain less: they are 1.1 to 2 times as fast.

`lookup_order::random` loses, on Zen 5, where:

- the keys are in ascending order: a lookup can take about three times as long. Over 64 chunks it is faster in every case
  measured only from about 2000 runs a container; at about 500 runs some lookups gain and some lose.
- a run container holds a single run and the caller branches on the answer (`if ( bitmap.contains( key ) )`), all keys in
  one chunk: a lookup takes up to a fifth longer. Over many chunks, a dependent lookup in containers of a single run
  gains nothing.

Arrays and bitsets are searched the same way with either order.

## Compiled library

`bitmap` is split in two. The headers a program includes (`<frsr/roaring/bitmap.hpp>`) declare the class and
define only what has to inline into a caller: `contains`, `add`, `remove` of one key, the iterators, the size
queries and the thin templates that adapt a caller's range or operand. The set operations, conversions,
merges, range updates, optimization, serialization, the container kernels and the interop engine's
container-level members are defined in the library's own sources (`src/`, which is not installed): the library
(`frsr_roaring`, a static library) holds them compiled for every key width (`uint16_t`, `uint32_t`, `uint64_t`),
every copy-on-write policy (value, atomic refcount, unsynchronized refcount) and both run selection policies,
over the default container set. `bitmap.hpp` declares those instantiations `extern`. That set of 18 bitmaps is
closed: a bitmap of another key type, container set or policy has no definitions to link against. The library's
own tests and benchmarks that need one include `src/bitmap_definitions.hpp` through the private include directory
of their targets.

A program compiles the declarations and the inline fast paths and links `frsr::roaring`.

Operands that are not bitmaps work from outside the library, all of them from `bitmap.hpp` alone:
- a `key_range`, a `bit_words` of any word width, a contiguous range of `key_type` (also as `sorted_keys`), and a
  `typed_view` of a bitmap of the same instantiation (`view_of( bitmap )`, the operand to use for a bitmap other
  threads read: it writes nothing the bitmap owns) are applied by compiled members of the library;
- a `std::bitset`, a dynamic bit-set, a range of another integer type or one that is not contiguous, and
  `based_bits` are applied by the interop engine's walks, which are templates that the calling program
  instantiates over its operand type; they call the library for everything below the operand (combining and
  counting the containers of one chunk, rewriting the chunk table).

The library honours the toolchain's link-time optimization: set `CMAKE_INTERPROCEDURAL_OPTIMIZATION`
(or `-flto` / `-flto=thin` in the flags, with the matching archiver) for the library and for the programs that
link it, and calls into it inline across the boundary. The system linker of macOS then generates code at `-O2`; pass it
`-Wl,-mllvm,-O3` for the code an `-O3` build without link-time optimization gets.

The options that change the compiled code (`FRSR_ROARING_NO_SBO`, `FRSR_ROARING_COMBINE_STATS`,
`FRSR_ROARING_CHECK_BULK_CONTEXTS`, the allocation policy, psi::vm containers and file-mapped serialization, `FRSR_ROARING_HAS_MIMALLOC`, the table sharing
knobs, the machinery switches, `FRSR_ROARING_SPARE_WORD_BLOCKS`, `FRSR_ROARING_PAYLOAD_ALLOC_STATS` and
`FRSR_ROARING_TEST_SHARE_EVERY_TABLE`) must be the same in the library and in the program. A program built with
other settings fails to link instead of running mismatched code: the missing symbol is
`frsr::roaring::detail::library_configuration<...>::witness`.

`FRSR_ROARING_HAS_MIMALLOC` (1: the payloads come from mimalloc) follows `PSI_VM_HAS_MIMALLOC`, which psi::vm defines
for the targets that link it. The library links psi::vm only for file-mapped serialization, so a program that links a
psi::vm with mimalloc of its own sets the CMake cache variable `FRSR_ROARING_HAS_MIMALLOC` to 1 or 0, which gives
the library and everything that links it the same value.

## Design constraints

- Namespace: `frsr::roaring`
- Naming: `snake_case`
- CMake target: `frsr_roaring` with alias `frsr::roaring`
- License: MIT (`LICENSE`); CRoaring's notice for the parts ported from it is in `THIRD_PARTY_NOTICES.md`
- Primary development environment: embedded as `deps/roaring` inside `farseerdev/rama`

## Source reference markers

When an implementation detail is informed by CRoaring, code uses a breadcrumb comment like:

```cpp
// [croaring-ref] deps/croaring/src/...:<function-or-region>
```

These markers preserve review and porting context without claiming direct file mirroring.

## Build

As the top-level project, the library is built through the psi.build CMake modules of the
[psiha](https://github.com/psiha/build) repository, the same way the project it was written for builds its own code.
Clone `psiha/build` next to this checkout as `../psiha/build` (the headers of `psiha/vm`, `psiha/config_ex`, `psiha/err`
and `psiha/std_fix` are expected under `../psiha/` as well, and CRoaring under `../croaring` for the comparison target).

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFRSR_ROARING_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

The configurations are `Debug`, `Release` and `DevRelease` (Release with assertions on and debug information).
On Windows use clang-cl (`-DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl`); `cl.exe` is not supported.

To run the tests with mimalloc linked in, add `-DFRSR_ROARING_HAS_MIMALLOC=1` and mimalloc's include directory to
`CMAKE_CXX_FLAGS`, its library to the link, and configure with `-DFRSR_ROARING_TEST_ALLOCATION_HOOKS=ON` (the default when
benchmarks are not built). The hooks route the library's mimalloc calls through the tests, which count allocations and
make them fail; `.github/workflows/ci.yml` has the lanes.

What the top-level build sets, for the library, the tests, the benchmarks and the CRoaring comparison target alike:

- the linker: lld with Clang, the default linker with GCC and on macOS; unused sections are dropped and identical functions
  merged;
- `-std=gnu++2c`, hidden symbol visibility, and psi.build's warning set;
- `-O3` with the vectorizers in Release and DevRelease, and `-fno-rtti` in Release;
- link-time optimization in Release and DevRelease: full on non-Windows Release, thin elsewhere; with GCC `-flto` with fat
  objects. `-DFRSR_ROARING_NO_LTO=ON` turns it off, and CRoaring follows;
- the target CPU on x86-64, `-march=skylake -mtune=znver5`, which covers the AVX2 and popcount instructions the headers
  choose their kernels by; elsewhere the compiler's default;
- the allocation policy `PSI_MALLOC_OVERCOMMIT_POLICY=Disabled`: a failed allocation throws `std::bad_alloc`, which the tests rely
  on. `Full` (allocation assumed not to fail) makes the operations that allocate `noexcept` and a failed allocation end the
  program; the tests that make allocations fail on purpose do not run under it;
- CRoaring without its exceptions interface and with link-time optimization on.

Fast-math is left off (the Jaccard index of two empty bitmaps is NaN, and the tests check it), and so is
`-fno-threadsafe-statics` (the library has function-local statics that need the compiler's thread-safe initialisation).

`-DFRSR_ROARING_USE_PSI_BUILD=OFF` configures without psi.build and with the toolchain's own defaults. When another project
adds this one with `add_subdirectory`, psi.build is not included again and no global option is set: the parent's settings
apply, and `frsr::roaring` only requires `-mavx2 -mpopcnt` of its consumers, as the headers select their kernels by them.
