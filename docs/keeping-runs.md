# Keeping runs under subtraction

`bitmap.subtract_keeping_runs( other )`, `remove_many*` and `remove_closed_range` leave a run chunk that loses values a
run chunk whenever that is its smallest form. They settle through one rule (`choose_run_container_kind`):

| form | serialized size |
|---|---|
| runs | `4 * runs + 2` bytes (four bytes per run, plus the two-byte run count) |
| array | `2 * cardinality` bytes |
| bitset | 8192 bytes, a candidate only from the array/bitset threshold on |

The smallest wins and runs keep a tie with the array, as in CRoaring's `convert_run_to_efficient_container`. A
result that is one run after a cut stays one run; a run chunk holed by a few thousand values still has fewer runs than
values and stays runs; only when the holes outnumber what a run saves does it become an array or a bitset.

The point is what happens next. A bitmap that is mostly long runs (ids allocated in blocks, ranges of dates, whole
sub-trees of a hierarchy) and loses values in batches stays small.

`bitmap -= other` and `a - b` do what CRoaring does instead: a run chunk that an array is taken out of becomes an array
up to the array limit and a bitset above it. That is the faster choice when time matters more than size. CRoaring does
not decide again after `roaring_bitmap_andnot_inplace`; its users call `roaring_bitmap_run_optimize` to get the smallest
form back, which looks at every container of the bitmap again.

## What is measured

`bench/bitmap_bench.cpp` has two families.

* **Single chunk** (`RunAndNot*`, `AndAfterRunAndNot`, `AndInplaceAfterRunAndNot`): the one-run chunk `[0, 59999]`
  minus an array, a run and a bitset (residues of one stretch, three stretches, nine values, a dense one, and a
  bitset that does not overlap), as `-=` on a copy that shares the runs, as the materialized difference, and followed by
  `&` and `&=` with a run covering half the receiver.
* **End to end** (`KeepRuns*`): a bitmap of about a million ids, mostly long runs over 64 chunks, plus eight
  bitset chunks and sixteen array chunks, goes through four rounds of batch deletion. A round's sorted doomed set is
  scattered singles (12 000 ids), whole sub-ranges (100 ranges of 200 to 1500 ids), bitset-dense chunks (six chunks at
  55%), or those in turn (`mixed`). The rounds are `-=` only (`KeepRunsRemove`), `-=` then `&=` a run-heavy filter
  (`KeepRunsRemoveAnd`), `-=` then the intersection of the bitmap with four run-heavy filters
  (`KeepRunsRemoveAndMany`; CRoaring has no n-ary intersection, so its arm is `and` then three `and_inplace`), and
  `remove_many` of the sorted doomed ids (`KeepRunsRemoveMany`). Every timed run starts from a copy of the bitmap in
  every arm. The names that end in `KeepingRuns` are the same rounds with `subtract_keeping_runs()` for `-=`. The portable
  serialized size of the final bitmap is printed once per entry as a `#bytes` line.

Arms of the end-to-end bands: `frsr-rc-lazy` (the library as shipped), `cpp-cow` (CRoaring, nothing between the
deletion and the intersection) and `cpp-cow-opt` (CRoaring with `roaring_bitmap_run_optimize` after each deletion,
the best a CRoaring user can do to keep the result small).

`bench/tools/keep_runs_report.py <outputs>` prints the table below from the bench output (`--markdown`), and with
`--check` is the regression gate: every band is expected at or below 1.05x each CRoaring arm, unless the tool lists a
ceiling for it. `bench/tools/band_ratios.py` pairs these bands with the plain CRoaring arm like every other band
(`band_ratios.py <output> frsr-rc-lazy cpp-cow-opt` pairs the end-to-end ones with the `run_optimize` arm).

## Numbers

Linux, a virtual machine with four AMD Zen 4 cores, clang 23 and g++ 16, Release, `FRSR_ROARING_NO_SBO=1`,
`-falign-functions=64`, CRoaring 5.3.0. One process per arm, pinned to a core under SCHED_FIFO, minimum of five runs; four
builds (clang and g++, glibc and mimalloc). Times are the clang/glibc build in microseconds for the whole four rounds; the
ratio columns give the range over the four builds; below 1.0 is faster than CRoaring.

| rounds of | doomed ids | frsr us | CRoaring us | CRoaring + run_optimize us | frsr / CRoaring | frsr / CRoaring + run_optimize | frsr bytes | CRoaring bytes | CRoaring + run_optimize bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `-=` | singles | 85 | 96 | 1121 | 0.89-1.00 | 0.06-0.08 | 635,934 | 635,934 | 245,989 |
| `-=` | ranges | 18 | 29 | 54 | 0.53-0.75 | 0.24-0.33 | 115,517 | 115,517 | 115,517 |
| `-=` | dense chunks | 11 | 14 | 64 | 0.77-0.89 | 0.12-0.20 | 244,825 | 244,825 | 244,825 |
| `-=` | mixed | 38 | 58 | 189 | 0.67-0.82 | 0.18-0.23 | 636,878 | 636,878 | 184,223 |
| `subtract_keeping_runs()` | singles | 299 | 96 | 1121 | 3.01-3.74 | 0.23-0.27 | 245,989 | 635,934 | 245,989 |
| `subtract_keeping_runs()` | ranges | 19 | 29 | 54 | 0.58-0.70 | 0.24-0.34 | 115,517 | 115,517 | 115,517 |
| `subtract_keeping_runs()` | dense chunks | 11 | 14 | 64 | 0.77-0.86 | 0.12-0.18 | 244,825 | 244,825 | 244,825 |
| `subtract_keeping_runs()` | mixed | 41 | 58 | 189 | 0.71-0.88 | 0.19-0.22 | 184,223 | 636,878 | 184,223 |
| `remove_many` of the sorted ids | singles | 326 | 1438 | 1316 | 0.23-0.29 | 0.24-0.28 | 245,989 | 245,989 | 245,989 |
| `remove_many` of the sorted ids | ranges | 357 | 1898 | 1897 | 0.14-0.19 | 0.13-0.20 | 115,517 | 115,517 | 115,517 |
| `remove_many` of the sorted ids | dense chunks | 760 | 9449 | 9342 | 0.05-0.08 | 0.06-0.08 | 244,825 | 306,695 | 244,825 |
| `remove_many` of the sorted ids | mixed | 428 | 3994 | 3906 | 0.08-0.11 | 0.08-0.11 | 184,223 | 193,557 | 184,223 |
| `-=`, `&=` a filter | singles | 119 | 208 | 1250 | 0.57-0.71 | 0.10-0.10 | 617,234 | 617,234 | 171,843 |
| `-=`, `&=` a filter | ranges | 62 | 133 | 162 | 0.39-0.49 | 0.34-0.38 | 95,915 | 95,915 | 95,915 |
| `-=`, `&=` a filter | dense chunks | 72 | 193 | 234 | 0.32-0.40 | 0.27-0.31 | 187,225 | 187,225 | 187,225 |
| `-=`, `&=` a filter | mixed | 81 | 236 | 395 | 0.34-0.52 | 0.20-0.24 | 602,872 | 602,872 | 142,301 |
| `subtract_keeping_runs()`, `&=` a filter | singles | 409 | 208 | 1250 | 1.87-2.29 | 0.30-0.33 | 171,843 | 617,234 | 171,843 |
| `subtract_keeping_runs()`, `&=` a filter | ranges | 61 | 133 | 162 | 0.39-0.49 | 0.34-0.38 | 95,915 | 95,915 | 95,915 |
| `subtract_keeping_runs()`, `&=` a filter | dense chunks | 70 | 193 | 234 | 0.33-0.39 | 0.27-0.30 | 187,225 | 187,225 | 187,225 |
| `subtract_keeping_runs()`, `&=` a filter | mixed | 126 | 236 | 395 | 0.53-0.64 | 0.28-0.32 | 142,301 | 602,872 | 142,301 |
| `-=`, and-many of four filters | singles | 449 | 688 | 2196 | 0.65-0.76 | 0.20-0.20 | 635,934 | 635,934 | 245,989 |
| `-=`, and-many of four filters | ranges | 169 | 499 | 514 | 0.32-0.40 | 0.32-0.36 | 115,517 | 115,517 | 115,517 |
| `-=`, and-many of four filters | dense chunks | 267 | 673 | 723 | 0.40-0.52 | 0.37-0.46 | 244,825 | 244,825 | 244,825 |
| `-=`, and-many of four filters | mixed | 421 | 747 | 977 | 0.56-0.72 | 0.43-0.50 | 636,878 | 636,878 | 184,223 |
| `subtract_keeping_runs()`, and-many of four filters | singles | 828 | 688 | 2196 | 1.20-1.41 | 0.35-0.38 | 245,989 | 635,934 | 245,989 |
| `subtract_keeping_runs()`, and-many of four filters | ranges | 171 | 499 | 514 | 0.32-0.41 | 0.32-0.37 | 115,517 | 115,517 | 115,517 |
| `subtract_keeping_runs()`, and-many of four filters | dense chunks | 266 | 673 | 723 | 0.40-0.52 | 0.37-0.45 | 244,825 | 244,825 | 244,825 |
| `subtract_keeping_runs()`, and-many of four filters | mixed | 386 | 747 | 977 | 0.52-0.61 | 0.39-0.40 | 184,223 | 636,878 | 184,223 |

What it shows:

* `-=` takes 0.5x to 1.0x the time of CRoaring and leaves the same bytes. With a `&=` or an intersection with four filters
  after each deletion it takes 0.3x to 0.8x.
* `remove_many` of the sorted ids takes 0.05x to 0.29x the time of CRoaring's `roaring_bitmap_remove_many`, and ends at the
  same bytes or fewer (dense chunks: 245 KB against 307 KB). It cuts a run chunk in one merge pass over the runs and the
  sorted values, clears the bits of a bitset chunk in one pass and compacts an array chunk in one pass.
* `subtract_keeping_runs()` ends at exactly the size CRoaring reaches after `run_optimize`, with no extra pass. Where the
  deletion leaves holes in run chunks (`singles`, `mixed`) that is 2.6x to 4.2x smaller than what `-=` and CRoaring leave.
  Against CRoaring that calls `run_optimize` after each deletion to stay that small the rounds take 0.12x to 0.45x the time.
* Against plain CRoaring `subtract_keeping_runs()` is slower only with scattered singles (see below).

## Bands above 1.0x CRoaring

* `subtract_keeping_runs()` with scattered singles: 3.0x to 3.7x the time of plain CRoaring, 1.9x to 2.3x with a `&=` after
  each deletion and 1.2x to 1.4x with four filters. The time buys the smaller form. In CRoaring, and with `-=` here, a run
  chunk that holds more values than an array can is expanded to a bitset and an array operand is cleared from it bit by
  bit (`run_array_container_andnot`), which costs the same whatever the number of runs; every later round on that chunk is
  a bitset minus an array. With the runs kept (a chunk of 190 runs takes 762 bytes, a bitset 8 KB) each round is one merge
  of the runs with the doomed values.
  That merge (`difference_run_values()`) tests the end of a run first: a run that ends before the next value is kept
  after this one comparison, which is what most runs take when there are many runs and few values. Values that lie in
  the gap before a run are skipped with a galloping search, so only values inside a run go through the steps that cut
  it, and the runs past the last value are copied in one piece. Each value inside a run writes the piece before it and
  counts it only if it is not empty: whether two values are neighbours cannot be predicted when many of them lie in
  one run. `RunManySmallSubtractionsKeepingRuns` times many runs minus few values, and
  `RunAndNotInplaceKeepingRuns/run_array/values_in_gaps=4000` few runs minus many values between them.
* Under 0.1 us per operation, `RunAndNot*` of a run minus a run (`run_run/one_cut`) and a few single-chunk bitset
  residues sit at 1.0x to 1.3x; at that size a few nanoseconds of timer and loop overhead move the ratio.

Running one entry: `frsr_roaring_bench --exact --filter "kernel/frsr-rc-lazyKeepRunsRemove/mixed"`; `--list` shows
every entry.
