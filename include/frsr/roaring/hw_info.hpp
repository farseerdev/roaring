#pragma once

#include <frsr/roaring/machinery_switches.hpp>
#include <frsr/roaring/operations.hpp>

#include <cstddef>
#include <cstdint>

// Starts a hot, branch-heavy loop on a cache-line boundary. On Zen the same loop body runs up to 20%
// apart depending on where it lands relative to the branch predictor's fetch blocks, so its placement
// is pinned instead of depending on whatever precedes it.
#if defined( __clang__ ) && defined( __has_cpp_attribute )
#   if __has_cpp_attribute( clang::code_align )
#       define FRSR_ROARING_LOOP_ALIGN [[ clang::code_align( 64 ) ]]
#   endif
#endif
#ifndef FRSR_ROARING_LOOP_ALIGN
#   define FRSR_ROARING_LOOP_ALIGN
#endif

namespace frsr::roaring::detail {

// Compile-time SIMD characteristics of the build target. The bitset word kernels
// size their portable wide-vector tiles from these constants — one kernel, no
// per-ISA duplication: the compiler lowers a wide gnu-vector op to that many native
// instructions (AVX2 vpor, AVX-512 vpord, NEON orr). Try the portable
// route first; add a target-specific path only where it measurably wins.
struct hw_info {
    static constexpr std::size_t simd_register_bytes{
#if defined( __AVX512F__ )
        64
#elif defined( __AVX2__ )
        32
#elif defined( __SSE2__ ) || defined( _M_X64 ) || defined( __aarch64__ ) || defined( __ARM_NEON )
        16
#else
        8
#endif
    };
    static constexpr std::size_t simd_register_count{
#if defined( __aarch64__ ) || defined( __ARM_NEON ) || defined( __AVX512F__ )
        32
#else
        16
#endif
    };
    // Native SIMD vectors processed per kernel tile. Half the register file keeps a
    // pure-bitwise tile (result + addressing) resident without spilling on x86 (the
    // op takes a memory operand, ~1 reg/lane) and ARM (orr needs both operands in
    // registers, ~2 regs/lane); capped at 8 — CRoaring's hand-tuned unroll — past
    // which the 8 KB block is bandwidth-bound and extra unrolling stops paying.
    static constexpr std::size_t kernel_tile_vectors{ ( simd_register_count / 2U < 8U ) ? simd_register_count / 2U : 8U };
    static constexpr std::size_t bitset_tile_words{ simd_register_bytes * kernel_tile_vectors / sizeof( std::uint64_t ) };
};

// Wide gnu-vector of uint64 spanning one kernel tile (kernel_tile_vectors native
// SIMD registers). aligned(1) → unaligned access (the 8 KB block is only 16-byte
// aligned, like CRoaring's lddqu); may_alias → safe to reach through a uint64 array.
typedef std::uint64_t bitset_word_tile
    __attribute__(( vector_size( hw_info::bitset_tile_words * sizeof( std::uint64_t ) ), aligned( 1 ), may_alias ));

// A horizontal add over a gnu vector. Clang has it as a builtin; GCC has not, so it is written out there.
template <typename V>
[[nodiscard]] inline std::uint64_t vector_reduce_add( V const v ) noexcept {
#if defined( __has_builtin ) && __has_builtin( __builtin_reduce_add )
    return static_cast<std::uint64_t>( __builtin_reduce_add( v ) );
#else
    std::uint64_t sum{ 0 };
    for ( std::size_t lane{ 0 }; lane < sizeof( V ) / sizeof( v[ 0 ] ); ++lane ) {
        sum += static_cast<std::uint64_t>( v[ lane ] );
    }
    return sum;
#endif
}

// The smallest lane, widened to 64 bits.
template <typename V>
[[nodiscard]] inline std::uint64_t vector_reduce_min( V const v ) noexcept {
#if defined( __has_builtin ) && __has_builtin( __builtin_reduce_min )
    return static_cast<std::uint64_t>( __builtin_reduce_min( v ) );
#else
    auto least{ v[ 0 ] };
    for ( std::size_t lane{ 1 }; lane < sizeof( V ) / sizeof( v[ 0 ] ); ++lane ) {
        least = v[ lane ] < least ? v[ lane ] : least;
    }
    return static_cast<std::uint64_t>( least );
#endif
}

// ---- x86 runtime dispatch (function multi-versioning) ----------------------
// The shipped baselines are AVX-512-less (-march=skylake class) while current
// server silicon has AVX-512 incl. VPOPCNTDQ/VBMI2, which roughly halves the 8 KB
// bitset word loops (512-bit ops + native vector popcount) and enables the
// 32-lane bitonic array merge and the compress-store decoders — CRoaring
// runtime-dispatches the same kernels. clang does not allow target attributes on
// templates, so the dispatchable kernels are plain functions over raw spans; the
// templated entry points funnel into them when the CPU qualifies.
//
// ⚠ Site selection is MEASURED, not uniform (bisected on an AVX-512 x86 server,
// 2026-07-19): dispatching the in-place bitset combine — which inlines into the
// merge-walk spine — regressed the bitset-heavy workload ~4% in context despite
// winning its microbench (outlining cost inside the spine), and the
// repair_cardinality popcount dispatch measured neutral-to-negative. Don't add
// sites without an in-context full-scale A/B.
//
// The kernels are standard Intel intrinsics behind GNU target attributes, so GCC
// carries them too. Its shuffle intrinsics type their control operand as
// _MM_PERM_ENUM where clang takes a plain int, which is why those four call sites
// name the enum; clang declares it as well.
// A build that defines FRSR_ROARING_X86_V4 to 0 has none of these kernels: that is how the ones for CPUs without
// AVX-512 are tested on a CPU that has it.
#ifndef FRSR_ROARING_X86_V4
#   if ( defined( __x86_64__ ) || defined( _M_X64 ) ) && ( defined( __clang__ ) || defined( __GNUC__ ) )
#       define FRSR_ROARING_X86_V4 1
#   else
#       define FRSR_ROARING_X86_V4 0
#   endif
#endif

#if FRSR_ROARING_X86_V4

// The tier is x86-64-v4 (AVX-512 F/BW/DQ/CD/VL, with the BMI1 and BMI2 of that
// level) PLUS VPOPCNTDQ and VBMI2: the vector popcount and the 16-bit
// compress/expand are where the wins are, and every AVX-512 CPU still in service
// that matters (Ice Lake+, Zen 4+) has both.
#define FRSR_ROARING_X86_V4_TARGET "avx512f,avx512bw,avx512dq,avx512cd,avx512vl,avx512vpopcntdq,avx512vbmi2,bmi,bmi2"

// Attribute set of a dispatched kernel: compiled for the tier, kept out of line so
// the tier's code never leaks into the baseline caller. Its helpers take
// FRSR_ROARING_X86_V4_HELPER instead: same target, forced inline — a helper with a
// target attribute is otherwise a real call per use (measured: the bitonic
// compare-exchange helpers ran as separate functions, 60% of the union kernel).
#   define FRSR_ROARING_X86_V4_KERNEL [[ using gnu: target( FRSR_ROARING_X86_V4_TARGET ), noinline, hot ]]
#   define FRSR_ROARING_X86_V4_HELPER [[ using gnu: target( FRSR_ROARING_X86_V4_TARGET ), always_inline ]]

// Detection is hand-rolled cpuid/xgetbv (GNU inline asm — works under clang-cl
// too, where __builtin_cpu_supports lacks its libgcc-style runtime).
[[nodiscard]] inline bool have_x86_v4() noexcept {
    static bool const value{ []() noexcept {
        std::uint32_t eax, ebx, ecx, edx;
        __asm__ volatile ( "cpuid" : "=a"( eax ), "=b"( ebx ), "=c"( ecx ), "=d"( edx ) : "a"( 1U ), "c"( 0U ) );
        if ( !( ecx & ( 1U << 27 ) ) ) { return false; }  // OSXSAVE
        std::uint32_t xlo, xhi;
        __asm__ volatile ( "xgetbv" : "=a"( xlo ), "=d"( xhi ) : "c"( 0U ) );
        if ( ( xlo & 0xE6U ) != 0xE6U ) { return false; }  // XMM+YMM+opmask+ZMM state enabled by the OS
        __asm__ volatile ( "cpuid" : "=a"( eax ), "=b"( ebx ), "=c"( ecx ), "=d"( edx ) : "a"( 7U ), "c"( 0U ) );
        constexpr std::uint32_t ebx_need{ ( 1U << 3 ) | ( 1U << 8 ) | ( 1U << 16 ) | ( 1U << 17 ) | ( 1U << 28 ) | ( 1U << 30 ) | ( 1U << 31 ) };  // BMI1, BMI2, F, DQ, CD, BW, VL
        if ( ( ebx & ebx_need ) != ebx_need ) { return false; }
        constexpr std::uint32_t ecx_need{ ( 1U << 6 ) | ( 1U << 14 ) };  // VBMI2, VPOPCNTDQ
        return ( ecx & ecx_need ) == ecx_need;
    }() };
    return value;
}


#if FRSR_ROARING_ENABLE_VP2INTERSECT
// ---------------------------------------------------------------------------
// AVX-512 VP2INTERSECT — a tier of its own, deliberately NOT folded into x86-64-v4.
//
// VP2INTERSECT computes BOTH operands' match masks for a 16x16 all-pairs compare in
// a single instruction. That matters because the array intersection's match finding
// is PCMPISTRM, an SSE4.2 *string* instruction with no 256/512-bit form: widening it
// otherwise means all-pairs by rotation, which costs ~2N ops for N^2 pairs and
// measured 4.1-5.6x SLOWER at 32 lanes than the 128-bit kernel it would replace.
// VP2INTERSECT is the only wide instruction that avoids that.
//
// Separate tier because it is NOT part of x86-64-v4 and its availability does not
// track the rest: absent on most Intel server parts, present on Zen 5. Where it is
// missing the caller keeps the SSE4.2 kernel, which is why this is a pure addition.
#define FRSR_ROARING_VP2 1

#define FRSR_ROARING_VP2_TARGET FRSR_ROARING_X86_V4_TARGET ",avx512vp2intersect"

#   define FRSR_ROARING_VP2_KERNEL [[ using gnu: target( FRSR_ROARING_VP2_TARGET ), noinline, hot ]]

// CPUID.(EAX=07H,ECX=0):EDX[8]. Layered on have_x86_v4() rather than repeating it:
// the kernel also uses AVX-512 F/BW and the 32->16 bit compress, and that check
// already covers the OS ZMM-state enable, which a bare feature bit does not.
[[nodiscard]] inline bool have_vp2intersect() noexcept {
    static bool const value{ []() noexcept {
        if ( !have_x86_v4() ) { return false; }
        std::uint32_t eax, ebx, ecx, edx;
        __asm__ volatile ( "cpuid" : "=a"( eax ), "=b"( ebx ), "=c"( ecx ), "=d"( edx ) : "a"( 7U ), "c"( 0U ) );
        return ( edx & ( 1U << 8 ) ) != 0;
    }() };
    return value;
}
#endif // FRSR_ROARING_ENABLE_VP2INTERSECT

#endif // FRSR_ROARING_X86_V4

// A plain loop worth compiling twice: for the baseline and for x86-64-v4 (AVX-512 F/BW/CD/DQ/VL). The loop is
// written once and the compiler emits both copies and a resolver; the dynamic loader picks the copy when the program
// starts, so a call is one indirect jump and needs no hand dispatch. The attribute needs the loader's ifunc support,
// so it is used with glibc only: clang-cl (no ifunc on COFF) would call a resolver that needs the compiler runtime's
// CPU model. Elsewhere (Windows, macOS, musl, other CPUs) the macro is empty and the function is an ordinary inline
// one compiled for the baseline. clang rejects the attribute together with noinline, hot and nodiscard.
// The tier of the macro has no VPOPCNTDQ or VBMI2, so loops that count bits keep FRSR_ROARING_X86_V4_KERNEL.
#if FRSR_ROARING_X86_V4 && defined( __linux__ ) && defined( __GLIBC__ )
#   define FRSR_ROARING_X86_V4_CLONES [[ using gnu: target_clones( "default", "arch=x86-64-v4" ) ]]
#else
#   define FRSR_ROARING_X86_V4_CLONES
#endif

#ifndef FRSR_ROARING_VP2
#   define FRSR_ROARING_VP2 0
#endif

} // namespace frsr::roaring::detail
