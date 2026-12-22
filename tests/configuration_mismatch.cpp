// A program that changes one setting of the library it links (FRSR_TESTS_MISMATCH says which; 0: none). CMakeLists.txt
// checks that it links only when nothing is changed.

#if FRSR_TESTS_MISMATCH == 1
#   undef  FRSR_ROARING_PAYLOAD_ALLOC_STATS
#   define FRSR_ROARING_PAYLOAD_ALLOC_STATS 1
#elif FRSR_TESTS_MISMATCH == 2
#   if FRSR_ROARING_TEST_SHARE_EVERY_TABLE
#       undef  FRSR_ROARING_TEST_SHARE_EVERY_TABLE
#   else
#       define FRSR_ROARING_TEST_SHARE_EVERY_TABLE 1
#   endif
#elif FRSR_TESTS_MISMATCH == 3
#   ifdef FRSR_ROARING_PORTABLE_NODE_SCAN
#       undef  FRSR_ROARING_PORTABLE_NODE_SCAN
#   else
#       define FRSR_ROARING_PORTABLE_NODE_SCAN 1
#   endif
#elif FRSR_TESTS_MISMATCH == 4
#   undef  FRSR_ROARING_COUNT_PREFETCH_DISTANCE
#   define FRSR_ROARING_COUNT_PREFETCH_DISTANCE 5
#elif FRSR_TESTS_MISMATCH == 5
#   undef  FRSR_ROARING_ENABLE_SPARE_WORD_BLOCKS
#   define FRSR_ROARING_ENABLE_SPARE_WORD_BLOCKS 1
#   define FRSR_ROARING_SPARE_WORD_BLOCKS 16
#endif

#include <frsr/roaring/bitmap.hpp>

int main() {
    frsr::roaring::bitmap<unsigned> bitmap;
    static_cast<void>( bitmap.add( 5 ) );
    return bitmap.size() == 1 ? 0 : 1;
}
