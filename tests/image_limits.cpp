// What the readers of the stored images refuse, and what the writers do: an image whose index describes a container that
// cannot exist, one whose size or count does not fit the field it is kept in. What validate() refuses in an image that
// was read.

#include "bitmap_definitions.hpp"
#include <frsr/roaring/bitmap_view.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace frsr::roaring;

template <typename Key, typename Cow = cow_value_semantics>
using bitmap_of = bitmap<Key, default_container_set<Key>, Cow>;

// A frozen image in a block of exactly its size (a sanitizer sees a read past it), with its header and index to change.
template <typename Bitmap>
class frozen_image {
public:
    using header_type = typename Bitmap::frozen_header;
    using entry_type  = typename Bitmap::frozen_chunk_index;
    static constexpr std::size_t index_at{ sizeof( header_type ) };

    explicit frozen_image( std::size_t const size ) : words_{ new std::uint64_t[ size / 8 + 1 ]{} }, size_{ size } {}
    explicit frozen_image( Bitmap const & bitmap, frozen_options const options = {} ) : frozen_image{ bitmap.frozen_size_bytes( options ) } {
        std::ignore = bitmap.frozen_serialize( bytes(), options );
    }

    [[nodiscard]] std::span<std::byte> bytes() const { return { reinterpret_cast<std::byte *>( words_.get() ), size_ }; }
    [[nodiscard]] header_type & header() const { return *reinterpret_cast<header_type *>( bytes().data() ); }
    [[nodiscard]] entry_type & entry( std::size_t const i ) const { return reinterpret_cast<entry_type *>( bytes().data() + index_at )[ i ]; }
    [[nodiscard]] auto view() const { return Bitmap::frozen_view_from( bytes() ); }

private:
    std::unique_ptr<std::uint64_t[]> words_;
    std::size_t                      size_;
};

template <typename Bitmap>
[[nodiscard]] Bitmap odd_values( typename Bitmap::key_type const base = 0 ) {
    Bitmap result;
    for ( std::uint32_t low{ 1 }; low < 65'536; low += 2 ) { std::ignore = result.add( static_cast<typename Bitmap::key_type>( base + low ) ); }
    return result;
}

// An image of one chunk that holds `runs`.
template <typename Bitmap>
[[nodiscard]] frozen_image<Bitmap> image_of_runs( std::vector<run<std::uint16_t>> const & runs ) {
    using image = frozen_image<Bitmap>;
    image result{ image::index_at + sizeof( typename image::entry_type ) + runs.size() * sizeof( runs[ 0 ] ) };
    Bitmap few;
    few.add_closed_range( 0, 9 );
    image const written{ few };
    std::memcpy( result.bytes().data(), written.bytes().data(), image::index_at + sizeof( typename image::entry_type ) );
    std::memcpy( result.bytes().data() + result.entry( 0 ).payload_offset, runs.data(), runs.size() * sizeof( runs[ 0 ] ) );
    std::uint32_t cardinality{ 0 };
    for ( auto const & run : runs ) { cardinality += static_cast<std::uint32_t>( run.end - run.begin ) + 1U; }
    result.header().value_count = cardinality;
    result.entry( 0 ).payload_bytes = static_cast<std::uint32_t>( runs.size() * sizeof( runs[ 0 ] ) );
    result.entry( 0 ).payload_count = static_cast<std::uint32_t>( runs.size() );
    result.entry( 0 ).cardinality   = cardinality;
    return result;
}

TEST( FrozenImageLimits, ABitsetIsAWholeBlockOfWords ) {
    using Bitmap = bitmap_of<std::uint32_t>;
    for ( auto const & options : { frozen_options{}, frozen_options{ .ranked = true } } ) {
        for ( std::uint32_t const count : { 0U, 4U, 1'023U, 2'000U } ) {
            frozen_image<Bitmap> const image{ odd_values<Bitmap>(), options };
            ASSERT_TRUE( static_cast<bool>( image.view() ) );
            image.entry( 0 ).payload_count = count;
            EXPECT_FALSE( static_cast<bool>( image.view() ) ) << count << ( options.ranked ? " ranked" : "" );
        }
    }
}

TEST( FrozenImageLimits, AChunkIsOneOfTheKeyType ) {
    using Bitmap16 = bitmap_of<std::uint16_t>;
    using Bitmap64 = bitmap_of<std::uint64_t>;
    auto const with_last_chunk{ []<typename Bitmap>( Bitmap const & bitmap, std::uint64_t const chunk ) {
        frozen_image<Bitmap> const image{ bitmap };
        image.entry( 0 ).chunk = chunk;
        return static_cast<bool>( image.view() );
    } };
    Bitmap16 narrow;
    std::ignore = narrow.add( 7 );
    auto const last_narrow{ static_cast<std::uint64_t>( Bitmap16::layout_type::chunk_key( 65'535 ) ) };
    EXPECT_TRUE ( with_last_chunk( narrow, last_narrow ) );
    EXPECT_FALSE( with_last_chunk( narrow, last_narrow + 1 ) );
    EXPECT_FALSE( with_last_chunk( narrow, last_narrow + 5 ) );
    Bitmap64 wide;
    std::ignore = wide.add( 7 );
    EXPECT_TRUE ( with_last_chunk( wide, ( std::uint64_t{ 1 } << 48 ) - 1 ) );
    EXPECT_FALSE( with_last_chunk( wide, std::uint64_t{ 1 } << 48 ) );
    EXPECT_FALSE( with_last_chunk( wide, ( std::uint64_t{ 1 } << 48 ) + 1 ) );
}

TEST( FrozenImageLimits, ARunForEveryValueOfTheChunkIsRefused ) {
    using Bitmap = bitmap_of<std::uint32_t>;
    std::vector<run<std::uint16_t>> runs;
    for ( std::uint32_t low{ 0 }; low < 65'536; ++low ) { runs.push_back( { static_cast<std::uint16_t>( low ), static_cast<std::uint16_t>( low ) } ); }
    EXPECT_FALSE( static_cast<bool>( image_of_runs<Bitmap>( runs ).view() ) );
    runs.pop_back();
    EXPECT_TRUE( static_cast<bool>( image_of_runs<Bitmap>( runs ).view() ) );
}

// Loading does not look at the runs themselves: validate() does. Until it has, a walk over a run that ends before it
// begins gives keys of no meaning, but no more of them than a chunk holds.
TEST( FrozenImageLimits, AWalkOverAReversedRunEnds ) {
    using Bitmap = bitmap_of<std::uint64_t>;
    auto const image{ image_of_runs<Bitmap>( { { 100, 199 }, { 300, 290 } } ) };
    ASSERT_TRUE( static_cast<bool>( image.view() ) );
    Bitmap borrowed;
    image.view().borrow_into( borrowed );
    EXPECT_STREQ( borrowed.validate(), "a run ends before it begins" );
    std::size_t visited{ 0 };
    borrowed.for_each( [ &visited ]( std::uint64_t ) {
        if ( ++visited > 1'000'000 ) { throw std::length_error{ "the walk does not end" }; }
    } );
    EXPECT_LE( visited, 2U * 65'536 );
}

// Runs that touch should have been one run: no operation leaves them, so that no operation has to expect them. The first,
// a middle and the last run of a list, up to the last value of the chunk.
template <typename Bitmap>
class RunsOfAnImage : public ::testing::Test {};
using image_key_widths = ::testing::Types<bitmap_of<std::uint16_t>, bitmap_of<std::uint32_t>, bitmap_of<std::uint64_t>>;
TYPED_TEST_SUITE( RunsOfAnImage, image_key_widths );

TYPED_TEST( RunsOfAnImage, ValidateRefusesTwoThatTouch ) {
    using run_type = run<std::uint16_t>;
    std::vector<run_type> const separate{ { 10, 20 }, { 30, 40 }, { 50, 60 }, { 70, 80 }, { 65'000, 65'535 } };
    auto const problem_of{ []( std::vector<run_type> const & runs ) {
        auto const image{ image_of_runs<TypeParam>( runs ) };
        TypeParam borrowed;
        image.view().borrow_into( borrowed );
        EXPECT_EQ( borrowed.size(), image.header().value_count );
        return borrowed.validate();
    } };
    EXPECT_STREQ( problem_of( separate ), nullptr );
    for ( std::size_t at{ 1 }; at < separate.size(); ++at ) {
        auto runs{ separate };
        runs[ at - 1 ].end = static_cast<std::uint16_t>( runs[ at ].begin - 1 );
        EXPECT_STREQ( problem_of( runs ), "two runs touch and should be one" ) << at;
        --runs[ at - 1 ].end;
        EXPECT_STREQ( problem_of( runs ), nullptr ) << at;
    }
    EXPECT_STREQ( problem_of( { { 10, 65'534 }, { 65'535, 65'535 } } ), "two runs touch and should be one" );
    EXPECT_STREQ( problem_of( { { 10, 65'533 }, { 65'535, 65'535 } } ), nullptr );
}

// The offsets in an image are 32 bits wide. The bitmap here has more bitsets than fit it, all of them one block that an
// image with one payload for every chunk lends them.
TEST( FrozenImageLimits, AnImageTooLargeForItsOffsetsIsNotWritten ) {
    using Bitmap = bitmap_of<std::uint64_t>;
    using image  = frozen_image<Bitmap>;
    constexpr std::uint32_t chunks{ 530'000 };
    frozen_image<Bitmap> const one{ odd_values<Bitmap>() };
    auto const payload_at{ image::index_at + chunks * sizeof( typename image::entry_type ) };
    image const many{ payload_at + 8'192 };
    many.header() = one.header();
    many.header().chunk_count = chunks;
    many.header().value_count = std::uint64_t{ chunks } * 32'768;
    for ( std::uint32_t chunk{ 0 }; chunk < chunks; ++chunk ) {
        auto & entry{ many.entry( chunk ) };
        entry                = one.entry( 0 );
        entry.chunk          = chunk;
        entry.payload_offset = static_cast<std::uint32_t>( payload_at );
    }
    std::memcpy( many.bytes().data() + payload_at, one.bytes().data() + one.entry( 0 ).payload_offset, 8'192 );
    ASSERT_TRUE( static_cast<bool>( many.view() ) );
    Bitmap bitmap;
    many.view().borrow_into( bitmap );
    ASSERT_GT( bitmap.frozen_size_bytes(), std::size_t{ std::numeric_limits<std::uint32_t>::max() } );
    std::vector<std::uint64_t> small( 512 );
    // the size asked for, over memory that would show a write at its start
    EXPECT_EQ( bitmap.frozen_serialize( { reinterpret_cast<std::byte *>( small.data() ), bitmap.frozen_size_bytes() } ), 0U );
    EXPECT_TRUE( std::ranges::all_of( small, []( std::uint64_t const word ) { return word == 0; } ) );
    if constexpr ( !detail::allocation_failure_terminates ) {
        typename Bitmap::serialized_byte_vector out;
        EXPECT_THROW( bitmap.serialize_frozen_to_vm_vector( out ), std::bad_alloc );
    }
}

template <typename Bitmap>
[[nodiscard]] Bitmap load_replay( std::vector<typename Bitmap::key_type> const & keys, std::uint64_t const value_count ) {
    typename Bitmap::serialized_header const header{
        .magic = Bitmap::serialization_magic, .key_bits = std::numeric_limits<typename Bitmap::key_type>::digits, .value_count = value_count
    };
    typename Bitmap::serialized_byte_vector in;
    in.resize( static_cast<std::uint32_t>( sizeof( header ) + keys.size() * sizeof( keys[ 0 ] ) ) );
    std::memcpy( in.data(), &header, sizeof( header ) );
    std::memcpy( in.data() + sizeof( header ), keys.data(), keys.size() * sizeof( keys[ 0 ] ) );
    return Bitmap::deserialize_from_vm_vector( in );
}

// A count that comes to the size of the image only when their product wraps is wrong all the same.
TEST( ReplayImageLimits, TheCountIsThatOfTheKeys ) {
    EXPECT_EQ( load_replay<bitmap_of<std::uint32_t>>( { 1, 2, 3 }, 3 ).size(), 3U );
    EXPECT_EQ( load_replay<bitmap_of<std::uint64_t>>( { 1, 2, 3 }, 3 ).size(), 3U );
    for ( std::uint64_t const wrong : { std::uint64_t{ 2 }, std::uint64_t{ 4 }, ( std::uint64_t{ 1 } << 62 ) + 3, ( std::uint64_t{ 1 } << 61 ) + 3, ( std::uint64_t{ 1 } << 32 ) + 3 } ) {
        EXPECT_TRUE( load_replay<bitmap_of<std::uint32_t>>( { 1, 2, 3 }, wrong ).empty() ) << wrong;
        EXPECT_TRUE( load_replay<bitmap_of<std::uint64_t>>( { 1, 2, 3 }, wrong ).empty() ) << wrong;
    }
}

// A bitmap of every 32-bit key: more keys than 32 bits count.
TEST( WholeKeySpace, IsComparedAndCounted ) {
    using Bitmap = bitmap_of<std::uint32_t>;
    constexpr auto last_key{ std::numeric_limits<std::uint32_t>::max() };
    Bitmap all;
    all.add_closed_range( 0, last_key );
    ASSERT_EQ( all.size(), std::size_t{ 1 } << 32 );
    auto const copy{ all };
    EXPECT_TRUE( all == copy );
    EXPECT_FALSE( all == Bitmap{} );
    EXPECT_FALSE( Bitmap{} == all );
    auto all_but_one{ all };
    ASSERT_TRUE( all_but_one.remove( 77'777 ) );
    EXPECT_FALSE( all == all_but_one );
    EXPECT_TRUE( bitmap_view{ all } == bitmap_view{ copy } );
    EXPECT_FALSE( bitmap_view{ all } == bitmap_view{ all_but_one } );

    using Wide = bitmap_of<std::uint64_t>;
    Wide wide;
    wide.add_closed_range( 5, 5 + ( std::uint64_t{ 1 } << 32 ) + 2 );
    auto shifted{ wide };
    EXPECT_TRUE( wide == shifted );
    ASSERT_TRUE( shifted.remove( 5 ) );
    ASSERT_TRUE( shifted.add( 1 ) );
    EXPECT_FALSE( wide == shifted );
}

#ifdef FRSR_ROARING_HAS_PSI_VM
// The size of the vector has 32 bits.
TEST( WholeKeySpace, AVectorTooSmallToHoldItIsNotMade ) {
    if constexpr ( !detail::allocation_failure_terminates ) {
        bitmap_of<std::uint32_t> all;
        all.add_closed_range( 0, std::numeric_limits<std::uint32_t>::max() );
        EXPECT_THROW( std::ignore = all.to_vector(), std::bad_alloc );
    }
}
#endif

} // namespace

namespace {

namespace contents {

using namespace frsr::roaring;
using B32 = bitmap<std::uint32_t>;
using B64 = bitmap<std::uint64_t>;
using V = std::vector<std::uint32_t>;
using Bytes = std::vector<std::byte>;
constexpr std::uint32_t chunk{ 65'536 };

// 8-byte aligned bytes of a frozen image
struct image {
    std::vector<std::uint64_t> words;
    std::size_t                size{};
    std::span<std::byte>       bytes() { return { reinterpret_cast<std::byte *>( words.data() ), size }; }
};
template <typename B>
image freeze( B const & b, frozen_options const options = {}, std::uint64_t const fill = 0 ) {
    image i;
    i.size = b.frozen_size_bytes( options );
    i.words.assign( ( i.size + 7 ) / 8, fill );
    EXPECT_EQ( b.frozen_serialize( i.bytes(), options ), i.size );
    return i;
}
template <typename T> void poke( image & i, std::size_t const at, T const v ) { std::memcpy( i.bytes().data() + at, &v, sizeof v ); }
template <typename T> T    peek( image & i, std::size_t const at ) { T v; std::memcpy( &v, i.bytes().data() + at, sizeof v ); return v; }
constexpr std::size_t header{ 24 }, entry{ 32 };
constexpr std::size_t e_offset{ 8 }, e_bytes{ 12 }, e_count{ 16 };

template <typename B = B32>
B runs( std::initializer_list<std::pair<std::uint32_t, std::uint32_t>> const list ) {
    B b;
    for ( auto const [ first, last ] : list ) { b.add_closed_range( first, last ); }
    b.optimize_keep_bitsets();
    EXPECT_EQ( b.statistics().run_containers, 1U );
    return b;
}

// an image of one array chunk { 1, 2, 3 }, one run chunk and one array chunk
image three_chunks() {
    V v{ 1, 2, 3 };
    for ( std::uint32_t i{ 0 }; i < 100; ++i ) { v.push_back( chunk + i ); } v.insert( v.end(), { 2 * chunk + 1, 2 * chunk + 9 } );
    B32 b{ v };
    b.optimize_keep_bitsets();
    EXPECT_EQ( b.statistics().run_containers, 1U );
    auto i{ freeze( b ) };
    EXPECT_TRUE( B32::frozen_view_from( i.bytes() ) );
    return i;
}

// The image does not depend on what the buffer held
TEST( ImageContents, FrozenImageOverwritesTheWholeBuffer ) {
    V v{ 1, 2, 3 };
    for ( std::uint32_t i{ 0 }; i < chunk; i += 2 ) { v.push_back( chunk + i ); }   // an array of odd length, then a bitset: padding
    B32 const b{ v };
    for ( bool const ranked : { false, true } ) {
        auto clean{ freeze( b, { .ranked = ranked }, 0 ) };
        auto dirty{ freeze( b, { .ranked = ranked }, ~std::uint64_t{ 0 } ) };
        EXPECT_TRUE( std::ranges::equal( clean.bytes(), dirty.bytes() ) ) << ranked;
    }
}

// The value-list form is refused when bytes follow it, as when some are missing
TEST( ImageContents, ValueListWithTrailingBytesIsRefused ) {
    B32 const b{ V{ 1, 5, 9 } };
    B32::serialized_byte_vector bytes;
    b.serialize_to_vm_vector( bytes );
    ASSERT_EQ( B32::deserialize_from_vm_vector( bytes ).size(), 3U );
    bytes.push_back( std::byte{} );
    EXPECT_TRUE( B32::deserialize_from_vm_vector( bytes ).empty() );
}

// An image of 64-bit keys is not an image of 32-bit keys, and the other way round
TEST( ImageContents, FrozenImageOfAnotherKeyWidthIsRefused ) {
    auto wide{ freeze( B64{ std::vector<std::uint64_t>{ 1, 2, 70'000 } } ) };
    ASSERT_TRUE( B64::frozen_view_from( wide.bytes() ) );
    EXPECT_FALSE( B32::frozen_view_from( wide.bytes() ) );
    auto narrow{ freeze( B32{ V{ 1, 2, 70'000 } } ) };
    ASSERT_TRUE( B32::frozen_view_from( narrow.bytes() ) );
    EXPECT_FALSE( B64::frozen_view_from( narrow.bytes() ) );
}

// The ranked version exists for 32-bit keys only
TEST( ImageContents, RankedVersionOfA64BitImageIsRefused ) {
    auto wide{ freeze( B64{ std::vector<std::uint64_t>{ 1, 2, 3 } } ) };
    poke<std::uint16_t>( wide, 6, 2 );
    EXPECT_FALSE( B64::frozen_view_from( wide.bytes() ) );
}

TEST( ImageContents, FrozenIndexWithTheSameChunkTwiceIsRefused ) {
    auto i{ three_chunks() };
    poke<std::uint64_t>( i, header + entry, 0 );
    EXPECT_FALSE( B32::frozen_view_from( i.bytes() ) );
}

TEST( ImageContents, FrozenPayloadThatIsNotAlignedIsRefused ) {
    auto i{ three_chunks() };
    auto const at{ header + entry + e_offset };
    poke<std::uint32_t>( i, at, peek<std::uint32_t>( i, at ) - 1U );
    EXPECT_FALSE( B32::frozen_view_from( i.bytes() ) );
}

// Any of the chunks: just past the image, and so far that the end of the payload does not fit 32 bits
TEST( ImageContents, FrozenPayloadThatStartsPastTheImageIsRefused ) {
    for ( std::size_t moved{ 0 }; moved < 3; ++moved ) {
        for ( bool const far : { false, true } ) {
            auto i{ three_chunks() };
            poke<std::uint32_t>( i, header + moved * entry + e_offset, far ? 0xFFFF'FFFEU : static_cast<std::uint32_t>( ( i.size + 71 ) / 8 * 8 ) );
            EXPECT_FALSE( B32::frozen_view_from( i.bytes() ) ) << moved << ' ' << far;
        }
    }
}

// The first chunk's payload runs past the end
TEST( ImageContents, FrozenPayloadThatEndsPastTheImageIsRefused ) {
    auto i{ three_chunks() };
    EXPECT_FALSE( B32::frozen_view_from( i.bytes().first( i.size - 2 ) ) );
}

// More values than the payload has bytes for: every read of the chunk would go past it
TEST( ImageContents, FrozenPayloadCountAboveItsBytesIsRefused ) {
    auto i{ three_chunks() };
    poke<std::uint32_t>( i, header + 2 * entry + e_count, 60'000 );
    EXPECT_FALSE( B32::frozen_view_from( i.bytes() ) );
}

// The kinds are 1 to 3
TEST( FrozenImageLimits, AnUnknownKindOfContainerIsRefused ) {
    using Bitmap = bitmap_of<std::uint32_t>;
    Bitmap few;
    few.add_closed_range( 0, 9 );
    frozen_image<Bitmap> const image{ few };
    ASSERT_TRUE( image.view() );
    for ( unsigned const kind : { 0U, 4U, 5U, 255U } ) {
        image.entry( 0 ).container_kind = static_cast<std::uint8_t>( kind );
        EXPECT_FALSE( image.view() ) << kind;
    }
}

TEST( ImageContents, FrozenHeaderCountThatIsNotTheSumIsRefused ) {
    auto i{ three_chunks() };
    poke<std::uint64_t>( i, 16, 999 );
    EXPECT_FALSE( B32::frozen_view_from( i.bytes() ) );
}

// The same upper half twice, each with a valid 32-bit bitmap after it
TEST( ImageContents, PortableBucketsWithTheSameKeyAreRefused ) {
    B64 const b{ std::vector<std::uint64_t>{ 5, ( std::uint64_t{ 1 } << 32 ) + 70'000 } };
    Bytes bytes( b.portable_size_in_bytes() );
    ASSERT_EQ( b.portable_serialize( bytes ), bytes.size() );
    ASSERT_TRUE( B64::portable_deserialize( bytes ) );
    auto const second{ 8 + ( bytes.size() - 8 ) / 2 };
    std::uint32_t high;
    std::memcpy( &high, bytes.data() + second, 4 );
    ASSERT_EQ( high, 1U );
    std::memset( bytes.data() + second, 0, 4 );
    EXPECT_FALSE( B64::portable_deserialize( bytes ) );
}

// Images whose structure is right but whose contents only validate() can refuse, each for one reason alone
TEST( ImageContents, ValidateNamesEveryFlawAFrozenImageCanCarry ) {
    constexpr std::size_t e_card{ 20 };
    {   // the entry of an array says one value more than it holds, and so does the header
        auto i{ three_chunks() };
        poke<std::uint32_t>( i, header + e_card, 4 );
        poke<std::uint64_t>( i, 16, peek<std::uint64_t>( i, 16 ) + 1 );
        auto const view{ B32::frozen_view_from( i.bytes() ) };
        if ( view ) { EXPECT_STREQ( view.materialize().validate(), "the size differs from the sum of the container cardinalities" ); }
    }
    {   // the second run ends before it begins, and the lengths still add up to the count
        auto i{ freeze( runs( { { 100, 199 }, { 300, 399 } } ) ) };
        auto const at{ peek<std::uint32_t>( i, header + e_offset ) };
        poke<std::uint16_t>( i, at + 4, 300 );
        poke<std::uint16_t>( i, at + 6, 290 );   // 1 - 10 values
        poke<std::uint32_t>( i, header + e_card, 91 );
        poke<std::uint64_t>( i, 16, 91 );
        auto const view{ B32::frozen_view_from( i.bytes() ) };
        ASSERT_TRUE( view );
        EXPECT_STREQ( view.materialize().validate(), "a run ends before it begins" );
    }
    {   // an array above the array limit
        V v;
        for ( std::uint32_t k{ 0 }; k < 4000; ++k ) { v.push_back( 3 * k ); } auto small{ freeze( B32{ v } ) };
        image i;
        constexpr std::uint32_t n{ 5000 };
        i.size = header + entry + 2 * n;
        i.words.assign( ( i.size + 7 ) / 8, 0 );
        std::memcpy( i.bytes().data(), small.bytes().data(), header + entry );
        poke<std::uint64_t>( i, 16, n );
        poke<std::uint32_t>( i, header + e_bytes, 2 * n );
        poke<std::uint32_t>( i, header + e_count, n );
        poke<std::uint32_t>( i, header + e_card, n );
        for ( std::uint32_t k{ 0 }; k < n; ++k ) { poke<std::uint16_t>( i, header + entry + 2 * k, static_cast<std::uint16_t>( 3 * k ) ); }
        auto const view{ B32::frozen_view_from( i.bytes() ) };
        ASSERT_TRUE( view );
        EXPECT_STREQ( view.materialize().validate(), "an array holds more values than the array limit" );
    }
}

// A portable image may hold an array of 4097 values, which is legal and not canonical
TEST( ImageContents, AnArrayAtTheBitsetThresholdIsLegalButNotCanonical ) {
    V v;
    for ( std::uint32_t i{ 0 }; i < 4097; ++i ) { v.push_back( 9 * i + 1 ); }
    constexpr std::size_t n{ 4097 };
    image i;
    i.size = header + entry + 2 * n;
    i.words.assign( ( i.size + 7 ) / 8, 0 );
    auto small{ freeze( B32{ V{ v.begin(), v.end() - 1 } } ) };
    std::memcpy( i.bytes().data(), small.bytes().data(), header + entry );
    poke<std::uint64_t>( i, 16, n );
    poke<std::uint32_t>( i, header + e_bytes, 2 * n );
    poke<std::uint32_t>( i, header + e_count, n );
    poke<std::uint32_t>( i, header + 20, n );
    for ( std::size_t k{ 0 }; k < n; ++k ) { poke<std::uint16_t>( i, header + entry + 2 * k, static_cast<std::uint16_t>( v[ k ] ) ); }
    auto const view{ B32::frozen_view_from( i.bytes() ) };
    ASSERT_TRUE( view );
    auto const b{ view.materialize() };
    EXPECT_STREQ( b.validate(), nullptr );
    EXPECT_STREQ( b.validate( true ), "an array holds as many values as a bitset" );
}

// Every prefix of an image, each in an allocation of exactly its size
TEST( ImageContents, PrefixesInAllocationsOfTheirOwnSizeAreReadInBounds ) {
    for ( bool const ranked : { false, true } ) {
        auto i{ three_chunks() };
        if ( ranked ) { B32 const b{ V{ 1, 2, chunk + 1, chunk + 3, 2 * chunk } }; i = freeze( b, frozen_options{ .ranked = true } ); }
        for ( std::size_t n{ 0 }; n < i.size; ++n ) {
            auto const p{ std::make_unique_for_overwrite<std::byte[]>( n ) };
            std::memcpy( p.get(), i.bytes().data(), n );
            EXPECT_FALSE( B32::frozen_view_from( std::span<std::byte const>{ p.get(), n } ) ) << n;
        }
    }
}

} // namespace contents

} // namespace
