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

template <typename Key, typename Cow = detail::cow_value_semantics>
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
