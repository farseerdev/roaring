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

} // namespace
