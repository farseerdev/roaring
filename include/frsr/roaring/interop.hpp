#pragma once

// The set operations of bitmap against operands that are not bitmaps (see interop_operands.hpp for the
// operand kinds): and_with / or_with / andnot_with / xor_with, intersects, and_cardinality, xor_cardinality,
// is_subset_of, is_superset_of, equals.
//
// The operand is walked as a stream of chunk-sized pieces and merged with the chunk table the way two bitmaps
// are: both sides are searched for each other's next key (a gallop on the bitmap's table, a seek on the
// source), and a piece meets only the container of its own chunk, with the same container kernels that serve
// bitmap against bitmap. No temporary bitmap is built, and chunks of either side the other lacks are
// not visited one by one.
//
//   - A sorted range of keys is grouped by chunk into array pieces (bitset pieces when a chunk holds more keys
//     than an array does) in a small scratch buffer. Only intersects gathers nothing: it looks the keys up one after
//     the other and stops at the first that is held.
//   - A bit string is viewed in place when whole aligned words cover a chunk, and is assembled by shifts and
//     masks into one scratch block otherwise.
//   - A key interval is a run piece per chunk, produced on demand; a chunk it covers entirely is never
//     opened: it is kept, dropped or its cardinality read, whatever the operation calls for.
//   - An UNSORTED range of keys: intersects and is_superset_of probe it key by key (a binary search of the
//     chunk table plus one container lookup; they stop at the first answer). and_with and and_cardinality
//     probe below a few thousand keys, where the cost follows the keys and not the bitmap, and sort a copy
//     above, which costs less than a probe per key. The other operations, which have to see the operand as a
//     set, sort a copy and merge it like a sorted range.
//
// Keys of the operand that the bitmap's key type cannot hold are not members: they match nothing, and make
// is_superset_of / equals false. All const operations are pure reads.

// The walks below are templates over the operand, so a program that applies an operand the library holds no compiled
// form for (a std::bitset, a dynamic bit-set, a range of another integer type or one that is not contiguous)
// instantiates them itself. Whatever they call below the operand (the container-level members declared here and
// defined in the library's own sources) is compiled into the library for the bitmaps it holds.
//
// Included by bitmap.hpp, after the class.
#include <frsr/roaring/interop_operands.hpp>

namespace frsr::roaring::detail {

// The pieces of another bitmap, so that the queries which have an interop form work against a bitmap too.
template <typename Store>
class store_source {
public:
    using chunk_type  = typename Store::chunk_type;
    using handle_type = typename Store::handle_type;

    explicit store_source( Store const & store ) noexcept : store_{ &store }, cur_{ store.begin() } {}

    [[nodiscard]] bool                at_end   () const noexcept { return cur_ == store_->end(); }
    [[nodiscard]] chunk_type          key      () const noexcept { return store_->key( cur_ ); }
    [[nodiscard]] handle_type const & piece    () noexcept { return store_->slot( cur_ ); }
    [[nodiscard]] bool                truncated() const noexcept { return false; }
    void advance() noexcept { ++cur_; }
    void seek( chunk_type const key ) noexcept {
        if ( !at_end() && store_->key( cur_ ) < key ) { cur_ = store_->lower_bound( key, cur_ ); }
    }

private:
    Store const *                store_;
    typename Store::cursor       cur_;
};

template <typename Source> inline constexpr bool is_store_source_v{ false };
template <typename Store> inline constexpr bool is_store_source_v<store_source<Store>>{ true };

template <typename... Fs>
struct overloaded : Fs... { using Fs::operator()...; };
template <typename... Fs>
overloaded( Fs... ) -> overloaded<Fs...>;

struct unsorted_keys_tag {};

// Sorts keys ascending. Below a few hundred keys that is the comparison sort; above, a least-significant-digit
// radix sort over bytes (digits that every key shares are skipped), which does not pay the comparison sort's
// log factor.
template <std::unsigned_integral E>
void sort_keys( heap_vector<E> & keys ) {
    constexpr std::size_t radix_threshold{ 512 };
    auto const count{ keys.size() };
    if ( count < radix_threshold ) {
        std::ranges::sort( keys );
        return;
    }
    constexpr unsigned digits{ sizeof( E ) };
    std::array<std::array<std::uint32_t, 256>, digits> histogram{};
    for ( auto const key : keys ) {
        for ( unsigned d{ 0 }; d < digits; ++d ) { ++histogram[ d ][ ( key >> ( 8U * d ) ) & 0xFFU ]; }
    }
    heap_vector<E> scratch;
    resize_uninitialized( scratch, count );
    E * from{ keys.data() };
    E * to  { scratch.data() };
    for ( unsigned d{ 0 }; d < digits; ++d ) {
        auto & bucket{ histogram[ d ] };
        if ( bucket[ ( from[ 0 ] >> ( 8U * d ) ) & 0xFFU ] == count ) { continue; }   // every key has this digit
        std::uint32_t offset{ 0 };
        for ( auto & slot : bucket ) { auto const n{ slot }; slot = offset; offset += n; }
        for ( std::size_t i{ 0 }; i < count; ++i ) { to[ bucket[ ( from[ i ] >> ( 8U * d ) ) & 0xFFU ]++ ] = from[ i ]; }
        std::swap( from, to );
    }
    if ( from != keys.data() ) { std::memcpy( keys.data(), from, count * sizeof( E ) ); }
}

template <typename Bitmap>
struct interop_engine {
    using key_type    = typename Bitmap::key_type;
    using layout_type = typename Bitmap::layout_type;
    using cow_policy  = typename Bitmap::cow_policy;
    using chunk_type  = typename Bitmap::chunk_type;
    using low_type    = typename Bitmap::low_type;
    using handle_type = typename Bitmap::handle_type;
    using store_type  = typename Bitmap::chunk_store_type;
    using cursor      = typename store_type::cursor;
    using size_type   = std::size_t;

    static constexpr size_type chunk_capacity{ layout_type::low_domain_size };

    // Unsorted keys are probed one by one below this many (a probe costs a binary search of the chunk table and
    // a container lookup, a few tens of nanoseconds); above, the keys are sorted into a copy and merged.
    static constexpr size_type probe_limit{ 2048 };

    template <typename Range>
    [[nodiscard]] static bool probe_is_cheaper( Range const & keys ) {
        if constexpr ( std::ranges::sized_range<Range const> ) {
            return static_cast<size_type>( std::ranges::size( keys ) ) < probe_limit;
        } else {
            return static_cast<size_type>( std::ranges::distance( keys ) ) < probe_limit;
        }
    }

    // ---- operand -> source ----------------------------------------------------------------------------

    // Calls one of the visitor's overloads: v( source& ) for an operand presented as a chunk stream, and
    // v( unsorted_keys_tag, range ) for a range of keys in no particular order (an operation that cannot probe
    // sorts a copy through sorted_copy_visit and merges that).
    template <typename Operand, typename Visitor>
    static decltype( auto ) visit( Operand const & operand, Visitor && v ) {
        if constexpr ( std::same_as<Operand, key_range> ) {
            interval_source<layout_type, cow_policy> source{ operand };
            return v( source );
        } else if constexpr ( is_typed_view_v<Operand> ) {
            static_assert( std::same_as<typename Operand::bitmap_type, Bitmap>, "a view is an operand of bitmaps of its own instantiation" );
            store_source source{ operand.get().chunks_ };
            return v( source );
        } else if constexpr ( is_bit_words_v<Operand> ) {
            FRSR_ROARING_INDETERMINATE bits_source<layout_type, cow_policy> source{ operand.words.data(), operand.bit_count, operand.base };
            return v( source );
        } else if constexpr ( is_based_bits_v<Operand> ) {
            return visit_bits( operand.bits, operand.base, v );
        } else if constexpr ( bit_container<Operand> ) {
            return visit_bits( operand, std::uint64_t{ 0 }, v );
        } else if constexpr ( is_sorted_keys_v<Operand> ) {
            return visit_sorted( operand.keys, v );
        } else {
            static_assert( key_sequence<Operand> );
            if constexpr ( std::ranges::forward_range<Operand const> ) {
                return visit_keys( operand, v );
            } else {
                heap_vector<std::ranges::range_value_t<Operand const>> collected;
                for ( auto const element : operand ) { collected.push_back( element ); }
                return visit_keys( collected, v );
            }
        }
    }

    template <typename Bits, typename Visitor>
    static decltype( auto ) visit_bits( Bits const & bits, std::uint64_t const base, Visitor & v ) {
        if constexpr ( is_std_bitset_v<Bits> ) {
            constexpr std::size_t bit_count{ Bits{}.size() };
            constexpr std::size_t word_count{ ( bit_count + 63 ) / 64 };
            auto const fill{ [ & ]( std::uint64_t * const words ) {
                if ( std_bitset_is_bit_string<bit_count>() ) {
                    std::memcpy( words, &bits, std::min( sizeof( bits ), word_count * sizeof( std::uint64_t ) ) );
                } else {
                    for ( std::size_t i{ 0 }; i < bit_count; ++i ) {
                        if ( bits.test( i ) ) { words[ i / 64 ] |= std::uint64_t{ 1 } << ( i % 64 ); }
                    }
                }
            } };
            // a small bit-set is copied to the stack; a large one, to the heap
            if constexpr ( word_count <= 2048 ) {
                std::array<std::uint64_t, word_count> words{};
                fill( words.data() );
                FRSR_ROARING_INDETERMINATE bits_source<layout_type, cow_policy> source{ words.data(), bit_count, base };
                return v( source );
            } else {
                std::vector<std::uint64_t> words( word_count );
                fill( words.data() );
                FRSR_ROARING_INDETERMINATE bits_source<layout_type, cow_policy> source{ words.data(), bit_count, base };
                return v( source );
            }
        } else if constexpr ( block_bitset<Bits> ) {
            std::vector<typename Bits::block_type> blocks;
            if constexpr ( requires { bits.num_blocks(); } ) { blocks.reserve( static_cast<std::size_t>( bits.num_blocks() ) ); }
            to_block_range( bits, std::back_inserter( blocks ) );
            FRSR_ROARING_INDETERMINATE bits_source<layout_type, cow_policy> source{ blocks.data(), static_cast<std::uint64_t>( bits.size() ), base };
            return v( source );
        } else {
            using iterator = find_bits_iterator<Bits>;
            FRSR_ROARING_INDETERMINATE keys_source<layout_type, cow_policy, iterator, iterator> source{ iterator{ bits, base }, iterator::end_of( bits, base ) };
            return v( source );
        }
    }

    template <typename Range, typename Visitor>
    static decltype( auto ) visit_sorted( Range const & keys, Visitor & v ) {
        assert( is_ascending( keys ) && "a range declared sorted is not" );
        FRSR_ROARING_INDETERMINATE keys_source<layout_type, cow_policy, std::ranges::iterator_t<Range const>, std::ranges::sentinel_t<Range const>> source{
            std::ranges::begin( keys ), std::ranges::end( keys )
        };
        return v( source );
    }

    // Whether the keys are in ascending order (repeats allowed). Contiguous keys are checked a block at a time
    // without a branch per key, which the compiler turns into vector compares; the first block that is not
    // ascending ends the check.
    template <typename Range>
    [[nodiscard]] static bool is_ascending( Range const & keys ) {
        if constexpr ( std::ranges::contiguous_range<Range const> ) {
            auto const * const data{ std::ranges::data( keys ) };
            auto const count{ static_cast<size_type>( std::ranges::size( keys ) ) };
            constexpr size_type block{ 512 };
            for ( size_type at{ 0 }; at + 1 < count; ) {
                auto const end{ std::min( count - 1, at + block ) };
                unsigned descents{ 0 };
                for ( auto i{ at }; i < end; ++i ) { descents |= static_cast<unsigned>( data[ i + 1 ] < data[ i ] ); }
                if ( descents != 0 ) { return false; }
                at = end;
            }
            return true;
        } else {
            return std::ranges::is_sorted( keys );
        }
    }

    template <typename Range, typename Visitor>
    static decltype( auto ) visit_keys( Range const & keys, Visitor & v ) {
        if ( is_ascending( keys ) ) { return visit_sorted( keys, v ); }
        return v( unsorted_keys_tag{}, keys );
    }

    template <typename Range, typename Visitor>
    static decltype( auto ) sorted_copy_visit( Range const & keys, Visitor & v ) {
        heap_vector<std::ranges::range_value_t<Range const>> copy;
        if constexpr ( std::ranges::sized_range<Range const> ) { copy.reserve( static_cast<std::uint32_t>( std::ranges::size( keys ) ) ); }
        for ( auto const element : keys ) { copy.push_back( element ); }
        sort_keys( copy );
        return visit_sorted( copy, v );
    }

    template <typename E>
    [[nodiscard]] static constexpr bool in_domain( E const element ) noexcept {
        if constexpr ( std::numeric_limits<E>::digits <= std::numeric_limits<key_type>::digits ) {
            return true;
        } else {
            return element <= static_cast<E>( std::numeric_limits<key_type>::max() );
        }
    }

    // ---- container level --------------------------------------------------------------------------------

    [[nodiscard]] static bool is_full( auto const & piece ) noexcept { return piece.cardinality() == chunk_capacity; }
    // For assertions: whether a container that `piece` was applied to is its own. A piece that stands for several containers
    // may leave a container that loses nothing as it is, shared.
    [[nodiscard]] static bool owns_its_payload( handle_type const & slot, handle_type const & piece ) noexcept { return slot.payload_is_unshared() && !slot.shares_payload_with( piece ); }
    [[nodiscard]] static bool owns_its_payload( handle_type const &, auto const & ) noexcept { return true; }

    // Whether a bitset that an operation leaves below the array limit becomes an array. A difference's always does. An
    // intersection's does against bit words, keys or a key range, as the reference leaves it; against the chunks of a
    // bitmap it does not (the rule of the walk of bitmap against bitmap: an intersection is the accumulator of a fold, and an
    // array accumulator loses the dense kernels of every later pair). tuning.hpp has limits of its own for the AND of two bitmaps.
    template <typename Source>
    static constexpr bool and_demotes_sparse_bitsets{ !is_store_source_v<Source> };

    [[nodiscard]] static constexpr bool demotes_sparse_result( set_operation const op, bool const and_demotes ) noexcept {
        return op == set_operation::bit_andnot || ( op == set_operation::bit_and && and_demotes );
    }

    // `lhs op rhs` for the shrinking operations, by the kernel of the pair that writes straight into a payload the table
    // retired (the way the walk of bitmap against bitmap builds its results) instead of building a container and copying
    // it. Where that walk shares an operand's container as the result (against a saturated bitset or a full-domain run)
    // this computes the intersection: a piece is never kept. Returns whether the pair has such a kernel.
    static bool combine_with_kernel( Bitmap & self, handle_type const & lhs, handle_type const & rhs, set_operation const op, handle_type & out );

    // `lhs op rhs` as a legal container of the bitmap's container set.
    [[nodiscard]] static handle_type combine( Bitmap & self, handle_type const & lhs, handle_type const & rhs, set_operation const op, bool const and_demotes );

    // `slot = slot op piece` for the shrinking operations (and, and-not). A container of ours that nobody else
    // holds is changed in place where the result is a subset of it and the kernels of bitmap against bitmap
    // do so (bitset against bitset, an array filtered by a bitset or a run, small array against array, a bitset
    // lessened by an array); everything else is computed into fresh storage.
    static void combine_into( Bitmap & self, handle_type & slot, handle_type const & piece, set_operation const op, bool const and_demotes );
    // The same for a piece that stands for several containers and applies itself (union_of_many).
    template <typename Piece>
    static void combine_into( Bitmap & self, handle_type & slot, Piece & piece, set_operation const op, bool ) requires requires { piece.combine_into( self, slot, op ); } { piece.combine_into( self, slot, op ); }

    // `slot = slot | piece` and `slot = slot ^ piece` for the containers of one key (the bitmap's own kernels, which the
    // library holds: they are not callable from a program that does not have their bodies).
    static void union_piece( Bitmap & self, handle_type & slot, handle_type const & piece, small_array_values<low_type> & scratch );
    static void xor_piece( Bitmap & self, handle_type & slot, handle_type const & piece );
    // Whether two containers of one key share a value.
    [[nodiscard]] static bool pieces_intersect( handle_type const & slot, handle_type const & piece );

    // The header of an array that was filtered in place; an array filtered to nothing becomes an empty container.
    template <typename ArrayRef>
    static void finish_filtered( handle_type & slot, ArrayRef & array ) noexcept {
        if ( array.values.empty() ) { slot = handle_type{}; } else { array.sync_header(); }
    }

    // An owning container of the contents of a piece (which views memory that is not ours).
    [[nodiscard]] static handle_type own( handle_type const & piece );

    // The piece is one run (an interval cut to a chunk): [first, last].
    [[nodiscard]] static bool is_single_run( handle_type const & piece ) noexcept { return piece.holds_run() && piece.count() == 1; }

    // Whether `slot` holds a value of [first, last]: a search of its sorted values or runs, a masked word scan.
    [[nodiscard]] static bool any_in_range( handle_type const & slot, low_type const first, low_type const last ) noexcept;

    // How many values of `slot` are in [first, last].
    [[nodiscard]] static size_type count_in_range( handle_type const & slot, low_type const first, low_type const last ) noexcept;

    // |lhs ∩ rhs|
    [[nodiscard]] static size_type and_card( handle_type const & lhs, handle_type const & rhs ) noexcept;

    // Whether every value of [first, last] is in `slot`, stopping at the first one that is not.
    [[nodiscard]] static bool covers_range( handle_type const & slot, low_type const first, low_type const last ) noexcept;

    // Whether every value of `piece` is in `slot`, stopping at the first one that is not.
    [[nodiscard]] static bool covers( handle_type const & slot, handle_type const & piece ) noexcept;

    // The smallest and largest value of a non-empty container, read without touching its header (a bitset's
    // endpoints are maintained lazily, which a read of a shared bitmap must not do).
    [[nodiscard]] static std::pair<low_type, low_type> bounds_of( handle_type const & container ) noexcept;

    // Whether every value of `slot` is in `piece`.
    [[nodiscard]] static bool within( handle_type const & slot, handle_type const & piece ) noexcept;

    // ---- the merge walk ---------------------------------------------------------------------------------

    // Calls `visit( cursor, piece )` for each pair of a chunk of `self` and a non-empty piece of the same key,
    // in ascending order, until it returns false. Either side jumps over the other's absent keys.
    template <typename Self, typename Source, typename Visit>
    [[ gnu::always_inline ]] static void leapfrog( Self & self, Source & source, Visit && visit ) {
        auto at{ self.chunks_.begin() };
        while ( at != self.chunks_.end() && !source.at_end() ) {
            auto const self_key  { self.chunks_.key( at ) };
            auto const source_key{ source.key() };
            if ( self_key < source_key ) {
                at = self.chunks_.lower_bound( source_key, at );
            } else if ( source_key < self_key ) {
                source.seek( self_key );
            } else {
                auto & piece{ source.piece() };
                if ( piece.cardinality() != 0 && !visit( at, piece ) ) { return; }
                ++at;
                source.advance();
            }
        }
    }

    // ---- stream operations ------------------------------------------------------------------------------

    template <typename Source>
    static void and_stream( Bitmap & self, Source & source ) {
        size_type new_size{ 0 };
        typename store_type::template rewriter<true> rewrite{ self.chunks_ };
        // A walk that an allocation failure stops keeps the result of the chunks it has reached and the chunks it has
        // not as they are.
        auto current{ self.chunks_.begin() };
        failure_guard keep_the_rest{ [ & ]() noexcept {
            for ( ; current != self.chunks_.end(); ++current ) {
                if ( auto const kept{ self.chunks_.slot( current ).cardinality() }; kept != 0 ) {
                    new_size += kept;
                    rewrite.keep( current );
                }
            }
            rewrite.finish();
            self.size_ = new_size;
        } };
        leapfrog( self, source, [ & ]( cursor const at, auto & piece ) {
            current = at;
            auto & slot{ self.chunks_.slot( at ) };
            if ( is_full( piece ) ) {
                new_size += slot.cardinality();
                rewrite.keep( at );
            } else {
                combine_into( self, slot, piece, set_operation::bit_and, and_demotes_sparse_bitsets<Source> );
                assert( owns_its_payload( slot, piece ) && "an intersection keeps its operand's container" );
                if ( slot.cardinality() != 0 ) {
                    new_size += slot.cardinality();
                    rewrite.keep( at );
                }
            }
            return true;
        } );
        keep_the_rest.dismiss();
        rewrite.finish();
        self.size_ = new_size;
    }

    // `self & source` as a new bitmap in `out` (cleared first, its table and the payloads it parked kept for reuse): only the
    // chunks both hold are visited and `self` is not copied. Every container of the result is built in `out`'s own
    // storage; none is shared with `self` or with the source (a full piece is `self`'s container, copied).
    template <typename Source>
    static void and_stream_into( Bitmap const & self, Source & source, Bitmap & out ) {
        assert( &out != &self );
        out.clear_keep_capacity();
        leapfrog( self, source, [ & ]( cursor const at, handle_type const & piece ) {
            auto const & slot{ self.chunks_.slot( at ) };
            auto result{ is_full( piece ) ? own( slot ) : combine( out, slot, piece, set_operation::bit_and, and_demotes_sparse_bitsets<Source> ) };
            if ( auto const count{ result.cardinality() }; count != 0 ) {
                out.chunks_.push_back( self.chunks_.key( at ), std::move( result ) );
                out.size_ += count;
            }
            return true;
        } );
    }

    // `self - source` as a new bitmap in `out` (cleared first, its table and the payloads it parked kept for reuse): the chunks
    // `self` holds and the source lacks are copied, the others are combined with their piece, and only what is kept is built.
    // Every container of the result is built in `out`'s own storage; none is shared with `self` or with the source.
    template <typename Source>
    static void andnot_stream_into( Bitmap const & self, Source & source, Bitmap & out ) {
        assert( &out != &self );
        out.clear_keep_capacity();
        for ( auto at{ self.chunks_.begin() }; at != self.chunks_.end(); ++at ) {
            auto const key{ self.chunks_.key( at ) };
            auto const & slot{ self.chunks_.slot( at ) };
            source.seek( key );
            handle_type result;
            if ( !source.at_end() && source.key() == key && source.piece().cardinality() != 0 ) {
                auto const & piece{ source.piece() };
                if ( is_full( piece ) ) { continue; }
                result = combine( out, slot, piece, set_operation::bit_andnot, true );
            } else {
                result = own( slot );
            }
            if ( auto const count{ result.cardinality() }; count != 0 ) {
                out.chunks_.push_back( key, std::move( result ) );
                out.size_ += count;
            }
        }
    }

    template <typename Source>
    static void andnot_stream( Bitmap & self, Source & source ) {
        bool any_empty{ false };
        // The rewrite that drops the chunks the walk empties begins first, so a walk that an allocation failure stops
        // drops them too; the count is then taken anew.
        typename store_type::template rewriter<false> drop{ self.chunks_ };
        failure_guard drop_emptied{ [ & ]() noexcept {
            keep_nonempty_chunks( self, drop );
            self.repair_cardinality();
        } };
        leapfrog( self, source, [ & ]( cursor const at, auto & piece ) {
            auto & slot{ self.chunks_.slot( at ) };
            auto const before{ slot.cardinality() };
            if ( is_full( piece ) ) { slot = handle_type{}; } else { combine_into( self, slot, piece, set_operation::bit_andnot, true ); }
            assert( owns_its_payload( slot, piece ) && "a difference keeps its operand's container" );
            self.size_ -= before - slot.cardinality();
            any_empty |= slot.cardinality() == 0;
            return true;
        } );
        drop_emptied.dismiss();
        if ( any_empty ) { keep_nonempty_chunks( self, drop ); }
    }

    template <typename Source>
    static void or_stream( Bitmap & self, Source & source ) {
        std::vector<std::pair<chunk_type, handle_type>> added;
        size_type added_size{ 0 };
        small_array_values<low_type> union_scratch;
        // A union that an allocation failure stops leaves every chunk holding at least what it held: the count is
        // taken anew.
        failure_guard recount{ [ & ]() noexcept { self.repair_cardinality(); } };
        auto at{ self.chunks_.begin() };
        while ( !source.at_end() ) {
            auto const key{ source.key() };
            if ( at != self.chunks_.end() && self.chunks_.key( at ) < key ) { at = self.chunks_.lower_bound( key, at ); }
            auto const & piece{ source.piece() };
            if ( auto const cardinality{ piece.cardinality() }; cardinality != 0 ) {
                if ( at != self.chunks_.end() && self.chunks_.key( at ) == key ) {
                    auto & slot{ self.chunks_.slot( at ) };
                    auto const before{ slot.cardinality() };
                    if ( is_full( piece ) ) { slot = own( piece ); } else { union_piece( self, slot, piece, union_scratch ); }
                    assert( !slot.shares_payload_with( piece ) && "a union keeps its operand's container" );
                    self.size_ += slot.cardinality() - before;
                    ++at;
                } else {
                    added.emplace_back( key, own( piece ) );
                    added_size += cardinality;
                }
            }
            source.advance();
        }
        self.size_ += added_size;
        insert_added( self, added );
        recount.dismiss();
    }

    // `container ^ piece` for a piece that is an interval cut to its chunk (one run): the flip of that range of the
    // container, which every container form has a kernel for. An absent chunk is an empty container. So an interval
    // is flipped in one pass over the chunks it covers, whatever the chunks hold.
    [[nodiscard]] static handle_type flip_piece( handle_type && container, handle_type const & piece );

    template <typename Source>
    static void xor_stream( Bitmap & self, Source & source ) {
        std::vector<std::pair<chunk_type, handle_type>> added;
        size_type added_size{ 0 };
        bool any_empty{ false };
        // The rewrite that drops the chunks the walk empties begins first, so a walk that an allocation failure stops
        // drops them too; the count is then taken anew.
        typename store_type::template rewriter<false> drop{ self.chunks_ };
        failure_guard drop_emptied{ [ & ]() noexcept {
            keep_nonempty_chunks( self, drop );
            self.repair_cardinality();
        } };
        auto at{ self.chunks_.begin() };
        while ( !source.at_end() ) {
            auto const key{ source.key() };
            if ( at != self.chunks_.end() && self.chunks_.key( at ) < key ) { at = self.chunks_.lower_bound( key, at ); }
            auto const & piece{ source.piece() };
            if ( auto const cardinality{ piece.cardinality() }; cardinality != 0 ) {
                if ( at != self.chunks_.end() && self.chunks_.key( at ) == key ) {
                    auto & slot{ self.chunks_.slot( at ) };
                    // both sides are non-empty: the kernel's shortcut for an empty side (a copy of the other) is not reached
                    assert( slot.cardinality() != 0 );
                    self.size_ -= slot.cardinality();
                    if constexpr ( is_interval_source_v<Source> ) { slot = flip_piece( std::move( slot ), piece ); } else { xor_piece( self, slot, piece ); }
                    assert( !slot.shares_payload_with( piece ) && "an exclusive-or keeps its operand's container" );
                    self.size_ += slot.cardinality();
                    any_empty |= slot.cardinality() == 0;
                    ++at;
                } else {
                    if constexpr ( is_interval_source_v<Source> ) { added.emplace_back( key, flip_piece( handle_type{}, piece ) ); } else { added.emplace_back( key, own( piece ) ); }
                    added_size += cardinality;
                }
            }
            source.advance();
        }
        if ( any_empty ) { keep_nonempty_chunks( self, drop ); }
        drop_emptied.dismiss();
        failure_guard recount{ [ & ]() noexcept { self.repair_cardinality(); } };
        self.size_ += added_size;
        insert_added( self, added );
        recount.dismiss();
    }

    template <typename Source>
    [[nodiscard]] static size_type xor_cardinality_stream( Bitmap const & self, Source & source ) {
        size_type common{ 0 };
        size_type total { 0 };
        auto at{ self.chunks_.begin() };
        while ( !source.at_end() ) {
            auto const key{ source.key() };
            auto const & piece{ source.piece() };
            if ( auto const cardinality{ piece.cardinality() }; cardinality != 0 ) {
                total += cardinality;
                if ( at != self.chunks_.end() && self.chunks_.key( at ) < key ) { at = self.chunks_.lower_bound( key, at ); }
                if ( at != self.chunks_.end() && self.chunks_.key( at ) == key ) {
                    auto const & slot{ self.chunks_.slot( at ) };
                    common += is_full( piece ) ? size_type{ slot.cardinality() } : and_card( slot, piece );
                }
            }
            source.advance();
        }
        return self.size_ + total - 2 * common;
    }

    template <typename Source>
    [[nodiscard]] static bool intersects_stream( Bitmap const & self, Source & source ) {
        bool found{ false };
        leapfrog( self, source, [ & ]( cursor const at, handle_type const & piece ) {
            auto const & slot{ self.chunks_.slot( at ) };
            if ( is_full( piece ) ) {
                found = true;
            } else if ( is_single_run( piece ) ) {
                auto const run{ piece.as_run().runs.front() };
                found = any_in_range( slot, run.begin, run.end );
            } else {
                found = pieces_intersect( slot, piece );
            }
            return !found;
        } );
        return found;
    }

    // The same for sorted keys, none of which is gathered into a piece.
    template <typename Source>
    [[nodiscard]] static bool intersects_keys( Bitmap const & self, Source & source ) {
        auto at{ self.chunks_.begin() };
        if ( at == self.chunks_.end() || source.at_end() ) { return false; }
        // Many keys over the whole bitmap mostly begin in its first chunk. The processor then goes on to the container at once,
        // without waiting for a search of the chunk table.
        if ( self.chunks_.key( at ) != source.key() ) {
            // find() is the faster search, and mostly the bitmap has the chunk of the first key
            at = self.chunks_.find( source.key() );
            if ( at == self.chunks_.end() ) { at = self.chunks_.lower_bound( source.key() ); }
        }
        while ( at != self.chunks_.end() && !source.at_end() ) {
            auto const key{ self.chunks_.key( at ) };
            if ( key < source.key() ) {
                at = self.chunks_.lower_bound( source.key(), at );
            } else if ( source.key() < key ) {   // also when keys of the chunk just left remain
                source.seek( key );
            } else if ( source.any_held_or_pass( self.chunks_.slot( at ) ) ) {
                return true;
            } else {
                ++at;
            }
        }
        return false;
    }

    template <typename Source>
    [[nodiscard]] [[ gnu::always_inline ]] static size_type and_cardinality_stream( Bitmap const & self, Source & source ) {
        size_type count{ 0 };
        leapfrog( self, source, [ & ]( cursor const at, handle_type const & piece ) {
            auto const & slot{ self.chunks_.slot( at ) };
            count += is_full( piece ) ? size_type{ slot.cardinality() } : and_card( slot, piece );
            return true;
        } );
        return count;
    }

    // Whether the operand holds every key of `self`.
    template <typename Source>
    [[nodiscard]] static bool subset_stream( Bitmap const & self, Source & source ) {
        auto at{ self.chunks_.begin() };
        while ( at != self.chunks_.end() ) {
            if ( source.at_end() ) { return false; }
            auto const self_key  { self.chunks_.key( at ) };
            auto const source_key{ source.key() };
            if ( source_key < self_key ) { source.seek( self_key ); continue; }
            if ( self_key < source_key ) { return false; }
            auto const & piece{ source.piece() };
            if ( piece.cardinality() == 0 ) { source.advance(); continue; }
            auto const & slot{ self.chunks_.slot( at ) };
            if ( !is_full( piece ) && !within( slot, piece ) ) { return false; }
            ++at;
            source.advance();
        }
        return true;
    }

    // Whether `self` holds every key of the operand; the operand's total cardinality is added to `total`
    // while it holds.
    template <typename Source>
    [[nodiscard]] static bool superset_stream( Bitmap const & self, Source & source, size_type & total ) {
        auto at{ self.chunks_.begin() };
        while ( !source.at_end() ) {
            auto const key{ source.key() };
            auto const & piece{ source.piece() };
            auto const cardinality{ piece.cardinality() };
            if ( cardinality == 0 ) { source.advance(); continue; }
            if ( at != self.chunks_.end() && self.chunks_.key( at ) < key ) { at = self.chunks_.lower_bound( key, at ); }
            if ( at == self.chunks_.end() || self.chunks_.key( at ) != key ) { return false; }
            auto const & slot{ self.chunks_.slot( at ) };
            if ( is_full( piece ) ? slot.cardinality() != chunk_capacity : !covers( slot, piece ) ) { return false; }
            total += cardinality;
            ++at;
            source.advance();
        }
        return !source.truncated();
    }

    // Removes the chunks whose container went empty.
    static void drop_empty_chunks( Bitmap & self );

    // drop_empty_chunks() with a rewrite of the table that has begun and written nothing yet: it cannot fail.
    static void keep_nonempty_chunks( Bitmap & self, typename store_type::template rewriter<false> & rewrite ) noexcept;

    // Puts the chunks an or_stream collected (ascending, none present) into the table.
    static void insert_added( Bitmap & self, std::vector<std::pair<chunk_type, handle_type>> & added );

    // ---- probe operations (unsorted keys) ---------------------------------------------------------------

    template <typename Range>
    [[nodiscard]] static heap_vector<key_type> contained_keys( Bitmap const & self, Range const & keys ) {
        heap_vector<key_type> hits;
        for ( auto const element : keys ) {
            if ( in_domain( element ) && self.contains( static_cast<key_type>( element ) FRSR_ROARING_ASCENDING_ARGUMENT ) ) { hits.push_back( static_cast<key_type>( element ) ); }
        }
        std::ranges::sort( hits );
        return hits;
    }

    template <typename Range>
    static void and_probe( Bitmap & self, Range const & keys ) {
        if ( self.empty() ) { return; }
        auto const hits{ contained_keys( self, keys ) };
        Bitmap result;
        result.add_sorted_many( { hits.data(), hits.size() } );
        self.swap( result );
    }

    template <typename Range>
    [[nodiscard]] static bool intersects_probe( Bitmap const & self, Range const & keys ) {
        if ( self.empty() ) { return false; }
        for ( auto const element : keys ) {
            if ( in_domain( element ) && self.contains( static_cast<key_type>( element ) FRSR_ROARING_ASCENDING_ARGUMENT ) ) { return true; }
        }
        return false;
    }

    template <typename Range>
    [[nodiscard]] static size_type and_cardinality_probe( Bitmap const & self, Range const & keys ) {
        if ( self.empty() ) { return 0; }
        auto hits{ contained_keys( self, keys ) };
        return static_cast<size_type>( std::unique( hits.begin(), hits.end() ) - hits.begin() );
    }

    template <typename Range>
    [[nodiscard]] static bool superset_probe( Bitmap const & self, Range const & keys ) {
        for ( auto const element : keys ) {
            if ( !in_domain( element ) || !self.contains( static_cast<key_type>( element ) FRSR_ROARING_ASCENDING_ARGUMENT ) ) { return false; }
        }
        return true;
    }

    // ---- the operations ---------------------------------------------------------------------------------

    template <typename Operand>
    static void and_with( Bitmap & self, Operand const & operand ) {
        visit( operand, overloaded{
            [ & ]( auto & source ) { and_stream( self, source ); },
            [ & ]( unsorted_keys_tag, auto const & keys ) {
                if ( probe_is_cheaper( keys ) ) {
                    and_probe( self, keys );
                } else {
                    auto merge{ overloaded{ [ & ]( auto & source ) { and_stream( self, source ); } } };
                    sorted_copy_visit( keys, merge );
                }
            }
        } );
    }

    template <typename Operand>
    static void or_with( Bitmap & self, Operand const & operand ) {
        visit( operand, overloaded{
            [ & ]( auto & source ) { or_stream( self, source ); },
            [ & ]( unsorted_keys_tag, auto const & keys ) {
                auto merge{ overloaded{ [ & ]( auto & source ) { or_stream( self, source ); } } };
                sorted_copy_visit( keys, merge );
            }
        } );
    }

    template <typename Operand>
    static void andnot_with( Bitmap & self, Operand const & operand ) {
        visit( operand, overloaded{
            [ & ]( auto & source ) { andnot_stream( self, source ); },
            [ & ]( unsorted_keys_tag, auto const & keys ) {
                auto merge{ overloaded{ [ & ]( auto & source ) { andnot_stream( self, source ); } } };
                sorted_copy_visit( keys, merge );
            }
        } );
    }

    template <typename Operand>
    static void xor_with( Bitmap & self, Operand const & operand ) {
        visit( operand, overloaded{
            [ & ]( auto & source ) { xor_stream( self, source ); },
            [ & ]( unsorted_keys_tag, auto const & keys ) {
                auto merge{ overloaded{ [ & ]( auto & source ) { xor_stream( self, source ); } } };
                sorted_copy_visit( keys, merge );
            }
        } );
    }

    template <typename Operand>
    [[nodiscard]] static size_type xor_cardinality( Bitmap const & self, Operand const & operand ) {
        return visit( operand, overloaded{
            [ & ]( auto & source ) { return xor_cardinality_stream( self, source ); },
            [ & ]( unsorted_keys_tag, auto const & keys ) {
                auto merge{ overloaded{ [ & ]( auto & source ) { return xor_cardinality_stream( self, source ); } } };
                return sorted_copy_visit( keys, merge );
            }
        } );
    }

    template <typename Operand>
    [[nodiscard]] static bool intersects( Bitmap const & self, Operand const & operand ) {
        return visit( operand, overloaded{
            [ & ]<typename Source>( Source & source ) {
                if constexpr ( is_keys_source_v<Source> ) { return intersects_keys( self, source ); } else { return intersects_stream( self, source ); }
            },
            [ & ]( unsorted_keys_tag, auto const & keys ) { return intersects_probe( self, keys ); }
        } );
    }

    // |self ∩ interval|: the chunks the interval covers entirely add their cardinality, only its end chunks are
    // counted (as CRoaring's range cardinality does).
    [[nodiscard]] static size_type and_cardinality_interval( Bitmap const & self, key_range const range );

    template <typename Operand>
    [[nodiscard]] static size_type and_cardinality( Bitmap const & self, Operand const & operand ) {
        if constexpr ( std::same_as<Operand, key_range> ) {
            return and_cardinality_interval( self, operand );
        } else {
            return visit( operand, overloaded{
                [ & ]( auto & source ) { return and_cardinality_stream( self, source ); },
                [ & ]( unsorted_keys_tag, auto const & keys ) {
                    if ( probe_is_cheaper( keys ) ) { return and_cardinality_probe( self, keys ); }
                    auto merge{ overloaded{ [ & ]( auto & source ) { return and_cardinality_stream( self, source ); } } };
                    return sorted_copy_visit( keys, merge );
                }
            } );
        }
    }

    template <typename Operand>
    [[nodiscard]] static bool is_subset_of( Bitmap const & self, Operand const & operand ) {
        if ( self.empty() ) { return true; }
        // a bitmap with more keys than the one it is asked to lie in does not: known from the sizes, as for two bitmaps
        if constexpr ( is_typed_view_v<Operand> ) { if ( self.size() > operand.get().size() ) { return false; } }
        auto visitor{ overloaded{ [ & ]( auto & source ) { return subset_stream( self, source ); } } };
        if constexpr ( key_sequence<Operand> ) {
            // the operand has to be seen as a set: an unsorted range is sorted (a copy) first
            return visit( operand, overloaded{
                [ & ]( auto & source ) { return subset_stream( self, source ); },
                [ & ]( unsorted_keys_tag, auto const & keys ) {
                    auto sorted_visitor{ overloaded{ [ & ]( auto & source ) { return subset_stream( self, source ); } } };
                    return sorted_copy_visit( keys, sorted_visitor );
                }
            } );
        } else {
            return visit( operand, visitor );
        }
    }

    // Whether every key of the interval is held: each chunk it touches has to be there, and only its end chunks are
    // looked into (as CRoaring's contains_range does), the ones it covers entirely have to be full.
    [[nodiscard]] static bool is_superset_of_interval( Bitmap const & self, key_range const range );

    template <typename Operand>
    [[nodiscard]] static bool is_superset_of( Bitmap const & self, Operand const & operand ) {
        if constexpr ( std::same_as<Operand, key_range> ) {
            return is_superset_of_interval( self, operand );
        } else {
            if constexpr ( is_typed_view_v<Operand> ) { if ( operand.get().size() > self.size() ) { return false; } }
            return visit( operand, overloaded{
                [ & ]( auto & source ) { size_type total{ 0 }; return superset_stream( self, source, total ); },
                [ & ]( unsorted_keys_tag, auto const & keys ) { return superset_probe( self, keys ); }
            } );
        }
    }

    template <typename Operand>
    [[nodiscard]] static bool equals( Bitmap const & self, Operand const & operand ) {
        if constexpr ( is_typed_view_v<Operand> ) { if ( operand.get().size() != self.size() ) { return false; } }
        auto const test{ [ & ]( auto & source ) {
            size_type total{ 0 };
            return superset_stream( self, source, total ) && total == self.size_;
        } };
        if constexpr ( key_sequence<Operand> ) {
            return visit( operand, overloaded{
                test,
                [ & ]( unsorted_keys_tag, auto const & keys ) {
                    auto sorted_visitor{ overloaded{ test } };
                    return sorted_copy_visit( keys, sorted_visitor );
                }
            } );
        } else {
            return visit( operand, overloaded{ test } );
        }
    }

    template <interop_op Op, typename Self, typename Operand>
    static decltype( auto ) run( Self & self, Operand const & operand ) {
        if constexpr      ( Op == interop_op::and_with        ) { return and_with       ( self, operand ); }
        else if constexpr ( Op == interop_op::or_with         ) { return or_with        ( self, operand ); }
        else if constexpr ( Op == interop_op::andnot_with     ) { return andnot_with    ( self, operand ); }
        else if constexpr ( Op == interop_op::xor_with        ) { return xor_with       ( self, operand ); }
        else if constexpr ( Op == interop_op::xor_cardinality ) { return xor_cardinality( self, operand ); }
        else if constexpr ( Op == interop_op::and_cardinality ) { return and_cardinality( self, operand ); }
        else if constexpr ( Op == interop_op::intersects      ) { return intersects     ( self, operand ); }
        else if constexpr ( Op == interop_op::is_subset_of    ) { return is_subset_of   ( self, operand ); }
        else if constexpr ( Op == interop_op::is_superset_of  ) { return is_superset_of ( self, operand ); }
        else                                                    { return equals         ( self, operand ); }
    }

    // against another bitmap

    [[nodiscard]] static bool intersects( Bitmap const & self, Bitmap const & other ) {
        store_source source{ other.chunks_ };
        return intersects_stream( self, source );
    }
    [[nodiscard]] static size_type and_cardinality( Bitmap const & self, Bitmap const & other ) {
        store_source source{ other.chunks_ };
        return and_cardinality_stream( self, source );
    }
    [[nodiscard]] static bool is_subset_of( Bitmap const & self, Bitmap const & other ) {
        if ( self.size_ > other.size_ ) { return false; }
        store_source source{ other.chunks_ };
        return subset_stream( self, source );
    }
};

} // namespace frsr::roaring::detail
