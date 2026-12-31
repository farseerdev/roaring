#pragma once

// andnot_many_in_place and and_any_in_place: a bitmap minus, or intersected with, the union of many others. The union is
// never made as a bitmap. The operands' containers are listed by the chunk of this bitmap that they meet, and each of these
// chunks is changed by all of its containers at once. This header is internal to the library (see bitmap_definitions.hpp,
// which includes it).

namespace frsr::roaring {

// The union of the operands as a source of the walks of interop_engine: its piece for a chunk is the list of the containers
// that the operands hold there, and is applied by combine_into() below. It owns the scratch block for all chunks.
FRSR_ROARING_BITMAP_TEMPLATE
class FRSR_ROARING_BITMAP::union_of_many {
    using engine     = detail::interop_engine<bitmap>;
    using run_type   = ::frsr::roaring::run<low_type>;
    using kind       = detail::container_kind;
    using bitset_ref = detail::bitset_ref<layout_type, CowPolicy>;

    // The count of words whose bits have not been counted, for what asks only whether there are none, enough or all.
    static constexpr std::uint32_t not_quite_full{ static_cast<std::uint32_t>( layout_type::low_domain_size - 1 ) };

    // A container that an operand holds for a chunk, in the list of that chunk.
    struct listed {
        handle_type const * container;
        listed      const * next;
    };
    // The non-empty containers of one chunk.
    struct chunk_list {
        chunk_type                 key;
        bool                       any_full;     // one holds the whole chunk
        listed const *             first;
        chunk_list *               next_chunk;   // the chunk that follows in the same bucket
        std::size_t                containers;
        std::size_t                values;       // the sum of the cardinalities: at least that of the union
        std::array<std::size_t, 3> stored;       // by kind: how many values, runs and words the containers hold

        [[nodiscard]] std::size_t of( kind const form ) const noexcept { return stored[ std::to_underlying( form ) ]; }
        [[nodiscard]] bool only_arrays() const noexcept { return of( kind::array ) == values; }
        [[nodiscard]] bool any_bitset () const noexcept { return of( kind::bitset ) != 0; }
    };

public:
    // `chunks_of_operands`: how many chunks the operands hold together.
    union_of_many( chunk_store_type const & mine, std::span<bitmap const * const> const others, std::size_t const chunks_of_operands )
        : buckets_{ std::bit_ceil( std::min( mine.size(), chunks_of_operands ) ) }
        , chunks_ { std::min( mine.size(), chunks_of_operands ) }
        , listed_ { std::min( mine.size() * others.size(), chunks_of_operands ) }
    {
        std::size_t const buckets{ std::bit_ceil( std::min( mine.size(), chunks_of_operands ) ) };
        // The bucket of a key: the top bits of its product, because the keys of the chunks may all end in the same bits.
        auto const bucket_of{ [ shift = std::countl_zero( std::uint64_t{ buckets } ) ]( chunk_type const key ) { return static_cast<std::size_t>( key * std::uint64_t{ 0x9E37'79B9'7F4A'7C15 } >> shift >> 1U ); } };
        std::fill_n( buckets_.data, buckets, nullptr );
        auto * chunks_end{ chunks_.data };
        auto * listed_end{ listed_.data };
        // From the last operand to the first, so that each list, which grows at its head, has the first one's container in front.
        for ( auto other{ others.rbegin() }; other != others.rend(); ++other ) {
            if ( *other == nullptr ) { continue; }
            auto const & theirs{ ( *other )->chunks_ };
            auto from{ mine.begin() };
            for ( auto at{ theirs.begin() }; at != theirs.end(); ) {
                auto const key{ theirs.key( at ) };
                auto & bucket{ buckets_.data[ bucket_of( key ) ] };
                auto * chunk{ bucket };
                while ( chunk != nullptr && chunk->key != key ) { chunk = chunk->next_chunk; }
                if ( chunk == nullptr ) {
                    from = mine.lower_bound( key, from );
                    if ( from == mine.end() ) { break; }
                    if ( auto const my_key{ mine.key( from ) }; my_key != key ) {
                        at = theirs.lower_bound( my_key, at );
                        continue;
                    }
                    chunk = std::construct_at( chunks_end++, chunk_list{ .key = key, .next_chunk = bucket } );
                    bucket = chunk;
                }
                auto const & container{ theirs.slot( at ) };
                ++at;
                std::size_t const cardinality{ container.cardinality() };
                if ( cardinality == 0 ) { continue; }
                chunk->first = std::construct_at( listed_end++, &container, chunk->first );
                chunk->values += cardinality;
                chunk->any_full |= cardinality == layout_type::low_domain_size;
                ++chunk->containers;
                chunk->stored[ std::to_underlying( container.kind() ) ] += container.count();
            }
        }
        std::ranges::sort( chunks_.data, chunks_end, {}, &chunk_list::key );
        current_ = chunks_.data;
        end_     = chunks_end;
    }
    union_of_many( union_of_many const & ) = delete;

    [[nodiscard]] bool       at_end () const noexcept { return current_ == end_; }
    [[nodiscard]] chunk_type key    () const noexcept { return current_->key; }
    void                     advance() noexcept { ++current_; }
    void                     seek   ( chunk_type const key ) noexcept { while ( !at_end() && current_->key < key ) { ++current_; } }
    // The source is its own piece: the list it stands at.
    [[nodiscard]] union_of_many & piece() noexcept { return *this; }
    // Of the union: the whole chunk when it is known to be full, else an estimate below that.
    [[nodiscard]] size_type cardinality() const noexcept {
        return current_->any_full ? layout_type::low_domain_size : std::min<size_type>( current_->values, not_quite_full );
    }

    // slot = slot op the union.
    void combine_into( bitmap & self, handle_type & slot, detail::set_operation const op ) {
        chunk_list const & all{ *current_ };
        auto const pair{ [ & ]( handle_type const & piece ) { engine::combine_into( self, slot, piece, op, false ); } };
        bool const intersection{ op == detail::set_operation::bit_and };
        bool const held_runs   { slot.holds_run() };
        auto const entries{ all.of( kind::array ) + all.of( kind::run ) };
        if ( all.containers == 1 ) {
            pair( *all.first->container );
        } else if ( ( intersection || held_runs || all.of( kind::array ) == 0 ) && !all.any_bitset() && entries <= detail::union_of_many_gathered_entries ) {
            pair( gather_entries( all ) );
        } else if ( held_runs && !all.any_bitset() && all.containers == 2 ) {
            pair( unite( self, *all.first->container, *all.first->next->container ) );
        } else if ( intersection ) {
            intersect( self, slot, all );
        } else {
            subtract( self, slot, all );
        }
        // Runs stay runs where they are the shorter form, which is not asked when many single values are applied to them.
        if ( held_runs && !slot.holds_run() && slot.cardinality() != 0 && !all.only_arrays() ) {
            slot = optimize_container_for_policy<run_selection_eager>( std::move( slot ) );
        }
    }

private:
    // The container at the head of what is left of a list, which it leaves. The next one is read soon.
    [[nodiscard]] static handle_type const & take( listed const * & at ) noexcept {
        auto const & container{ *at->container };
        at = at->next;
        if ( at != nullptr ) { at->container->prefetch_payload(); }
        return container;
    }

    // ---- what the ways cost; the unit is the time in which the bit of one array value is set in the scratch block --------------

    enum class way : std::uint8_t {
        by_pair,  // one container after the other, by the kernel of the pair
        by_value, // each value of the array `slot` is looked up in the containers, up to the first that holds it
        by_bits   // the containers are gathered as bits in the scratch block, which is applied once
    };

    static constexpr size_type block_cost{ detail::union_of_many_block_cost };

    // Of gathering all containers of a chunk: 10 to reach one, 1 for a value, 4 for a run and 1 for each two words that it fills.
    [[nodiscard]] static size_type gather_cost( chunk_list const & all ) noexcept {
        return 10 * all.containers + all.of( kind::array )
             + 4 * all.of( kind::run ) + ( all.values - all.of( kind::array ) ) / 128
             + block_cost * all.of( kind::bitset ) / layout_type::word_count;
    }

    // The cheapest way to apply `left` of the containers of `all`, taking each as the average one.
    [[nodiscard]] static way cheapest_way( handle_type const & slot, chunk_list const & all, size_type const left, bool const has_pairs ) noexcept {
        if ( slot.holds_run() || !uses_default_container_set ) { return way::by_bits; }
        constexpr size_type find{ detail::union_of_many_search_cost };
        size_type const held  { slot.cardinality() };
        size_type const gather{ gather_cost( all ) * left / all.containers };
        if ( slot.holds_bitset() ) { return has_pairs && gather <= 10 * block_cost ? way::by_pair : way::by_bits; }
        size_type const by_bits { block_cost + held + gather };
        // A value is looked up in as many containers as it takes to find it, were the values spread evenly.
        size_type const lookups { held * std::min<size_type>( left, all.containers * layout_type::low_domain_size / all.values + 1 ) };
        size_type const bitsets { all.of( kind::bitset ) * left / layout_type::word_count / all.containers };
        size_type const by_value{ lookups * ( bitsets == left ? 4 : find ) };
        size_type const entries { ( all.of( kind::array ) + all.of( kind::run ) ) * left / all.containers };
        size_type const by_pair { find * left + std::min( find * std::min( held * left, entries ), 4 * ( held * left + entries ) ) + held * left / 32 + held * bitsets };
        if ( has_pairs && by_pair < std::min( by_value, by_bits ) ) { return way::by_pair; }
        return by_value < by_bits ? way::by_value : way::by_bits;
    }

    // ---- gathering -------------------------------------------------------------------------------------------------------------

    // The union of a few short arrays and runs, as one container that lies in this object: an array if all are arrays.
    [[nodiscard]] handle_type gather_entries( chunk_list const & all ) noexcept {
        if ( all.of( kind::run ) == 0 ) {
            auto * const values{ reinterpret_cast<low_type *>( entries_.data() ) };
            auto *       end   { values };
            for ( auto const * at{ all.first }; at != nullptr; ) { end = std::ranges::copy( take( at ).as_array().values, end ).out; }
            std::ranges::sort( values, end );
            auto const count{ static_cast<std::uint32_t>( std::unique( values, end ) - values ) };
            return handle_type::make_borrowed( kind::array, values, count, count );
        }
        auto * end{ entries_.data() };
        for ( auto const * at{ all.first }; at != nullptr; ) {
            auto const & container{ take( at ) };
            if ( container.holds_array() ) {
                end = std::ranges::transform( container.as_array().values, end, []( low_type const value ) { return run_type{ value, value }; } ).out;
            } else {
                end = std::ranges::copy( container.as_run().runs, end ).out;
            }
        }
        std::ranges::sort( entries_.data(), end, {}, &run_type::begin );
        detail::run_union_writer<layout_type> writer{ .out = entries_.data() };   // writes behind what is read
        writer.start( entries_.front().begin, entries_.front().end );
        for ( auto const * entry{ entries_.data() + 1 }; entry != end; ++entry ) { writer.add( entry->begin, entry->end ); }
        writer.finish();
        return handle_type::make_borrowed( kind::run, entries_.data(), static_cast<std::uint32_t>( writer.written ), static_cast<std::uint32_t>( writer.cardinality ) );
    }

    // The union of two arrays or runs is one kernel.
    [[nodiscard]] static handle_type unite( bitmap & self, handle_type const & first, handle_type const & second ) {
        if ( first.holds_run() || second.holds_run() ) { return engine::combine( self, first, second, detail::set_operation::bit_or, false ); }
        detail::small_array_values<low_type> scratch;
        return make_array_union_container_reusing( self.chunks_, first.as_array(), second.as_array(), scratch );
    }

    // Sets the bits of a container in a block, whose count is then stale, or clears them, and keeps the count.
    template <bool Set>
    static void apply( bitset_ref & words, handle_type const & container ) noexcept {
        switch ( container.kind() ) {
            case kind::array :
                if constexpr ( Set ) { set_values( words, container.as_array() ); }
                else                 { detail::difference_bitset_array_inplace <layout_type>( words, container.as_array() ); }
                break;
            case kind::run   :
                if constexpr ( Set ) { detail::set_runs_in_words<layout_type>( words.words.as_array(), container.as_run().runs ); }
                else                 { detail::apply_runs_to_bitset_inplace<false, layout_type>( words, container.as_run() ); }
                break;
            case kind::bitset:
                if constexpr ( Set ) { detail::or_bitset_bitset_inplace_lazy<layout_type>( words, container.as_bitset() ); }
                else                 { detail::combine_bitset_bitset_inplace<layout_type>( words, container.as_bitset(), detail::set_operation::bit_andnot ); }
                break;
        }
    }

    static void set_values( bitset_ref & words, detail::array_cref<layout_type, CowPolicy> const array ) noexcept {
        // Many operands with a few values each: the values are set without a branch on how many there are, the last one again
        // where there are fewer than a stride.
        constexpr std::size_t stride{ 4 };
        std::size_t const last{ array.values.size() - 1U };
        if ( last >= stride ) { return detail::or_array_into_bitset_inplace<true, layout_type>( words, array ); }
        auto const * const values{ array.values.data() };
        for ( std::size_t i{ 0 }; i < stride; ++i ) {
            std::size_t const value{ values[ std::min( i, last ) ] };
            words.words.as_array()[ value >> 6U ] |= std::uint64_t{ 1 } << ( value & 63U );
        }
    }

    // Applies the scratch block. An array is filtered by the words alone, so their bits are counted for the other kinds only.
    void apply_bits( bitmap & self, handle_type & slot, detail::set_operation const op ) {
        bits_.set_cardinality( slot.holds_array() ? not_quite_full : static_cast<std::uint32_t>( detail::popcount_words( block_.data(), block_.size() ) ) );
        engine::combine_into( self, slot, bits_, op, op == detail::set_operation::bit_andnot );
    }

    // ---- the two operations ----------------------------------------------------------------------------------------------------

    void intersect( bitmap & self, handle_type & slot, chunk_list const & all ) {
        if ( cheapest_way( slot, all, all.containers, false ) == way::by_value ) {
            keep_values( slot, all.first, true );
            return;
        }
        block_.fill( 0 );
        // Whether all of `slot` is covered already is asked when the containers are as large as it is, and again when they have
        // grown by a quarter and gathering them has cost as much as the question.
        size_type const question{ slot.holds_bitset() ? block_cost : slot.count() };
        size_type const step    { question * all.values / gather_cost( all ) };
        size_type       values  { 0 };
        size_type       enough  { slot.cardinality() };
        for ( auto const * at{ all.first }; at != nullptr; ) {
            auto const & container{ take( at ) };
            apply<true>( words_, container );
            values += container.cardinality();
            if ( values >= enough ) {
                bits_.set_cardinality( not_quite_full );
                if ( slot.holds_bitset() ? engine::within( slot, bits_ ) : engine::covers( bits_, slot ) ) { return; }
                enough = values + std::max( values / 4, step );
            }
        }
        apply_bits( self, slot, detail::set_operation::bit_and );
    }

    void subtract( bitmap & self, handle_type & slot, chunk_list const & all ) {
        // Taking out single values, bitsets or many runs is quicker from a bitset than from runs.
        if ( slot.holds_run() && ( all.only_arrays() || all.any_bitset() || slot.count() >= 100 ) ) {
            slot = detail::bitset_handle_from_runs<layout_type, CowPolicy>( std::as_const( slot ).as_run().runs );
        }
        auto const * at { all.first };
        size_type left  { all.containers };
        size_type enough{ 2 * layout_type::low_domain_size };
        auto const next{ [ & ]() -> handle_type const & {
            --left;
            return take( at );
        } };
        while ( at != nullptr && slot.cardinality() != 0 ) {
            switch ( cheapest_way( slot, all, left, true ) ) {
                case way::by_value:
                    keep_values( slot, at, false );
                    return;
                case way::by_bits:
                    // Gathered bits are taken out when their containers are twice as large as the chunk, and then twice as many.
                    block_.fill( 0 );
                    for ( size_type values{ 0 }; at != nullptr && values < enough; ) {
                        auto const & container{ next() };
                        apply<true>( words_, container );
                        values += container.cardinality();
                    }
                    enough *= 2;
                    apply_bits( self, slot, detail::set_operation::bit_andnot );
                    break;
                case way::by_pair:
                    if ( slot.holds_bitset() && ( slot.payload_is_unshared() || !at->container->holds_bitset() ) ) {
                        if ( !slot.payload_is_unshared() ) {
                            slot = detail::clone_bitset_words<layout_type, CowPolicy>( std::as_const( slot ).as_bitset(), self.chunks_.take_retired( kind::bitset ) );
                        }
                        auto words{ detail::as_bitset_already_private( slot ) };
                        do { apply<false>( words, next() ); } while ( at != nullptr && slot.cardinality() >= array_to_bitset_threshold );
                        demote_sparse_bitset( slot, self.chunks_ );
                    } else {
                        auto const form{ slot.kind() };
                        do { engine::combine_into( self, slot, next(), detail::set_operation::bit_andnot, true ); } while ( form == kind::array && at != nullptr && slot.cardinality() != 0 );
                    }
                    break;
            }
        }
    }

    // Keeps the values of the array `slot` that a container from `first` on holds (`held`), or that none does. An array that
    // loses nothing is not written, and stays shared if it was.
    void keep_values( handle_type & slot, listed const * const first, bool const held ) {
        auto const keeps{ [ & ]( low_type const value ) {
            auto const * at{ first };
            while ( at != nullptr && !detail::container_contains<layout_type, CowPolicy>( *at->container, value FRSR_ROARING_ASCENDING_ARGUMENT ) ) { at = at->next; }
            return ( at != nullptr ) == held;
        } };
        auto const values{ std::as_const( slot ).as_array().values };
        std::size_t in{ 0 };
        while ( in != values.size() && keeps( values[ in ] ) ) { ++in; }
        if ( in == values.size() ) { return; }
        if ( !slot.payload_is_unshared() ) { slot = handle_type::make_array_from_sorted( { values.data(), values.size() } ); }
        auto array{ detail::as_array_already_private( slot ) };
        auto const * const own{ array.values.data() };
        auto * out{ array.values.data() + in };
        for ( auto const count{ array.values.size() }; ++in != count; ) {
            auto const value{ own[ in ] };
            *out = value;
            out += keeps( value );
        }
        array.values.resize_uninitialized( static_cast<std::uint32_t>( out - own ) );
        engine::finish_filtered( slot, array );
    }

    and_many_buffer<chunk_list *> buckets_;   // the first chunk of each
    and_many_buffer<chunk_list>   chunks_;
    and_many_buffer<listed>       listed_;
    chunk_list const *            current_;
    chunk_list const *            end_;
    std::array<run_type, detail::union_of_many_gathered_entries> entries_;
    alignas( 64 ) detail::word_array<layout_type>                 block_;
    handle_type bits_{ handle_type::make_borrowed( kind::bitset, block_.data(), static_cast<std::uint32_t>( layout_type::word_count ), 0 ) };
    bitset_ref  words_{ detail::as_bitset_already_private( bits_ ) };   // the block is not the handle's to free or to copy on write
};

// What both calls ask of the operands first: whether one is this bitmap or shares its table, and how many chunks they hold.
FRSR_ROARING_BITMAP_TEMPLATE
auto FRSR_ROARING_BITMAP::chunks_of_operands( std::span<bitmap const * const> const others ) const noexcept -> std::optional<std::size_t> {
    std::size_t chunks{ 0 };
    for ( auto const * const other : others ) {
        if ( other == nullptr ) { continue; }
        if ( other == this || shares_storage_with( *other ) ) { return {}; }
        chunks += other->chunks_.size();
    }
    return chunks;
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::andnot_many_in_place( std::span<bitmap const * const> others ) noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    settle_counts();
    auto const chunks{ chunks_of_operands( others ) };
    if ( !chunks ) {
        clear();
        return;
    }
    if constexpr ( table_sharing ) {
        if ( unchanged_while_shared( [ & ] { return std::ranges::none_of( others, [ this ]( bitmap const * const other ) { return other != nullptr && intersects( *other ); } ); } ) ) { return; }
    }
    auto const take_first{ [ & ] {
        if ( others.front() != nullptr ) { subtract_keeping_runs( *others.front() ); }
        others = others.subspan( 1 );
    } };
    // A first operand at least as large may leave nothing: then the others need not be read.
    if ( others.size() > 1 && others.front() != nullptr && others.front()->size_ >= size_ ) { take_first(); }
    // Nor is anything gained by a list for two operands and a few values.
    while ( size_ != 0 && ( others.size() == 1 || ( others.size() == 2 && size_ < array_to_bitset_threshold ) ) ) { take_first(); }
    if ( size_ != 0 && !others.empty() ) {
        FRSR_ROARING_INDETERMINATE union_of_many all{ chunks_, others, *chunks };
        detail::interop_engine<bitmap>::andnot_stream( *this, all );
    }
}

FRSR_ROARING_BITMAP_TEMPLATE
void FRSR_ROARING_BITMAP::and_any_in_place( std::span<bitmap const * const> const others ) noexcept( detail::allocation_failure_terminates ) {
    FRSR_ROARING_WRITE_SCOPE;
    settle_counts();
    auto const chunks{ chunks_of_operands( others ) };
    if ( !chunks ) { return; }
    if constexpr ( table_sharing ) {
        if ( unchanged_while_shared( [ & ] { return std::ranges::any_of( others, [ this ]( bitmap const * const other ) { return other != nullptr && is_subset_of( *other ); } ); } ) ) { return; }
    }
    FRSR_ROARING_INDETERMINATE union_of_many all{ chunks_, others, *chunks };
    detail::interop_engine<bitmap>::and_stream( *this, all );
}

} // namespace frsr::roaring
