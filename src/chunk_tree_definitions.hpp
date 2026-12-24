#pragma once

// The members of chunk_tree that are not small enough to be worth inlining at their callers, defined here so the
// header stays a description of the table. The library holds them compiled for the three copy-on-write policies of
// a 64-bit key (src/chunk_tree.cpp); a translation unit that includes this file, as the tests do, gets the
// instantiations of any other handle type or table size it uses.

#include <frsr/roaring/chunk_tree.hpp>
#include <frsr/roaring/container_handle.hpp>
#include <frsr/roaring/container_layout.hpp>

namespace frsr::roaring::detail {
template <typename Handle, std::uint64_t DirectoryMinEntries>
void chunk_tree<Handle, DirectoryMinEntries>::check_subtree( void const * const node, unsigned const level, key_t const floor, key_t const ceiling,
                        std::uint32_t & counted, leaf_ptr & previous, char const * & problem ) const noexcept {
    if ( problem != nullptr ) { return; }
    if ( level == 0 ) {
        auto const leaf{ static_cast<leaf_ptr>( const_cast<void *>( node ) ) };
        auto const & hd{ head( leaf ) };
        if ( hd.size > hd.cap || ( hd.size == 0 && leaf != tail_ ) ) { problem = "a leaf is empty or over capacity"; return; }
        if ( hd.cap != leaf_capacity && !( leaf == root_ && height_ == 0 ) ) { problem = "a leaf below the root is not full-sized"; return; }
        for ( unsigned i{ 0 }; i < hd.size; ++i ) {
            if ( leaf[ i ] < floor || leaf[ i ] >= ceiling ) { problem = "a key is outside its leaf's range"; return; }
            if ( i != 0 && leaf[ i - 1 ] >= leaf[ i ] ) { problem = "leaf keys are not strictly ascending"; return; }
        }
        // g++ 16 vectorizes this loop with aligned 64-byte loads, which pass the leaf's end without leaving its page;
        // lanes past the bound only end the vector loop early. memcheck reports these loads.
        for ( unsigned i{ hd.size }; i < padded( hd.cap ); ++i ) {
            if ( leaf[ i ] != pad ) { problem = "an unused key slot is not the pad"; return; }
        }
        if ( prev_leaf( leaf ) != previous ) { problem = "a leaf's back link is wrong"; return; }
        if ( previous != nullptr && next_leaf( previous ) != leaf ) { problem = "a leaf's forward link is wrong"; return; }
        counted += hd.size;
        previous = leaf;
        return;
    }
    auto const * const inner{ static_cast<inner_node const *>( node ) };
    if ( inner->n > inner_keys ) { problem = "an inner node has too many separators"; return; }
    for ( unsigned i{ 0 }; i < inner->n; ++i ) {
        if ( inner->keys[ i ] < floor || inner->keys[ i ] >= ceiling ) { problem = "a separator is outside its node's range"; return; }
        if ( i != 0 && inner->keys[ i - 1 ] >= inner->keys[ i ] ) { problem = "separators are not strictly ascending"; return; }
    }
    for ( unsigned i{ inner->n }; i < inner_keys; ++i ) {
        if ( inner->keys[ i ] != pad ) { problem = "an unused separator is not the pad"; return; }
    }
    for ( unsigned i{ 0 }; i <= inner->n; ++i ) {
        check_subtree( inner->child[ i ], level - 1, i == 0 ? floor : inner->keys[ i - 1 ], i == inner->n ? ceiling : inner->keys[ i ], counted, previous, problem );
    }
}

template <typename Handle, std::uint64_t DirectoryMinEntries>
void chunk_tree<Handle, DirectoryMinEntries>::build_levels( leaf_ptr const first, std::uint32_t count, level_reserve & reserve ) noexcept {
    if ( count <= 1 ) {
        free_index();
        height_ = 0;
        root_   = first;
        return;
    }
    auto const & pool { reserve.pool_  };
    auto const & items{ reserve.items_ };
    {
        std::uint32_t i{ 0 };
        key_t previous_last{ 0 };
        for ( auto leaf{ first }; leaf != nullptr; leaf = next_leaf( leaf ) ) {
            // the empty last leaf of an abandoned open_back() is indexed under a key above everything held
            items[ i++ ] = { leaf, head( leaf ).size == 0 ? previous_last + 1 : leaf[ 0 ] };
            if ( head( leaf ).size != 0 ) { previous_last = last_key( leaf ); }
        }
    }
    unsigned height{ 0 };
    for ( std::uint32_t next{ 0 }; count > 1; ) {
        auto const groups{ ( count + inner_keys ) / ( inner_keys + 1 ) };      // children per node: at most 17
        auto const share { count / groups };
        auto const extra { count % groups };
        std::uint32_t from{ 0 };
        for ( std::uint32_t group{ 0 }; group != groups; ++group ) {
            auto const children{ share + ( group < extra ? 1U : 0U ) };
            auto const node{ pool[ next++ ] };
            ++reserve.used_;
            for ( std::uint32_t j{ 0 }; j != children; ++j ) {
                node->child[ j ] = items[ from + j ].node;
                if ( j != 0 ) { node->keys[ j - 1 ] = items[ from + j ].lowest; }
            }
            node->n = children - 1;
            items[ group ] = { node, items[ from ].lowest };
            from += children;
        }
        count = groups;
        ++height;
    }
    free_index();
    height_ = static_cast<std::uint8_t>( height );
    root_   = items[ 0 ].node;
}

template <typename Handle, std::uint64_t DirectoryMinEntries>
void chunk_tree<Handle, DirectoryMinEntries>::merge_with_sibling( path_t & path, leaf_ptr const leaf ) {
    auto * const parent{ path.node[ 0 ] };
    auto const   child { path.child[ 0 ] };
    auto const   size  { head( leaf ).size };
    if ( child < parent->n ) {
        auto const right{ static_cast<leaf_ptr>( parent->child[ child + 1 ] ) };
        if ( size + head( right ).size <= merge_limit ) {
            absorb( leaf, right );
            unlink( right );
            path.child[ 0 ] = child + 1;
            remove_child( path, 0 );
            free_leaf_block( right );
        }
    } else if ( child > 0 ) {
        auto const left{ static_cast<leaf_ptr>( parent->child[ child - 1 ] ) };
        if ( head( left ).size + size <= merge_limit ) {
            absorb( left, leaf );
            unlink( leaf );
            remove_child( path, 0 );
            free_leaf_block( leaf );
        }
    }
}

template <typename Handle, std::uint64_t DirectoryMinEntries>
void chunk_tree<Handle, DirectoryMinEntries>::remove_child( path_t & path, unsigned const level ) {
    auto * const parent{ path.node[ level ] };
    auto const   child { path.child[ level ] };
    if ( parent->n == 0 ) {                           // its only child: the node goes with it
        if ( level + 1 == height_ ) {
            root_ = nullptr;
            height_ = 0;
        } else {
            remove_child( path, level + 1 );
        }
        free_inner( parent );
        return;
    }
    auto const separator{ child == 0 ? 0U : child - 1 };
    std::memmove( parent->keys + separator, parent->keys + separator + 1, ( parent->n - separator - 1 ) * sizeof( key_t ) );
    std::memmove( parent->child + child, parent->child + child + 1, ( parent->n - child ) * sizeof( void * ) );
    parent->keys[ --parent->n ] = pad;
    if ( parent == root_ && parent->n == 0 ) {        // a root with one child is no root
        root_ = parent->child[ 0 ];
        --height_;
        free_inner( parent );
    }
}

template <typename Handle, std::uint64_t DirectoryMinEntries>
void chunk_tree<Handle, DirectoryMinEntries>::insert_in_parent( path_t & path, inner_reserve & reserve, unsigned const level, key_t const separator, void * const right ) noexcept {
    if ( level == height_ ) {                         // the root itself split: a new root above it
        auto const root{ reserve.take() };
        root->keys[ 0 ] = separator;
        root->child[ 0 ] = root_;
        root->child[ 1 ] = right;
        root->n = 1;
        root_ = root;
        ++height_;
        return;
    }
    auto * const parent{ path.node[ level ] };
    auto const   child { path.child[ level ] };
    if ( parent->n < inner_keys ) {
        std::memmove( parent->keys + child + 1, parent->keys + child, ( parent->n - child ) * sizeof( key_t ) );
        std::memmove( parent->child + child + 2, parent->child + child + 1, ( parent->n - child ) * sizeof( void * ) );
        parent->keys[ child ] = separator;
        parent->child[ child + 1 ] = right;
        ++parent->n;
        return;
    }
    if ( child == inner_keys ) {
        // past the last child of a full node: it stays full and the new child starts the next node
        auto const fresh{ reserve.take() };
        fresh->child[ 0 ] = right;
        insert_in_parent( path, reserve, level + 1, separator, fresh );
        return;
    }
    key_t  all_keys    [ inner_keys + 1 ];
    void * all_children[ inner_keys + 2 ];
    std::memcpy( all_keys, parent->keys, child * sizeof( key_t ) );
    all_keys[ child ] = separator;
    std::memcpy( all_keys + child + 1, parent->keys + child, ( inner_keys - child ) * sizeof( key_t ) );
    std::memcpy( all_children, parent->child, ( child + 1 ) * sizeof( void * ) );
    all_children[ child + 1 ] = right;
    std::memcpy( all_children + child + 2, parent->child + child + 1, ( inner_keys - child ) * sizeof( void * ) );
    constexpr unsigned kept{ ( inner_keys + 1 ) / 2 };      // all_keys[ 0, kept ) stay, all_keys[ kept ] moves up
    auto const sibling{ reserve.take() };
    std::memcpy( parent->keys, all_keys, kept * sizeof( key_t ) );
    std::fill( parent->keys + kept, parent->keys + inner_keys, pad );
    std::memcpy( parent->child, all_children, ( kept + 1 ) * sizeof( void * ) );
    parent->n = kept;
    constexpr unsigned moved{ inner_keys - kept };
    std::memcpy( sibling->keys, all_keys + kept + 1, moved * sizeof( key_t ) );
    std::memcpy( sibling->child, all_children + kept + 1, ( moved + 1 ) * sizeof( void * ) );
    sibling->n = moved;
    insert_in_parent( path, reserve, level + 1, all_keys[ kept ], sibling );
}

template <typename Handle, std::uint64_t DirectoryMinEntries>
auto chunk_tree<Handle, DirectoryMinEntries>::append_staged( key_t const key, std::byte const * const staged ) -> bool {
    assert( key >= 0 && key < pad - 1 );
    if ( root_ == nullptr ) {
        auto const leaf{ make_leaf( 4 ) };
        leaf_append( leaf, key, staged );
        root_ = tail_ = leaf;
        size_ = 1;
        return false;
    }
    auto leaf{ tail_ };
    auto const & hd{ head( leaf ) };
    if ( hd.size < hd.cap ) {
        leaf_append( leaf, key, staged );
        ++size_;
        return false;
    }
    if ( height_ == 0 && hd.cap < leaf_capacity ) {
        leaf = grow_root_leaf();
        leaf_append( leaf, key, staged );
        ++size_;
        return true;
    }
    prepare_new_last_leaf();
    path_t path;
    inner_reserve reserve;
    if ( dir_ == nullptr ) {
        descend_rightmost( path );
        reserve.fill( inner_nodes_needed( path ) );
    }
    auto const fresh{ make_leaf( leaf_capacity ) };
    leaf_append( fresh, key, staged );
    link_after( leaf, fresh );
    ++size_;
    if ( dir_ == nullptr ) { insert_in_parent( path, reserve, 0, key, fresh ); } else { name_leaf( leaf ); }
    return false;
}

template <typename Handle, std::uint64_t DirectoryMinEntries>
auto chunk_tree<Handle, DirectoryMinEntries>::insert_staged( cursor const at, key_t const key, std::byte const * const staged ) -> cursor {
    assert( key >= 0 && key < pad - 1 );
    if ( at.leaf_ == nullptr ) {                    // past every key: an append
        append_staged( key, staged );
        return last();
    }
    if ( at.index_ != 0 || prev_leaf( at.leaf_ ) == nullptr ) {   // between two keys of one leaf, or below every key: it belongs here
        auto const & hd{ head( at.leaf_ ) };
        if ( hd.size < hd.cap ) {
            leaf_put( at.leaf_, at.index_, key, staged );
            ++size_;
            if ( dir_ != nullptr && at.index_ == 0 ) { note_new_minimum( at.leaf_, key ); }
            return at;
        }
    }
    path_t path;
    auto leaf{ dir_ != nullptr ? locate_indexed( key ) : descend( key, path ) };
    auto const index{ scan( leaf, key, head( leaf ).cap ) };
    auto & hd{ head( leaf ) };
    if ( hd.size < hd.cap ) {
        leaf_put( leaf, index, key, staged );
        ++size_;
        // (a key above every other one never gets here: it is an append)
        if ( dir_ != nullptr && index == 0 && prev_leaf( leaf ) == nullptr ) { note_new_minimum( leaf, key ); }
        return cursor{ leaf, index };
    }
    if ( height_ == 0 && hd.cap < leaf_capacity ) {
        leaf = grow_root_leaf();
        leaf_put( leaf, index, key, staged );
        ++size_;
        return cursor{ leaf, index };
    }
    // a full leaf splits
    if ( dir_ != nullptr ) {
        prepare_split( leaf );
        if ( dir_ == nullptr ) { return insert_staged( at, key, staged ); }
    } else if ( adopt_if_due() ) {
        return insert_staged( at, key, staged );
    }
    inner_reserve reserve;
    if ( dir_ == nullptr ) { reserve.fill( inner_nodes_needed( path ) ); }
    auto const right{ make_leaf( leaf_capacity ) };
    auto const n{ hd.size };
    cursor result;
    key_t  separator;
    if ( index == n && next_leaf( leaf ) == nullptr ) {
        // past the end of the last leaf: the full leaf stays full and the key starts the next one
        leaf_put( right, 0, key, staged );
        separator = key;
        result = cursor{ right, 0 };
    } else {
        // A new smallest key in the full first leaf moves the whole leaf up and starts afresh in this
        // one, as a key past the last one starts a new leaf: a table built downward fills its leaves.
        auto const kept { ( index == 0 && prev_leaf( leaf ) == nullptr ) ? 0U : n / 2 };
        auto const moved{ n - kept };
        std::memcpy( right, leaf + kept, moved * sizeof( key_t ) );
        std::fill( leaf + kept, leaf + n, pad );
        std::memcpy( static_cast<void *>( slot_base( right ) - moved ), static_cast<void const *>( slot_base( leaf ) - n ), moved * sizeof( Handle ) );
        head( leaf  ).size = kept;
        head( right ).size = moved;
        if ( index <= kept ) {
            leaf_put( leaf, index, key, staged );
            result = cursor{ leaf, index };
        } else {
            leaf_put( right, index - kept, key, staged );
            result = cursor{ right, index - kept };
        }
        separator = right[ 0 ];
    }
    link_after( leaf, right );
    ++size_;
    if ( dir_ == nullptr ) {
        insert_in_parent( path, reserve, 0, separator, right );
    } else {
        // (a new smallest key first: the buckets it brings into the kept part are then divided between the two halves)
        if ( result.index_ == 0 && prev_leaf( result.leaf_ ) == nullptr ) { note_new_minimum( result.leaf_, key ); }
        split_indexed( leaf, right );
    }
    return result;
}

template <typename Handle, std::uint64_t DirectoryMinEntries>
auto chunk_tree<Handle, DirectoryMinEntries>::validate_indexed() const noexcept -> char const * {
    if ( height_ != 1 || root_ == nullptr || prev_leaf( first_leaf() ) != nullptr ) { return "a directory's table does not begin at the first leaf"; }
    if ( dir_lo_ >= dir_buckets_ || dir_lo_ > bucket_of( first_leaf()[ 0 ] ) ) { return "the first kept bucket is outside the table or above the smallest key"; }
    std::uint32_t counted{ 0 };
    leaf_ptr      previous{ nullptr };
    for ( auto l{ first_leaf() }; l != nullptr; l = links( l )[ 0 ] ) {
        auto const & hd{ head( l ) };
        if ( hd.cap != leaf_capacity ) { return "a leaf of a directory tree is not full-sized"; }
        if ( hd.size > hd.cap || ( hd.size == 0 && l != tail_ ) ) { return "a leaf is empty or over capacity"; }
        if ( prev_leaf( l ) != previous ) { return "a leaf's back link is wrong"; }
        for ( unsigned i{ 0 }; i < hd.size; ++i ) {
            if ( i != 0 && l[ i - 1 ] >= l[ i ] ) { return "leaf keys are not strictly ascending"; }
        }
        if ( previous != nullptr && head( previous ).size != 0 && hd.size != 0 && last_key( previous ) >= l[ 0 ] ) { return "leaves are not in key order"; }
        for ( unsigned i{ hd.size }; i < padded( hd.cap ); ++i ) {
            if ( l[ i ] != pad ) { return "an unused key slot is not the pad"; }
        }
        counted += hd.size;
        previous = l;
        if ( hd.size != 0 && !over_pile_limit_ && pile_at( bucket_of( last_key( l ) ) ) > dir_pile_limit ) { return "too many leaves end in one bucket"; }
        if ( hd.size != 0 && l != max_leaf() && bucket_of( last_key( l ) ) >= dir_buckets_ ) { return "a leaf ends beyond the table"; }
    }
    if ( counted != size_ ) { return "the size differs from the number of entries"; }
    if ( previous != tail_ ) { return "the tail is not the last leaf"; }
    // each bucket names the first leaf that reaches it; those the last leaf answers may be left unnamed
    auto expected{ first_leaf() };
    for ( std::uint64_t b{ dir_lo_ }; b != dir_buckets_; ++b ) {
        while ( expected != nullptr && b != dir_lo_ && last_key( expected ) < bucket_start( b ) ) { expected = next_nonempty( expected ); }
        if ( dir_[ b ] != expected && !( dir_[ b ] == nullptr && expected == max_leaf() ) ) { return "a directory bucket does not hold the first leaf that reaches it"; }
    }
    return nullptr;
}

template <typename Handle, std::uint64_t DirectoryMinEntries>
auto chunk_tree<Handle, DirectoryMinEntries>::adopt_directory( leaf_ptr const first ) -> bool {
    auto const last { last_key( max_leaf() ) };
    auto const base { first[ 0 ] };
    auto const span { static_cast<std::uint64_t>( last - base ) + 1 };
    auto const width{ std::max<std::uint64_t>( span * leaf_capacity / ( 2 * std::uint64_t{ size_ } ), 1 ) };
    auto const shift{ static_cast<unsigned>( std::bit_width( width ) - 1 ) };
    auto const used { ( ( span - 1 ) >> shift ) + 1 };
    if ( used > size_ / 2 + dir_adopt_slack ) { return false; }
    auto const capacity{ used + used / 8 + dir_table_slack };
    // (the table is written from the front as the leaves are walked, so an attempt that fails on
    // the first crowded bucket has touched only that much of it)
    auto * const table{ allocate_table( capacity ) };
    // one pass over the leaves: each answers the buckets from the one after the previous leaf's last
    // key's bucket up to its own, and no more than the pile limit may end in one bucket
    std::int64_t filled{ -1 };
    unsigned     run   { 0 };
    for ( auto leaf{ first }; leaf != nullptr; leaf = next_nonempty( leaf ) ) {
        auto const bucket{ static_cast<std::int64_t>( static_cast<std::uint64_t>( last_key( leaf ) - base ) >> shift ) };
        run = bucket == filled ? run + 1 : 1;
        if ( run > dir_pile_limit ) {
            free_table( table );
            return false;
        }
        for ( auto b{ filled + 1 }; b <= bucket; ++b ) { table[ b ] = leaf; }
        filled = bucket;
    }
    std::fill( table + filled + 1, table + capacity, nullptr );
    free_index();
    dir_         = table;
    dir_base_    = base;
    dir_buckets_ = static_cast<std::uint32_t>( capacity );
    dir_lo_      = 0;
    dir_shift_   = static_cast<std::uint8_t>( shift );
    over_pile_limit_ = false;
    root_        = first;
    height_      = 1;
    return true;
}

template <typename Handle, std::uint64_t DirectoryMinEntries>
auto chunk_tree<Handle, DirectoryMinEntries>::erase_indexed( cursor const at ) -> cursor {
    auto const leaf{ at.leaf_ };
    auto const was{ last_key( leaf ) };
    auto const was_last{ at.index_ + 1 == head( leaf ).size };
    leaf_remove( leaf, at.index_ );
    --size_;
    auto const left{ head( leaf ).size };
    auto const was_first{ at.index_ == 0 && prev_leaf( leaf ) == nullptr };
    if ( left == 0 ) {
        auto const following{ next_nonempty( leaf ) };
        unlink( leaf );
        retarget( leaf, was, following );
        if ( was_first && following != nullptr ) {
            dir_lo_ = bucket_clamped( following[ 0 ] );   // (the last leaf may begin beyond the table)
            root_   = following;
        }
        free_leaf_block( leaf );
        if ( size_ == 0 ) {
            root_ = nullptr;   // no leaf is left to walk
            release();
            return cursor{};
        }
        return following == nullptr ? cursor{} : cursor{ following, 0 };
    }
    if ( was_last ) { last_decreased( leaf, was ); }
    if ( was_first ) { dir_lo_ = bucket_clamped( leaf[ 0 ] ); }
    if ( left == merge_below - 1 ) {
        // an underfull leaf joins the leaf behind it, else the one before it, when the two fit one leaf comfortably
        auto const right{ next_nonempty( leaf ) };
        auto const before{ prev_leaf( leaf ) };
        if ( right != nullptr && left + head( right ).size <= merge_limit ) {
            auto const right_last{ last_key( right ) };
            absorb( leaf, right );
            unlink( right );
            retarget( right, right_last, leaf );
            free_leaf_block( right );
        } else if ( before != nullptr && head( before ).size + left <= merge_limit ) {
            auto const offset{ head( before ).size + at.index_ };
            auto const leaf_last{ last_key( leaf ) };
            absorb( before, leaf );
            unlink( leaf );
            retarget( leaf, leaf_last, before );
            free_leaf_block( leaf );
            return offset < head( before ).size ? cursor{ before, offset } : following_cursor( before );
        }
    }
    return at.index_ < head( leaf ).size ? cursor{ leaf, at.index_ } : following_cursor( leaf );
}

template <typename Handle, std::uint64_t DirectoryMinEntries>
void chunk_tree<Handle, DirectoryMinEntries>::copy_from( chunk_tree const & other ) {
    release();
    if ( other.size_ == 0 ) { return; }
    auto const count{ other.size_ };
    if ( count <= leaf_capacity ) {
        auto const leaf{ make_leaf( root_capacity_for( count ) ) };
        unsigned copied{ 0 };
        try {
            for ( auto from{ other.begin() }; !( from == other.end() ); ++from, ++copied ) {
                std::construct_at( &slot_at( leaf, copied ), slot_at( from.leaf_, from.index_ ) );
                leaf[ copied ] = from.leaf_[ from.index_ ];
            }
        } catch ( ... ) {
            head( leaf ).size = copied;
            destroy_leaf( leaf );
            throw;
        }
        head( leaf ).size = copied;
        root_ = tail_ = leaf;
        size_ = count;
        return;
    }
    leaf_ptr first{ nullptr };
    leaf_ptr last { nullptr };
    try {
        leaf_ptr to{ nullptr };
        for ( auto from{ other.leftmost_leaf() }; from != nullptr; from = next_leaf( from ) ) {
            auto const available{ head( from ).size };
            for ( unsigned copied{ 0 }; copied != available; ) {
                if ( to == nullptr || head( to ).size == leaf_capacity ) {
                    auto const fresh{ make_leaf( leaf_capacity ) };
                    if ( first == nullptr ) { first = last = fresh; } else { link_after( last, fresh ); last = fresh; }
                    to = fresh;
                }
                auto & hd{ head( to ) };
                auto const take{ std::min( available - copied, leaf_capacity - hd.size ) };
                std::memcpy( to + hd.size, from + copied, take * sizeof( key_t ) );
                for ( unsigned i{ 0 }; i != take; ++i ) {
                    std::construct_at( &slot_at( to, hd.size ), slot_at( from, copied + i ) );
                    ++hd.size;
                }
                copied += take;
            }
        }
    } catch ( ... ) {
        destroy_chain( first );
        tail_ = nullptr;
        throw;
    }
    size_ = count;
    tail_ = last;
    try {
        index_chain( first );
    } catch ( ... ) {
        destroy_chain( first );
        size_ = 0;
        tail_ = nullptr;
        throw;
    }
}

template <typename Handle, std::uint64_t DirectoryMinEntries>
void chunk_tree<Handle, DirectoryMinEntries>::free_empty_last_leaf() noexcept {
    auto const dropped{ tail_ };
    if ( dir_ != nullptr ) {
        unlink( dropped );   // the directory never pointed at it
    } else {
        path_t path;
        [[maybe_unused]] auto const found{ descend_rightmost( path ) };
        assert( found == dropped );
        unlink( dropped );
        remove_child( path, 0 );
    }
    free_leaf_block( dropped );
}

template <typename Handle, std::uint64_t DirectoryMinEntries>
void chunk_tree<Handle, DirectoryMinEntries>::shrink_to_fit() {
    if ( size_ == 0 ) {
        release();
        return;
    }
    drop_uncommitted_leaf();
    if ( height_ != 0 ) { return; }
    auto const leaf{ static_cast<leaf_ptr>( root_ ) };
    auto const cap{ root_capacity_for( head( leaf ).size ) };
    if ( cap < head( leaf ).cap ) {
        root_ = tail_ = relocate_leaf( leaf, cap );
    }
}

template <typename Handle, std::uint64_t DirectoryMinEntries>
auto chunk_tree<Handle, DirectoryMinEntries>::open_back_in_new_leaf( bool & moved ) -> Handle * {
    moved = false;
    if ( root_ == nullptr ) {
        root_ = tail_ = make_leaf( 4 );
        return &slot_at( tail_, 0 );
    }
    auto leaf{ tail_ };
    if ( head( leaf ).size == head( leaf ).cap ) {
        if ( height_ == 0 && head( leaf ).cap < leaf_capacity ) {
            leaf  = grow_root_leaf();
            moved = true;
        } else {
            // the last leaf is full: a fresh one is linked behind it and indexed under a
            // separator that is above everything held and not above the key to come (the
            // directory, which has no separators, names the leaf before it instead)
            prepare_new_last_leaf();
            auto const separator{ leaf[ head( leaf ).size - 1 ] + 1 };
            path_t path;
            inner_reserve reserve;
            if ( dir_ == nullptr ) {
                descend_rightmost( path );
                reserve.fill( inner_nodes_needed( path ) );
            }
            leaf = make_leaf( leaf_capacity );
            link_after( tail_, leaf );
            if ( dir_ == nullptr ) { insert_in_parent( path, reserve, 0, separator, leaf ); } else { name_leaf( prev_leaf( leaf ) ); }
        }
    }
    return &slot_at( leaf, head( leaf ).size );
}

template <typename Handle, std::uint64_t DirectoryMinEntries>
auto chunk_tree<Handle, DirectoryMinEntries>::erase( cursor const at ) -> cursor {
    // The separator of an uncommitted last leaf stands just above the largest key: were that key erased first, a key
    // appended to the leaf afterwards could lie below the separator and would not be found.
    drop_uncommitted_leaf();
    if ( dir_ != nullptr && prepare_erase( at ) ) { return erase_indexed( at ); }
    auto const leaf{ at.leaf_ };
    auto const removed{ leaf[ at.index_ ] };
    leaf_remove( leaf, at.index_ );
    --size_;
    auto const left{ head( leaf ).size };
    if ( left != 0 && ( height_ == 0 || left != merge_below - 1 ) ) {
        // the leaf stays; it is only looked at for a merge in the call that makes it underfull
        if ( at.index_ < left ) { return cursor{ leaf, at.index_ }; }
        auto const following{ next_leaf( leaf ) };
        return following == nullptr ? cursor{} : cursor{ following, 0 };
    }
    if ( height_ == 0 ) {                               // the only leaf has emptied
        free_leaf_block( leaf );
        root_ = tail_ = nullptr;
        return cursor{};
    }
    path_t path;
    [[maybe_unused]] auto const found{ descend( removed, path ) };
    assert( found == leaf );
    if ( left == 0 ) {
        auto const following{ next_leaf( leaf ) };
        unlink( leaf );
        remove_child( path, 0 );
        free_leaf_block( leaf );
        return following == nullptr ? cursor{} : cursor{ following, 0 };
    }
    // an underfull leaf joins a neighbour under the same parent when the two fit one leaf comfortably
    auto * const parent{ path.node[ 0 ] };
    auto const   child { path.child[ 0 ] };
    if ( child < parent->n ) {
        auto const right{ static_cast<leaf_ptr>( parent->child[ child + 1 ] ) };
        if ( left + head( right ).size <= merge_limit ) {
            absorb( leaf, right );
            unlink( right );
            path.child[ 0 ] = child + 1;
            remove_child( path, 0 );
            free_leaf_block( right );
        }
        if ( at.index_ < head( leaf ).size ) { return cursor{ leaf, at.index_ }; }
        auto const following{ next_leaf( leaf ) };
        return following == nullptr ? cursor{} : cursor{ following, 0 };
    }
    if ( child > 0 ) {
        auto const before{ static_cast<leaf_ptr>( parent->child[ child - 1 ] ) };
        if ( head( before ).size + left <= merge_limit ) {
            auto const offset{ head( before ).size + at.index_ };
            absorb( before, leaf );
            unlink( leaf );
            remove_child( path, 0 );
            free_leaf_block( leaf );
            if ( offset < head( before ).size ) { return cursor{ before, offset }; }
            auto const following{ next_leaf( before ) };
            return following == nullptr ? cursor{} : cursor{ following, 0 };
        }
    }
    if ( at.index_ < left ) { return cursor{ leaf, at.index_ }; }
    auto const following{ next_leaf( leaf ) };
    return following == nullptr ? cursor{} : cursor{ following, 0 };
}


// What src/chunk_tree.cpp holds compiled.
extern template class chunk_tree<container_handle<default_layout<std::uint64_t>, cow_value_semantics>>;
extern template class chunk_tree<container_handle<default_layout<std::uint64_t>, cow_atomic_refcount>>;
extern template class chunk_tree<container_handle<default_layout<std::uint64_t>, cow_unsynchronized_refcount>>;

} // namespace frsr::roaring::detail
