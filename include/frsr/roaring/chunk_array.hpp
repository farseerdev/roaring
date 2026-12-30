#pragma once

#include <frsr/roaring/container_handle.hpp>
#include <frsr/roaring/table_sharing_policy.hpp>
#include <frsr/roaring/tuning.hpp>

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <span>
#include <type_traits>
#include <utility>

#if defined( FRSR_ROARING_HAS_PSI_VM )
#   include <psi/vm/containers/lookup.hpp>
#endif

namespace frsr::roaring::detail {

// The sorted chunk table of a bitmap whose chunk keys are 16 bits wide (so a table holds at most
// 65536 entries): the sorted chunk keys live in their own dense array, so the merge and lookup walks
// touch only the keys (2 bytes apart) and reach for the 32-byte container handle in the parallel
// handles array on a key match only.
//
// Both arrays live in ONE allocation, exactly as the reference lays out its roaring_array_t: the
// handles first, the keys behind them at the capacity boundary. Producing a result bitmap therefore
// costs one allocation and one free for its chunk table, not one per array, and growth relocates
// both arrays with a single trip through the allocator. (Two separate growth-managed vectors
// measured as the largest fixed per-result cost the library pays.)
// [croaring-ref] deps/croaring/include/roaring/containers/containers.h: roaring_array_t{keys;containers;typecodes}
// [croaring-ref] deps/croaring/src/roaring_array.c: ra_init_with_capacity / realloc_array (one bigalloc)
//
// `capacity` handles, then `capacity` keys. sizeof( Handle ) is a multiple of every key width's
// alignment, so the key array needs no padding. Both halves are held as typed pointers (the key
// pointer is derived once, on relocation) so a key or slot read is one load; deriving it from the
// capacity on each read would reload the capacity after every handle store, which may alias a
// same-width integer.
//
// The same table, with the same interface, is the flat pool of parked payloads that every chunk
// store keeps for scratch reuse.
//
// Under a refcounted copy-on-write policy the block starts with a prefix one handle wide whose last
// word counts the tables that hold the block, as a spilled payload carries its own count in front of
// it: copies of a bitmap then share one table (share_from), and the first change of a copy gives it a
// block of its own (detach). A block that is shared is never written. The prefix is one handle wide so
// that the handles stay on the 32-byte grid of the block and none of them straddles a cache line.
// Under value semantics there is no prefix and the block is what it was.
template <typename ChunkType, typename Handle>
class chunk_array {
public:
    using chunk_type  = ChunkType;
    using handle_type = Handle;
    using index_type  = std::uint32_t;
    using cow_policy  = typename handle_type::cow_policy;

    static_assert( sizeof( handle_type ) % alignof( chunk_type ) == 0 );
    static_assert( handle_type::is_trivially_moveable ); // relocation below is a memcpy

    // Whether a block can be held by more than one table: a refcounted policy, with sharing on (table_sharing_policy).
    static constexpr bool shareable{ handle_type::rc_prefix_bytes != 0 && table_sharing_policy::enabled };
    static constexpr std::size_t table_prefix_bytes{ shareable ? sizeof( handle_type ) : 0 };
    static_assert( table_prefix_bytes % sizeof( handle_type ) == 0, "the prefix keeps the handles on their grid" );
    static_assert( table_prefix_bytes >= handle_type::rc_prefix_bytes || !shareable );
    // A block of up to small_capacity entries has no prefix and no count: it is never shared, a copy copies it.
    static constexpr index_type small_capacity{ shareable ? table_sharing_policy::small_table_capacity : 0 };

    // A position in key order; end() is the position past the last entry. It stays valid until
    // the table is restructured.
    class cursor {
    public:
        constexpr cursor() noexcept = default;
        constexpr cursor & operator++() noexcept { ++index_; return *this; }
        [[nodiscard]] friend constexpr bool operator==( cursor, cursor ) noexcept = default;

    private:
        friend class chunk_array;
        constexpr explicit cursor( index_type const index ) noexcept : index_{ index } {}
        index_type index_{ 0 };
    };

    chunk_array() noexcept = default;
    chunk_array( chunk_array && other ) noexcept { steal( other ); }
    chunk_array & operator=( chunk_array && other ) noexcept {
        if ( this != &other ) [[likely]] {
            release();
            steal( other );
        }
        return *this;
    }
    chunk_array( chunk_array const & ) = delete;
    chunk_array & operator=( chunk_array const & ) = delete;
    ~chunk_array() noexcept { release(); }

    [[nodiscard]] index_type size    () const noexcept { return size_; }
    [[nodiscard]] bool       empty   () const noexcept { return size_ == 0; }
    [[nodiscard]] index_type capacity() const noexcept { return capacity_; }

    [[nodiscard]] cursor begin() const noexcept { return cursor{ 0 }; }
    [[nodiscard]] cursor end  () const noexcept { return cursor{ size_ }; }
    // The final entry. The table must not be empty.
    [[nodiscard]] cursor last () const noexcept { assert( size_ != 0 ); return cursor{ size_ - 1 }; }
    // The entry before `at` (end() included), which must not be begin().
    [[nodiscard]] cursor prev( cursor const at ) const noexcept { assert( at.index_ != 0 ); return cursor{ at.index_ - 1 }; }

    // The entry at `at`, which must not be end().
    [[nodiscard]] chunk_type key( cursor const at ) const noexcept { assert( at.index_ < size_ ); return keys_[ at.index_ ]; }
    [[nodiscard]] handle_type       & slot( cursor const at )       noexcept { assert( at.index_ < size_ ); return slots_[ at.index_ ]; }
    [[nodiscard]] handle_type const & slot( cursor const at ) const noexcept { assert( at.index_ < size_ ); return slots_[ at.index_ ]; }

    // The first entry whose key is not below `key` (end() if there is none): a binary search over
    // the dense keys array only. A pure read - the search keeps no state between calls, which is
    // what lets concurrent readers share the table. With psi::vm the search is the branchless one
    // that prefetches both candidates of the next step: a lookup into a large table is a chain of
    // dependent cache misses, and overlapping them is what the reference's tree-shaped index gets
    // from its fan-out.
    [[nodiscard]] cursor lower_bound( chunk_type const key ) const noexcept {
        auto const * const first{ keys_ };
        auto const * const last { first + size_ };
#if defined( FRSR_ROARING_HAS_PSI_VM )
        auto const position{ psi::vm::prefetching_lower_bound( first, last, key ) };
#else
        auto const position{ std::lower_bound( first, last, key ) };
#endif
        return cursor{ static_cast<index_type>( position - first ) };
    }

    // The entry holding `key` (end() if there is none). The table sizes are told apart from the short end, because a lookup in
    // a short table costs mostly its taken branches.
    // - One or two chunks: the halving, unrolled.
    // - From five chunks on, a probe in the final chunk, the usual shape for a dense set or a miss just past the end, is
    //   answered by one compare of the last key, as the reference does. In a shorter table a probe spread over its chunks
    //   lands in the final one often enough for that branch to be mispredicted.
    // - Up to 16 chunks: 16-bit keys are compared in one vector, and up to 32 chunks in two (without the compare of the last
    //   key before). A target without the vector compare takes a table of four chunks through the unrolled halving of
    //   find_in_four() and the others through the loop.
    // - Up to two cache lines of keys: the halving (the keys are in cache after the first probe, so nothing is prefetched).
    // - Longer: the prefetching lower bound.
    // The compare of the last key is written once for each of the two larger size classes: shared between them, it makes a
    // miss in a table of 5 to 16 chunks slower with GCC.
    // A pure read. Always inlined: a call would cost about what the vector compare does.
    [[nodiscard]] [[gnu::always_inline]] cursor find( chunk_type const key ) const noexcept {
        if ( size_ < window_min_keys ) {
            if ( size_ == 0 ) { return end(); }
            if ( size_ == 1 ) { return keys_[ 0 ] == key ? cursor{ 0 } : end(); }
            auto const base{ select_unpredictable( keys_[ 1 ] <= key, index_type{ 1 }, index_type{ 0 } ) };
            return keys_[ base ] == key ? cursor{ base } : end();
        } else if ( size_ <= window_max_keys ) {
            if ( size_ >= shortcut_min_chunks && keys_[ size_ - 1 ] == key ) { return last(); }
#if FRSR_ROARING_NODE_SCAN_AVX2
            if constexpr ( sizeof( chunk_type ) == sizeof( std::uint16_t ) ) { return find_in_window( key ); }
#else
            if ( size_ == 4 ) { return find_in_four( key ); }
#endif
        } else {
#if FRSR_ROARING_NODE_SCAN_AVX2
            if constexpr ( sizeof( chunk_type ) == sizeof( std::uint16_t ) ) {
                // Unlikely only for the order of the machine code: a table of up to 16 chunks then keeps its path without a jump.
                if ( size_ <= 2 * window_max_keys ) [[unlikely]] { return find_in_two_windows( key ); }
            }
#endif
            if ( keys_[ size_ - 1 ] == key ) { return last(); }
            if ( std::size_t{ size_ } * sizeof( chunk_type ) > resident_keys_bytes ) {
                auto const at{ lower_bound( key ) };
                return ( at == end() || keys_[ at.index_ ] != key ) ? end() : at;
            }
        }
        // The halving ends on the last key not above `key`, which either is `key` or no key is.
        // The key as a whole register: left to the compiler, the extraction of the key from the probe is moved to each
        // use, as an operand of every compare of the halving, which makes each of its steps a cycle longer.
        std::common_type_t<chunk_type, std::uint32_t> wanted{ key };
        keep_in_register( wanted );
        auto base  { index_type{ 0 } };
        auto length{ size_ };
        while ( length > 1 ) {
            auto const half{ length / 2 };
            base    = select_unpredictable( keys_[ base + half ] <= wanted, base + half, base );
            length -= half;
        }
        return keys_[ base ] == wanted ? cursor{ base } : end();
    }

    // lower_bound() for a caller that already stands at `from` and only moves forward (a
    // leapfrogging walk over several tables): the first entry at or after `from` whose key is
    // not below `key`. Gallops from `from`, so the cost follows the distance travelled.
    [[nodiscard]] cursor lower_bound( chunk_type const key, cursor const from ) const noexcept {
        auto const n{ size_ };
        auto low{ from.index_ };
        if ( low >= n || !( keys_[ low ] < key ) ) {
            return cursor{ low < n ? low : n };
        }
        auto step{ index_type{ 1 } };
        while ( low + step < n && keys_[ low + step ] < key ) {   // keys_[ low ] < key throughout
            low  += step;
            step <<= 1;
        }
        auto high{ std::min( low + step, n ) };                   // keys_[ high ] >= key, or high == n
        while ( low + 1 < high ) {
            auto const mid{ low + ( high - low ) / 2 };
            ( keys_[ mid ] < key ? low : high ) = mid;
        }
        return cursor{ high };
    }

    [[nodiscard]] std::span<handle_type      > slots()       noexcept { return { slots_, size_ }; }
    [[nodiscard]] std::span<handle_type const> slots() const noexcept { return { slots_, size_ }; }
    // The handle storage itself, for the pool of parked payloads (which reads it by number).
    [[nodiscard]] handle_type       * data()       noexcept { return slots_; }
    [[nodiscard]] handle_type const * data() const noexcept { return slots_; }

    // Bytes held, spare capacity included (not the spilled payloads).
    [[nodiscard]] std::size_t node_bytes() const noexcept {
        if constexpr ( shareable ) {
            return capacity_ != 0 ? prefix_bytes( capacity_ ) + bytes_for( capacity_ ) : 0;
        } else {
            return bytes_for( capacity_ );
        }
    }

    // Whether another table holds this block too: then nothing in it may be written. A pure read.
    [[nodiscard]] bool shared() const noexcept {
        if constexpr ( shareable ) {
            return counted( capacity_ ) && cow_policy::rc_load( rc_slot() ) != 1;
        } else {
            return false;
        }
    }

    // Whether this table and `other` hold the same block.
    [[nodiscard]] bool shares_block_with( chunk_array const & other ) const noexcept {
        return slots_ != nullptr && slots_ == other.slots_;
    }

    // Whether a copy may hold this table instead of copying it: it holds entries, in a block that counts its holders.
    [[nodiscard]] bool can_share() const noexcept requires( shareable ) { return size_ != 0 && counted( capacity_ ); }

    // Makes this a table that holds `other`'s block, which is not copied: one count is taken on it. Only a
    // table that can_share() is shared: the block of an empty table never is (a copy of a table emptied with
    // its capacity kept holds nothing), and a small block is copied instead (copy_from).
    void share_from( chunk_array const & other ) noexcept requires( shareable ) {
        assert( other.can_share() || other.empty() );
        release();
        if ( other.size_ == 0 ) {
            return;
        }
        slots_    = other.slots_;
        keys_     = other.keys_;
        size_     = other.size_;
        capacity_ = other.capacity_;
        cow_policy::rc_increment( rc_slot() );
    }

    // Gives this table a block of its own with room for `min_capacity` entries (never fewer than it
    // holds): the keys are copied and every handle is copy-constructed, so each payload is shared with
    // the block left behind, which this table lets go of. Positions stay where they were. On failure
    // nothing has changed.
    [[using gnu: cold, noinline]] void detach( index_type const min_capacity ) requires( shareable ) {
        auto const capacity{ std::max( size_, min_capacity ) };
        auto * const fresh_slots{ allocate_table( capacity ) };
        auto * const fresh_keys { keys_of( fresh_slots, capacity ) };
        index_type built{ 0 };
        try {
            for ( ; built < size_; ++built ) {
                prefetch_count_ahead( built );
                new ( fresh_slots + built ) handle_type{ slots_[ built ] };
            }
        } catch ( ... ) {
            while ( built != 0 ) {
                fresh_slots[ --built ].~handle_type();
            }
            free_table( fresh_slots, capacity );
            throw;
        }
        if ( size_ != 0 ) {
            std::memcpy( fresh_keys, keys_, std::size_t{ size_ } * sizeof( chunk_type ) );
        }
        drop_block();
        slots_    = fresh_slots;
        keys_     = fresh_keys;
        capacity_ = capacity;
    }

    // Inserts before `at` and returns the position of the new entry.
    template <typename H>
    cursor insert( cursor const at, chunk_type const key, H && handle ) {
        if ( size_ == capacity_ ) [[unlikely]] {
            insert_growing( at.index_, key, std::forward<H>( handle ) );
            return at;
        }
        if constexpr ( std::is_nothrow_constructible_v<handle_type, H &&> ) {
            open_gap( at.index_ );
            new ( slots_ + at.index_ ) handle_type{ std::forward<H>( handle ) };
        } else {
            // a copy that fails must find the table as it was: it is made before anything moves
            handle_type value{ std::forward<H>( handle ) };
            open_gap( at.index_ );
            new ( slots_ + at.index_ ) handle_type{ std::move( value ) };
        }
        keys_[ at.index_ ] = key;
        ++size_;
        return at;
    }

    // Inserts a copy of every entry of `other` whose key is not held here and for which `wanted`
    // holds; `count` is how many that is. The table is grown once and the entries above each
    // insertion point are moved once, from the back: an entry takes its place among the keys below
    // the previous insertion point, so a few insertions into a long table move the table once
    // instead of once per entry.
    // [croaring-ref] deps/croaring/src/roaring.c:roaring_inplace_union_few (second loop)
    template <typename Wanted>
    void insert_absent_from( chunk_array const & other, index_type const count, Wanted const & wanted ) {
        if ( count == 0 ) { return; }
        assert( this != &other );
        auto const total{ size_ + count };
        // A table that has to grow is rebuilt in its new block, each run of entries going straight
        // to its final place, instead of being relocated first and moved again within the block.
        assert( !shared() );
        bool const relocating{ total > capacity_ };
        std::byte * fresh{ nullptr };
        auto new_capacity{ capacity_ };
        auto * dst_slots{ slots_ };
        auto * dst_keys { keys_ };
        if ( relocating ) {
            auto const capacity{ grown_capacity( total ) };
            fresh     = allocate_block( prefix_bytes( capacity ) + bytes_for( capacity ) );
            if constexpr ( shareable ) {
                count_from_one( fresh, capacity );
            }
            dst_slots = reinterpret_cast<handle_type *>( fresh + prefix_bytes( capacity ) );
            dst_keys  = reinterpret_cast<chunk_type  *>( fresh + prefix_bytes( capacity ) + keys_offset( capacity ) );
            new_capacity = capacity;
        }
        auto end{ size_ };                              // [ 0, end ) is still in place
        auto dst{ total };                              // [ dst, total ) is final
        try {
            for ( auto j{ other.size_ }; j-- != 0 && dst > end; ) {
                auto const key{ other.keys_[ j ] };
                auto const index{ static_cast<index_type>( std::lower_bound( keys_, keys_ + end, key ) - keys_ ) };
                if ( ( index < end && keys_[ index ] == key ) || !wanted( other.slots_[ j ] ) ) { continue; }
                handle_type copy{ other.slots_[ j ] };  // may throw: nothing has moved yet for this entry
                auto const tail{ end - index };
                dst -= tail;
                std::memmove( static_cast<void *>( dst_slots + dst ), static_cast<void const *>( slots_ + index ), std::size_t{ tail } * sizeof( handle_type ) );
                std::memmove( dst_keys + dst, keys_ + index, std::size_t{ tail } * sizeof( chunk_type ) );
                --dst;
                new ( dst_slots + dst ) handle_type{ std::move( copy ) };
                dst_keys[ dst ] = key;
                end = index;
            }
        } catch ( ... ) {
            if ( relocating ) {
                // The entries held are still in this table; those of the new block that are not among
                // them are the copies made so far.
                for ( auto i{ dst }; i < total; ++i ) {
                    if ( !std::binary_search( keys_, keys_ + size_, dst_keys[ i ] ) ) { dst_slots[ i ].~handle_type(); }
                }
                free_block( fresh );
            } else {
                close_gap( end, dst, total );
            }
            throw;
        }
        assert( dst == end && "the count was exact" );
        if ( relocating ) {
            if ( end != 0 ) {
                std::memcpy( static_cast<void *>( dst_slots ), static_cast<void const *>( slots_ ), std::size_t{ end } * sizeof( handle_type ) );
                std::memcpy( dst_keys, keys_, std::size_t{ end } * sizeof( chunk_type ) );
            }
            if ( slots_ ) { free_block( reinterpret_cast<std::byte *>( slots_ ) - prefix_bytes( capacity_ ) ); }
            slots_    = dst_slots;
            keys_     = dst_keys;
            capacity_ = new_capacity;
        }
        size_ = total;
    }

    // Removes the entry at `at` and returns the position of the entry that followed it.
    cursor erase( cursor const at ) {
        erase_range( at.index_, at.index_ + 1 );
        return at;
    }

    // Appends an entry whose key is above every key held. Returns whether the existing entries moved.
    template <typename H>
    bool push_back( chunk_type const key, H && handle ) {
        if ( size_ == capacity_ ) [[unlikely]] {
            insert_growing( size_, key, std::forward<H>( handle ) );
            return true;
        }
        new ( slots_ + size_ ) handle_type{ std::forward<H>( handle ) };
        keys_[ size_ ] = key;
        ++size_;
        return false;
    }

    // Storage for the next appended entry, to be filled with a handle and then committed under its
    // key. Capacity for it must have been reserved; nothing is moved. The opened slot is not part
    // of the table until committed.
    [[nodiscard]] handle_type * open_back( bool & moved ) noexcept {
        assert( size_ < capacity_ && "open_back() needs reserved capacity" );
        moved = false;
        return slots_ + size_;
    }
    void commit_back( chunk_type const key ) noexcept {
        assert( size_ < capacity_ );
        keys_[ size_ ] = key;
        ++size_;
    }

    // Makes room for `count` entries; returns whether the existing entries moved.
    bool reserve( std::size_t const count ) {
        if ( static_cast<index_type>( count ) > capacity_ ) {
            relocate( static_cast<index_type>( count ) );
            return true;
        }
        return false;
    }

    void shrink_to_fit() {
        if ( size_ == 0 ) {
            release();
        } else if ( size_ < capacity_ ) {
            relocate( size_ );
        }
    }

    // Destroys every entry; the capacity stays. The block must not be shared. An empty table (as a store's table of
    // retired payloads mostly is) costs no call of the walk, and a table of one entry (the result of an operation on
    // small bitmaps) takes one call of its entry's release, not the walk's entry and exit.
    void destroy_all() noexcept {
        assert( !shared() );
        if ( size_ > 1 ) {
            destroy_entries();
        } else if ( size_ == 1 ) {
            slots_[ 0 ].destroy_in_table();
            size_ = 0;
        }
    }

    // destroy_all() with the walk of the entries in the caller, for the retired table of a scratch bitmap, which every
    // operation into it empties: the walk is not a call of its own.
    [[ gnu::always_inline ]] void destroy_all_in_place() noexcept {
        assert( !shared() );
        if ( size_ != 0 ) {
            destroy_walk();
        }
    }

    // Lets go of the block: the last table that holds it destroys the entries and frees it.
    void release() noexcept {
        if constexpr ( shareable ) {
            if ( slots_ != nullptr ) {
                drop_block();
                slots_    = nullptr;
                keys_     = nullptr;
                capacity_ = 0;
            }
            size_ = 0;
        } else {
            destroy_all();
            if ( slots_ ) {
                free_block( reinterpret_cast<std::byte *>( slots_ ) );
                slots_    = nullptr;
                keys_     = nullptr;
                capacity_ = 0;
            }
        }
    }

    // Four field exchanges: the generation swap (temp + two move-assigns, each releasing an
    // already-empty table) showed up as a tenth of a small-result band.
    [[gnu::always_inline]] void swap( chunk_array & other ) noexcept {
        std::swap( slots_   , other.slots_    );
        std::swap( keys_    , other.keys_     );
        std::swap( size_    , other.size_     );
        std::swap( capacity_, other.capacity_ );
    }

    // Makes this a copy of `other`, with entries of its own.
    void copy_from( chunk_array const & other ) {
        destroy_all();
        if ( other.size_ == 0 ) { return; }
        reserve( other.size_ );
        std::memcpy( keys_, other.keys_, std::size_t{ other.size_ } * sizeof( chunk_type ) );
        // size_ tracks each constructed handle so a throwing clone leaves the table consistent.
        auto const count{ other.size_ };
        auto const * const from{ other.slots_ };
        if constexpr ( count_prefetch_distance != 0 ) {
            // the entries that have another this far ahead of them ask for its count first
            for ( ; size_ + count_prefetch_distance < count; ++size_ ) {
                from[ size_ + count_prefetch_distance ].prefetch_payload_count();
                new ( slots_ + size_ ) handle_type{ from[ size_ ] };
            }
        }
        for ( ; size_ < count; ++size_ ) {
            new ( slots_ + size_ ) handle_type{ from[ size_ ] };
        }
    }

    // The in-place rewrite of the table by the walk that is consuming it (the shrinking set
    // operations, &= and -=): the walk visits the entries in key order and, for each, either keeps
    // it (put back as it is, or as the walk modified it in place) or replaces it; every entry it
    // does not mention is dropped. The entries written are always behind the walk, so none is
    // overwritten before it has been read. `retire` receives the payload of each entry that goes
    // away. finish() ends the rewrite and must be called once.
    template <typename Retire>
    class rewriter {
    public:
        rewriter( chunk_array & table, Retire retire ) noexcept : table_{ &table }, retire_{ std::move( retire ) } {}

        // The entry at `from`, which the walk has finished with, is kept. An entry that is already where it
        // belongs (nothing before it was dropped) is only passed.
        void keep( cursor const from ) {
            if ( write_ != from.index_ ) [[unlikely]] {
                move_down( from );
            }
            ++write_;
        }

        // The entries from `from` up to `to`, which the walk has not looked at, are kept: when nothing before them
        // was dropped they are already in place.
        void keep_until( cursor const from, cursor const to ) {
            if ( write_ == from.index_ ) [[likely]] {
                write_ = to.index_;
                return;
            }
            for ( auto at{ from }; at.index_ != to.index_; ++at ) {
                keep( at );
            }
        }

        // The entries from `from` on, which the walk has not looked at, are kept: when nothing before them was
        // dropped they are already in place.
        void keep_rest( cursor const from ) {
            if ( write_ == from.index_ ) [[likely]] {
                write_ = table_->size_;
                return;
            }
            for ( auto at{ from }; at.index_ != table_->size_; ++at ) {
                keep( at );
            }
        }

        // The walk's current entry is replaced by (key, container).
        void put( chunk_type const key, handle_type && container ) {
            table_->keys_[ write_ ] = key;
            retire_( std::move( table_->slots_[ write_ ] ) );
            table_->slots_[ write_ ] = std::move( container );
            ++write_;
        }

        // A walk that dropped nothing (the sole-owner in-place filters of one chunk are all of this kind) has nothing to
        // end: the test is inlined into it and the dropping is out of line.
        [[gnu::always_inline]] void finish() noexcept {
            if ( write_ != table_->size_ ) [[unlikely]] {
                drop_unwritten();
            }
        }

    private:
        [[gnu::noinline]] void drop_unwritten() noexcept {
            for ( auto i{ write_ }; i < table_->size_; ++i ) {
                retire_( std::move( table_->slots_[ i ] ) );
            }
            table_->erase_range( write_, table_->size_ );
        }

        [[gnu::noinline]] void move_down( cursor const from ) {
            table_->keys_[ write_ ] = table_->keys_[ from.index_ ];
            retire_( std::move( table_->slots_[ write_ ] ) );
            table_->slots_[ write_ ] = std::move( table_->slots_[ from.index_ ] );
        }

        chunk_array * table_;
        Retire        retire_;
        index_type    write_{ 0 };
    };

    // Checks the structural invariants; the first one that does not hold, or nullptr.
    [[nodiscard]] char const * validate() const noexcept {
        for ( index_type i{ 1 }; i < size_; ++i ) {
            if ( !( keys_[ i - 1 ] < keys_[ i ] ) ) { return "chunk keys are not strictly ascending"; }
        }
        return size_ <= capacity_ ? nullptr : "the size exceeds the capacity";
    }

private:
    // A table of fewer chunks gets no last-key shortcut in find().
    static constexpr index_type shortcut_min_chunks{ 5 };

    // The tables find() compares in one 32-byte vector of 16-bit keys: from window_min_keys to window_max_keys. The
    // halving tells fewer apart in a step or two, which the vector does not beat.
    static constexpr index_type window_min_keys{ 3 };
    static constexpr index_type window_max_keys{ 16 };

#if FRSR_ROARING_NODE_SCAN_AVX2
    // find() of a table of 16-bit keys that fits the window: the 32 bytes that end at the last key are
    // compared with `key` at once. The window starts before the first key of a table of fewer, but
    // inside the block: the handles, 32 bytes each, precede the keys. Those lanes are shifted out of
    // the mask, which has two bits per key.
    // A portable vector form was measured slower here; clang: llvm/llvm-project#251935.
    [[nodiscard]] [[gnu::always_inline]] cursor find_in_window( chunk_type const key ) const noexcept {
        auto const window{ _mm256_loadu_si256( reinterpret_cast<__m256i const *>( keys_ + size_ ) - 1 ) };
        auto const equal { _mm256_cmpeq_epi16( window, _mm256_set1_epi16( static_cast<short>( key ) ) ) };
        auto const found { static_cast<unsigned>( _mm256_movemask_epi8( equal ) ) >> ( 2 * ( window_max_keys - size_ ) ) };
        return found != 0 ? cursor{ static_cast<index_type>( std::countr_zero( found ) / 2 ) } : end();
    }

    // The same for a table of up to twice as many keys: its first 16 and its last 16, which overlap in a table of less than 32.
    [[nodiscard]] [[gnu::always_inline]] cursor find_in_two_windows( chunk_type const key ) const noexcept {
        auto const last_window{ size_ - window_max_keys };
        auto const wanted     { _mm256_set1_epi16( static_cast<short>( key ) ) };
        auto const equal      { [ & ]( chunk_type const * const window ) noexcept {
            return std::uint64_t{ static_cast<unsigned>( _mm256_movemask_epi8( _mm256_cmpeq_epi16( _mm256_loadu_si256( reinterpret_cast<__m256i const *>( window ) ), wanted ) ) ) };
        } };
        auto const found{ equal( keys_ ) | ( equal( keys_ + last_window ) << ( 2 * last_window ) ) };
        return found != 0 ? cursor{ static_cast<index_type>( std::countr_zero( found ) / 2 ) } : end();
    }
#endif

    // find() of a table of four chunks: the halving, unrolled. The two keys the second step may compare are loaded
    // with the one the first step compares, so the second compare waits for the first compare and a select, not for a
    // load that depends on them: what a probe does next (the container behind the key) starts that much sooner, and a
    // probe's cost is mostly the chain of loads that leads to its answer. The loads are kept apart by keep_in_register():
    // the compiler would merge the select of two loads into one load of the selected address, the dependent load again.
    [[nodiscard]] [[gnu::always_inline]] cursor find_in_four( std::common_type_t<chunk_type, std::uint32_t> const key ) const noexcept {
        auto lower { keys_[ 1 ] };
        auto upper { keys_[ 3 ] };
        keep_in_register( lower );
        keep_in_register( upper );
        auto const above { keys_[ 2 ] <= key };
        auto const base  { index_type{ above } * 2 + index_type{ ( above ? upper : lower ) <= key } };
        return keys_[ base ] == key ? cursor{ base } : end();
    }

    // A table whose keys fit this many bytes (two cache lines) is searched without prefetching.
    static constexpr std::size_t resident_keys_bytes{ 2 * 64 };

    [[nodiscard]] static constexpr std::size_t bytes_for( index_type const capacity ) noexcept { return std::size_t{ capacity } * ( sizeof( handle_type ) + sizeof( chunk_type ) ); }
    [[nodiscard]] static constexpr std::size_t keys_offset( index_type const capacity ) noexcept { return std::size_t{ capacity } * sizeof( handle_type ); }

    void steal( chunk_array & other ) noexcept {
        slots_    = std::exchange( other.slots_   , nullptr );
        keys_     = std::exchange( other.keys_    , nullptr );
        size_     = std::exchange( other.size_    , 0 );
        capacity_ = std::exchange( other.capacity_, 0 );
    }

    // The growing arm of an insertion, kept out of line: the source may live in this very table,
    // which the relocation would move from under it, so it is materialized before the table grows.
    // Only this (cold) path pays for that copy; the common insertion constructs straight into the slot.
    template <typename H>
    [[using gnu: cold, noinline]] void insert_growing( index_type const index, chunk_type const key, H && handle ) {
        handle_type value{ std::forward<H>( handle ) };
        grow( size_ + 1 );
        open_gap( index );
        new ( slots_ + index ) handle_type{ std::move( value ) };
        keys_[ index ] = key;
        ++size_;
    }

    // Shifts [index, size_) up by one (both arrays, memmove: trivially moveable handles). Requires size_ < capacity_.
    void open_gap( index_type const index ) noexcept {
        auto const tail{ std::size_t{ size_ } - index };
        std::memmove( static_cast<void *>( slots_ + index + 1 ), static_cast<void const *>( slots_ + index ), tail * sizeof( handle_type ) );
        std::memmove( keys_  + index + 1, keys_  + index, tail * sizeof( chunk_type ) );
    }

    // Entries [ end, dst ) of the first `total` are a hole between the entries below and the ones above
    // it: moves the upper ones down and sets the size to what is held.
    void close_gap( index_type const end, index_type const dst, index_type const total ) noexcept {
        std::memmove( static_cast<void *>( slots_ + end ), static_cast<void const *>( slots_ + dst ), std::size_t{ total - dst } * sizeof( handle_type ) );
        std::memmove( keys_ + end, keys_ + dst, std::size_t{ total - dst } * sizeof( chunk_type ) );
        size_ = end + ( total - dst );
    }

    // Destroys [first, last) and closes the gap.
    void erase_range( index_type const first, index_type const last ) noexcept {
        for ( auto i{ first }; i < last; ++i ) {
            slots_[ i ].~handle_type();
        }
        auto const tail{ std::size_t{ size_ } - last };
        std::memmove( static_cast<void *>( slots_ + first ), static_cast<void const *>( slots_ + last ), tail * sizeof( handle_type ) );
        std::memmove( keys_ + first, keys_ + last, tail * sizeof( chunk_type ) );
        size_ -= ( last - first );
    }

    // The room a full table makes to hold `required` entries: room for four with the first one, and from there on twice
    // what it had, 5/4 past 1024. shrink_to_fit() gives back what a table of fewer chunks does not use.
    // [croaring-ref] roaring_array.c extend_array: double while small, 5/4 past 1024.
    [[nodiscard]] index_type grown_capacity( index_type const required ) const noexcept {
        return std::max( { required, capacity_ < 1024 ? capacity_ * 2 : capacity_ + capacity_ / 4, index_type{ 4 } } );
    }
    [[using gnu: cold, noinline]] void grow( index_type const required ) {
        relocate( grown_capacity( required ) );
    }

    // Both arrays move to a fresh block of `capacity` entries (never below size_): handles by
    // memcpy (trivially moveable), keys likewise. The block must not be shared.
    void relocate( index_type const capacity ) {
        assert( !shared() );
        auto * const fresh{ allocate_block( prefix_bytes( capacity ) + bytes_for( capacity ) ) };
        if constexpr ( shareable ) {
            count_from_one( fresh, capacity );
        }
        auto * const fresh_slots{ reinterpret_cast<handle_type *>( fresh + prefix_bytes( capacity ) ) };
        auto * const fresh_keys { reinterpret_cast<chunk_type  *>( fresh + prefix_bytes( capacity ) + keys_offset( capacity ) ) };
        if ( size_ != 0 ) {
            std::memcpy( static_cast<void *>( fresh_slots ), static_cast<void const *>( slots_ ), std::size_t{ size_ } * sizeof( handle_type ) );
            std::memcpy( fresh_keys , keys_ , std::size_t{ size_ } * sizeof( chunk_type  ) );
        }
        if ( slots_ ) {
            free_block( reinterpret_cast<std::byte *>( slots_ ) - prefix_bytes( capacity_ ) );
        }
        slots_    = fresh_slots;
        keys_     = fresh_keys;
        capacity_ = capacity;
    }

    // A walk at entry `at` that writes the payload counts fetches the one table_sharing_policy::prefetch_distance ahead.
    [[gnu::always_inline]] void prefetch_count_ahead( index_type const at ) const noexcept requires( shareable ) {
        if constexpr ( table_sharing_policy::prefetch_distance != 0 ) {
            if ( at + table_sharing_policy::prefetch_distance < size_ ) {
                slots_[ at + table_sharing_policy::prefetch_distance ].prefetch_payload_count();
            }
        }
    }
    // Whether a block of `capacity` entries counts the tables that hold it (only such a block is ever shared).
    [[nodiscard]] static constexpr bool counted( index_type const capacity ) noexcept {
        return shareable && capacity > small_capacity;
    }
    // The bytes in front of the handles of a block of `capacity` entries: the prefix that holds the count.
    [[nodiscard]] static constexpr std::size_t prefix_bytes( index_type const capacity ) noexcept {
        if constexpr ( small_capacity != 0 ) {
            return counted( capacity ) ? table_prefix_bytes : 0;
        } else {
            (void)capacity;
            return table_prefix_bytes;
        }
    }
    // The count of a fresh block of `capacity` entries (the handles start prefix_bytes( capacity ) into it): this
    // table alone holds it.
    static void count_from_one( std::byte * const block, index_type const capacity ) noexcept requires( shareable ) {
        if ( counted( capacity ) ) {
            cow_policy::rc_construct( block + table_prefix_bytes - handle_type::rc_prefix_bytes );
        }
    }
    // A block of `capacity` entries, held by this table alone; the handles start where the result points.
    [[nodiscard]] static handle_type * allocate_table( index_type const capacity ) requires( shareable ) {
        auto * const block{ allocate_block( prefix_bytes( capacity ) + bytes_for( capacity ) ) };
        count_from_one( block, capacity );
        return reinterpret_cast<handle_type *>( block + prefix_bytes( capacity ) );
    }
    static void free_table( handle_type * const slots, index_type const capacity ) noexcept requires( shareable ) {
        free_block( reinterpret_cast<std::byte *>( slots ) - prefix_bytes( capacity ) );
    }
    [[nodiscard]] static chunk_type * keys_of( handle_type * const slots, index_type const capacity ) noexcept requires( shareable ) {
        return reinterpret_cast<chunk_type *>( reinterpret_cast<std::byte *>( slots ) + keys_offset( capacity ) );
    }

    // The count of the tables that hold the block, the word right before the first handle.
    [[nodiscard]] std::byte * rc_slot() const noexcept {
        return reinterpret_cast<std::byte *>( slots_ ) - handle_type::rc_prefix_bytes;
    }

    // destroy_all() of a table that holds entries. Flattened so that a table that goes away pays each handle's release
    // in this loop, not through whatever out-of-line copy of it the compiler made.
    [[ gnu::flatten ]] void destroy_entries() noexcept {
        destroy_walk();
    }

    // The walk that destroys the entries, with every handle's release inlined into it.
    [[ gnu::flatten, gnu::always_inline ]] void destroy_walk() noexcept {
        auto const count{ size_ };
        auto * const slots{ slots_ };
        index_type i{ 0 };
        if constexpr ( count_prefetch_distance != 0 ) {
            // the entries that have another this far ahead of them ask for its count first
            for ( ; i + count_prefetch_distance < count; ++i ) {
                slots[ i + count_prefetch_distance ].prefetch_payload_count();
                slots[ i ].~handle_type();
            }
        }
        for ( ; i < count; ++i ) {
            slots[ i ].~handle_type();
        }
        size_ = 0;
    }

    // Gives up this table's count on its block (which it holds); the last holder (the only one, of a block that
    // counts none) destroys the entries and frees the block. The fields are left as they are.
    void drop_block() noexcept requires( shareable ) {
        if ( !counted( capacity_ ) || cow_policy::rc_decrement_is_last( rc_slot() ) ) {
            for ( index_type i{ 0 }; i < size_; ++i ) {
                prefetch_count_ahead( i );
                slots_[ i ].~handle_type();
            }
            free_table( slots_, capacity_ );
        }
    }

    [[nodiscard]] static std::byte * allocate_block( std::size_t const bytes ) {
#if FRSR_ROARING_HAS_MIMALLOC
        auto * const block{ static_cast<std::byte *>( mi_malloc( bytes ) ) };
        if ( block == nullptr ) [[unlikely]] { throw std::bad_alloc{}; }
        return block;
#else
        return static_cast<std::byte *>( ::operator new( bytes ) );
#endif
    }
    static void free_block( std::byte * const block ) noexcept {
#if FRSR_ROARING_HAS_MIMALLOC
        mi_free( block );
#else
        ::operator delete( block );
#endif
    }

    handle_type * slots_   { nullptr };
    chunk_type  * keys_    { nullptr };
    index_type    size_    { 0 };
    index_type    capacity_{ 0 };
};

} // namespace frsr::roaring::detail
