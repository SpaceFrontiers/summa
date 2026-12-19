//! Async SSTable with lazy loading via FileSlice
//!
//! Memory-efficient design - only loads minimal metadata into memory,
//! blocks are loaded on-demand.
//!
//! ## Key Features
//!
//! 1. **FST-based Block Index**: Uses Finite State Transducer for key lookup
//!    - Can be mmap'd directly without parsing into heap-allocated structures
//!    - ~90% memory reduction compared to `Vec<BlockIndexEntry>`
//!
//! 2. **Bitpacked Block Addresses**: Offsets and lengths stored with delta encoding
//!    - Minimal memory footprint for block metadata
//!
//! 3. **Dictionary Compression**: Zstd dictionary for 15-30% better compression
//!
//! 4. **Configurable Compression Level**: Levels 1-22 for space/speed tradeoff
//!
//! 5. **Bloom Filter**: Fast negative lookups to skip unnecessary I/O

mod decoded_block;
mod routing;
use routing::Routing;
#[cfg(test)]
mod dictionary_config_tests;

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use std::io::{self, Read, Write};
use std::sync::Arc;

use super::block_cache::{BlockCacheKey, BlockCacheNamespace, SharedBlockCache};
#[cfg(feature = "fst-index")]
use super::sstable_index::FstBlockIndex;
use super::sstable_index::{BlockAddr, BlockIndex, MmapBlockIndex};
use super::vint::{read_vint, read_vint_slice, skip_vint, write_vint};
use crate::compression::{CompressionDict, CompressionLevel};
use crate::directories::{FileHandle, OwnedBytes};
pub(crate) use decoded_block::DecodedBlock;
use decoded_block::SuffixFilter;

/// SSTable magic number written by this build — version 5: data blocks carry
/// restart points (every `RESTART_INTERVAL` entries a full key plus a trailer
/// of restart offsets), so a point lookup binary-searches the restarts and
/// decodes at most `RESTART_INTERVAL` entries instead of scanning the block.
pub const SSTABLE_MAGIC: u32 = 0x53544235; // "STB5"
/// Entries between two restart points inside a data block (v5).
pub const RESTART_INTERVAL: usize = 16;

/// Block size for SSTable (16KB default)
pub const BLOCK_SIZE: usize = 16 * 1024;

/// Validated flush target for an STB5 data block. A single entry and its
/// restart trailer may exceed the target, but never the reader safety limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SSTableBlockSize(usize);

impl SSTableBlockSize {
    pub fn bytes(self) -> usize {
        self.0
    }
}

impl std::str::FromStr for SSTableBlockSize {
    type Err = io::Error;

    fn from_str(value: &str) -> io::Result<Self> {
        let bytes = value
            .parse::<usize>()
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
        Self::try_from(bytes)
    }
}

impl std::fmt::Display for SSTableBlockSize {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.bytes().fmt(formatter)
    }
}

impl Default for SSTableBlockSize {
    fn default() -> Self {
        Self(BLOCK_SIZE)
    }
}

impl TryFrom<usize> for SSTableBlockSize {
    type Error = io::Error;

    fn try_from(bytes: usize) -> io::Result<Self> {
        if !(512..=1024 * 1024).contains(&bytes) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "SSTable block target must be in 512..=1048576 bytes",
            ));
        }
        Ok(Self(bytes))
    }
}

/// Default dictionary size (64KB)
pub const DEFAULT_DICT_SIZE: usize = 64 * 1024;

/// Bloom filter bits per key (10 bits ≈ 1% false positive rate)
pub const BLOOM_BITS_PER_KEY: usize = 10;

/// Bloom filter hash count (optimal for 10 bits/key)
pub const BLOOM_HASH_COUNT: usize = 7;
const BLOOM_FILTER_HEADER_SIZE: usize = 16;

const MAX_SSTABLE_BLOCK_BYTES: usize = 64 * 1024 * 1024;
const MAX_SSTABLE_DICTIONARY_BYTES: u64 = 16 * 1024 * 1024;

/// Results and truncation flag returned by a budgeted prefix scan.
pub type PrefixScanResult<V> = (Vec<(Vec<u8>, V)>, bool);

// ============================================================================
// Bloom Filter Implementation
// ============================================================================
/// Simple bloom filter for key existence checks
#[derive(Debug, Clone)]
pub struct BloomFilter {
    bits: BloomBits,
    num_bits: usize,
    num_hashes: usize,
}

/// Bloom filter storage — Vec for write path, OwnedBytes for zero-copy read path.
#[derive(Debug, Clone)]
enum BloomBits {
    /// Mutable storage for building (SSTable writer)
    Vec(Vec<u64>),
    /// Zero-copy mmap reference for reading (raw LE u64 words, no header)
    Bytes(OwnedBytes),
}

impl BloomBits {
    #[inline]
    fn len(&self) -> usize {
        match self {
            BloomBits::Vec(v) => v.len(),
            BloomBits::Bytes(b) => b.len() / 8,
        }
    }

    #[inline]
    fn get(&self, word_idx: usize) -> u64 {
        match self {
            BloomBits::Vec(v) => v[word_idx],
            BloomBits::Bytes(b) => {
                let off = word_idx * 8;
                u64::from_le_bytes([
                    b[off],
                    b[off + 1],
                    b[off + 2],
                    b[off + 3],
                    b[off + 4],
                    b[off + 5],
                    b[off + 6],
                    b[off + 7],
                ])
            }
        }
    }

    #[inline]
    fn set_bit(&mut self, word_idx: usize, bit_idx: usize) {
        match self {
            BloomBits::Vec(v) => v[word_idx] |= 1u64 << bit_idx,
            BloomBits::Bytes(_) => panic!("cannot mutate read-only bloom filter"),
        }
    }

    fn size_bytes(&self) -> usize {
        match self {
            BloomBits::Vec(v) => v.len() * 8,
            BloomBits::Bytes(b) => b.len(),
        }
    }

    fn write_to(&self, writer: &mut (impl Write + ?Sized)) -> io::Result<()> {
        match self {
            BloomBits::Vec(words) => {
                #[cfg(target_endian = "little")]
                {
                    // SAFETY: u64 has no padding and the native byte order is
                    // the on-disk little-endian order.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            words.as_ptr().cast::<u8>(),
                            words.len().saturating_mul(8),
                        )
                    };
                    writer.write_all(bytes)
                }
                #[cfg(target_endian = "big")]
                {
                    for &word in words {
                        writer.write_u64::<LittleEndian>(word)?;
                    }
                    Ok(())
                }
            }
            BloomBits::Bytes(bytes) => writer.write_all(bytes.as_slice()),
        }
    }
}

impl BloomFilter {
    pub(crate) const SERIALIZED_HEADER_SIZE: usize = BLOOM_FILTER_HEADER_SIZE;

    /// Create a new bloom filter sized for expected number of keys
    pub fn new(expected_keys: usize, bits_per_key: usize) -> Self {
        let num_bits = expected_keys.saturating_mul(bits_per_key).max(64);
        let num_words = num_bits.div_ceil(64);
        Self {
            bits: BloomBits::Vec(vec![0u64; num_words]),
            num_bits,
            num_hashes: BLOOM_HASH_COUNT,
        }
    }

    /// Smallest key count used by [`Self::for_sstable`]: `bits_per_key × 2^k`
    /// with `k ≥ 6` is a whole number of words for any `bits_per_key`.
    const MIN_SSTABLE_KEYS: usize = 64;

    fn sstable_bits(keys: usize, bits_per_key: usize) -> usize {
        keys.max(Self::MIN_SSTABLE_KEYS)
            .next_power_of_two()
            .saturating_mul(bits_per_key.max(1))
    }

    /// Canonical SSTable sizing: `bits_per_key` × the next power of two of
    /// `keys`. A filter built for any upper bound folds exactly to the size
    /// for the actual count ([`Self::fold_for_sstable`]), so streaming
    /// writers produce the same bytes as writers that knew the count.
    pub(crate) fn for_sstable(keys: usize, bits_per_key: usize) -> Self {
        let num_bits = Self::sstable_bits(keys, bits_per_key);
        Self {
            bits: BloomBits::Vec(vec![0u64; num_bits / 64]),
            num_bits,
            num_hashes: BLOOM_HASH_COUNT,
        }
    }

    /// Fold a filter built by [`Self::for_sstable`] for an upper bound down to
    /// the canonical size for `keys`. Bit `p` maps to `p mod m`, which is
    /// where `(h1 + i·h2) mod m` lands because `m` divides the built size.
    pub(crate) fn fold_for_sstable(self, keys: usize, bits_per_key: usize) -> Self {
        let num_bits = Self::sstable_bits(keys, bits_per_key);
        let BloomBits::Vec(words) = &self.bits else {
            return self;
        };
        if num_bits >= self.num_bits || !self.num_bits.is_multiple_of(num_bits) {
            return self;
        }
        let target_words = num_bits / 64;
        let mut folded = vec![0u64; target_words];
        for (index, word) in words.iter().enumerate() {
            folded[index % target_words] |= word;
        }
        Self {
            bits: BloomBits::Vec(folded),
            num_bits,
            num_hashes: self.num_hashes,
        }
    }

    /// Create from serialized bytes into a mutable Vec (for building/mutation).
    /// Unlike `from_owned_bytes`, this copies data into a `Vec<u64>` so that
    /// `insert()` works. Used by the primary-key bloom cache.
    pub fn from_bytes_mutable(data: &[u8]) -> io::Result<Self> {
        let (num_bits, num_hashes, num_words) = Self::dimensions(data, data.len())?;
        let mut vec = vec![0u64; num_words];
        for (i, v) in vec.iter_mut().enumerate() {
            let off = BLOOM_FILTER_HEADER_SIZE + i * 8;
            *v = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
        }

        Ok(Self {
            bits: BloomBits::Vec(vec),
            num_bits,
            num_hashes,
        })
    }

    /// Create from serialized OwnedBytes (zero-copy for mmap)
    pub fn from_owned_bytes(data: OwnedBytes) -> io::Result<Self> {
        let (num_bits, num_hashes, num_words) = Self::dimensions(data.as_slice(), data.len())?;

        // Slice past the header to get raw u64 LE words (zero-copy).
        let bits_bytes =
            data.slice(BLOOM_FILTER_HEADER_SIZE..BLOOM_FILTER_HEADER_SIZE + num_words * 8);

        Ok(Self {
            bits: BloomBits::Bytes(bits_bytes),
            num_bits,
            num_hashes,
        })
    }

    fn dimensions(d: &[u8], serialized_len: usize) -> io::Result<(usize, usize, usize)> {
        let (bits, hashes, words) = validate_bloom_header(d, serialized_len as u64)?;
        let bits = usize::try_from(bits).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Bloom filter bit count exceeds addressable memory",
            )
        })?;
        Ok((bits, hashes as usize, words as usize))
    }

    /// Serialized header + word bytes.
    pub fn serialized_len(&self) -> usize {
        BLOOM_FILTER_HEADER_SIZE + self.bits.len() * 8
    }

    /// Stream the serialized representation without an intermediate buffer.
    pub fn write_to(&self, writer: &mut (impl Write + ?Sized)) -> io::Result<()> {
        let num_words = self.bits.len();
        write_bloom_header(writer, self.num_bits, self.num_hashes, num_words)?;
        self.bits.write_to(writer)
    }

    /// Serialize to bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut data = Vec::with_capacity(self.serialized_len());
        self.write_to(&mut data)
            .expect("writing a bloom filter to Vec cannot fail");
        data
    }

    /// Add a key to the filter
    pub fn insert(&mut self, key: &[u8]) {
        let (h1, h2) = bloom_hash_pair(key);
        self.insert_hashed(h1, h2);
    }

    /// Check if a key might be in the filter
    /// Returns false if definitely not present, true if possibly present
    pub fn may_contain(&self, key: &[u8]) -> bool {
        let (h1, h2) = bloom_hash_pair(key);
        for i in 0..self.num_hashes {
            let bit_pos = self.get_bit_pos(h1, h2, i);
            let word_idx = bit_pos / 64;
            let bit_idx = bit_pos % 64;
            if word_idx >= self.bits.len() || (self.bits.get(word_idx) & (1u64 << bit_idx)) == 0 {
                return false;
            }
        }
        true
    }

    /// Size in bytes
    pub fn size_bytes(&self) -> usize {
        BLOOM_FILTER_HEADER_SIZE + self.bits.size_bytes()
    }

    /// Insert a pre-computed hash pair into the filter
    pub fn insert_hashed(&mut self, h1: u64, h2: u64) {
        for i in 0..self.num_hashes {
            let bit_pos = self.get_bit_pos(h1, h2, i);
            let word_idx = bit_pos / 64;
            let bit_idx = bit_pos % 64;
            if word_idx < self.bits.len() {
                self.bits.set_bit(word_idx, bit_idx);
            }
        }
    }

    /// Get bit position for hash iteration i using double hashing
    #[inline]
    fn get_bit_pos(&self, h1: u64, h2: u64, i: usize) -> usize {
        (h1.wrapping_add((i as u64).wrapping_mul(h2)) % (self.num_bits as u64)) as usize
    }
}

fn write_bloom_header(
    writer: &mut (impl Write + ?Sized),
    num_bits: usize,
    num_hashes: usize,
    num_words: usize,
) -> io::Result<()> {
    writer.write_u64::<LittleEndian>(u64::try_from(num_bits).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "Bloom filter bit count exceeds u64",
        )
    })?)?;
    writer.write_u32::<LittleEndian>(u32::try_from(num_hashes).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "Bloom filter hash count exceeds u32",
        )
    })?)?;
    writer.write_u32::<LittleEndian>(u32::try_from(num_words).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "Bloom filter word count exceeds u32",
        )
    })?)?;
    Ok(())
}

// A skipped filter can have more bits than fit in wasm32 usize. Only
// narrow the bit count if we actually index the payload in memory.
fn validate_bloom_header(d: &[u8], len: u64) -> io::Result<(u64, u32, u32)> {
    if d.len() < BLOOM_FILTER_HEADER_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Bloom filter data too short",
        ));
    }
    let bits = u64::from_le_bytes(d[..8].try_into().unwrap());
    let hashes = u32::from_le_bytes(d[8..12].try_into().unwrap());
    let words = u32::from_le_bytes(d[12..16].try_into().unwrap());
    if bits == 0
        || !(1..=32).contains(&hashes)
        || bits.div_ceil(64) != u64::from(words)
        || len != BLOOM_FILTER_HEADER_SIZE as u64 + u64::from(words) * 8
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "inconsistent bloom filter dimensions",
        ));
    }
    Ok((bits, hashes, words))
}

/// Compute bloom filter hash pair for a key (standalone, no BloomFilter needed).
/// Shared by in-memory insertion, lookup and streaming construction (single pass).
#[inline]
fn bloom_hash_pair(key: &[u8]) -> (u64, u64) {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    for &byte in key {
        h1 ^= byte as u64;
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 = h2.wrapping_mul(0x100000001b3);
        h2 ^= byte as u64;
    }
    (h1, h2)
}

/// A value that can be stored in an [`SSTableWriter`] and read by an
/// [`AsyncSSTableReader`].
///
/// Implementations form part of the on-disk format. `deserialize` must consume
/// exactly the bytes written by one `serialize` call so the block decoder can
/// continue at the following entry.
pub trait SSTableValue: Clone + Send + Sync {
    /// Append this value's binary representation to `writer`.
    fn serialize<W: Write>(&self, writer: &mut W) -> io::Result<()>;

    /// Read one value from `reader`, leaving subsequent entry bytes untouched.
    fn deserialize<R: Read>(reader: &mut R) -> io::Result<Self>;

    /// Advance past one value without materializing it.
    ///
    /// Scans call this for entries whose key is rejected. Overrides must
    /// consume exactly the bytes `deserialize` consumes and reject the same
    /// malformed input; the default decodes and drops.
    #[inline]
    fn skip(reader: &mut &[u8]) -> io::Result<()> {
        Self::deserialize(reader).map(drop)
    }
}

/// u64 value implementation
impl SSTableValue for u64 {
    fn serialize<W: Write>(&self, writer: &mut W) -> io::Result<()> {
        write_vint(writer, *self)
    }

    fn deserialize<R: Read>(reader: &mut R) -> io::Result<Self> {
        read_vint(reader)
    }
}

/// `Vec<u8>` value implementation
impl SSTableValue for Vec<u8> {
    fn serialize<W: Write>(&self, writer: &mut W) -> io::Result<()> {
        write_vint(writer, self.len() as u64)?;
        writer.write_all(self)
    }

    fn deserialize<R: Read>(reader: &mut R) -> io::Result<Self> {
        let len = usize::try_from(read_vint(reader)?).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "SSTable value length too large")
        })?;
        if len > MAX_SSTABLE_BLOCK_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "SSTable value exceeds block safety limit",
            ));
        }
        let mut data = vec![0u8; len];
        reader.read_exact(&mut data)?;
        Ok(data)
    }
}

/// Sparse dimension info for SSTable-based sparse index
/// Stores offset and length for posting list lookup
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseDimInfo {
    /// Offset in sparse file where posting list starts
    pub offset: u64,
    /// Length of serialized posting list
    pub length: u32,
}

impl SparseDimInfo {
    pub fn new(offset: u64, length: u32) -> Self {
        Self { offset, length }
    }
}

impl SSTableValue for SparseDimInfo {
    fn serialize<W: Write>(&self, writer: &mut W) -> io::Result<()> {
        write_vint(writer, self.offset)?;
        write_vint(writer, self.length as u64)
    }

    fn deserialize<R: Read>(reader: &mut R) -> io::Result<Self> {
        let offset = read_vint(reader)?;
        let length = u32::try_from(read_vint(reader)?).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "sparse posting length exceeds u32",
            )
        })?;
        Ok(Self { offset, length })
    }
}

/// Maximum number of postings that can be inlined in TermInfo
pub const MAX_INLINE_POSTINGS: usize = 3;

#[derive(Clone, Debug)]
pub(crate) struct DecodedInlinePostings {
    docs: [u32; MAX_INLINE_POSTINGS],
    frequencies: [u32; MAX_INLINE_POSTINGS],
    len: usize,
}

impl DecodedInlinePostings {
    pub(crate) fn docs(&self) -> &[u32] {
        &self.docs[..self.len]
    }
    pub(crate) fn frequencies(&self) -> &[u32] {
        &self.frequencies[..self.len]
    }
}

/// Term info for posting list references
///
/// Supports two modes:
/// - **Inline**: Small posting lists (1-3 docs) stored directly in TermInfo
/// - **External**: Larger posting lists stored in separate .post file
///
/// This eliminates a separate I/O read for rare/unique terms.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TermInfo {
    /// Small posting list inlined directly (up to MAX_INLINE_POSTINGS entries)
    /// Each entry is (doc_id, term_freq) delta-encoded
    Inline {
        /// Number of postings (1-3)
        doc_freq: u8,
        /// Inline data: delta-encoded (doc_id, term_freq) pairs
        /// Format: [delta_doc_id, term_freq, delta_doc_id, term_freq, ...]
        data: [u8; 16],
        /// Actual length of data used
        data_len: u8,
    },
    /// Reference to external posting list in .post file
    External {
        posting_offset: u64,
        posting_len: u64,
        /// Score-ordered pages instead of the ordinary document-ordered block list.
        impact: bool,
        /// Optional scoring bytes immediately following the posting extent.
        scoring_len: u32,
        doc_freq: u32,
        /// Position data offset (0 if no positions)
        position_offset: u64,
        /// Position data length (0 if no positions)
        position_len: u64,
    },
}

impl TermInfo {
    /// Create an external reference
    pub fn external(posting_offset: u64, posting_len: u64, doc_freq: u32) -> Self {
        TermInfo::External {
            impact: false,
            scoring_len: 0,
            posting_offset,
            posting_len,
            doc_freq,
            position_offset: 0,
            position_len: 0,
        }
    }

    /// Create an external reference with position info
    pub fn external_with_positions(
        posting_offset: u64,
        posting_len: u64,
        doc_freq: u32,
        position_offset: u64,
        position_len: u64,
    ) -> Self {
        TermInfo::External {
            impact: false,
            scoring_len: 0,
            posting_offset,
            posting_len,
            doc_freq,
            position_offset,
            position_len,
        }
    }

    /// Try to create an inline TermInfo from posting data
    /// Returns None if posting list is too large to inline
    pub fn try_inline(doc_ids: &[u32], term_freqs: &[u32]) -> Option<Self> {
        if doc_ids.len() > MAX_INLINE_POSTINGS
            || doc_ids.is_empty()
            || doc_ids.len() != term_freqs.len()
        {
            return None;
        }

        let mut data = [0u8; 16];
        let mut cursor = std::io::Cursor::new(&mut data[..]);
        let mut prev_doc_id = 0u32;

        for (i, &doc_id) in doc_ids.iter().enumerate() {
            let delta = doc_id.checked_sub(prev_doc_id)?;
            if write_vint(&mut cursor, delta as u64).is_err() {
                return None;
            }
            if write_vint(&mut cursor, term_freqs[i] as u64).is_err() {
                return None;
            }
            prev_doc_id = doc_id;
        }

        let data_len = cursor.position() as u8;
        if data_len > 16 {
            return None;
        }

        Some(TermInfo::Inline {
            doc_freq: doc_ids.len() as u8,
            data,
            data_len,
        })
    }

    /// Try to create an inline TermInfo from an iterator of (doc_id, term_freq) pairs.
    /// Zero-allocation alternative to `try_inline` — avoids collecting into `Vec<u32>`.
    /// `count` is the number of postings (must match iterator length).
    pub fn try_inline_iter(count: usize, iter: impl Iterator<Item = (u32, u32)>) -> Option<Self> {
        if count > MAX_INLINE_POSTINGS || count == 0 {
            return None;
        }

        let mut data = [0u8; 16];
        let mut cursor = std::io::Cursor::new(&mut data[..]);
        let mut prev_doc_id = 0u32;

        let mut actual_count = 0usize;
        for (doc_id, tf) in iter {
            if actual_count >= count {
                return None;
            }
            let delta = doc_id.checked_sub(prev_doc_id)?;
            if write_vint(&mut cursor, delta as u64).is_err() {
                return None;
            }
            if write_vint(&mut cursor, tf as u64).is_err() {
                return None;
            }
            prev_doc_id = doc_id;
            actual_count += 1;
        }

        if actual_count != count {
            return None;
        }

        let data_len = cursor.position() as u8;

        Some(TermInfo::Inline {
            doc_freq: count as u8,
            data,
            data_len,
        })
    }

    pub(crate) fn is_impact(&self) -> bool {
        matches!(self, Self::External { impact: true, .. })
    }

    /// Get document frequency
    pub fn doc_freq(&self) -> u32 {
        match self {
            TermInfo::Inline { doc_freq, .. } => *doc_freq as u32,
            TermInfo::External { doc_freq, .. } => *doc_freq,
        }
    }

    /// Check if this is an inline posting list
    pub fn is_inline(&self) -> bool {
        matches!(self, TermInfo::Inline { .. })
    }

    /// Get external posting info (offset, len) - returns None for inline
    pub fn external_info(&self) -> Option<(u64, u64)> {
        match self {
            TermInfo::External {
                posting_offset,
                posting_len,
                ..
            } => Some((*posting_offset, *posting_len)),
            TermInfo::Inline { .. } => None,
        }
    }

    /// Get position info (offset, len) - returns None for inline or if no positions
    pub fn position_info(&self) -> Option<(u64, u64)> {
        match self {
            TermInfo::External {
                position_offset,
                position_len,
                ..
            } if *position_len > 0 => Some((*position_offset, *position_len)),
            _ => None,
        }
    }

    /// Decode inline postings into (doc_ids, term_freqs)
    /// Returns None if this is an external reference
    pub fn decode_inline(&self) -> Option<(Vec<u32>, Vec<u32>)> {
        self.decode_inline_fixed()
            .map(|decoded| (decoded.docs().to_vec(), decoded.frequencies().to_vec()))
    }

    pub(crate) fn decode_inline_fixed(&self) -> Option<DecodedInlinePostings> {
        match self {
            TermInfo::Inline {
                doc_freq,
                data,
                data_len,
            } => {
                if *doc_freq == 0
                    || *doc_freq as usize > MAX_INLINE_POSTINGS
                    || *data_len as usize > data.len()
                {
                    return None;
                }
                let mut decoded = DecodedInlinePostings {
                    docs: [0; MAX_INLINE_POSTINGS],
                    frequencies: [0; MAX_INLINE_POSTINGS],
                    len: usize::from(*doc_freq),
                };
                let mut reader = &data[..*data_len as usize];
                let mut prev_doc_id = 0u32;

                for i in 0..decoded.len {
                    let delta = u32::try_from(read_vint(&mut reader).ok()?).ok()?;
                    let tf = u32::try_from(read_vint(&mut reader).ok()?).ok()?;
                    let doc_id = prev_doc_id.checked_add(delta)?;
                    decoded.docs[i] = doc_id;
                    decoded.frequencies[i] = tf;
                    prev_doc_id = doc_id;
                }

                Some(decoded)
            }
            TermInfo::External { .. } => None,
        }
    }
}

impl SSTableValue for TermInfo {
    fn serialize<W: Write>(&self, writer: &mut W) -> io::Result<()> {
        match self {
            TermInfo::Inline {
                doc_freq,
                data,
                data_len,
            } => {
                if *doc_freq == 0
                    || *doc_freq as usize > MAX_INLINE_POSTINGS
                    || *data_len as usize > data.len()
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "invalid inline TermInfo",
                    ));
                }
                // Tag byte 0xFF = inline marker
                writer.write_u8(0xFF)?;
                writer.write_u8(*doc_freq)?;
                writer.write_u8(*data_len)?;
                writer.write_all(&data[..*data_len as usize])?;
            }
            TermInfo::External {
                posting_offset,
                posting_len,
                doc_freq,
                position_offset,
                position_len,
                scoring_len,
                impact,
            } => {
                let tag = u8::from(*position_len > 0)
                    | (u8::from(*scoring_len > 0) << 1)
                    | (u8::from(*impact) << 2);
                writer.write_u8(tag)?;
                write_vint(writer, *doc_freq as u64)?;
                write_vint(writer, *posting_offset)?;
                write_vint(writer, *posting_len)?;
                if *position_len > 0 {
                    write_vint(writer, *position_offset)?;
                    write_vint(writer, *position_len)?;
                }
                if *scoring_len > 0 {
                    write_vint(writer, u64::from(*scoring_len))?;
                }
            }
        }
        Ok(())
    }

    // Called for nearly every scanned entry; parsed from the slice directly.
    #[inline(always)]
    fn skip(reader: &mut &[u8]) -> io::Result<()> {
        let bytes = *reader;
        let vints = match bytes.first() {
            Some(0xFF) if bytes.len() >= 3 => {
                let (doc_freq, data_len) = (bytes[1] as usize, bytes[2] as usize);
                if doc_freq == 0 || doc_freq > MAX_INLINE_POSTINGS || data_len > 16 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid inline TermInfo lengths",
                    ));
                }
                let Some(rest) = bytes.get(3 + data_len..) else {
                    *reader = &[];
                    return Err(truncated_term_info());
                };
                *reader = rest;
                return Ok(());
            }
            Some(0x00) => 3,
            Some(0x01) => 5,
            Some(0x02 | 0x06) => 4,
            Some(0x03 | 0x07) => 6,
            Some(0xFF) | None => {
                *reader = &[];
                return Err(truncated_term_info());
            }
            Some(&tag) => return Err(invalid_term_info_tag(tag)),
        };
        *reader = &bytes[1..];
        for _ in 0..vints {
            skip_vint(reader)?;
        }
        Ok(())
    }

    fn deserialize<R: Read>(reader: &mut R) -> io::Result<Self> {
        let tag = reader.read_u8()?;

        if tag == 0xFF {
            // Inline
            let doc_freq = reader.read_u8()?;
            let data_len = reader.read_u8()?;
            if doc_freq == 0 || doc_freq as usize > MAX_INLINE_POSTINGS || data_len as usize > 16 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid inline TermInfo lengths",
                ));
            }
            let mut data = [0u8; 16];
            reader.read_exact(&mut data[..data_len as usize])?;
            Ok(TermInfo::Inline {
                doc_freq,
                data,
                data_len,
            })
        } else if tag <= 3 || matches!(tag, 6 | 7) {
            let doc_freq =
                u32::try_from(read_vint(reader)?).map_err(|_| invalid_term_info_tag(tag))?;
            let posting_offset = read_vint(reader)?;
            let posting_len = read_vint(reader)?;
            let (position_offset, position_len) = if tag & 1 != 0 {
                (read_vint(reader)?, read_vint(reader)?)
            } else {
                (0, 0)
            };
            let scoring_len = if tag & 2 != 0 {
                let n = read_vint(reader)?;
                if n == 0 || n > u32::MAX as u64 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid scoring length",
                    ));
                }
                n as u32
            } else {
                0
            };
            Ok(TermInfo::External {
                posting_offset,
                posting_len,
                scoring_len,
                impact: tag & 4 != 0,
                doc_freq,
                position_offset,
                position_len,
            })
        } else {
            Err(invalid_term_info_tag(tag))
        }
    }
}

fn truncated_term_info() -> io::Error {
    io::Error::new(io::ErrorKind::UnexpectedEof, "TermInfo truncated")
}

fn invalid_term_info_tag(tag: u8) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("Invalid TermInfo tag: {}", tag),
    )
}

/// Compute common prefix length
pub fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Decode one prefix-compressed key/value entry from an SSTable block.
///
/// Keeping this in one place is important: point lookup, scans, and iteration
/// must consume exactly the same number of bytes and reconstruct keys with the
/// same rules.
fn decode_block_entry<V: SSTableValue>(
    reader: &mut &[u8],
    current_key: &mut Vec<u8>,
) -> io::Result<V> {
    decode_block_key(reader, current_key)?;
    V::deserialize(reader)
}

/// Decode only the key of the next entry and return its shared-prefix length.
/// The value follows in `reader`; the caller must `deserialize` or `skip` it
/// before decoding another key.
#[inline(always)]
fn decode_block_key(reader: &mut &[u8], current_key: &mut Vec<u8>) -> io::Result<usize> {
    let common_prefix_len = read_vint_slice(reader)? as usize;
    let suffix_len = read_vint_slice(reader)? as usize;

    if suffix_len > reader.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "SSTable block suffix truncated",
        ));
    }

    current_key.truncate(common_prefix_len);
    append_key_suffix(current_key, reader, suffix_len);
    *reader = &reader[suffix_len..];
    Ok(common_prefix_len)
}

/// Append `entries[..len]` to `key`. Nearly every dictionary suffix is short,
/// and a `memmove` call per entry dominated warm scans; a fixed-width move is
/// inlined instead whenever both buffers have room for it.
#[inline(always)]
fn append_key_suffix(key: &mut Vec<u8>, entries: &[u8], len: usize) {
    const WIDE: usize = 16;
    if len <= WIDE && entries.len() >= WIDE {
        key.reserve(WIDE);
        // SAFETY: `entries` has at least WIDE readable bytes and `reserve`
        // provides WIDE writable bytes past `key.len()`. Only the first `len`
        // copied bytes (`len <= entries.len()`) become initialized contents.
        unsafe {
            std::ptr::copy_nonoverlapping(entries.as_ptr(), key.as_mut_ptr().add(key.len()), WIDE);
            key.set_len(key.len() + len);
        }
    } else {
        key.extend_from_slice(&entries[..len]);
    }
}

/// SSTable statistics for debugging
#[derive(Debug, Clone)]
pub struct SSTableStats {
    /// Number of independently compressed data blocks.
    pub num_blocks: usize,
    /// Number of entries retained in the sparse block index.
    pub num_sparse_entries: usize,
    /// Total number of key/value entries.
    pub num_entries: u64,
    /// Whether the table includes a bloom filter.
    pub has_bloom_filter: bool,
    /// Whether blocks use a shared compression dictionary.
    pub has_dictionary: bool,
    /// Serialized bloom-filter size in bytes.
    pub bloom_filter_size: usize,
    /// Compression dictionary size in bytes.
    pub dictionary_size: usize,
    /// Decompressed blocks that were served but never retained by the block
    /// cache because retention is disabled (`cache_blocks == 0` or a zero
    /// byte budget) or the block alone exceeds the byte budget. A non-zero
    /// value on a hot table means every lookup re-decompresses.
    pub cache_insert_bypasses: u64,
    /// Scans of shared-cache blocks too large (over 64 KiB) for entry
    /// offsets; they keep skipping values entry by entry.
    pub scan_index_bypasses: u64,
}

/// SSTable writer configuration
#[derive(Debug, Clone)]
pub struct SSTableWriterConfig {
    /// Target uncompressed entry bytes per block; default 16 KiB.
    pub block_size: SSTableBlockSize,
    /// Compression level (1-22, higher = better compression but slower)
    pub compression_level: CompressionLevel,
    /// Whether to train and use a dictionary for compression
    pub use_dictionary: bool,
    /// Dictionary size in bytes (default 64KB)
    pub dict_size: usize,
    /// Whether to build a bloom filter
    pub use_bloom_filter: bool,
    /// Bloom filter bits per key (default 10 = ~1% false positive rate)
    pub bloom_bits_per_key: usize,
    /// Bloom filter size policy; see [`BloomSizing`].
    pub bloom_sizing: BloomSizing,
}

/// How an [`SSTableWriter`] sizes its bloom filter.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BloomSizing {
    /// `keys × bits_per_key` bits: the frozen v5 sizing. The writer buffers a
    /// 16-byte hash pair per key until `finish` (O(keys) memory).
    #[default]
    Exact,
    /// `bits_per_key × next_power_of_two(keys)` bits, for writers that rewrite
    /// existing dictionaries (merge, compaction, text reorder), so every such
    /// pipeline writes the same bytes. With a `bound` on inserted keys the
    /// filter is built during `insert` and folded at `finish` (no per-key
    /// buffer); without one, hashes are buffered. Exceeding the bound keeps
    /// lookups exact but leaves an unfolded filter, and is logged.
    PowerOfTwo { bound: Option<usize> },
}

impl Default for SSTableWriterConfig {
    fn default() -> Self {
        Self::from_optimization(crate::structures::IndexOptimization::default())
    }
}

impl SSTableWriterConfig {
    /// Create config from IndexOptimization mode
    pub fn from_optimization(optimization: crate::structures::IndexOptimization) -> Self {
        use crate::structures::IndexOptimization;
        match optimization {
            IndexOptimization::Adaptive => Self {
                block_size: SSTableBlockSize::default(),
                compression_level: CompressionLevel::BETTER, // Level 9
                use_dictionary: false,
                dict_size: DEFAULT_DICT_SIZE,
                use_bloom_filter: true, // Bloom is cheap (~1.25 B/key) and avoids needless block reads
                bloom_bits_per_key: BLOOM_BITS_PER_KEY,
                bloom_sizing: BloomSizing::Exact,
            },
            IndexOptimization::SizeOptimized => Self {
                block_size: SSTableBlockSize::default(),
                compression_level: CompressionLevel::MAX, // Level 22
                use_dictionary: true,
                dict_size: DEFAULT_DICT_SIZE,
                use_bloom_filter: true,
                bloom_bits_per_key: BLOOM_BITS_PER_KEY,
                bloom_sizing: BloomSizing::Exact,
            },
            IndexOptimization::PerformanceOptimized => Self {
                block_size: SSTableBlockSize::default(),
                compression_level: CompressionLevel::FAST, // Level 1
                use_dictionary: false,
                dict_size: DEFAULT_DICT_SIZE,
                use_bloom_filter: true, // Bloom helps skip blocks fast
                bloom_bits_per_key: BLOOM_BITS_PER_KEY,
                bloom_sizing: BloomSizing::Exact,
            },
        }
    }

    /// Fast configuration - prioritize write speed over compression
    pub fn fast() -> Self {
        Self::from_optimization(crate::structures::IndexOptimization::PerformanceOptimized)
    }

    /// Maximum compression configuration - prioritize size over speed
    pub fn max_compression() -> Self {
        Self::from_optimization(crate::structures::IndexOptimization::SizeOptimized)
    }
}

/// SSTable writer with optimizations:
/// - Dictionary compression for blocks (if dictionary provided)
/// - Configurable compression level
/// - Block index prefix compression
/// - Bloom filter for fast negative lookups
pub struct SSTableWriter<W: Write, V: SSTableValue> {
    writer: W,
    block_buffer: Vec<u8>,
    prev_key: Vec<u8>,
    index: Vec<BlockIndexEntry>,
    current_offset: u64,
    num_entries: u64,
    block_first_key: Option<Vec<u8>>,
    config: SSTableWriterConfig,
    /// Pre-trained dictionary for compression (optional)
    dictionary: Option<CompressionDict>,
    bloom: BloomBuild,
    /// Byte offsets (within the uncompressed block) of the current block's
    /// restart entries.
    block_restarts: Vec<u32>,
    /// Entries written into the current block so far.
    block_entry_count: usize,
    /// An insert failure may leave a partial entry or output write. Never finish it.
    failed: bool,
    _phantom: std::marker::PhantomData<V>,
}

/// How the writer builds its bloom filter.
enum BloomBuild {
    Disabled,
    /// `BloomSizing::PowerOfTwo` with a bound: filled on insert, folded at finish.
    Presized(BloomFilter),
    /// Compact hash pairs, sized at `finish` by the configured policy.
    Buffered(Vec<(u64, u64)>),
}

impl BloomBuild {
    fn new(config: &SSTableWriterConfig) -> Self {
        match (config.use_bloom_filter, config.bloom_sizing) {
            (false, _) => Self::Disabled,
            (true, BloomSizing::PowerOfTwo { bound: Some(keys) }) => {
                Self::Presized(BloomFilter::for_sstable(keys, config.bloom_bits_per_key))
            }
            (true, _) => Self::Buffered(Vec::new()),
        }
    }

    fn insert(&mut self, key: &[u8]) {
        let (h1, h2) = bloom_hash_pair(key);
        match self {
            Self::Disabled => {}
            Self::Presized(bloom) => bloom.insert_hashed(h1, h2),
            Self::Buffered(hashes) => hashes.push((h1, h2)),
        }
    }

    /// The filter for `entries` inserted keys; none for an empty table.
    fn finish(self, entries: u64, config: &SSTableWriterConfig) -> Option<BloomFilter> {
        if entries == 0 {
            return None;
        }
        let bits_per_key = config.bloom_bits_per_key;
        match self {
            Self::Disabled => None,
            Self::Presized(bloom) => {
                let BloomSizing::PowerOfTwo { bound } = config.bloom_sizing else {
                    unreachable!("only a bounded power-of-two policy presizes")
                };
                let bound = bound.unwrap_or(0) as u64;
                if entries > bound {
                    log::warn!(
                        "SSTable bloom filter sized for {bound} keys received {entries}; \
                         lookups stay exact but false positives rise"
                    );
                    return Some(bloom);
                }
                Some(bloom.fold_for_sstable(entries as usize, bits_per_key))
            }
            Self::Buffered(hashes) => {
                let mut bloom = match config.bloom_sizing {
                    BloomSizing::Exact => BloomFilter::new(hashes.len(), bits_per_key),
                    BloomSizing::PowerOfTwo { .. } => {
                        BloomFilter::for_sstable(hashes.len(), bits_per_key)
                    }
                };
                for (h1, h2) in hashes {
                    bloom.insert_hashed(h1, h2);
                }
                Some(bloom)
            }
        }
    }
}

/// The canonical value serializer writes through this view so an oversized or
/// streaming value cannot grow scratch beyond the reader's block limit.
struct BlockEntryWriter<'a> {
    buffer: &'a mut Vec<u8>,
    limit: usize,
}

impl Write for BlockEntryWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let needed = self
            .buffer
            .len()
            .checked_add(bytes.len())
            .filter(|&n| n <= self.limit)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "SSTable entry exceeds the reader block safety limit",
                )
            })?;
        if needed > self.buffer.capacity() {
            // Preserve amortized growth without Vec's doubling beyond the cap.
            let capacity = needed
                .max(self.buffer.capacity().saturating_mul(2))
                .min(self.limit);
            self.buffer
                .try_reserve_exact(capacity - self.buffer.len())
                .map_err(io::Error::other)?;
        }
        self.buffer.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl<W: Write, V: SSTableValue> SSTableWriter<W, V> {
    /// Create a new SSTable writer with default configuration
    pub fn new(writer: W) -> Self {
        Self::with_config(writer, SSTableWriterConfig::default())
    }

    /// Create a new SSTable writer with custom configuration
    pub fn with_config(writer: W, config: SSTableWriterConfig) -> Self {
        Self {
            writer,
            block_buffer: Vec::with_capacity(config.block_size.bytes()),
            prev_key: Vec::new(),
            index: Vec::new(),
            current_offset: 0,
            num_entries: 0,
            block_first_key: None,
            bloom: BloomBuild::new(&config),
            config,
            dictionary: None,
            block_restarts: Vec::new(),
            block_entry_count: 0,
            failed: false,
            _phantom: std::marker::PhantomData,
        }
    }

    /// Create a new SSTable writer with a pre-trained dictionary
    pub fn with_dictionary(
        writer: W,
        config: SSTableWriterConfig,
        dictionary: CompressionDict,
    ) -> Self {
        Self {
            dictionary: Some(dictionary),
            ..Self::with_config(writer, config)
        }
    }

    pub fn insert(&mut self, key: &[u8], value: &V) -> io::Result<()> {
        if self.failed {
            return Err(io::Error::other(
                "SSTable writer failed during an earlier insert",
            ));
        }
        // Leave the writer poisoned on error or unwinding from a value serializer.
        self.failed = true;
        self.insert_entry(key, value)?;
        self.failed = false;
        Ok(())
    }

    fn insert_entry(&mut self, key: &[u8], value: &V) -> io::Result<()> {
        if key.len() > MAX_SSTABLE_BLOCK_BYTES || self.block_buffer.len() > MAX_SSTABLE_BLOCK_BYTES
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "SSTable entry exceeds the reader block safety limit",
            ));
        }
        if self.block_first_key.is_none() {
            self.block_first_key = Some(key.to_vec());
        }

        self.bloom.insert(key);

        // Every RESTART_INTERVAL-th entry is a restart: written with a full
        // key so a lookup can start decoding there.
        let restart = self.block_entry_count.is_multiple_of(RESTART_INTERVAL);
        let prefix_len = if restart {
            self.block_restarts.push(self.block_buffer.len() as u32);
            0
        } else {
            common_prefix_len(&self.prev_key, key)
        };
        let suffix = &key[prefix_len..];

        let trailer_bytes = self.block_restarts.len() * 4 + 4;
        let mut entry = BlockEntryWriter {
            buffer: &mut self.block_buffer,
            limit: MAX_SSTABLE_BLOCK_BYTES - trailer_bytes,
        };
        write_vint(&mut entry, prefix_len as u64)?;
        write_vint(&mut entry, suffix.len() as u64)?;
        entry.write_all(suffix)?;
        value.serialize(&mut entry)?;

        self.prev_key.clear();
        self.prev_key.extend_from_slice(key);
        self.num_entries += 1;
        self.block_entry_count += 1;

        if self.block_buffer.len() >= self.config.block_size.bytes() {
            self.flush_block()?;
        }

        Ok(())
    }

    /// Flush and compress the current block
    fn flush_block(&mut self) -> io::Result<()> {
        if self.block_buffer.is_empty() {
            return Ok(());
        }

        let trailer_bytes = self
            .block_restarts
            .len()
            .checked_mul(4)
            .and_then(|bytes| bytes.checked_add(4));
        if trailer_bytes
            .and_then(|bytes| self.block_buffer.len().checked_add(bytes))
            .is_none_or(|bytes| bytes > MAX_SSTABLE_BLOCK_BYTES)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "SSTable block including restart trailer exceeds the reader safety limit",
            ));
        }
        // v5 trailer: restart offsets then their count.
        for offset in &self.block_restarts {
            self.block_buffer.extend_from_slice(&offset.to_le_bytes());
        }
        self.block_buffer
            .extend_from_slice(&(self.block_restarts.len() as u32).to_le_bytes());
        self.block_restarts.clear();
        self.block_entry_count = 0;

        // Compress block with dictionary if available
        let compressed = if let Some(ref dict) = self.dictionary {
            crate::compression::compress_with_dict(
                &self.block_buffer,
                self.config.compression_level,
                dict,
            )?
        } else {
            crate::compression::compress(&self.block_buffer, self.config.compression_level)?
        };

        if let Some(first_key) = self.block_first_key.take() {
            self.index.push(BlockIndexEntry {
                first_key,
                offset: self.current_offset,
                length: compressed.len() as u32,
            });
        }

        self.writer.write_all(&compressed)?;
        self.current_offset += compressed.len() as u64;
        self.block_buffer.clear();
        self.prev_key.clear();

        Ok(())
    }

    pub fn finish(self) -> io::Result<W> {
        self.finish_with_routing(false)
    }

    /// Opt into a two-level directory for large range-served tables.
    /// Small tables keep STB5. STB6 does not need a full-table Bloom filter.
    pub fn finish_paged(self) -> io::Result<W> {
        self.finish_with_routing(true)
    }

    fn finish_with_routing(mut self, paged: bool) -> io::Result<W> {
        if self.failed {
            return Err(io::Error::other("cannot finish a failed SSTable writer"));
        }
        // Flush any remaining data
        self.flush_block()?;

        let bloom = std::mem::replace(&mut self.bloom, BloomBuild::Disabled);
        let paged = paged && self.index.len() > routing::WIDTH;

        let data_end_offset = self.current_offset;

        // Build memory-efficient block index
        // Convert to (key, BlockAddr) pairs for the new index format
        let entries: Vec<(Vec<u8>, BlockAddr)> = self
            .index
            .into_iter()
            .map(|e| {
                (
                    e.first_key,
                    BlockAddr {
                        offset: e.offset,
                        length: e.length,
                    },
                )
            })
            .collect();

        let (directory_offset, magic) = if paged {
            let (root, end) = routing::write(&mut self.writer, &entries, data_end_offset)?;
            self.current_offset = end;
            (root, routing::MAGIC)
        } else {
            let bloom_filter = bloom.finish(self.num_entries, &self.config);
            // Build FST-based index if native feature is enabled, otherwise use mmap index
            #[cfg(feature = "native")]
            let index_bytes = FstBlockIndex::build(&entries)?;
            #[cfg(not(feature = "native"))]
            let index_bytes = MmapBlockIndex::build(&entries)?;

            // Write index bytes with length prefix
            self.writer
                .write_u32::<LittleEndian>(index_bytes.len() as u32)?;
            self.writer.write_all(&index_bytes)?;
            self.current_offset += 4 + index_bytes.len() as u64;

            // Write bloom filter if present
            let bloom_offset = if let Some(ref bloom) = bloom_filter {
                let offset = self.current_offset;
                bloom.write_to(&mut self.writer)?;
                self.current_offset += bloom.serialized_len() as u64;
                offset
            } else {
                0
            };

            (bloom_offset, SSTABLE_MAGIC)
        };

        // Write dictionary if present
        let dict_offset = if let Some(ref dict) = self.dictionary {
            let dict_bytes = dict.as_bytes();
            let offset = self.current_offset;
            self.writer
                .write_u32::<LittleEndian>(dict_bytes.len() as u32)?;
            self.writer.write_all(dict_bytes)?;
            self.current_offset += 4 + dict_bytes.len() as u64;
            offset
        } else {
            0
        };

        // Write extended footer
        self.writer.write_u64::<LittleEndian>(data_end_offset)?;
        self.writer.write_u64::<LittleEndian>(self.num_entries)?;
        self.writer.write_u64::<LittleEndian>(directory_offset)?; // STB5 Bloom start or STB6 root
        self.writer.write_u64::<LittleEndian>(dict_offset)?; // 0 if no dict
        self.writer
            .write_u8(self.config.compression_level.0 as u8)?;
        self.writer.write_u32::<LittleEndian>(magic)?;

        Ok(self.writer)
    }
}

/// Block index entry
#[derive(Debug, Clone)]
struct BlockIndexEntry {
    first_key: Vec<u8>,
    offset: u64,
    length: u32,
}

/// Async SSTable reader - loads blocks on demand via FileHandle
///
/// Memory-efficient design:
/// - Block index uses FST (native) or mmap'd raw bytes - no heap allocation for keys
/// - Block addresses stored in bitpacked format
/// - Bloom filter and dictionary optional
pub struct AsyncSSTableReader<V: SSTableValue> {
    /// FileHandle for the data portion (blocks only) - fetches ranges on demand
    data_slice: FileHandle,
    /// Ordinary block index or a paged directory for range reads.
    block_index: Routing,
    num_entries: u64,
    /// Retained decompressed blocks: private, or the process-wide cache.
    cache: ReaderBlockCache,
    /// Bloom filter for fast negative lookups (optional)
    bloom_filter: Option<BloomFilter>,
    /// Compression dictionary (optional)
    dictionary: Option<CompressionDict>,
    _phantom: std::marker::PhantomData<V>,
}

/// A decompressed data block split into its entry stream and restart table.
struct BlockParts<'b> {
    entries: &'b [u8],
    /// Little-endian `u32` offsets into `entries`, ascending; empty for v4.
    restart_table: &'b [u8],
}

impl<'b> BlockParts<'b> {
    fn split(block: &'b [u8]) -> io::Result<Self> {
        if block.len() < 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "SSTable block shorter than its restart trailer",
            ));
        }
        let count_at = block.len() - 4;
        let count = u32::from_le_bytes(block[count_at..].try_into().unwrap()) as usize;
        let table_len = count.checked_mul(4).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "SSTable restart table overflow")
        })?;
        let table_at = count_at.checked_sub(table_len).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "SSTable restart table exceeds its block",
            )
        })?;
        Ok(Self {
            entries: &block[..table_at],
            restart_table: &block[table_at..count_at],
        })
    }

    #[inline]
    fn num_restarts(&self) -> usize {
        self.restart_table.len() / 4
    }

    #[inline]
    fn restart_offset(&self, i: usize) -> io::Result<usize> {
        let at = i * 4;
        let offset =
            u32::from_le_bytes(self.restart_table[at..at + 4].try_into().unwrap()) as usize;
        if offset >= self.entries.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "SSTable restart offset outside the block",
            ));
        }
        Ok(offset)
    }

    /// The full key stored at restart `i` (restart entries carry no prefix).
    fn restart_key(&self, i: usize) -> io::Result<&'b [u8]> {
        let offset = self.restart_offset(i)?;
        let mut reader = &self.entries[offset..];
        let prefix_len = read_vint(&mut reader)?;
        if prefix_len != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "SSTable restart entry has a non-zero key prefix",
            ));
        }
        let suffix_len = read_vint(&mut reader)? as usize;
        if suffix_len > reader.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "SSTable restart key truncated",
            ));
        }
        Ok(&reader[..suffix_len])
    }
}

/// Where one reader retains decompressed blocks.
enum ReaderBlockCache {
    /// Private per-table cache: merges, maintenance, standalone and WASM readers.
    Local(RwLock<BlockCache>),
    /// Process-wide cache shared by search-time term dictionaries; only
    /// native searchers construct it.
    #[cfg_attr(not(feature = "native"), allow(dead_code))]
    Shared {
        cache: Arc<SharedBlockCache<DecodedBlock>>,
        namespace: BlockCacheNamespace,
        /// Oversized or disabled insertions dropped without retention.
        bypasses: std::sync::atomic::AtomicU64,
        /// Scans of cached blocks too large for u16 entry offsets.
        unindexed: std::sync::atomic::AtomicU64,
    },
}

impl ReaderBlockCache {
    #[cfg_attr(not(feature = "native"), allow(dead_code))]
    fn shared(cache: Arc<SharedBlockCache<DecodedBlock>>, namespace: BlockCacheNamespace) -> Self {
        cache.register(namespace);
        Self::Shared {
            cache,
            namespace,
            bypasses: std::sync::atomic::AtomicU64::new(0),
            unindexed: std::sync::atomic::AtomicU64::new(0),
        }
    }

    fn get(&self, offset: u64) -> Option<Arc<DecodedBlock>> {
        match self {
            // Read-lock peek: no LRU promotion, zero writer contention.
            Self::Local(cache) => cache.read().peek(offset),
            Self::Shared {
                cache, namespace, ..
            } => cache.get(BlockCacheKey {
                namespace: *namespace,
                block: offset,
            }),
        }
    }

    /// Retain `block` if the policy admits it; returns the canonical block.
    fn retain(&self, offset: u64, block: Arc<DecodedBlock>) -> Arc<DecodedBlock> {
        match self {
            Self::Local(cache) => {
                cache.write().insert(offset, Arc::clone(&block));
                block
            }
            Self::Shared {
                cache,
                namespace,
                bypasses,
                ..
            } => {
                if !cache.admits(block.len()) {
                    bypasses.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                let key = BlockCacheKey {
                    namespace: *namespace,
                    block: offset,
                };
                cache.insert(key, block)
            }
        }
    }

    /// Suffix filters are charged by the shared cache only; per-segment
    /// caches keep their byte accounting and never build them.
    fn builds_suffix_filters(&self) -> bool {
        matches!(self, Self::Shared { .. })
    }

    /// Whether a scan of `hit`, a block already cached when the scan reached
    /// it, should record entry offsets. Blocks are indexed on their second
    /// scan, so a cache too small for the scanned range never pays for it.
    fn indexes_scan_of(&self, hit: &DecodedBlock) -> bool {
        let Self::Shared { unindexed, .. } = self else {
            return false;
        };
        if hit.entry_starts().is_some() {
            return false;
        }
        if hit.len() > usize::from(u16::MAX) {
            if unindexed.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                log::warn!(
                    "term dictionary block of {} bytes exceeds 64 KiB; prefix scans \
                     of such blocks skip values entry by entry (see \
                     docs/dictionary-entry-offsets.md)",
                    hit.len()
                );
            }
            return false;
        }
        true
    }

    /// Swap in a copy of `block` carrying the offsets a complete scan
    /// recorded; the shared cache re-charges its bytes.
    fn index_scanned(&self, offset: u64, block: &DecodedBlock, starts: &[u16]) {
        if let Self::Shared {
            cache, namespace, ..
        } = self
        {
            let key = BlockCacheKey {
                namespace: *namespace,
                block: offset,
            };
            cache.replace(key, Arc::new(block.with_entry_starts(starts)));
        }
    }

    fn scan_index_bypasses(&self) -> u64 {
        match self {
            Self::Local(_) => 0,
            Self::Shared { unindexed, .. } => unindexed.load(std::sync::atomic::Ordering::Relaxed),
        }
    }

    fn cached_blocks(&self) -> usize {
        match self {
            Self::Local(cache) => cache.read().blocks.len(),
            Self::Shared {
                cache, namespace, ..
            } => cache.namespace_blocks(*namespace),
        }
    }

    fn cached_bytes(&self) -> usize {
        match self {
            Self::Local(cache) => cache.read().retained_bytes,
            Self::Shared {
                cache, namespace, ..
            } => cache.namespace_bytes(*namespace),
        }
    }

    fn insert_bypasses(&self) -> u64 {
        match self {
            Self::Local(cache) => cache.read().insert_bypasses,
            Self::Shared { bypasses, .. } => bypasses.load(std::sync::atomic::Ordering::Relaxed),
        }
    }
}

impl Drop for ReaderBlockCache {
    fn drop(&mut self) {
        if let Self::Shared {
            cache, namespace, ..
        } = self
        {
            cache.unregister(*namespace);
        }
    }
}

/// Bounded block cache with a contention-free read path.
///
/// Normal reads use [`BlockCache::peek`] under a shared lock and deliberately
/// do not promote hits, so normal eviction order is insertion order.
/// Duplicate insertions still promote entries during race resolution.
struct BlockCache {
    blocks: FxHashMap<u64, Arc<DecodedBlock>>,
    lru_order: std::collections::VecDeque<u64>,
    max_blocks: usize,
    max_bytes: Option<usize>,
    retained_bytes: usize,
    /// Insertions dropped without retention (disabled cache or oversized
    /// block); surfaced through [`SSTableStats::cache_insert_bypasses`].
    insert_bypasses: u64,
}

/// Hard upper bound on retained blocks per table, matching the CLI cap.
///
/// The order deque is pre-sized from the configured block cap, so an
/// unbounded value would otherwise reserve gigabytes or abort with a capacity
/// overflow. Requests above this are clamped with a warning.
pub const MAX_CACHE_BLOCKS: usize = 65_536;

impl BlockCache {
    fn new(max_blocks: usize, max_bytes: Option<usize>) -> Self {
        let max_blocks = if max_bytes == Some(0) { 0 } else { max_blocks };
        if max_blocks > MAX_CACHE_BLOCKS {
            log::warn!(
                "SSTable block cache cap {max_blocks} exceeds the {MAX_CACHE_BLOCKS} block \
                 maximum; clamping"
            );
        }
        let max_blocks = max_blocks.min(MAX_CACHE_BLOCKS);
        Self {
            blocks: FxHashMap::default(),
            lru_order: std::collections::VecDeque::with_capacity(
                max_blocks.min(max_bytes.unwrap_or(usize::MAX)),
            ),
            max_blocks,
            max_bytes,
            retained_bytes: 0,
            insert_bypasses: 0,
        }
    }

    /// Read-only cache probe — no LRU promotion, safe behind a read lock.
    fn peek(&self, offset: u64) -> Option<Arc<DecodedBlock>> {
        self.blocks.get(&offset).map(Arc::clone)
    }

    fn insert(&mut self, offset: u64, block: Arc<DecodedBlock>) {
        if self.max_blocks == 0 {
            self.insert_bypasses += 1;
            return;
        }
        if self.blocks.contains_key(&offset) {
            self.promote(offset);
            return;
        }
        if self.max_bytes.is_some_and(|budget| block.len() > budget) {
            self.insert_bypasses += 1;
            return;
        }
        while self.blocks.len() >= self.max_blocks
            || self
                .max_bytes
                .is_some_and(|budget| self.retained_bytes > budget - block.len())
        {
            let evict_offset = self
                .lru_order
                .pop_front()
                .expect("cache order missing block");
            let removed = self
                .blocks
                .remove(&evict_offset)
                .expect("cache block missing from order");
            self.retained_bytes -= removed.len();
        }
        self.retained_bytes += block.len();
        self.blocks.insert(offset, block);
        self.lru_order.push_back(offset);
    }

    /// Move entry to MRU position (back of deque)
    fn promote(&mut self, offset: u64) {
        if let Some(pos) = self.lru_order.iter().position(|&k| k == offset) {
            self.lru_order.remove(pos);
            self.lru_order.push_back(offset);
        }
    }
}

impl<V: SSTableValue> AsyncSSTableReader<V> {
    /// Upper bound on compressed bytes read by one
    /// [`Self::prefetch_leading_blocks`] call. Blocks past this leading range
    /// are not warmed and load on demand.
    pub const PREFETCH_LEADING_MAX_BYTES: u64 = 4 * 1024 * 1024;

    /// Number of tables whose leading-block prefetch a merge issues
    /// concurrently (bounded I/O fan-out; each read is itself capped by
    /// [`Self::PREFETCH_LEADING_MAX_BYTES`]).
    pub const PREFETCH_LEADING_FANOUT: usize = 4;

    /// Open an SSTable from a FileHandle
    /// Only loads the footer and index into memory, data blocks fetched on-demand
    ///
    /// Uses FST-based (native) or mmap'd block index (no heap allocation for keys)
    pub async fn open(file_handle: FileHandle, cache_blocks: usize) -> io::Result<Self> {
        Self::open_with_cache_budget(file_handle, cache_blocks, None).await
    }

    /// Open with both a block-count cap and an optional cap on retained
    /// decompressed block bytes. Oversized blocks are read without retention.
    /// In-flight readers and hash/deque metadata are outside this byte cap.
    pub async fn open_with_cache_budget(
        file_handle: FileHandle,
        cache_blocks: usize,
        cache_budget_bytes: Option<usize>,
    ) -> io::Result<Self> {
        Self::open_with_metadata_policy(file_handle, cache_blocks, cache_budget_bytes, false).await
    }

    pub(crate) async fn open_with_metadata_policy(
        file_handle: FileHandle,
        cache_blocks: usize,
        cache_budget_bytes: Option<usize>,
        compact: bool,
    ) -> io::Result<Self> {
        let cache = ReaderBlockCache::Local(RwLock::new(BlockCache::new(
            cache_blocks,
            cache_budget_bytes,
        )));
        Self::open_with_block_cache(file_handle, cache, compact).await
    }

    /// Open against a process-wide decoded-block cache. Readers of the same
    /// `namespace` share entries; the last one to drop releases them.
    #[cfg_attr(not(feature = "native"), allow(dead_code))]
    pub(crate) async fn open_with_shared_cache(
        file_handle: FileHandle,
        cache: Arc<SharedBlockCache<DecodedBlock>>,
        namespace: BlockCacheNamespace,
    ) -> io::Result<Self> {
        let cache = ReaderBlockCache::shared(cache, namespace);
        Self::open_with_block_cache(file_handle, cache, false).await
    }

    async fn open_with_block_cache(
        file_handle: FileHandle,
        cache: ReaderBlockCache,
        compact: bool,
    ) -> io::Result<Self> {
        let file_len = file_handle.len();
        if file_len < 37 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "SSTable too small",
            ));
        }

        // Read footer (37 bytes)
        // Format: data_end(8) + num_entries(8) + bloom_or_root_offset(8) + dict_offset(8) + compression_level(1) + magic(4)
        let footer_bytes = file_handle
            .read_bytes_range(file_len - 37..file_len)
            .await?;

        let mut reader = footer_bytes.as_slice();
        let data_end_offset = reader.read_u64::<LittleEndian>()?;
        let num_entries = reader.read_u64::<LittleEndian>()?;
        let routing_offset = reader.read_u64::<LittleEndian>()?;
        let dict_offset = reader.read_u64::<LittleEndian>()?;
        // The footer records the writer's compression level; readers only
        // need to skip the byte, zstd frames carry their own parameters.
        let _compression_level = reader.read_u8()?;
        let magic = reader.read_u32::<LittleEndian>()?;

        if magic != SSTABLE_MAGIC && magic != routing::MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Invalid SSTable magic: 0x{magic:08X} (required STB5 or STB6); the term dictionary \
                     was written by an incompatible Summa"
                ),
            ));
        }

        let footer_start = file_len - 37;
        if data_end_offset > footer_start {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "SSTable data section extends past its footer",
            ));
        }
        if routing_offset != 0
            && (routing_offset < data_end_offset || routing_offset >= footer_start)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "SSTable routing offset is out of bounds",
            ));
        }
        if dict_offset != 0
            && (dict_offset < data_end_offset
                || dict_offset >= footer_start
                || (routing_offset != 0 && dict_offset <= routing_offset))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "SSTable dictionary offset is out of bounds",
            ));
        }

        let end = if dict_offset != 0 {
            dict_offset
        } else {
            footer_start
        };
        let (block_index, bloom_filter) = if magic == routing::MAGIC {
            (
                Routing::open(
                    &file_handle,
                    data_end_offset,
                    routing_offset,
                    end,
                    num_entries,
                )
                .await?,
                None,
            )
        } else {
            Self::open_flat(&file_handle, data_end_offset, routing_offset, end, compact).await?
        };

        // Load dictionary if present
        let dictionary = if dict_offset > 0 {
            let dict_start = dict_offset;
            // Read dictionary size first
            let dict_header_end = dict_start.checked_add(4).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "dictionary range overflow")
            })?;
            if dict_header_end > footer_start {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "dictionary header is truncated",
                ));
            }
            let dict_len_bytes = file_handle
                .read_bytes_range(dict_start..dict_header_end)
                .await?;
            let dict_len = u32::from_le_bytes([
                dict_len_bytes[0],
                dict_len_bytes[1],
                dict_len_bytes[2],
                dict_len_bytes[3],
            ]) as u64;
            if dict_len > MAX_SSTABLE_DICTIONARY_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "SSTable dictionary exceeds safety limit",
                ));
            }
            let dict_end = dict_header_end.checked_add(dict_len).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "dictionary range overflow")
            })?;
            if dict_end != footer_start {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "SSTable dictionary length is inconsistent",
                ));
            }
            let dict_data = file_handle
                .read_bytes_range(dict_header_end..dict_end)
                .await?;
            Some(CompressionDict::from_owned_bytes(dict_data))
        } else {
            None
        };

        // Create a lazy slice for just the data portion
        let data_slice = file_handle.slice(0..data_end_offset);

        Ok(Self {
            data_slice,
            block_index,
            num_entries,
            cache,
            bloom_filter,
            dictionary,
            _phantom: std::marker::PhantomData,
        })
    }

    async fn open_flat(
        file_handle: &FileHandle,
        data_end_offset: u64,
        bloom_offset: u64,
        bloom_end: u64,
        compact: bool,
    ) -> io::Result<(Routing, Option<BloomFilter>)> {
        // Read index section
        let index_start = data_end_offset;
        let index_end = if bloom_offset != 0 {
            bloom_offset
        } else {
            bloom_end
        };
        // Fetch the adjacent filter header with the block directory. On a
        // remote browser handle a large optional negative-lookup accelerator
        // costs more than many exact block reads. Keep small filters inline.
        const INLINE_BLOOM: u64 = 16 * 1024;
        let bloom_len = bloom_end - index_end;
        let remote = compact && !file_handle.is_sync();
        let prefix = if bloom_offset == 0 {
            0
        } else if remote && bloom_len <= INLINE_BLOOM {
            bloom_len
        } else {
            let header = BloomFilter::SERIALIZED_HEADER_SIZE as u64;
            if bloom_len < header {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "bloom filter header is truncated",
                ));
            }
            header
        };
        let directory = file_handle
            .read_bytes_range(index_start..index_end + prefix)
            .await?;
        let split = directory
            .len()
            .checked_sub(prefix as usize)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::UnexpectedEof, "truncated block directory")
            })?;
        let index_bytes = directory.slice(0..split);

        // Parse block index (length-prefixed FST or mmap index)
        let mut idx_reader = index_bytes.as_slice();
        let index_len = idx_reader.read_u32::<LittleEndian>()? as usize;

        if index_len != idx_reader.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Index data truncated",
            ));
        }

        let index_data = index_bytes.slice(4..4 + index_len);

        // Try FST first (when fst-index feature available), fall back to mmap
        #[cfg(feature = "fst-index")]
        let block_index = match FstBlockIndex::load(index_data.clone()) {
            Ok(fst_idx) => BlockIndex::Fst(fst_idx),
            Err(_) => BlockIndex::Mmap(MmapBlockIndex::load(index_data)?),
        };
        #[cfg(not(feature = "fst-index"))]
        let block_index = BlockIndex::Mmap(MmapBlockIndex::load(index_data)?);

        let mut expected_offset = 0u64;
        for addr in block_index.all_addrs() {
            let end = addr.offset.checked_add(addr.length as u64).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "SSTable block range overflow")
            })?;
            if addr.length == 0 || addr.offset != expected_offset || end > data_end_offset {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "SSTable block addresses are inconsistent",
                ));
            }
            expected_offset = end;
        }
        if expected_offset != data_end_offset {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "SSTable block addresses do not cover the data section",
            ));
        }

        let bloom_filter = if bloom_offset == 0 {
            None
        } else if prefix == bloom_len {
            Some(BloomFilter::from_owned_bytes(
                directory.slice(split..directory.len()),
            )?)
        } else {
            validate_bloom_header(&directory.as_slice()[split..], bloom_len)?;
            if remote {
                // None always goes through the exact block index, including
                // for multi-key lookup. A read failure still fails the query.
                None
            } else {
                let data = file_handle
                    .read_bytes_range(bloom_offset..bloom_end)
                    .await?;
                Some(BloomFilter::from_owned_bytes(data)?)
            }
        };

        Ok((Routing::Flat(block_index), bloom_filter))
    }

    /// Number of entries
    pub fn num_entries(&self) -> u64 {
        self.num_entries
    }

    /// Get stats about this SSTable for debugging
    pub fn stats(&self) -> SSTableStats {
        SSTableStats {
            num_blocks: self.block_index.len(),
            num_sparse_entries: 0, // No longer using sparse index separately
            num_entries: self.num_entries,
            has_bloom_filter: self.bloom_filter.is_some(),
            has_dictionary: self.dictionary.is_some(),
            bloom_filter_size: self
                .bloom_filter
                .as_ref()
                .map(|b| b.size_bytes())
                .unwrap_or(0),
            dictionary_size: self.dictionary.as_ref().map(|d| d.len()).unwrap_or(0),
            cache_insert_bypasses: self.cache.insert_bypasses(),
            scan_index_bypasses: self.cache.scan_index_bypasses(),
        }
    }

    /// Number of blocks currently in the cache
    pub fn cached_blocks(&self) -> usize {
        self.cache.cached_blocks()
    }

    /// Heap bytes retained by decompressed cached blocks.
    ///
    /// This deliberately reports the actual block lengths instead of assuming
    /// the configured writer block size: compression dictionaries and boundary
    /// blocks make the retained size variable.
    pub fn cached_bytes(&self) -> usize {
        self.cache.cached_bytes()
    }

    pub(crate) fn has_paged_routing(&self) -> bool {
        matches!(self.block_index, Routing::Paged(_))
    }

    /// Look up a key (async - may need to load block)
    ///
    /// Uses bloom filter for fast negative lookups, then memory-efficient
    /// block index to locate the block, reducing I/O to typically 1 block read.
    pub async fn get(&self, key: &[u8]) -> io::Result<Option<V>> {
        log::debug!(
            "SSTable::get called, key_len={}, total_blocks={}",
            key.len(),
            self.block_index.len()
        );

        // Check bloom filter first - fast negative lookup
        if let Some(ref bloom) = self.bloom_filter
            && !bloom.may_contain(key)
        {
            log::debug!("SSTable::get bloom filter negative");
            return Ok(None);
        }

        let Some((_, addr)) = self.block_index.lookup(key).await? else {
            return Ok(None);
        };
        let block_data = self.load_address(addr).await?;
        self.search_block(&block_data, key)
    }

    /// Look up multiple keys, loading each distinct block once regardless of
    /// cache retention. Results preserve input order and duplicate keys.
    /// Scratch is O(keys), plus one ordinary bounded decompressed block.
    pub async fn get_batch(&self, keys: &[&[u8]]) -> io::Result<Vec<Option<V>>> {
        let requests = self.batch_blocks(keys).await?;
        let mut results = vec![None; keys.len()];
        for group in requests.chunk_by(|a, b| a.0 == b.0) {
            let block = self.load_address(group[0].0).await?;
            for &(_, position) in group {
                results[position] = self.search_block(&block, keys[position])?;
            }
        }
        Ok(results)
    }

    async fn batch_blocks(&self, keys: &[&[u8]]) -> io::Result<Vec<(BlockAddr, usize)>> {
        let mut positions = Vec::new();
        // Process a directory page once even if inputs alternate between pages.
        if self.has_paged_routing() {
            positions.extend(0..keys.len());
            positions.sort_unstable_by_key(|&i| keys[i]);
        }
        let mut requests = Vec::with_capacity(keys.len());
        for i in 0..keys.len() {
            let position = positions.get(i).copied().unwrap_or(i);
            let key = keys[position];
            if self
                .bloom_filter
                .as_ref()
                .is_some_and(|bloom| !bloom.may_contain(key))
            {
                continue;
            }
            if let Some((_, addr)) = self.block_index.lookup(key).await? {
                requests.push((addr, position));
            }
        }
        if !self.has_paged_routing() {
            requests.sort_unstable_by_key(|(addr, _)| addr.offset);
        }
        Ok(requests)
    }

    // Inline handles complete every routing read on the first poll. Never
    // start a network operation or enter a runtime from a synchronous API.
    #[cfg(feature = "sync")]
    fn inline<T>(&self, read: impl std::future::Future<Output = io::Result<T>>) -> io::Result<T> {
        use futures::FutureExt;
        if !self.data_slice.is_sync() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "synchronous access requires an inline table",
            ));
        }
        read.now_or_never()
            .ok_or_else(|| io::Error::other("inline directory lookup suspended"))?
    }

    /// Synchronous batch lookup with the same per-block reuse as `get_batch`.
    #[cfg(feature = "sync")]
    pub fn get_batch_sync(&self, keys: &[&[u8]]) -> io::Result<Vec<Option<V>>> {
        let requests = self.inline(self.batch_blocks(keys))?;
        let mut results = vec![None; keys.len()];
        for group in requests.chunk_by(|a, b| a.0 == b.0) {
            let block = self.load_address_sync(group[0].0)?;
            for &(_, position) in group {
                results[position] = self.search_block(&block, keys[position])?;
            }
        }
        Ok(results)
    }

    /// Preload all data blocks into memory
    ///
    /// Retention respects configured cache caps; later lookups can still miss
    /// when the table does not fit. Each read uses the normal bounded decoder.
    pub async fn preload_all_blocks(&self) -> io::Result<()> {
        for block_idx in 0..self.block_index.len() {
            self.load_block(block_idx).await?;
        }
        Ok(())
    }

    /// Warm the leading blocks with one bounded bulk read.
    ///
    /// At most [`Self::PREFETCH_LEADING_MAX_BYTES`] compressed bytes are read.
    /// Configured block/byte caps are never expanded, existing entries are
    /// not evicted for prefetch, and disabled retention performs no payload
    /// I/O. Later iteration still loads every remaining block normally. One
    /// decompression is bounded by the existing 64 MiB reader limit,
    /// separately from the retained cache budget.
    pub async fn prefetch_leading_blocks(&self) -> io::Result<()> {
        let ReaderBlockCache::Local(local) = &self.cache else {
            // Merge-time warming must not flood the process-wide search cache.
            log::debug!("SSTable bulk prefetch skipped: reader uses the shared cache");
            return Ok(());
        };
        // A remote directory must not issue speculative metadata reads.
        let Routing::Flat(index) = &self.block_index else {
            return Ok(());
        };
        let num_blocks = self.block_index.len();
        let max_blocks = {
            let cache = local.read();
            if cache.blocks.len() >= cache.max_blocks
                || cache
                    .max_bytes
                    .is_some_and(|budget| cache.retained_bytes >= budget)
            {
                log::debug!("SSTable bulk prefetch skipped: cache retention capacity exhausted");
                return Ok(());
            }
            cache.max_blocks
        };
        let mut start = self.data_slice.len();
        let mut end = 0;
        let mut planned = 0;
        for i in 0..num_blocks.min(max_blocks) {
            let addr = index.get_addr(i).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "SSTable prefetch block missing")
            })?;
            let block_end = addr
                .offset
                .checked_add(addr.length as u64)
                .filter(|end| *end <= self.data_slice.len())
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "SSTable prefetch block out of bounds",
                    )
                })?;
            let next_start = start.min(addr.offset);
            let next_end = end.max(block_end);
            if next_end - next_start > Self::PREFETCH_LEADING_MAX_BYTES {
                break;
            }
            start = next_start;
            end = next_end;
            planned += 1;
        }
        if planned == 0 {
            log::debug!("SSTable bulk prefetch skipped: no block fits the bounded input range");
            return Ok(());
        }
        let all_data = self.data_slice.read_bytes_range(start..end).await?;
        let mut inserted = 0;
        for i in 0..planned {
            let addr = index.get_addr(i).unwrap();
            if local.read().blocks.contains_key(&addr.offset) {
                continue;
            }
            let begin = (addr.offset - start) as usize;
            let limit = begin + addr.length as usize;
            let compressed = all_data.get(begin..limit).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "SSTable prefetch range is truncated",
                )
            })?;
            let decompressed = self.decompress_block(compressed)?;
            let mut cache = local.write();
            if cache.blocks.contains_key(&addr.offset) {
                continue;
            }
            if cache.blocks.len() >= cache.max_blocks
                || cache.max_bytes.is_some_and(|budget| {
                    decompressed.len() > budget.saturating_sub(cache.retained_bytes)
                })
            {
                break;
            }
            cache.insert(addr.offset, Arc::new(DecodedBlock::new(decompressed)));
            inserted += 1;
        }
        log::debug!(
            "SSTable bulk prefetch planned {planned}/{num_blocks} blocks, retained {inserted} new blocks within cache caps"
        );
        Ok(())
    }

    /// Load a block (checks cache first, then loads from FileSlice)
    /// Uses dictionary decompression if dictionary is present
    async fn load_block(&self, block_idx: usize) -> io::Result<Arc<DecodedBlock>> {
        let addr = self.block_index.addr(block_idx).await?;
        self.load_address(addr).await
    }

    async fn load_address(&self, addr: BlockAddr) -> io::Result<Arc<DecodedBlock>> {
        if let Some(block) = self.cache.get(addr.offset) {
            return Ok(block);
        }
        let compressed = self.data_slice.read_bytes_range(addr.byte_range()).await?;
        self.decode_and_retain(addr, compressed.as_slice())
    }

    /// Synchronous block load — only works for Inline (mmap/RAM) file handles.
    #[cfg(feature = "sync")]
    fn load_address_sync(&self, addr: BlockAddr) -> io::Result<Arc<DecodedBlock>> {
        if let Some(block) = self.cache.get(addr.offset) {
            return Ok(block);
        }
        let compressed = self.data_slice.read_bytes_range_sync(addr.byte_range())?;
        self.decode_and_retain(addr, compressed.as_slice())
    }

    fn decode_and_retain(
        &self,
        addr: BlockAddr,
        compressed: &[u8],
    ) -> io::Result<Arc<DecodedBlock>> {
        let block = Arc::new(DecodedBlock::new(self.decompress_block(compressed)?));
        Ok(self.cache.retain(addr.offset, block))
    }

    /// Bounded decompression, with the table's dictionary when present.
    fn decompress_block(&self, compressed: &[u8]) -> io::Result<Vec<u8>> {
        match &self.dictionary {
            Some(dict) => crate::compression::decompress_with_dict_limited(
                compressed,
                dict,
                MAX_SSTABLE_BLOCK_BYTES,
            ),
            None => crate::compression::decompress_limited(compressed, MAX_SSTABLE_BLOCK_BYTES),
        }
    }

    /// Synchronous key lookup — only works for Inline (mmap/RAM) file handles.
    #[cfg(feature = "sync")]
    pub fn get_sync(&self, key: &[u8]) -> io::Result<Option<V>> {
        // Check bloom filter first — fast negative lookup
        if let Some(ref bloom) = self.bloom_filter
            && !bloom.may_contain(key)
        {
            return Ok(None);
        }

        let Some((_, addr)) = self.inline(self.block_index.lookup(key))? else {
            return Ok(None);
        };
        let block_data = self.load_address_sync(addr)?;
        self.search_block(&block_data, key)
    }

    /// Entry stream of a decompressed block (without the v5 restart trailer).
    fn block_entries<'b>(&self, block_data: &'b [u8]) -> io::Result<&'b [u8]> {
        Ok(BlockParts::split(block_data)?.entries)
    }

    fn search_block(&self, block_data: &[u8], target_key: &[u8]) -> io::Result<Option<V>> {
        let parts = BlockParts::split(block_data)?;

        // v5: binary-search the restart keys for the last restart whose key
        // is <= target, then decode at most RESTART_INTERVAL entries from it.
        let start = if parts.num_restarts() > 0 {
            let (mut lo, mut hi) = (0usize, parts.num_restarts());
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if parts.restart_key(mid)? <= target_key {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if lo == 0 {
                // Target sorts before the first key of the block.
                return Ok(None);
            }
            parts.restart_offset(lo - 1)?
        } else {
            0
        };

        let mut reader = &parts.entries[start..];
        let mut current_key = Vec::new();

        while !reader.is_empty() {
            let value = decode_block_entry(&mut reader, &mut current_key)?;

            match current_key.as_slice().cmp(target_key) {
                std::cmp::Ordering::Equal => return Ok(Some(value)),
                std::cmp::Ordering::Greater => return Ok(None),
                std::cmp::Ordering::Less => continue,
            }
        }

        Ok(None)
    }

    /// Prefetch blocks for a key range
    pub async fn prefetch_range(&self, start_key: &[u8], end_key: &[u8]) -> io::Result<()> {
        let start_block = self.block_index.locate(start_key).await?.unwrap_or(0);
        let end_block = self
            .block_index
            .locate(end_key)
            .await?
            .unwrap_or(self.block_index.len().saturating_sub(1));

        for block_idx in start_block..=end_block.min(self.block_index.len().saturating_sub(1)) {
            let _ = self.load_block(block_idx).await?;
        }

        Ok(())
    }

    /// Iterate over all entries (loads blocks as needed)
    pub fn iter(&self) -> AsyncSSTableIterator<'_, V> {
        AsyncSSTableIterator::new(self)
    }

    /// Get all entries as a vector (for merging)
    pub async fn all_entries(&self) -> io::Result<Vec<(Vec<u8>, V)>> {
        let mut results = Vec::new();

        for block_idx in 0..self.block_index.len() {
            let block_data = self.load_block(block_idx).await?;
            let mut reader = self.block_entries(&block_data)?;
            let mut current_key = Vec::new();

            while !reader.is_empty() {
                let value = decode_block_entry(&mut reader, &mut current_key)?;
                results.push((current_key.clone(), value));
            }
        }

        Ok(results)
    }

    /// Scan all entries whose key starts with `prefix`.
    ///
    /// Uses the block index to locate the starting block, then iterates
    /// forward collecting matching entries. Early-terminates once keys
    /// exceed the prefix range (keys are sorted).
    pub async fn prefix_scan(&self, prefix: &[u8]) -> io::Result<Vec<(Vec<u8>, V)>> {
        let (results, _) = self.prefix_scan_limited(prefix, usize::MAX).await?;
        Ok(results)
    }

    /// Prefix scan with an explicit result budget. The boolean indicates that
    /// at least one additional matching entry existed beyond the budget.
    pub async fn prefix_scan_limited(
        &self,
        prefix: &[u8],
        max_results: usize,
    ) -> io::Result<PrefixScanResult<V>> {
        self.prefix_scan_filtered(prefix, max_results, usize::MAX, |_| true)
            .await
    }

    pub(crate) async fn prefix_scan_filtered(
        &self,
        prefix: &[u8],
        max_results: usize,
        max_scanned: usize,
        accepts: impl FnMut(&[u8]) -> bool + Send,
    ) -> io::Result<PrefixScanResult<V>> {
        let project = |key: &[u8], value| (key.to_vec(), value);
        self.prefix_scan_projected(
            prefix,
            None,
            None,
            max_results,
            max_scanned,
            accepts,
            project,
        )
        .await
    }

    /// Values of accepted entries under `prefix` and before the exclusive
    /// `end` key. `ending` promises that every accepted key ends with these
    /// four bytes; cached blocks whose suffix filter excludes it are skipped
    /// (`docs/dictionary-suffix-filters.md`).
    pub(crate) async fn prefix_scan_values(
        &self,
        prefix: &[u8],
        end: Option<&[u8]>,
        ending: Option<[u8; 4]>,
        max_results: usize,
        max_scanned: usize,
        accepts: impl FnMut(&[u8]) -> bool + Send,
    ) -> io::Result<(Vec<V>, bool)> {
        let project = |_: &[u8], value| value;
        self.prefix_scan_projected(
            prefix,
            end,
            ending,
            max_results,
            max_scanned,
            accepts,
            project,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn prefix_scan_projected<T: Send>(
        &self,
        prefix: &[u8],
        end: Option<&[u8]>,
        ending: Option<[u8; 4]>,
        max_results: usize,
        max_scanned: usize,
        mut accepts: impl FnMut(&[u8]) -> bool + Send,
        mut project: impl FnMut(&[u8], V) -> T + Send,
    ) -> io::Result<(Vec<T>, bool)> {
        let ending = ending.filter(|_| self.cache.builds_suffix_filters());
        let mut scan = PrefixScan::new(prefix, end, ending, max_results, max_scanned);
        for block_idx in scan.blocks(&self.block_index).await? {
            let addr = self.block_index.addr(block_idx).await?;
            let hit = self.cache.get(addr.offset);
            let record = hit
                .as_deref()
                .is_some_and(|hit| self.cache.indexes_scan_of(hit));
            let block = match hit {
                Some(block) => block,
                None => self.load_address(addr).await?,
            };
            if scan.skips(&block, block_idx)? {
                continue;
            }
            if let Some(more) = scan.scan_block(&block, record, &mut accepts, &mut project)? {
                return Ok((scan.results, more));
            }
            if record {
                self.cache.index_scanned(addr.offset, &block, &scan.starts);
            }
        }
        Ok((scan.results, false))
    }

    /// Synchronous prefix scan — requires Inline (mmap/RAM) file handles.
    #[cfg(feature = "sync")]
    pub fn prefix_scan_sync(&self, prefix: &[u8]) -> io::Result<Vec<(Vec<u8>, V)>> {
        let (results, _) = self.prefix_scan_limited_sync(prefix, usize::MAX)?;
        Ok(results)
    }

    /// Synchronous prefix scan with an explicit result budget.
    #[cfg(feature = "sync")]
    pub fn prefix_scan_limited_sync(
        &self,
        prefix: &[u8],
        max_results: usize,
    ) -> io::Result<PrefixScanResult<V>> {
        self.prefix_scan_filtered_sync(prefix, max_results, usize::MAX, |_| true)
    }

    #[cfg(feature = "sync")]
    pub(crate) fn prefix_scan_filtered_sync(
        &self,
        prefix: &[u8],
        max_results: usize,
        max_scanned: usize,
        accepts: impl FnMut(&[u8]) -> bool,
    ) -> io::Result<PrefixScanResult<V>> {
        let project = |key: &[u8], value| (key.to_vec(), value);
        self.prefix_scan_projected_sync(
            prefix,
            None,
            None,
            max_results,
            max_scanned,
            accepts,
            project,
        )
    }

    #[cfg(feature = "sync")]
    pub(crate) fn prefix_scan_values_sync(
        &self,
        prefix: &[u8],
        end: Option<&[u8]>,
        ending: Option<[u8; 4]>,
        max_results: usize,
        max_scanned: usize,
        accepts: impl FnMut(&[u8]) -> bool,
    ) -> io::Result<(Vec<V>, bool)> {
        let project = |_: &[u8], value| value;
        self.prefix_scan_projected_sync(
            prefix,
            end,
            ending,
            max_results,
            max_scanned,
            accepts,
            project,
        )
    }

    #[cfg(feature = "sync")]
    #[allow(clippy::too_many_arguments)]
    fn prefix_scan_projected_sync<T>(
        &self,
        prefix: &[u8],
        end: Option<&[u8]>,
        ending: Option<[u8; 4]>,
        max_results: usize,
        max_scanned: usize,
        mut accepts: impl FnMut(&[u8]) -> bool,
        mut project: impl FnMut(&[u8], V) -> T,
    ) -> io::Result<(Vec<T>, bool)> {
        let ending = ending.filter(|_| self.cache.builds_suffix_filters());
        let mut scan = PrefixScan::new(prefix, end, ending, max_results, max_scanned);
        for block_idx in self.inline(scan.blocks(&self.block_index))? {
            let addr = self.inline(self.block_index.addr(block_idx))?;
            let hit = self.cache.get(addr.offset);
            let record = hit
                .as_deref()
                .is_some_and(|hit| self.cache.indexes_scan_of(hit));
            let block = match hit {
                Some(block) => block,
                None => self.load_address_sync(addr)?,
            };
            if scan.skips(&block, block_idx)? {
                continue;
            }
            if let Some(more) = scan.scan_block(&block, record, &mut accepts, &mut project)? {
                return Ok((scan.results, more));
            }
            if record {
                self.cache.index_scanned(addr.offset, &block, &scan.starts);
            }
        }
        Ok((scan.results, false))
    }
}

/// Budgeted prefix-range state shared by the async and sync scans.
///
/// Only keys are decoded until `accepts` admits one; rejected and out-of-range
/// entries skip their values, by parsing them or, in blocks carrying entry
/// offsets, by jumping to the next entry. Inside the range, an entry sharing at
/// least `prefix.len()` bytes with its in-range predecessor is in range without
/// a comparison. With an `ending`, complete scans publish a suffix filter on
/// the block, and later scans skip interior blocks it excludes.
struct PrefixScan<'p, T> {
    prefix: &'p [u8],
    /// Exclusive upper key: the scan ends at the first key at or past it.
    end: Option<&'p [u8]>,
    ending: Option<[u8; 4]>,
    max_results: usize,
    max_scanned: usize,
    scanned: usize,
    /// First and last block that can hold keys under `prefix`.
    first_block: usize,
    last_block: usize,
    key: Vec<u8>,
    /// Entry offsets recorded by the last `scan_block`, complete only when it
    /// returned `None`.
    starts: Vec<u16>,
    results: Vec<T>,
}

impl<'p, T> PrefixScan<'p, T> {
    fn new(
        prefix: &'p [u8],
        end: Option<&'p [u8]>,
        ending: Option<[u8; 4]>,
        max_results: usize,
        max_scanned: usize,
    ) -> Self {
        Self {
            prefix,
            end,
            ending,
            max_results,
            max_scanned,
            scanned: 0,
            first_block: 0,
            last_block: 0,
            key: Vec::new(),
            starts: Vec::new(),
            results: Vec::new(),
        }
    }

    async fn blocks(&mut self, index: &Routing) -> io::Result<std::ops::Range<usize>> {
        if index.len() == 0 || self.prefix.is_empty() {
            return Ok(0..0);
        }
        // A prefix before the first key can still match block zero.
        self.first_block = index.locate(self.prefix).await?.unwrap_or(0);
        let successor = prefix_successor(self.prefix);
        let upper = successor.as_deref().into_iter().chain(self.end).min();
        self.last_block = match upper {
            Some(key) => index.locate(key).await?.unwrap_or(0),
            None => index.len() - 1,
        }
        .max(self.first_block);
        Ok(self.first_block..self.last_block + 1)
    }

    /// Skip an interior block whose suffix filter excludes `ending`. Every key
    /// of an interior block is under the prefix, so it is charged to the scan
    /// budget exactly as a full scan would count it.
    fn skips(&mut self, block: &DecodedBlock, block_idx: usize) -> io::Result<bool> {
        let (Some(ending), Some(filter)) = (self.ending, block.suffix_filter()) else {
            return Ok(false);
        };
        if block_idx <= self.first_block
            || block_idx >= self.last_block
            || filter.may_contain(ending)
        {
            return Ok(false);
        }
        if self.scanned + filter.entries() > self.max_scanned {
            return Err(self.budget_error());
        }
        self.scanned += filter.entries();
        Ok(true)
    }

    fn budget_error(&self) -> io::Error {
        io::Error::other(format!(
            "term dictionary scan exceeds {} terms",
            self.max_scanned
        ))
    }

    /// Scan one decompressed block. `Some(more)` ends the scan; `more` reports
    /// an accepted entry beyond `max_results`. With `record` (a block of at
    /// most 64 KiB without offsets), a complete scan leaves every entry's
    /// offset in `self.starts`.
    fn scan_block<V: SSTableValue>(
        &mut self,
        block: &DecodedBlock,
        record: bool,
        accepts: &mut impl FnMut(&[u8]) -> bool,
        project: &mut impl FnMut(&[u8], V) -> T,
    ) -> io::Result<Option<bool>> {
        let entries = BlockParts::split(block)?.entries;
        self.key.clear();
        self.starts.clear();
        // Built only from a complete pass over the block, then published.
        let mut filter = self
            .ending
            .filter(|_| block.suffix_filter().is_none())
            .map(|_| SuffixFilter::new());
        let end = match block.entry_starts() {
            Some(starts) => {
                self.scan_entries::<V, true, false>(entries, starts, &mut filter, accepts, project)
            }
            None if record => {
                self.scan_entries::<V, false, true>(entries, &[], &mut filter, accepts, project)
            }
            None => {
                self.scan_entries::<V, false, false>(entries, &[], &mut filter, accepts, project)
            }
        }?;
        if end.is_none()
            && let Some(filter) = filter
        {
            block.publish_suffix_filter(filter);
        }
        Ok(end)
    }

    /// The entry loop of [`Self::scan_block`], specialized for blocks with
    /// entry offsets (`INDEXED`: rejected values are jumped over, never
    /// parsed) and for scans recording them (`RECORD`).
    #[inline(always)]
    fn scan_entries<V: SSTableValue, const INDEXED: bool, const RECORD: bool>(
        &mut self,
        entries: &[u8],
        starts: &[u16],
        filter: &mut Option<Box<SuffixFilter>>,
        accepts: &mut impl FnMut(&[u8]) -> bool,
        project: &mut impl FnMut(&[u8], V) -> T,
    ) -> io::Result<Option<bool>> {
        let mut reader = entries;
        let mut next = 0;
        let mut in_range = false;
        loop {
            if INDEXED {
                // Recorded by a complete scan of these very bytes.
                let Some(&end) = starts.get(next + 1) else {
                    break;
                };
                reader = &entries[usize::from(starts[next])..usize::from(end)];
                next += 1;
            } else if reader.is_empty() {
                break;
            } else if RECORD {
                self.starts.push((entries.len() - reader.len()) as u16);
            }
            let shared = decode_block_key(&mut reader, &mut self.key)?;
            if self.end.is_some_and(|end| self.key.as_slice() >= end) {
                return Ok(Some(false));
            }
            if let Some(filter) = filter.as_mut() {
                filter.insert(&self.key);
            }
            if !in_range || shared < self.prefix.len() {
                in_range = self.key.starts_with(self.prefix);
                if !in_range {
                    if self.key.as_slice() > self.prefix {
                        // Keys are sorted — past the prefix range, done.
                        return Ok(Some(false));
                    }
                    if !INDEXED {
                        V::skip(&mut reader)?;
                    }
                    continue;
                }
            }
            if self.scanned == self.max_scanned {
                return Err(self.budget_error());
            }
            self.scanned += 1;
            if !accepts(&self.key) {
                if !INDEXED {
                    V::skip(&mut reader)?;
                }
                continue;
            }
            if self.results.len() >= self.max_results {
                return Ok(Some(true));
            }
            let value = V::deserialize(&mut reader)?;
            self.results.push(project(&self.key, value));
        }
        if RECORD {
            self.starts.push(entries.len() as u16);
        }
        Ok(None)
    }
}

/// Smallest key greater than every key starting with `prefix`, if any.
fn prefix_successor(prefix: &[u8]) -> Option<Vec<u8>> {
    let last = prefix.iter().rposition(|&byte| byte != u8::MAX)?;
    let mut successor = prefix[..=last].to_vec();
    successor[last] += 1;
    Some(successor)
}

/// Async iterator over SSTable entries
pub struct AsyncSSTableIterator<'a, V: SSTableValue> {
    reader: &'a AsyncSSTableReader<V>,
    current_block: usize,
    block_data: Option<Arc<DecodedBlock>>,
    block_offset: usize,
    /// End of the entry stream in `block_data` (excludes the restart trailer).
    block_entries_end: usize,
    current_key: Vec<u8>,
    finished: bool,
}

impl<'a, V: SSTableValue> AsyncSSTableIterator<'a, V> {
    fn new(reader: &'a AsyncSSTableReader<V>) -> Self {
        Self {
            reader,
            current_block: 0,
            block_data: None,
            block_offset: 0,
            block_entries_end: 0,
            current_key: Vec::new(),
            finished: reader.block_index.len() == 0,
        }
    }

    async fn load_next_block(&mut self) -> io::Result<bool> {
        if self.current_block >= self.reader.block_index.len() {
            self.finished = true;
            return Ok(false);
        }

        let block = self.reader.load_block(self.current_block).await?;
        self.block_entries_end = self.reader.block_entries(&block)?.len();
        self.block_data = Some(block);
        self.block_offset = 0;
        self.current_key.clear();
        self.current_block += 1;
        Ok(true)
    }

    /// Advance to next entry (async)
    pub async fn next(&mut self) -> io::Result<Option<(Vec<u8>, V)>> {
        if self.finished {
            return Ok(None);
        }

        if self.block_data.is_none() && !self.load_next_block().await? {
            return Ok(None);
        }

        loop {
            let block = self.block_data.as_ref().unwrap();
            if self.block_offset >= self.block_entries_end {
                if !self.load_next_block().await? {
                    return Ok(None);
                }
                continue;
            }

            let mut reader = &block[self.block_offset..self.block_entries_end];
            let start_len = reader.len();

            let value = decode_block_entry(&mut reader, &mut self.current_key)?;

            self.block_offset += start_len - reader.len();

            return Ok(Some((self.current_key.clone(), value)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn paged_terms_route_only_needed_blocks_and_reject_damaged_pages() {
        let mut writer = SSTableWriter::<_, u64>::new(Vec::new());
        for i in 0..300_u64 {
            writer.insert(&i.to_be_bytes(), &i).unwrap();
            writer.flush_block().unwrap();
        }
        let data = writer.finish_paged().unwrap();
        let ranges = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let open = |data: Vec<u8>| {
            let ranges = ranges.clone();
            let data = OwnedBytes::new(data);
            AsyncSSTableReader::<u64>::open(
                FileHandle::lazy(
                    data.len() as u64,
                    Arc::new(move |range| {
                        ranges.lock().push(range.clone());
                        let data = data.slice(range.start as usize..range.end as usize);
                        Box::pin(async move { Ok(data) })
                    }),
                ),
                0,
            )
        };
        let reader = open(data.clone()).await.unwrap();
        let footer = &data[data.len() - 37..];
        let leaves = u64::from_le_bytes(footer[0..8].try_into().unwrap());
        let root = u64::from_le_bytes(footer[16..24].try_into().unwrap());
        assert_eq!(reader.stats().num_blocks, 300);
        assert_eq!(ranges.lock().len(), 2);
        assert!(ranges.lock().iter().all(|r| r.start >= root));
        ranges.lock().clear();
        let keys = [299u64, 128, 0, 127, 128, 300].map(u64::to_be_bytes);
        let keys = keys.each_ref().map(|k| k.as_slice());
        let expected = [Some(299), Some(128), Some(0), Some(127), Some(128), None];
        assert_eq!(reader.get_batch(&keys).await.unwrap(), expected);
        assert_eq!(
            ranges.lock().iter().filter(|r| r.start >= leaves).count(),
            3
        );
        assert_eq!(reader.get(&[]).await.unwrap(), None);
        assert_eq!(reader.prefix_scan(&[0; 7]).await.unwrap().len(), 256);
        assert_eq!(reader.all_entries().await.unwrap().len(), 300);
        let local = AsyncSSTableReader::<u64>::open(
            FileHandle::from_bytes(OwnedBytes::new(data.clone())),
            1,
        )
        .await
        .unwrap();
        local.prefetch_leading_blocks().await.unwrap();
        assert_eq!(local.get(keys[0]).await.unwrap(), Some(299));
        #[cfg(feature = "sync")]
        {
            assert_eq!(local.get_batch_sync(&keys).unwrap(), expected);
            assert_eq!(local.prefix_scan_sync(&[0; 7]).unwrap().len(), 256);
        }
        let mut damaged = data.clone();
        damaged[leaves as usize] ^= 1;
        let damaged = open(damaged).await.unwrap();
        assert_eq!(damaged.get(keys[0]).await.unwrap(), Some(299));
        assert!(damaged.get(keys[2]).await.is_err());
        let mut damaged = data;
        damaged[root as usize] ^= 1;
        assert!(open(damaged).await.is_err());
    }

    #[tokio::test]
    async fn value_projection_preserves_filtered_scan_budgets_order_and_errors() {
        let (bytes, _) = keyed_table(4096);
        let reader =
            AsyncSSTableReader::<u64>::open(FileHandle::from_bytes(OwnedBytes::new(bytes)), 8)
                .await
                .unwrap();
        for prefix in [b"field".as_slice(), b"field02", b"missing", b""] {
            for results in [0, 1, 17, 4096] {
                for scanned in [0, 1, 12, 8192] {
                    let accepts = |key: &[u8]| key.last().is_some_and(|byte| byte % 2 == 0);
                    let expected = reader
                        .prefix_scan_filtered(prefix, results, scanned, accepts)
                        .await
                        .map(|(rows, more)| {
                            (
                                rows.into_iter().map(|(_, value)| value).collect::<Vec<_>>(),
                                more,
                            )
                        })
                        .map_err(|error| (error.kind(), error.to_string()));
                    let actual = reader
                        .prefix_scan_values(prefix, None, None, results, scanned, accepts)
                        .await
                        .map_err(|error| (error.kind(), error.to_string()));
                    assert_eq!(actual, expected);
                    #[cfg(feature = "sync")]
                    assert_eq!(
                        reader
                            .prefix_scan_values_sync(prefix, None, None, results, scanned, accepts)
                            .map_err(|error| (error.kind(), error.to_string())),
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn fixed_inline_decode_preserves_values_and_serialized_bytes() {
        for (docs, frequencies) in [
            (vec![0], vec![1]),
            (vec![1, 128], vec![255, 128]),
            (vec![0, 1, u32::MAX], vec![1, 129, 10]),
        ] {
            let info = TermInfo::try_inline(&docs, &frequencies).unwrap();
            let mut before = Vec::new();
            info.serialize(&mut before).unwrap();
            let fixed = info.decode_inline_fixed().unwrap();
            assert_eq!(fixed.docs(), docs);
            assert_eq!(fixed.frequencies(), frequencies);
            assert_eq!(info.decode_inline().unwrap(), (docs, frequencies));
            let restored = TermInfo::try_inline(fixed.docs(), fixed.frequencies()).unwrap();
            let mut after = Vec::new();
            restored.serialize(&mut after).unwrap();
            assert_eq!(before, after);
        }
    }

    #[test]
    fn inline_values_above_u32_are_rejected_without_truncation() {
        for pair in [(u64::from(u32::MAX) + 1, 1), (1, u64::from(u32::MAX) + 1)] {
            let mut encoded = Vec::new();
            write_vint(&mut encoded, pair.0).unwrap();
            write_vint(&mut encoded, pair.1).unwrap();
            let mut data = [0; 16];
            data[..encoded.len()].copy_from_slice(&encoded);
            let info = TermInfo::Inline {
                doc_freq: 1,
                data,
                data_len: encoded.len() as u8,
            };
            assert!(info.decode_inline_fixed().is_none());
            assert!(info.decode_inline().is_none());
        }
    }

    #[test]
    fn test_bloom_filter_basic() {
        let mut bloom = BloomFilter::new(100, 10);

        bloom.insert(b"hello");
        bloom.insert(b"world");
        bloom.insert(b"test");

        assert!(bloom.may_contain(b"hello"));
        assert!(bloom.may_contain(b"world"));
        assert!(bloom.may_contain(b"test"));

        // These should likely return false (with ~1% false positive rate)
        assert!(!bloom.may_contain(b"notfound"));
        assert!(!bloom.may_contain(b"missing"));
    }

    #[test]
    fn test_bloom_filter_serialization() {
        let mut bloom = BloomFilter::new(100, 10);
        bloom.insert(b"key1");
        bloom.insert(b"key2");

        let bytes = bloom.to_bytes();
        let restored = BloomFilter::from_owned_bytes(OwnedBytes::new(bytes)).unwrap();

        assert!(restored.may_contain(b"key1"));
        assert!(restored.may_contain(b"key2"));
        assert!(!restored.may_contain(b"key3"));
    }

    #[test]
    fn bloom_header_preserves_bit_counts_above_u32() {
        let num_bits = u32::MAX as usize + 1;
        let mut header = Vec::new();
        let words = num_bits.div_ceil(64);
        write_bloom_header(&mut header, num_bits, BLOOM_HASH_COUNT, words).unwrap();
        assert_eq!(
            validate_bloom_header(&header, (header.len() + words * 8) as u64)
                .unwrap()
                .0,
            num_bits as u64
        );
        assert_eq!(header.len(), BLOOM_FILTER_HEADER_SIZE);
        assert_eq!(
            u64::from_le_bytes(header[0..8].try_into().unwrap()),
            num_bits as u64
        );
    }

    #[test]
    fn test_bloom_filter_false_positive_rate() {
        let num_keys = 10000;
        let mut bloom = BloomFilter::new(num_keys, BLOOM_BITS_PER_KEY);

        // Insert keys
        for i in 0..num_keys {
            let key = format!("key_{}", i);
            bloom.insert(key.as_bytes());
        }

        // All inserted keys should be found
        for i in 0..num_keys {
            let key = format!("key_{}", i);
            assert!(bloom.may_contain(key.as_bytes()));
        }

        // Check false positive rate on non-existent keys
        let mut false_positives = 0;
        let test_count = 10000;
        for i in 0..test_count {
            let key = format!("nonexistent_{}", i);
            if bloom.may_contain(key.as_bytes()) {
                false_positives += 1;
            }
        }

        // With 10 bits per key, expect ~1% false positive rate
        // Allow up to 3% due to hash function variance
        let fp_rate = false_positives as f64 / test_count as f64;
        assert!(
            fp_rate < 0.03,
            "False positive rate {} is too high",
            fp_rate
        );
    }

    #[tokio::test]
    async fn compact_bloom_skips_only_large_payloads_and_checks_header() {
        let open = |bytes: Vec<u8>| {
            let data = OwnedBytes::new(bytes);
            let handle = FileHandle::lazy(
                data.len() as u64,
                Arc::new(move |range| {
                    let data = data.slice(range.start as usize..range.end as usize);
                    Box::pin(async move { Ok(data) })
                }),
            );
            AsyncSSTableReader::<u64>::open_with_metadata_policy(handle, 8, None, true)
        };
        for size in [100, 40_000] {
            let (mut bytes, keys) = keyed_table(size);
            let reader = open(bytes.clone()).await.unwrap();
            assert_eq!(reader.bloom_filter.is_some(), size == 100);
            assert_eq!(
                reader.get_batch(&[&keys[2], b"absent"]).await.unwrap(),
                [Some(2), None]
            );
            let footer = &bytes[bytes.len() - 37..];
            let offset = u64::from_le_bytes(footer[16..24].try_into().unwrap()) as usize;
            bytes[offset..offset + 8].fill(0);
            assert!(open(bytes).await.is_err());
        }
    }

    #[tokio::test]
    async fn batch_lookup_reads_each_block_once_without_cache_retention() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (bytes, keys) = keyed_table(20_000);
        for cache_blocks in [0, 1] {
            let reads = Arc::new(AtomicUsize::new(0));
            let data = OwnedBytes::new(bytes.clone());
            let handle = FileHandle::lazy(
                data.len() as u64,
                Arc::new({
                    let reads = reads.clone();
                    move |range| {
                        reads.fetch_add(1, Ordering::Relaxed);
                        let data = data.slice(range.start as usize..range.end as usize);
                        Box::pin(async move { Ok(data) })
                    }
                }),
            );
            let reader = AsyncSSTableReader::<u64>::open(handle, cache_blocks)
                .await
                .unwrap();
            let batch: Vec<_> = keys
                .iter()
                .rev()
                .step_by(31)
                .flat_map(|key| [key.as_slice(), key.as_slice()])
                .chain([b"".as_slice(), b"missing"])
                .collect();
            let mut blocks = Vec::new();
            for key in &batch {
                blocks.extend(reader.block_index.locate(key).await.unwrap());
            }
            blocks.sort_unstable();
            blocks.dedup();
            assert!(blocks.len() > 3);
            reads.store(0, Ordering::Relaxed);
            let values = reader.get_batch(&batch).await.unwrap();
            for (key, value) in batch.iter().zip(values) {
                assert_eq!(
                    value,
                    keys.binary_search_by(|candidate| candidate.as_slice().cmp(key))
                        .ok()
                        .map(|id| id as u64)
                );
            }
            assert_eq!(
                reads.load(Ordering::Relaxed),
                blocks.len(),
                "cache_blocks={cache_blocks}"
            );
        }
    }

    #[test]
    fn test_sstable_writer_config() {
        use crate::structures::IndexOptimization;

        // Default = Adaptive
        let config = SSTableWriterConfig::default();
        assert_eq!(config.compression_level.0, 9); // BETTER
        assert!(config.use_bloom_filter); // Bloom always on — cheap and fast
        assert!(!config.use_dictionary);

        // Adaptive
        let adaptive = SSTableWriterConfig::from_optimization(IndexOptimization::Adaptive);
        assert_eq!(adaptive.compression_level.0, 9);
        assert!(adaptive.use_bloom_filter);
        assert!(!adaptive.use_dictionary);

        // SizeOptimized
        let size = SSTableWriterConfig::from_optimization(IndexOptimization::SizeOptimized);
        assert_eq!(size.compression_level.0, 22); // MAX
        assert!(size.use_bloom_filter);
        assert!(size.use_dictionary);

        // PerformanceOptimized
        let perf = SSTableWriterConfig::from_optimization(IndexOptimization::PerformanceOptimized);
        assert_eq!(perf.compression_level.0, 1); // FAST
        assert!(perf.use_bloom_filter); // Bloom helps skip blocks fast
        assert!(!perf.use_dictionary);

        // Aliases
        let fast = SSTableWriterConfig::fast();
        assert_eq!(fast.compression_level.0, 1);

        let max = SSTableWriterConfig::max_compression();
        assert_eq!(max.compression_level.0, 22);
    }

    #[test]
    fn test_vint_roundtrip() {
        let test_values = [0u64, 1, 127, 128, 255, 256, 16383, 16384, u64::MAX];

        for &val in &test_values {
            let mut buf = Vec::new();
            write_vint(&mut buf, val).unwrap();
            let mut reader = buf.as_slice();
            let decoded = read_vint(&mut reader).unwrap();
            assert_eq!(val, decoded, "Failed for value {}", val);
        }
    }

    fn keyed_table(num_keys: usize) -> (Vec<u8>, Vec<Vec<u8>>) {
        let mut keys: Vec<Vec<u8>> = (0..num_keys)
            .map(|i| format!("field{:02}/term{:07}", i % 7, i * 7919 % 100_003).into_bytes())
            .collect();
        keys.sort();
        keys.dedup();
        let mut writer = SSTableWriter::<_, u64>::new(Vec::new());
        for (i, key) in keys.iter().enumerate() {
            writer.insert(key, &(i as u64)).unwrap();
        }
        (writer.finish().unwrap(), keys)
    }

    async fn check_every_key_and_scan(bytes: Vec<u8>, keys: &[Vec<u8>]) {
        let handle = FileHandle::from_bytes(OwnedBytes::new(bytes));
        let reader = AsyncSSTableReader::<u64>::open(handle, 8).await.unwrap();
        assert!(reader.block_index.len() > 3, "test needs several blocks");

        // Every key is found with its value; the key just before / after is not.
        for (i, key) in keys.iter().enumerate() {
            assert_eq!(reader.get(key).await.unwrap(), Some(i as u64), "key {i}");
            let mut before = key.clone();
            *before.last_mut().unwrap() -= 1;
            let mut after = key.clone();
            after.push(0);
            assert!(
                reader.get(&before).await.unwrap().is_none() || keys.binary_search(&before).is_ok()
            );
            assert!(
                reader.get(&after).await.unwrap().is_none() || keys.binary_search(&after).is_ok()
            );
        }
        assert!(reader.get(b"").await.unwrap().is_none());
        assert!(reader.get(b"zzz").await.unwrap().is_none());

        // Iteration and prefix scans see exactly the entries, in order.
        let mut it = reader.iter();
        let mut seen = Vec::new();
        while let Some((k, v)) = it.next().await.unwrap() {
            assert_eq!(v as usize, seen.len());
            seen.push(k);
        }
        assert_eq!(seen, keys);
        let scanned = reader.prefix_scan(b"field03/").await.unwrap();
        let expected: Vec<&Vec<u8>> = keys.iter().filter(|k| k.starts_with(b"field03/")).collect();
        assert_eq!(scanned.len(), expected.len());
        assert!(scanned.iter().zip(expected).all(|((k, _), e)| k == e));
        assert_eq!(reader.all_entries().await.unwrap().len(), keys.len());
        let batch: Vec<&[u8]> = keys.iter().step_by(97).map(|k| k.as_slice()).collect();
        let got = reader.get_batch(&batch).await.unwrap();
        assert!(got.iter().all(|v| v.is_some()));
    }

    /// v5 blocks: restart points every RESTART_INTERVAL entries, lookups
    /// binary-search them, scans and iteration skip the trailer.
    #[cfg(feature = "native")]
    #[tokio::test]
    async fn v5_restart_points_find_every_key_across_blocks() {
        let (bytes, keys) = keyed_table(20_000);
        check_every_key_and_scan(bytes, &keys).await;
    }

    /// An unknown magic is refused with an actionable message.
    #[cfg(feature = "native")]
    #[tokio::test]
    async fn unknown_sstable_magic_is_refused() {
        let (mut bytes, _) = keyed_table(100);
        let n = bytes.len();
        bytes[n - 4..].copy_from_slice(&0x5354_4237u32.to_le_bytes()); // "STB7"
        let handle = FileHandle::from_bytes(OwnedBytes::new(bytes));
        let err = match AsyncSSTableReader::<u64>::open(handle, 8).await {
            Ok(_) => panic!("unknown magic must be refused"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("incompatible Summa"), "{err}");
    }

    /// A prefix that sorts before the first key of block 0 (a strict prefix
    /// of the smallest key) must still find its matches in block 0.
    #[cfg(feature = "native")]
    #[tokio::test]
    async fn prefix_scan_matches_prefix_of_smallest_key() {
        let mut writer = SSTableWriter::<_, u64>::new(Vec::new());
        writer.insert(b"apple", &1).unwrap();
        writer.insert(b"apricot", &2).unwrap();
        writer.insert(b"banana", &3).unwrap();
        let bytes = writer.finish().unwrap();
        let handle = FileHandle::from_bytes(OwnedBytes::new(bytes));
        let reader = AsyncSSTableReader::<u64>::open(handle, 4).await.unwrap();

        let keys = |entries: Vec<(Vec<u8>, u64)>| -> Vec<Vec<u8>> {
            entries.into_iter().map(|(k, _)| k).collect()
        };

        // "ap" < "apple", so `locate` reports "before block 0"; the scan must
        // still start at block 0 and return both "ap" keys.
        assert_eq!(
            keys(reader.prefix_scan(b"ap").await.unwrap()),
            vec![b"apple".to_vec(), b"apricot".to_vec()]
        );
        assert_eq!(
            keys(reader.prefix_scan(b"a").await.unwrap()),
            vec![b"apple".to_vec(), b"apricot".to_vec()]
        );
        assert_eq!(
            keys(reader.prefix_scan(b"ba").await.unwrap()),
            vec![b"banana".to_vec()]
        );
        // Prefixes that sort before every key but match nothing stay empty.
        assert!(reader.prefix_scan(b"0").await.unwrap().is_empty());

        #[cfg(feature = "sync")]
        {
            assert_eq!(
                keys(reader.prefix_scan_sync(b"ap").unwrap()),
                vec![b"apple".to_vec(), b"apricot".to_vec()]
            );
            assert!(reader.prefix_scan_sync(b"0").unwrap().is_empty());
        }
    }

    #[cfg(feature = "native")]
    #[tokio::test]
    async fn filtered_prefix_scans_bound_examined_terms_and_matched_results_independently() {
        let mut writer = SSTableWriter::<_, u64>::new(Vec::new());
        for (key, value) in [(b"aa", 1), (b"ab", 2), (b"ac", 3), (b"ba", 4)] {
            writer.insert(key, &value).unwrap();
        }
        let reader = AsyncSSTableReader::<u64>::open(
            FileHandle::from_bytes(OwnedBytes::new(writer.finish().unwrap())),
            4,
        )
        .await
        .unwrap();
        let accepts = |key: &[u8]| key.ends_with(b"c");
        assert_eq!(
            reader
                .prefix_scan_filtered(b"a", 1, 3, accepts)
                .await
                .unwrap(),
            (vec![(b"ac".to_vec(), 3)], false)
        );
        assert!(
            reader
                .prefix_scan_filtered(b"a", 1, 2, accepts)
                .await
                .unwrap_err()
                .to_string()
                .contains("scan exceeds 2")
        );
        assert_eq!(
            reader
                .prefix_scan_filtered(b"a", 0, 3, accepts)
                .await
                .unwrap(),
            (vec![], true)
        );
        assert_eq!(
            reader
                .prefix_scan_filtered(b"a", 1, 3, |_| false)
                .await
                .unwrap(),
            (vec![], false)
        );
        #[cfg(feature = "sync")]
        {
            assert_eq!(
                reader
                    .prefix_scan_filtered_sync(b"a", 1, 3, accepts)
                    .unwrap(),
                (vec![(b"ac".to_vec(), 3)], false)
            );
            assert!(
                reader
                    .prefix_scan_filtered_sync(b"a", 1, 2, accepts)
                    .unwrap_err()
                    .to_string()
                    .contains("scan exceeds 2")
            );
            assert_eq!(
                reader
                    .prefix_scan_filtered_sync(b"a", 0, 3, accepts)
                    .unwrap(),
                (vec![], true)
            );
        }
    }

    #[test]
    fn test_common_prefix_len() {
        assert_eq!(common_prefix_len(b"hello", b"hello"), 5);
        assert_eq!(common_prefix_len(b"hello", b"help"), 3);
        assert_eq!(common_prefix_len(b"hello", b"world"), 0);
        assert_eq!(common_prefix_len(b"", b"hello"), 0);
        assert_eq!(common_prefix_len(b"hello", b""), 0);
    }

    #[test]
    fn decode_block_entry_reconstructs_keys_and_consumes_one_entry() {
        let mut encoded = Vec::new();

        write_vint(&mut encoded, 0).unwrap();
        write_vint(&mut encoded, 5).unwrap();
        encoded.extend_from_slice(b"alpha");
        7_u64.serialize(&mut encoded).unwrap();

        write_vint(&mut encoded, 3).unwrap();
        write_vint(&mut encoded, 3).unwrap();
        encoded.extend_from_slice(b"ine");
        11_u64.serialize(&mut encoded).unwrap();

        let mut reader = encoded.as_slice();
        let mut key = Vec::new();

        assert_eq!(decode_block_entry::<u64>(&mut reader, &mut key).unwrap(), 7);
        assert_eq!(key, b"alpha");
        assert!(!reader.is_empty(), "the second entry must remain unread");

        assert_eq!(
            decode_block_entry::<u64>(&mut reader, &mut key).unwrap(),
            11
        );
        assert_eq!(key, b"alpine");
        assert!(reader.is_empty());
    }

    #[test]
    fn short_and_long_key_suffixes_decode_identically_near_block_end() {
        for suffix_len in 0..40usize {
            let suffix: Vec<u8> = (0..suffix_len as u8).map(|b| b'a' + b % 26).collect();
            for trailing in [0usize, 1, 15, 16, 40] {
                let mut encoded = Vec::new();
                write_vint(&mut encoded, 3).unwrap();
                write_vint(&mut encoded, suffix_len as u64).unwrap();
                encoded.extend_from_slice(&suffix);
                encoded.extend(std::iter::repeat_n(0xEE, trailing));
                let mut reader = encoded.as_slice();
                let mut key = b"pre-previous".to_vec();
                assert_eq!(decode_block_key(&mut reader, &mut key).unwrap(), 3);
                assert_eq!(key, [&b"pre"[..], &suffix].concat());
                assert_eq!(reader.len(), trailing);
            }
        }
    }

    #[test]
    fn decode_block_entry_rejects_truncated_suffix() {
        let encoded = [0, 4, b'o', b'n'];
        let mut reader = encoded.as_slice();
        let mut key = Vec::new();

        let error = decode_block_entry::<u64>(&mut reader, &mut key).unwrap_err();

        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
        assert_eq!(error.to_string(), "SSTable block suffix truncated");
    }

    #[test]
    fn scoring_tail_is_part_of_the_external_dictionary_entry() {
        for pos in [0, 99] {
            let mut info = TermInfo::external_with_positions(345, 67, 200, 0, pos);
            if let TermInfo::External { scoring_len, .. } = &mut info {
                *scoring_len = 202;
            }
            let mut bytes = Vec::new();
            info.serialize(&mut bytes).unwrap();
            assert_eq!(TermInfo::deserialize(&mut bytes.as_slice()).unwrap(), info);
            let mut input = bytes.as_slice();
            TermInfo::skip(&mut input).unwrap();
            assert!(input.is_empty());
        }
    }

    #[test]
    fn term_info_skip_consumes_and_rejects_exactly_like_deserialize() {
        let values = [
            TermInfo::try_inline(&[3], &[1]).unwrap(),
            TermInfo::try_inline(&[1, 900, 70_000], &[2, 1, 40]).unwrap(),
            TermInfo::external(0, 1, 4),
            TermInfo::external(u64::MAX, 1 << 40, u32::MAX),
            TermInfo::external_with_positions(123_456, 789, 42, 1 << 35, 99),
        ];
        let mut inputs = vec![
            vec![0x02],
            vec![0xFF, 0, 0],
            vec![0xFF, 4, 0],
            vec![0xFF, 1, 17],
            [&[0x00][..], &[0x80; 9], &[2, 0, 0]].concat(),
            [&[0x01, 1, 1, 1, 1], &[0xff; 11][..]].concat(),
        ];
        for value in &values {
            let mut encoded = Vec::new();
            value.serialize(&mut encoded).unwrap();
            for end in 0..=encoded.len() {
                inputs.push(encoded[..end].to_vec());
            }
            encoded.push(0x5a);
            inputs.push(encoded);
        }
        for input in inputs {
            let (mut decoded, mut skipped) = (input.as_slice(), input.as_slice());
            let expected = TermInfo::deserialize(&mut decoded)
                .map(drop)
                .map_err(|error| error.kind());
            let actual = TermInfo::skip(&mut skipped).map_err(|error| error.kind());
            assert_eq!(actual, expected, "{input:?}");
            if expected.is_ok() {
                assert_eq!(skipped, decoded, "{input:?}");
            }
        }
    }

    thread_local! {
        static VALUE_CALLS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    }

    /// Counts `(deserialize, skip)` calls on the current thread.
    #[derive(Clone, Debug, PartialEq)]
    struct CountedValue(u64);

    impl SSTableValue for CountedValue {
        fn serialize<W: Write>(&self, writer: &mut W) -> io::Result<()> {
            write_vint(writer, self.0)
        }

        fn deserialize<R: Read>(reader: &mut R) -> io::Result<Self> {
            VALUE_CALLS.with(|calls| calls.set((calls.get().0 + 1, calls.get().1)));
            read_vint(reader).map(Self)
        }

        fn skip(reader: &mut &[u8]) -> io::Result<()> {
            VALUE_CALLS.with(|calls| calls.set((calls.get().0, calls.get().1 + 1)));
            skip_vint(reader)
        }
    }

    fn take_value_calls() -> (usize, usize) {
        VALUE_CALLS.with(|calls| calls.replace((0, 0)))
    }

    #[cfg(feature = "native")]
    #[tokio::test]
    async fn prefix_scan_decodes_values_only_for_accepted_keys() {
        let keys: Vec<String> = (0..5_000).map(|i| format!("k{i:05}")).collect();
        let config = SSTableWriterConfig {
            block_size: SSTableBlockSize::try_from(512).unwrap(),
            ..SSTableWriterConfig::default()
        };
        let mut writer = SSTableWriter::<_, CountedValue>::with_config(Vec::new(), config);
        for (i, key) in keys.iter().enumerate() {
            writer
                .insert(key.as_bytes(), &CountedValue(i as u64))
                .unwrap();
        }
        let handle = FileHandle::from_bytes(OwnedBytes::new(writer.finish().unwrap()));
        let reader = AsyncSSTableReader::<CountedValue>::open(handle, 64)
            .await
            .unwrap();
        assert!(reader.block_index.len() > 3, "test needs several blocks");

        // `k02` covers 1,000 keys spanning blocks; accept every tenth.
        take_value_calls();
        let (values, more) = reader
            .prefix_scan_values(b"k02", None, None, usize::MAX, usize::MAX, |key| {
                key.ends_with(b"0")
            })
            .await
            .unwrap();
        assert!(!more);
        let expected: Vec<_> = (2_000..3_000).step_by(10).map(CountedValue).collect();
        assert_eq!(values, expected);
        let (decoded, skipped) = take_value_calls();
        assert_eq!(decoded, expected.len());
        // Rejected in-range keys plus the start block's keys before `k02`;
        // the out-of-range key that ends the scan is not skipped.
        let start_block = reader.block_index.locate(b"k02").await.unwrap().unwrap();
        let mut before = 0;
        for key in keys.iter().filter(|key| key.as_str() < "k02") {
            if reader.block_index.locate(key.as_bytes()).await.unwrap() == Some(start_block) {
                before += 1;
            }
        }
        assert_eq!(skipped, 900 + before);
    }

    #[cfg(feature = "native")]
    #[tokio::test]
    async fn shared_cache_readers_share_blocks_and_release_them_with_the_last_reader() {
        let (bytes, keys) = keyed_table(20_000);
        let open_local = || {
            AsyncSSTableReader::<u64>::open(
                FileHandle::from_bytes(OwnedBytes::new(bytes.clone())),
                0,
            )
        };
        let cache = Arc::new(SharedBlockCache::<DecodedBlock>::new(64 << 20));
        let namespace = BlockCacheNamespace {
            directory: 1,
            segment: 7,
        };
        let open_shared = || {
            AsyncSSTableReader::<u64>::open_with_shared_cache(
                FileHandle::from_bytes(OwnedBytes::new(bytes.clone())),
                Arc::clone(&cache),
                namespace,
            )
        };
        let local = open_local().await.unwrap();
        let first = open_shared().await.unwrap();
        let second = open_shared().await.unwrap();

        let expected = local.prefix_scan(b"field03/").await.unwrap();
        assert!(!expected.is_empty());
        assert_eq!(first.prefix_scan(b"field03/").await.unwrap(), expected);
        let retained = first.cached_bytes();
        assert!(retained > 0 && first.cached_blocks() > 0);
        // The second generation of the segment hits the same entries.
        assert_eq!(second.cached_bytes(), retained);
        assert_eq!(second.prefix_scan(b"field03/").await.unwrap(), expected);
        // Its hits swapped in blocks carrying entry offsets, charged to both.
        assert!(cache.total_bytes() > retained);
        assert_eq!(first.cached_bytes(), cache.total_bytes());
        for (i, key) in keys.iter().enumerate().step_by(997) {
            assert_eq!(second.get(key).await.unwrap(), Some(i as u64));
        }
        assert_eq!(second.stats().cache_insert_bypasses, 0);

        drop(first);
        assert!(
            cache.total_bytes() >= retained,
            "a live reader keeps entries"
        );
        drop(second);
        assert_eq!(cache.total_bytes(), 0, "the last reader releases entries");
    }

    #[cfg(feature = "native")]
    #[tokio::test]
    async fn shared_cache_reports_blocks_it_does_not_retain() {
        let (bytes, keys) = keyed_table(2_000);
        let cache = Arc::new(SharedBlockCache::<DecodedBlock>::with_limits(1 << 20, 16));
        let reader = AsyncSSTableReader::<u64>::open_with_shared_cache(
            FileHandle::from_bytes(OwnedBytes::new(bytes)),
            Arc::clone(&cache),
            BlockCacheNamespace {
                directory: 2,
                segment: 9,
            },
        )
        .await
        .unwrap();
        assert_eq!(reader.get(&keys[5]).await.unwrap(), Some(5));
        assert_eq!(cache.total_bytes(), 0);
        assert_eq!(reader.stats().cache_insert_bypasses, 1);
    }

    #[cfg(feature = "sync")]
    #[tokio::test]
    async fn suffix_filters_skip_interior_blocks_without_changing_results_or_budgets() {
        // 6,000 keys under `k`, about 60 per 512-byte block; only every 500th
        // key ends with `band`, so most interior blocks cannot match.
        let keys: Vec<String> = (0..6_000)
            .map(|i| format!("k{i:05}{}", if i % 500 == 7 { "band" } else { "zzzz" }))
            .collect();
        let config = SSTableWriterConfig {
            block_size: SSTableBlockSize::try_from(512).unwrap(),
            ..SSTableWriterConfig::default()
        };
        let mut writer = SSTableWriter::<_, u64>::with_config(Vec::new(), config);
        writer.insert(b"a-before", &0).unwrap();
        for (i, key) in keys.iter().enumerate() {
            writer.insert(key.as_bytes(), &(i as u64 + 1)).unwrap();
        }
        writer.insert(b"z-after", &0).unwrap();
        let bytes = writer.finish().unwrap();
        let cache = Arc::new(SharedBlockCache::<DecodedBlock>::new(64 << 20));
        let shared = AsyncSSTableReader::<u64>::open_with_shared_cache(
            FileHandle::from_bytes(OwnedBytes::new(bytes.clone())),
            cache,
            BlockCacheNamespace {
                directory: 3,
                segment: 4,
            },
        )
        .await
        .unwrap();
        let local = AsyncSSTableReader::<u64>::open(
            FileHandle::from_bytes(OwnedBytes::new(bytes)),
            1 << 16,
        )
        .await
        .unwrap();
        assert!(shared.block_index.len() > 50, "test needs many blocks");

        let ending = Some(*b"band");
        let expected: Vec<u64> = (0..6_000u64)
            .filter(|i| i % 500 == 7)
            .map(|i| i + 1)
            .collect();
        let scan = |reader: &AsyncSSTableReader<u64>, budget: usize| {
            let mut calls = 0usize;
            let result = reader
                .prefix_scan_values_sync(b"k", None, ending, usize::MAX, budget, |key| {
                    calls += 1;
                    key.ends_with(b"band")
                })
                .map_err(|error| (error.kind(), error.to_string()));
            (result, calls)
        };
        for reader in [&shared, &local] {
            for pass in 0..2 {
                let (result, calls) = scan(reader, 6_000);
                assert_eq!(result, Ok((expected.clone(), false)), "pass {pass}");
                let skipped = std::ptr::eq(reader, &shared) && pass == 1;
                assert_eq!(
                    calls < 6_000 / 2,
                    skipped,
                    "pass {pass} examined {calls} keys"
                );
                // The budget boundary is identical whether or not blocks are skipped.
                let (over, _) = scan(reader, 5_999);
                assert_eq!(
                    over,
                    Err((
                        io::ErrorKind::Other,
                        "term dictionary scan exceeds 5999 terms".to_string()
                    ))
                );
            }
        }
    }

    #[cfg(feature = "sync")]
    #[tokio::test]
    async fn indexed_prefix_scans_match_front_coded_scans_and_charge_their_offsets() {
        let keys: Vec<String> = (0..6_000)
            .map(|i| format!("k{i:05}{}", if i % 500 == 7 { "band" } else { "zzzz" }))
            .collect();
        let config = SSTableWriterConfig {
            block_size: SSTableBlockSize::try_from(512).unwrap(),
            ..SSTableWriterConfig::default()
        };
        let mut writer = SSTableWriter::<_, CountedValue>::with_config(Vec::new(), config);
        writer.insert(b"a-before", &CountedValue(0)).unwrap();
        for (i, key) in keys.iter().enumerate() {
            writer
                .insert(key.as_bytes(), &CountedValue(i as u64 + 1))
                .unwrap();
        }
        writer.insert(b"z-after", &CountedValue(0)).unwrap();
        let bytes = writer.finish().unwrap();
        let cache = Arc::new(SharedBlockCache::<DecodedBlock>::new(64 << 20));
        let shared = AsyncSSTableReader::<CountedValue>::open_with_shared_cache(
            FileHandle::from_bytes(OwnedBytes::new(bytes.clone())),
            Arc::clone(&cache),
            BlockCacheNamespace {
                directory: 5,
                segment: 6,
            },
        )
        .await
        .unwrap();
        let local = AsyncSSTableReader::<CountedValue>::open(
            FileHandle::from_bytes(OwnedBytes::new(bytes)),
            1 << 16,
        )
        .await
        .unwrap();

        type Scan = Result<(Vec<CountedValue>, bool), (io::ErrorKind, String)>;
        let accepts = |filter: usize| {
            move |key: &[u8]| match filter {
                0 => true,
                1 => key.ends_with(b"band"),
                _ => key[..key.len() - 4].ends_with(b"3"),
            }
        };
        let ending = |filter: usize| (filter == 1).then_some(*b"band");
        // `z` completes the last block, so every block ends up indexed.
        let prefixes: [&[u8]; 7] = [b"k", b"k01", b"k0123", b"k05999", b"a", b"q", b"z"];
        for prefix in prefixes {
            for filter in 0..3 {
                for (max_results, budget) in
                    [(usize::MAX, usize::MAX), (7, usize::MAX), (usize::MAX, 450)]
                {
                    let sync = |reader: &AsyncSSTableReader<CountedValue>| -> Scan {
                        reader
                            .prefix_scan_values_sync(
                                prefix,
                                None,
                                ending(filter),
                                max_results,
                                budget,
                                accepts(filter),
                            )
                            .map_err(|error| (error.kind(), error.to_string()))
                    };
                    let expected = sync(&local);
                    let case = (String::from_utf8_lossy(prefix), filter, max_results, budget);
                    // Miss, hit (records offsets), then indexed through both paths.
                    for pass in 0..4 {
                        let actual = if pass % 2 == 0 {
                            shared
                                .prefix_scan_values(
                                    prefix,
                                    None,
                                    ending(filter),
                                    max_results,
                                    budget,
                                    accepts(filter),
                                )
                                .await
                                .map_err(|error| (error.kind(), error.to_string()))
                        } else {
                            sync(&shared)
                        };
                        assert_eq!(actual, expected, "{case:?} pass {pass}");
                    }
                }
            }
        }

        // Every value of an indexed block is skipped without being parsed.
        take_value_calls();
        let (all, _) = shared
            .prefix_scan_values_sync(b"k", None, None, usize::MAX, usize::MAX, accepts(1))
            .unwrap();
        assert_eq!(all.len(), 12);
        assert_eq!(take_value_calls(), (12, 0));

        // Indexed blocks are charged exactly, and their offsets locate every entry.
        let (mut charged, mut indexed) = (0, 0);
        for block_idx in 0..shared.block_index.len() {
            let offset = shared.block_index.addr(block_idx).await.unwrap().offset;
            let Some(block) = shared.cache.get(offset) else {
                continue;
            };
            charged += crate::structures::block_cache::RetainedBytes::retained_bytes(&*block);
            let Some(starts) = block.entry_starts() else {
                continue;
            };
            indexed += 1;
            let entries = BlockParts::split(&block).unwrap().entries;
            let (mut reader, mut key) = (entries, Vec::new());
            for &start in starts {
                assert_eq!(usize::from(start), entries.len() - reader.len());
                if !reader.is_empty() {
                    decode_block_entry::<CountedValue>(&mut reader, &mut key).unwrap();
                }
            }
            assert!(reader.is_empty());
        }
        assert_eq!(indexed, shared.block_index.len());
        assert_eq!(cache.total_bytes(), charged);
        assert_eq!(shared.cached_bytes(), charged);
        assert_eq!(shared.stats().scan_index_bypasses, 0);
    }

    #[cfg(feature = "native")]
    #[tokio::test]
    async fn presized_bloom_needs_no_per_key_buffer_and_folds_to_canonical_bytes() {
        let keys: Vec<Vec<u8>> = (0..5_000u32)
            .map(|i| format!("key{i:06}").into_bytes())
            .collect();
        let write = |bloom_sizing| {
            let config = SSTableWriterConfig {
                bloom_sizing,
                ..SSTableWriterConfig::default()
            };
            let mut writer = SSTableWriter::<_, u64>::with_config(Vec::new(), config);
            for (i, key) in keys.iter().enumerate() {
                writer.insert(key, &(i as u64)).unwrap();
            }
            assert_eq!(
                matches!(writer.bloom, BloomBuild::Buffered(ref hashes) if !hashes.is_empty()),
                !matches!(bloom_sizing, BloomSizing::PowerOfTwo { bound: Some(_) }),
                "only a bounded writer avoids buffering hashes"
            );
            writer.finish().unwrap()
        };
        let power_of_two = |bound| BloomSizing::PowerOfTwo { bound };
        // Any bound, or none, yields the same power-of-two filter: rewrite
        // pipelines write identical bytes however their bound was derived.
        let folded = write(power_of_two(None));
        for bound in [keys.len(), keys.len() + 1, keys.len() * 3, keys.len() * 40] {
            assert_eq!(write(power_of_two(Some(bound))), folded, "bound {bound}");
        }
        assert_ne!(
            write(BloomSizing::Exact),
            folded,
            "default writers keep the exact size"
        );
        // An exceeded bound keeps lookups exact (a bloom only adds false
        // positives).
        for bound in [keys.len() * 3, keys.len() / 10] {
            let bytes = write(power_of_two(Some(bound)));
            let reader =
                AsyncSSTableReader::<u64>::open(FileHandle::from_bytes(OwnedBytes::new(bytes)), 64)
                    .await
                    .unwrap();
            for (i, key) in keys.iter().enumerate().step_by(37) {
                assert_eq!(reader.get(key).await.unwrap(), Some(i as u64));
            }
            assert_eq!(reader.get(b"key999999x").await.unwrap(), None);
            assert!(reader.stats().has_bloom_filter);
        }
    }
}
