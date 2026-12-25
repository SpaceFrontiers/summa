//! Vectors that only MaxSim reads, in one to four bits a dimension.
//!
//! The vectors of one late-interaction document point much the same way, and
//! what they share does not tell documents apart. Each document therefore
//! keeps the mean of its vectors once, and each vector only how it differs
//! from it: a code of a few bits a dimension and two factors. A decoded vector
//! is `direction * mean + spread * (code - half)`, at unit length. Nothing is
//! trained, so segments merge by copying bytes.
//!
//! ```text
//! [magic u32][dim u32][bits u32][documents u32]
//! [document: mean dim × i8, factors n × (direction u16, spread f16), codes n × ⌈dim × bits / 8⌉]...
//! [document id u32, vectors up to and including this document u32]...
//! ```
//!
//! Quality and sizes: `docs/maxsim-reranking.md`.

use std::io;
use std::ops::Range;

use crate::directories::{FileHandle, OwnedBytes};
use crate::structures::simd;

#[cfg(any(feature = "native", feature = "wasm"))]
mod write;
#[cfg(any(feature = "native", feature = "wasm"))]
pub(crate) use write::*;

const MAGIC: u32 = 0x3143_534D; // "MSC1"
const HEADER_BYTES: usize = 16;
const FACTOR_BYTES: usize = 4;
/// Document ID and end of its vectors.
const ENTRY_BYTES: usize = 8;
const MEAN_SCALE: f32 = 127.0;
/// `direction` of a stored 1.0. Decoded vectors are close to unit length
/// before it is applied, so it stays near 1.
const DIRECTION_SCALE: f32 = 32768.0;

fn invalid(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.into())
}

/// Sizes and codes of one field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Codec {
    pub dim: usize,
    pub bits: u8,
}

impl Codec {
    pub fn new(dim: usize, bits: u8) -> io::Result<Self> {
        if dim == 0 || u32::try_from(dim).is_err() || !matches!(bits, 1 | 2 | 4) {
            return Err(invalid(format!(
                "MaxSim codes of {bits} bits and dimension {dim} are not supported"
            )));
        }
        Ok(Self { dim, bits })
    }

    fn code_bytes(self) -> usize {
        (self.dim * usize::from(self.bits)).div_ceil(8)
    }

    /// Stored bytes a vector adds to its document.
    pub fn vector_bytes(self) -> usize {
        FACTOR_BYTES + self.code_bytes()
    }

    /// The code of zero, half way between the middle two.
    pub fn half(self) -> f32 {
        ((1u32 << self.bits) - 1) as f32 / 2.0
    }

    /// Stored bytes of `vectors` vectors in `documents` documents.
    fn payload_bytes(self, documents: usize, vectors: usize) -> Option<usize> {
        let means = documents.checked_mul(self.dim)?;
        vectors
            .checked_mul(self.vector_bytes())?
            .checked_add(means)?
            .checked_add(HEADER_BYTES)
    }
}

/// The codes in every byte, for `N` codes a byte.
const fn unpacked<const N: usize>() -> [[u8; N]; 256] {
    let bits = 8 / N;
    let mut table = [[0; N]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut at = 0;
        while at < N {
            table[byte][at] = (byte >> (at * bits)) as u8 & ((1 << bits) - 1) as u8;
            at += 1;
        }
        byte += 1;
    }
    table
}

static ONE_BIT: [[u8; 8]; 256] = unpacked();
static TWO_BITS: [[u8; 4]; 256] = unpacked();
static FOUR_BITS: [[u8; 2]; 256] = unpacked();

/// One vector's codes, a byte each.
fn unpack<const N: usize>(table: &[[u8; N]; 256], packed: &[u8], out: &mut [u8]) {
    let (whole, rest) = out.as_chunks_mut::<N>();
    for (codes, byte) in whole.iter_mut().zip(packed) {
        *codes = table[usize::from(*byte)];
    }
    if let (false, Some(last)) = (rest.is_empty(), packed.get(whole.len())) {
        rest.copy_from_slice(&table[usize::from(*last)][..rest.len()]);
    }
}

/// The stored vectors of one document.
pub(crate) struct Block<'a> {
    codec: Codec,
    mean: &'a [u8],
    factors: &'a [[u8; FACTOR_BYTES]],
    codes: &'a [u8],
}

/// What turns codes into numbers: see the module's description.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Factors {
    pub direction: f32,
    pub spread: f32,
}

impl<'a> Block<'a> {
    pub fn new(codec: Codec, bytes: &'a [u8], count: usize) -> io::Result<Self> {
        let expected = count
            .checked_mul(codec.vector_bytes())
            .and_then(|bytes| bytes.checked_add(codec.dim));
        if expected != Some(bytes.len()) {
            return Err(invalid(format!(
                "MaxSim codes of {count} vectors take {} bytes",
                bytes.len()
            )));
        }
        let (mean, bytes) = bytes.split_at(codec.dim);
        let (factors, codes) = bytes.split_at(count * FACTOR_BYTES);
        Ok(Self {
            codec,
            mean,
            factors: factors.as_chunks().0,
            codes,
        })
    }

    pub fn len(&self) -> usize {
        self.factors.len()
    }

    pub fn mean_into(&self, out: &mut Vec<f32>) {
        out.clear();
        out.extend(
            self.mean
                .iter()
                .map(|byte| f32::from(byte.cast_signed()) / MEAN_SCALE),
        );
    }

    pub fn factors(&self, at: usize) -> Factors {
        let [a, b, c, d] = self.factors[at];
        Factors {
            direction: f32::from(u16::from_le_bytes([a, b])) / DIRECTION_SCALE,
            spread: simd::f16_to_f32(u16::from_le_bytes([c, d])),
        }
    }

    /// The codes of the vectors in `range`, a byte each, one vector after
    /// another.
    pub fn codes_into(&self, range: Range<usize>, out: &mut Vec<u8>) {
        let (dim, width) = (self.codec.dim, self.codec.code_bytes());
        out.resize(range.len() * dim, 0);
        let packed = self.codes[range.start * width..range.end * width].chunks_exact(width);
        for (packed, out) in packed.zip(out.chunks_exact_mut(dim)) {
            match self.codec.bits {
                1 => unpack(&ONE_BIT, packed, out),
                2 => unpack(&TWO_BITS, packed, out),
                _ => unpack(&FOUR_BITS, packed, out),
            }
        }
    }

    pub fn vectors(&self) -> Vec<Vec<f32>> {
        let (mut mean, mut codes) = (Vec::new(), Vec::new());
        self.mean_into(&mut mean);
        self.codes_into(0..self.len(), &mut codes);
        let half = self.codec.half();
        codes
            .chunks_exact(self.codec.dim)
            .enumerate()
            .map(|(at, codes)| {
                let Factors { direction, spread } = self.factors(at);
                let values = codes.iter().zip(&mean);
                values
                    .map(|(&code, mean)| direction * mean + spread * (f32::from(code) - half))
                    .collect()
            })
            .collect()
    }
}

/// Where one document's vectors are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DocumentVectors {
    pub doc_id: u32,
    pub count: usize,
    /// Of the block in the field's file region.
    start: u64,
    end: u64,
}

impl DocumentVectors {
    pub fn byte_len(&self) -> usize {
        (self.end - self.start) as usize
    }
}

/// One segment's vectors of a `maxsim` field. The blocks stay in the file;
/// the document table is a view of it too.
#[derive(Debug, Clone)]
pub struct MaxSimCodes {
    codec: Codec,
    num_vectors: usize,
    documents: OwnedBytes,
    handle: FileHandle,
}

impl MaxSimCodes {
    pub(crate) async fn open(handle: FileHandle, total_docs: u32) -> io::Result<Self> {
        let size = handle.len();
        if size < HEADER_BYTES as u64 {
            return Err(invalid("MaxSim codes are shorter than their header"));
        }
        let header = handle.read_bytes_range(0..HEADER_BYTES as u64).await?;
        let &[magic, dim, bits, documents] = header.as_slice().as_chunks::<4>().0 else {
            return Err(invalid("truncated MaxSim header"));
        };
        if u32::from_le_bytes(magic) != MAGIC {
            return Err(invalid("invalid MaxSim magic"));
        }
        let bits = u8::try_from(u32::from_le_bytes(bits))
            .map_err(|_| invalid("invalid MaxSim code width"))?;
        let codec = Codec::new(u32::from_le_bytes(dim) as usize, bits)?;
        let documents = u32::from_le_bytes(documents) as usize;
        let table_start = size
            .checked_sub(documents as u64 * ENTRY_BYTES as u64)
            .filter(|start| *start >= HEADER_BYTES as u64)
            .ok_or_else(|| invalid("MaxSim document table exceeds its region"))?;
        let table = handle.read_bytes_range(table_start..size).await?;
        let mut previous = None;
        for entry in table.as_slice().as_chunks::<ENTRY_BYTES>().0 {
            let (doc, end) = read_entry(entry);
            let after = previous.is_none_or(|(before, start)| doc > before && end > start);
            if !after || end == 0 || doc >= total_docs {
                return Err(invalid(format!(
                    "MaxSim document table holds document {doc} up to vector {end} after {previous:?}"
                )));
            }
            previous = Some((doc, end));
        }
        let num_vectors = previous.map_or(0, |(_, end)| end as usize);
        let expected = codec
            .payload_bytes(documents, num_vectors)
            .map(|bytes| bytes as u64);
        if expected != Some(table_start) || table.len() != documents * ENTRY_BYTES {
            return Err(invalid(format!(
                "MaxSim codes of {num_vectors} vectors in {documents} documents take {size} bytes"
            )));
        }
        Ok(Self {
            codec,
            num_vectors,
            documents: table,
            handle,
        })
    }

    pub(crate) fn codec(&self) -> Codec {
        self.codec
    }

    pub fn dim(&self) -> usize {
        self.codec.dim
    }

    /// Bits a dimension.
    pub fn bits(&self) -> u8 {
        self.codec.bits
    }

    pub fn num_vectors(&self) -> usize {
        self.num_vectors
    }

    /// Documents that have vectors.
    pub fn num_docs(&self) -> usize {
        self.documents.len() / ENTRY_BYTES
    }

    /// Bytes of the whole field in the segment's file.
    pub fn byte_size(&self) -> u64 {
        self.handle.len()
    }

    fn entry(&self, at: usize) -> (u32, u32) {
        read_entry(&self.documents.as_slice().as_chunks().0[at])
    }

    /// The `at`-th document that has vectors.
    pub(crate) fn document(&self, at: usize) -> DocumentVectors {
        let (doc_id, end) = self.entry(at);
        let first = at.checked_sub(1).map_or(0, |before| self.entry(before).1);
        // `open` checked that the region holds all of this.
        let offset = |documents: usize, vectors: u32| {
            (HEADER_BYTES + documents * self.codec.dim) as u64
                + u64::from(vectors) * self.codec.vector_bytes() as u64
        };
        DocumentVectors {
            doc_id,
            count: (end - first) as usize,
            start: offset(at, first),
            end: offset(at + 1, end),
        }
    }

    pub(crate) fn find(&self, doc_id: u32) -> Option<DocumentVectors> {
        let entries = self.documents.as_slice().as_chunks::<ENTRY_BYTES>().0;
        let at = entries.binary_search_by_key(&doc_id, |entry| read_entry(entry).0);
        at.ok().map(|at| self.document(at))
    }

    /// The document's block, for [`Block::new`].
    pub(crate) async fn read(&self, document: &DocumentVectors) -> io::Result<OwnedBytes> {
        let bytes = self
            .handle
            .read_bytes_range(document.start..document.end)
            .await?;
        if bytes.len() != document.byte_len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated read of MaxSim codes",
            ));
        }
        Ok(bytes)
    }

    /// Asks for the pages of documents about to be read.
    #[cfg(feature = "native")]
    pub(crate) fn prefetch(&self, documents: &[DocumentVectors]) {
        for document in documents {
            self.handle
                .madvise_range(document.start..document.end, libc::MADV_WILLNEED);
        }
    }

    /// Candidates are scattered: reading ahead would only push out pages that
    /// are used.
    #[cfg(feature = "native")]
    pub(crate) fn advise_random_access(&self) {
        let end = self.handle.len() - self.documents.len() as u64;
        self.handle.madvise_range(0..end, libc::MADV_RANDOM);
    }

    #[cfg(feature = "native")]
    pub(crate) fn pin_documents(
        &mut self,
        mode: crate::segment::pin::PinMode,
        remaining: &mut u64,
        report: &mut crate::segment::pin::PinReport,
    ) {
        crate::segment::pin::pin_section(
            &mut self.documents,
            "maxsim documents",
            mode,
            remaining,
            report,
        );
    }

    /// The document's vectors as they decode: close to the ones given.
    pub async fn vectors(&self, doc_id: u32) -> io::Result<Vec<Vec<f32>>> {
        let Some(document) = self.find(doc_id) else {
            return Ok(Vec::new());
        };
        let bytes = self.read(&document).await?;
        Ok(Block::new(self.codec, bytes.as_slice(), document.count)?.vectors())
    }
}

fn read_entry(entry: &[u8; ENTRY_BYTES]) -> (u32, u32) {
    let [a, b, c, d, e, f, g, h] = *entry;
    (
        u32::from_le_bytes([a, b, c, d]),
        u32::from_le_bytes([e, f, g, h]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unit vectors around a common direction, as late models give them.
    fn vectors(dim: usize, count: usize, spread: f32) -> Vec<f32> {
        let mut state = 11u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let common: Vec<f32> = (0..dim).map(|_| next()).collect();
        (0..count)
            .flat_map(|_| {
                let vector: Vec<f32> = common.iter().map(|c| c + spread * next()).collect();
                let length = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
                vector.into_iter().map(move |v| v / length)
            })
            .collect()
    }

    fn decoded(codec: Codec, vectors: &[f32]) -> Vec<Vec<f32>> {
        let mut block = Vec::new();
        codec.encode(vectors, &mut EncodeBuffers::default(), &mut block);
        let count = vectors.len() / codec.dim;
        Block::new(codec, &block, count).unwrap().vectors()
    }

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(a, b)| a * b).sum()
    }

    #[test]
    fn codes_come_back_from_any_width_and_length() {
        for (bits, dim) in [
            (1, 1),
            (1, 13),
            (1, 128),
            (2, 3),
            (2, 128),
            (4, 7),
            (4, 128),
        ] {
            let codes: Vec<u8> = (0..dim).map(|at| (at * 7 % (1 << bits)) as u8).collect();
            let mut packed = Vec::new();
            pack(&codes, bits, &mut packed);
            let codec = Codec::new(dim, bits).unwrap();
            assert_eq!(packed.len(), codec.code_bytes());
            let mut block = vec![0; dim + FACTOR_BYTES];
            block.extend(packed);
            let mut read = Vec::new();
            Block::new(codec, &block, 1)
                .unwrap()
                .codes_into(0..1, &mut read);
            assert_eq!(read, codes, "{bits} bits, dimension {dim}");
        }
    }

    #[test]
    fn decoded_vectors_have_unit_length_and_come_closer_with_more_bits() {
        let given = vectors(128, 40, 0.5);
        let mut errors = Vec::new();
        for bits in [1, 2, 4] {
            let decoded = decoded(Codec::new(128, bits).unwrap(), &given);
            let mut error = 0.0;
            for (decoded, given) in decoded.iter().zip(given.chunks_exact(128)) {
                assert!((dot(decoded, decoded) - 1.0).abs() < 2e-3);
                error += 1.0 - dot(decoded, given);
            }
            errors.push(error / 40.0);
        }
        assert!(errors[0] < 0.04, "{errors:?}");
        assert!(errors[1] < errors[0] / 3.0, "{errors:?}");
        assert!(errors[2] < errors[1] / 3.0, "{errors:?}");
    }

    #[test]
    fn lengths_are_dropped_and_zero_and_single_vectors_survive() {
        let codec = Codec::new(16, 2).unwrap();
        let given = vectors(16, 3, 1.0);
        let longer: Vec<f32> = given.iter().map(|value| value * 7.5).collect();
        assert_eq!(decoded(codec, &given).len(), 3);
        for (a, b) in decoded(codec, &given).iter().zip(decoded(codec, &longer)) {
            assert!(dot(a, &b) > 0.999);
        }
        let mut with_zero = given.clone();
        with_zero[16..32].fill(0.0);
        assert_eq!(decoded(codec, &with_zero)[1], [0.0; 16]);
        assert_eq!(decoded(codec, &[0.0; 16]), [[0.0; 16]]);
        // Its mean is all there is to one vector.
        assert!(dot(&decoded(codec, &given[..16])[0], &given[..16]) > 0.999);
    }

    #[test]
    fn unsupported_shapes_and_wrong_lengths_are_refused() {
        assert!(Codec::new(0, 2).is_err());
        assert!(Codec::new(8, 3).is_err());
        let codec = Codec::new(8, 2).unwrap();
        assert!(Block::new(codec, &[0; 13], 1).is_err());
        assert!(write_encoded(codec, &[0.0; 9], &[(0, 0)], &mut Vec::new()).is_err());
    }

    async fn open(bytes: Vec<u8>, total_docs: u32) -> io::Result<MaxSimCodes> {
        MaxSimCodes::open(FileHandle::from_bytes(OwnedBytes::new(bytes)), total_docs).await
    }

    #[tokio::test]
    async fn documents_are_found_and_damaged_files_are_refused() {
        let codec = Codec::new(8, 2).unwrap();
        let given = vectors(8, 4, 1.0);
        let rows = [(2, 0), (5, 0), (5, 1), (9, 0)];
        let mut bytes = Vec::new();
        let written = write_encoded(codec, &given, &rows, &mut bytes).unwrap();
        assert_eq!(written, bytes.len() as u64);

        let codes = open(bytes.clone(), 10).await.unwrap();
        assert_eq!((codes.num_docs(), codes.num_vectors()), (3, 4));
        assert_eq!(codes.find(5).unwrap().count, 2);
        assert!(codes.find(3).is_none());
        assert_eq!(
            codes.vectors(5).await.unwrap(),
            decoded(codec, &given[8..24])
        );

        assert!(open(bytes.clone(), 9).await.is_err(), "document 9 of 9");
        assert!(open(bytes[1..].to_vec(), 10).await.is_err());
        assert!(open(bytes[..bytes.len() - 1].to_vec(), 10).await.is_err());
        let mut unsorted = bytes.clone();
        let table = bytes.len() - 3 * ENTRY_BYTES;
        unsorted[table] = 7;
        assert!(open(unsorted, 10).await.is_err());
    }
}
