//! Remote SD02 directories keep only cumulative ends at open. The native
//! store, SD01 and each verified SD02 leaf use one block decoder.
use super::{BlockDirectory, FileHandle, StoreBlockIndex};
use crate::directories::OwnedBytes;
use byteorder::{LittleEndian, ReadBytesExt};
use sha2::{Digest, Sha256};
use std::io::{self, Write};

const BLOCKS: usize = 512;
const HEADER: usize = 40;
const ROW: usize = 32;
const MAX_ROOT: usize = 32 << 20;

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid store directory")
}

fn digest(data: &[u8]) -> [u8; 16] {
    Sha256::digest(data)[..16].try_into().unwrap()
}

pub(super) enum StoreIndex {
    Resident(BlockDirectory),
    Paged(Paged),
}

impl StoreIndex {
    pub(super) async fn open(
        native: FileHandle,
        compact: Option<FileHandle>,
        segment: u128,
        docs: u32,
        data_end: u64,
    ) -> io::Result<Self> {
        let size = native.len().checked_sub(4).ok_or_else(invalid)?;
        let count = usize::try_from(size / 20).map_err(|_| invalid())?;
        if size % 20 != 0 || count > docs as usize {
            return Err(invalid());
        }
        let packed = compact.is_some();
        let bytes = if let Some(handle) = compact {
            let root = HEADER + ROW * count.div_ceil(BLOCKS);
            let n = count as u64;
            if !(24 + n * 2..=root as u64 + n * 10).contains(&handle.len()) {
                return Err(invalid());
            }
            // Small directories always use SD01. For large directories a
            // single read covers the entire SD02 routing table.
            if count > BLOCKS {
                if root > MAX_ROOT {
                    return Err(invalid());
                }
                let prefix = handle.read_bytes_range(0..root as u64).await?;
                if &prefix[..4] == b"SD02" {
                    if prefix[4..20] != segment.to_le_bytes()
                        || prefix[20..24] != (count as u32).to_le_bytes()
                        || prefix[24..HEADER] != digest(&prefix[HEADER..])
                    {
                        return Err(invalid());
                    }
                    let index = Paged {
                        payload: handle.slice(root as u64..handle.len()),
                        rows: prefix.slice(HEADER..root),
                        count,
                    };
                    index.validate(docs, data_end)?;
                    return Ok(Self::Paged(index));
                }
                if &prefix[..4] != b"SD01" {
                    return Err(invalid());
                }
            }
            if handle.len() > 24 + n * 10 {
                return Err(invalid());
            }
            handle.read_bytes().await?
        } else {
            native.read_bytes().await?
        };
        let mut reader = bytes.as_slice();
        if packed
            && (reader.read_u32::<LittleEndian>()? != u32::from_le_bytes(*b"SD01")
                || reader.read_u128::<LittleEndian>()? != segment)
        {
            return Err(invalid());
        }
        if reader.read_u32::<LittleEndian>()? as usize != count {
            return Err(invalid());
        }
        Ok(Self::Resident(BlockDirectory::decode(
            reader,
            count,
            packed,
            (0, 0),
            (docs, data_end),
        )?))
    }

    /// Maintenance requires a complete directory. Open the ordinary store
    /// without the remote metadata option for merging or re-export.
    pub(super) fn resident(&self) -> io::Result<&BlockDirectory> {
        match self {
            Self::Resident(index) => Ok(index),
            Self::Paged(_) => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "open the native store for whole-directory operations",
            )),
        }
    }
}

impl BlockDirectory {
    fn decode(
        mut reader: &[u8],
        count: usize,
        packed: bool,
        base: (u32, u64),
        end: (u32, u64),
    ) -> io::Result<Self> {
        let mut index = Self {
            base,
            ..Self::default()
        };
        index.docs.try_reserve_exact(count).map_err(|_| invalid())?;
        index
            .offsets
            .try_reserve_exact(count)
            .map_err(|_| invalid())?;
        let (mut doc, mut offset) = base;
        for _ in 0..count {
            let (length, rows) = if packed {
                let mut next = || -> io::Result<u32> {
                    let before = reader.len();
                    let n = crate::structures::read_vint(&mut reader)?;
                    if before - reader.len() > 5 {
                        return Err(invalid());
                    }
                    u32::try_from(n).map_err(|_| invalid())
                };
                (next()?, next()?)
            } else {
                if reader.read_u32::<LittleEndian>()? != doc
                    || reader.read_u64::<LittleEndian>()? != offset
                {
                    return Err(invalid());
                }
                (
                    reader.read_u32::<LittleEndian>()?,
                    reader.read_u32::<LittleEndian>()?,
                )
            };
            if length == 0 || rows == 0 {
                return Err(invalid());
            }
            doc = doc.checked_add(rows).ok_or_else(invalid)?;
            offset = offset.checked_add(length.into()).ok_or_else(invalid)?;
            index.docs.push(doc);
            index.offsets.push(offset);
        }
        if !reader.is_empty() || (doc, offset) != end {
            return Err(invalid());
        }
        Ok(index)
    }

    pub(super) fn find(&self, doc: u32) -> io::Result<StoreBlockIndex> {
        let i = self.docs.partition_point(|&end| end <= doc);
        if doc < self.base.0 || i == self.docs.len() {
            return Err(invalid());
        }
        Ok(self.block(i))
    }

    fn encode(&self, range: std::ops::Range<usize>, mut out: impl Write) -> io::Result<()> {
        for i in range {
            let block = self.block(i);
            crate::structures::write_vint(&mut out, u64::from(block.length))?;
            crate::structures::write_vint(&mut out, u64::from(block.num_docs))?;
        }
        Ok(())
    }

    pub(super) fn write(&self, segment: u128, paged: bool, mut out: impl Write) -> io::Result<()> {
        let count = self.docs.len();
        let paged = paged && count > BLOCKS;
        out.write_all(if paged { b"SD02" } else { b"SD01" })?;
        out.write_all(&segment.to_le_bytes())?;
        out.write_all(&(count as u32).to_le_bytes())?;
        if paged {
            let size = ROW * count.div_ceil(BLOCKS);
            if HEADER + size > MAX_ROOT {
                return Err(invalid());
            }
            let mut rows = Vec::with_capacity(size);
            let mut leaf = Vec::with_capacity(BLOCKS * 10);
            let mut offset = 0u32;
            for start in (0..count).step_by(BLOCKS) {
                let end = (start + BLOCKS).min(count);
                leaf.clear();
                self.encode(start..end, &mut leaf)?;
                offset = offset.checked_add(leaf.len() as u32).ok_or_else(invalid)?;
                rows.extend_from_slice(&self.docs[end - 1].to_le_bytes());
                rows.extend_from_slice(&self.offsets[end - 1].to_le_bytes());
                rows.extend_from_slice(&offset.to_le_bytes());
                rows.extend_from_slice(&digest(&leaf));
            }
            out.write_all(&digest(&rows))?;
            out.write_all(&rows)?;
        }
        self.encode(0..count, out)
    }
}

#[derive(Default)]
struct End {
    doc: u32,
    offset: u64,
    pos: u32,
}

pub(super) struct Paged {
    rows: OwnedBytes,
    payload: FileHandle,
    count: usize,
}

impl Paged {
    fn rows(&self) -> &[[u8; ROW]] {
        self.rows.as_slice().as_chunks::<ROW>().0
    }

    fn boundary(&self, i: usize) -> End {
        if i == 0 {
            return End::default();
        }
        let row = &self.rows()[i - 1];
        End {
            doc: u32::from_le_bytes(row[..4].try_into().unwrap()),
            offset: u64::from_le_bytes(row[4..12].try_into().unwrap()),
            pos: u32::from_le_bytes(row[12..16].try_into().unwrap()),
        }
    }

    fn blocks(&self, i: usize) -> usize {
        BLOCKS.min(self.count - i * BLOCKS)
    }

    fn validate(&self, docs: u32, data_end: u64) -> io::Result<()> {
        let mut prev = End::default();
        for i in 0..self.rows().len() {
            let end = self.boundary(i + 1);
            let n = self.blocks(i) as u32;
            if end.doc.checked_sub(prev.doc).is_none_or(|d| d < n)
                || end
                    .offset
                    .checked_sub(prev.offset)
                    .is_none_or(|d| d < u64::from(n))
                || end
                    .pos
                    .checked_sub(prev.pos)
                    .is_none_or(|d| !(2 * n..=10 * n).contains(&d))
            {
                return Err(invalid());
            }
            prev = end;
        }
        if (prev.doc, prev.offset, u64::from(prev.pos)) != (docs, data_end, self.payload.len()) {
            return Err(invalid());
        }
        Ok(())
    }

    fn locate(&self, doc: u32) -> io::Result<usize> {
        let i = self
            .rows()
            .partition_point(|r| u32::from_le_bytes(r[..4].try_into().unwrap()) <= doc);
        (i < self.rows().len()).then_some(i).ok_or_else(invalid)
    }

    fn range(&self, i: usize) -> std::ops::Range<u64> {
        u64::from(self.boundary(i).pos)..u64::from(self.boundary(i + 1).pos)
    }

    fn decode(&self, i: usize, raw: &[u8]) -> io::Result<BlockDirectory> {
        if self.rows()[i][16..] != digest(raw) {
            return Err(invalid());
        }
        let start = self.boundary(i);
        let end = self.boundary(i + 1);
        BlockDirectory::decode(
            raw,
            self.blocks(i),
            true,
            (start.doc, start.offset),
            (end.doc, end.offset),
        )
    }

    pub(super) async fn find(&self, doc: u32) -> io::Result<StoreBlockIndex> {
        let i = self.locate(doc)?;
        let raw = self.payload.read_bytes_range(self.range(i)).await?;
        self.decode(i, &raw)?.find(doc)
    }

    /// At most 32 input addresses, one bounded read per distinct leaf.
    pub(super) async fn resolve(&self, docs: &[u32]) -> io::Result<Vec<StoreBlockIndex>> {
        let mut groups = docs
            .iter()
            .map(|&doc| Ok((self.locate(doc)?, doc)))
            .collect::<io::Result<Vec<_>>>()?;
        groups.sort_unstable();
        let mut leaves = groups.iter().map(|&(i, _)| i).collect::<Vec<_>>();
        leaves.dedup();
        let ranges: Vec<_> = leaves.iter().map(|&i| self.range(i)).collect();
        let bytes = self.payload.read_bytes_ranges(&ranges).await?;
        let mut entries = Vec::with_capacity(docs.len());
        for ((i, raw), group) in leaves
            .into_iter()
            .zip(bytes)
            .zip(groups.chunk_by(|a, b| a.0 == b.0))
        {
            let leaf = self.decode(i, &raw)?;
            for &(_, doc) in group {
                entries.push(leaf.find(doc)?);
            }
        }
        entries.dedup_by_key(|entry| entry.first_doc_id);
        Ok(entries)
    }
}
