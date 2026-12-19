//! STB6 uses STB5 data blocks and independent, bounded groups of fences.
//! An ordinary lookup needs only the root, one group and one data block.
use super::super::sstable_index::PageBounds;
use super::{BlockAddr, BlockIndex, FileHandle, MmapBlockIndex, OwnedBytes};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use std::{
    io::{self, Write},
    sync::Arc,
};

pub(super) const MAGIC: u32 = 0x53544236;
pub(super) const WIDTH: usize = 128;
const ROOT_LIMIT: usize = 16 << 20;
const PAGE_LIMIT: usize = 64 << 10;
const KEY_LIMIT: usize = 4096;

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "invalid paged SSTable directory",
    )
}

fn digest(bytes: &[u8]) -> [u8; 16] {
    Sha256::digest(bytes)[..16].try_into().unwrap()
}

/// Stream the groups before the small root. Data offsets inside each group
/// start at zero so the existing bitpacked address codec needs no wide deltas.
pub(super) fn write(
    mut out: impl Write,
    entries: &[(Vec<u8>, BlockAddr)],
    data_end: u64,
) -> io::Result<(u64, u64)> {
    let mut pos = data_end;
    let mut root = Vec::new();
    root.write_u32::<LittleEndian>(entries.len().try_into().map_err(|_| invalid())?)?;
    for group in entries.chunks(WIDTH) {
        let (key, base) = &group[0];
        let mut local = Vec::with_capacity(group.len());
        let mut total = 0;
        for (k, addr) in group {
            if k.len() > KEY_LIMIT || total + k.len() > PAGE_LIMIT {
                return Err(invalid());
            }
            total += k.len();
            local.push((
                k.clone(),
                BlockAddr {
                    offset: addr.offset.checked_sub(base.offset).ok_or_else(invalid)?,
                    length: addr.length,
                },
            ));
        }
        let page = MmapBlockIndex::build(&local)?;
        if page.len() > PAGE_LIMIT || root.len() + 36 + key.len() + 16 > ROOT_LIMIT {
            return Err(invalid());
        }
        out.write_all(&page)?;
        pos = pos.checked_add(page.len() as u64).ok_or_else(invalid)?;
        root.write_u32::<LittleEndian>(key.len() as u32)?;
        root.extend_from_slice(key);
        root.write_u64::<LittleEndian>(base.offset)?;
        root.write_u64::<LittleEndian>(pos)?;
        root.extend_from_slice(&digest(&page));
    }
    out.write_all(&root)?;
    out.write_all(&digest(&root))?;
    Ok((
        pos,
        pos.checked_add(root.len() as u64 + 16)
            .ok_or_else(invalid)?,
    ))
}

pub(super) enum Routing {
    Flat(BlockIndex),
    Paged(Box<Pages>),
}

struct Fence {
    key: std::ops::Range<usize>,
    base: u64,
    end: u64,
    digest: [u8; 16],
}

pub(super) struct Pages {
    file: FileHandle,
    root: OwnedBytes,
    fences: Vec<Fence>,
    count: usize,
    data_end: u64,
    // Keep only the current page for sequential scans. Other encoded
    // ranges are evictable in the directory's ordinary slice cache.
    current: Mutex<Option<(usize, Arc<MmapBlockIndex>)>>,
}

impl Pages {
    fn key(&self, i: usize) -> &[u8] {
        &self.root[self.fences[i].key.clone()]
    }

    async fn page(&self, i: usize) -> io::Result<Arc<MmapBlockIndex>> {
        if let Some((cached, page)) = &*self.current.lock()
            && *cached == i
        {
            return Ok(page.clone());
        }
        let f = self.fences.get(i).ok_or_else(invalid)?;
        let start = if i == 0 {
            self.data_end
        } else {
            self.fences[i - 1].end
        };
        let bytes = self.file.read_bytes_range(start..f.end).await?;
        let n = WIDTH.min(self.count - i * WIDTH);
        if digest(&bytes) != f.digest
            || bytes.len() < 10
            || bytes[..4] != (n as u32).to_le_bytes()
            || bytes[4..8] != bytes[..4]
        {
            return Err(invalid());
        }
        let next = self.fences.get(i + 1);
        let page = MmapBlockIndex::load_bounded(
            bytes,
            Some(PageBounds {
                first: self.key(i),
                upper: next.map(|_| self.key(i + 1)),
                max_key_bytes: KEY_LIMIT,
            }),
        )?;
        let mut pos = 0u64;
        for j in 0..n {
            let addr = page.get_addr(j).ok_or_else(invalid)?;
            if addr.offset != pos || addr.length == 0 {
                return Err(invalid());
            }
            pos += u64::from(addr.length);
        }
        if f.base.checked_add(pos) != Some(next.map_or(self.data_end, |row| row.base)) {
            return Err(invalid());
        }
        let page = Arc::new(page);
        *self.current.lock() = Some((i, page.clone()));
        Ok(page)
    }

    fn address(&self, i: usize, page: &MmapBlockIndex, j: usize) -> io::Result<BlockAddr> {
        let mut addr = page.get_addr(j).ok_or_else(invalid)?;
        addr.offset += self.fences[i].base;
        Ok(addr)
    }
}

impl Routing {
    pub(super) async fn open(
        file: &FileHandle,
        data_end: u64,
        start: u64,
        end: u64,
        terms: u64,
    ) -> io::Result<Self> {
        if start <= data_end || end <= start || !(20..=ROOT_LIMIT as u64).contains(&(end - start)) {
            return Err(invalid());
        }
        let root = file.read_bytes_range(start..end).await?;
        let (rows, sum) = root.split_at(root.len() - 16);
        if digest(rows) != sum {
            return Err(invalid());
        }
        let mut reader = rows;
        let count = reader.read_u32::<LittleEndian>()? as usize;
        if count <= WIDTH || count as u64 > terms || count.div_ceil(WIDTH) > reader.len() / 36 {
            return Err(invalid());
        }
        let mut fences: Vec<Fence> = Vec::with_capacity(count.div_ceil(WIDTH));
        let mut prev = data_end;
        for _ in 0..count.div_ceil(WIDTH) {
            let len = reader.read_u32::<LittleEndian>()? as usize;
            if len > KEY_LIMIT || len > reader.len() {
                return Err(invalid());
            }
            let offset = rows.len() - reader.len();
            let key = offset..offset + len;
            reader = &reader[len..];
            let base = reader.read_u64::<LittleEndian>()?;
            let end = reader.read_u64::<LittleEndian>()?;
            if base >= data_end
                || end <= prev
                || end - prev > PAGE_LIMIT as u64
                || end > start
                || match fences.last() {
                    None => base != 0,
                    Some(last) => base <= last.base || rows[key.clone()] <= rows[last.key.clone()],
                }
            {
                return Err(invalid());
            }
            let (hash, rest) = reader.split_at_checked(16).ok_or_else(invalid)?;
            fences.push(Fence {
                key,
                base,
                end,
                digest: hash.try_into().unwrap(),
            });
            reader = rest;
            prev = end;
        }
        if prev != start || !reader.is_empty() {
            return Err(invalid());
        }
        Ok(Self::Paged(Box::new(Pages {
            file: file.clone(),
            root,
            fences,
            count,
            data_end,
            current: Mutex::new(None),
        })))
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Flat(index) => index.len(),
            Self::Paged(p) => p.count,
        }
    }

    pub(super) async fn lookup(&self, key: &[u8]) -> io::Result<Option<(usize, BlockAddr)>> {
        match self {
            Self::Flat(index) => index
                .locate(key)
                .map(|i| Ok((i, index.get_addr(i).ok_or_else(invalid)?)))
                .transpose(),
            Self::Paged(p) => {
                let Some(i) = p
                    .fences
                    .partition_point(|f| &p.root[f.key.clone()] <= key)
                    .checked_sub(1)
                else {
                    return Ok(None);
                };
                let page = p.page(i).await?;
                let j = page.locate(key).ok_or_else(invalid)?;
                Ok(Some((i * WIDTH + j, p.address(i, &page, j)?)))
            }
        }
    }

    pub(super) async fn addr(&self, i: usize) -> io::Result<BlockAddr> {
        match self {
            Self::Flat(index) => index.get_addr(i).ok_or_else(invalid),
            Self::Paged(p) => {
                let page = p.page(i / WIDTH).await?;
                p.address(i / WIDTH, &page, i % WIDTH)
            }
        }
    }

    pub(super) async fn locate(&self, key: &[u8]) -> io::Result<Option<usize>> {
        Ok(self.lookup(key).await?.map(|(i, _)| i))
    }
}
