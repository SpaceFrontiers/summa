//! Immutable, single-copy text postings. A score-ordered prefix supports
//! early termination. Disjoint document-ordered pages cover the remainder.
//! Each page groups equal (frequency, length) pairs and delta codes IDs.
use super::{BlockPostingList, read_vint};
use crate::{Error, Result};
use sha2::{Digest, Sha256};

pub(crate) const BLOCK: usize = 4096;
const PREFIX: usize = 512 * BLOCK;
pub(crate) const MIN_DF: u32 = 1 << 15;
pub(crate) const MAX_DF: u32 = 1 << 27;
const HEADER: usize = 24;
const ENTRY: usize = 24;
pub(crate) fn length_bit(len: u16) -> u64 {
    1 << len.min(63)
}

const MAX_BODY: usize = 16 * BLOCK;
pub(crate) fn invalid() -> Error {
    Error::Corruption("invalid sealed impact posting".into())
}
fn checksum(bytes: &[u8]) -> [u8; 8] {
    Sha256::digest(bytes)[..8].try_into().unwrap()
}
#[derive(Copy, Clone, Debug)]
pub(crate) struct Row {
    pub doc: u32,
    pub tf: u32,
    pub len: u16,
}

#[derive(Clone, Copy)]
pub(crate) struct Page {
    pub start: u32,
    pub end: u32,
    pub last: u32,
    pub best_tf: u32,
    pub best_len: u16,
    // Zero for IMP1 and for residual pages, which route by ID.
    pub lengths: u64,
    count: usize,
    hash: [u8; 8],
}

impl Page {
    pub fn decode(&self, raw: &[u8], docs: u32, rows: &mut Vec<Row>) -> Result<()> {
        if raw.len() != (self.end - self.start) as usize || checksum(raw) != self.hash {
            return Err(invalid());
        }
        let buf;
        let mut input = match raw.split_first() {
            Some((0, body)) => body,
            Some((1, body)) => {
                buf = crate::compression::decompress_limited(body, MAX_BODY)?;
                &buf[..]
            }
            _ => return Err(invalid()),
        };
        let first = rows.len();
        let mut left = self.count;
        let mut last = 0;
        let mut lengths = 0;
        while left > 0 {
            let tf = u32::try_from(read_vint(&mut input)?).map_err(|_| invalid())?;
            let len = u16::try_from(read_vint(&mut input)?).map_err(|_| invalid())?;
            let n = usize::try_from(read_vint(&mut input)?).map_err(|_| invalid())?;
            if tf == 0
                || n == 0
                || n > left
                || (left == self.count && (tf, len) != (self.best_tf, self.best_len))
            {
                return Err(invalid());
            }
            lengths |= length_bit(len);
            let mut doc = 0u32;
            for i in 0..n {
                let delta = u32::try_from(read_vint(&mut input)?).map_err(|_| invalid())?;
                doc = doc.checked_add(delta).ok_or_else(invalid)?;
                if doc >= docs || (i != 0 && delta == 0) {
                    return Err(invalid());
                }
                rows.push(Row { doc, tf, len });
            }
            last = last.max(doc);
            left -= n;
        }
        if !input.is_empty()
            || (self.lengths != 0 && self.lengths != lengths)
            || last != self.last
            || rows.len() != first + self.count
        {
            return Err(invalid());
        }
        Ok(())
    }
}
fn entries_end(df: u32) -> Result<usize> {
    if !(1..=MAX_DF).contains(&df) {
        return Err(invalid());
    }
    Ok(HEADER + ENTRY * (df as usize).div_ceil(BLOCK))
}
fn prefix_pages(df: u32) -> usize {
    (df as usize).min(PREFIX).div_ceil(BLOCK)
}

/// One bounded read covers both directory versions. On legacy lists
/// this can include up to 4 KiB of the first payload.
pub(crate) fn directory_size(df: u32) -> Result<usize> {
    Ok(entries_end(df)? + 8 * prefix_pages(df))
}

pub(crate) struct Layout {
    pub pages: Vec<Page>,
    pub ordered: usize,
}
impl Layout {
    pub fn open(raw: &[u8], df: u32, docs: u32, size: u64) -> Result<Self> {
        let end = entries_end(df)?;
        let header = match raw.get(..4) {
            Some(b"IMP1") => end,
            Some(b"IMP2") => directory_size(df)?,
            _ => return Err(invalid()),
        };
        let raw = raw.get(..header).ok_or_else(invalid)?;
        if raw[4..8] != df.to_le_bytes()
            || raw[8..12] != docs.to_le_bytes()
            || raw[12..16] != (PREFIX as u32).to_le_bytes()
            || raw[16..24] != checksum(&raw[HEADER..])
            || df > docs
        {
            return Err(invalid());
        }
        let mut start = header as u32;
        let mut pages = Vec::with_capacity((end - HEADER) / ENTRY);
        let ordered = prefix_pages(df);
        let mut masks = raw[end..]
            .chunks_exact(8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()));
        let mut last_doc = None;
        for (i, e) in raw[HEADER..end].chunks_exact(ENTRY).enumerate() {
            let word = |j: usize| u32::from_le_bytes(e[j..j + 4].try_into().unwrap());
            let (end, last, best_tf) = (word(0), word(4), word(8));
            let best_len = u16::try_from(word(12)).map_err(|_| invalid())?;
            let mask = masks.next();
            if mask.is_some_and(|m| m & length_bit(best_len) == 0)
                || end <= start
                || end - start > MAX_BODY as u32 + 1
                || last >= docs
                || best_tf == 0
                || last_doc.is_some_and(|d| d >= last)
            {
                return Err(invalid());
            }
            if i >= ordered {
                last_doc = Some(last);
            }
            pages.push(Page {
                start,
                end,
                last,
                best_tf,
                best_len,
                lengths: mask.unwrap_or_default(),
                count: BLOCK.min(df as usize - i * BLOCK),
                hash: e[16..].try_into().unwrap(),
            });
            start = end;
        }
        if u64::from(start) != size {
            return Err(invalid());
        }
        Ok(Self { pages, ordered })
    }
}

/// Ordinary scans, expansion and maintenance recover document order. Position
/// cursors are sums of the original TFs, so the position file is unchanged.
pub(crate) fn restore(
    raw: &[u8],
    df: u32,
    docs: u32,
    positions: bool,
    mut norm: impl FnMut(u32, u16),
) -> Result<BlockPostingList> {
    #[cfg(feature = "native")]
    {
        use super::{POSTING_BLOCK_SIZE, PostingCodec, PostingStreamWriter};
        if df > docs {
            return Err(invalid());
        }
        directory_size(df)?;
        let mut encoded = Vec::new();
        let mut writer = PostingStreamWriter::new(
            &mut encoded,
            (df as usize).div_ceil(POSTING_BLOCK_SIZE),
            positions,
            PostingCodec::default(),
            64 << 20,
        )?;
        visit(raw, df, docs, |r| {
            norm(r.doc, r.len);
            writer.push(r.doc, r.tf, r.len.into())?;
            Ok(())
        })?;
        writer.finish(None)?;
        Ok(BlockPostingList::deserialize_zero_copy(
            crate::directories::OwnedBytes::new(encoded),
        )?)
    }
    #[cfg(not(feature = "native"))]
    {
        if df > 8 << 20 {
            return Err(Error::Query(
                "impact posting working set exceeds query budget".into(),
            ));
        }
        let mut list = super::PostingList::with_capacity((df as usize).min(BLOCK));
        visit(raw, df, docs, |r| {
            list.push(r.doc, r.tf);
            norm(r.doc, r.len);
            Ok(())
        })?;
        Ok(BlockPostingList::from_posting_list_with(
            &list, positions, None,
        )?)
    }
}

pub(crate) fn visit(
    raw: &[u8],
    df: u32,
    docs: u32,
    mut emit: impl FnMut(Row) -> Result<()>,
) -> Result<()> {
    let layout = Layout::open(raw, df, docs, raw.len() as u64)?;
    let mut prefix = Vec::with_capacity(PREFIX.min(df as usize));
    let mut rest = Vec::with_capacity(BLOCK);

    let mut prev = None;
    let mut push = |r: Row| -> Result<()> {
        if prev.is_some_and(|d| d >= r.doc) {
            return Err(invalid());
        }
        emit(r)?;
        prev = Some(r.doc);
        Ok(())
    };
    for p in &layout.pages[..layout.ordered] {
        p.decode(&raw[p.start as usize..p.end as usize], docs, &mut prefix)?;
    }
    prefix.sort_unstable_by_key(|r| r.doc);
    let mut ranked = prefix.into_iter().peekable();
    for p in &layout.pages[layout.ordered..] {
        rest.clear();
        p.decode(&raw[p.start as usize..p.end as usize], docs, &mut rest)?;
        rest.sort_unstable_by_key(|r| r.doc);
        for r in &rest {
            while ranked.peek().is_some_and(|p| p.doc < r.doc) {
                push(ranked.next().unwrap())?;
            }
            push(*r)?;
        }
    }
    for r in ranked {
        push(r)?;
    }
    Ok(())
}

#[cfg(feature = "native")]
mod writer;
#[cfg(feature = "native")]
pub(crate) use writer::encode;
