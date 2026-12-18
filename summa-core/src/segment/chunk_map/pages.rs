//! This reader supports one unquantized plain text field. Only the worker
//! builds this module. It never merges, updates, or reads writer columns.
use super::*;
use crate::directories::FileHandle;
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

const PAGE: usize = 16 * 1024;
const HEADER: u64 = (HEADER_SIZE + TOC_ENTRY_SIZE) as u64;

#[derive(Debug, Default)]
struct Page {
    data: Option<OwnedBytes>,
    missing: bool,
}

#[derive(Debug)]
pub(super) struct Pages {
    handle: FileHandle,
    faulted: Cell<bool>,
    resident: Cell<usize>,
    pages: RefCell<Vec<Page>>,
}

impl Pages {
    #[inline]
    pub(super) fn length(&self, doc: u32) -> u32 {
        let offset = doc as usize * 2;
        let mut pages = self.pages.borrow_mut();
        let page = &mut pages[offset / PAGE];
        if let Some(bytes) = &page.data {
            let i = offset % PAGE;
            u16::from_le_bytes([bytes[i], bytes[i + 1]]) as u32
        } else {
            // This pass is discarded. No scores from it may escape.
            self.faulted.set(true);
            page.missing = true;
            // A low provisional score keeps competitive pruning conservative.
            u16::MAX as u32
        }
    }
}

pub(crate) async fn open(handle: FileHandle, docs: u32, expected: u32) -> io::Result<ChunkMapFile> {
    let header = handle.read_bytes_range(0..HEADER).await?;
    let mut cursor = io::Cursor::new(header.as_slice());
    let magic = cursor.read_u32::<LittleEndian>()?;
    let version = cursor.read_u32::<LittleEndian>()?;
    let sections = cursor.read_u32::<LittleEndian>()?;
    let field = cursor.read_u32::<LittleEndian>()?;
    let kind = cursor.read_u32::<LittleEndian>()?;
    let count = cursor.read_u32::<LittleEndian>()?;
    let total_tokens = cursor.read_u64::<LittleEndian>()?;
    let offset = cursor.read_u64::<LittleEndian>()?;
    if magic != MAGIC
        || !(ADDRESSED_VERSION..=VERSION).contains(&version)
        || sections != 1
        || field != expected
        || kind != KIND_DOC_LENGTHS
        || count != docs
        || offset != HEADER
        || handle.len() != HEADER + 2 * u64::from(docs)
        || docs > 268_435_456
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported norm layout",
        ));
    }
    let mut file = ChunkMapFile::default();
    let count = (docs as usize * 2).div_ceil(PAGE);
    file.doc_lengths.insert(
        field,
        DocLengths {
            quantized: false,
            lengths: OwnedBytes::empty(),
            num_docs: docs,
            total_tokens,
            remote: Some(Rc::new(Pages {
                handle,
                faulted: Cell::new(false),
                resident: Cell::new(0),
                pages: RefCell::new((0..count).map(|_| Page::default()).collect()),
            })),
        },
    );
    Ok(file)
}

// Release large working sets between queries. A failed or cancelled query
// must never cause an unrelated query to demand its outstanding pages.
pub(crate) fn begin<'a>(columns: impl Iterator<Item = &'a DocLengths>) {
    let mut remaining = 32 << 20;
    for remote in columns.filter_map(|column| column.remote.as_ref()) {
        let reset = remote.resident.get() > remaining;
        if remote.faulted.replace(false) || reset {
            for page in remote.pages.borrow_mut().iter_mut() {
                page.missing = false;
                if reset {
                    page.data = None;
                }
            }
            if reset {
                remote.resident.set(0);
            }
        }
        remaining -= remote.resident.get();
    }
}

// Overlap independent misses across all segments. Adjacent pages use one
// range up to 256 KiB. FileHandle limits each batch to 8 simultaneous reads.
pub(crate) async fn fill<'a>(
    columns: impl Iterator<Item = &'a DocLengths>,
    attempts: usize,
) -> io::Result<bool> {
    let mut work = Vec::new();
    let mut budget: usize = 512 << 20;
    for column in columns {
        let Some(remote) = &column.remote else {
            continue;
        };
        if !remote.faulted.get() {
            budget = budget
                .checked_sub(remote.resident.get())
                .ok_or_else(|| io::Error::other("norm budget exceeded"))?;
            continue;
        }
        let mut pages = remote.pages.borrow_mut();
        // Score thresholds can expose more candidates on replay. If a
        // segment repeatedly faults, prefetch the remaining norm ranges.
        if attempts >= 2 && pages.iter().any(|p| p.missing) {
            for page in pages.iter_mut() {
                page.missing = page.data.is_none();
            }
        }
        let needed = pages
            .iter()
            .filter(|p| p.data.is_some() || p.missing)
            .count()
            * PAGE;
        if needed > budget {
            return Err(io::Error::other("norm budget exceeded"));
        }
        budget -= needed;
        let mut i = 0;
        while i < pages.len() {
            if !pages[i].missing {
                i += 1;
                continue;
            }
            let start = i;
            i += 1;
            while i < pages.len() && pages[i].missing && i - start < 16 {
                i += 1;
            }
            let end = (HEADER + (i * PAGE) as u64).min(remote.handle.len());
            work.push((remote, start, HEADER + (start * PAGE) as u64..end));
        }
    }
    for batch in work.chunks(32) {
        let reads: Vec<_> = batch
            .iter()
            .map(|(r, _, range)| (&r.handle, range.clone()))
            .collect();
        let responses = FileHandle::read_many(&reads).await?;
        for ((remote, start, _), bytes) in batch.iter().zip(responses) {
            let mut pages = remote.pages.borrow_mut();
            for i in (0..bytes.len()).step_by(PAGE) {
                let page = &mut pages[start + i / PAGE];
                page.data = Some(bytes.slice(i..(i + PAGE).min(bytes.len())));
                page.missing = false;
                remote.resident.set(remote.resident.get() + PAGE);
            }
        }
    }
    for (remote, _, _) in &work {
        remote.faulted.set(false);
    }
    Ok(!work.is_empty())
}
