//! Demand-paged BM25 lengths for immutable HTTP indexes.
use super::*;
use crate::directories::FileHandle;
use std::{
    cell::Cell,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    },
};

const PAGE: usize = 16 * 1024;
const KEEP_PAGES: usize = (32 << 20) / PAGE;
const MAX_PAGES: usize = (512 << 20) / PAGE;

// Segment-level synchronous traversal has no replay boundary. Never hand
// out a provisional length there, even while a search is awaiting I/O.
thread_local! {
    static REMAINING: Cell<Option<usize>> = const { Cell::new(None) };
}

async fn scoring_pass<T>(remaining: &mut usize, future: impl Future<Output = T>) -> T {
    let mut future = std::pin::pin!(future);
    std::future::poll_fn(|cx| {
        let previous = REMAINING.replace(Some(*remaining));
        let poll = future.as_mut().poll(cx);
        *remaining = REMAINING.replace(previous).unwrap();
        poll
    })
    .await
}

#[derive(Debug, Default)]
struct Page {
    data: Option<OwnedBytes>,
    missing: bool,
}

#[derive(Debug)]
pub(super) struct Pages {
    handle: FileHandle,
    pub(super) avg_len: f32,
    faulted: AtomicBool,
    resident: AtomicUsize,
    pages: parking_lot::Mutex<PageSet>,
}

#[derive(Debug)]
struct PageSet {
    pages: Vec<Page>,
    posting: Option<PostingLengths>,
    // A single exact lookup for selective AND, scoped to one scoring pass.
    probe: Option<(u32, u16)>,
    tails: Vec<(u64, PostingLengths)>,
}

#[derive(Debug)]
struct PostingLengths {
    ids: Vec<u32>,
    lengths: Vec<u16>,
    next: usize,
}

impl PostingLengths {
    fn get(&mut self, id: u32) -> Option<u32> {
        // Scorers normally walk the list in order. Seek only after a skip.
        if self.ids.get(self.next) != Some(&id) {
            if self.next > 0
                && self.ids[self.next - 1] < id
                && self.ids.get(self.next).is_none_or(|&n| n > id)
            {
                return None;
            }
            self.next = self.ids.partition_point(|&n| n < id);
            if self.ids.get(self.next) != Some(&id) {
                return None;
            }
        }
        let value = self.lengths[self.next];
        self.next += 1;
        Some(value.into())
    }
}

pub(crate) struct PostingGuard(Arc<Pages>);

impl Drop for PostingGuard {
    fn drop(&mut self) {
        self.0.pages.lock().posting = None;
    }
}

impl DocLengths {
    /// Charge the decoded (u32, u16) pairs across all columns and segments
    /// before issuing any extra reads. Duplicate terms share a single tail.
    pub(crate) fn reserve_tail(&self, offset: u64, count: usize) -> bool {
        let Some(remote) = &self.remote else {
            return false;
        };
        let Some(remaining) = REMAINING.get() else {
            return false;
        };
        let state = remote.pages.lock();
        if count > remaining
            || state.posting.is_some()
            || state.tails.len() >= 64
            || state.tails.iter().any(|(start, _)| *start == offset)
        {
            return false;
        }
        REMAINING.set(Some(remaining - count));
        true
    }

    pub(crate) fn install_tail(&self, offset: u64, ids: Vec<u32>, lengths: Vec<u16>) {
        let mut pages = self.remote.as_ref().unwrap().pages.lock();
        if pages.tails.len() < 64 && !pages.tails.iter().any(|(start, _)| *start == offset) {
            pages.tails.push((
                offset,
                PostingLengths {
                    ids,
                    lengths,
                    next: 0,
                },
            ));
        }
    }

    pub(crate) fn install_posting_lengths(
        &self,
        ids: Vec<u32>,
        lengths: Vec<u16>,
    ) -> io::Result<PostingGuard> {
        let remote = self
            .remote
            .as_ref()
            .ok_or_else(|| io::Error::other("expected paged lengths"))?;
        let mut state = remote.pages.lock();
        if state.posting.is_some() || ids.len() != lengths.len() {
            return Err(io::Error::other("invalid concurrent posting lengths"));
        }
        state.posting = Some(PostingLengths {
            ids,
            lengths,
            next: 0,
        });
        Ok(PostingGuard(Arc::clone(remote)))
    }
}

impl Pages {
    #[inline]
    pub(super) fn length(&self, doc: u32) -> u32 {
        self.lookup(doc, &mut self.pages.lock())
    }

    pub(super) fn gather(&self, ids: &[u32], out: &mut [u32], num_docs: u32) {
        // Take one lock per decoded posting batch, not per document.
        let mut pages = self.pages.lock();
        for (&id, value) in ids.iter().zip(out) {
            *value = if id < num_docs {
                self.lookup(id, &mut pages)
            } else {
                0
            };
        }
    }

    // A missing value is never the provisional u16::MAX used by replayable
    // scoring. That value is also a valid saturated length.
    fn resident(doc: u32, state: &mut PageSet) -> Option<u32> {
        if let Some((id, length)) = state.probe
            && id == doc
        {
            return Some(length.into());
        }
        if let Some(length) = state.posting.as_mut().and_then(|posting| posting.get(doc)) {
            return Some(length);
        }
        for (_, posting) in &mut state.tails {
            if let Some(length) = posting.get(doc) {
                return Some(length);
            }
        }
        let offset = doc as usize * 2;
        state.pages[offset / PAGE].data.as_ref().map(|bytes| {
            let i = offset % PAGE;
            u16::from_le_bytes([bytes[i], bytes[i + 1]]) as u32
        })
    }

    pub(super) async fn probe_length(&self, doc: u32, fetch: bool) -> io::Result<Option<u32>> {
        let cached = Self::resident(doc, &mut self.pages.lock());
        if cached.is_some() || !fetch || REMAINING.get().is_none() {
            return Ok(cached);
        }
        let offset = u64::from(doc) * 2;
        let bytes = self.handle.read_bytes_range(offset..offset + 2).await?;
        let length =
            u16::from_le_bytes(bytes.as_slice().try_into().map_err(|_| {
                io::Error::new(io::ErrorKind::UnexpectedEof, "short document length")
            })?);
        self.pages.lock().probe = Some((doc, length));
        Ok(Some(length.into()))
    }

    #[inline]
    fn lookup(&self, doc: u32, state: &mut PageSet) -> u32 {
        Self::resident(doc, state).unwrap_or_else(|| {
            assert!(
                REMAINING.get().is_some(),
                "HTTP lengths require a Searcher query"
            );
            // This pass is discarded. No scores from it may escape.
            self.faulted.store(true, Relaxed);
            state.pages[doc as usize * 2 / PAGE].missing = true;
            // A low provisional score keeps competitive pruning conservative.
            u16::MAX as u32
        })
    }
}

pub(crate) async fn open(
    handle: FileHandle,
    meta: &crate::segment::SegmentMeta,
    schema: &crate::Schema,
    fields: usize,
) -> io::Result<ChunkMapFile> {
    // The schema bounds the TOC even when some fields are absent in this segment.
    let len =
        usize::try_from(handle.len()).map_err(|_| io::Error::other("chunk file too large"))?;
    let prefix = len.min(HEADER_SIZE + fields * TOC_ENTRY_SIZE);
    let header = handle.read_bytes_range(0..prefix as u64).await?;
    let remote = RemoteColumns {
        handle,
        meta,
        schema,
    };
    match read_sections(header, len, Some(&remote)) {
        Err(e) if e.kind() == io::ErrorKind::Unsupported => {
            read_chunk_maps(remote.handle.read_bytes().await?)
        }
        result => result,
    }
}

pub(super) struct RemoteColumns<'a> {
    handle: FileHandle,
    meta: &'a crate::segment::SegmentMeta,
    schema: &'a crate::Schema,
}

impl RemoteColumns<'_> {
    pub(super) fn column(
        &self,
        field_id: u32,
        docs: u32,
        total_tokens: u64,
        range: std::ops::Range<usize>,
    ) -> io::Result<DocLengths> {
        let field = crate::Field(field_id);
        if docs != self.meta.num_docs
            || self.schema.get_field_entry(field).is_none_or(|entry| {
                !entry.indexed || entry.chunked || entry.field_type != crate::FieldType::Text
            })
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid document length column",
            ));
        }
        let count = range.len().div_ceil(PAGE);
        let with_value = self
            .meta
            .field_stats
            .get(&field.0)
            .map_or(0, |s| s.doc_count);
        Ok(DocLengths {
            quantized: false,
            lengths: OwnedBytes::empty(),
            num_docs: docs,
            total_tokens,
            remote: Some(Arc::new(Pages {
                handle: self.handle.slice(range.start as u64..range.end as u64),
                avg_len: if with_value == 0 {
                    1.0
                } else {
                    (total_tokens as f64 / with_value as f64) as f32
                },
                faulted: AtomicBool::new(false),
                resident: AtomicUsize::new(0),
                pages: parking_lot::Mutex::new(PageSet {
                    pages: (0..count).map(|_| Page::default()).collect(),
                    posting: None,
                    probe: None,
                    tails: Vec::new(),
                }),
            })),
        })
    }
}

pub(crate) struct NormCache {
    columns: Vec<Arc<Pages>>,
    keep: usize,
    scoring: futures::lock::Mutex<()>,
}

impl NormCache {
    pub(crate) fn new(segments: &[std::sync::Arc<crate::segment::SegmentReader>]) -> Option<Self> {
        let columns: Vec<_> = segments
            .iter()
            .flat_map(|segment| {
                segment
                    .schema()
                    .fields()
                    .filter_map(|(field, _)| segment.doc_lengths(field)?.remote.clone())
            })
            .collect();
        (!columns.is_empty()).then(|| Self {
            columns,
            keep: KEEP_PAGES,
            scoring: futures::lock::Mutex::new(()),
        })
    }

    pub(crate) fn set_retention(&mut self, bytes: usize) {
        self.keep = (bytes / PAGE).min(KEEP_PAGES);
        trim(&self.columns, self.keep);
    }

    pub(crate) fn resident_bytes(&self) -> usize {
        self.columns
            .iter()
            .map(|c| c.resident.load(Relaxed) * PAGE)
            .sum()
    }

    pub(crate) async fn score<T, F: Future<Output = crate::Result<T>>>(
        &self,
        run: impl Fn() -> F,
    ) -> crate::Result<T> {
        let _guard = self.scoring.lock().await;
        // Drop before unlocking, even on error or cancellation.
        let _cleanup = Cleanup(self);
        let mut remaining = 8 << 20;
        for attempt in 0..8 {
            let result = scoring_pass(&mut remaining, run()).await?;
            if !fill(&self.columns, attempt).await? {
                return Ok(result);
            }
        }
        Err(crate::Error::Query("norm page retry limit".into()))
    }
}

// Release large working sets between queries. A failed or cancelled query
// must never cause an unrelated query to demand its outstanding pages.
struct Cleanup<'a>(&'a NormCache);
impl Drop for Cleanup<'_> {
    fn drop(&mut self) {
        for column in &self.0.columns {
            let mut pages = column.pages.lock();
            pages.tails.clear();
            pages.probe = None;
        }
        trim(&self.0.columns, self.0.keep);
    }
}

fn trim(columns: &[Arc<Pages>], mut remaining: usize) {
    for remote in columns {
        let reset = remote.resident.load(Relaxed) > remaining;
        if remote.faulted.swap(false, Relaxed) || reset {
            for page in remote.pages.lock().pages.iter_mut() {
                page.missing = false;
                if reset {
                    page.data = None;
                }
            }
            if reset {
                remote.resident.store(0, Relaxed);
            }
        }
        remaining -= remote.resident.load(Relaxed);
    }
}

// Overlap independent misses across all segments. Adjacent pages use one
// range up to 256 KiB. FileHandle limits each batch to 8 simultaneous reads.
async fn fill(columns: &[Arc<Pages>], attempts: usize) -> io::Result<bool> {
    let mut work = Vec::new();
    let mut budget = MAX_PAGES;
    for remote in columns {
        if !remote.faulted.load(Relaxed) {
            budget = budget
                .checked_sub(remote.resident.load(Relaxed))
                .ok_or_else(|| io::Error::other("norm budget exceeded"))?;
            continue;
        }
        let pages = &mut remote.pages.lock().pages;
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
            .count();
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
            let end = (i as u64 * PAGE as u64).min(remote.handle.len());
            work.push((remote, start, (start * PAGE) as u64..end));
        }
    }
    for batch in work.chunks(FileHandle::MAX_BATCH_RANGES) {
        let reads: Vec<_> = batch
            .iter()
            .map(|(r, _, range)| (&r.handle, range.clone()))
            .collect();
        let responses = FileHandle::read_many(&reads).await?;
        for ((remote, start, _), bytes) in batch.iter().zip(responses) {
            let pages = &mut remote.pages.lock().pages;
            for i in (0..bytes.len()).step_by(PAGE) {
                let page = &mut pages[start + i / PAGE];
                page.data = Some(bytes.slice(i..(i + PAGE).min(bytes.len())));
                page.missing = false;
                remote.resident.fetch_add(1, Relaxed);
            }
        }
    }
    for (remote, _, _) in &work {
        remote.faulted.store(false, Relaxed);
    }
    Ok(!work.is_empty())
}
