//! Progressive top-k for sealed plain-text postings. Every partial OR
//! score is a lower bound. For AND, only complete matches set the floor.
use super::{Bm25Params, Query, QueryDecomposition, ScoreCollector, ScoredDoc, bm25_idf};
use crate::directories::{FileHandle, OwnedBytes};
use crate::segment::SegmentReader;
use crate::structures::{
    TermInfo,
    postings::impact::{self, BLOCK, Layout, Page, Row, invalid},
};
use crate::{Error, Result};
use std::ops::Range;

// Limit retained decoded scores to 96 MiB across the whole query, and each
// incoming contiguous range to 4 MiB. The caller may enforce a lower limit.
const MAX_ROWS: usize = 12 << 20;
const MAX_TERMS: usize = 8;
const MAX_RANGE: u32 = 4 << 20;

#[derive(Clone, Copy)]
struct Weight {
    params: Bm25Params,
    avg: f32,
    idf: f32,
}
impl Weight {
    fn score(self, tf: u32, len: u16) -> f32 {
        self.params
            .score(tf as f32, self.idf, f32::from(len), self.avg)
    }
    fn upper(self, p: &Page) -> f32 {
        self.score(p.best_tf, p.best_len)
    }
}

async fn open_layout(reader: &SegmentReader, info: &TermInfo) -> Result<(u64, Layout)> {
    let (base, len) = info.external_info().ok_or_else(invalid)?;
    let size = (impact::directory_size(info.doc_freq())? as u64).min(len);
    let bytes = reader.read_postings(base, size).await?;
    let layout = Layout::open(&bytes, info.doc_freq(), reader.num_docs(), len)?;
    Ok((base, layout))
}

struct Term {
    base: u64,
    maximum: f32,
    layout: Layout,
    weight: Weight,
    // End of the decoded prefix. Subsequent pages are in document order.
    next: usize,
    rows: Vec<(u32, f32)>,
}
impl Term {
    async fn open(reader: &SegmentReader, info: &TermInfo, weight: Weight) -> Result<Self> {
        let (base, layout) = open_layout(reader, info).await?;
        let mut prev = f32::INFINITY;
        for (i, page) in layout.pages.iter().enumerate() {
            let s = weight.upper(page);
            if !s.is_finite() || s < 0. || s > prev {
                return Err(invalid());
            }
            if i < layout.ordered {
                prev = s;
            }
        }
        Ok(Self {
            base,
            maximum: weight.upper(&layout.pages[0]),
            layout,
            weight,
            next: 0,
            rows: Vec::new(),
        })
    }
    // Small ordinary lists have exact lengths in their scoring tails.
    // Inline and very rare lists can fetch the missing U16 values directly.
    async fn short(
        reader: &SegmentReader,
        field: crate::Field,
        info: &TermInfo,
        weight: Weight,
    ) -> Result<Option<Self>> {
        let Some(norms) = reader.doc_lengths(field) else {
            return Ok(None);
        };
        let list = reader.read_text_postings(field, info).await?;
        let count = info.doc_freq();
        if list.doc_count() != count || count > reader.num_docs() {
            return Err(invalid());
        }
        let mut it = list.iterator();
        let mut rows = Vec::with_capacity(count as usize);
        let mut maximum = 0.0f32;
        for _ in 0..count {
            let id = it.doc();
            if id >= reader.num_docs() || rows.last().is_some_and(|&(prev, _)| id <= prev) {
                return Err(invalid());
            }
            let Some(len) = norms.probe_length(id, count < 32).await? else {
                return Ok(None);
            };
            let score = weight.score(it.term_freq(), len);
            if !score.is_finite() || score < 0. {
                return Err(invalid());
            }
            maximum = maximum.max(score);
            rows.push((id, score));
            it.advance();
        }
        reader.check_posting_integrity()?;
        if it.doc() != crate::structures::TERMINATED {
            return Err(invalid());
        }
        Ok(Some(Self {
            base: 0,
            maximum,
            weight,
            next: 0,
            rows,
            layout: Layout {
                pages: Vec::new(),
                ordered: 0,
            },
        }))
    }
    fn max(&self) -> f32 {
        self.maximum
    }
    fn next_range(&self, floor: f32, upper: impl Fn(f32) -> f32) -> Range<usize> {
        let mut end = self.next;
        let stop = (self.next * 4).max(2).min(self.layout.ordered);
        while end < stop && upper(self.weight.upper(&self.layout.pages[end])) >= floor {
            end += 1;
        }
        self.next..end
    }
    async fn extend(&mut self, reader: &SegmentReader, range: Range<usize>) -> Result<()> {
        let weight = self.weight;
        self.rows.reserve_exact(range.len() * BLOCK);
        read_pages(
            reader,
            self.base,
            &self.layout.pages[range],
            |page, scratch| {
                let upper = weight.upper(page);
                for r in scratch {
                    let score = weight.score(r.tf, r.len);
                    if !score.is_finite() || score > upper {
                        return Err(invalid());
                    }
                    self.rows.push((r.doc, score));
                }
                Ok(())
            },
        )
        .await
    }
    fn sort(&mut self) -> Result<()> {
        self.rows.sort_unstable_by_key(|r| r.0);
        if self.rows.windows(2).any(|p| p[0].0 == p[1].0) {
            return Err(invalid());
        }
        Ok(())
    }
}

// Add in query order, just as in the normal scorer. Retain equality to
// preserve document-ID tie breaks, including ties in later blocks.
fn upper(terms: &[Term], i: usize, value: f32) -> f32 {
    terms
        .iter()
        .enumerate()
        .fold(0., |sum, (j, t)| sum + if i == j { value } else { t.max() })
}

fn collect(terms: &[Term], all: bool, k: usize) -> ScoreCollector {
    let mut heap = ScoreCollector::new(k);
    let mut lists: smallvec::SmallVec<[_; MAX_TERMS]> =
        terms.iter().map(|t| t.rows.as_slice()).collect();
    while let Some(doc) = lists.iter().filter_map(|r| r.first().map(|x| x.0)).min() {
        let mut score = 0.;
        let mut matched = true;
        for r in &mut lists {
            if let Some(&(d, s)) = r.first()
                && d == doc
            {
                score += s;
                *r = &r[1..];
            } else {
                matched = false;
            }
        }
        if matched || !all {
            heap.insert(doc, score);
        }
    }
    heap
}

fn charge(left: &mut usize, blocks: usize) -> Result<()> {
    *left = left.checked_sub(blocks * BLOCK).ok_or_else(working_limit)?;
    Ok(())
}

// Poll independent paged lookups together so range transports can batch
// both the fences and the data blocks. Flat dictionaries may belong to
// ordinary indexes, where the first term can rule out the impact path.
async fn lookup<'a>(
    reader: &SegmentReader,
    field: crate::Field,
    keys: &'a [Vec<u8>],
    union: bool,
) -> Result<Vec<(&'a [u8], TermInfo)>> {
    use futures::{StreamExt, stream};
    let mut reads = stream::iter(keys)
        .map(|key| async move { (key.as_slice(), reader.text_term_info(field, key).await) })
        .buffered(reader.term_lookup_width());
    let mut infos = Vec::with_capacity(keys.len());
    while let Some((key, result)) = reads.next().await {
        match result? {
            Some(info) if info.is_impact() || (union && info.doc_freq() < impact::MIN_DF) => {
                infos.push((key, info))
            }
            None if union => continue,
            _ => return Ok(Vec::new()),
        }
    }
    Ok(infos)
}

pub(super) async fn term_infos(
    reader: &SegmentReader,
    field: crate::Field,
    keys: &[Vec<u8>],
) -> Result<Option<Vec<TermInfo>>> {
    let infos = lookup(reader, field, keys, false).await?;
    Ok((!infos.is_empty()).then(|| infos.into_iter().map(|(_, info)| info).collect()))
}

pub(crate) async fn rank(
    reader: &SegmentReader,
    query: &dyn Query,
    k: usize,
) -> Result<Option<Vec<ScoredDoc>>> {
    if let Some(phrase) = query.exact_phrase() {
        return super::phrase::rank_impact(reader, phrase, k).await;
    }
    let (children, all) = if let Some(items) = query.required_children() {
        (items, true)
    } else if let Some(items) = query.should_children() {
        (items, false)
    } else {
        return Ok(None);
    };
    if !(2..=MAX_TERMS).contains(&children.len()) {
        return Ok(None);
    }
    let mut keys = Vec::with_capacity(children.len());
    let mut field = None;
    for child in children {
        let QueryDecomposition::TextTerm(term) = child.decompose() else {
            return Ok(None);
        };
        if term.weight != 1.
            || term.global_stats.is_some()
            || field.is_some_and(|f| f != term.field)
            || reader.has_text_mapping(term.field)
        {
            return Ok(None);
        }
        field = Some(term.field);
        keys.push(term.term);
    }
    let field = field.unwrap();
    let infos = lookup(reader, field, &keys, !all).await?;
    if !infos.iter().any(|(_, info)| info.is_impact()) {
        return Ok(None);
    }
    let params = Bm25Params::for_field(reader.schema(), field);
    let avg = reader.avg_field_len(field);
    let terms = futures::future::try_join_all(infos.iter().map(|(key, info)| async move {
        let weight = Weight {
            params,
            avg,
            idf: bm25_idf(info.doc_freq() as f32, reader.text_corpus_size(field)),
        };
        if !info.is_impact() {
            return Term::short(reader, field, info, weight).await;
        }
        let (tail, term) = futures::try_join!(
            reader.checked_rank_tail(field, key, info),
            Term::open(reader, info, weight)
        )?;
        tail.ok_or_else(invalid)?;
        Ok::<_, Error>(Some(term))
    }))
    .await?;
    let Some(mut terms) = terms.into_iter().collect::<Option<Vec<_>>>() else {
        return Ok(None);
    };
    let mut left = MAX_ROWS - terms.iter().map(|term| term.rows.len()).sum::<usize>();
    let mut heap = ScoreCollector::new(k);
    loop {
        let floor = heap.threshold();
        let plan: Vec<_> = terms
            .iter()
            .enumerate()
            .map(|(i, t)| t.next_range(floor, |v| upper(&terms, i, v)))
            .collect();
        if plan.iter().all(Range::is_empty) {
            break;
        }
        for r in &plan {
            charge(&mut left, r.len())?;
        }
        futures::future::try_join_all(terms.iter_mut().zip(plan).map(|(term, range)| async move {
            if range.is_empty() {
                return Ok::<(), Error>(());
            }
            term.next = range.end;
            term.extend(reader, range).await?;
            term.sort()
        }))
        .await?;
        heap = collect(&terms, all, k);
    }
    // Resolve short lists first. A list whose prefix was pruned is already
    // complete for every document that can still win. `heap` always covers
    // the rows of every term, so its threshold stays a valid floor.
    let mut order: Vec<_> = (0..terms.len()).collect();
    order.sort_by_key(|&i| terms[i].layout.pages.len());
    let mut known = [false; MAX_TERMS];
    let mut lead: Option<usize> = None;
    let mut requests = 384;
    for (step, i) in order.into_iter().enumerate() {
        let term = &terms[i];
        if term.next == term.layout.ordered && term.next < term.layout.pages.len() {
            let join = Residual {
                terms: &terms,
                index: i,
                known,
                lead,
                all,
            };
            let floor = heap.threshold();
            let plan = join.plan(floor);
            let mut added = Vec::new();
            let mut confirmed = ScoreCollector::new(k);
            let mut cursor = 0;
            let pages = &term.layout.pages;
            while cursor < plan.len() {
                let cutoff = floor.max(confirmed.threshold());
                let mut stop = cursor;
                let mut selected = Vec::new();
                // Probe the strongest intervals first. After two small waves
                // use document order to combine neighboring reads.
                let wave = if cursor < 32 && lead.is_some() {
                    16
                } else {
                    plan.len()
                };
                while stop < plan.len() && stop - cursor < wave && plan[stop].1 >= cutoff {
                    selected.push(plan[stop].0);
                    stop += 1;
                }
                if selected.is_empty() {
                    break;
                }
                cursor = stop;
                selected.sort_unstable();
                let ranges = coalesce(pages, &selected);
                if ranges.len() > requests {
                    return Err(Error::Query(
                        "impact posting range count exceeds query budget".into(),
                    ));
                }
                requests -= ranges.len();
                read_ranges(
                    reader,
                    term.base,
                    pages,
                    &ranges,
                    &selected,
                    |page, rows| {
                        let max = term.weight.upper(page);
                        for row in rows {
                            let score = term.weight.score(row.tf, row.len);
                            if !score.is_finite() || score > max {
                                return Err(invalid());
                            }
                            if upper(&terms, i, score) < cutoff {
                                continue;
                            }
                            if let Some(bound) = join.bound(row.doc, score)
                                && bound >= cutoff
                            {
                                if step + 1 == terms.len() {
                                    confirmed.insert(row.doc, bound);
                                }
                                if added.len() >= left {
                                    return Err(working_limit());
                                }
                                added.push((row.doc, score));
                            }
                        }
                        Ok(())
                    },
                )
                .await?;
            }
            if !added.is_empty() {
                left -= added.len();
                terms[i].rows.extend(added);
                terms[i].sort()?;
                heap = collect(&terms, all, k);
            }
        }
        known[i] = true;
        if (all || upper(&terms, i, 0.) < heap.threshold())
            && lead.is_none_or(|l| terms[l].rows.len() > terms[i].rows.len())
        {
            lead = Some(i);
        }
    }
    Ok(Some(heap.into_scored_docs()))
}

fn working_limit() -> Error {
    Error::Query("impact posting working set exceeds query budget".into())
}

struct Residual<'a> {
    terms: &'a [Term],
    index: usize,
    known: [bool; MAX_TERMS],
    lead: Option<usize>,
    all: bool,
}
impl Residual<'_> {
    fn bound(&self, doc: u32, score: f32) -> Option<f32> {
        let mut sum = 0.;
        for (i, t) in self.terms.iter().enumerate() {
            sum += if i == self.index {
                score
            } else if !self.known[i] {
                t.max()
            } else if let Ok(j) = t.rows.binary_search_by_key(&doc, |r| r.0) {
                t.rows[j].1
            } else if self.all || self.lead == Some(i) {
                return None;
            } else {
                0.
            };
        }
        Some(sum)
    }
    fn plan(&self, floor: f32) -> Vec<(usize, f32)> {
        let term = &self.terms[self.index];
        let mut plan = Vec::new();
        let mut lo = 0;
        for (i, page) in term.layout.pages.iter().enumerate().skip(term.next) {
            let best = term.weight.upper(page);
            let bound = if let Some(l) = self.lead {
                let source = &self.terms[l].rows;
                let hi = source.partition_point(|r| r.0 <= page.last);
                let mut maximum = f32::NEG_INFINITY;
                for &(doc, s) in &source[lo..hi] {
                    if self.terms.len() == 2 && s + best < floor {
                        continue;
                    }
                    if let Some(sum) = self.bound(doc, best)
                        && sum >= floor
                        && sum > maximum
                        && term.rows.binary_search_by_key(&doc, |r| r.0).is_err()
                    {
                        maximum = sum;
                    }
                }
                lo = hi;
                maximum
            } else {
                upper(self.terms, self.index, best)
            };
            if bound >= floor {
                plan.push((i, bound));
            }
        }
        plan.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        plan
    }
}

/// Cover short gaps to trade a bounded amount of overfetch for fewer round trips.
fn coalesce(pages: &[Page], selected: &[usize]) -> Vec<Range<usize>> {
    let mut ranges: Vec<Range<usize>> = Vec::new();
    for &i in selected {
        if let Some(r) = ranges.last_mut()
            && pages[i].start - pages[r.end - 1].end <= 12 << 10
            && pages[i].end - pages[r.start].start <= 512 << 10
        {
            r.end = i + 1;
        } else {
            ranges.push(i..i + 1);
        }
    }
    ranges
}

/// The payload of adjacent pages.
async fn read_extent(reader: &SegmentReader, base: u64, pages: &[Page]) -> Result<OwnedBytes> {
    let (Some(first), Some(last)) = (pages.first(), pages.last()) else {
        return Ok(OwnedBytes::empty());
    };
    let len = last.end - first.start;
    let raw = reader
        .read_postings(
            base.checked_add(first.start.into()).ok_or_else(invalid)?,
            len.into(),
        )
        .await?;
    if raw.len() != len as usize {
        return Err(invalid());
    }
    Ok(raw)
}

/// Decode `page` from an extent that begins at `start`.
fn decode_page(
    page: &Page,
    raw: &[u8],
    start: u32,
    docs: u32,
    scratch: &mut Vec<Row>,
) -> Result<()> {
    scratch.clear();
    page.decode(
        &raw[(page.start - start) as usize..(page.end - start) as usize],
        docs,
        scratch,
    )
}

/// Read every page in order, at most `MAX_RANGE` bytes at a time.
async fn read_pages(
    reader: &SegmentReader,
    base: u64,
    mut pages: &[Page],
    mut emit: impl FnMut(&Page, &[Row]) -> Result<()>,
) -> Result<()> {
    let mut scratch = Vec::with_capacity(BLOCK);
    while let Some(first) = pages.first() {
        let start = first.start;
        let count = pages.partition_point(|p| p.end - start <= MAX_RANGE).max(1);
        let (extent, rest) = pages.split_at(count);
        let raw = read_extent(reader, base, extent).await?;
        for page in extent {
            decode_page(page, &raw, start, reader.num_docs(), &mut scratch)?;
            emit(page, &scratch)?;
        }
        pages = rest;
    }
    Ok(())
}

/// Read coalesced `ranges` in small concurrent batches and decode only the
/// `selected` pages (ascending). A bridged gap may hold pages that cannot
/// match or that an earlier wave already covered.
async fn read_ranges(
    reader: &SegmentReader,
    base: u64,
    pages: &[Page],
    ranges: &[Range<usize>],
    selected: &[usize],
    mut emit: impl FnMut(&Page, &[Row]) -> Result<()>,
) -> Result<()> {
    let mut scratch = Vec::with_capacity(BLOCK);
    for group in ranges.chunks(FileHandle::MAX_BATCH_CONCURRENCY) {
        let extents = futures::future::try_join_all(
            group
                .iter()
                .map(|range| read_extent(reader, base, &pages[range.clone()])),
        )
        .await?;
        for (range, raw) in group.iter().zip(extents) {
            let start = pages[range.start].start;
            for index in range.clone() {
                if selected.binary_search(&index).is_ok() {
                    let page = &pages[index];
                    decode_page(page, &raw, start, reader.num_docs(), &mut scratch)?;
                    emit(page, &scratch)?;
                }
            }
        }
    }
    Ok(())
}

/// Equal first keys on consecutive ranked pages prove that the earlier
/// page contains a single (TF, length) run, in ascending document order.
/// Never use this inference across the boundary into the residual pages.
fn prefix_spans(pages: &[Page], docs: &[u32], lengths: u64) -> Vec<Range<usize>> {
    let mut spans: Vec<Range<usize>> = Vec::new();
    let mut bytes = 0;
    for (i, p) in pages.iter().enumerate() {
        if p.last < docs[0] || (p.lengths != 0 && p.lengths & lengths == 0) {
            continue;
        }
        let same = |q: &Page| (q.best_tf, q.best_len) == (p.best_tf, p.best_len);
        if pages.get(i + 1).is_some_and(same) {
            let start = if i > 0 && same(&pages[i - 1]) {
                docs.partition_point(|&d| d <= pages[i - 1].last)
            } else {
                0
            };
            if docs.get(start).is_none_or(|&d| d > p.last)
                || impact::length_bit(p.best_len) & lengths == 0
            {
                continue;
            }
        }
        bytes += p.end - p.start;
        if let Some(prev) = spans.last_mut()
            && prev.end == i
        {
            prev.end += 1;
        } else {
            spans.push(i..i + 1);
        }
    }
    // Sparse probes fit in one small concurrent batch. For scattered or
    // dense candidates keep the largest gap open, covering the remainder
    // in at most two spans (each still subject to MAX_RANGE).
    if spans.len() > 2 && (spans.len() > 8 || bytes > 512 << 10) {
        let split = (1..spans.len())
            .max_by_key(|&i| pages[spans[i].start].start - pages[spans[i - 1].end - 1].end)
            .unwrap();
        return vec![
            spans[0].start..spans[split - 1].end,
            spans[split].start..spans.last().unwrap().end,
        ];
    }
    spans
}

/// Residual pages whose disjoint ID intervals can hold a candidate that the
/// ranked prefix did not contain. `found` and `docs` ascend.
fn residual_pages(layout: &Layout, docs: &[u32], found: &[(u32, u32)]) -> Vec<usize> {
    let mut selected = Vec::new();
    let mut page = layout.ordered;
    for doc in docs {
        if found.binary_search_by_key(doc, |row| row.0).is_ok() {
            continue;
        }
        page += layout.pages[page..].partition_point(|p| p.last < *doc);
        if page == layout.pages.len() {
            break;
        }
        if selected.last() != Some(&page) {
            selected.push(page);
        }
    }
    selected
}

/// A rare lead already gives us the complete set of possible document IDs.
/// The ranked prefix overlaps every ID range, but residual pages are disjoint.
pub(crate) async fn probe(
    reader: &SegmentReader,
    field: crate::Field,
    info: &TermInfo,
    docs: &[u32],
) -> Result<Vec<(u32, u32)>> {
    if docs.is_empty() {
        return Ok(vec![]);
    }
    if docs.windows(2).any(|p| p[0] >= p[1]) {
        return Err(invalid());
    }
    let (base, layout) = open_layout(reader, info).await?;
    let prefix = &layout.pages[..layout.ordered];
    let mut lengths = u64::MAX;
    if prefix[0].lengths != 0
        && let Some(norms) = reader.doc_lengths(field)
    {
        lengths = 0;
        for &doc in docs {
            let Some(len) = norms.probe_length(doc, docs.len() == 1).await? else {
                // A missing norm must never rule out a candidate.
                lengths = u64::MAX;
                break;
            };
            lengths |= impact::length_bit(len);
        }
    }
    let keep = |rows: &[Row], found: &mut Vec<(u32, u32)>| {
        for row in rows {
            if docs.binary_search(&row.doc).is_ok() {
                found.push((row.doc, row.tf));
            }
        }
        if found.len() > docs.len() {
            return Err(invalid());
        }
        Ok(())
    };
    let spans = prefix_spans(prefix, docs, lengths);
    let matches = futures::future::try_join_all(spans.into_iter().map(|span| async move {
        let mut found = Vec::new();
        read_pages(reader, base, &prefix[span], |_, rows| {
            keep(rows, &mut found)
        })
        .await?;
        Ok::<_, Error>(found)
    }))
    .await?;
    let mut found = matches.concat();
    found.sort_unstable();
    let selected = residual_pages(&layout, docs, &found);
    let ranges = coalesce(&layout.pages, &selected);
    read_ranges(
        reader,
        base,
        &layout.pages,
        &ranges,
        &selected,
        |_, rows| keep(rows, &mut found),
    )
    .await?;
    found.sort_unstable();
    if found.windows(2).any(|p| p[0].0 == p[1].0) {
        return Err(invalid());
    }
    Ok(found)
}

#[cfg(all(test, feature = "native"))]
mod tests {
    use super::*;
    use crate::structures::{BlockPostingList, PostingList};

    #[test]
    fn masks_and_id_fences_preserve_boundary_candidates() -> Result<()> {
        let count = (22 * BLOCK) as u32;
        let mut list = PostingList::with_capacity(count as usize);
        for doc in 0..count {
            list.push(doc, 1);
        }
        let blocks = BlockPostingList::from_posting_list(&list)?;
        let data = impact::encode(&blocks, count, |_| 10, |_, _| 1.)?;
        let mut pages = Layout::open(&data, count, count, data.len() as u64)?.pages;
        for lengths in [impact::length_bit(10), u64::MAX] {
            for doc in [0, BLOCK as u32 - 1, BLOCK as u32, count - 1] {
                let spans = prefix_spans(&pages, &[doc], lengths);
                assert!(spans.iter().any(|r| r.contains(&(doc as usize / BLOCK))));
                assert!(spans.iter().map(Range::len).sum::<usize>() <= 2);
            }
        }
        assert!(prefix_spans(&pages, &[0], impact::length_bit(9)).is_empty());
        // Nine disjoint runs exceed the sparse batch allowance. Keep
        // the largest hole between selected spans, covering every hit.
        for (i, page) in pages.iter_mut().enumerate() {
            page.best_tf = i as u32 + 1;
            page.lengths = if i % 2 == 0 && i != 6 && i != 8 { 1 } else { 2 };
        }
        assert_eq!(prefix_spans(&pages, &[0], 1), [0..5, 10..21]);
        Ok(())
    }

    #[test]
    fn residual_pages_skip_prefix_matches_and_cover_every_other_candidate() -> Result<()> {
        let count = (4 * BLOCK) as u32;
        let mut list = PostingList::with_capacity(count as usize);
        for doc in 0..count {
            list.push(doc, 1);
        }
        let blocks = BlockPostingList::from_posting_list(&list)?;
        let data = impact::encode(&blocks, count, |_| 10, |_, _| 1.)?;
        let mut layout = Layout::open(&data, count, count, data.len() as u64)?;
        // The pages partition the IDs. Treat all but the first as residual.
        layout.ordered = 1;
        let block = BLOCK as u32;
        let docs = [5, block, 2 * block - 1, 3 * block, count + 7];
        assert_eq!(residual_pages(&layout, &docs, &[(5, 1)]), [1, 3]);
        assert_eq!(residual_pages(&layout, &docs[1..3], &[(block, 1)]), [1]);
        assert!(residual_pages(&layout, &docs[1..2], &[(block, 1)]).is_empty());
        assert!(residual_pages(&layout, &docs[4..], &[]).is_empty());
        Ok(())
    }

    #[test]
    fn coalesced_ranges_are_bounded_and_incomplete_joins_cannot_set_a_floor() -> Result<()> {
        let mut list = PostingList::with_capacity(3 * BLOCK);
        for doc in 0..(3 * BLOCK) as u32 {
            list.push(doc, 1);
        }
        let docs = (3 * BLOCK) as u32;
        let blocks = BlockPostingList::from_posting_list(&list)?;
        let data = impact::encode(&blocks, docs, |_| 10, |_, _| 1.)?;
        let layout = || {
            Layout::open(
                &data[..impact::directory_size(docs)?],
                docs,
                docs,
                data.len() as u64,
            )
        };
        let mut pages = layout()?.pages;
        let ranges = coalesce(&pages, &[0, 2]);
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0], 0..3);
        pages[2].start += 13 << 10;
        pages[2].end += 13 << 10;
        assert_eq!(coalesce(&pages, &[0, 2]), [0..1, 2..3]);
        let make = |rows| -> Result<Term> {
            Ok(Term {
                base: 0,
                maximum: 1.,
                layout: layout()?,
                weight: Weight {
                    params: Bm25Params::default(),
                    avg: 10.,
                    idf: 1.,
                },
                next: 0,
                rows,
            })
        };
        let terms = [
            make(vec![(1, 3.), (2, 2.)])?,
            make(vec![(1, 2.)])?,
            make(vec![])?,
        ];
        let mut known = [false; MAX_TERMS];
        known[..2].fill(true);
        let mut join = Residual {
            terms: &terms,
            index: 2,
            known,
            lead: Some(0),
            all: true,
        };
        assert_eq!(join.bound(1, 1.), Some(6.));
        assert_eq!(join.bound(2, 1.), None);
        assert_eq!(join.plan(6.), [(0, 6.)]);
        join.all = false;
        assert_eq!(join.bound(2, 1.), Some(3.));
        assert_eq!(join.bound(3, 1.), None);
        Ok(())
    }
}
