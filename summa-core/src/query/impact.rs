//! Progressive top-k for sealed plain-text postings. Every partial OR
//! score is a lower bound. For AND, only complete matches set the floor.
use super::{Bm25Params, Query, QueryDecomposition, ScoreCollector, ScoredDoc, bm25_idf};
use crate::segment::SegmentReader;
use crate::structures::{
    TermInfo,
    postings::impact::{self, BLOCK, Layout, Page, invalid},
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

struct Term {
    base: u64,
    layout: Layout,
    weight: Weight,
    // End of the decoded prefix. Subsequent pages are in document order.
    next: usize,
    rows: Vec<(u32, f32)>,
}
impl Term {
    async fn open(reader: &SegmentReader, info: &TermInfo, weight: Weight) -> Result<Self> {
        let (base, len) = info.external_info().ok_or_else(invalid)?;
        let size = impact::directory_size(info.doc_freq())?;
        if size as u64 > len {
            return Err(invalid());
        }
        let bytes = reader.read_postings(base, size as u64).await?;
        let layout = Layout::open(&bytes, info.doc_freq(), reader.num_docs(), len)?;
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
            layout,
            weight,
            next: 0,
            rows: Vec::new(),
        })
    }
    fn max(&self) -> f32 {
        self.weight.upper(&self.layout.pages[0])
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
    *left = left
        .checked_sub(blocks * BLOCK)
        .ok_or_else(|| Error::Query("impact posting working set exceeds query budget".into()))?;
    Ok(())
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
    let mut input = Vec::new();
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
        let Some(info) = reader.text_term_info(term.field, &term.term).await? else {
            return Ok(None);
        };
        if !info.is_impact() {
            return Ok(None);
        }
        input.push((info, term.term));
    }
    let field = field.unwrap();
    let params = Bm25Params::for_field(reader.schema(), field);
    let avg = reader.avg_field_len(field);
    let mut terms = futures::future::try_join_all(input.iter().map(|(info, key)| async move {
        let (tail, term) = futures::try_join!(
            reader.checked_rank_tail(field, key, info),
            Term::open(
                reader,
                info,
                Weight {
                    params,
                    avg,
                    idf: bm25_idf(info.doc_freq() as f32, reader.text_corpus_size(field)),
                },
            )
        )?;
        tail.ok_or_else(invalid)?;
        Ok::<_, Error>(term)
    }))
    .await?;
    let mut left = MAX_ROWS;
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
    // A residual page can be omitted if its maximum cannot compete or
    // an already complete required list has no candidate within its ID range.
    let floor = heap.threshold();
    let mut order: Vec<_> = (0..terms.len()).collect();
    order.sort_by_key(|&i| terms[i].layout.pages.len());
    let mut lead: Option<usize> = None;
    for i in order {
        if terms.len() == 2
            && let Some(l) = lead
            && terms[i].next == terms[i].layout.ordered
            && terms[i].next < terms[i].layout.pages.len()
        {
            let mut confirmed = collect(&terms, true, k);
            let (a, b) = terms.split_at_mut(1);
            let (target, source) = if l == 0 {
                (&mut b[0], &a[0])
            } else {
                (&mut a[0], &b[0])
            };
            verify_residual(reader, target, source, floor, &mut confirmed, &mut left).await?;
            continue;
        }
        let term = &terms[i];
        let mut ranges: Vec<Range<usize>> = Vec::new();
        if term.next == term.layout.ordered {
            let mut lo = 0;
            for (j, p) in term.layout.pages.iter().enumerate().skip(term.next) {
                let hi = p.last;
                let can_win = upper(&terms, i, term.weight.upper(p)) >= floor;
                let candidate = lead.is_none_or(|l| {
                    let rows = &terms[l].rows;
                    let first = rows.partition_point(|r| r.0 < lo);
                    rows[first..]
                        .iter()
                        .take_while(|r| r.0 <= hi)
                        .any(|&(_, s)| {
                            let bound = terms.iter().enumerate().fold(0., |sum, (j, t)| {
                                sum + if j == l {
                                    s
                                } else if j == i {
                                    term.weight.upper(p)
                                } else {
                                    t.max()
                                }
                            });
                            bound >= floor
                        })
                });
                if can_win && candidate {
                    if let Some(r) = ranges.last_mut()
                        && r.end == j
                    {
                        r.end += 1;
                    } else {
                        ranges.push(j..j + 1);
                    }
                }
                lo = hi + 1;
            }
        }
        let blocks = ranges.iter().map(Range::len).sum();
        charge(&mut left, blocks)?;
        if ranges.len() > 256 {
            return Err(Error::Query(
                "impact posting range count exceeds query budget".into(),
            ));
        }
        if blocks > 0 {
            terms[i].rows.reserve_exact(blocks * BLOCK);
            for r in ranges {
                terms[i].extend(reader, r).await?;
            }
            terms[i].sort()?;
        }
        if (all || upper(&terms, i, 0.) < floor)
            && lead.is_none_or(|l| terms[l].rows.len() > terms[i].rows.len())
        {
            lead = Some(i);
        }
    }
    Ok(Some(collect(&terms, all, k).into_scored_docs()))
}

/// Only one term remains unresolved. Rank its disjoint pages by the
/// strongest possible join, then tighten the floor using confirmed pairs.
/// A partial OR row must never occupy two places in the threshold heap.
async fn verify_residual(
    reader: &SegmentReader,
    target: &mut Term,
    source: &Term,
    floor: f32,
    confirmed: &mut ScoreCollector,
    left: &mut usize,
) -> Result<()> {
    let mut plan = Vec::new();
    let mut lo = 0;
    let mut seen = 0;
    for (i, page) in target.layout.pages.iter().enumerate().skip(target.next) {
        let hi = source.rows.partition_point(|r| r.0 <= page.last);
        let best = target.weight.upper(page);
        for &(doc, s) in &source.rows[lo..hi] {
            if s + best < floor {
                continue;
            }
            while seen < target.rows.len() && target.rows[seen].0 < doc {
                seen += 1;
            }
            if seen < target.rows.len() && target.rows[seen].0 == doc {
                continue;
            }
            if let Some((prev, bound)) = plan.last_mut()
                && *prev == i
            {
                *bound = f32::max(*bound, s + best);
            } else {
                plan.push((i, s + best));
            }
        }
        lo = hi;
    }
    plan.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut added = Vec::new();
    let mut requests = 0;
    for wave in plan.chunks(16) {
        let cutoff = confirmed.threshold().max(floor);
        let active = wave.partition_point(|p| p.1 >= cutoff);
        if active == 0 {
            break;
        }
        requests += active;
        if requests > 256 {
            return Err(Error::Query(
                "impact posting range count exceeds query budget".into(),
            ));
        }
        charge(left, active)?;
        let matches = futures::future::try_join_all(wave[..active].iter().map(|&(i, _)| {
            let page = &target.layout.pages[i];
            let weight = target.weight;
            let base = target.base;
            async move {
                let mut rows = Vec::new();
                read_pages(reader, base, std::slice::from_ref(page), |_, batch| {
                    for row in batch {
                        let score = weight.score(row.tf, row.len);
                        if !score.is_finite() || score > weight.upper(page) {
                            return Err(invalid());
                        }
                        if let Ok(j) = source.rows.binary_search_by_key(&row.doc, |r| r.0) {
                            let sum = source.rows[j].1 + score;
                            if sum >= cutoff {
                                rows.push((row.doc, score, sum));
                            }
                        }
                    }
                    Ok(())
                })
                .await?;
                Ok::<_, Error>(rows)
            }
        }))
        .await?;
        for (doc, score, sum) in matches.into_iter().flatten() {
            confirmed.insert(doc, sum);
            added.push((doc, score));
        }
    }
    if !added.is_empty() {
        target.rows.extend(added);
        target.sort()?;
    }
    Ok(())
}

async fn read_pages(
    reader: &SegmentReader,
    base: u64,
    pages: &[Page],
    mut emit: impl FnMut(&Page, &[impact::Row]) -> Result<()>,
) -> Result<()> {
    let mut scratch = Vec::with_capacity(BLOCK);
    let range = 0..pages.len();
    let mut i = 0;
    while i < range.end {
        let start = pages[i].start;
        let mut j = i + 1;
        while j < range.end && pages[j].end - start <= MAX_RANGE {
            j += 1;
        }
        let len = pages[j - 1].end - start;
        let raw = reader
            .read_postings(
                base.checked_add(start.into()).ok_or_else(invalid)?,
                len.into(),
            )
            .await?;
        if raw.len() != len as usize {
            return Err(invalid());
        }
        for page in &pages[i..j] {
            scratch.clear();
            page.decode(
                &raw[(page.start - start) as usize..(page.end - start) as usize],
                reader.num_docs(),
                &mut scratch,
            )?;
            emit(page, &scratch)?;
        }
        i = j;
    }
    Ok(())
}

/// A rare lead already gives us the complete set of possible document IDs.
/// The ranked prefix overlaps every ID range, but residual pages are disjoint.
pub(crate) async fn probe(
    reader: &SegmentReader,
    info: &TermInfo,
    docs: &[u32],
) -> Result<Vec<(u32, u32)>> {
    if docs.is_empty() {
        return Ok(vec![]);
    }
    if docs.windows(2).any(|p| p[0] >= p[1]) {
        return Err(invalid());
    }
    let (base, len) = info.external_info().ok_or_else(invalid)?;
    let size = impact::directory_size(info.doc_freq())?;
    if size as u64 > len {
        return Err(invalid());
    }
    let raw = reader.read_postings(base, size as u64).await?;
    let layout = Layout::open(&raw, info.doc_freq(), reader.num_docs(), len)?;
    let mut found = Vec::new();
    let mut filter = |_: &Page, rows: &[impact::Row]| {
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
    read_pages(reader, base, &layout.pages[..layout.ordered], &mut filter).await?;
    let mut lo = 0;
    for page in &layout.pages[layout.ordered..] {
        if docs
            .get(docs.partition_point(|&d| d < lo))
            .is_some_and(|&d| d <= page.last)
        {
            read_pages(reader, base, std::slice::from_ref(page), &mut filter).await?;
        }
        lo = page.last + 1;
    }
    found.sort_unstable();
    if found.windows(2).any(|p| p[0].0 == p[1].0) {
        return Err(invalid());
    }
    Ok(found)
}
