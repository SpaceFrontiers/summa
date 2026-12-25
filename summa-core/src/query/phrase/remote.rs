//! Bound positional I/O by the complete intersection of a selective phrase.
use super::*;
use crate::directories::FileHandle;
use crate::structures::TermInfo;
use futures::{StreamExt, TryStreamExt, stream};

pub(super) async fn load(
    reader: &SegmentReader,
    field: Field,
    terms: &[Vec<u8>],
    options: &super::super::ScorerOptions,
) -> crate::Result<Option<Vec<(BlockPostingList, TermPositions)>>> {
    let mut infos: Vec<TermInfo> = Vec::new();
    if reader.has_lazy_positions() && terms.len() <= 16 && !reader.has_text_mapping(field) {
        infos.reserve_exact(terms.len());
        // Materialized futures keep borrowed closures out of the Send bound.
        let lookups: Vec<_> = terms
            .iter()
            .map(|term| reader.text_term_info(field, term))
            .collect();
        let mut lookups = stream::iter(lookups).buffered(reader.term_lookup_width());
        while let Some(info) = lookups.next().await {
            let Some(info) = info? else {
                return Ok(None);
            };
            if options.stop_if_expired() {
                return Ok(None);
            }
            infos.push(info);
        }
    }
    let rarest = infos.iter().map(TermInfo::doc_freq).min();
    let Some(rarest) = rarest.filter(|&df| df <= 256) else {
        let mut data = Vec::with_capacity(terms.len());
        for term in terms {
            let (postings, positions) = futures::join!(
                reader.get_postings(field, term),
                reader.get_positions(field, term)
            );
            match (postings?, positions?) {
                (Some(p), Some(pos)) => data.push((p, pos)),
                _ => return Ok(None),
            }
        }
        return Ok(Some(data));
    };
    let reads: Vec<_> = infos
        .iter()
        .map(|info| reader.read_text_postings(field, info))
        .collect();
    let lists: Vec<_> = stream::iter(reads)
        .buffered(FileHandle::MAX_BATCH_CONCURRENCY)
        .try_collect()
        .await?;
    // Keep original list statistics, offsets and order for the ordinary scorer.
    let lead = lists.iter().min_by_key(|l| l.doc_count()).unwrap();
    let mut docs = Vec::with_capacity(rarest as usize);
    {
        let mut iter = lead.iterator();
        while iter.doc() != TERMINATED {
            if docs.len() >= 256 {
                return Err(crate::Error::Corruption(
                    "phrase lead exceeds dictionary frequency".into(),
                ));
            }
            docs.push(iter.doc());
            iter.advance();
        }
    }
    for list in &lists {
        let mut iter = list.iterator();
        docs.retain(|&doc| iter.seek(doc) == doc);
        reader.check_posting_integrity()?;
        if docs.is_empty() || options.stop_if_expired() {
            return Ok(None);
        }
    }
    let spans = lists
        .iter()
        .map(|list| {
            if !list.has_position_cursors() {
                return Ok(Vec::new());
            }
            let mut it = list.iterator();
            docs.iter()
                .map(|&doc| {
                    if it.seek(doc) != doc {
                        return Err(crate::Error::Corruption(
                            "inconsistent phrase candidate".into(),
                        ));
                    }
                    Ok(it.position_range())
                })
                .collect()
        })
        .collect::<crate::Result<Vec<Vec<_>>>>()?;
    let reads: Vec<_> = infos
        .iter()
        .zip(&spans)
        .map(|(info, spans)| reader.read_term_positions(info, spans))
        .collect();
    let positions: Vec<_> = stream::iter(reads)
        .buffered(FileHandle::MAX_BATCH_CONCURRENCY)
        .try_collect()
        .await?;
    Ok(positions
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .map(|positions| lists.into_iter().zip(positions).collect()))
}

/// Phrase frequency cannot exceed the number of starts in the first term.
/// Restore the original TF cursors before requesting any position payload.
pub(in crate::query) async fn rank_impact(
    reader: &SegmentReader,
    q: &PhraseQuery,
    k: usize,
) -> crate::Result<Option<Vec<super::super::ScoredDoc>>> {
    use super::super::{Bm25Params, ScoreCollector, term};
    use crate::structures::postings::impact::{invalid, visit};
    let field = q.field;
    if q.terms.len() != 2
        || q.offsets.len() != 2
        || q.offsets[1] <= q.offsets[0]
        || q.word_pair(reader).is_some()
        || reader.has_text_mapping(field)
        || !reader.has_lazy_positions()
    {
        return Ok(None);
    }
    PhraseQuery::validate_positions(reader.schema(), field)?;
    let Some(infos) = super::super::impact::term_infos(reader, field, &q.terms).await? else {
        return Ok(None);
    };
    let mut idf = 0.;
    for (key, info) in q.terms.iter().zip(&infos) {
        if info.position_info().is_none() {
            return Ok(None);
        }
        idf += term::compute_term_idf_from_df(info.doc_freq(), field, reader, None, key).0;
    }
    let small = usize::from(infos[1].doc_freq() < infos[0].doc_freq());
    if infos[small].doc_freq() > 2 << 20 || infos[1 - small].doc_freq() > 10 << 20 {
        return Ok(None);
    }
    let avg = reader.avg_field_len(field);
    let params = Bm25Params::for_field(reader.schema(), field);
    let score = |tf: u32, length: u16| params.score(tf as f32, idf, f32::from(length.max(1)), avg);
    struct Candidate {
        doc: u32,
        len: u16,
        bound: f32,
        cursors: [u64; 2],
        tf: [u32; 2],
    }
    let extent = async |info: &TermInfo| {
        let (base, size) = info.external_info().ok_or_else(invalid)?;
        reader.read_postings(base, size).await
    };
    let (raw_lead, raw_other) =
        futures::try_join!(extent(&infos[small]), extent(&infos[1 - small]))?;
    let mut lead = Vec::with_capacity(infos[small].doc_freq() as usize);
    visit(
        &raw_lead,
        infos[small].doc_freq(),
        reader.num_docs(),
        |row| {
            lead.push(row);
            Ok(())
        },
    )?;
    drop(raw_lead);
    let mut candidates = Vec::new();
    // Position cursors of both lists at their current rows.
    let (mut next, mut lead_cursor, mut cursor) = (0, 0u64, 0u64);
    visit(
        &raw_other,
        infos[1 - small].doc_freq(),
        reader.num_docs(),
        |row| {
            while let Some(skipped) = lead.get(next).filter(|other| other.doc < row.doc) {
                lead_cursor += u64::from(skipped.tf);
                next += 1;
            }
            if let Some(other) = lead.get(next)
                && other.doc == row.doc
            {
                if other.len != row.len {
                    return Err(invalid());
                }
                let mut tf = [row.tf; 2];
                let mut cursors = [cursor; 2];
                tf[small] = other.tf;
                cursors[small] = lead_cursor;
                let max = score(tf[0], row.len);
                // Cover roundoff at the asymptote of the f32 BM25 curve.
                let bound = if tf[0] == 1 {
                    max
                } else {
                    max * (1. + 16. * f32::EPSILON)
                };
                candidates.push(Candidate {
                    doc: row.doc,
                    len: row.len,
                    bound,
                    cursors,
                    tf,
                });
            }
            cursor += u64::from(row.tf);
            Ok(())
        },
    )?;
    drop((lead, raw_other));
    candidates.sort_unstable_by(|a, b| b.bound.total_cmp(&a.bound).then(a.doc.cmp(&b.doc)));
    let mut heap = ScoreCollector::new(k);
    // Complete streams serve every later batch. Partial ones serve only their own.
    let mut full = [None, None];
    let (mut left, mut right) = (Vec::new(), Vec::new());
    let mut start = 0;
    while let Some(batch) = next_batch(&candidates[start..], start, |c| c.bound >= heap.threshold())
    {
        let batch = &mut candidates[start..start + batch];
        start += batch.len();
        batch.sort_unstable_by_key(|c| c.doc);
        let batch = &*batch;
        let [first, second] = &mut full;
        let load = async |i: usize, saved: &mut Option<_>| {
            if let Some(cursor) = saved.take() {
                return Ok((false, cursor));
            }
            let spans: Vec<_> = if batch.len() > MAX_SELECTED {
                Vec::new()
            } else {
                batch.iter().map(|c| (c.cursors[i], c.tf[i])).collect()
            };
            let positions = reader
                .read_term_positions(&infos[i], &spans)
                .await?
                .ok_or_else(invalid)?;
            Ok::<_, crate::Error>((positions.is_selected(), positions.into_cursor()))
        };
        let (a, b) = futures::try_join!(load(0, first), load(1, second))?;
        let mut streams = [a, b];
        for c in batch {
            if c.bound < heap.threshold() {
                continue;
            }
            for (i, buf) in [&mut left, &mut right].into_iter().enumerate() {
                if c.tf[i] > 1 << 20 || !streams[i].1.read_into(c.cursors[i], c.tf[i], buf) {
                    return Err(invalid());
                }
            }
            retain_exact_phrase_starts(&mut left, &right, q.offsets[1] - q.offsets[0]);
            if !left.is_empty() {
                heap.insert(c.doc, score(left.len() as u32, c.len));
            }
        }
        for (saved, (partial, cursor)) in full.iter_mut().zip(streams) {
            if !partial {
                *saved = Some(cursor);
            }
        }
    }
    Ok(Some(heap.into_scored_docs()))
}

/// Candidates addressed individually. A larger batch reads whole streams.
const MAX_SELECTED: usize = 128;

/// Length of the next batch of candidates in descending bound order, or None
/// once no bound can compete. The rest never reach the read plan, where they
/// could turn a few selected blocks into a complete position stream.
fn next_batch<T>(rest: &[T], done: usize, competitive: impl Fn(&T) -> bool) -> Option<usize> {
    let limit = match done {
        0 => 32,
        32 => 96,
        _ => rest.len(),
    };
    let count = rest[..limit.min(rest.len())].partition_point(competitive);
    (count > 0).then_some(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_grow_and_exclude_candidates_below_the_floor() {
        let bounds: Vec<f32> = (0..1000).map(|i| 1000. - i as f32).collect();
        let next = |done: usize, floor: f32| next_batch(&bounds[done..], done, |&b| b >= floor);
        assert_eq!(next(0, 0.), Some(32));
        assert_eq!(next(32, 0.), Some(96));
        assert_eq!(next(128, 0.), Some(872));
        // Equality stays eligible for document-ID ties.
        assert_eq!(next(128, 870.), Some(3));
        assert_eq!(next(32, 990.), None);
        assert_eq!(next(1000, 0.), None);
    }
}
