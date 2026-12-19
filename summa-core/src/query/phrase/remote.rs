//! Bound positional I/O by the complete intersection of a selective phrase.
use super::*;

pub(super) async fn load(
    reader: &SegmentReader,
    field: Field,
    terms: &[Vec<u8>],
    options: &super::super::ScorerOptions,
) -> crate::Result<Option<Vec<(BlockPostingList, TermPositions)>>> {
    let mut rarest = u32::MAX;
    if reader.has_lazy_positions() {
        for term in terms {
            let df = reader.text_doc_freq(field, term).await?;
            if df == 0 || options.stop_if_expired() {
                return Ok(None);
            }
            rarest = rarest.min(df);
        }
    }
    let mut data = Vec::with_capacity(terms.len());
    if rarest > 256 || terms.len() > 16 || reader.has_text_mapping(field) {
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
    }
    let mut lists = Vec::with_capacity(terms.len());
    for term in terms {
        let Some(list) = reader.get_postings(field, term).await? else {
            return Ok(None);
        };
        lists.push(list);
    }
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
    let mut spans = Vec::with_capacity(docs.len());
    for (term, list) in terms.iter().zip(lists) {
        spans.clear();
        if list.has_position_cursors() {
            let mut it = list.iterator();
            for &doc in &docs {
                if it.seek(doc) != doc {
                    return Err(crate::Error::Corruption(
                        "inconsistent phrase candidate".into(),
                    ));
                }
                spans.push(it.position_range());
            }
        }
        let Some(positions) = reader.positions_for_candidates(field, term, &spans).await? else {
            return Ok(None);
        };
        data.push((list, positions));
    }
    Ok(Some(data))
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
    let mut infos = Vec::new();
    let mut idf = 0.;
    for key in &q.terms {
        let Some(info) = reader.text_term_info(field, key).await? else {
            return Ok(None);
        };
        if !info.is_impact() || info.position_info().is_none() {
            return Ok(None);
        }
        idf += term::compute_term_idf_from_df(info.doc_freq(), field, reader, None, key).0;
        infos.push(info);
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
    let mut lead = Vec::with_capacity(infos[small].doc_freq() as usize);
    let mut candidates = Vec::new();
    let mut next = 0;
    for index in [small, 1 - small] {
        let info = &infos[index];
        let (base, size) = info.external_info().ok_or_else(invalid)?;
        let raw = reader.read_postings(base, size).await?;
        let mut cursor = 0u64;
        visit(&raw, info.doc_freq(), reader.num_docs(), |row| {
            if index == small {
                lead.push((row, cursor));
            } else {
                while next < lead.len() && lead[next].0.doc < row.doc {
                    next += 1;
                }
                if let Some(&(other, start)) = lead.get(next)
                    && other.doc == row.doc
                {
                    if other.len != row.len {
                        return Err(invalid());
                    }
                    let mut tf = [row.tf; 2];
                    let mut cursors = [cursor; 2];
                    tf[small] = other.tf;
                    cursors[small] = start;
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
            }
            cursor += u64::from(row.tf);
            Ok(())
        })?;
    }
    drop(lead);
    candidates.sort_unstable_by(|a, b| b.bound.total_cmp(&a.bound).then(a.doc.cmp(&b.doc)));
    let mut heap = ScoreCollector::new(k);
    let mut full = [None, None];
    let (mut left, mut right) = (Vec::new(), Vec::new());
    let mut start = 0;
    while start < candidates.len() && candidates[start].bound >= heap.threshold() {
        let end = match start {
            0 => 32,
            32 => 128,
            _ => candidates.len(),
        }
        .min(candidates.len());
        let batch = &mut candidates[start..end];
        batch.sort_unstable_by_key(|c| c.doc);
        let mut streams = Vec::with_capacity(2);
        for (i, saved) in full.iter_mut().enumerate() {
            if let Some(stream) = saved.take() {
                streams.push(stream);
                continue;
            }
            let spans: Vec<_> = batch
                .iter()
                .take(128)
                .map(|c| (c.cursors[i], c.tf[i]))
                .collect();
            let spans = if batch.len() > 128 { &[][..] } else { &spans };
            let pos = reader
                .positions_for_candidates(field, &q.terms[i], spans)
                .await?
                .ok_or_else(invalid)?;
            streams.push((pos.is_selected(), pos.into_cursor()));
        }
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
        for (saved, stream) in full.iter_mut().zip(streams) {
            if !stream.0 {
                *saved = Some(stream);
            }
        }
        start = end;
    }
    Ok(Some(heap.into_scored_docs()))
}
