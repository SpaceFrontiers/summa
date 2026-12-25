//! Exact MaxScore over a bounded union of short lists and one long list.
//! Only the final scorer can publish a threshold. The provisional heap is
//! local, and proves a lower bound since all missing contributions are positive.
use super::{
    Bm25Params, MaxScoreExecutor, ScorerOptions, TermQueryInfo, bm25::PreparedBounds, term,
};
use crate::Result;
use crate::segment::SegmentReader;
use crate::structures::{BlockPostingList, PostingList, TERMINATED};
use futures::{StreamExt, stream};

const MAX_SHORT_DOCS: usize = 512;

pub(super) async fn plan(
    reader: &SegmentReader,
    infos: &[TermQueryInfo],
    average: f32,
    limit: usize,
    options: &ScorerOptions,
) -> Result<Option<Vec<(BlockPostingList, f32)>>> {
    let field = infos[0].field;
    if !(1..=MAX_SHORT_DOCS).contains(&limit)
        || !(2..=16).contains(&infos.len())
        || !reader.has_lazy_postings()
        || reader.has_text_mapping(field)
        || reader.alive_docs().is_some()
        || options.eligibility.is_some()
        || options.collect_positions
        || options
            .shared_threshold
            .as_ref()
            .and_then(super::SharedThreshold::deadline)
            .is_some()
        || infos.iter().any(|info| info.weight != 1.0)
    {
        return Ok(None);
    }
    let mut terms = Vec::with_capacity(infos.len());
    let lookups: Vec<_> = infos
        .iter()
        .map(|info| async move { (info, reader.text_term_info(field, &info.term).await) })
        .collect();
    let mut lookups = stream::iter(lookups).buffered(reader.term_lookup_width());
    while let Some((info, metadata)) = lookups.next().await {
        let Some(metadata) = metadata? else {
            continue;
        };
        let (idf, _) = term::compute_term_idf_from_df(
            metadata.doc_freq(),
            field,
            reader,
            options.global_stats.as_ref(),
            &info.term,
        );
        if !idf.is_finite() || idf <= 0.0 {
            return Ok(None);
        }
        terms.push((metadata, idf));
    }
    if terms.len() < 2 {
        return Ok(None);
    }
    let dense = (0..terms.len())
        .max_by_key(|&i| terms[i].0.doc_freq())
        .unwrap();
    let (long, idf) = terms.remove(dense);
    let count: u64 = terms
        .iter()
        .map(|(term, _)| u64::from(term.doc_freq()))
        .sum();
    if long.doc_freq() < 4096 || !(limit as u64..=MAX_SHORT_DOCS as u64).contains(&count) {
        return Ok(None);
    }
    let params = Bm25Params::for_field(reader.schema(), field);
    let Some(bounds) = PreparedBounds::new(params, u32::MAX, idf, average) else {
        return Ok(None);
    };
    let mut lists = Vec::with_capacity(terms.len() + 1);
    let mut docs = Vec::with_capacity(count as usize);
    for (info, weight) in terms {
        let list = reader.read_text_postings(field, &info).await?;
        let mut cursor = list.iterator();
        let before = docs.len();
        while cursor.doc() != TERMINATED && docs.len() <= count as usize {
            docs.push(cursor.doc());
            cursor.advance();
        }
        reader.check_posting_integrity()?;
        if docs.len() - before != info.doc_freq() as usize || docs.len() > count as usize {
            return Err(crate::Error::Corruption(
                "short list disagrees with dictionary".into(),
            ));
        }
        lists.push((list, weight));
    }
    docs.sort_unstable();
    docs.dedup();
    if docs.len() >= limit {
        let provisional = MaxScoreExecutor::text(
            lists.clone(),
            average,
            limit,
            reader.doc_lengths(field),
            params,
            1.0,
        )
        .execute_sync()?;
        reader.check_posting_integrity()?;
        if let Some(last) = provisional.get(limit - 1) {
            let threshold = super::scoring::conservative_threshold(last.score, infos.len());
            // A block may contain a winner either because it intersects a
            // short list, or because it can win without any other term.
            let has_lengths = reader.doc_lengths(field).is_some();
            let competitive =
                |tf, len| bounds.pair(tf, if has_lengths { len } else { 0 }) >= threshold;
            if threshold.is_finite()
                && threshold > 0.0
                && let Some(rows) = reader
                    .probe_text_blocks(field, &long, &docs, Some(&competitive))
                    .await?
            {
                log::debug!(
                    "Remote MaxScore: retained {} of {} postings",
                    rows.len(),
                    long.doc_freq()
                );
                if !rows.is_empty() {
                    let mut list = PostingList::with_capacity(rows.len());
                    for (doc, tf) in rows {
                        list.push(doc, tf);
                    }
                    lists.insert(dense, (BlockPostingList::from_posting_list(&list)?, idf));
                }
                return Ok(Some(lists));
            }
        }
    }
    // Reuse the short lists even when no safe floor or cheap range plan exists.
    lists.insert(dense, (reader.read_text_postings(field, &long).await?, idf));
    Ok(Some(lists))
}
