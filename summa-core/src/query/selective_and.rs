//! Ranked AND on lazy plain-text postings, bounded by the rarest required term.

use crate::segment::SegmentReader;
use crate::structures::postings::POSTING_BLOCK_SIZE;
use crate::structures::{TERMINATED, TermInfo};
use crate::{Field, Result};

use super::scoring::{LengthSource, ScoreCollector, ScoredDoc, score_text_run, text_normalization};
use super::{Bm25Params, ScorerOptions, TermQueryInfo, term};

// A longer lead falls back before any posting reads. The actual directory and
// payload ranges also have independent byte and request limits.
const MAX_CANDIDATES: u32 = 512;
const MIN_DENSE_DF: u32 = 4096;

pub(super) async fn execute(
    reader: &SegmentReader,
    field: Field,
    terms: &[TermQueryInfo],
    metadata: &[TermInfo],
    limit: usize,
    options: &ScorerOptions,
) -> Result<Option<Vec<ScoredDoc>>> {
    let mut order: Vec<_> = (0..metadata.len()).collect();
    order.sort_unstable_by_key(|&i| (metadata[i].doc_freq(), i));
    let lead = order[0];
    let lead_df = metadata[lead].doc_freq();
    if lead_df > MAX_CANDIDATES || metadata[*order.last().unwrap()].doc_freq() < MIN_DENSE_DF {
        return Ok(None);
    }
    if limit == 0 || options.stop_if_expired() {
        return Ok(Some(Vec::new()));
    }

    let rare_postings = reader.read_text_postings(field, &metadata[lead]).await?;
    let mut rare = rare_postings.iterator();
    let mut docs = Vec::with_capacity(lead_df as usize);
    let mut columns = vec![Vec::new(); terms.len()];
    let mut seen = 0;
    while rare.doc() != TERMINATED {
        let doc = rare.doc();
        seen += 1;
        if seen > lead_df {
            break;
        }
        if options
            .eligibility
            .as_ref()
            .is_none_or(|filter| filter.contains(doc))
        {
            docs.push(doc);
            columns[lead].push(rare.term_freq());
        }
        rare.advance();
    }
    reader.check_posting_integrity()?;
    if seen != lead_df || docs.windows(2).any(|window| window[0] >= window[1]) {
        return Err(crate::Error::Corruption(
            "rare posting list disagrees with the term dictionary or document order".into(),
        ));
    }

    for (position, &index) in order.iter().enumerate().skip(1) {
        if docs.is_empty() || options.stop_if_expired() {
            return Ok(Some(Vec::new()));
        }
        if let Some(&previous) = order[..position]
            .iter()
            .find(|&&prior| terms[prior].term == terms[index].term)
        {
            columns[index] = columns[previous].clone();
            continue;
        }
        let found = match reader
            .probe_text_blocks(field, &metadata[index], &docs, None)
            .await?
        {
            Some(rows) => docs
                .iter()
                .map(|doc| {
                    rows.binary_search_by_key(doc, |row| row.0)
                        .ok()
                        .map(|i| rows[i].1)
                })
                .collect::<Vec<_>>(),
            None => {
                log::debug!("Selective AND: reading full posting extent for required term");
                let list = reader.read_text_postings(field, &metadata[index]).await?;
                let mut cursor = list.iterator();
                let found = docs
                    .iter()
                    .map(|&doc| (cursor.seek(doc) == doc).then(|| cursor.term_freq()))
                    .collect();
                reader.check_posting_integrity()?;
                found
            }
        };
        let mut matches = found.iter();
        docs.retain(|_| matches.next().unwrap().is_some());
        for &previous in &order[..position] {
            let mut matches = found.iter();
            columns[previous].retain(|_| matches.next().unwrap().is_some());
        }
        columns[index] = found.into_iter().flatten().collect();
    }

    log::debug!(
        "BooleanQuery planner: selective AND, {} required terms",
        terms.len()
    );
    let mut collector = ScoreCollector::new(limit);
    collector.seed_threshold(options.initial_threshold);
    let params = Bm25Params::for_field(reader.schema(), field);
    let lengths = reader.doc_lengths(field).map(LengthSource::Docs);
    let scoring: Vec<_> = terms
        .iter()
        .zip(metadata)
        .map(|(info, metadata)| {
            let (idf, avg_len) = term::compute_term_idf_from_df(
                metadata.doc_freq(),
                field,
                reader,
                options.global_stats.as_ref(),
                &info.term,
            );
            let avg_len = avg_len.max(1.0);
            (idf, avg_len, text_normalization(lengths, params, avg_len))
        })
        .collect();
    let mut values = [0.0; POSTING_BLOCK_SIZE];
    for (batch, docs) in docs.chunks(POSTING_BLOCK_SIZE).enumerate() {
        if options.stop_if_expired() {
            break;
        }
        let start = batch * POSTING_BLOCK_SIZE;
        let mut totals = [0.0; POSTING_BLOCK_SIZE];
        // Preserve query order for the floating-point reduction.
        for (tfs, (idf, avg_len, normalization)) in columns.iter().zip(&scoring) {
            score_text_run(
                params,
                *idf,
                *avg_len,
                lengths,
                normalization.as_deref(),
                docs,
                &tfs[start..start + docs.len()],
                &mut values[..docs.len()],
            );
            for (total, &value) in totals.iter_mut().zip(&values[..docs.len()]) {
                *total += value;
            }
        }
        collector.insert_text_run(docs, &totals[..docs.len()]);
    }
    Ok(Some(collector.into_scored_docs()))
}
