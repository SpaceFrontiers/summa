//! Late-interaction (MaxSim) reranking over a multi-valued dense field.
//!
//! A document stores one vector per token or group of tokens. Each query
//! vector scores its best match among them, and the document's score is the
//! sum of those. Candidates come from another query: nothing here nominates.
//! See `docs/maxsim-reranking.md`.

use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use futures::{StreamExt, TryStreamExt};
use rustc_hash::FxHashMap;

use super::{
    MAX_CONCURRENT_RERANK_SEGMENTS, PrecompQuery, RerankerConfig, apply_rrf, plan_flat_read_runs,
    read_flat_vector_runs, report_skipped_candidates, rerank_batch_len, reserve_rerank_vectors,
    score_batch_precomp,
};
use crate::query::{SearchResult, compare_search_results_desc};
use crate::structures::simd;

/// Query vectors of one request. Encoders pad or cut queries to 32–64 tokens.
pub const MAX_MAXSIM_QUERY_VECTORS: usize = 256;
/// Query vectors times stored vectors of one request: the work MaxSim adds to
/// the stored-vector and byte limits it shares with the other rerankers.
const MAX_MAXSIM_COMPARISONS: usize = 16_000_000;

/// The query vectors with what the kernels need computed once.
struct PreparedQuery<'a> {
    rows: Vec<PreparedRow<'a>>,
}

struct PreparedRow<'a> {
    vector: &'a [f32],
    inv_norm: f32,
    f16: Vec<u16>,
}

impl<'a> PreparedQuery<'a> {
    fn new(vectors: &'a [f32], dim: usize) -> Self {
        let rows = vectors
            .chunks_exact(dim)
            .map(|vector| {
                let norm = simd::dot_product_f32(vector, vector, dim);
                PreparedRow {
                    vector,
                    inv_norm: if norm < f32::EPSILON {
                        0.0
                    } else {
                        simd::fast_inv_sqrt(norm)
                    },
                    f16: vector.iter().map(|&v| simd::f32_to_f16(v)).collect(),
                }
            })
            .collect();
        Self { rows }
    }

    /// Raises each query vector's best score to its best among `raw`.
    fn raise(
        &self,
        raw: &[u8],
        quant: crate::dsl::DenseVectorQuantization,
        unit_norm: bool,
        scores: &mut [f32],
        best: &mut [f32],
    ) -> crate::error::Result<()> {
        for (row, best) in self.rows.iter().zip(best) {
            let query = PrecompQuery {
                query: row.vector,
                inv_norm_q: row.inv_norm,
                query_f16: &row.f16,
            };
            score_batch_precomp(&query, raw, quant, row.vector.len(), scores, unit_norm)?;
            *best = scores.iter().fold(*best, |best, &score| best.max(score));
        }
        Ok(())
    }
}

/// Consecutive stored vectors of one candidate; more than a batch holds make
/// several pieces.
#[derive(Clone, Copy)]
struct Piece {
    candidate: usize,
    start: usize,
    count: usize,
}

fn reserve_comparisons(
    budget: &AtomicUsize,
    count: usize,
    rows: usize,
) -> crate::error::Result<()> {
    count
        .checked_mul(rows)
        .and_then(|wanted| {
            budget
                .fetch_update(AtomicOrdering::Relaxed, AtomicOrdering::Relaxed, |used| {
                    used.checked_add(wanted)
                        .filter(|&next| next <= MAX_MAXSIM_COMPARISONS)
                })
                .ok()
        })
        .map(|_| ())
        .ok_or_else(|| {
            crate::Error::Query(format!(
                "MaxSim reranking compares more than {MAX_MAXSIM_COMPARISONS} vector pairs \
                 ({rows} query vectors); lower candidate_limit"
            ))
        })
}

/// Pieces of at most `batch_len` vectors, gathered into batches of at most as
/// many: `(first piece, end)` ranges.
fn batches(pieces: &[Piece], batch_len: usize) -> Vec<std::ops::Range<usize>> {
    let mut batches = Vec::new();
    let (mut start, mut vectors) = (0, 0);
    for (at, piece) in pieces.iter().enumerate() {
        if at > start && vectors + piece.count > batch_len {
            batches.push(start..at);
            (start, vectors) = (at, 0);
        }
        vectors += piece.count;
    }
    if start < pieces.len() {
        batches.push(start..pieces.len());
    }
    batches
}

/// Rerank candidates by MaxSim. The configuration is already validated.
pub(super) async fn rerank_maxsim<D: crate::directories::Directory + 'static>(
    searcher: &crate::index::Searcher<D>,
    candidates: &[SearchResult],
    config: &RerankerConfig,
    dim: usize,
    final_limit: usize,
) -> crate::error::Result<Vec<SearchResult>> {
    let t0 = std::time::Instant::now();
    let field_id = config.field.0;
    let query = PreparedQuery::new(&config.maxsim_vectors, dim);
    let segments = searcher.segment_readers();
    let seg_by_id = searcher.segment_map();

    let mut segment_groups: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    let mut skipped = 0u32;
    for (index, candidate) in candidates.iter().enumerate() {
        match seg_by_id.get(&candidate.segment_id) {
            Some(&segment) => segment_groups.entry(segment).or_default().push(index),
            None => skipped += 1,
        }
    }

    let vector_budget = AtomicUsize::new(0);
    let byte_budget = AtomicUsize::new(0);
    let comparison_budget = AtomicUsize::new(0);
    let (query, budgets) = (&query, (&vector_budget, &byte_budget, &comparison_budget));

    let segment_futs =
        futures::stream::iter(segment_groups.into_iter().map(|(segment, members)| {
            #[allow(clippy::redundant_locals)]
            let segments = &segments;
            async move {
                let mut scored: Vec<(usize, f32)> = Vec::new();
                let Some(flat) = segments[segment].flat_vectors().get(&field_id) else {
                    return Ok::<_, crate::error::Error>((scored, members.len() as u32));
                };
                if flat.dim != dim
                    || flat.quantization == crate::dsl::DenseVectorQuantization::Binary
                {
                    return Err(crate::Error::Corruption(format!(
                        "MaxSim reranker field {field_id} stores {:?} vectors of dimension {}, \
                         expected dense vectors of dimension {dim}",
                        flat.quantization, flat.dim
                    )));
                }
                let vbs = flat.vector_byte_size();
                let batch_len = rerank_batch_len(vbs);
                let mut seg_skipped = 0u32;
                let mut pieces = Vec::with_capacity(members.len());
                for candidate in members {
                    let (start, count) =
                        flat.flat_indexes_for_doc_range(candidates[candidate].doc_id);
                    if count == 0 {
                        seg_skipped += 1;
                        continue;
                    }
                    reserve_rerank_vectors(budgets.0, budgets.1, count, vbs)?;
                    reserve_comparisons(budgets.2, count, query.rows.len())?;
                    pieces.extend((0..count).step_by(batch_len).map(|offset| Piece {
                        candidate,
                        start: start + offset,
                        count: batch_len.min(count - offset),
                    }));
                }
                // Stored order; the pieces of one document stay together.
                pieces.sort_unstable_by_key(|piece| (piece.start, piece.candidate));

                let batches = batches(&pieces, batch_len);
                let vectors_in = |batch: &[Piece]| batch.iter().map(|piece| piece.count).sum();
                let largest: usize = batches
                    .iter()
                    .map(|batch| vectors_in(&pieces[batch.clone()]))
                    .max()
                    .unwrap_or(0);
                let mut raw_buf = vec![0u8; largest * vbs];
                let mut scores = vec![0f32; largest];
                let mut best = vec![f32::NEG_INFINITY; query.rows.len()];
                let mut runs = Vec::new();
                scored.reserve(pieces.len());
                for batch in batches {
                    let following = pieces.get(batch.end).map(|piece| piece.candidate);
                    let batch = &pieces[batch];
                    let count: usize = vectors_in(batch);
                    let flat_indexes = || {
                        batch
                            .iter()
                            .flat_map(|piece| piece.start..piece.start + piece.count)
                    };
                    #[cfg(feature = "native")]
                    flat.prefetch_vectors(flat_indexes());
                    plan_flat_read_runs(flat_indexes(), &mut runs);
                    let raw = &mut raw_buf[..count * vbs];
                    read_flat_vector_runs(flat, &runs, raw).await?;
                    searcher.install_search_cpu(|| {
                        let mut offset = 0;
                        for (at, piece) in batch.iter().enumerate() {
                            let end = offset + piece.count;
                            query.raise(
                                &raw[offset * vbs..end * vbs],
                                flat.quantization,
                                config.unit_norm,
                                &mut scores[..piece.count],
                                &mut best,
                            )?;
                            offset = end;
                            let next = batch.get(at + 1).map(|piece| piece.candidate);
                            if next.or(following) != Some(piece.candidate) {
                                scored.push((piece.candidate, best.iter().sum()));
                                best.fill(f32::NEG_INFINITY);
                            }
                        }
                        Ok::<_, crate::error::Error>(())
                    })?;
                }
                Ok((scored, seg_skipped))
            }
        }))
        .buffer_unordered(MAX_CONCURRENT_RERANK_SEGMENTS);
    futures::pin_mut!(segment_futs);

    let mut results = Vec::with_capacity(candidates.len());
    while let Some((scored, seg_skipped)) = segment_futs.try_next().await? {
        skipped = skipped.saturating_add(seg_skipped);
        results.extend(scored.into_iter().map(|(candidate, score)| SearchResult {
            doc_id: candidates[candidate].doc_id,
            score,
            segment_id: candidates[candidate].segment_id,
            positions: Vec::new(),
        }));
    }
    report_skipped_candidates(searcher, "maxsim", field_id, skipped, candidates.len());

    results.sort_unstable_by(compare_search_results_desc);
    if config.rrf_k > 0.0 {
        apply_rrf(candidates, &mut results, config.rrf_k, final_limit);
    } else {
        results.truncate(final_limit);
    }
    log::debug!(
        "[maxsim_rerank] field {field_id}: {} candidates -> {} results (skipped {skipped}, \
         {} query vectors, {} stored vectors, rrf_k={}): {:.1}ms",
        candidates.len(),
        results.len(),
        query.rows.len(),
        vector_budget.load(AtomicOrdering::Relaxed),
        config.rrf_k,
        t0.elapsed().as_secs_f64() * 1000.0,
    );
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(candidate: usize, start: usize, count: usize) -> Piece {
        Piece {
            candidate,
            start,
            count,
        }
    }

    #[test]
    fn batches_hold_whole_pieces_and_at_most_their_length() {
        let pieces = [
            piece(0, 0, 3),
            piece(1, 9, 2),
            piece(2, 20, 4),
            piece(2, 24, 4),
        ];
        assert_eq!(batches(&pieces, 5), [0..2, 2..3, 3..4]);
        assert_eq!(batches(&pieces, 100), std::slice::from_ref(&(0..4)));
        assert!(batches(&[], 5).is_empty());
    }

    #[test]
    fn comparisons_are_bounded_across_documents() {
        let budget = AtomicUsize::new(0);
        reserve_comparisons(&budget, MAX_MAXSIM_COMPARISONS / 64, 64).unwrap();
        let error = reserve_comparisons(&budget, 1, 64).unwrap_err().to_string();
        assert!(error.contains("candidate_limit"), "{error}");
        assert!(reserve_comparisons(&AtomicUsize::new(0), usize::MAX, 2).is_err());
    }
}
