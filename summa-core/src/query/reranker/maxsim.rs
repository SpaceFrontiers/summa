//! Late-interaction (MaxSim) scoring over a multi-valued dense field, for the
//! reranker and for score-only L1 branches.
//!
//! A document stores one vector per token or group of tokens. Each query
//! vector scores its best match among them, and the document's score is the
//! sum of those. Candidates come from another query: nothing here nominates.
//! See `docs/maxsim-reranking.md`.

mod bytes;
mod codes;

use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use futures::{StreamExt, TryStreamExt};
use rustc_hash::FxHashMap;

use self::bytes::{ByteQuery, Kernel};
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
    kernel: Kernel,
}

/// Room for what is computed of one piece.
#[derive(Default)]
struct Workspace {
    scores: Vec<f32>,
    dots: Vec<i32>,
    inv_norms: Vec<f32>,
}

struct PreparedRow<'a> {
    vector: &'a [f32],
    inv_norm: f32,
    f16: Vec<u16>,
    bytes: ByteQuery,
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
                    bytes: ByteQuery::new(vector),
                }
            })
            .collect();
        Self {
            rows,
            kernel: Kernel::resolve(),
        }
    }

    /// Raises each query vector's best score to its best among `raw`, which
    /// holds `count` stored vectors.
    fn raise(
        &self,
        raw: &[u8],
        count: usize,
        quant: crate::dsl::DenseVectorQuantization,
        unit_norm: bool,
        workspace: &mut Workspace,
        best: &mut [f32],
    ) -> crate::error::Result<()> {
        if quant == crate::dsl::DenseVectorQuantization::UInt8 {
            return self.raise_bytes(raw, count, unit_norm, workspace, best);
        }
        workspace.scores.resize(count, 0.0);
        for (row, best) in self.rows.iter().zip(best) {
            row.score(raw, quant, unit_norm, &mut workspace.scores)?;
            *best = workspace
                .scores
                .iter()
                .fold(*best, |best, &score| best.max(score));
        }
        Ok(())
    }

    /// Whole numbers find the best stored vector, and only that one is scored
    /// like any other dense vector.
    fn raise_bytes(
        &self,
        raw: &[u8],
        count: usize,
        unit_norm: bool,
        workspace: &mut Workspace,
        best: &mut [f32],
    ) -> crate::error::Result<()> {
        let Some(dim) = self.rows.first().map(|row| row.vector.len()) else {
            return Ok(());
        };
        let Workspace {
            dots, inv_norms, ..
        } = workspace;
        dots.resize(count, 0);
        if !unit_norm {
            inv_norms.clear();
            inv_norms.extend(raw.chunks_exact(dim).map(|vector| {
                let (_, norm) = simd::fused_dot_norm_u8(self.rows[0].vector, vector, dim);
                if norm < f32::EPSILON {
                    0.0
                } else {
                    simd::fast_inv_sqrt(norm)
                }
            }));
        }
        for (row, best) in self.rows.iter().zip(best) {
            self.kernel.dots(&row.bytes.values, raw, dots);
            let winner = if unit_norm {
                position_of_largest(dots.iter().copied())
            } else {
                // A stored byte is `value * 127.5 + 127.5`.
                let scale = row.bytes.scale / 127.5;
                let score = |(&dot, inv_norm): (&i32, &f32)| {
                    (dot as f32 * scale - row.bytes.sum) * inv_norm
                };
                position_of_largest(dots.iter().zip(&*inv_norms).map(score))
            };
            let Some(winner) = winner else { continue };
            let mut score = [0.0];
            row.score(
                &raw[winner * dim..(winner + 1) * dim],
                crate::dsl::DenseVectorQuantization::UInt8,
                unit_norm,
                &mut score,
            )?;
            *best = best.max(score[0]);
        }
        Ok(())
    }
}

impl PreparedRow<'_> {
    fn score(
        &self,
        raw: &[u8],
        quant: crate::dsl::DenseVectorQuantization,
        unit_norm: bool,
        scores: &mut [f32],
    ) -> crate::error::Result<()> {
        let query = PrecompQuery {
            query: self.vector,
            inv_norm_q: self.inv_norm,
            query_f16: &self.f16,
        };
        score_batch_precomp(&query, raw, quant, self.vector.len(), scores, unit_norm)
    }
}

/// The first of the largest values.
fn position_of_largest<T: PartialOrd + Copy>(values: impl Iterator<Item = T>) -> Option<usize> {
    let mut largest: Option<(usize, T)> = None;
    for (at, value) in values.enumerate() {
        if largest.is_none_or(|(_, found)| value > found) {
            largest = Some((at, value));
        }
    }
    largest.map(|(at, _)| at)
}

/// Consecutive stored vectors of one candidate; more than a batch holds make
/// several pieces.
#[derive(Clone, Copy)]
struct Piece {
    candidate: usize,
    start: usize,
    count: usize,
}

/// What MaxSim may read and compare for one request, whichever branches and
/// segments ask for it.
#[derive(Default)]
pub(crate) struct MaxSimBudget {
    vectors: AtomicUsize,
    bytes: AtomicUsize,
    comparisons: AtomicUsize,
}

/// The field's configuration when `vectors` can be compared with it.
pub(crate) fn validate_vectors<'a>(
    entry: &'a crate::dsl::FieldEntry,
    vectors: &[f32],
) -> crate::error::Result<&'a crate::dsl::DenseVectorConfig> {
    let name = &entry.name;
    let config = entry.dense_vector_config.as_ref().ok_or_else(|| {
        crate::Error::Query(format!(
            "MaxSim needs a dense_vector field; '{name}' is not"
        ))
    })?;
    let (values, dim) = (vectors.len(), config.dim);
    if values == 0 || dim == 0 || !values.is_multiple_of(dim) {
        return Err(crate::Error::Query(format!(
            "MaxSim query vectors hold {values} values, not a positive multiple of field \
             '{name}' dimension {dim}"
        )));
    }
    let rows = values / dim;
    if rows > MAX_MAXSIM_QUERY_VECTORS {
        return Err(crate::Error::Query(format!(
            "MaxSim got {rows} query vectors; at most {MAX_MAXSIM_QUERY_VECTORS} are allowed"
        )));
    }
    if let Some(index) = vectors.iter().position(|value| !value.is_finite()) {
        return Err(crate::Error::Query(format!(
            "MaxSim query vectors contain non-finite value {} at index {index}",
            vectors[index]
        )));
    }
    Ok(config)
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
                "MaxSim compares more than {MAX_MAXSIM_COMPARISONS} vector pairs \
                 ({rows} query vectors); lower candidate_limit or the branch's score_depth"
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

/// The MaxSim score of each `(segment, document)`: the sum over the query
/// vectors of their best match in it. `None` for a document without stored
/// vectors or of a segment outside this snapshot.
pub(crate) async fn score_documents<D: crate::directories::Directory + 'static>(
    searcher: &crate::index::Searcher<D>,
    field: crate::Field,
    vectors: &[f32],
    documents: &[(u128, u32)],
    budget: &MaxSimBudget,
) -> crate::error::Result<Vec<Option<f32>>> {
    let field_id = field.0;
    let entry = searcher
        .schema()
        .get_field_entry(field)
        .ok_or_else(|| crate::Error::FieldNotFound(field_id.to_string()))?;
    let config = validate_vectors(entry, vectors)?;
    let (dim, unit_norm) = (config.dim, config.unit_norm);
    let query = &PreparedQuery::new(vectors, dim);
    let segments = searcher.segment_readers();
    let seg_by_id = searcher.segment_map();

    let mut segment_groups: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    for (index, (segment, _)) in documents.iter().enumerate() {
        if let Some(&segment) = seg_by_id.get(segment) {
            segment_groups.entry(segment).or_default().push(index);
        }
    }

    let segment_futs =
        futures::stream::iter(segment_groups.into_iter().map(|(segment, members)| {
            #[allow(clippy::redundant_locals)]
            let segments = &segments;
            async move {
                if let Some(codes) = segments[segment].maxsim_codes().get(&field_id) {
                    return codes::score_segment(
                        searcher, codes, query, documents, members, budget,
                    )
                    .await;
                }
                let mut scored: Vec<(usize, f32)> = Vec::new();
                let Some(flat) = segments[segment].flat_vectors().get(&field_id) else {
                    return Ok::<_, crate::error::Error>(scored);
                };
                if flat.dim != dim
                    || flat.quantization == crate::dsl::DenseVectorQuantization::Binary
                {
                    return Err(crate::Error::Corruption(format!(
                        "MaxSim field {field_id} stores {:?} vectors of dimension {}, \
                         expected dense vectors of dimension {dim}",
                        flat.quantization, flat.dim
                    )));
                }
                let vbs = flat.vector_byte_size();
                let batch_len = rerank_batch_len(vbs);
                let mut pieces = Vec::with_capacity(members.len());
                for candidate in members {
                    let (start, count) = flat.flat_indexes_for_doc_range(documents[candidate].1);
                    if count == 0 {
                        continue;
                    }
                    reserve_rerank_vectors(&budget.vectors, &budget.bytes, count, vbs)?;
                    reserve_comparisons(&budget.comparisons, count, query.rows.len())?;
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
                let mut workspace = Workspace::default();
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
                                piece.count,
                                flat.quantization,
                                unit_norm,
                                &mut workspace,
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
                Ok(scored)
            }
        }))
        .buffer_unordered(MAX_CONCURRENT_RERANK_SEGMENTS);
    futures::pin_mut!(segment_futs);

    let mut scores = vec![None; documents.len()];
    while let Some(scored) = segment_futs.try_next().await? {
        for (document, score) in scored {
            scores[document] = Some(score);
        }
    }
    Ok(scores)
}

/// Rerank candidates by MaxSim. The configuration is already validated.
pub(super) async fn rerank_maxsim<D: crate::directories::Directory + 'static>(
    searcher: &crate::index::Searcher<D>,
    candidates: &[SearchResult],
    config: &RerankerConfig,
    final_limit: usize,
) -> crate::error::Result<Vec<SearchResult>> {
    let t0 = std::time::Instant::now();
    let field_id = config.field.0;
    let budget = MaxSimBudget::default();
    let documents: Vec<_> = candidates
        .iter()
        .map(|candidate| (candidate.segment_id, candidate.doc_id))
        .collect();
    let scores = score_documents(
        searcher,
        config.field,
        &config.maxsim_vectors,
        &documents,
        &budget,
    )
    .await?;
    let mut results: Vec<_> = documents
        .into_iter()
        .zip(scores)
        .filter_map(|((segment_id, doc_id), score)| {
            Some(SearchResult {
                doc_id,
                score: score?,
                segment_id,
                positions: Vec::new(),
            })
        })
        .collect();
    let skipped = (candidates.len() - results.len()) as u32;
    report_skipped_candidates(searcher, "maxsim", field_id, skipped, candidates.len());

    results.sort_unstable_by(compare_search_results_desc);
    if config.rrf_k > 0.0 {
        apply_rrf(candidates, &mut results, config.rrf_k, final_limit);
    } else {
        results.truncate(final_limit);
    }
    log::debug!(
        "[maxsim_rerank] field {field_id}: {} candidates -> {} results (skipped {skipped}, \
         {} query values, {} stored vectors, rrf_k={}): {:.1}ms",
        candidates.len(),
        results.len(),
        config.maxsim_vectors.len(),
        budget.vectors.load(AtomicOrdering::Relaxed),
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
