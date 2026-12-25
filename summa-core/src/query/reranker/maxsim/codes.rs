//! MaxSim over the low-bit codes of a `maxsim` field.
//!
//! A decoded vector is `direction * mean + spread * (code - half)`, so its
//! product with a query vector takes one product with the document's mean and
//! one with the code. The codes are spread to a byte each, which the kernels
//! of one-byte vectors multiply as they are.

use super::{MaxSimBudget, PreparedQuery, reserve_comparisons};
use crate::query::reranker::{MAX_RERANK_RAW_BATCH_BYTES, reserve_rerank_vectors};
use crate::segment::MaxSimCodes;
use crate::segment::maxsim_codes::{Block, Codec, DocumentVectors, Factors};
use crate::structures::simd;

/// Codes compared at once: they stay in the first-level cache while every
/// query vector passes over them.
const WINDOW_BYTES: usize = 16 * 1024;

/// Room for what is computed of one document.
#[derive(Default)]
struct Workspace {
    mean: Vec<f32>,
    with_mean: Vec<f32>,
    codes: Vec<u8>,
    directions: Vec<f32>,
    spreads: Vec<f32>,
    dots: Vec<i32>,
    best: Vec<f32>,
}

impl PreparedQuery<'_> {
    /// The sum over the query vectors of their best match in `block`.
    fn score_block(&self, codec: Codec, block: &Block<'_>, workspace: &mut Workspace) -> f32 {
        let Workspace {
            mean,
            with_mean,
            codes,
            directions,
            spreads,
            dots,
            best,
        } = workspace;
        let (dim, half) = (codec.dim, codec.half());
        block.mean_into(mean);
        with_mean.clear();
        with_mean.extend(
            self.rows
                .iter()
                .map(|row| simd::dot_product_f32(row.vector, mean, dim)),
        );
        best.clear();
        best.resize(self.rows.len(), f32::NEG_INFINITY);
        let window = (WINDOW_BYTES / dim).max(1);
        for start in (0..block.len()).step_by(window) {
            let range = start..block.len().min(start + window);
            directions.clear();
            spreads.clear();
            for at in range.clone() {
                let Factors { direction, spread } = block.factors(at);
                directions.push(direction);
                spreads.push(spread);
            }
            dots.resize(range.len(), 0);
            block.codes_into(range, codes);
            for ((row, with_mean), best) in self.rows.iter().zip(&*with_mean).zip(&mut *best) {
                self.kernel.dots(&row.bytes.values, codes, dots);
                // The query in whole numbers is far closer to the query than
                // a code is to its vector, so nothing is multiplied again.
                let line = Line {
                    with_mean: *with_mean,
                    scale: row.bytes.scale,
                    middle: half * row.bytes.sum,
                };
                *best = best.max(line.largest(directions, spreads, dots) * row.inv_norm);
            }
        }
        best.iter().sum()
    }
}

/// One query vector's part of the score of every vector in a document.
#[derive(Clone, Copy)]
struct Line {
    with_mean: f32,
    /// Of a dot product in whole numbers.
    scale: f32,
    /// Product with a vector whose codes all are `half`.
    middle: f32,
}

impl Line {
    fn score(self, direction: f32, spread: f32, dot: i32) -> f32 {
        direction * self.with_mean + spread * (dot as f32 * self.scale - self.middle)
    }

    fn largest(self, directions: &[f32], spreads: &[f32], dots: &[i32]) -> f32 {
        let larger = |a: f32, b: f32| if b > a { b } else { a };
        // Eight running maxima let the compiler use vector instructions.
        let mut largest = [f32::NEG_INFINITY; 8];
        let (directions, last_directions) = directions.as_chunks::<8>();
        let (spreads, last_spreads) = spreads.as_chunks::<8>();
        let (dots, last_dots) = dots.as_chunks::<8>();
        for ((directions, spreads), dots) in directions.iter().zip(spreads).zip(dots) {
            for lane in 0..8 {
                let score = self.score(directions[lane], spreads[lane], dots[lane]);
                largest[lane] = larger(largest[lane], score);
            }
        }
        let last = last_directions.iter().zip(last_spreads).zip(last_dots);
        let last = last.map(|((direction, spread), dot)| self.score(*direction, *spread, *dot));
        largest
            .into_iter()
            .chain(last)
            .fold(f32::NEG_INFINITY, larger)
    }
}

/// `(position in documents, score)` of the `members` that have vectors.
pub(super) async fn score_segment<D: crate::directories::Directory + 'static>(
    searcher: &crate::index::Searcher<D>,
    codes: &MaxSimCodes,
    query: &PreparedQuery<'_>,
    documents: &[(u128, u32)],
    members: Vec<usize>,
    budget: &MaxSimBudget,
) -> crate::error::Result<Vec<(usize, f32)>> {
    let codec = codes.codec();
    let mut found = Vec::with_capacity(members.len());
    for candidate in members {
        let Some(document) = codes.find(documents[candidate].1) else {
            continue;
        };
        reserve_rerank_vectors(
            &budget.vectors,
            &budget.bytes,
            document.count,
            codec.vector_bytes(),
        )?;
        reserve_comparisons(&budget.comparisons, document.count, query.rows.len())?;
        found.push((document, candidate));
    }
    // Stored order.
    found.sort_unstable_by_key(|(document, candidate)| (document.doc_id, *candidate));
    let (places, candidates): (Vec<DocumentVectors>, Vec<usize>) = found.into_iter().unzip();

    let mut scored = Vec::with_capacity(places.len());
    let mut workspace = Workspace::default();
    let mut blocks = Vec::new();
    let mut start = 0;
    while start < places.len() {
        let mut bytes = places[start].byte_len();
        let mut end = start + 1;
        while let Some(next) = places.get(end)
            && bytes + next.byte_len() <= MAX_RERANK_RAW_BATCH_BYTES
        {
            bytes += next.byte_len();
            end += 1;
        }
        let batch = &places[start..end];
        #[cfg(feature = "native")]
        codes.prefetch(batch);
        blocks.clear();
        for document in batch {
            blocks.push(codes.read(document).await?);
        }
        searcher.install_search_cpu(|| {
            let batch = batch.iter().zip(&blocks).zip(&candidates[start..end]);
            for ((document, bytes), &candidate) in batch {
                let block = Block::new(codec, bytes.as_slice(), document.count)?;
                scored.push((candidate, query.score_block(codec, &block, &mut workspace)));
            }
            Ok::<_, crate::error::Error>(())
        })?;
        start = end;
    }
    Ok(scored)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segment::maxsim_codes::EncodeBuffers;

    #[test]
    fn every_width_scores_like_its_decoded_vectors() {
        let mut state = 3u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        // More vectors than a window holds, and a dimension no kernel divides.
        for (dim, count) in [(128, 300), (37, 5), (3, 1)] {
            let vectors: Vec<f32> = (0..dim * count).map(|_| next() + 0.4).collect();
            let query: Vec<f32> = (0..dim * 6).map(|_| 3.0 * next()).collect();
            let prepared = PreparedQuery::new(&query, dim);
            for bits in [1, 2, 4] {
                let codec = Codec::new(dim, bits).unwrap();
                let mut bytes = Vec::new();
                codec.encode(&vectors, &mut EncodeBuffers::default(), &mut bytes);
                let block = Block::new(codec, &bytes, count).unwrap();
                let decoded = block.vectors();
                let expected: f32 = query
                    .chunks_exact(dim)
                    .map(|query| {
                        let length = query.iter().map(|q| q * q).sum::<f32>().sqrt();
                        let dots = decoded.iter().map(|vector| {
                            query.iter().zip(vector).map(|(q, v)| q * v).sum::<f32>() / length
                        });
                        dots.fold(f32::NEG_INFINITY, f32::max)
                    })
                    .sum();
                let score = prepared.score_block(codec, &block, &mut Workspace::default());
                assert!(
                    (score - expected).abs() < 6.0 * 3e-3,
                    "{bits} bits, {count} of {dim}: {score} != {expected}"
                );
            }
        }
    }
}
