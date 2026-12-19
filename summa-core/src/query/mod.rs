//! Query types and search execution

/// Maximum number of query tokens (terms / dimensions) for text and sparse queries.
/// Queries exceeding this limit are trimmed to the top-weighted terms.
pub const MAX_QUERY_TERMS: usize = 64;

/// Distinct tokens a text match query keeps when neither the request nor
/// the field's `query<max_terms>` sets a cap: its rarest ones. Long text
/// queries spend most MaxScore work on common terms that barely move the
/// ranking.
pub const DEFAULT_TEXT_MAX_TERMS: usize = 20;

/// Mark the `cap` rarest terms of a long query from their document
/// frequencies; `None` entries are not ranked and stay unmarked. Absent
/// terms (frequency 0) match nothing, so they rank last; ties keep the
/// earlier term.
pub fn rarest_terms(doc_freqs: &[Option<u64>], cap: usize) -> Vec<bool> {
    let mut ranked: Vec<(bool, u64, usize)> = doc_freqs
        .iter()
        .enumerate()
        .filter_map(|(position, df)| df.map(|df| (df == 0, df, position)))
        .collect();
    ranked.sort_unstable();
    let mut keep = vec![false; doc_freqs.len()];
    for &(_, _, position) in ranked.iter().take(cap) {
        keep[position] = true;
    }
    keep
}

/// Maximum candidate depth relative to the result window.
///
/// This is the single query-level oversubscription policy used by fusion,
/// vector reranking, and request-facing adapters. A caller that already asks
/// for an expanded result window may explicitly use that window as its
/// candidate depth; no layer multiplies an explicit depth again.
pub const MAX_CANDIDATE_OVERSUBSCRIPTION: usize = 2;

/// Largest default candidate pool for a requested result window.
pub const fn max_candidate_limit(result_window: usize) -> usize {
    result_window.saturating_mul(MAX_CANDIDATE_OVERSUBSCRIPTION)
}

/// Smallest ceiling for an explicit L1 `FusionQuery.candidate_depth`,
/// whatever the result window. Sparse-only nomination rescored by score-only
/// vector branches needs hundreds of candidates for a page of ten
/// (`docs/candidate-rescoring.md`); only callers that ask for the depth pay for it.
pub const MIN_EXPLICIT_CANDIDATE_DEPTH: usize = 1024;

/// Bound of an explicit L1 nomination depth for `result_window`: the
/// oversubscribed window, raised to [`MIN_EXPLICIT_CANDIDATE_DEPTH`].
pub const fn max_explicit_candidate_depth(result_window: usize) -> usize {
    let scaled = max_candidate_limit(result_window);
    if scaled > MIN_EXPLICIT_CANDIDATE_DEPTH {
        scaled
    } else {
        MIN_EXPLICIT_CANDIDATE_DEPTH
    }
}

mod all;
mod bm25;
pub(crate) mod bmp;
pub(crate) use planner::bmp_executor_limit;
mod boolean;
mod boost;
pub mod candidate_scoring;
mod collector;
pub mod docset;
mod filtered;
mod fusion;
pub use filtered::FilteredQuery;
mod global_stats;
pub(crate) mod impact;
mod phrase;
mod planner;
mod prefix;
mod proximity;
mod range;
mod regex;
mod remote_maxscore;
mod required_text;
mod reranker;
mod scoring;
#[cfg(test)]
mod scoring_tests;
pub(crate) mod seismic;
mod selective_and;
mod term;
mod term_pattern;
mod term_union;
mod text_mapping;
mod traits;
mod vector;
mod wildcard;

pub use all::AllQuery;
pub use bm25::*;
pub use boolean::*;
pub use boost::*;
pub use collector::*;
pub use docset::*;
pub use fusion::*;
pub use global_stats::*;
pub use phrase::*;
pub use prefix::*;
pub use proximity::ProximityConfig;
pub use range::*;
pub use regex::RegexQuery;
pub use reranker::*;
pub use scoring::*;
pub use term::*;
pub use traits::*;
pub use vector::*;
pub use wildcard::WildcardQuery;

pub use candidate_scoring::{
    CandidateFeature, CandidateQuery, CandidateScores, CandidateScoringPlan, PassageFeatures,
    RankingModel, ScoreScope, ScoredCandidate,
};
