//! Late interaction as a named L1 feature.

use crate::Field;
use crate::query::candidate_scoring::ScoreComponent;
use crate::query::traits::{CountFuture, Query, ScorerFuture};
use crate::segment::SegmentReader;

/// MaxSim of several query vectors over a multi-valued dense field: each
/// scores its best match in a document, and their sum is the document's score.
///
/// It only scores documents other branches found: comparing every stored
/// vector is what late interaction avoids. See `docs/maxsim-reranking.md`.
#[derive(Debug, Clone)]
pub struct MaxSimQuery {
    pub field: Field,
    /// Query vectors of the field's dimension, one after another.
    pub vectors: Vec<f32>,
}

impl MaxSimQuery {
    pub fn new(field: Field, vectors: Vec<f32>) -> Self {
        Self { field, vectors }
    }

    fn cannot_nominate(&self) -> crate::Error {
        crate::Error::Query(
            "MaxSim scores documents other branches found and cannot find any itself; \
             use it in a score_only fusion branch or as the reranker"
                .into(),
        )
    }
}

impl std::fmt::Display for MaxSimQuery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MaxSim({}, {} values)", self.field.0, self.vectors.len())
    }
}

impl Query for MaxSimQuery {
    fn candidate_query(&self) -> crate::Result<crate::query::CandidateQuery> {
        Ok(crate::query::CandidateQuery::new(
            self.field,
            ScoreComponent::MaxSim(self.vectors.clone()),
        ))
    }

    fn scorer<'a>(&self, _reader: &'a SegmentReader, _limit: usize) -> ScorerFuture<'a> {
        let error = self.cannot_nominate();
        Box::pin(async move { Err(error) })
    }

    #[cfg(feature = "sync")]
    fn scorer_sync<'a>(
        &self,
        _reader: &'a SegmentReader,
        _limit: usize,
    ) -> crate::Result<Box<dyn crate::query::Scorer + 'a>> {
        Err(self.cannot_nominate())
    }

    fn count_estimate<'a>(&self, _reader: &'a SegmentReader) -> CountFuture<'a> {
        let error = self.cannot_nominate();
        Box::pin(async move { Err(error) })
    }
}
