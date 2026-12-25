use super::*;
use crate::directories::Directory;
use crate::index::Searcher;
use crate::query::{GlobalStats, GlobalStatsBuilder, ScoredPosition, SearchResult};
use crate::segment::SegmentReader;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const MAX_FEATURES: usize = crate::query::MAX_FUSION_SUB_QUERIES;
const MAX_FEATURE_VALUES: usize = 2_000_000;
const MAX_VECTOR_BYTES: usize = 1024 * 1024 * 1024;

struct CandidateProbeState {
    sparse: crate::segment::reader::SparseProbeBudget,
    payload_remaining: u64,
    text_scratch: crate::structures::postings::PostingDecodeScratch,
}

impl Default for CandidateProbeState {
    fn default() -> Self {
        Self {
            sparse: Default::default(),
            payload_remaining: 256 * 1024 * 1024,
            text_scratch: Default::default(),
        }
    }
}

#[derive(Default)]
struct ComponentPreparation {
    sparse: crate::query::bmp::CandidateBmpPreparation,
    vector: Option<crate::query::reranker::CandidateVectorPreparation>,
}

impl CandidateScoringPlan {
    pub fn validate(&self, schema: &crate::Schema) -> Result<()> {
        self.document_combiner.validate().map_err(Error::Query)?;
        if self.seed_document_passages
            && (!self.backfill || !self.features.iter().any(|f| f.scope == ScoreScope::Chunk))
        {
            return Err(Error::Query(
                "seed_document_passages requires backfill and a chunk-scoped feature".into(),
            ));
        }
        if self.all_passages && !self.backfill {
            return Err(Error::Query(
                "all_passages diagnostics require backfill".into(),
            ));
        }
        if self.features.is_empty()
            || self.features.len() > MAX_FEATURES
            || self.export_passages == 0
            || self.export_passages > u16::MAX as usize + 1
        {
            return Err(Error::Query("candidate scoring needs 1..16 branches and 1..65536 exported passages per document".into()));
        }
        let mut names = BTreeSet::new();
        for feature in &self.features {
            feature.query.document.validate()?;
            if feature.name.is_empty()
                || feature.name.len() > 128
                || !feature
                    .name
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
                || !names.insert(feature.name.as_str())
            {
                return Err(Error::Query("candidate scoring requires unique query names (1..128 ASCII letters, digits, '.', '_' or '-')".into()));
            }
            let entry = schema
                .get_field_entry(feature.query.field)
                .ok_or_else(|| Error::FieldNotFound(feature.query.field.0.to_string()))?;
            // Stored-only dense/binary fields keep their vectors in the flat
            // `.vectors` data (doc-major rows) with no ANN: they rescore
            // candidates and can never nominate them (the segment search
            // refuses them), which keeps such branches score-only.
            let stored_vectors = entry.stored
                && matches!(
                    entry.field_type,
                    crate::FieldType::DenseVector | crate::FieldType::BinaryDenseVector
                );
            if !entry.indexed && !stored_vectors {
                return Err(Error::Query(format!(
                    "L1 branch '{}' needs an indexed field or stored vectors",
                    feature.name
                )));
            }
            if feature.scope == ScoreScope::Chunk
                && entry.field_type == crate::FieldType::Text
                && !entry.chunked
            {
                return Err(Error::Query(format!(
                    "L1 chunk branch '{}' needs chunked text; plain text is document scope",
                    feature.name
                )));
            }
            if feature.query.components.is_empty()
                || feature.query.components.len() > crate::query::MAX_QUERY_TERMS
            {
                return Err(Error::Query(
                    "L1 branch has an invalid component count".into(),
                ));
            }
            for (component, boost) in &feature.query.components {
                if !boost.is_finite() {
                    return Err(Error::Query("non-finite L1 query boost".into()));
                }
                match component {
                    ScoreComponent::Text(terms) => {
                        if entry.field_type != crate::FieldType::Text
                            || terms.len() > crate::query::MAX_QUERY_TERMS
                            || terms.iter().any(|(_, w)| !w.is_finite())
                        {
                            return Err(Error::Query("invalid L1 text feature".into()));
                        }
                    }
                    ScoreComponent::Phrase(query) => {
                        let max_terms = schema.max_l1_phrase_terms();
                        if query.terms.len() > max_terms {
                            return Err(Error::Query(format!(
                                "L1 phrase feature '{}' has {} terms; maximum is {max_terms}",
                                feature.name,
                                query.terms.len(),
                            )));
                        }
                        if entry.field_type != crate::FieldType::Text
                            || query.field != feature.query.field
                            || query.offsets.len() != query.terms.len()
                            || !query.offsets.windows(2).all(|p| p[0] < p[1])
                            || (query.terms.len() > 1 && entry.positions.is_none())
                        {
                            return Err(Error::Query(
                                "invalid L1 phrase feature or missing positions".into(),
                            ));
                        }
                    }
                    ScoreComponent::Sparse(terms) => {
                        if entry.field_type != crate::FieldType::SparseVector
                            || terms.len() > crate::query::MAX_QUERY_TERMS
                            || terms.iter().any(|(_, w)| !w.is_finite())
                        {
                            return Err(Error::Query("invalid L1 sparse feature".into()));
                        }
                    }
                    ScoreComponent::Dense(vector) => {
                        let Some(config) = &entry.dense_vector_config else {
                            return Err(Error::Query(
                                "L1 dense feature requires a dense field".into(),
                            ));
                        };
                        if vector.len() != config.dim
                            || vector.is_empty()
                            || vector.iter().any(|v| !v.is_finite())
                        {
                            return Err(Error::Query(
                                "invalid L1 dense dimensions or values".into(),
                            ));
                        }
                    }
                    ScoreComponent::MaxSim(vectors) => {
                        if feature.scope != ScoreScope::Document
                            || feature.query.components.len() != 1
                        {
                            return Err(Error::Query(format!(
                                "L1 MaxSim branch '{}' scores whole documents: it needs document \
                                 scope and a branch of its own",
                                feature.name
                            )));
                        }
                        crate::query::reranker::validate_maxsim_vectors(entry, vectors)?;
                    }
                    ScoreComponent::Binary(vector) => {
                        let Some(config) = &entry.binary_dense_vector_config else {
                            return Err(Error::Query(
                                "L1 binary feature requires a binary field".into(),
                            ));
                        };
                        if vector.is_empty() || vector.len() != config.byte_len() {
                            return Err(Error::Query("invalid L1 binary dimension".into()));
                        }
                    }
                }
            }
        }
        if let Some(model) = &self.model {
            model.validate(
                &self
                    .features
                    .iter()
                    .map(|f| f.name.as_str())
                    .collect::<Vec<_>>(),
            )?;
        }
        Ok(())
    }
}

async fn score_field<D: Directory + 'static>(
    searcher: &Searcher<D>,
    reader: &SegmentReader,
    feature: &CandidateFeature,
    locations: &[crate::segment::reader::candidate_lookup::CandidateLocation],
    stats: &Arc<GlobalStats>,
    budget: &mut CandidateProbeState,
    preparation: &mut [ComponentPreparation],
) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
    let query = &feature.query;
    let document_scope = feature.scope == ScoreScope::Document;
    let targets: Vec<u32> = locations.iter().map(|location| location.physical).collect();
    let targets = targets.as_slice();
    let mut result = vec![0.0; targets.len()];
    let mut components = Vec::new();
    for ((component, boost), preparation) in query.components.iter().zip(preparation) {
        let values = match component {
            ScoreComponent::Text(terms) => {
                for (term, _) in terms {
                    reader
                        .reserve_candidate_text_reads(
                            query.field,
                            term,
                            false,
                            &mut budget.payload_remaining,
                        )
                        .await?;
                }
                crate::query::term::score_term_candidates(
                    reader,
                    query.field,
                    terms,
                    targets,
                    Some(stats),
                    &mut budget.text_scratch,
                )
                .await?
            }
            ScoreComponent::Phrase(phrase) => {
                for term in &phrase.terms {
                    reader
                        .reserve_candidate_text_reads(
                            query.field,
                            term,
                            phrase.terms.len() > 1,
                            &mut budget.payload_remaining,
                        )
                        .await?;
                }
                crate::query::phrase::score_phrase_candidates(reader, phrase, targets, Some(stats))
                    .await?
            }
            ScoreComponent::Sparse(terms) => {
                if let Some(index) = reader.seismic_index(query.field) {
                    // Charge exact candidate payloads before touching values.
                    for &row in targets {
                        let bytes = index.vector_byte_len(row)? as u64;
                        budget.payload_remaining =
                            budget.payload_remaining.checked_sub(bytes).ok_or_else(|| {
                                Error::Query("candidate sparse payload read budget exceeded".into())
                            })?;
                    }
                    searcher.install_search_cpu(|| {
                        crate::query::seismic::score_candidates(index, terms, targets)
                    })?
                } else if let Some(index) = reader.bmp_index(query.field) {
                    reader.reserve_candidate_bmp_reads(
                        query.field,
                        targets,
                        &mut budget.payload_remaining,
                    )?;
                    searcher
                        .install_search_cpu(|| preparation.sparse.score(index, terms, targets))?
                } else {
                    let index = reader.sparse_index(query.field).ok_or_else(|| {
                        Error::Corruption("L1 sparse locations lack a sparse index".into())
                    })?;
                    let mut documents: Vec<_> = locations.iter().map(|l| l.doc).collect();
                    documents.dedup();
                    let mut scores = vec![0.0f32; locations.len()];
                    for &(dimension, weight) in terms {
                        index
                            .probe_candidates(
                                &documents,
                                Some((dimension, weight)),
                                &mut budget.sparse,
                                |doc, ordinal, value| {
                                    if let Ok(i) = locations
                                        .binary_search_by_key(&(doc, ordinal), |l| {
                                            (l.doc, l.ordinal)
                                        })
                                    {
                                        scores[i] += value;
                                        if !scores[i].is_finite() {
                                            return Err(Error::Query(
                                                "L1 sparse score overflow".into(),
                                            ));
                                        }
                                    }
                                    Ok(())
                                },
                            )
                            .await?;
                    }
                    scores
                }
            }
            ScoreComponent::Dense(vector) => {
                let flat = reader.flat_vectors().get(&query.field.0).ok_or_else(|| {
                    Error::Corruption("L1 dense locations lack stored vectors".into())
                })?;
                let unit_norm = reader
                    .schema()
                    .get_field_entry(query.field)
                    .and_then(|e| e.dense_vector_config.as_ref())
                    .is_some_and(|c| c.unit_norm);
                crate::query::reranker::score_vector_candidates(
                    searcher,
                    flat,
                    vector,
                    &[],
                    unit_norm,
                    targets,
                    &mut preparation.vector,
                )
                .await?
            }
            ScoreComponent::MaxSim(_) => {
                return Err(Error::Internal(
                    "MaxSim is scored by document, not by stored vector".into(),
                ));
            }
            ScoreComponent::Binary(vector) => {
                let flat = reader.flat_vectors().get(&query.field.0).ok_or_else(|| {
                    Error::Corruption("L1 binary locations lack stored vectors".into())
                })?;
                crate::query::reranker::score_vector_candidates(
                    searcher,
                    flat,
                    &[],
                    vector,
                    false,
                    targets,
                    &mut preparation.vector,
                )
                .await?
            }
        };
        for (total, value) in result.iter_mut().zip(&values) {
            *total += value * boost;
            if !total.is_finite() {
                return Err(Error::Query("L1 feature score overflow".into()));
            }
        }
        if document_scope {
            components.push(values);
        }
    }
    Ok((result, components))
}

/// For each candidate, whether a retrieved list has it among its first `depth`.
fn within_depth(
    depth: usize,
    retrieved: &[(usize, &[SearchResult])],
    candidates: &[SearchResult],
) -> Vec<bool> {
    let mut top: Vec<_> = retrieved
        .iter()
        .flat_map(|(_, hits)| hits.iter().take(depth))
        .map(|hit| (hit.segment_id, hit.doc_id))
        .collect();
    top.sort_unstable();
    top.dedup();
    candidates
        .iter()
        .map(|hit| top.binary_search(&(hit.segment_id, hit.doc_id)).is_ok())
        .collect()
}

/// Which candidates each feature may be computed for; `None` is all of them.
fn depth_masks(
    plan: &CandidateScoringPlan,
    retrieved: &[(usize, &[SearchResult])],
    candidates: &[SearchResult],
) -> Result<Vec<Option<Vec<bool>>>> {
    plan.features
        .iter()
        .enumerate()
        .map(|(index, feature)| {
            let Some(depth) = feature.depth else {
                return Ok(None);
            };
            if retrieved.is_empty() || retrieved.iter().any(|&(branch, _)| branch == index) {
                return Err(Error::Query(format!(
                    "score depth of L1 branch '{}' needs other branches to nominate and the \
                     branch itself to only score",
                    feature.name
                )));
            }
            Ok(Some(within_depth(depth, retrieved, candidates)))
        })
        .collect()
}

impl<D: Directory + 'static> Searcher<D> {
    /// Document scores of every MaxSim feature, by candidate; empty for the
    /// other features. Segments are read side by side.
    async fn score_maxsim_features(
        &self,
        candidates: &[SearchResult],
        plan: &CandidateScoringPlan,
        masks: &[Option<Vec<bool>>],
    ) -> Result<Vec<Vec<Option<f32>>>> {
        let budget = crate::query::reranker::MaxSimBudget::default();
        let mut scores = vec![Vec::new(); plan.features.len()];
        for ((feature, mask), scores) in plan.features.iter().zip(masks).zip(&mut scores) {
            let Some((ScoreComponent::MaxSim(vectors), _)) = feature.query.components.first()
            else {
                continue;
            };
            let chosen: Vec<_> = (0..candidates.len())
                .filter(|&i| mask.as_ref().is_none_or(|mask| mask[i]))
                .collect();
            let documents: Vec<_> = chosen
                .iter()
                .map(|&i| (candidates[i].segment_id, candidates[i].doc_id))
                .collect();
            let found = crate::query::reranker::score_maxsim_documents(
                self,
                feature.query.field,
                vectors,
                &documents,
                &budget,
            )
            .await?;
            scores.resize(candidates.len(), None);
            let mut component = [vec![0.0]];
            for (i, score) in chosen.into_iter().zip(found) {
                if let Some(score) = score {
                    component[0][0] = score;
                    scores[i] = Some(feature.query.document.score(&component, &[(0, 0)])?);
                }
            }
        }
        Ok(scores)
    }

    /// Complete BM25 statistics over this immutable snapshot, including on
    /// native-async and WASM where the synchronous lazy cache is unavailable.
    pub async fn candidate_text_stats(
        &self,
        plan: &CandidateScoringPlan,
    ) -> Result<Arc<GlobalStats>> {
        let mut terms = Vec::new();
        for feature in &plan.features {
            feature.query.text_terms(&mut terms);
        }
        terms.sort_unstable_by(|a, b| (a.0.0, &a.1).cmp(&(b.0.0, &b.1)));
        terms.dedup();
        let mut builder = GlobalStatsBuilder::new();
        let mut fields = BTreeSet::new();
        for reader in self.segment_readers() {
            builder.total_docs += u64::from(reader.num_docs());
        }
        for (field, term) in terms {
            if fields.insert(field.0) {
                let mut corpus_size = 0u64;
                let mut total_length = 0.0f64;
                for reader in self.segment_readers() {
                    let size = reader.text_corpus_size(field) as u64;
                    corpus_size += size;
                    total_length += f64::from(reader.avg_field_len(field)) * size as f64;
                }
                builder.set_text_corpus_size(field, corpus_size);
                builder.set_avg_field_len(field, (total_length / corpus_size.max(1) as f64) as f32);
            }
            for reader in self.segment_readers() {
                let count = reader.text_doc_freq(field, &term).await?;
                builder.add_text_df(
                    field,
                    String::from_utf8_lossy(&term).into_owned(),
                    u64::from(count),
                );
            }
        }
        Ok(Arc::new(builder.build()))
    }

    /// Score all requested documents against every named branch, including
    /// fields which did not nominate them. Addresses must belong to this
    /// snapshot; stale addresses and budget overflows fail explicitly.
    pub async fn score_candidates(
        &self,
        candidates: &[SearchResult],
        plan: &CandidateScoringPlan,
        stats: Option<Arc<GlobalStats>>,
    ) -> Result<Vec<ScoredCandidate>> {
        self.score_candidates_with_retrieved(candidates, plan, stats, &[])
            .await
    }

    /// Preserve scores from named retrieval branches, then optionally probe
    /// only missing logical cells. Branch indices refer to `plan.features`.
    pub async fn score_candidates_with_retrieved(
        &self,
        candidates: &[SearchResult],
        plan: &CandidateScoringPlan,
        stats: Option<Arc<GlobalStats>>,
        retrieved: &[(usize, &[SearchResult])],
    ) -> Result<Vec<ScoredCandidate>> {
        self.score_candidates_with_retrieved_and_rrf(candidates, plan, stats, retrieved, None)
            .await
    }

    /// Supply organic RRF features to the same L1 scorer before any top-k.
    pub async fn score_candidates_with_retrieved_and_rrf(
        &self,
        candidates: &[SearchResult],
        plan: &CandidateScoringPlan,
        stats: Option<Arc<GlobalStats>>,
        retrieved: &[(usize, &[SearchResult])],
        rrf: Option<&[crate::query::RrfScore]>,
    ) -> Result<Vec<ScoredCandidate>> {
        plan.validate(self.schema())?;
        if rrf.is_some_and(|scores| scores.len() != candidates.len() || plan.model.is_none())
            || (plan.model.as_ref().is_some_and(RankingModel::needs_rrf) && rrf.is_none())
        {
            return Err(Error::Query(
                "invalid or missing RRF L1 candidate features".into(),
            ));
        }
        if candidates.len() > crate::query::MAX_FUSION_CANDIDATE_SLOTS {
            return Err(Error::Query(
                "candidate scoring document budget exceeded".into(),
            ));
        }
        self.run_search_cpu(self.score_candidate_features(candidates, plan, stats, retrieved, rrf))
            .await
    }

    async fn score_candidate_features(
        &self,
        candidates: &[SearchResult],
        plan: &CandidateScoringPlan,
        stats: Option<Arc<GlobalStats>>,
        retrieved: &[(usize, &[SearchResult])],
        rrf: Option<&[crate::query::RrfScore]>,
    ) -> Result<Vec<ScoredCandidate>> {
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut addresses = BTreeSet::new();
        for (i, candidate) in candidates.iter().enumerate() {
            let &segment = self
                .segment_map()
                .get(&candidate.segment_id)
                .ok_or_else(|| {
                    Error::Query("candidate address is stale or belongs to another snapshot".into())
                })?;
            if !self.segment_readers()[segment].is_alive(candidate.doc_id)
                || !addresses.insert((candidate.segment_id, candidate.doc_id))
            {
                return Err(Error::Query(
                    "candidate addresses must be valid and unique".into(),
                ));
            }
            groups.entry(segment).or_default().push(i);
        }
        let organic = super::retrieved::RetrievedScores::new(retrieved, plan, &addresses)?;
        let stats = if plan.backfill {
            Some(match stats {
                Some(stats) => stats,
                None => self.candidate_text_stats(plan).await?,
            })
        } else {
            None
        };
        let masks = depth_masks(plan, retrieved, candidates)?;
        let maxsim = if plan.backfill {
            self.score_maxsim_features(candidates, plan, &masks).await?
        } else {
            vec![Vec::new(); plan.features.len()]
        };
        let names: Vec<&str> = plan.features.iter().map(|f| f.name.as_str()).collect();
        let count = names.len();
        let chunk_fields: BTreeSet<u32> = plan
            .features
            .iter()
            .filter(|feature| feature.scope == ScoreScope::Chunk)
            .map(|feature| feature.query.field.0)
            .collect();
        let mut output = Vec::with_capacity(candidates.len());
        let mut scored_values = 0usize;
        let mut vector_bytes = 0usize;
        let mut matrix_values = 0usize;
        let mut probe_budget = CandidateProbeState::default();
        let mut preparations: Vec<Vec<ComponentPreparation>> = plan
            .features
            .iter()
            .map(|feature| {
                std::iter::repeat_with(ComponentPreparation::default)
                    .take(feature.query.components.len())
                    .collect()
            })
            .collect();
        let mut reduction_locations = Vec::new();
        let mut seed_locations = 0usize;
        for (segment, mut candidate_indices) in groups {
            let reader = &self.segment_readers()[segment];
            candidate_indices.sort_unstable_by_key(|&i| candidates[i].doc_id);
            let documents: Vec<u32> = candidate_indices
                .iter()
                .map(|&i| candidates[i].doc_id)
                .collect();
            matrix_values = matrix_values
                .checked_add(documents.len().saturating_mul(count))
                .ok_or_else(|| Error::Query("L1 feature matrix size overflow".into()))?;
            if matrix_values > MAX_FEATURE_VALUES {
                return Err(Error::Query("L1 feature matrix budget exceeded".into()));
            }
            let mut doc_values = vec![vec![None; count]; documents.len()];
            let mut passages: BTreeMap<(u32, u16), Vec<Option<f32>>> = BTreeMap::new();
            let mut nominated = Vec::new();
            if !plan.all_passages && retrieved.is_empty() {
                for &i in &candidate_indices {
                    for (field, positions) in &candidates[i].positions {
                        if !chunk_fields.contains(field) {
                            continue;
                        }
                        for position in positions {
                            nominated.push(crate::segment::logical_address::LogicalUnit {
                                doc: candidates[i].doc_id,
                                ordinal: u16::try_from(position.position).map_err(|_| {
                                    Error::Query("invalid nominated passage ordinal".into())
                                })?,
                            });
                            if nominated.len() > crate::query::MAX_FUSION_CHUNK_SLOTS {
                                return Err(Error::Query("too many nominated passages".into()));
                            }
                        }
                    }
                }
                nominated.sort_unstable();
                nominated.dedup();
            }
            // Seed the matrix with organic scores, retaining real zero and
            // negative values. Scope determines whether a hit nominates a passage.
            for (feature_index, feature) in plan.features.iter().enumerate() {
                for (doc_index, &candidate_index) in candidate_indices.iter().enumerate() {
                    let candidate = &candidates[candidate_index];
                    let Some(hit) =
                        organic.get(feature_index, candidate.segment_id, candidate.doc_id)
                    else {
                        continue;
                    };
                    if feature.scope == ScoreScope::Document {
                        doc_values[doc_index][feature_index] = Some(hit.score);
                    } else {
                        for (field, positions) in &hit.positions {
                            if *field != feature.query.field.0 {
                                continue;
                            }
                            for position in positions {
                                let key = (hit.doc_id, position.position as u16);
                                if let std::collections::btree_map::Entry::Vacant(entry) =
                                    passages.entry(key)
                                {
                                    matrix_values = matrix_values.saturating_add(count);
                                    if matrix_values > MAX_FEATURE_VALUES {
                                        return Err(Error::Query(
                                            "L1 feature matrix budget exceeded".into(),
                                        ));
                                    }
                                    entry.insert(vec![None; count]);
                                }
                                let value = &mut passages.get_mut(&key).expect("inserted passage")
                                    [feature_index];
                                if value.is_some() {
                                    return Err(Error::Query(
                                        "duplicate organic L1 passage score".into(),
                                    ));
                                }
                                *value = Some(position.score);
                            }
                        }
                    }
                }
            }
            nominated.extend(passages.keys().map(|&(doc, ordinal)| {
                crate::segment::logical_address::LogicalUnit { doc, ordinal }
            }));
            nominated.sort_unstable();
            nominated.dedup();
            for key in &nominated {
                if let std::collections::btree_map::Entry::Vacant(entry) =
                    passages.entry((key.doc, key.ordinal))
                {
                    matrix_values = matrix_values.saturating_add(count);
                    if matrix_values > MAX_FEATURE_VALUES {
                        return Err(Error::Query("L1 feature matrix budget exceeded".into()));
                    }
                    entry.insert(vec![None; count]);
                }
            }
            if plan.seed_document_passages && !plan.all_passages {
                let missing_documents: Vec<_> = documents
                    .iter()
                    .copied()
                    .filter(|doc| {
                        let index = nominated.partition_point(|key| key.doc < *doc);
                        nominated.get(index).is_none_or(|key| key.doc != *doc)
                    })
                    .collect();
                for &field in &chunk_fields {
                    let locations = reader
                        .candidate_locations(
                            crate::dsl::Field(field),
                            &missing_documents,
                            MAX_FEATURE_VALUES.saturating_sub(seed_locations),
                            &mut probe_budget.sparse,
                        )
                        .await?;
                    seed_locations += locations.len();
                    for location in locations {
                        if let std::collections::btree_map::Entry::Vacant(entry) =
                            passages.entry((location.doc, location.ordinal))
                        {
                            matrix_values = matrix_values.saturating_add(count);
                            if matrix_values > MAX_FEATURE_VALUES {
                                return Err(Error::Query(
                                    "L1 feature matrix budget exceeded".into(),
                                ));
                            }
                            entry.insert(vec![None; count]);
                        }
                    }
                }
                nominated = passages
                    .keys()
                    .map(
                        |&(doc, ordinal)| crate::segment::logical_address::LogicalUnit {
                            doc,
                            ordinal,
                        },
                    )
                    .collect();
            }
            for (feature_index, feature) in plan.features.iter().enumerate() {
                if !plan.backfill {
                    continue;
                }
                if !maxsim[feature_index].is_empty() {
                    for (values, &i) in doc_values.iter_mut().zip(&candidate_indices) {
                        values[feature_index] = maxsim[feature_index][i];
                    }
                    continue;
                }
                let wanted = |document: usize| {
                    masks[feature_index]
                        .as_ref()
                        .is_none_or(|mask| mask[candidate_indices[document]])
                };
                let missing_documents: Vec<_> = documents
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &doc)| {
                        (wanted(i)
                            && (feature.scope == ScoreScope::Chunk
                                || doc_values[i][feature_index].is_none()))
                        .then_some(doc)
                    })
                    .collect();
                let missing_passages: Vec<_> = nominated
                    .iter()
                    .copied()
                    .filter(|key| {
                        passages[&(key.doc, key.ordinal)][feature_index].is_none()
                            && (masks[feature_index].is_none()
                                || documents.binary_search(&key.doc).is_ok_and(&wanted))
                    })
                    .collect();
                let mut locations = if feature.scope == ScoreScope::Chunk && !plan.all_passages {
                    reader
                        .candidate_passage_locations(
                            feature.query.field,
                            &missing_passages,
                            &mut probe_budget.sparse,
                        )
                        .await?
                } else {
                    reader
                        .candidate_locations(
                            feature.query.field,
                            &missing_documents,
                            MAX_FEATURE_VALUES.saturating_sub(scored_values),
                            &mut probe_budget.sparse,
                        )
                        .await?
                };
                if feature.scope == ScoreScope::Chunk {
                    locations.retain(|location| {
                        passages
                            .get(&(location.doc, location.ordinal))
                            .is_none_or(|row| row[feature_index].is_none())
                    });
                }
                if locations.len() > MAX_FEATURE_VALUES.saturating_sub(scored_values) {
                    return Err(Error::Query("L1 scored-value budget exceeded".into()));
                }
                let work = locations
                    .len()
                    .checked_mul(feature.query.components.len())
                    .ok_or_else(|| Error::Query("L1 feature work overflow".into()))?;
                scored_values = scored_values
                    .checked_add(work)
                    .filter(|&n| n <= MAX_FEATURE_VALUES)
                    .ok_or_else(|| Error::Query("L1 scored-component budget exceeded".into()))?;
                if locations.is_empty() {
                    continue;
                }
                if let Some(flat) = reader.flat_vectors().get(&feature.query.field.0) {
                    vector_bytes = vector_bytes
                        .checked_add(
                            locations
                                .len()
                                .checked_mul(feature.query.components.len())
                                .and_then(|n| n.checked_mul(flat.vector_byte_size()))
                                .ok_or_else(|| {
                                    Error::Query("L1 vector byte count overflow".into())
                                })?,
                        )
                        .ok_or_else(|| Error::Query("L1 vector byte count overflow".into()))?;
                    if vector_bytes > MAX_VECTOR_BYTES {
                        return Err(Error::Query("L1 exceeds stored vector read budget".into()));
                    }
                }
                locations.sort_unstable_by_key(|location| location.physical);
                let document_scope = feature.scope == ScoreScope::Document;
                let (scores, components) = score_field(
                    self,
                    reader,
                    feature,
                    &locations,
                    stats.as_ref().expect("backfill statistics"),
                    &mut probe_budget,
                    &mut preparations[feature_index],
                )
                .await?;
                if document_scope {
                    reduction_locations.clear();
                    reduction_locations.extend(
                        locations
                            .iter()
                            .enumerate()
                            .map(|(i, location)| (u32::from(location.ordinal), i)),
                    );
                    // Physical reordering must not alter floating-point reductions.
                    reduction_locations
                        .sort_unstable_by_key(|&(ordinal, i)| (locations[i].doc, ordinal));
                    for selected in reduction_locations
                        .chunk_by(|a, b| locations[a.1].doc == locations[b.1].doc)
                    {
                        let doc = locations[selected[0].1].doc;
                        let doc_index = documents
                            .binary_search(&doc)
                            .expect("resolved selected doc");
                        doc_values[doc_index][feature_index] =
                            Some(feature.query.document.score(&components, selected)?);
                    }
                    continue;
                }
                for (location, score) in locations.into_iter().zip(scores) {
                    {
                        let values = match passages.entry((location.doc, location.ordinal)) {
                            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                            std::collections::btree_map::Entry::Vacant(entry) => {
                                matrix_values += count;
                                if matrix_values > MAX_FEATURE_VALUES {
                                    return Err(Error::Query(
                                        "L1 feature matrix budget exceeded".into(),
                                    ));
                                }
                                entry.insert(vec![None; count])
                            }
                        };
                        values[feature_index] = Some(score);
                    }
                }
            }
            let mut passages = passages.into_iter().peekable();
            for (doc_index, &candidate_index) in candidate_indices.iter().enumerate() {
                let candidate = &candidates[candidate_index];
                let document = std::mem::take(&mut doc_values[doc_index]);
                let mut rows = Vec::new();
                while passages
                    .peek()
                    .is_some_and(|((doc, _), _)| *doc == candidate.doc_id)
                {
                    let ((_, ordinal), values) = passages.next().expect("peeked row");
                    rows.push(PassageFeatures {
                        ordinal,
                        score: candidate.score,
                        values,
                    });
                }
                let scored_passages = rows.len();
                let mut result = SearchResult {
                    doc_id: candidate.doc_id,
                    segment_id: candidate.segment_id,
                    score: candidate.score,
                    positions: if plan.model.is_some() {
                        Vec::new()
                    } else {
                        candidate.positions.clone()
                    },
                };
                let mut features = CandidateScores {
                    document,
                    passages: rows,
                    scored_passages,
                };
                if let Some(model) = &plan.model {
                    result.score = model.score_candidate(
                        &names,
                        &mut features,
                        plan.document_combiner,
                        rrf.map(|scores| &scores[candidate_index]),
                    )?;
                }
                let CandidateScores {
                    document,
                    passages: mut rows,
                    ..
                } = features;
                if plan.model.is_none() && rows.len() > plan.export_passages {
                    return Err(Error::Query(format!(
                        "feature export would omit {} passages of document {}; increase export_passages or supply l1",
                        rows.len() - plan.export_passages,
                        candidate.doc_id
                    )));
                }
                rows.sort_unstable_by(|a, b| {
                    b.score
                        .total_cmp(&a.score)
                        .then_with(|| a.ordinal.cmp(&b.ordinal))
                });
                rows.truncate(plan.export_passages);
                // A document-only feature never creates an ordinal-zero row.
                if plan.model.is_some() {
                    result.positions = chunk_fields
                        .iter()
                        .map(|&field| {
                            (
                                field,
                                rows.iter()
                                    .map(|row| {
                                        ScoredPosition::new(u32::from(row.ordinal), row.score)
                                    })
                                    .collect(),
                            )
                        })
                        .collect();
                }
                output.push(ScoredCandidate {
                    result,
                    features: CandidateScores {
                        document,
                        passages: rows,
                        scored_passages,
                    },
                });
            }
        }
        output.sort_unstable_by(|a, b| {
            crate::query::compare_search_results_desc(&a.result, &b.result)
        });
        Ok(output)
    }
}

#[cfg(all(test, feature = "native"))]
mod tests {
    use super::*;
    use crate::query::{Query, SparseVectorQuery};
    use crate::structures::{SparseFormat, SparseVectorConfig};
    use crate::{Document, Index, IndexConfig, IndexWriter, RamDirectory, Schema};

    #[tokio::test]
    async fn sparse_backfill_admits_payload_bytes_before_scoring_for_each_precision() {
        let mut schema = Schema::builder();
        let fields: Vec<_> = [
            crate::structures::WeightQuantization::Float32,
            crate::structures::WeightQuantization::UInt8,
        ]
        .into_iter()
        .map(|quantization| {
            schema.add_sparse_vector_field_with_config(
                &format!("sparse_{quantization:?}"),
                true,
                false,
                SparseVectorConfig {
                    format: SparseFormat::Seismic,
                    dims: Some(16),
                    weight_quantization: quantization,
                    ..Default::default()
                },
            )
        })
        .collect();
        let directory = RamDirectory::new();
        let config = IndexConfig::default();
        let mut writer = IndexWriter::create(directory.clone(), schema.build(), config.clone())
            .await
            .unwrap();
        let mut document = Document::new();
        for &field in &fields {
            document.add_sparse_vector(field, vec![(0, 1.0)]);
        }
        writer.add_document(document).unwrap();
        writer.commit().await.unwrap();
        let index = Index::open(directory, config).await.unwrap();
        let searcher = index.reader().await.unwrap().searcher().await.unwrap();
        let reader = &searcher.segment_readers()[0];
        let stats = Arc::new(GlobalStatsBuilder::new().build());
        for field in fields {
            let query = SparseVectorQuery::new(field, vec![(0, 1.0)])
                .candidate_query()
                .unwrap();
            let locations = reader
                .candidate_locations(field, &[0], 1, &mut Default::default())
                .await
                .unwrap();
            let mut budget = CandidateProbeState {
                payload_remaining: 0,
                ..Default::default()
            };
            let error = score_field(
                &searcher,
                reader,
                &CandidateFeature {
                    name: "sparse".into(),
                    scope: ScoreScope::Chunk,
                    depth: None,
                    query,
                },
                &locations,
                &stats,
                &mut budget,
                &mut [ComponentPreparation::default()],
            )
            .await
            .unwrap_err();
            assert!(matches!(error, Error::Query(_)), "{error}");
            assert!(error.to_string().contains("payload read budget"), "{error}");
        }
    }
}
