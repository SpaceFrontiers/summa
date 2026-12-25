//! MaxSim reranking and L1 branches end to end, against scores computed from
//! the raw vectors.

use crate::directories::RamDirectory;
use crate::dsl::{Document, Field};
use crate::index::{Index, IndexConfig, IndexWriter};
use crate::query::{
    BoostQuery, CandidateFeature, CandidateScoringPlan, MAX_MAXSIM_QUERY_VECTORS, MaxSimQuery,
    MultiValueCombiner, Query, RankingModel, RerankerConfig, ScoreScope, SearchResult, TermQuery,
};

const DIM: usize = 16;

/// Repeatable unit vectors.
struct Vectors(u64);

impl Vectors {
    fn next(&mut self) -> Vec<f32> {
        let raw: Vec<f32> = (0..DIM)
            .map(|_| {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect();
        let norm = raw.iter().map(|v| v * v).sum::<f32>().sqrt();
        raw.into_iter().map(|v| v / norm).collect()
    }

    fn many(&mut self, count: usize) -> Vec<Vec<f32>> {
        (0..count).map(|_| self.next()).collect()
    }
}

fn maxsim(query: &[Vec<f32>], document: &[Vec<f32>]) -> f32 {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    query
        .iter()
        .map(|q| {
            document
                .iter()
                .map(|d| dot(q, d))
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .sum()
}

fn config(field: Field, query: &[Vec<f32>]) -> RerankerConfig {
    RerankerConfig {
        field,
        vector: Vec::new(),
        binary_vector: Vec::new(),
        maxsim_vectors: query.concat(),
        combiner: MultiValueCombiner::Max,
        unit_norm: true,
        matryoshka_dims: None,
        rrf_k: 0.0,
    }
}

struct Fixture {
    dir: RamDirectory,
    name: Field,
    body: Field,
    late: Field,
    documents: Vec<Vec<Vec<f32>>>,
}

/// Three segments of documents with 0 to 12 vectors each, and one with more
/// than a scoring batch holds.
async fn fixture(quantization: &str) -> Fixture {
    fixture_of(&format!(
        "dense_vector<{DIM}, {quantization}> [indexed<flat>]"
    ))
    .await
}

async fn fixture_of(late: &str) -> Fixture {
    let schema = crate::dsl::parse_single_index(&format!(
        "index documents {{
            field name: text [indexed, stored, primary]
            field body: text [indexed]
            field late: {late}
        }}"
    ))
    .unwrap()
    .to_schema();
    let field = |name: &str| schema.get_field(name).unwrap();
    let (name, body, late) = (field("name"), field("body"), field("late"));
    let dir = RamDirectory::new();
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), IndexConfig::default())
        .await
        .unwrap();
    let mut vectors = Vectors(7);
    let documents: Vec<_> = (0..60)
        .map(|at| vectors.many(if at == 31 { 5_000 } else { at % 13 }))
        .collect();
    for (at, document) in documents.iter().enumerate() {
        let mut doc = Document::new();
        doc.add_text(name, at.to_string());
        doc.add_text(body, "wanted");
        for vector in document {
            doc.add_dense_vector(late, vector.clone());
        }
        writer.add_document(doc).unwrap();
        if at % 20 == 19 {
            writer.commit().await.unwrap();
        }
    }
    Fixture {
        dir,
        name,
        body,
        late,
        documents,
    }
}

impl Fixture {
    async fn index(&self) -> Index<RamDirectory> {
        Index::open(self.dir.clone(), IndexConfig::default())
            .await
            .unwrap()
    }

    async fn rerank(
        &self,
        index: &Index<RamDirectory>,
        config: &RerankerConfig,
        limit: usize,
    ) -> crate::Result<Vec<(usize, SearchResult)>> {
        let searcher = index.reader().await?.searcher().await?;
        let query = TermQuery::text(self.body, "wanted");
        let (hits, seen) = searcher
            .search_and_rerank(&query, 60, limit, config)
            .await?;
        assert_eq!(seen, 60);
        let mut named = Vec::new();
        for hit in hits {
            let doc = searcher.doc(hit.segment_id, hit.doc_id).await?.unwrap();
            let name = doc.get_first(self.name).unwrap().as_text().unwrap();
            named.push((name.parse().unwrap(), hit));
        }
        Ok(named)
    }

    /// Documents with vectors, best first.
    fn expected(&self, query: &[Vec<f32>]) -> Vec<(usize, f32)> {
        let mut expected: Vec<_> = self
            .documents
            .iter()
            .enumerate()
            .filter(|(_, document)| !document.is_empty())
            .map(|(at, document)| (at, maxsim(query, document)))
            .collect();
        expected.sort_by(|a, b| b.1.total_cmp(&a.1));
        expected
    }
}

#[tokio::test]
async fn maxsim_reranking_matches_exhaustive_scores_before_and_after_a_merge() {
    for (quantization, tolerance) in [("f32", 1e-3), ("f16", 1e-2), ("uint8", 6e-2)] {
        let fixture = fixture(quantization).await;
        let query = Vectors(99).many(7);
        let expected = fixture.expected(&query);
        let scores: rustc_hash::FxHashMap<_, _> = expected.iter().copied().collect();
        let config = config(fixture.late, &query);
        for merged in [false, true] {
            if merged {
                let mut writer = IndexWriter::open(fixture.dir.clone(), IndexConfig::default())
                    .await
                    .unwrap();
                writer.force_merge().await.unwrap();
            }
            let index = fixture.index().await;
            let segments = index.segment_readers().await.unwrap().len();
            assert_eq!(segments, if merged { 1 } else { 3 });
            let hits = fixture.rerank(&index, &config, 60).await.unwrap();
            // Documents without a vector are left out, as by the other rerankers.
            assert_eq!(hits.len(), expected.len(), "{quantization}");
            for (name, hit) in &hits {
                let wanted = scores[name];
                assert!(
                    (hit.score - wanted).abs() < tolerance,
                    "{quantization} merged={merged} document {name}: {} != {wanted}",
                    hit.score
                );
                assert!(hit.positions.is_empty());
            }
            assert!(
                hits.windows(2)
                    .all(|pair| pair[0].1.score >= pair[1].1.score)
            );
            let first = fixture.rerank(&index, &config, 1).await.unwrap();
            assert_eq!(first[0].0, expected[0].0, "{quantization}");
            assert_eq!(first.len(), 1);
        }
    }
}

/// Codes keep only what decodes from them, so scores are compared with the
/// vectors a document comes back with.
#[tokio::test]
async fn maxsim_index_scores_its_decoded_vectors_through_merges_and_deletions() {
    for bits in [1, 2, 4] {
        let fixture = fixture_of(&format!(
            "dense_vector<{DIM}> [indexed<maxsim, bits: {bits}>]"
        ))
        .await;
        let query = Vectors(99).many(7);
        let config = config(fixture.late, &query);
        let mut before: Option<Vec<(usize, f32)>> = None;
        for step in ["three segments", "merged", "compacted"] {
            if step != "three segments" {
                let mut writer = IndexWriter::open(fixture.dir.clone(), IndexConfig::default())
                    .await
                    .unwrap();
                if step == "compacted" {
                    writer.init_primary_key_dedup().await.unwrap();
                    for name in (0..60).step_by(3) {
                        writer.delete_primary_key(&name.to_string()).unwrap();
                    }
                    writer.commit().await.unwrap();
                }
                writer.force_merge_with_compaction(true).await.unwrap();
            }
            let index = fixture.index().await;
            let segments = index.segment_readers().await.unwrap();
            assert_eq!(segments.len(), if step == "three segments" { 3 } else { 1 });
            let kept = |name: usize| step != "compacted" || !name.is_multiple_of(3);
            let stored: usize = segments
                .iter()
                .map(|segment| segment.maxsim_codes()[&fixture.late.0].num_vectors())
                .sum();
            let documents = fixture.documents.iter().enumerate();
            let given = documents.filter(|(name, _)| kept(*name));
            assert_eq!(
                stored,
                given.map(|(_, vectors)| vectors.len()).sum::<usize>()
            );

            let searcher = index.reader().await.unwrap().searcher().await.unwrap();
            let text = TermQuery::text(fixture.body, "wanted");
            let (hits, _) = searcher
                .search_and_rerank(&text, 60, 60, &config)
                .await
                .unwrap();
            let mut scores = Vec::new();
            for hit in hits {
                let doc = searcher.doc(hit.segment_id, hit.doc_id).await.unwrap();
                let doc = doc.unwrap();
                let name: usize = doc
                    .get_first(fixture.name)
                    .and_then(|name| name.as_text())
                    .unwrap()
                    .parse()
                    .unwrap();
                let decoded: Vec<Vec<f32>> = doc
                    .get_all(fixture.late)
                    .map(|value| value.as_dense_vector().unwrap().to_vec())
                    .collect();
                assert_eq!(decoded.len(), fixture.documents[name].len());
                let expected = maxsim(&query, &decoded);
                assert!(
                    (hit.score - expected).abs() < 2e-2,
                    "{bits} bits, {step}, document {name}: {} != {expected}",
                    hit.score
                );
                scores.push((name, hit.score));
            }
            scores.sort_by_key(|(name, _)| *name);
            let documents = fixture.documents.iter().enumerate();
            let wanted = documents.filter(|(name, vectors)| kept(*name) && !vectors.is_empty());
            assert!(
                scores
                    .iter()
                    .map(|(name, _)| *name)
                    .eq(wanted.map(|(name, _)| name))
            );
            // Codes are copied, never made again.
            if let Some(mut before) = before {
                before.retain(|(name, _)| kept(*name));
                assert_eq!(scores, before, "{bits} bits, {step}");
            }
            before = Some(scores);
        }
    }
}

#[tokio::test]
async fn maxsim_index_refuses_every_use_but_maxsim() {
    let fixture = fixture_of(&format!("dense_vector<{DIM}> [indexed<maxsim>]")).await;
    let index = fixture.index().await;
    let searcher = index.reader().await.unwrap().searcher().await.unwrap();
    let vector = Vectors(3).next();
    let dense = crate::query::DenseVectorQuery::new(fixture.late, vector.clone());
    let error = searcher.search(&dense, 5).await.unwrap_err().to_string();
    assert!(error.contains("cannot be searched"), "{error}");

    let mut single = config(fixture.late, &[]);
    single.vector = vector;
    let error = fixture.rerank(&index, &single, 5).await.unwrap_err();
    assert!(error.to_string().contains("maxsim_vectors"), "{error}");

    let text = TermQuery::text(fixture.body, "wanted");
    let found = searcher.search(&text, 60).await.unwrap();
    let error = searcher
        .score_candidates_with_retrieved(
            &found,
            &plan(&fixture, dense, None, "late"),
            None,
            &[(0, &found)],
        )
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("only MaxSim"), "{error}");
}

#[tokio::test]
async fn maxsim_index_rejects_options_that_mean_nothing_to_it() {
    for (late, reason) in [
        ("dense_vector<8> [indexed<maxsim, bits: 3>]", "1, 2 or 4"),
        ("dense_vector<8, uint8> [indexed<maxsim>]", "storage type"),
        ("dense_vector<8> [indexed<maxsim, nprobe: 9>]", "nprobe"),
        ("dense_vector<8> [indexed<flat, bits: 2>]", "maxsim"),
    ] {
        let parsed = crate::dsl::parse_single_index(&format!("index t {{ field late: {late} }}"));
        let error = match parsed {
            Err(error) => error,
            Ok(parsed) => IndexWriter::create(
                RamDirectory::new(),
                parsed.to_schema(),
                IndexConfig::default(),
            )
            .await
            .err()
            .expect(late),
        };
        assert!(error.to_string().contains(reason), "{late}: {error}");
    }
}

#[tokio::test]
async fn maxsim_reranking_rejects_what_it_cannot_score() {
    let fixture = fixture("uint8").await;
    let index = fixture.index().await;
    let query = Vectors(3).many(2);
    let good = config(fixture.late, &query);
    let mut short = good.clone();
    short.maxsim_vectors.pop();
    let mut infinite = good.clone();
    infinite.maxsim_vectors[DIM] = f32::NAN;
    let mut two_kinds = good.clone();
    two_kinds.vector = query[0].clone();
    let mut prefix = good.clone();
    prefix.matryoshka_dims = Some(8);
    let mut long = good.clone();
    long.maxsim_vectors = vec![0.1; DIM * (MAX_MAXSIM_QUERY_VECTORS + 1)];
    let mut text = good.clone();
    text.field = fixture.body;
    for (bad, reason) in [
        (short, "multiple"),
        (infinite, "non-finite"),
        (two_kinds, "exactly one"),
        (prefix, "matryoshka"),
        (long, "at most"),
        (text, "dense_vector"),
    ] {
        let error = fixture
            .rerank(&index, &bad, 5)
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains(reason), "{reason}: {error}");
    }
}

/// A plan of the text branch and MaxSim, ranked by `formula`.
fn plan(
    fixture: &Fixture,
    late: impl Query,
    depth: Option<usize>,
    formula: &str,
) -> CandidateScoringPlan {
    CandidateScoringPlan {
        features: vec![
            CandidateFeature {
                name: "text".into(),
                scope: ScoreScope::Document,
                depth: None,
                query: TermQuery::text(fixture.body, "wanted")
                    .candidate_query()
                    .unwrap(),
            },
            CandidateFeature {
                name: "late".into(),
                scope: ScoreScope::Document,
                depth,
                query: late.candidate_query().unwrap(),
            },
        ],
        backfill: true,
        model: Some(
            RankingModel::compile(
                formula,
                &["text", "late"],
                &std::collections::BTreeMap::from([("late".into(), -100.0)]),
            )
            .unwrap(),
        ),
        export_passages: 1,
        all_passages: false,
        seed_document_passages: false,
        document_combiner: MultiValueCombiner::Max,
    }
}

#[tokio::test]
async fn maxsim_branch_joins_other_scores_and_equals_the_reranker() {
    for late in [
        "dense_vector<16> [indexed<flat>]",
        "dense_vector<16, uint8> [indexed<flat>]",
        "dense_vector<16> [indexed<maxsim>]",
    ] {
        let fixture = fixture_of(late).await;
        let index = fixture.index().await;
        let searcher = index.reader().await.unwrap().searcher().await.unwrap();
        let query = Vectors(99).many(7);
        let text = TermQuery::text(fixture.body, "wanted");
        let found = searcher.search(&text, 60).await.unwrap();
        let reranked: rustc_hash::FxHashMap<_, _> = fixture
            .rerank(&index, &config(fixture.late, &query), 60)
            .await
            .unwrap()
            .into_iter()
            .map(|(_, hit)| ((hit.segment_id, hit.doc_id), hit.score))
            .collect();

        // The mean over the query vectors, added to the first-stage score.
        let mean = BoostQuery::new(MaxSimQuery::new(fixture.late, query.concat()), 1.0 / 7.0);
        let scored = searcher
            .score_candidates_with_retrieved(
                &found,
                &plan(&fixture, mean, None, "late + text"),
                None,
                &[(0, &found)],
            )
            .await
            .unwrap();
        assert_eq!(scored.len(), 60);
        let without = fixture.documents.iter().filter(|d| d.is_empty()).count();
        assert_eq!(reranked.len(), 60 - without);
        for candidate in &scored {
            let hit = &candidate.result;
            let [text, late] = candidate.features.document[..] else {
                panic!("two features")
            };
            let expected = reranked.get(&(hit.segment_id, hit.doc_id));
            assert_eq!(late, expected.map(|sum| sum * (1.0 / 7.0)));
            // A document without vectors stays, with the default of the formula.
            let total = late.map_or(-100.0, f64::from) + f64::from(text.unwrap());
            assert_eq!(hit.score, total as f32);
        }
    }
}

#[tokio::test]
async fn score_depth_limits_maxsim_to_the_first_of_each_list() {
    let fixture = fixture("uint8").await;
    let index = fixture.index().await;
    let searcher = index.reader().await.unwrap().searcher().await.unwrap();
    let text = TermQuery::text(fixture.body, "wanted");
    let first = searcher.search(&text, 60).await.unwrap();
    // A second branch that prefers the opposite end.
    let mut second = first.clone();
    second.reverse();
    let late = || MaxSimQuery::new(fixture.late, Vectors(5).many(3).concat());
    let mut limited = plan(&fixture, late(), Some(8), "late");
    let mut other = limited.features[0].clone();
    other.name = "other".into();
    limited.features.push(other);
    limited.model = None;
    let retrieved: [(usize, &[SearchResult]); 2] = [(0, &first), (2, &second)];
    let score = async |plan: &CandidateScoringPlan| {
        let mut scored = searcher
            .score_candidates_with_retrieved(&first, plan, None, &retrieved)
            .await
            .unwrap();
        scored.sort_by_key(|row| (row.result.segment_id, row.result.doc_id));
        scored
    };
    let mut full = limited.clone();
    full.features[1].depth = None;
    let top: Vec<_> = first[..8].iter().chain(&second[..8]).collect();
    let mut kept = 0;
    for (limited, full) in score(&limited).await.iter().zip(score(&full).await) {
        let inside = top.iter().any(|hit| {
            (hit.segment_id, hit.doc_id) == (limited.result.segment_id, limited.result.doc_id)
        });
        let expected = full.features.document[1].filter(|_| inside);
        assert_eq!(limited.features.document[1], expected);
        assert_eq!(limited.features.document[0], full.features.document[0]);
        kept += usize::from(expected.is_some());
    }
    assert!(kept > 8, "both lists contribute: {kept}");
    // Without lists to rank by, the depth has no meaning.
    let error = searcher
        .score_candidates(&first, &limited, None)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("score depth"), "{error}");
}

#[tokio::test]
async fn maxsim_branch_rejects_nomination_passage_scope_and_composition() {
    let fixture = fixture("uint8").await;
    let index = fixture.index().await;
    let searcher = index.reader().await.unwrap().searcher().await.unwrap();
    let query = Vectors(3).many(2);
    let late = MaxSimQuery::new(fixture.late, query.concat());
    let error = searcher.search(&late, 5).await.unwrap_err();
    assert!(error.to_string().contains("score_only"), "{error}");

    let mut passages = plan(&fixture, late.clone(), None, "late");
    passages.features[1].scope = ScoreScope::Chunk;
    let two = crate::query::BooleanQuery::new()
        .should(late.clone())
        .should(late.clone());
    let mut wrong_field = late.clone();
    wrong_field.field = fixture.body;
    let mut short = late.clone();
    short.vectors.pop();
    for (bad, reason) in [
        (passages, "document scope"),
        (plan(&fixture, two, None, "late"), "branch of its own"),
        (plan(&fixture, wrong_field, None, "late"), "dense_vector"),
        (plan(&fixture, short, None, "late"), "multiple"),
    ] {
        let error = bad.validate(searcher.schema()).unwrap_err().to_string();
        assert!(error.contains(reason), "{reason}: {error}");
    }
}
