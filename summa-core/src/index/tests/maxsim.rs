//! MaxSim reranking end to end, against scores computed from the raw vectors.

use crate::directories::RamDirectory;
use crate::dsl::{Document, Field};
use crate::index::{Index, IndexConfig, IndexWriter};
use crate::query::{
    MAX_MAXSIM_QUERY_VECTORS, MultiValueCombiner, RerankerConfig, SearchResult, TermQuery,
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
    let schema = crate::dsl::parse_single_index(&format!(
        "index documents {{
            field name: text [indexed, stored]
            field body: text [indexed]
            field late: dense_vector<{DIM}, {quantization}> [indexed<flat>]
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
