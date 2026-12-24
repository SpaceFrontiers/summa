//! Times MaxSim reranking over 20,000 documents of 64 one-byte vectors:
//! `cargo run --release -p summa-core --example maxsim_rerank -- <empty directory>`.
use summa_core::directories::MmapDirectory;
use summa_core::dsl::{Document, parse_single_index};
use summa_core::index::{Index, IndexConfig, IndexWriter};
use summa_core::query::{MultiValueCombiner, RerankerConfig, SearchResult};
/// Repeatable unit vectors.
struct Vectors(u64);
impl Vectors {
    fn v(&mut self) -> Vec<f32> {
        let r: Vec<f32> = (0..128)
            .map(|_| {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((self.0 >> 40) as f32 / 16777216.0) - 0.5
            })
            .collect();
        let n = r.iter().map(|x| x * x).sum::<f32>().sqrt();
        r.into_iter().map(|x| x / n).collect()
    }
}
#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() {
    let path = std::env::args().nth(1).unwrap();
    let docs: u32 = 20_000;
    let schema = parse_single_index("index t { field body: text [indexed] field late: dense_vector<128, uint8> [indexed<flat>] }").unwrap().to_schema();
    let (body, late) = (
        schema.get_field("body").unwrap(),
        schema.get_field("late").unwrap(),
    );
    let dir = MmapDirectory::new(&path);
    let mut w = IndexWriter::create(dir.clone(), schema, IndexConfig::default())
        .await
        .unwrap();
    let mut r = Vectors(5);
    for _ in 0..docs {
        let mut d = Document::new();
        d.add_text(body, "x");
        for _ in 0..64 {
            d.add_dense_vector(late, r.v());
        }
        while w.add_document(d.clone()).is_err() {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    }
    w.commit().await.unwrap();
    w.force_merge().await.unwrap();
    let index = Index::open(dir, IndexConfig::default()).await.unwrap();
    let reader = index.reader().await.unwrap();
    let s = reader.searcher().await.unwrap();
    let seg = s.segment_readers()[0].meta().id;
    for (n, rows) in [(100u32, 14usize), (100, 32), (100, 64), (1000, 14)] {
        let q: Vec<f32> = (0..rows).flat_map(|_| r.v()).collect();
        let config = RerankerConfig {
            field: late,
            vector: vec![],
            binary_vector: vec![],
            maxsim_vectors: q,
            combiner: MultiValueCombiner::Max,
            unit_norm: true,
            matryoshka_dims: None,
            rrf_k: 0.0,
        };
        let mut times = Vec::new();
        for round in 0..200u32 {
            let c: Vec<SearchResult> = (0..n)
                .map(|k| SearchResult {
                    doc_id: (k * 197 + round * 31) % docs,
                    score: 1.0,
                    segment_id: seg,
                    positions: vec![],
                })
                .collect();
            let t = std::time::Instant::now();
            let out = summa_core::query::rerank(&s, &c, &config, 100)
                .await
                .unwrap();
            assert_eq!(out.len(), 100);
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "{n} candidates, {rows} query vectors: median {:.2} ms, p95 {:.2} ms",
            times[100], times[190]
        );
    }
}
