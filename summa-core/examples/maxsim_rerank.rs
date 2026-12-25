//! Size and time of MaxSim reranking for each way of storing late vectors,
//! over 20,000 documents of 64 vectors that share a direction, as those of
//! late models do:
//! `cargo run --release -p summa-core --example maxsim_rerank -- <empty directory>`.
use summa_core::directories::MmapDirectory;
use summa_core::dsl::{Document, parse_single_index};
use summa_core::index::{Index, IndexConfig, IndexWriter};
use summa_core::query::{MultiValueCombiner, RerankerConfig, SearchResult};

const DOCS: u32 = 20_000;
const VECTORS: usize = 64;
const DIM: usize = 128;
const FORMATS: [(&str, &str); 4] = [
    ("uint8", "dense_vector<128, uint8> [indexed<flat>]"),
    ("maxsim-4", "dense_vector<128> [indexed<maxsim, bits: 4>]"),
    ("maxsim-2", "dense_vector<128> [indexed<maxsim, bits: 2>]"),
    ("maxsim-1", "dense_vector<128> [indexed<maxsim, bits: 1>]"),
];

/// Repeatable unit vectors around one direction.
struct Vectors {
    state: u64,
    common: Vec<f32>,
}

impl Vectors {
    fn new(state: u64) -> Self {
        let mut vectors = Self {
            state: 5,
            common: vec![0.0; DIM],
        };
        vectors.common = vectors.vector();
        vectors.state = state;
        vectors
    }

    fn vector(&mut self) -> Vec<f32> {
        let mut vector = Vec::with_capacity(DIM);
        for common in &self.common {
            self.state = self
                .state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let random = (self.state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            vector.push(3.0 * common + random / 4.0);
        }
        let length = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
        vector.into_iter().map(|x| x / length).collect()
    }
}

fn files_size(path: &std::path::Path) -> u64 {
    let entries = std::fs::read_dir(path).unwrap();
    entries
        .map(|entry| entry.unwrap())
        .map(|entry| match entry.metadata().unwrap() {
            data if data.is_dir() => files_size(&entry.path()),
            data => data.len(),
        })
        .sum()
}

async fn measure(path: &std::path::Path, name: &str, late: &str) {
    let schema = parse_single_index(&format!(
        "index t {{ field body: text [indexed] field late: {late} }}"
    ))
    .unwrap()
    .to_schema();
    let field = |name: &str| schema.get_field(name).unwrap();
    let (body, late) = (field("body"), field("late"));
    std::fs::create_dir_all(path).unwrap();
    let dir = MmapDirectory::new(path);
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), IndexConfig::default())
        .await
        .unwrap();
    let mut vectors = Vectors::new(7);
    let started = std::time::Instant::now();
    for _ in 0..DOCS {
        let mut document = Document::new();
        document.add_text(body, "x");
        for _ in 0..VECTORS {
            document.add_dense_vector(late, vectors.vector());
        }
        while writer.add_document(document.clone()).is_err() {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    }
    writer.commit().await.unwrap();
    writer.force_merge().await.unwrap();
    println!(
        "{name}: {:.0} bytes a document, built in {:.1} s",
        files_size(path) as f64 / f64::from(DOCS),
        started.elapsed().as_secs_f64()
    );

    let index = Index::open(dir, IndexConfig::default()).await.unwrap();
    let searcher = index.reader().await.unwrap().searcher().await.unwrap();
    let segment = searcher.segment_readers()[0].meta().id;
    for (candidates, rows) in [(100u32, 14usize), (100, 32), (100, 64), (1000, 14)] {
        let config = RerankerConfig {
            field: late,
            vector: vec![],
            binary_vector: vec![],
            maxsim_vectors: (0..rows).flat_map(|_| vectors.vector()).collect(),
            combiner: MultiValueCombiner::Max,
            unit_norm: true,
            matryoshka_dims: None,
            rrf_k: 0.0,
        };
        let mut times = Vec::new();
        for round in 0..200u32 {
            let found: Vec<SearchResult> = (0..candidates)
                .map(|at| SearchResult {
                    doc_id: (at * 197 + round * 31) % DOCS,
                    score: 1.0,
                    segment_id: segment,
                    positions: vec![],
                })
                .collect();
            let started = std::time::Instant::now();
            let ranked = summa_core::query::rerank(&searcher, &found, &config, 100)
                .await
                .unwrap();
            times.push(started.elapsed().as_secs_f64() * 1e3);
            assert_eq!(ranked.len(), 100);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "  {candidates} candidates, {rows} query vectors: median {:.2} ms, p95 {:.2} ms",
            times[100], times[190]
        );
    }
}

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() {
    let root = std::path::PathBuf::from(std::env::args().nth(1).expect("an empty directory"));
    for (name, late) in FORMATS {
        measure(&root.join(name), name, late).await;
    }
}
