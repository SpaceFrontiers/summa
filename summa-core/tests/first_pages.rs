#![cfg(feature = "native")]

use std::sync::Arc;
use summa_core::index::{IndexMetadata, IndexWriter};
use summa_core::{Document, IndexConfig, NoMergePolicy, RamDirectory, SchemaBuilder, Searcher};

#[tokio::test]
async fn select_by_global_frequency_and_bind_to_snapshot() {
    let ram = RamDirectory::new();
    let mut schema = SchemaBuilder::default();
    let field = schema.add_text_field("body", true, false);
    let config = IndexConfig {
        num_threads: 1,
        num_indexing_threads: 1,
        merge_policy: Box::new(NoMergePolicy),
        ..Default::default()
    };
    let mut writer = IndexWriter::create(ram.clone(), schema.build(), config)
        .await
        .unwrap();
    let mut prior: Option<Vec<u8>> = None;
    for word in ["left", "right"] {
        for i in 0..24 {
            let mut doc = Document::new();
            doc.add_text(field, format!("common {word} key{i}"));
            writer.add_document(doc).unwrap();
        }
        writer.commit().await.unwrap();
        let metadata = IndexMetadata::load(&ram).await.unwrap();
        let searcher = Searcher::open(
            Arc::new(ram.clone()),
            Arc::new(metadata.schema.clone()),
            &metadata.segment_ids(),
            32,
        )
        .await
        .unwrap();
        if let Some(row) = prior.take() {
            assert!(
                searcher
                    .read_first_page("common", 20, &[1; 32], &row)
                    .is_err()
            );
            assert_eq!(
                searcher.first_page_terms(field, 50).await.unwrap(),
                ["common"]
            );
            assert_eq!(
                searcher.first_page_terms(field, 49).await.unwrap(),
                ["common", "left", "right"]
            );
        }
        let row = searcher
            .precompute_first_page("common", &[1; 32])
            .await
            .unwrap();
        let expected = searcher.query_offset("common", 20, 0).await.unwrap();
        let page = searcher
            .read_first_page("common", 20, &[1; 32], &row)
            .unwrap();
        assert_eq!(page.total_hits, 20);
        for (a, b) in expected.hits.iter().zip(&page.hits) {
            assert_eq!(a.address, b.address);
            assert_eq!(a.score.to_bits(), b.score.to_bits());
        }
        prior = Some(row);
    }
    writer.shutdown().await.unwrap();
}
