use crate::directories::RamDirectory;
use crate::dsl::{Document, SchemaBuilder};
use crate::index::{Index, IndexConfig, IndexWriter};

#[tokio::test]
async fn test_scann_training_defers_below_geometry_floor_and_keeps_flat_search() {
    use crate::dsl::{DenseVectorConfig, DenseVectorQuantization, VectorIndexType};

    let mut schema_builder = SchemaBuilder::default();
    let embedding = schema_builder.add_dense_vector_field_with_config(
        "embedding",
        true,
        true,
        DenseVectorConfig {
            dim: 4,
            index_type: VectorIndexType::Scann,
            quantization: DenseVectorQuantization::F32,
            // The selected geometry itself raises readiness above the 100k
            // corpus floor. A tiny corpus must stay flat, not fail sampling.
            num_clusters: Some(200_000),
            target_vectors: None,
            tree_levels: Some(2),
            ivf_routing: crate::dsl::IvfRoutingMode::Auto,
            nprobe: 1,
            unit_norm: true,
            soar: None,
        },
    );
    let schema = schema_builder.build();
    let dir = RamDirectory::new();
    let config = IndexConfig {
        merge_policy: Box::new(crate::merge::NoMergePolicy),
        ..Default::default()
    };
    let mut writer = IndexWriter::create(dir.clone(), schema, config.clone())
        .await
        .unwrap();
    for row in 0..32 {
        let mut document = Document::new();
        document.add_dense_vector(embedding, vec![1.0, row as f32, 0.5, -0.25]);
        writer.add_document(document).unwrap();
    }
    writer.commit().await.unwrap();
    writer.build_vector_index().await.unwrap();
    assert!(writer.segment_manager.trained().is_none());

    let index = Index::open(dir, config).await.unwrap();
    let segment = index.segment_readers().await.unwrap().pop().unwrap();
    assert!(segment.get_vector_index(embedding).is_none());
    let results = segment
        .search_dense_vector(
            embedding,
            &[1.0, 0.0, 0.5, -0.25],
            3,
            1,
            1.0,
            crate::query::MultiValueCombiner::Max,
        )
        .await
        .unwrap();
    assert_eq!(results.len(), 3);
}

#[tokio::test]
async fn test_vector_index_threshold_switch() {
    use crate::dsl::{DenseVectorConfig, DenseVectorQuantization, VectorIndexType};

    // Create schema with a dense vector field configured for IVF-TQ.
    let mut schema_builder = SchemaBuilder::default();
    let title = schema_builder.add_text_field("title", true, true);
    let embedding = schema_builder.add_dense_vector_field_with_config(
        "embedding",
        true, // indexed
        true, // stored
        DenseVectorConfig {
            dim: 8,
            index_type: VectorIndexType::IvfTq,
            quantization: DenseVectorQuantization::F32,
            num_clusters: Some(4), // Small for test
            target_vectors: None,
            tree_levels: None,
            ivf_routing: crate::dsl::IvfRoutingMode::Auto,
            nprobe: 2,
            unit_norm: false,
            soar: None,
        },
    );
    let schema = schema_builder.build();

    let dir = RamDirectory::new();
    let config = IndexConfig {
        merge_policy: Box::new(crate::merge::NoMergePolicy),
        ..Default::default()
    };

    // Phase 1: Add vectors below threshold (should use Flat index)
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), config.clone())
        .await
        .unwrap();

    // Add 30 documents (below threshold of 50)
    for i in 0..30 {
        let mut doc = Document::new();
        doc.add_text(title, format!("Document {}", i));
        // Simple embedding: [i, i, i, i, i, i, i, i] normalized
        let vec: Vec<f32> = (0..8).map(|_| (i as f32) / 30.0).collect();
        doc.add_dense_vector(embedding, vec);
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();

    // Open index and verify it's using Flat (not built yet)
    let index = Index::open(dir.clone(), config.clone()).await.unwrap();
    assert!(
        index.segment_manager.trained().is_none(),
        "Should not have trained centroids below threshold"
    );

    // Search should work with Flat index
    let query_vec: Vec<f32> = vec![0.5; 8];
    let segments = index.segment_readers().await.unwrap();
    assert!(!segments.is_empty());

    let results = segments[0]
        .search_dense_vector(
            embedding,
            &query_vec,
            5,
            0,
            1.0,
            crate::query::MultiValueCombiner::Max,
        )
        .await
        .unwrap();
    assert!(!results.is_empty(), "Flat search should return results");

    // Phase 2: Add more vectors to cross threshold
    let mut writer = IndexWriter::open(dir.clone(), config.clone())
        .await
        .unwrap();

    // Add 30 more documents (total 60, above threshold of 50)
    for i in 30..60 {
        let mut doc = Document::new();
        doc.add_text(title, format!("Document {}", i));
        let vec: Vec<f32> = (0..8).map(|_| (i as f32) / 60.0).collect();
        doc.add_dense_vector(embedding, vec);
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();

    // Manually trigger vector index build (no longer auto-triggered by commit)
    writer.build_vector_index().await.unwrap();

    // Reopen index and verify trained structures are loaded
    let index = Index::open(dir.clone(), config.clone()).await.unwrap();
    assert!(
        index.segment_manager.trained().is_some(),
        "Should have loaded trained centroids for embedding field"
    );

    // Search should still work
    let segments = index.segment_readers().await.unwrap();
    assert_eq!(segments.len(), 2, "test requires two unmerged segments");
    assert!(segments.iter().all(|segment| matches!(
        segment.vector_indexes().get(&embedding.0),
        Some(crate::segment::VectorIndex::IvfTq { .. })
    )));
    let results = segments[0]
        .search_dense_vector(
            embedding,
            &query_vec,
            5,
            0,
            1.0,
            crate::query::MultiValueCombiner::Max,
        )
        .await
        .unwrap();
    assert!(
        !results.is_empty(),
        "Search should return results after build"
    );

    // Phase 3: Verify calling build_vector_index again is a no-op
    let writer = IndexWriter::open(dir.clone(), config.clone())
        .await
        .unwrap();
    writer.build_vector_index().await.unwrap(); // Should skip training

    // Still built (trained structures present in ArcSwap)
    assert!(writer.segment_manager.trained().is_some());
}

#[tokio::test]
async fn test_vector_retrain_atomically_replaces_the_complete_generation() {
    use crate::directories::Directory;
    use crate::dsl::DenseVectorConfig;
    use crate::query::DenseVectorQuery;

    let mut sb = SchemaBuilder::default();
    let embedding = sb.add_dense_vector_field_with_config(
        "embedding",
        true,
        true,
        DenseVectorConfig::ivf_tq(8, Some(4), 2),
    );
    let schema = sb.build();
    let dir = RamDirectory::new();
    let config = IndexConfig {
        merge_policy: Box::new(crate::merge::NoMergePolicy),
        num_indexing_threads: 1,
        ..Default::default()
    };
    let live_index = Index::create(dir.clone(), schema, config.clone())
        .await
        .unwrap();
    let mut writer = live_index.writer();

    for batch in 0..2 {
        for i in 0..24 {
            let n = (batch * 24 + i) as f32;
            let mut doc = Document::new();
            doc.add_dense_vector(
                embedding,
                (0..8).map(|dim| (n * (dim + 1) as f32).sin()).collect(),
            );
            writer.add_document(doc).unwrap();
        }
        writer.commit().await.unwrap();
    }
    writer.build_vector_index().await.unwrap();

    // Hold a searcher for generation 1 across the complete retrain. It must
    // retain both its old segments and their matching old centroid generation.
    let old_reader = live_index.reader().await.unwrap();
    let old_searcher = old_reader.searcher().await.unwrap();
    let first_version = writer.segment_manager.trained().unwrap().centroids[&embedding.0].version;

    // A materially different third segment changes the training sample and is
    // initially encoded with generation 1 by normal ingestion.
    for i in 0..24 {
        let mut doc = Document::new();
        doc.add_dense_vector(
            embedding,
            (0..8)
                .map(|dim| 1000.0 + i as f32 * 17.0 + dim as f32 * 31.0)
                .collect(),
        );
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();
    let before_ids = writer.segment_manager.get_segment_ids().await;

    writer.retrain_vector_index().await.unwrap();
    let trained = writer.segment_manager.trained().unwrap();
    let second_version = trained.centroids[&embedding.0].version;
    assert_ne!(
        first_version, second_version,
        "the expanded corpus must retrain the coarse centroids"
    );

    let after_ids = writer.segment_manager.get_segment_ids().await;
    assert_eq!(after_ids.len(), before_ids.len());
    assert!(
        after_ids.iter().all(|id| !before_ids.contains(id)),
        "every segment using the old generation must be replaced in one step"
    );
    let current_index = Index::open(dir.clone(), config).await.unwrap();
    for segment in current_index.segment_readers().await.unwrap() {
        let Some(crate::segment::VectorIndex::IvfTq { index, codec }) =
            segment.get_vector_index(embedding)
        else {
            panic!("every current segment must contain IVF-TQ");
        };
        let header = index.get().header();
        assert_eq!(header.quantizer_version, second_version);
        assert_eq!(header.codebook_version, codec.fingerprint());
    }

    let old_results = old_searcher
        .search(&DenseVectorQuery::new(embedding, vec![0.25; 8]), 5)
        .await
        .expect("an old reader must remain paired with generation 1");
    assert!(!old_results.is_empty());

    let artifacts = dir
        .list_files(std::path::Path::new(""))
        .await
        .unwrap()
        .into_iter()
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("vector_artifact_"))
        })
        .count();
    assert_eq!(
        artifacts, 1,
        "only the published centroid generation remains (IVF-TQ trains no codebook)"
    );
}

/// Sparse vector needle-in-haystack: one document with unique dimensions.
#[tokio::test]
async fn test_needle_sparse_vector() {
    use crate::query::SparseVectorQuery;

    let mut sb = SchemaBuilder::default();
    let title = sb.add_text_field("title", true, true);
    let sparse = sb.add_sparse_vector_field_with_config(
        "sparse",
        true,
        true,
        crate::structures::SparseVectorConfig {
            format: crate::structures::SparseFormat::MaxScore,
            ..Default::default()
        },
    );
    let schema = sb.build();

    let dir = RamDirectory::new();
    let config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), config.clone())
        .await
        .unwrap();

    // 100 hay documents with sparse vectors on dimensions 0-9
    for i in 0..100 {
        let mut doc = Document::new();
        doc.add_text(title, format!("Hay sparse doc {}", i));
        // All hay docs share dimensions 0-9 with varying weights
        let entries: Vec<(u32, f32)> = (0..10)
            .map(|d| (d, 0.1 + (i as f32 * 0.001) + (d as f32 * 0.01)))
            .collect();
        doc.add_sparse_vector(sparse, entries);
        writer.add_document(doc).unwrap();
    }

    // Needle: unique dimensions 1000, 1001, 1002 (no other doc has these)
    let mut needle = Document::new();
    needle.add_text(title, "Needle sparse document");
    needle.add_sparse_vector(
        sparse,
        vec![(1000, 0.9), (1001, 0.8), (1002, 0.7), (5, 0.3)],
    );
    writer.add_document(needle).unwrap();

    // 50 more hay docs
    for i in 100..150 {
        let mut doc = Document::new();
        doc.add_text(title, format!("More hay sparse doc {}", i));
        let entries: Vec<(u32, f32)> = (0..10).map(|d| (d, 0.2 + (d as f32 * 0.02))).collect();
        doc.add_sparse_vector(sparse, entries);
        writer.add_document(doc).unwrap();
    }

    writer.commit().await.unwrap();

    let index = Index::open(dir.clone(), config.clone()).await.unwrap();
    assert_eq!(index.num_docs().await.unwrap(), 151);

    // Query with needle's unique dimensions
    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();
    let query = SparseVectorQuery::new(sparse, vec![(1000, 1.0), (1001, 1.0), (1002, 1.0)]);
    let results = searcher.search(&query, 10).await.unwrap();
    assert_eq!(results.len(), 1, "Only needle has dims 1000-1002");
    assert!(results[0].score > 0.0, "Needle score should be positive");

    // Verify it's the right document
    let doc = searcher
        .doc(results[0].segment_id, results[0].doc_id)
        .await
        .unwrap()
        .unwrap();
    let title_val = doc.get_first(title).unwrap().as_text().unwrap();
    assert_eq!(title_val, "Needle sparse document");

    // Query with shared dimension — should match many
    let query_shared = SparseVectorQuery::new(sparse, vec![(5, 1.0)]);
    let results = searcher.search(&query_shared, 200).await.unwrap();
    assert!(
        results.len() >= 100,
        "Shared dim 5 should match many docs, got {}",
        results.len()
    );

    // Query with non-existent dimension — should match nothing
    let query_missing = SparseVectorQuery::new(sparse, vec![(99999, 1.0)]);
    let results = searcher.search(&query_missing, 10).await.unwrap();
    assert_eq!(
        results.len(),
        0,
        "Non-existent dimension should match nothing"
    );
}

/// Sparse vector needle across multiple segments with merge.
#[tokio::test]
async fn test_needle_sparse_vector_multi_segment_merge() {
    use crate::query::SparseVectorQuery;

    let mut sb = SchemaBuilder::default();
    let title = sb.add_text_field("title", true, true);
    let sparse = sb.add_sparse_vector_field_with_config(
        "sparse",
        true,
        true,
        crate::structures::SparseVectorConfig {
            format: crate::structures::SparseFormat::MaxScore,
            ..Default::default()
        },
    );
    let schema = sb.build();

    let dir = RamDirectory::new();
    let config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), config.clone())
        .await
        .unwrap();

    // Segment 1: hay
    for i in 0..30 {
        let mut doc = Document::new();
        doc.add_text(title, format!("seg1 hay {}", i));
        doc.add_sparse_vector(sparse, vec![(0, 0.5), (1, 0.3)]);
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();

    // Segment 2: needle + hay
    let mut needle = Document::new();
    needle.add_text(title, "seg2 needle");
    needle.add_sparse_vector(sparse, vec![(500, 0.95), (501, 0.85)]);
    writer.add_document(needle).unwrap();
    for i in 0..29 {
        let mut doc = Document::new();
        doc.add_text(title, format!("seg2 hay {}", i));
        doc.add_sparse_vector(sparse, vec![(0, 0.4), (2, 0.6)]);
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();

    // Verify pre-merge
    let index = Index::open(dir.clone(), config.clone()).await.unwrap();
    assert_eq!(index.num_docs().await.unwrap(), 60);

    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();
    let query = SparseVectorQuery::new(sparse, vec![(500, 1.0), (501, 1.0)]);
    let results = searcher.search(&query, 10).await.unwrap();
    assert_eq!(results.len(), 1, "Pre-merge: needle should be found");
    let doc = searcher
        .doc(results[0].segment_id, results[0].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        doc.get_first(title).unwrap().as_text().unwrap(),
        "seg2 needle"
    );

    // Force merge
    let mut writer = IndexWriter::open(dir.clone(), config.clone())
        .await
        .unwrap();
    writer.force_merge().await.unwrap();

    // Verify post-merge
    let index = Index::open(dir, config).await.unwrap();
    assert_eq!(index.segment_readers().await.unwrap().len(), 1);
    assert_eq!(index.num_docs().await.unwrap(), 60);

    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();
    let query = SparseVectorQuery::new(sparse, vec![(500, 1.0), (501, 1.0)]);
    let results = searcher.search(&query, 10).await.unwrap();
    assert_eq!(results.len(), 1, "Post-merge: needle should still be found");
    let doc = searcher
        .doc(results[0].segment_id, results[0].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        doc.get_first(title).unwrap().as_text().unwrap(),
        "seg2 needle"
    );
}

/// Dense vector needle-in-haystack using brute-force (Flat) search.
#[tokio::test]
async fn test_needle_dense_vector_flat() {
    use crate::dsl::{DenseVectorConfig, VectorIndexType};
    use crate::query::DenseVectorQuery;

    let dim = 16;
    let mut sb = SchemaBuilder::default();
    let title = sb.add_text_field("title", true, true);
    let embedding = sb.add_dense_vector_field_with_config(
        "embedding",
        true,
        true,
        DenseVectorConfig {
            dim,
            index_type: VectorIndexType::Flat,
            quantization: crate::dsl::DenseVectorQuantization::F32,
            num_clusters: None,
            target_vectors: None,
            tree_levels: None,
            ivf_routing: crate::dsl::IvfRoutingMode::Auto,
            nprobe: 0,
            unit_norm: false,
            soar: None,
        },
    );
    let schema = sb.build();

    let dir = RamDirectory::new();
    let config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), config.clone())
        .await
        .unwrap();

    // 100 hay docs: vectors near origin (small random-ish values)
    for i in 0..100 {
        let mut doc = Document::new();
        doc.add_text(title, format!("Hay dense doc {}", i));
        // Hay vectors: low-magnitude, varying direction
        let vec: Vec<f32> = (0..dim)
            .map(|d| ((i * 7 + d * 13) % 100) as f32 / 1000.0)
            .collect();
        doc.add_dense_vector(embedding, vec);
        writer.add_document(doc).unwrap();
    }

    // Needle: vector pointing strongly in one direction [1,1,1,...,1]
    let mut needle = Document::new();
    needle.add_text(title, "Needle dense document");
    let needle_vec: Vec<f32> = vec![1.0; dim];
    needle.add_dense_vector(embedding, needle_vec.clone());
    writer.add_document(needle).unwrap();

    writer.commit().await.unwrap();

    let index = Index::open(dir, config).await.unwrap();
    assert_eq!(index.num_docs().await.unwrap(), 101);

    // Query with the needle vector — it should be the top result
    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();
    let query = DenseVectorQuery::new(embedding, needle_vec);
    let results = searcher.search(&query, 5).await.unwrap();
    assert!(!results.is_empty(), "Should find at least 1 result");

    // The needle (exact match) should be the top result with highest score
    let top_doc = searcher
        .doc(results[0].segment_id, results[0].doc_id)
        .await
        .unwrap()
        .unwrap();
    let top_title = top_doc.get_first(title).unwrap().as_text().unwrap();
    assert_eq!(
        top_title, "Needle dense document",
        "Top result should be the needle (exact vector match)"
    );
    assert!(
        results[0].score > 0.9,
        "Exact match should have very high cosine similarity, got {}",
        results[0].score
    );
}

/// Binary dense vector needle-in-haystack: L1 search + L2 reranking via Hamming distance.
///
/// Tests: single segment, multi-segment, cross-segment rerank, text L1 → binary L2 rerank,
/// score correctness, ranking order, merge preservation.
#[tokio::test]
async fn test_binary_dense_vector_rerank() {
    use crate::dsl::BinaryDenseVectorConfig;
    use crate::query::{BinaryDenseVectorQuery, RerankerConfig, TermQuery};

    let dim_bits = 64; // 64 bits = 8 bytes per vector
    let byte_len = dim_bits / 8;

    let mut sb = SchemaBuilder::default();
    let title = sb.add_text_field("title", true, true);
    let body = sb.add_text_field("body", true, true);
    let bvec = sb.add_binary_dense_vector_field_with_config(
        "bvec",
        true,
        true,
        BinaryDenseVectorConfig::new(dim_bits),
    );
    let schema = sb.build();

    let dir = RamDirectory::new();
    let config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), config.clone())
        .await
        .unwrap();

    // --- Segment 1: needle + hay ---
    // Needle: all 1s
    let needle_vec = vec![0xFF_u8; byte_len];
    let mut needle = Document::new();
    needle.add_text(title, "Needle binary document");
    needle.add_text(body, "searchterm unique content");
    needle.add_binary_dense_vector(bvec, needle_vec.clone());
    writer.add_document(needle).unwrap();

    // 25 hay documents in segment 1
    for i in 0u8..25 {
        let mut doc = Document::new();
        doc.add_text(title, format!("Hay binary doc {}", i));
        doc.add_text(body, "searchterm common filler");
        let v: Vec<u8> = (0..byte_len)
            .map(|d| i.wrapping_add(d as u8) & 0x55)
            .collect();
        doc.add_binary_dense_vector(bvec, v);
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();

    // --- Segment 2: near-needle + more hay ---
    // Near-needle: 63 of 64 bits match (one bit flipped)
    let mut near_vec = vec![0xFF_u8; byte_len];
    near_vec[0] = 0xFE; // flip lowest bit
    let mut near = Document::new();
    near.add_text(title, "Near-needle binary document");
    near.add_text(body, "searchterm close match");
    near.add_binary_dense_vector(bvec, near_vec.clone());
    writer.add_document(near).unwrap();

    // 25 more hay documents in segment 2
    for i in 25u8..50 {
        let mut doc = Document::new();
        doc.add_text(title, format!("Hay binary doc {}", i));
        doc.add_text(body, "searchterm common filler");
        let v: Vec<u8> = (0..byte_len)
            .map(|d| i.wrapping_add(d as u8) & 0x55)
            .collect();
        doc.add_binary_dense_vector(bvec, v);
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();

    let index = Index::open(dir.clone(), config.clone()).await.unwrap();
    assert_eq!(index.num_docs().await.unwrap(), 52);

    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();

    // === Test 1: L1 binary search ===
    let query = BinaryDenseVectorQuery::new(bvec, needle_vec.clone());
    let results = searcher.search(&query, 5).await.unwrap();
    assert!(
        !results.is_empty(),
        "L1 binary search should return results"
    );

    let top_doc = searcher
        .doc(results[0].segment_id, results[0].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        top_doc.get_first(title).unwrap().as_text().unwrap(),
        "Needle binary document",
        "L1: exact match should be top result"
    );
    assert!(
        (results[0].score - 1.0).abs() < 1e-6,
        "Exact match score should be 1.0, got {}",
        results[0].score
    );

    // Near-needle should be second
    assert!(results.len() >= 2);
    let second_doc = searcher
        .doc(results[1].segment_id, results[1].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        second_doc.get_first(title).unwrap().as_text().unwrap(),
        "Near-needle binary document",
        "L1: near-needle should be second"
    );
    let expected_near = 1.0 - 1.0 / dim_bits as f32;
    assert!(
        (results[1].score - expected_near).abs() < 1e-6,
        "Near-needle score should be {}, got {}",
        expected_near,
        results[1].score
    );

    // === Test 2: L1 binary + L2 binary rerank (cross-segment) ===
    let reranker_config = RerankerConfig {
        field: bvec,
        vector: Vec::new(),
        binary_vector: needle_vec.clone(),
        maxsim_vectors: Vec::new(),
        combiner: crate::query::MultiValueCombiner::Max,
        unit_norm: false,
        matryoshka_dims: None,
        rrf_k: 0.0,
    };

    let query = BinaryDenseVectorQuery::new(bvec, needle_vec.clone());
    let (reranked, _total) = searcher
        .search_and_rerank(&query, 52, 5, &reranker_config)
        .await
        .unwrap();
    assert!(!reranked.is_empty(), "Reranker should return results");

    let top_doc = searcher
        .doc(reranked[0].segment_id, reranked[0].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        top_doc.get_first(title).unwrap().as_text().unwrap(),
        "Needle binary document",
        "Reranked: exact match should be top"
    );
    assert!(
        (reranked[0].score - 1.0).abs() < 1e-6,
        "Reranked exact match score should be 1.0, got {}",
        reranked[0].score
    );
    assert!(reranked.len() >= 2);
    let second_doc = searcher
        .doc(reranked[1].segment_id, reranked[1].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        second_doc.get_first(title).unwrap().as_text().unwrap(),
        "Near-needle binary document",
        "Reranked: near-needle should be second"
    );
    assert!(
        (reranked[1].score - expected_near).abs() < 1e-6,
        "Reranked near-needle score should be {}, got {}",
        expected_near,
        reranked[1].score
    );

    // === Test 3: Text L1 → Binary L2 rerank ===
    // L1 retrieves all "searchterm" docs (BM25 order), L2 reranks by Hamming
    let text_query = TermQuery::text(body, "searchterm");
    let (reranked, _total) = searcher
        .search_and_rerank(&text_query, 52, 5, &reranker_config)
        .await
        .unwrap();
    assert!(!reranked.is_empty(), "Text+rerank should return results");

    // After binary reranking, needle (exact match) should be top
    let top_doc = searcher
        .doc(reranked[0].segment_id, reranked[0].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        top_doc.get_first(title).unwrap().as_text().unwrap(),
        "Needle binary document",
        "Text L1 + Binary L2: exact match should be top after reranking"
    );
    assert!(
        (reranked[0].score - 1.0).abs() < 1e-6,
        "Text+rerank: needle score should be 1.0, got {}",
        reranked[0].score
    );
    // Near-needle should be second
    let second_doc = searcher
        .doc(reranked[1].segment_id, reranked[1].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        second_doc.get_first(title).unwrap().as_text().unwrap(),
        "Near-needle binary document",
        "Text L1 + Binary L2: near-needle should be second after reranking"
    );

    // All reranked scores should be monotonically non-increasing
    for w in reranked.windows(2) {
        assert!(
            w[0].score >= w[1].score,
            "Reranked scores should be non-increasing: {} < {}",
            w[0].score,
            w[1].score
        );
    }

    // === Test 4: After merge — verify reranking still works ===
    let mut writer = IndexWriter::open(dir.clone(), config.clone())
        .await
        .unwrap();
    writer.force_merge().await.unwrap();

    let index = Index::open(dir, config).await.unwrap();
    assert_eq!(index.segment_readers().await.unwrap().len(), 1);
    assert_eq!(index.num_docs().await.unwrap(), 52);

    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();

    // Text L1 → Binary L2 rerank after merge
    let text_query = TermQuery::text(body, "searchterm");
    let (reranked, _total) = searcher
        .search_and_rerank(&text_query, 52, 5, &reranker_config)
        .await
        .unwrap();
    assert!(
        !reranked.is_empty(),
        "Post-merge: reranker should return results"
    );

    let top_doc = searcher
        .doc(reranked[0].segment_id, reranked[0].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        top_doc.get_first(title).unwrap().as_text().unwrap(),
        "Needle binary document",
        "Post-merge: needle should be top after reranking"
    );
    assert!(
        (reranked[0].score - 1.0).abs() < 1e-6,
        "Post-merge: needle score should be 1.0, got {}",
        reranked[0].score
    );
    let second_doc = searcher
        .doc(reranked[1].segment_id, reranked[1].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        second_doc.get_first(title).unwrap().as_text().unwrap(),
        "Near-needle binary document",
        "Post-merge: near-needle should be second after reranking"
    );
}

/// Combined: full-text + sparse + dense in the same index.
/// Verifies all three retrieval paths work independently on the same dataset.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_needle_combined_all_modalities() {
    use crate::directories::MmapDirectory;
    use crate::dsl::{DenseVectorConfig, VectorIndexType};
    use crate::query::{DenseVectorQuery, SparseVectorQuery, TermQuery};

    let tmp_dir = tempfile::tempdir().unwrap();
    let dir = MmapDirectory::new(tmp_dir.path());

    let dim = 8;
    let mut sb = SchemaBuilder::default();
    let title = sb.add_text_field("title", true, true);
    let body = sb.add_text_field("body", true, true);
    let sparse = sb.add_sparse_vector_field_with_config(
        "sparse",
        true,
        true,
        crate::structures::SparseVectorConfig {
            format: crate::structures::SparseFormat::MaxScore,
            ..Default::default()
        },
    );
    let embedding = sb.add_dense_vector_field_with_config(
        "embedding",
        true,
        true,
        DenseVectorConfig {
            dim,
            index_type: VectorIndexType::Flat,
            quantization: crate::dsl::DenseVectorQuantization::F32,
            num_clusters: None,
            target_vectors: None,
            tree_levels: None,
            ivf_routing: crate::dsl::IvfRoutingMode::Auto,
            nprobe: 0,
            unit_norm: false,
            soar: None,
        },
    );
    let schema = sb.build();

    let config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), config.clone())
        .await
        .unwrap();

    // 80 hay docs with all three modalities
    for i in 0..80u32 {
        let mut doc = Document::new();
        doc.add_text(title, format!("Hay doc {}", i));
        doc.add_text(body, "general filler text about nothing special");
        doc.add_sparse_vector(sparse, vec![(0, 0.3), (1, 0.2), ((i % 10) + 10, 0.5)]);
        let vec: Vec<f32> = (0..dim)
            .map(|d| ((i as usize * 3 + d * 7) % 50) as f32 / 100.0)
            .collect();
        doc.add_dense_vector(embedding, vec);
        writer.add_document(doc).unwrap();
    }

    // Needle doc: unique in ALL three modalities
    let mut needle = Document::new();
    needle.add_text(title, "The extraordinary rhinoceros");
    needle.add_text(
        body,
        "This document about rhinoceros is the only one with this word",
    );
    needle.add_sparse_vector(sparse, vec![(9999, 0.99), (9998, 0.88)]);
    let needle_vec = vec![0.9; dim];
    needle.add_dense_vector(embedding, needle_vec.clone());
    writer.add_document(needle).unwrap();

    writer.commit().await.unwrap();

    let index = Index::open(dir, config).await.unwrap();
    assert_eq!(index.num_docs().await.unwrap(), 81);

    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();

    // --- Full-text needle ---
    let tq = TermQuery::text(body, "rhinoceros");
    let results = searcher.search(&tq, 10).await.unwrap();
    assert_eq!(
        results.len(),
        1,
        "Full-text: should find exactly the needle"
    );
    let doc = searcher
        .doc(results[0].segment_id, results[0].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert!(
        doc.get_first(title)
            .unwrap()
            .as_text()
            .unwrap()
            .contains("rhinoceros")
    );

    // --- Sparse vector needle ---
    let sq = SparseVectorQuery::new(sparse, vec![(9999, 1.0), (9998, 1.0)]);
    let results = searcher.search(&sq, 10).await.unwrap();
    assert_eq!(results.len(), 1, "Sparse: should find exactly the needle");
    let doc = searcher
        .doc(results[0].segment_id, results[0].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert!(
        doc.get_first(title)
            .unwrap()
            .as_text()
            .unwrap()
            .contains("rhinoceros")
    );

    // --- Dense vector needle ---
    let dq = DenseVectorQuery::new(embedding, needle_vec);
    let results = searcher.search(&dq, 1).await.unwrap();
    assert!(!results.is_empty(), "Dense: should find at least 1 result");
    let doc = searcher
        .doc(results[0].segment_id, results[0].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        doc.get_first(title).unwrap().as_text().unwrap(),
        "The extraordinary rhinoceros",
        "Dense: top-1 should be the needle"
    );

    // Verify all three found the same document
    let ft_doc_id = {
        let tq = TermQuery::text(body, "rhinoceros");
        let r = searcher.search(&tq, 1).await.unwrap();
        r[0].doc_id
    };
    let sp_doc_id = {
        let sq = SparseVectorQuery::new(sparse, vec![(9999, 1.0)]);
        let r = searcher.search(&sq, 1).await.unwrap();
        r[0].doc_id
    };
    let dn_doc_id = {
        let dq = DenseVectorQuery::new(embedding, vec![0.9; dim]);
        let r = searcher.search(&dq, 1).await.unwrap();
        r[0].doc_id
    };

    assert_eq!(
        ft_doc_id, sp_doc_id,
        "Full-text and sparse should find same doc"
    );
    assert_eq!(
        sp_doc_id, dn_doc_id,
        "Sparse and dense should find same doc"
    );
}

#[tokio::test]
async fn test_search_fused_hybrid_union() {
    // current_thread runtime → sequential sub-query fallback path
    search_fused_hybrid_union_impl().await;
}

/// Same scenario on a multi-thread runtime: sub-queries fan out on rayon
/// under one block_in_place (the parallel fusion path) — results must be
/// identical to the sequential path, including the query-local MaxScore
/// threshold cell (no cross-sub-query threshold leaking).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_search_fused_hybrid_union_parallel_subqueries() {
    search_fused_hybrid_union_impl().await;
}

async fn search_fused_hybrid_union_impl() {
    use crate::dsl::{DenseVectorConfig, VectorIndexType};
    use crate::query::{DenseVectorQuery, FusionMethod, TermQuery};

    let dim = 8;
    let mut sb = SchemaBuilder::default();
    let title = sb.add_text_field("title", true, true);
    let embedding = sb.add_dense_vector_field_with_config(
        "embedding",
        true,
        true,
        DenseVectorConfig {
            dim,
            index_type: VectorIndexType::Flat,
            quantization: crate::dsl::DenseVectorQuantization::F32,
            num_clusters: None,
            target_vectors: None,
            tree_levels: None,
            ivf_routing: crate::dsl::IvfRoutingMode::Auto,
            nprobe: 0,
            unit_norm: false,
            soar: None,
        },
    );
    let schema = sb.build();

    let dir = RamDirectory::new();
    let config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), config.clone())
        .await
        .unwrap();

    // Doc 0: matches text only (orthogonal vector)
    let mut d = Document::new();
    d.add_text(title, "zebra quantum");
    d.add_dense_vector(embedding, vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    writer.add_document(d).unwrap();

    // Doc 1: matches vector only
    let mut d = Document::new();
    d.add_text(title, "unrelated words here");
    d.add_dense_vector(embedding, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    writer.add_document(d).unwrap();

    // Doc 2: matches both (strongest text match via tf=2, near-exact vector)
    let mut d = Document::new();
    d.add_text(title, "zebra zebra habitat");
    d.add_dense_vector(embedding, vec![0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    writer.add_document(d).unwrap();

    // Hay
    for i in 0..20 {
        let mut d = Document::new();
        d.add_text(title, format!("filler document number {}", i));
        d.add_dense_vector(embedding, vec![0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]);
        writer.add_document(d).unwrap();
    }
    writer.commit().await.unwrap();

    let index = Index::open(dir, config).await.unwrap();
    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();

    let text_query = TermQuery::text(title, "zebra");
    let dense_query =
        DenseVectorQuery::new(embedding, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);

    let fused = searcher
        .search_fused(
            &[(&text_query, 1.0), (&dense_query, 1.0)],
            10,
            10,
            FusionMethod::default(),
            crate::query::MultiValueCombiner::Max,
        )
        .await
        .unwrap();
    let (counted_fused, total_seen) = searcher
        .search_fused_with_count(
            &[(&text_query, 1.0), (&dense_query, 1.0)],
            10,
            10,
            FusionMethod::default(),
            crate::query::MultiValueCombiner::Max,
        )
        .await
        .unwrap();
    assert!(total_seen > 0);
    assert_eq!(
        fused.iter().map(|result| result.doc_id).collect::<Vec<_>>(),
        counted_fused
            .iter()
            .map(|result| result.doc_id)
            .collect::<Vec<_>>()
    );

    // Union semantics: text-only, dense-only, and both-match docs all present
    assert!(fused.len() >= 3, "expected at least 3 fused results");
    assert_eq!(
        fused[0].doc_id, 2,
        "doc matching both retrievers should rank first"
    );
    let ids: Vec<u32> = fused.iter().map(|r| r.doc_id).collect();
    assert!(
        ids.contains(&0),
        "text-only doc must survive fusion (union)"
    );
    assert!(
        ids.contains(&1),
        "dense-only doc must survive fusion (union)"
    );

    // Sanity: neither single retriever alone surfaces all three
    let text_only = searcher.search(&text_query, 10).await.unwrap();
    assert!(!text_only.iter().any(|r| r.doc_id == 1));
}

/// doc_mass cropping: excessive low-weight tail terms of a sparse vector are
/// dropped at indexing time; head terms covering the mass fraction survive.
#[tokio::test]
async fn test_sparse_doc_mass_cropping() {
    use crate::query::SparseVectorQuery;
    use crate::structures::SparseVectorConfig;

    let mut sb = SchemaBuilder::default();
    let mut config = SparseVectorConfig::default().with_doc_mass(0.5);
    config.min_terms = 0;
    let sparse = sb.add_sparse_vector_field_with_config("sparse", true, true, config);
    let schema = sb.build();

    let dir = RamDirectory::new();
    let idx_config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), idx_config.clone())
        .await
        .unwrap();

    // Head term (dim 1) carries most of the mass; dims 3 and 4 are the
    // excessive tail that doc_mass=0.5 must crop.
    let mut doc = Document::new();
    doc.add_sparse_vector(sparse, vec![(1, 10.0), (2, 5.0), (3, 0.1), (4, 0.05)]);
    writer.add_document(doc).unwrap();
    writer.commit().await.unwrap();

    let index = Index::open(dir, idx_config).await.unwrap();
    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();

    // Head dim survives
    let r = searcher
        .search(&SparseVectorQuery::new(sparse, vec![(1, 1.0)]), 10)
        .await
        .unwrap();
    assert_eq!(r.len(), 1, "head term must remain searchable");

    // Tail dims are cropped
    for dim in [3u32, 4u32] {
        let r = searcher
            .search(&SparseVectorQuery::new(sparse, vec![(dim, 1.0)]), 10)
            .await
            .unwrap();
        assert!(
            r.is_empty(),
            "tail dim {} should be cropped by doc_mass",
            dim
        );
    }
}

/// min_terms protects short sparse vectors from doc_mass cropping.
#[tokio::test]
async fn test_sparse_doc_mass_respects_min_terms() {
    use crate::query::SparseVectorQuery;
    use crate::structures::SparseVectorConfig;

    let mut sb = SchemaBuilder::default();
    let mut config = SparseVectorConfig::default().with_doc_mass(0.5);
    config.min_terms = 4; // vector below has exactly 4 entries -> not cropped
    let sparse = sb.add_sparse_vector_field_with_config("sparse", true, true, config);
    let schema = sb.build();

    let dir = RamDirectory::new();
    let idx_config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), idx_config.clone())
        .await
        .unwrap();

    let mut doc = Document::new();
    doc.add_sparse_vector(sparse, vec![(1, 10.0), (2, 5.0), (3, 0.1), (4, 0.05)]);
    writer.add_document(doc).unwrap();
    writer.commit().await.unwrap();

    let index = Index::open(dir, idx_config).await.unwrap();
    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();

    let r = searcher
        .search(&SparseVectorQuery::new(sparse, vec![(4, 1.0)]), 10)
        .await
        .unwrap();
    assert_eq!(r.len(), 1, "short vectors must not be cropped");
}

/// Regression: BinaryDenseVectorQuery must work on a multi-threaded runtime,
/// where the searcher routes through the rayon-parallel sync scorer path.
/// Previously this failed with "sync scorer not supported for this query type".
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_binary_dense_search_multi_thread_runtime() {
    use crate::query::BinaryDenseVectorQuery;

    let byte_len = 8; // 64-bit binary vectors
    let mut sb = SchemaBuilder::default();
    let bvec = sb.add_binary_dense_vector_field("bvec", byte_len * 8, true, true);
    let schema = sb.build();

    let dir = RamDirectory::new();
    let config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), config.clone())
        .await
        .unwrap();

    // Needle: all bits set
    let needle_vec = vec![0xFF_u8; byte_len];
    let mut needle = Document::new();
    needle.add_binary_dense_vector(bvec, needle_vec.clone());
    writer.add_document(needle).unwrap();

    // Hay: half the bits set
    for i in 0u8..20 {
        let mut doc = Document::new();
        let v: Vec<u8> = (0..byte_len)
            .map(|d| i.wrapping_add(d as u8) & 0x55)
            .collect();
        doc.add_binary_dense_vector(bvec, v);
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();

    let index = Index::open(dir, config).await.unwrap();
    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();

    let query = BinaryDenseVectorQuery::new(bvec, needle_vec);
    let results = searcher
        .search(&query, 5)
        .await
        .expect("binary search must work on multi-thread runtime (sync scorer path)");
    assert!(!results.is_empty());
    assert!(
        results[0].score >= 0.99,
        "needle should be an exact Hamming match, got {}",
        results[0].score
    );
}

/// Binary IVF: index built at commit (threshold crossed), searched via IVF path
/// on both async and sync (multi-thread) paths, recall vs brute force.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_binary_ivf_end_to_end() {
    use crate::dsl::{BinaryDenseVectorConfig, BinaryIndexType};
    use crate::query::BinaryDenseVectorQuery;

    let dim_bits = 64;
    let byte_len = dim_bits / 8;

    let mut sb = SchemaBuilder::default();
    let cfg = BinaryDenseVectorConfig::new(dim_bits).with_ivf(Some(8), 8);
    let bvec = sb.add_binary_dense_vector_field_with_config("bvec", true, true, cfg.clone());
    assert_eq!(cfg.index_type, BinaryIndexType::Ivf);
    let schema = sb.build();

    let dir = RamDirectory::new();
    let config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), config.clone())
        .await
        .unwrap();

    // Needle + 199 hay docs (crosses the 100-vector build threshold)
    let needle_vec = vec![0xFF_u8; byte_len];
    let mut needle = Document::new();
    needle.add_binary_dense_vector(bvec, needle_vec.clone());
    writer.add_document(needle).unwrap();

    for i in 0u32..199 {
        let mut doc = Document::new();
        let v: Vec<u8> = (0..byte_len)
            .map(|d| ((i as u8).wrapping_add(d as u8)) & 0x55)
            .collect();
        doc.add_binary_dense_vector(bvec, v);
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();
    writer.build_vector_index().await.unwrap();
    let index = Index::open(dir.clone(), config.clone()).await.unwrap();
    let built_segments = index.segment_readers().await.unwrap();
    assert_eq!(built_segments.len(), 1);
    assert!(matches!(
        built_segments[0].get_vector_index(bvec),
        Some(crate::segment::VectorIndex::BinaryIvf(_))
    ));
    drop(index);
    let first_quantizer =
        writer.segment_manager.trained().unwrap().binary_quantizers[&bvec.0].version;

    // Expand the corpus with the complementary bit distribution, then verify
    // that explicit retraining rebuilds every binary segment against the new
    // global quantizer before an ordinary force merge.
    for i in 0..200u16 {
        let mut doc = Document::new();
        let mut vector = vec![0xAA; byte_len];
        vector[(i as usize) % byte_len] ^= (i as u8).rotate_left((i % 8) as u32);
        doc.add_binary_dense_vector(bvec, vector);
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();
    writer.retrain_vector_index().await.unwrap();
    let second_quantizer =
        writer.segment_manager.trained().unwrap().binary_quantizers[&bvec.0].version;
    assert_ne!(first_quantizer, second_quantizer);
    let retrained = Index::open(dir.clone(), config.clone()).await.unwrap();
    for segment in retrained.segment_readers().await.unwrap() {
        let Some(crate::segment::VectorIndex::BinaryIvf(lazy)) = segment.get_vector_index(bvec)
        else {
            panic!("every retrained binary segment must contain IVF");
        };
        assert_eq!(lazy.get().header().quantizer_version, second_quantizer);
    }
    drop(retrained);
    writer.force_merge().await.unwrap();

    let index = Index::open(dir, config).await.unwrap();
    let segments = index.segment_readers().await.unwrap();
    assert!(
        matches!(
            segments[0].get_vector_index(bvec),
            Some(crate::segment::VectorIndex::BinaryIvf(_))
        ),
        "binary IVF index should be built at commit"
    );

    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();

    // Multi-thread runtime → sync scorer path through the IVF index
    let query = BinaryDenseVectorQuery::new(bvec, needle_vec);
    let results = searcher.search(&query, 5).await.unwrap();
    assert!(!results.is_empty());
    assert!(
        results[0].score >= 0.99,
        "needle must be found through IVF probing, got {}",
        results[0].score
    );
}

/// Ordinary binary merges coalesce each cluster into one run while keeping
/// exact codes, document labels, lookup rows and scores; a later standalone
/// reorder then has nothing to coalesce and keeps the vector file verbatim.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_binary_merge_coalesces_ann_runs_without_reencoding() {
    for with_sparse in [false, true] {
        binary_merge_coalesces_exact_vectors(with_sparse).await;
    }
}

async fn binary_merge_coalesces_exact_vectors(with_sparse: bool) {
    use crate::directories::Directory;
    use crate::dsl::BinaryDenseVectorConfig;
    use crate::query::BinaryDenseVectorQuery;

    let dim_bits = 64;
    let byte_len = dim_bits / 8;
    let mut sb = SchemaBuilder::default();
    sb.set_index_name("merge-coalescing");
    let title = sb.add_text_field("title", true, true);
    let cfg = BinaryDenseVectorConfig::new(dim_bits).with_ivf(Some(8), 8);
    let bvec = sb.add_binary_dense_vector_field_with_config("bvec", true, true, cfg);
    // Sparse maintenance shares the reorder pass; it must not disturb the
    // already coalesced vector file.
    let sparse = with_sparse.then(|| {
        sb.add_sparse_vector_field_with_config(
            "sparse",
            true,
            false,
            crate::structures::SparseVectorConfig {
                format: crate::structures::SparseFormat::Seismic,
                ..Default::default()
            },
        )
    });
    let schema = sb.build();

    let dir = RamDirectory::new();
    let config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), config.clone())
        .await
        .unwrap();
    let add_batch = |writer: &mut IndexWriter<RamDirectory>, offset: u32| {
        for i in 0u32..60 {
            let mut doc = Document::new();
            doc.add_text(title, format!("doc {} hemoglobin", offset + i));
            let value = (offset + i) as u8 | 0x01;
            doc.add_binary_dense_vector(bvec, vec![value; byte_len]);
            if let Some(sparse) = sparse {
                doc.add_sparse_vector(sparse, vec![(0, 1.0), (1 + (i % 5), 0.5)]);
            }
            writer.add_document(doc).unwrap();
        }
    };
    add_batch(&mut writer, 0);
    writer.commit().await.unwrap();
    writer.build_vector_index().await.unwrap();
    add_batch(&mut writer, 100);
    writer.commit().await.unwrap();

    let fragmentation_of = |segments: &[std::sync::Arc<crate::segment::SegmentReader>]| {
        segments
            .iter()
            .filter_map(|segment| segment.ann_health(bvec))
            .map(|health| health.fragmentation())
            .fold(0.0f64, f64::max)
    };
    let needle = vec![0x0f_u8 | 0x01; byte_len];
    let search_scores = |index: Index<RamDirectory>| {
        let needle = needle.clone();
        async move {
            let reader = index.reader().await.unwrap();
            let searcher = reader.searcher().await.unwrap();
            searcher
                .search(&BinaryDenseVectorQuery::new(bvec, needle), 10)
                .await
                .unwrap()
                .iter()
                .map(|hit| hit.score)
                .collect::<Vec<_>>()
        }
    };

    // Two segments, both laid out as built: one run per populated cluster.
    let index = Index::open(dir.clone(), config.clone()).await.unwrap();
    let mut old_segments = index.segment_readers().await.unwrap();
    assert_eq!(old_segments.len(), 2);
    old_segments.sort_by_key(|segment| segment.meta().id);
    let mut old_codes = Vec::new();
    let mut old_labels = Vec::new();
    for segment in &old_segments {
        let exact = segment.flat_vectors().get(&bvec.0).unwrap();
        old_codes.push(
            exact
                .read_vectors_batch(0, exact.num_vectors)
                .await
                .unwrap()
                .as_slice()
                .to_vec(),
        );
        old_labels.push(
            (0..exact.num_vectors)
                .map(|row| exact.get_doc_id(row))
                .collect::<Vec<_>>(),
        );
    }
    let before_scores = search_scores(index).await;
    assert!(!before_scores.is_empty());

    writer.force_merge().await.unwrap();
    let index = Index::open(dir.clone(), config.clone()).await.unwrap();
    let segments = index.segment_readers().await.unwrap();
    assert_eq!(segments.len(), 1);
    let after = fragmentation_of(&segments);
    assert!(
        (after - 1.0).abs() < 1e-9,
        "merge must coalesce binary ANN runs, got fragmentation {after}"
    );
    // Exact codes and labels are the merge-order concatenation of the
    // sources, whichever order the merge visited them in.
    let exact = segments[0].flat_vectors().get(&bvec.0).unwrap();
    let merged_codes = exact
        .read_vectors_batch(0, exact.num_vectors)
        .await
        .unwrap()
        .as_slice()
        .to_vec();
    let first_len = old_codes[0].len();
    let (first, second) = if merged_codes[..first_len] == old_codes[0][..] {
        (0, 1)
    } else {
        (1, 0)
    };
    assert_eq!(
        merged_codes,
        [old_codes[first].clone(), old_codes[second].clone()].concat()
    );
    let first_docs = old_segments[first].num_docs();
    for row in 0..exact.num_vectors {
        let (source, source_row, base) = if row < old_labels[first].len() {
            (first, row, 0)
        } else {
            (second, row - old_labels[first].len(), first_docs)
        };
        let (doc, ordinal) = old_labels[source][source_row];
        assert_eq!(exact.get_doc_id(row), (doc + base, ordinal));
    }
    let merged_scores = search_scores(index).await;
    assert_eq!(before_scores, merged_scores, "merge must not change scores");

    // Nothing is left to coalesce: reorder keeps the vector file verbatim.
    let vector_file = crate::segment::SegmentFiles::new(segments[0].meta().id).vectors;
    let merged_bytes = dir
        .open_read(&vector_file)
        .await
        .unwrap()
        .read_bytes()
        .await
        .unwrap();
    writer.reorder().await.unwrap();
    drop(writer);
    let index = Index::open(dir.clone(), config).await.unwrap();
    let segments = index.segment_readers().await.unwrap();
    let vector_file = crate::segment::SegmentFiles::new(segments[0].meta().id).vectors;
    assert_eq!(
        merged_bytes.as_slice(),
        dir.open_read(&vector_file)
            .await
            .unwrap()
            .read_bytes()
            .await
            .unwrap()
            .as_slice()
    );
    assert_eq!(merged_scores, search_scores(index).await);
}

/// Partial probing with a non-`Max` combiner: reusing the probe's exact scores
/// must not lose the ordinals that live *outside* the probed leaves.
///
/// With `nprobe < num_clusters` a retained document usually has some ordinals in
/// probed leaves (scored during the scan) and some elsewhere (which still have
/// to be read from flat storage). Dropping the latter would silently shrink an
/// additive combiner's score, so the returned score is checked against the exact
/// combination over *every* ordinal of that document.
#[tokio::test]
async fn test_binary_ivf_partial_probe_combines_unprobed_ordinals() {
    use crate::dsl::BinaryDenseVectorConfig;
    use crate::query::{BinaryDenseVectorQuery, MultiValueCombiner};

    let dim_bits = 64;
    let byte_len = dim_bits / 8;

    let mut sb = SchemaBuilder::default();
    let title = sb.add_text_field("title", true, true);
    // 8 leaves, probe only one of them.
    let cfg = BinaryDenseVectorConfig::new(dim_bits).with_ivf(Some(8), 1);
    let bvec = sb.add_binary_dense_vector_field_with_config("bvec", true, true, cfg);
    sb.set_multi(bvec, true);
    let schema = sb.build();

    let dir = RamDirectory::new();
    let config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), config.clone())
        .await
        .unwrap();

    // Every document pairs a vector near one "corner" of the space with a
    // vector near a different corner, so a single probed leaf can only ever
    // hold part of a document.
    let corner = |index: usize| -> Vec<u8> {
        let mut vector = vec![0u8; byte_len];
        vector[index % byte_len] = 0xFF;
        vector[(index * 3 + 1) % byte_len] = 0x0F;
        vector
    };
    let mut vectors_by_title = std::collections::HashMap::new();
    for doc_index in 0usize..40 {
        let ordinals = vec![corner(doc_index), corner(doc_index + 17)];
        let name = format!("doc {doc_index}");
        let mut doc = Document::new();
        doc.add_text(title, name.clone());
        for vector in &ordinals {
            doc.add_binary_dense_vector(bvec, vector.clone());
        }
        writer.add_document(doc).unwrap();
        vectors_by_title.insert(name, ordinals);
    }
    writer.commit().await.unwrap();
    writer.build_vector_index().await.unwrap();
    let mut merge_trigger = Document::new();
    merge_trigger.add_text(title, "merge trigger");
    merge_trigger.add_binary_dense_vector(bvec, vec![0; byte_len]);
    writer.add_document(merge_trigger).unwrap();
    writer.commit().await.unwrap();
    writer.force_merge().await.unwrap();

    let index = Index::open(dir, config).await.unwrap();
    let segments = index.segment_readers().await.unwrap();
    assert!(
        matches!(
            segments[0].get_vector_index(bvec),
            Some(crate::segment::VectorIndex::BinaryIvf(_))
        ),
        "binary IVF payload expected for a partial-probe test"
    );

    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();
    let query_vector = corner(3);
    for combiner in [
        MultiValueCombiner::Sum,
        MultiValueCombiner::Avg,
        MultiValueCombiner::default(),
    ] {
        let results = searcher
            .search(
                &BinaryDenseVectorQuery::new(bvec, query_vector.clone()).with_combiner(combiner),
                3,
            )
            .await
            .unwrap();
        assert!(!results.is_empty(), "{combiner:?} returned nothing");
        for result in &results {
            let document = searcher
                .doc(result.segment_id, result.doc_id)
                .await
                .unwrap()
                .unwrap();
            let name = document
                .get_first(title)
                .unwrap()
                .as_text()
                .unwrap()
                .to_string();
            let Some(ordinals) = vectors_by_title.get(&name) else {
                continue; // the merge trigger has a single ordinal
            };
            let exact: Vec<(u32, f32)> = ordinals
                .iter()
                .enumerate()
                .map(|(ordinal, vector)| {
                    let distance = crate::structures::simd::hamming_distance(&query_vector, vector);
                    (ordinal as u32, 1.0 - distance as f32 / dim_bits as f32)
                })
                .collect();
            let expected = combiner.combine(&exact);
            assert!(
                (result.score - expected).abs() < 1e-6,
                "{combiner:?} score for {name} dropped an unprobed ordinal: got {}, exact {expected}",
                result.score,
            );
        }
    }
}

/// Multi-valued binary IVF: the IVF probe's exact Hamming scores are reused
/// for the ordinals it returned, remaining ordinals are exact-scored from
/// flat storage, and the document combiner sees every ordinal exactly once —
/// so with a full probe (nprobe = num_clusters) top-k scores must equal
/// exact brute-force Hamming. Regression for the single-scan +
/// probe-score-reuse rewrite of the binary IVF search path, on both the
/// async (current-thread) and sync (multi-thread) scorer paths.
async fn binary_ivf_multi_value_exact_scores() {
    use crate::dsl::BinaryDenseVectorConfig;
    use crate::query::BinaryDenseVectorQuery;

    let dim_bits = 64;
    let byte_len = dim_bits / 8;

    let mut sb = SchemaBuilder::default();
    let title = sb.add_text_field("title", true, true);
    let cfg = BinaryDenseVectorConfig::new(dim_bits).with_ivf(Some(4), 4); // full probe
    let bvec = sb.add_binary_dense_vector_field_with_config("bvec", true, true, cfg);
    sb.set_multi(bvec, true);
    let schema = sb.build();

    let dir = RamDirectory::new();
    let config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), config.clone())
        .await
        .unwrap();

    // Needle doc: one exact-match vector plus one far ordinal — Max combiner
    // must score the doc by its best ordinal (the probe-scored one).
    let needle_vec = vec![0xFF_u8; byte_len];
    let mut needle = Document::new();
    needle.add_text(title, "needle");
    needle.add_binary_dense_vector(bvec, needle_vec.clone());
    needle.add_binary_dense_vector(bvec, vec![0x01_u8; byte_len]);
    writer.add_document(needle).unwrap();

    // Near doc: single vector, one bit flipped.
    let mut near_vec = vec![0xFF_u8; byte_len];
    near_vec[0] = 0xFE;
    let mut near = Document::new();
    near.add_text(title, "near");
    near.add_binary_dense_vector(bvec, near_vec);
    writer.add_document(near).unwrap();

    // Aggregate doc: neither ordinal is individually competitive with the
    // exact match, but their Sum must win at document level.
    let aggregate_vec = vec![0xFE_u8; byte_len];
    let mut aggregate = Document::new();
    aggregate.add_text(title, "aggregate");
    aggregate.add_binary_dense_vector(bvec, aggregate_vec.clone());
    aggregate.add_binary_dense_vector(bvec, aggregate_vec);
    writer.add_document(aggregate).unwrap();

    // Hay: two vectors per doc, at most half the bits set (score <= ~0.75).
    for i in 0u32..30 {
        let mut doc = Document::new();
        doc.add_text(title, format!("hay {i}"));
        for ordinal in 0u8..2 {
            let v: Vec<u8> = (0..byte_len)
                .map(|d| ((i as u8).wrapping_add(d as u8).wrapping_add(ordinal)) & 0x55)
                .collect();
            doc.add_binary_dense_vector(bvec, v);
        }
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();
    writer.build_vector_index().await.unwrap();
    let mut merge_trigger = Document::new();
    merge_trigger.add_text(title, "merge trigger");
    merge_trigger.add_binary_dense_vector(bvec, vec![0; byte_len]);
    writer.add_document(merge_trigger).unwrap();
    writer.commit().await.unwrap();
    writer.force_merge().await.unwrap();

    let index = Index::open(dir, config).await.unwrap();
    let segments = index.segment_readers().await.unwrap();
    assert!(
        matches!(
            segments[0].get_vector_index(bvec),
            Some(crate::segment::VectorIndex::BinaryIvf(_))
        ),
        "binary IVF index should be built at commit (65 vectors >= threshold 50)"
    );

    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();
    let results = searcher
        .search(&BinaryDenseVectorQuery::new(bvec, needle_vec), 3)
        .await
        .unwrap();
    assert!(results.len() >= 2);

    let top = searcher
        .doc(results[0].segment_id, results[0].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(top.get_first(title).unwrap().as_text().unwrap(), "needle");
    assert!(
        (results[0].score - 1.0).abs() < 1e-6,
        "needle doc must score by its exact-match ordinal, got {}",
        results[0].score
    );

    let second = searcher
        .doc(results[1].segment_id, results[1].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(second.get_first(title).unwrap().as_text().unwrap(), "near");
    let expected_near = 1.0 - 1.0 / dim_bits as f32;
    assert!(
        (results[1].score - expected_near).abs() < 1e-6,
        "near doc must keep its exact Hamming score {expected_near}, got {}",
        results[1].score
    );

    let summed = searcher
        .search(
            &BinaryDenseVectorQuery::new(bvec, vec![0xFF_u8; byte_len])
                .with_combiner(crate::query::MultiValueCombiner::Sum),
            1,
        )
        .await
        .unwrap();
    let summed_top = searcher
        .doc(summed[0].segment_id, summed[0].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        summed_top.get_first(title).unwrap().as_text().unwrap(),
        "aggregate",
        "non-Max combiners must rank documents after aggregating all ordinals"
    );
    let expected_sum = 2.0 * (1.0 - byte_len as f32 / dim_bits as f32);
    assert!(
        (summed[0].score - expected_sum).abs() < 1e-6,
        "aggregate document must retain its exact Sum score {expected_sum}, got {}",
        summed[0].score
    );
}

#[tokio::test]
async fn test_binary_ivf_multi_value_exact_scores_async_path() {
    binary_ivf_multi_value_exact_scores().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_binary_ivf_multi_value_exact_scores_sync_path() {
    binary_ivf_multi_value_exact_scores().await;
}

/// TurboQuant end-to-end: the payload is built at commit with no training,
/// searched via the estimated-similarity scan, and exact-reranked.
/// Pins recall vs brute force and the needle ranking on the async path.
#[tokio::test]
async fn test_tq_dense_search_end_to_end() {
    use crate::dsl::DenseVectorConfig;
    use crate::query::DenseVectorQuery;

    let dim = 48; // pads to 64
    let doc_count = 400usize;
    let mut sb = SchemaBuilder::default();
    let title = sb.add_text_field("title", true, true);
    let embedding =
        sb.add_dense_vector_field_with_config("embedding", true, true, DenseVectorConfig::tq(dim));
    let schema = sb.build();

    let dir = RamDirectory::new();
    let config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), config.clone())
        .await
        .unwrap();

    // Hash-based coordinates: sin-of-linear-index aliases badly (distinct
    // seeds can produce near-identical vectors), which breaks ranking tests.
    let unit_vector = |seed: usize| -> Vec<f32> {
        let mut values: Vec<f32> = (0..dim)
            .map(|d| {
                let mut state = (seed as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(d as u64);
                state ^= state >> 33;
                state = state.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
                state ^= state >> 33;
                ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect();
        let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
        values.iter_mut().for_each(|v| *v /= norm);
        values
    };
    // 20 clusters of 10 near-duplicates plus 200 background docs. Cluster
    // members sit at cosine ~0.9 to their center while background stays near
    // zero, so exact top-10 for a center query is its own cluster — the
    // separation a 4-bit estimator must preserve.
    let normalize = |mut values: Vec<f32>| -> Vec<f32> {
        let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
        values.iter_mut().for_each(|v| *v /= norm);
        values
    };
    let clusters = 20usize;
    let members = 10usize;
    let mut doc_vectors: Vec<(String, Vec<f32>)> = Vec::new();
    for cluster in 0..clusters {
        let center = unit_vector(cluster);
        for member in 0..members {
            let noise = unit_vector(10_000 + cluster * members + member);
            let vector = normalize(
                center
                    .iter()
                    .zip(&noise)
                    .map(|(c, n)| c + 0.35 * n)
                    .collect(),
            );
            doc_vectors.push((format!("cluster {cluster} member {member}"), vector));
        }
    }
    for background in 0..(doc_count - clusters * members) {
        doc_vectors.push((format!("bg {background}"), unit_vector(50_000 + background)));
    }
    for (doc_title, vector) in &doc_vectors {
        let mut doc = Document::new();
        doc.add_text(title, doc_title.clone());
        doc.add_dense_vector(embedding, vector.clone());
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();

    let index = Index::open(dir, config).await.unwrap();
    // The TQ payload must exist without any build_vector_index() call.
    let segments = index.segment_readers().await.unwrap();
    assert_eq!(segments.len(), 1);
    assert!(
        matches!(
            segments[0].vector_indexes().get(&embedding.0),
            Some(crate::segment::VectorIndex::Tq { .. })
        ),
        "TQ segment payload must be built at commit with no training"
    );

    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();

    // Exact-duplicate queries must rank their document first (post re-rank),
    // including against nine near-duplicates from the same cluster.
    for target in [0usize, 137, 399] {
        let (target_title, target_vector) = &doc_vectors[target];
        let query = DenseVectorQuery::new(embedding, target_vector.clone());
        let results = searcher.search(&query, 5).await.unwrap();
        let top = searcher
            .doc(results[0].segment_id, results[0].doc_id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            top.get_first(title).unwrap().as_text().unwrap(),
            target_title.as_str(),
            "duplicate query must rank its own document first"
        );
        assert!(
            results[0].score > 0.999,
            "exact re-rank must restore the true cosine, got {}",
            results[0].score
        );
    }

    // Recall@10 vs exact cosine for every cluster-center query.
    let k = 10;
    let mut recall_hits = 0usize;
    let mut recall_total = 0usize;
    for cluster in 0..clusters {
        let query_vector = unit_vector(cluster);
        let mut exact: Vec<(usize, f32)> = doc_vectors
            .iter()
            .enumerate()
            .map(|(index, (_, vector))| {
                let dot: f32 = vector.iter().zip(&query_vector).map(|(a, b)| a * b).sum();
                (index, dot)
            })
            .collect();
        exact.sort_by(|a, b| b.1.total_cmp(&a.1));
        let expected: std::collections::HashSet<&str> = exact[..k]
            .iter()
            .map(|(index, _)| doc_vectors[*index].0.as_str())
            .collect();

        let query = DenseVectorQuery::new(embedding, query_vector);
        let results = searcher.search(&query, k).await.unwrap();
        for result in &results {
            let doc = searcher
                .doc(result.segment_id, result.doc_id)
                .await
                .unwrap()
                .unwrap();
            let doc_title = doc.get_first(title).unwrap().as_text().unwrap().to_string();
            recall_hits += usize::from(expected.contains(doc_title.as_str()));
        }
        recall_total += k;
    }
    let recall = recall_hits as f32 / recall_total as f32;
    assert!(
        recall >= 0.9,
        "TQ recall@{k} vs exact cosine must stay high with 2x re-rank, got {recall}"
    );
}

/// TQ on the sync scorer path (multi-thread runtime), mirroring
/// test_binary_dense_search_multi_thread_runtime.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_tq_dense_search_multi_thread_runtime() {
    use crate::dsl::DenseVectorConfig;
    use crate::query::DenseVectorQuery;

    let dim = 24; // pads to 32
    let mut sb = SchemaBuilder::default();
    let embedding =
        sb.add_dense_vector_field_with_config("embedding", true, true, DenseVectorConfig::tq(dim));
    let schema = sb.build();

    let dir = RamDirectory::new();
    let config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), config.clone())
        .await
        .unwrap();

    let needle: Vec<f32> = {
        let mut v = vec![1.0f32; dim];
        let norm = (dim as f32).sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
        v
    };
    let mut doc = Document::new();
    doc.add_dense_vector(embedding, needle.clone());
    writer.add_document(doc).unwrap();
    for i in 0..40 {
        let mut doc = Document::new();
        let mut v: Vec<f32> = (0..dim)
            .map(|d| (((i * 13 + d * 7) as f32) * 1.3).sin())
            .collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
        doc.add_dense_vector(embedding, v);
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();

    let index = Index::open(dir, config).await.unwrap();
    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();
    let results = searcher
        .search(&DenseVectorQuery::new(embedding, needle), 5)
        .await
        .expect("TQ search must work on multi-thread runtime (sync scorer path)");
    assert!(!results.is_empty());
    assert!(
        results[0].score > 0.999,
        "needle must be an exact match after re-rank, got {}",
        results[0].score
    );
}

/// TQ payloads across a merge: the merged segment keeps a TQ payload
/// (pure byte-copy path) and search results survive doc-base remapping.
#[tokio::test]
async fn test_tq_dense_multi_segment_merge_preserves_payload() {
    use crate::dsl::DenseVectorConfig;
    use crate::query::DenseVectorQuery;

    let dim = 24;
    let mut sb = SchemaBuilder::default();
    let title = sb.add_text_field("title", true, true);
    let embedding =
        sb.add_dense_vector_field_with_config("embedding", true, true, DenseVectorConfig::tq(dim));
    let schema = sb.build();

    let dir = RamDirectory::new();
    let config = IndexConfig {
        merge_policy: Box::new(crate::merge::NoMergePolicy),
        ..IndexConfig::default()
    };

    let unit_vector = |seed: usize| -> Vec<f32> {
        let mut values: Vec<f32> = (0..dim)
            .map(|d| (((seed * 29 + d * 11) as f32) * 0.9).cos())
            .collect();
        let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
        values.iter_mut().for_each(|v| *v /= norm);
        values
    };

    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), config.clone())
        .await
        .unwrap();
    for i in 0..30 {
        let mut doc = Document::new();
        doc.add_text(title, format!("seg1 doc {}", i));
        doc.add_dense_vector(embedding, unit_vector(i));
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();
    for i in 0..30 {
        let mut doc = Document::new();
        doc.add_text(title, format!("seg2 doc {}", i));
        doc.add_dense_vector(embedding, unit_vector(1_000 + i));
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();
    drop(writer);

    let index = Index::open(dir.clone(), config.clone()).await.unwrap();
    assert_eq!(index.segment_readers().await.unwrap().len(), 2);

    async fn top_result(
        searcher: &crate::index::Searcher<RamDirectory>,
        embedding: crate::dsl::Field,
        title: crate::dsl::Field,
        query_vector: Vec<f32>,
    ) -> (String, f32) {
        let query = DenseVectorQuery::new(embedding, query_vector);
        let results = searcher.search(&query, 3).await.unwrap();
        let doc = searcher
            .doc(results[0].segment_id, results[0].doc_id)
            .await
            .unwrap()
            .unwrap();
        (
            doc.get_first(title).unwrap().as_text().unwrap().to_string(),
            results[0].score,
        )
    }

    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();
    let (pre_first, pre_first_score) =
        top_result(&searcher, embedding, title, unit_vector(7)).await;
    let (pre_second, pre_second_score) =
        top_result(&searcher, embedding, title, unit_vector(1_012)).await;
    assert_eq!(pre_first, "seg1 doc 7");
    assert_eq!(pre_second, "seg2 doc 12");

    let mut writer = IndexWriter::open(dir.clone(), config.clone())
        .await
        .unwrap();
    writer.force_merge().await.unwrap();
    drop(writer);

    let index = Index::open(dir, config).await.unwrap();
    let segments = index.segment_readers().await.unwrap();
    assert_eq!(segments.len(), 1);
    assert!(
        matches!(
            segments[0].vector_indexes().get(&embedding.0),
            Some(crate::segment::VectorIndex::Tq { .. })
        ),
        "merged segment must keep its TQ payload (byte-copy merge)"
    );

    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();
    let (post_first, post_first_score) =
        top_result(&searcher, embedding, title, unit_vector(7)).await;
    let (post_second, post_second_score) =
        top_result(&searcher, embedding, title, unit_vector(1_012)).await;
    assert_eq!(post_first, "seg1 doc 7", "doc bases must survive the merge");
    assert_eq!(post_second, "seg2 doc 12");
    assert!((post_first_score - pre_first_score).abs() < 1e-5);
    assert!((post_second_score - pre_second_score).abs() < 1e-5);
}

/// IVF-TQ end-to-end: coarse centroids trained via build_vector_index (no
/// codebook), segments rebuilt into the generation, probed search feeding
/// exact re-rank, and payload survival across a merge.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_ivf_tq_end_to_end_with_merge() {
    use crate::dsl::DenseVectorConfig;
    use crate::query::DenseVectorQuery;

    let dim = 32;
    let clusters = 12usize;
    let members = 20usize;
    let mut sb = SchemaBuilder::default();
    let title = sb.add_text_field("title", true, true);
    let embedding = sb.add_dense_vector_field_with_config(
        "embedding",
        true,
        true,
        DenseVectorConfig::ivf_tq(dim, Some(8), 8),
    );
    let schema = sb.build();

    let dir = RamDirectory::new();
    let config = IndexConfig {
        merge_policy: Box::new(crate::merge::NoMergePolicy),
        ..IndexConfig::default()
    };

    let unit_vector = |seed: usize| -> Vec<f32> {
        let mut values: Vec<f32> = (0..dim)
            .map(|d| {
                let mut state = (seed as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(d as u64);
                state ^= state >> 33;
                state = state.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
                state ^= state >> 33;
                ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect();
        let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
        values.iter_mut().for_each(|v| *v /= norm);
        values
    };
    let normalize = |mut values: Vec<f32>| -> Vec<f32> {
        let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
        values.iter_mut().for_each(|v| *v /= norm);
        values
    };

    // Clustered corpus split across two segments.
    let mut doc_vectors: Vec<(String, Vec<f32>)> = Vec::new();
    for cluster in 0..clusters {
        let center = unit_vector(cluster);
        for member in 0..members {
            let noise = unit_vector(90_000 + cluster * members + member);
            let vector = normalize(
                center
                    .iter()
                    .zip(&noise)
                    .map(|(c, n)| c + 0.35 * n)
                    .collect(),
            );
            doc_vectors.push((format!("cluster {cluster} member {member}"), vector));
        }
    }
    let mut writer = IndexWriter::create(dir.clone(), schema.clone(), config.clone())
        .await
        .unwrap();
    let half = doc_vectors.len() / 2;
    for (doc_title, vector) in &doc_vectors[..half] {
        let mut doc = Document::new();
        doc.add_text(title, doc_title.clone());
        doc.add_dense_vector(embedding, vector.clone());
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();
    for (doc_title, vector) in &doc_vectors[half..] {
        let mut doc = Document::new();
        doc.add_text(title, doc_title.clone());
        doc.add_dense_vector(embedding, vector.clone());
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();
    // Train coarse centroids and rebuild both segments into the generation.
    writer.build_vector_index().await.unwrap();
    drop(writer);

    let index = Index::open(dir.clone(), config.clone()).await.unwrap();
    let segments = index.segment_readers().await.unwrap();
    assert!(!segments.is_empty());
    for segment in &segments {
        assert!(
            matches!(
                segment.vector_indexes().get(&embedding.0),
                Some(crate::segment::VectorIndex::IvfTq { .. })
            ),
            "every segment must carry an IVF-TQ payload after training"
        );
    }

    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();

    // Duplicate queries must rank their own document first after re-rank.
    for target in [3usize, half + 7, doc_vectors.len() - 1] {
        let (target_title, target_vector) = &doc_vectors[target];
        let query = DenseVectorQuery::new(embedding, target_vector.clone()).with_nprobe(8);
        let results = searcher.search(&query, 5).await.unwrap();
        let top = searcher
            .doc(results[0].segment_id, results[0].doc_id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            top.get_first(title).unwrap().as_text().unwrap(),
            target_title.as_str(),
            "duplicate query must rank its own document first"
        );
        assert!(results[0].score > 0.999);
    }

    // Recall@10 vs exact cosine for cluster-center queries with full probing.
    let k = 10;
    let mut hits = 0usize;
    let mut total = 0usize;
    for cluster in 0..clusters {
        let query_vector = unit_vector(cluster);
        let mut exact: Vec<(usize, f32)> = doc_vectors
            .iter()
            .enumerate()
            .map(|(index, (_, vector))| {
                let dot: f32 = vector.iter().zip(&query_vector).map(|(a, b)| a * b).sum();
                (index, dot)
            })
            .collect();
        exact.sort_by(|a, b| b.1.total_cmp(&a.1));
        let expected: std::collections::HashSet<&str> = exact[..k]
            .iter()
            .map(|(index, _)| doc_vectors[*index].0.as_str())
            .collect();
        let query = DenseVectorQuery::new(embedding, query_vector).with_nprobe(8);
        let results = searcher.search(&query, k).await.unwrap();
        for result in &results {
            let doc = searcher
                .doc(result.segment_id, result.doc_id)
                .await
                .unwrap()
                .unwrap();
            hits +=
                usize::from(expected.contains(doc.get_first(title).unwrap().as_text().unwrap()));
        }
        total += k;
    }
    let recall = hits as f32 / total as f32;
    assert!(
        recall >= 0.9,
        "IVF-TQ recall@{k} with full probing must stay high, got {recall}"
    );

    // Merge: runs are joined by leaf and results survive doc-base remapping.
    let old_segments = segments;
    let mut writer = IndexWriter::open(dir.clone(), config.clone())
        .await
        .unwrap();
    writer.force_merge().await.unwrap();
    drop(writer);
    let index = Index::open(dir.clone(), config.clone()).await.unwrap();
    let segments = index.segment_readers().await.unwrap();
    assert_eq!(segments.len(), 1);
    assert!(
        matches!(
            segments[0].vector_indexes().get(&embedding.0),
            Some(crate::segment::VectorIndex::IvfTq { .. })
        ),
        "merged segment must keep its IVF-TQ payload"
    );
    assert_eq!(
        segments[0].ann_health(embedding).unwrap().fragmentation(),
        1.0,
        "a merge must leave one run per leaf"
    );
    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();
    let (target_title, target_vector) = &doc_vectors[half + 7];
    let query = DenseVectorQuery::new(embedding, target_vector.clone()).with_nprobe(8);
    let results = searcher.search(&query, 3).await.unwrap();
    let top = searcher
        .doc(results[0].segment_id, results[0].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        top.get_first(title).unwrap().as_text().unwrap(),
        target_title.as_str(),
        "doc bases must survive the merge"
    );

    use crate::directories::{Directory, DirectoryWriter};
    // Earlier versions only copied runs when merging. Put such a payload into
    // the merged segment: a reorder must turn it into what a merge writes now.
    let path = crate::segment::SegmentFiles::new(segments[0].meta().id).vectors;
    let read = async |path: &std::path::Path| {
        let file = dir.open_read(path).await.unwrap();
        file.read_bytes().await.unwrap().as_slice().to_vec()
    };
    let joined = read(&path).await;
    let ann = |segment: &crate::segment::SegmentReader| match segment
        .vector_indexes()
        .get(&embedding.0)
    {
        Some(crate::segment::VectorIndex::IvfTq { index, .. }) => index.get().clone(),
        _ => panic!("IVF-TQ payload expected"),
    };
    let first_row = |segment: &std::sync::Arc<crate::segment::SegmentReader>| {
        let flat = segment.flat_vectors().get(&embedding.0).unwrap().clone();
        async move { flat.read_vectors_batch(0, 1).await.unwrap().to_vec() }
    };
    let merged_first = first_row(&segments[0]).await;
    let mut sources = Vec::new();
    for segment in &old_segments {
        let position = usize::from(first_row(segment).await != merged_first);
        sources.push((position, ann(segment), segment.num_docs()));
    }
    sources.sort_by_key(|(position, ..)| *position);
    let runs = [(&sources[0].1, 0), (&sources[1].1, sources[0].2)];
    let mut copied = Vec::new();
    crate::segment::write_merged_ann(&runs, &mut copied).unwrap();
    use crate::segment::format::{DenseVectorTocEntry, read_dense_toc, write_dense_toc_and_footer};
    let footer = joined.len() - 16;
    let toc = u64::from_le_bytes(joined[footer..footer + 8].try_into().unwrap()) as usize;
    let entries = read_dense_toc(&joined[toc..footer], 2).unwrap();
    let (old_ann, flat) = (&entries[0], &entries[1]);
    assert_eq!(old_ann.offset, 0);
    let flat_offset = copied.len().next_multiple_of(8);
    let mut fragmented = copied.clone();
    fragmented.resize(flat_offset, 0);
    fragmented.extend_from_slice(&joined[flat.offset as usize..][..flat.size as usize]);
    let toc_offset = fragmented.len() as u64;
    let entry = |old: &DenseVectorTocEntry, offset: usize, size: usize| DenseVectorTocEntry {
        field_id: old.field_id,
        index_type: old.index_type,
        offset: offset as u64,
        size: size as u64,
    };
    let entries = [
        entry(old_ann, 0, copied.len()),
        entry(flat, flat_offset, flat.size as usize),
    ];
    write_dense_toc_and_footer(&mut fragmented, toc_offset, &entries).unwrap();
    dir.write(&path, &fragmented).await.unwrap();

    let index = Index::open(dir.clone(), config.clone()).await.unwrap();
    let health = index.segment_readers().await.unwrap()[0]
        .ann_health(embedding)
        .unwrap();
    assert!(health.fragmentation() > 1.0);
    let mut writer = IndexWriter::open(dir.clone(), config.clone())
        .await
        .unwrap();
    writer.reorder().await.unwrap();
    drop(writer);
    let index = Index::open(dir.clone(), config).await.unwrap();
    let segments = index.segment_readers().await.unwrap();
    let path = crate::segment::SegmentFiles::new(segments[0].meta().id).vectors;
    assert!(read(&path).await == joined, "reorder differs from a merge");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_ivf_tq_non_unit_vectors_preserve_cosine_ranking() {
    use crate::dsl::DenseVectorConfig;
    use crate::query::DenseVectorQuery;

    let dim = 8;
    let mut sb = SchemaBuilder::default();
    let title = sb.add_text_field("title", true, true);
    let mut dense_config = DenseVectorConfig::ivf_tq(dim, Some(2), 2);
    dense_config.unit_norm = false;
    let embedding = sb.add_dense_vector_field_with_config("embedding", true, true, dense_config);
    let schema = sb.build();

    let dir = RamDirectory::new();
    let config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema, config.clone())
        .await
        .unwrap();

    let mut exact = Document::new();
    exact.add_text(title, "exact angle");
    exact.add_dense_vector(embedding, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    writer.add_document(exact).unwrap();

    // These vectors dominate an inner-product candidate stage by magnitude,
    // while all have a worse cosine angle than the unit vector above.
    for i in 0..12 {
        let mut large = Document::new();
        large.add_text(title, format!("large magnitude {i}"));
        large.add_dense_vector(
            embedding,
            vec![100.0 + i as f32, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        writer.add_document(large).unwrap();
    }
    for i in 0..52 {
        let mut hay = Document::new();
        hay.add_text(title, format!("orthogonal {i}"));
        hay.add_dense_vector(
            embedding,
            vec![0.0, 1.0 + i as f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        writer.add_document(hay).unwrap();
    }
    writer.commit().await.unwrap();
    writer.build_vector_index().await.unwrap();
    drop(writer);

    let index = Index::open(dir, config).await.unwrap();
    assert!(matches!(
        index.segment_readers().await.unwrap()[0].get_vector_index(embedding),
        Some(crate::segment::VectorIndex::IvfTq { .. })
    ));
    let searcher = index.reader().await.unwrap().searcher().await.unwrap();
    let query = DenseVectorQuery::new(embedding, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .with_nprobe(2);
    let results = searcher.search(&query, 1).await.unwrap();
    let top = searcher
        .doc(results[0].segment_id, results[0].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        top.get_first(title).unwrap().as_text().unwrap(),
        "exact angle"
    );
    assert!(
        (results[0].score - 1.0).abs() < 1e-4,
        "exact cosine score should remain approximately one, got {}",
        results[0].score
    );
}

#[tokio::test]
async fn test_tq_multi_value_sum_aggregates_before_candidate_cut() {
    use crate::dsl::DenseVectorConfig;
    use crate::query::{DenseVectorQuery, MultiValueCombiner};

    let dim = 8;
    let mut sb = SchemaBuilder::default();
    let title = sb.add_text_field("title", true, true);
    let embedding =
        sb.add_dense_vector_field_with_config("embedding", true, true, DenseVectorConfig::tq(dim));
    sb.set_multi(embedding, true);
    let schema = sb.build();

    let dir = RamDirectory::new();
    let config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema, config.clone())
        .await
        .unwrap();

    let mut exact = Document::new();
    exact.add_text(title, "best ordinal");
    exact.add_dense_vector(embedding, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    writer.add_document(exact).unwrap();

    let mut aggregate = Document::new();
    aggregate.add_text(title, "best document sum");
    for second in [0.6, -0.6] {
        aggregate.add_dense_vector(embedding, vec![0.8, second, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }
    writer.add_document(aggregate).unwrap();

    for i in 0..60 {
        let mut hay = Document::new();
        hay.add_text(title, format!("hay {i}"));
        hay.add_dense_vector(embedding, vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        writer.add_document(hay).unwrap();
    }
    writer.commit().await.unwrap();
    drop(writer);

    let index = Index::open(dir, config).await.unwrap();
    assert!(matches!(
        index.segment_readers().await.unwrap()[0].get_vector_index(embedding),
        Some(crate::segment::VectorIndex::Tq { .. })
    ));
    let searcher = index.reader().await.unwrap().searcher().await.unwrap();
    let query = DenseVectorQuery::new(embedding, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .with_combiner(MultiValueCombiner::Sum);
    let results = searcher.search(&query, 1).await.unwrap();
    let top = searcher
        .doc(results[0].segment_id, results[0].doc_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        top.get_first(title).unwrap().as_text().unwrap(),
        "best document sum"
    );
    assert!((results[0].score - 1.6).abs() < 1e-5);
}

/// `combine_ordinal_results` groups multi-valued raw hits without a hash map
/// (stable sort + run grouping). Pins what the executors depend on: every
/// document's ordinals keep their encounter order (the combiner's float
/// accumulation and the reported positions are order-sensitive), the final
/// order is score desc / doc id asc, truncation applies after combining, and
/// the single-valued fast path stores its ordinal inline.
#[test]
fn combine_ordinal_results_groups_by_doc_preserving_ordinal_encounter_order() {
    use crate::query::MultiValueCombiner;
    use crate::segment::combine_ordinal_results;

    // Raw hits arrive in score order (as an executor emits them), so the
    // ordinals of one document are interleaved and out of ordinal order.
    let raw: Vec<(u32, u16, f32)> = vec![
        (7, 3, 0.9),
        (2, 0, 0.8),
        (7, 0, 0.7),
        (9, 1, 0.6),
        (2, 5, 0.55),
        (7, 1, 0.5),
        (4, 0, 0.4),
    ];

    let results = combine_ordinal_results(raw.iter().copied(), MultiValueCombiner::Sum, 10);
    let by_doc: std::collections::HashMap<u32, &crate::segment::VectorSearchResult> =
        results.iter().map(|r| (r.doc_id, r)).collect();

    // Encounter order per document, not ordinal order.
    assert_eq!(
        by_doc[&7].ordinals.as_slice(),
        &[(3, 0.9), (0, 0.7), (1, 0.5)]
    );
    assert_eq!(by_doc[&2].ordinals.as_slice(), &[(0, 0.8), (5, 0.55)]);
    assert_eq!(by_doc[&9].ordinals.as_slice(), &[(1, 0.6)]);
    assert!(
        !by_doc[&9].ordinals.spilled(),
        "single ordinal stays inline"
    );

    // Combined with the same left-to-right accumulation as the combiner.
    let expected_7 = MultiValueCombiner::Sum.combine(&[(3, 0.9), (0, 0.7), (1, 0.5)]);
    assert_eq!(by_doc[&7].score.to_bits(), expected_7.to_bits());

    // Score desc, doc asc; sums: 7 → 2.1, 2 → 1.35, 9 → 0.6, 4 → 0.4.
    let order: Vec<u32> = results.iter().map(|r| r.doc_id).collect();
    assert_eq!(order, vec![7, 2, 9, 4]);

    // Truncation happens after combining every document.
    let top2 = combine_ordinal_results(raw.iter().copied(), MultiValueCombiner::Sum, 2);
    assert_eq!(
        top2.iter().map(|r| r.doc_id).collect::<Vec<_>>(),
        vec![7, 2]
    );

    // Ties break on doc id ascending.
    let tied = combine_ordinal_results(
        [(5u32, 0u16, 1.0f32), (3, 1, 0.5), (3, 0, 0.5), (8, 0, 1.0)],
        MultiValueCombiner::Sum,
        10,
    );
    assert_eq!(
        tied.iter().map(|r| r.doc_id).collect::<Vec<_>>(),
        vec![3, 5, 8]
    );

    // Single-valued fast path: inline ordinal, same ordering rules.
    let single = combine_ordinal_results(
        [(4u32, 0u16, 0.2f32), (1, 0, 0.9), (6, 0, 0.9)],
        MultiValueCombiner::Max,
        10,
    );
    assert_eq!(
        single.iter().map(|r| r.doc_id).collect::<Vec<_>>(),
        vec![1, 6, 4]
    );
    assert!(single.iter().all(|r| !r.ordinals.spilled()));
    assert_eq!(single[0].ordinals.as_slice(), &[(0, 0.9)]);
}

/// A float `DenseVectorQuery` can never be served by a Hamming (binary IVF /
/// binary flat) field. The segment used to return an empty result set from
/// the `VectorIndex::BinaryIvf` arm; the rule is fail loud, so both the
/// schema gate and the segment arm now return an actionable error.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_dense_query_on_binary_field_errors_instead_of_empty() {
    use crate::query::DenseVectorQuery;

    let byte_len = 8;
    let mut sb = SchemaBuilder::default();
    let bvec = sb.add_binary_dense_vector_field("bvec", byte_len * 8, true, true);
    let schema = sb.build();

    let dir = RamDirectory::new();
    let config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), schema, config.clone())
        .await
        .unwrap();
    for i in 0u8..8 {
        let mut doc = Document::new();
        doc.add_binary_dense_vector(bvec, vec![i; byte_len]);
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();

    let index = Index::open(dir, config).await.unwrap();
    let reader = index.reader().await.unwrap();
    let searcher = reader.searcher().await.unwrap();

    let query = DenseVectorQuery::new(bvec, vec![1.0f32; byte_len * 8]);
    let error = searcher
        .search(&query, 5)
        .await
        .expect_err("a float dense query against a binary field must error, not return nothing");
    let message = error.to_string();
    assert!(
        message.contains("dense_vector") || message.contains("BinaryDenseVectorQuery"),
        "error must name the capability mismatch, got: {message}"
    );
}

#[tokio::test]
async fn binary_ann_stores_exact_codes_once_after_training() {
    use crate::directories::Directory;
    use crate::dsl::BinaryDenseVectorConfig;
    let mut schema = SchemaBuilder::default();
    let field = schema.add_binary_dense_vector_field_with_config(
        "bits",
        true,
        true,
        BinaryDenseVectorConfig::new(256).with_ivf(Some(4), 4),
    );
    let dir = RamDirectory::new();
    let config = IndexConfig {
        merge_policy: Box::new(crate::merge::NoMergePolicy),
        ..Default::default()
    };
    let mut writer = IndexWriter::create(dir.clone(), schema.build(), config.clone())
        .await
        .unwrap();
    for i in 0..128u8 {
        let mut doc = Document::new();
        doc.add_binary_dense_vector(field, vec![i; 32]);
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();
    writer.build_vector_index().await.unwrap();
    let index = Index::open(dir.clone(), config).await.unwrap();
    for segment in index.segment_readers().await.unwrap() {
        let files = crate::segment::SegmentFiles::new(segment.meta().id);
        let handle = dir.open_lazy(&files.vectors).await.unwrap();
        let bytes = handle.read_bytes_range(0..handle.len()).await.unwrap();
        let end = bytes.len() - 16;
        let offset = u64::from_le_bytes(bytes[end..end + 8].try_into().unwrap()) as usize;
        let count = u32::from_le_bytes(bytes[end + 8..end + 12].try_into().unwrap());
        let entries = crate::segment::format::read_dense_toc(&bytes[offset..end], count).unwrap();
        assert!(
            entries.iter().any(|entry| entry.index_type == 11),
            "binary ANN must include an exact-code lookup"
        );
        assert!(
            !entries.iter().any(|entry| entry.index_type == 4),
            "binary ANN must not duplicate exact codes in flat storage"
        );
    }
}

async fn binary_single_copy_lifecycle() {
    use crate::dsl::BinaryDenseVectorConfig;
    use crate::dsl::VectorIndexAlter;
    use crate::query::{BinaryDenseVectorQuery, MultiValueCombiner};

    let mut schema = SchemaBuilder::default();
    let id = schema.add_text_field("id", true, true);
    schema.set_primary_key(id);
    let config = BinaryDenseVectorConfig::new(256).with_ivf(Some(4), 4);
    // No stored-field copy: hydration must use the exact-vector owner.
    let field =
        schema.add_binary_dense_vector_field_with_config("bits", true, false, config.clone());
    schema.set_multi(field, true);
    let index = Index::create(
        RamDirectory::new(),
        schema.build(),
        IndexConfig {
            merge_policy: Box::new(crate::merge::NoMergePolicy),
            num_indexing_threads: 1,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    let mut writer = index.writer();
    writer.init_primary_key_dedup().await.unwrap();
    for doc_id in 0..128u8 {
        let mut doc = Document::new();
        doc.add_text(id, doc_id.to_string());
        if !doc_id.is_multiple_of(7) {
            doc.add_binary_dense_vector(field, vec![doc_id; 32]);
            doc.add_binary_dense_vector(field, vec![!doc_id; 32]);
        }
        writer.add_document(doc).unwrap();
    }
    writer.commit().await.unwrap();
    let retained = index.segment_readers().await.unwrap();
    let original = retained[0].flat_vectors()[&field.0]
        .read_vectors_batch(0, 218)
        .await
        .unwrap();
    let mut retained_ann = None;
    for stage in 0..5 {
        match stage {
            0 => {
                writer.build_vector_index().await.unwrap();
            }
            1 => {
                writer.retrain_vector_index().await.unwrap();
            }
            2 => {
                // Existing ALTER semantics defer to flat storage when the
                // requested ANN geometry needs more training rows.
                let flat = BinaryDenseVectorConfig::new(256).with_target_vectors(1_000_000_000);
                writer
                    .alter_vector_index(field, VectorIndexAlter::Binary(flat))
                    .await
                    .unwrap();
            }
            3 => {
                writer
                    .alter_vector_index(field, VectorIndexAlter::Binary(config.clone()))
                    .await
                    .unwrap();
            }
            4 => {
                for doc_id in (0..128u32).step_by(3) {
                    writer.delete_primary_key(&doc_id.to_string()).unwrap();
                }
                writer.commit().await.unwrap();
                writer.compact(16 * 1024 * 1024).await.unwrap();
            }
            _ => unreachable!(),
        }
        index.reader().await.unwrap().reload().await.unwrap();
        let segments = index.segment_readers().await.unwrap();
        if stage == 0 {
            retained_ann = Some(segments[0].clone());
        }
        for segment in &segments {
            let exact = &segment.flat_vectors()[&field.0];
            assert_eq!(exact.is_ann_backed(), stage != 2, "stage {stage}");
            for row in 0..exact.num_vectors {
                let (doc_id, ordinal) = exact.get_doc_id(row);
                let doc = segment.doc(doc_id).await.unwrap().unwrap();
                let value: u8 = doc
                    .get_first(id)
                    .unwrap()
                    .as_text()
                    .unwrap()
                    .parse()
                    .unwrap();
                let expected = if ordinal == 0 { value } else { !value };
                assert_eq!(
                    exact.read_vectors_batch(row, 1).await.unwrap().as_slice(),
                    vec![expected; 32]
                );
            }
        }
        let reader = index.reader().await.unwrap();
        let searcher = reader.searcher().await.unwrap();
        for combiner in [
            MultiValueCombiner::Max,
            MultiValueCombiner::Sum,
            MultiValueCombiner::Avg,
            MultiValueCombiner::LogSumExp { temperature: 1.5 },
            MultiValueCombiner::WeightedTopK { k: 2, decay: 0.7 },
        ] {
            let hits = searcher
                .search(
                    &BinaryDenseVectorQuery::new(field, vec![0; 32]).with_combiner(combiner),
                    128,
                )
                .await
                .unwrap();
            let expected_count = (0..128u8)
                .filter(|doc| !doc.is_multiple_of(7) && (stage != 4 || !doc.is_multiple_of(3)))
                .count();
            assert_eq!(hits.len(), expected_count, "stage {stage}, {combiner:?}");
            for hit in hits {
                let doc = searcher
                    .doc(hit.segment_id, hit.doc_id)
                    .await
                    .unwrap()
                    .unwrap();
                let value: u8 = doc
                    .get_first(id)
                    .unwrap()
                    .as_text()
                    .unwrap()
                    .parse()
                    .unwrap();
                let score = 1.0 - value.count_ones() as f32 / 8.0;
                let expected = combiner.combine(&[(0, score), (1, 1.0 - score)]);
                assert!(
                    (hit.score - expected).abs() < 1e-6,
                    "stage {stage}: {} != {expected}",
                    hit.score
                );
            }
        }
        assert_eq!(
            retained_ann.as_ref().unwrap().flat_vectors()[&field.0]
                .read_vectors_batch(0, 218)
                .await
                .unwrap()
                .as_slice(),
            original.as_slice()
        );
        assert_eq!(
            retained[0].flat_vectors()[&field.0]
                .read_vectors_batch(0, 218)
                .await
                .unwrap()
                .as_slice(),
            original.as_slice()
        );
    }
}

#[tokio::test]
async fn binary_single_copy_preserves_alter_retrain_compaction_and_all_combiners_async() {
    binary_single_copy_lifecycle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn binary_single_copy_preserves_alter_retrain_compaction_and_all_combiners_sync() {
    binary_single_copy_lifecycle().await;
}

/// A field with `prefix_bits` stores prefix columns through indexing,
/// training, merge and ALTER, and its two-stage scan returns exact Hamming
/// scores: identical to the full scan when `prefix_rerank` covers every
/// probed posting, and exact (never prefix-estimated) when it does not.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_binary_prefix_scan_end_to_end() {
    use crate::dsl::{BinaryDenseVectorConfig, VectorIndexAlter};
    use crate::query::{BinaryDenseVectorQuery, Query};
    use rand::{RngExt, SeedableRng};

    let dim_bits = 128;
    let byte_len = dim_bits / 8;
    let mut rng = rand::rngs::StdRng::seed_from_u64(17);
    let codes: Vec<Vec<u8>> = (0..400)
        .map(|_| (0..byte_len).map(|_| rng.random()).collect())
        .collect();
    let queries: Vec<Vec<u8>> = (0..12)
        .map(|_| (0..byte_len).map(|_| rng.random()).collect())
        .collect();
    fn exact(query: &[u8], code: &[u8]) -> f32 {
        let distance: u32 = query
            .iter()
            .zip(code)
            .map(|(a, b)| (a ^ b).count_ones())
            .sum();
        1.0 - distance as f32 / (query.len() * 8) as f32
    }

    async fn build(
        codes: &[Vec<u8>],
        config: BinaryDenseVectorConfig,
    ) -> (
        RamDirectory,
        IndexConfig,
        crate::dsl::Field,
        IndexWriter<RamDirectory>,
    ) {
        let mut sb = SchemaBuilder::default();
        let field = sb.add_binary_dense_vector_field_with_config("bvec", true, true, config);
        let dir = RamDirectory::new();
        let index_config = IndexConfig::default();
        let mut writer = IndexWriter::create(dir.clone(), sb.build(), index_config.clone())
            .await
            .unwrap();
        for (batch, chunk) in codes.chunks(200).enumerate() {
            for code in chunk {
                let mut doc = Document::new();
                doc.add_binary_dense_vector(field, code.clone());
                writer.add_document(doc).unwrap();
            }
            writer.commit().await.unwrap();
            if batch == 0 {
                writer.build_vector_index().await.unwrap();
            }
        }
        (dir, index_config, field, writer)
    }
    async fn search(
        dir: &RamDirectory,
        config: &IndexConfig,
        field: crate::dsl::Field,
        query: &[u8],
    ) -> Vec<(u32, f32)> {
        let index = Index::open(dir.clone(), config.clone()).await.unwrap();
        let reader = index.reader().await.unwrap();
        let searcher = reader.searcher().await.unwrap();
        let hits = searcher
            .search(&BinaryDenseVectorQuery::new(field, query.to_vec()), 10)
            .await
            .unwrap();
        let mut out = Vec::new();
        for hit in hits {
            let doc = searcher
                .doc(hit.segment_id, hit.doc_id)
                .await
                .unwrap()
                .unwrap();
            let code = doc
                .get_first(field)
                .unwrap()
                .as_binary_dense_vector()
                .unwrap()
                .to_vec();
            out.push((hit.doc_id, hit.score));
            assert!(
                (hit.score - exact(query, &code)).abs() < 1e-6,
                "prefix scans must return exact full-code scores"
            );
        }
        out
    }
    async fn prefix_bytes(
        dir: &RamDirectory,
        config: &IndexConfig,
        field: crate::dsl::Field,
    ) -> Vec<usize> {
        let index = Index::open(dir.clone(), config.clone()).await.unwrap();
        index
            .segment_readers()
            .await
            .unwrap()
            .iter()
            .map(|segment| match segment.vector_indexes().get(&field.0) {
                Some(crate::segment::VectorIndex::BinaryIvf(lazy)) => {
                    lazy.get().header().prefix_bytes
                }
                _ => panic!("binary IVF payload expected"),
            })
            .collect()
    }

    let base = BinaryDenseVectorConfig::new(dim_bits).with_ivf(Some(8), 8);
    let (plain_dir, plain_cfg, plain_field, _plain_writer) = build(&codes, base.clone()).await;
    let covering = base.clone().with_prefix(32, Some(codes.len()));
    let (dir, cfg, field, mut writer) = build(&codes, covering).await;
    assert_eq!(prefix_bytes(&dir, &cfg, field).await, vec![4, 4]);
    for query in &queries {
        assert_eq!(
            search(&plain_dir, &plain_cfg, plain_field, query).await,
            search(&dir, &cfg, field, query).await,
            "a rerank depth covering every posting is the full scan"
        );
    }

    // Narrow rescoring still returns exact scores; merge keeps the layout.
    writer
        .alter_vector_index(
            field,
            VectorIndexAlter::Binary(base.clone().with_prefix(32, Some(5))),
        )
        .await
        .unwrap();
    writer.force_merge().await.unwrap();
    assert_eq!(prefix_bytes(&dir, &cfg, field).await, vec![4]);
    for query in &queries {
        let hits = search(&dir, &cfg, field, query).await;
        assert!(!hits.is_empty() && hits.len() <= 10);
        let index = Index::open(dir.clone(), cfg.clone()).await.unwrap();
        let readers = index.segment_readers().await.unwrap();
        let mut controlled = BinaryDenseVectorQuery::new(field, query.clone())
            .with_retrieval_options(crate::query::BinaryRetrievalOptions {
                nprobe: 1,
                prefix_rerank: 1,
                max_ordinals_per_doc: 1,
            });
        // Reuse the same query's routing cache across changed effort controls.
        controlled.scorer(&readers[0], 10).await.unwrap();
        controlled.retrieval.nprobe = 8;
        controlled.retrieval.prefix_rerank = codes.len();
        let expected = search(&plain_dir, &plain_cfg, plain_field, query).await;
        let mut expected_scores: Vec<_> = expected.iter().map(|entry| entry.1).collect();
        expected_scores.sort_by(|a, b| b.total_cmp(a));
        let check = |mut scorer: Box<dyn crate::query::Scorer + '_>| {
            let mut scores = Vec::new();
            while scorer.doc() != crate::TERMINATED {
                scores.push(scorer.score());
                scorer.advance();
            }
            scores.sort_by(|a, b| b.total_cmp(a));
            assert_eq!(
                scores, expected_scores,
                "explicit covering probes/prefix must match exact search"
            );
        };
        check(controlled.scorer(&readers[0], 10).await.unwrap());
        #[cfg(feature = "sync")]
        check(controlled.scorer_sync(&readers[0], 10).unwrap());
    }

    // Dropping the prefix rebuilds payloads without it.
    writer
        .alter_vector_index(field, VectorIndexAlter::Binary(base.clone()))
        .await
        .unwrap();
    assert_eq!(prefix_bytes(&dir, &cfg, field).await, vec![0]);
    for query in &queries {
        assert_eq!(
            search(&plain_dir, &plain_cfg, plain_field, query)
                .await
                .len(),
            search(&dir, &cfg, field, query).await.len()
        );
    }
}

/// `soar: full` on binary IVF stores up to one secondary posting per vector
/// through indexing, merge and ALTER, and every query returns each document
/// once with its exact Hamming score: probing every leaf reproduces the exact
/// brute-force top-k scores, with or without the prefix stage.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_binary_ivf_soar_end_to_end() {
    use crate::dsl::{BinaryDenseVectorConfig, VectorIndexAlter};
    use crate::query::BinaryDenseVectorQuery;
    use rand::{RngExt, SeedableRng};

    let dim_bits = 128;
    let byte_len = dim_bits / 8;
    let clusters = 8;
    let mut rng = rand::rngs::StdRng::seed_from_u64(29);
    let codes: Vec<Vec<u8>> = (0..400)
        .map(|_| (0..byte_len).map(|_| rng.random()).collect())
        .collect();
    let queries: Vec<Vec<u8>> = (0..10)
        .map(|_| (0..byte_len).map(|_| rng.random()).collect())
        .collect();
    let exact_top = |query: &[u8]| -> Vec<f32> {
        let mut scores: Vec<f32> = codes
            .iter()
            .map(|code| {
                let distance: u32 = query
                    .iter()
                    .zip(code)
                    .map(|(a, b)| (a ^ b).count_ones())
                    .sum();
                1.0 - distance as f32 / dim_bits as f32
            })
            .collect();
        scores.sort_by(|a, b| b.total_cmp(a));
        scores.truncate(10);
        scores
    };

    let mut sb = SchemaBuilder::default();
    let base = BinaryDenseVectorConfig::new(dim_bits).with_ivf(Some(clusters), clusters);
    // A rescoring depth covering every posting makes the prefix stage exact;
    // a narrow depth is checked below for deduplication and exact scores.
    let mut soar_config = base.clone().with_prefix(64, Some(codes.len() * 2));
    soar_config.soar = Some(crate::structures::SoarConfig::full());
    let field =
        sb.add_binary_dense_vector_field_with_config("bvec", true, true, soar_config.clone());
    let dir = RamDirectory::new();
    let config = IndexConfig::default();
    let mut writer = IndexWriter::create(dir.clone(), sb.build(), config.clone())
        .await
        .unwrap();
    for (batch, chunk) in codes.chunks(200).enumerate() {
        for code in chunk {
            let mut doc = Document::new();
            doc.add_binary_dense_vector(field, code.clone());
            writer.add_document(doc).unwrap();
        }
        writer.commit().await.unwrap();
        if batch == 0 {
            writer.build_vector_index().await.unwrap();
        }
    }

    let check = |expect_spill: bool| {
        let dir = dir.clone();
        let config = config.clone();
        let queries = queries.clone();
        async move {
            let index = Index::open(dir, config).await.unwrap();
            let mut postings = 0usize;
            let mut logical = 0usize;
            for segment in index.segment_readers().await.unwrap() {
                let Some(crate::segment::VectorIndex::BinaryIvf(lazy)) =
                    segment.vector_indexes().get(&field.0)
                else {
                    panic!("binary IVF payload expected");
                };
                assert_eq!(lazy.get().header().spilled, expect_spill);
                // With a prefix layout, SOAR copies are prefix-only runs kept
                // beside each leaf's full run: not fragmentation.
                let health = lazy.get().health();
                assert_eq!(health.fragmentation(), 1.0);
                assert_eq!(health.run_groups > health.clusters_nonempty, expect_spill);
                postings += lazy.get().header().vector_count;
                logical += segment.flat_vectors().get(&field.0).unwrap().num_vectors;
            }
            if expect_spill {
                assert!(
                    postings > logical && postings <= 2 * logical,
                    "{postings} vs {logical}"
                );
            } else {
                assert_eq!(postings, logical);
            }
            let reader = index.reader().await.unwrap();
            let searcher = reader.searcher().await.unwrap();
            let mut results = Vec::new();
            for query in &queries {
                let hits = searcher
                    .search(&BinaryDenseVectorQuery::new(field, query.clone()), 10)
                    .await
                    .unwrap();
                let mut keys: Vec<_> = hits
                    .iter()
                    .map(|hit| (hit.segment_id, hit.doc_id))
                    .collect();
                keys.sort_unstable();
                keys.dedup();
                assert_eq!(
                    keys.len(),
                    hits.len(),
                    "spilled copies must be deduplicated"
                );
                results.push(hits.iter().map(|hit| hit.score).collect::<Vec<_>>());
            }
            results
        }
    };
    let expected: Vec<Vec<f32>> = queries.iter().map(|query| exact_top(query)).collect();
    assert_eq!(check(true).await, expected, "two spilled segments");
    writer.force_merge().await.unwrap();
    assert_eq!(check(true).await, expected, "merged spilled segment");

    // A narrow prefix stage is approximate but still unique and exact-scored.
    let mut narrow = soar_config.clone();
    narrow.prefix_rerank = Some(20);
    writer
        .alter_vector_index(field, VectorIndexAlter::Binary(narrow))
        .await
        .unwrap();
    for (scores, exact) in check(true).await.iter().zip(&expected) {
        assert_eq!(scores.len(), 10);
        assert!(scores[0] <= exact[0]);
    }

    writer
        .alter_vector_index(
            field,
            VectorIndexAlter::Binary(base.with_prefix(64, Some(codes.len() * 2))),
        )
        .await
        .unwrap();
    assert_eq!(check(false).await, expected, "SOAR removed by ALTER");
}
