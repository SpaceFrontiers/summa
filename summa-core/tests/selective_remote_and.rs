#![cfg(feature = "sync")]

use async_trait::async_trait;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use summa_core::directories::{Directory, FileHandle, OwnedBytes};
use summa_core::index::{Index, IndexConfig, IndexMetadata, IndexWriter, Searcher};
use summa_core::query::{BooleanQuery, SearchResult, TermQuery};
use summa_core::{Document, Field, RamDirectory, SchemaBuilder};

#[derive(Default)]
struct Reads {
    postings: Vec<Range<u64>>,
    positions: Vec<Range<u64>>,
    fail_footer: bool,
}

#[derive(Clone)]
struct LazyPostings {
    ram: RamDirectory,
    reads: Arc<Mutex<Reads>>,
}

#[async_trait]
impl Directory for LazyPostings {
    async fn exists(&self, path: &Path) -> io::Result<bool> {
        self.ram.exists(path).await
    }

    async fn file_size(&self, path: &Path) -> io::Result<u64> {
        self.ram.file_size(path).await
    }

    async fn open_read(&self, path: &Path) -> io::Result<FileHandle> {
        self.ram.open_read(path).await
    }

    async fn read_range(&self, path: &Path, range: Range<u64>) -> io::Result<OwnedBytes> {
        self.ram.read_range(path, range).await
    }

    async fn list_files(&self, path: &Path) -> io::Result<Vec<PathBuf>> {
        self.ram.list_files(path).await
    }

    async fn open_lazy(&self, path: &Path) -> io::Result<FileHandle> {
        let file = self.ram.open_lazy(path).await?;
        let positions = path.extension().is_some_and(|ext| ext == "pos");
        if !positions && path.extension().is_none_or(|ext| ext != "post") {
            return Ok(file);
        }
        let reads = self.reads.clone();
        Ok(FileHandle::lazy(
            file.len(),
            Arc::new(move |range| {
                let file = file.clone();
                let reads = reads.clone();
                Box::pin(async move {
                    {
                        let mut reads = reads.lock().unwrap();
                        if positions {
                            reads.positions.push(range.clone());
                        } else {
                            reads.postings.push(range.clone());
                        }
                        if reads.fail_footer && range.end - range.start == 44 {
                            return Err(io::Error::other("injected posting read failure"));
                        }
                    }
                    file.read_bytes_range(range).await
                })
            }),
        ))
    }
}

fn and(field: Field, terms: &[&str]) -> BooleanQuery {
    terms.iter().fold(BooleanQuery::new(), |query, term| {
        query.must(TermQuery::text(field, *term))
    })
}

fn exact_hits(result: &(Vec<SearchResult>, u32)) -> (Vec<(u128, u32, u32)>, u32) {
    (
        result
            .0
            .iter()
            .map(|hit| (hit.segment_id, hit.doc_id, hit.score.to_bits()))
            .collect(),
        result.1,
    )
}

#[tokio::test(flavor = "current_thread")]
async fn ranked_and_reads_selected_posting_ranges_and_preserves_stock_results() {
    let ram = RamDirectory::new();
    let mut schema = SchemaBuilder::default();
    let text = schema.add_text_field("text", true, false);
    let key = schema.add_text_field_with_tokenizer("key", true, true, "raw");
    schema.set_primary_key(key);
    let config = IndexConfig {
        num_threads: 1,
        num_indexing_threads: 1,
        quantized_norms: true,
        merge_policy: Box::new(summa_core::NoMergePolicy),
        ..Default::default()
    };
    let mut writer = IndexWriter::create(ram.clone(), schema.build(), config.clone())
        .await
        .unwrap();
    writer.init_primary_key_dedup().await.unwrap();
    for segment_len in [30_103, 713] {
        for row in 0..segment_len {
            // Includes a missing common term inside a selected block, several
            // candidates in one group, and a candidate in the last block.
            let is_rare = [1, 2, 3, 1022, 1024, 1025, 8088, segment_len - 1].contains(&row);
            let common = if row == 1024 {
                "filler"
            } else if row % 7 == 0 {
                "common common"
            } else {
                "common"
            };
            let rare = if is_rare { " rare" } else { "" };
            let extra = if row % 2 == 0 { " other" } else { "" };
            let mut doc = Document::new();
            doc.add_text(text, format!("{common}{rare}{extra}"));
            doc.add_text(key, format!("{segment_len}-{row}"));
            loop {
                match writer.add_document(doc.clone()) {
                    Ok(()) => break,
                    Err(summa_core::Error::QueueFull) => {
                        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                    }
                    Err(error) => panic!("{error}"),
                }
            }
        }
        writer.commit().await.unwrap();
    }
    writer.delete_primary_key("30103-3").unwrap();
    writer.commit().await.unwrap();
    writer.shutdown().await.unwrap();
    drop(writer);
    let local = Index::open(ram.clone(), config.clone()).await.unwrap();
    let local = local.reader().await.unwrap().searcher().await.unwrap();
    assert_eq!(local.num_segments(), 2);
    let reads = Arc::new(Mutex::new(Reads::default()));
    let metadata = IndexMetadata::load(&ram).await.unwrap();
    let remote = Searcher::open(
        Arc::new(LazyPostings {
            ram,
            reads: reads.clone(),
        }),
        Arc::new(metadata.schema.clone()),
        &metadata.segment_ids(),
        32,
    )
    .await
    .unwrap();
    assert_eq!(remote.num_segments(), 2);

    for terms in [&["common", "rare"][..], &["rare", "common"]] {
        let query = and(text, terms);
        let expected = local
            .search_with_offset_and_count_sync(&query, 5, 1)
            .unwrap();
        assert_eq!(expected.0.len(), 5);
        reads.lock().unwrap().postings.clear();
        let actual = remote
            .search_with_offset_and_count(&query, 5, 1)
            .await
            .unwrap();
        assert_eq!(exact_hits(&actual), exact_hits(&expected));
        let selective = std::mem::take(&mut reads.lock().unwrap().postings);
        // An absent optional clause keeps the ranked window executor but
        // sends the required terms through the full posting reader.
        let full_query = query.should(TermQuery::text(text, "absentxyz"));
        let all = remote
            .search_with_offset_and_count(&full_query, 5, 1)
            .await
            .unwrap();
        assert_eq!(exact_hits(&all), exact_hits(&expected));
        let full = std::mem::take(&mut reads.lock().unwrap().postings);
        let bytes = |ranges: &[Range<u64>]| ranges.iter().map(|r| r.end - r.start).sum::<u64>();
        eprintln!(
            "posting reads: {} bytes in {} ranges vs {} bytes in {} full reads",
            bytes(&selective),
            selective.len(),
            bytes(&full),
            full.len()
        );
        assert!(
            bytes(&selective) * 4 < bytes(&full),
            "{selective:?} vs {full:?}"
        );
        assert!(selective.len() <= 14, "{selective:?}");
    }

    let three = and(text, &["common", "other", "rare"]);
    let expected = local
        .search_with_offset_and_count_sync(&three, 5, 0)
        .unwrap();
    let actual = remote
        .search_with_offset_and_count(&three, 5, 0)
        .await
        .unwrap();
    assert_eq!(exact_hits(&actual), exact_hits(&expected));

    let missing = and(text, &["common", "absentxyz"]);
    reads.lock().unwrap().postings.clear();
    assert!(remote.search(&missing, 5).await.unwrap().is_empty());
    assert!(reads.lock().unwrap().postings.is_empty());

    let dense = and(text, &["common", "other"]);
    let expected = local
        .search_with_offset_and_count_sync(&dense, 5, 0)
        .unwrap();
    let actual = remote
        .search_with_offset_and_count(&dense, 5, 0)
        .await
        .unwrap();
    assert_eq!(exact_hits(&actual), exact_hits(&expected));
    assert_eq!(reads.lock().unwrap().postings.len(), 4);

    reads.lock().unwrap().fail_footer = true;
    let query = and(text, &["common", "rare"]);
    let error = remote.search(&query, 5).await.unwrap_err();
    assert!(error.to_string().contains("injected posting read failure"));
}

#[tokio::test(flavor = "current_thread")]
async fn ranked_union_and_phrase_keep_full_scores_with_sparse_io() {
    use summa_core::dsl::PositionMode;
    use summa_core::query::PhraseQuery;
    use summa_core::segment::{SegmentBuilder, SegmentId};
    let ram = RamDirectory::new();
    let mut schema = SchemaBuilder::default();
    let text = schema.add_text_field("text", true, false);
    schema.set_positions(text, PositionMode::TokenPosition);
    let schema = Arc::new(schema.build());
    let mut builder = SegmentBuilder::new(schema.clone(), Default::default()).unwrap();
    for i in 0..50_000 {
        let mut doc = Document::new();
        let mut value = "common filler common ".repeat(3 + i % 4);
        if i < 40 || i == 40_004 {
            value.push_str("rare ");
        }
        if i == 1000 {
            value.push_str("unique ");
        }
        doc.add_text(text, value);
        builder.add_document(doc).unwrap();
    }
    let id = SegmentId::new();
    builder.build(&ram, id, None).await.unwrap();
    let ids = [id.to_hex()];
    let local = Searcher::open(Arc::new(ram.clone()), schema.clone(), &ids, 32)
        .await
        .unwrap();
    let reads = Arc::new(Mutex::new(Reads::default()));
    let remote = Searcher::open(
        Arc::new(LazyPostings {
            ram,
            reads: reads.clone(),
        }),
        schema,
        &ids,
        32,
    )
    .await
    .unwrap();
    let bytes = |ranges: &[Range<u64>]| ranges.iter().map(|r| r.end - r.start).sum::<u64>();
    let common = TermQuery::text(text, "common");
    remote.search(&common, 10).await.unwrap();
    let full = bytes(&std::mem::take(&mut reads.lock().unwrap().postings));
    for tokens in [
        &["common", "rare"][..],
        &["rare", "common", "unique"],
        &["unique", "common"],
    ] {
        let query = tokens.iter().fold(BooleanQuery::new(), |q, t| {
            q.should(TermQuery::text(text, *t))
        });
        let expected = local
            .search_with_offset_and_count_sync(&query, 10, 0)
            .unwrap();
        let actual = remote.search_with_count(&query, 10).await.unwrap();
        assert_eq!(exact_hits(&actual), exact_hits(&expected));
        let postings = std::mem::take(&mut reads.lock().unwrap().postings);
        eprintln!(
            "{tokens:?} read {} bytes against {full} common posting bytes",
            bytes(&postings)
        );
        if tokens.contains(&"rare") {
            assert!(bytes(&postings) * 4 < full);
        } else {
            assert!(bytes(&postings) >= full);
        }
    }
    remote
        .search(&PhraseQuery::text(text, "common filler"), 10)
        .await
        .unwrap();
    let all = bytes(&std::mem::take(&mut reads.lock().unwrap().positions));
    for phrase in ["common rare", "rare common", "common filler common rare"] {
        let query = PhraseQuery::text(text, phrase);
        let expected = local
            .search_with_offset_and_count_sync(&query, 10, 0)
            .unwrap();
        let actual = remote.search_with_count(&query, 10).await.unwrap();
        assert_eq!(exact_hits(&actual), exact_hits(&expected));
        let positions = std::mem::take(&mut reads.lock().unwrap().positions);
        eprintln!(
            "{phrase} read {} position bytes against {all} for the dense phrase",
            bytes(&positions)
        );
        assert!(bytes(&positions) * 4 < all);
    }
}
