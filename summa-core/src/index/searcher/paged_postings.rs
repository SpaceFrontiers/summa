//! Sealed text posting lists. Ordinary blocks keep their original stream.
//! Opt-in impact postings replace the stream for high-frequency terms.
use super::Searcher;
use crate::query::Bm25Params;
use crate::segment::SegmentReader;
use crate::structures::TermInfo;
use crate::{Directory, Error, Field, Result};
use sha2::{Digest, Sha256};

const MIN_DF: u32 = 32;
const RANK_DF: u32 = 512;
const LIMIT: usize = 20;
const CHECK: usize = 16;
const RANK_SIZE: usize = CHECK + 8 * LIMIT;
const MAX_DF: u32 = 8 << 20;

fn invalid() -> Error {
    Error::Corruption("invalid posting scoring tail".into())
}

fn rank_check(
    reader: &SegmentReader,
    field: Field,
    key: &[u8],
    df: u32,
    bytes: &[u8],
) -> [u8; CHECK] {
    let params = Bm25Params::for_field(reader.schema(), field);
    let mut h = Sha256::new();
    h.update(b"summa-rank-v1");
    h.update(field.0.to_le_bytes());
    h.update(params.k1.to_le_bytes());
    h.update(params.b.to_le_bytes());
    h.update(reader.num_docs().to_le_bytes());
    h.update(reader.meta().avg_field_len(field).to_le_bytes());
    h.update(df.to_le_bytes());
    h.update(key);
    h.update(bytes);
    h.finalize()[..CHECK].try_into().unwrap()
}

#[cfg(feature = "native")]
impl<D: Directory + 'static> Searcher<D> {
    /// Seal a single immutable plain-text segment for range reads. Call on a
    /// blocking build worker with fresh cold output writers. Replace the pair
    /// together under a new segment identity. All other streams are unchanged.
    pub async fn write_paged_postings<W: std::io::Write, P: std::io::Write>(
        &self,
        field: Field,
        terms: W,
        post: P,
    ) -> Result<(W, P)> {
        self.seal_postings(field, terms, post, false).await
    }

    /// Opt in to impact ordering for frequent text terms of a sealed segment.
    /// This changes the posting codec and requires a compatible reader.
    pub async fn write_impact_postings<W: std::io::Write, P: std::io::Write>(
        &self,
        field: Field,
        terms: W,
        post: P,
    ) -> Result<(W, P)> {
        self.seal_postings(field, terms, post, true).await
    }

    async fn seal_postings<W: std::io::Write, P: std::io::Write>(
        &self,
        field: Field,
        terms: W,
        mut post: P,
        ranked: bool,
    ) -> Result<(W, P)> {
        use crate::compression::{CompressionLevel, compress};
        use crate::query::TermQuery;
        use crate::structures::{
            BlockPostingList, BloomSizing, SSTableWriter, SSTableWriterConfig, TERMINATED,
        };
        let [reader] = self.segment_readers() else {
            return Err(Error::Schema("sealing requires a single segment".into()));
        };
        let lengths = reader.doc_lengths(field).ok_or_else(invalid)?;
        if reader.num_docs() != reader.num_live_docs()
            || reader.has_text_mapping(field)
            || lengths.is_quantized()
            || reader.has_lazy_postings()
            || self.schema().get_field_entry(field).is_none_or(|e| {
                e.multi || e.chunked || !e.indexed || e.field_type != crate::FieldType::Text
            })
        {
            return Err(Error::Schema(
                "expected local sealed text with exact lengths".into(),
            ));
        }
        let count = usize::try_from(reader.term_dict_stats().num_entries).map_err(|_| invalid())?;
        let mut dict = SSTableWriter::with_config(
            terms,
            SSTableWriterConfig {
                bloom_sizing: BloomSizing::PowerOfTwo { bound: Some(count) },
                use_bloom_filter: !ranked,
                compression_level: CompressionLevel::FAST,
                ..Default::default()
            },
        );
        let mut it = reader.term_dict_iter();
        let mut offset = 0u64;
        let mut seen = 0usize;
        while let Some((key, mut info)) = it.next().await? {
            seen += 1;
            if let TermInfo::External {
                posting_offset,
                posting_len,
                doc_freq: df,
                scoring_len,
                impact,
                ..
            } = &mut info
            {
                use crate::structures::postings::impact as codec;
                if *impact {
                    return Err(Error::Schema(
                        "seal the ordinary source, not an impact snapshot".into(),
                    ));
                }
                let bytes = reader.read_postings(*posting_offset, *posting_len).await?;
                let word = key.strip_prefix(&field.0.to_le_bytes());
                if ranked && word.is_some() && (codec::MIN_DF..=codec::MAX_DF).contains(df) {
                    let list = BlockPostingList::deserialize_zero_copy(bytes.clone())?;
                    if list.doc_count() != *df || *df > reader.num_docs() {
                        return Err(invalid());
                    }
                    let params = Bm25Params::for_field(reader.schema(), field);
                    let avg = reader.avg_field_len(field);
                    let data = codec::encode(
                        &list,
                        reader.num_docs(),
                        |doc| lengths.length(doc),
                        |tf, len| params.score(tf as f32, 1., f32::from(len), avg),
                    )?;
                    post.write_all(&data)?;
                    *posting_len = data.len() as u64;
                    *impact = true;
                } else {
                    post.write_all(&bytes)?;
                }
                *posting_offset = offset;
                offset = offset.checked_add(*posting_len).ok_or_else(invalid)?;
                *scoring_len = 0;
                if let Some(word) = word
                    && *df >= MIN_DF
                {
                    if *df > reader.num_docs() {
                        return Err(invalid());
                    }
                    if *df >= RANK_DF {
                        let query = TermQuery::new(field, word);
                        let (hits, _) = self.search_internal(&query, LIMIT, 0, false).await?;
                        if hits.len() != LIMIT {
                            return Err(invalid());
                        }
                        let mut row = [0; LIMIT * 8];
                        for (hit, chunk) in hits.iter().zip(row.chunks_exact_mut(8)) {
                            chunk[..4].copy_from_slice(&hit.doc_id.to_le_bytes());
                            chunk[4..].copy_from_slice(&hit.score.to_le_bytes());
                        }
                        post.write_all(&rank_check(reader, field, word, *df, &row))?;
                        post.write_all(&row)?;
                        *scoring_len = RANK_SIZE as u32;
                    }
                    if !*impact && *df <= MAX_DF {
                        let list = BlockPostingList::deserialize_zero_copy(bytes)?;
                        if list.doc_count() != *df {
                            return Err(invalid());
                        }
                        let mut cursor = list.iterator();
                        let mut raw = Vec::with_capacity(*df as usize);
                        let mut prev = None;
                        for _ in 0..*df {
                            let id = cursor.doc();
                            if id >= reader.num_docs() || prev.is_some_and(|p| id <= p) {
                                return Err(invalid());
                            }
                            super::posting_lengths::push_length(
                                &mut raw,
                                lengths.length(id) as u16,
                            );
                            prev = Some(id);
                            cursor.advance();
                        }
                        if cursor.doc() != TERMINATED {
                            return Err(invalid());
                        }
                        let packed = if *df >= 256 {
                            Some(compress(&raw, CompressionLevel::FAST)?)
                        } else {
                            None
                        };
                        let compressed = packed.filter(|v| v.len() < raw.len());
                        post.write_all(&[u8::from(compressed.is_some())])?;
                        let data = compressed.as_ref().unwrap_or(&raw);
                        post.write_all(data)?;
                        *scoring_len += 1 + data.len() as u32;
                    }
                    offset = offset
                        .checked_add(u64::from(*scoring_len))
                        .ok_or_else(invalid)?;
                }
            }
            dict.insert(&key, &info)?;
        }
        if seen != count {
            return Err(invalid());
        }
        reader.check_posting_integrity()?;
        post.flush()?;
        let terms = if ranked {
            dict.finish_paged()?
        } else {
            dict.finish()?
        };
        Ok((terms, post))
    }
}

fn scoring_range(info: &TermInfo) -> Result<Option<std::ops::Range<u64>>> {
    let TermInfo::External {
        posting_offset,
        posting_len,
        scoring_len,
        doc_freq: df,
        ..
    } = *info
    else {
        return Ok(None);
    };
    if scoring_len == 0 {
        return Ok(None);
    }
    let start = posting_offset
        .checked_add(posting_len)
        .ok_or_else(invalid)?;
    let size = scoring_len as usize;
    let ranks = if df >= RANK_DF { RANK_SIZE } else { 0 };
    let valid = if info.is_impact() {
        df >= RANK_DF && size == RANK_SIZE
    } else if df > MAX_DF {
        size == ranks
    } else {
        df >= MIN_DF && (ranks + 2..=ranks + 1 + df as usize * 3).contains(&size)
    };
    if !valid {
        return Err(invalid());
    }
    Ok(Some(
        start..start.checked_add(scoring_len.into()).ok_or_else(invalid)?,
    ))
}

impl SegmentReader {
    /// Impact bounds are valid only under the sealing generation's scoring parameters.
    pub(crate) async fn checked_rank_tail(
        &self,
        field: Field,
        key: &[u8],
        info: &TermInfo,
    ) -> Result<Option<crate::directories::OwnedBytes>> {
        let Some(range) = scoring_range(info)? else {
            return Ok(None);
        };
        let raw = self.read_postings(range.start, RANK_SIZE as u64).await?;
        if raw.len() != RANK_SIZE
            || raw[..CHECK] != rank_check(self, field, key, info.doc_freq(), &raw[CHECK..])
        {
            return Err(invalid());
        }
        Ok(Some(raw))
    }
}

#[cfg(any(target_arch = "wasm32", feature = "native-remote"))]
impl SegmentReader {
    pub(crate) fn norm_tail(
        &self,
        field: Field,
        info: &TermInfo,
    ) -> Result<Option<std::ops::Range<u64>>> {
        let Some(mut range) = scoring_range(info)? else {
            return Ok(None);
        };
        if info.doc_freq() >= RANK_DF {
            range.start += RANK_SIZE as u64
        }
        if range.is_empty() {
            return Ok(None);
        }
        let lengths = self.doc_lengths(field).ok_or_else(invalid)?;
        Ok(lengths
            .reserve_tail(range.start, info.doc_freq() as usize)
            .then_some(range))
    }

    pub(crate) fn bind_norms(
        &self,
        field: Field,
        info: &TermInfo,
        offset: u64,
        list: &crate::structures::BlockPostingList,
        bytes: &[u8],
    ) -> Result<()> {
        let count = info.doc_freq() as usize;
        if list.doc_count() != info.doc_freq() || info.doc_freq() > self.num_docs() {
            return Err(invalid());
        }
        let decoded;
        let mut body = match bytes.split_first() {
            Some((0, data)) => data,
            Some((1, data)) => {
                decoded = crate::compression::decompress_limited(data, count * 3)?;
                decoded.as_slice()
            }
            _ => return Err(invalid()),
        };
        if !(count..=count * 3).contains(&body.len()) {
            return Err(invalid());
        }
        let mut ids = Vec::with_capacity(count);
        let mut lengths = Vec::with_capacity(count);
        let mut it = list.iterator();
        for _ in 0..count {
            let id = it.doc();
            if id >= self.num_docs() || ids.last().is_some_and(|&prev| prev >= id) {
                return Err(invalid());
            }
            ids.push(id);
            lengths.push(super::posting_lengths::take_length(&mut body).map_err(|_| invalid())?);
            it.advance();
        }
        self.check_posting_integrity()?;
        if !body.is_empty() || it.doc() != crate::structures::TERMINATED {
            return Err(invalid());
        }
        self.doc_lengths(field)
            .ok_or_else(invalid)?
            .install_tail(offset, ids, lengths);
        Ok(())
    }
}

impl<D: Directory + 'static> Searcher<D> {
    /// A first page read from a single sealed segment without opening whole
    /// posting lists: the stored best documents of one term, or a ranking by
    /// impact. `None` when neither applies and the ordinary search must run.
    pub(super) async fn sealed_page(
        &self,
        query: &dyn crate::query::Query,
        limit: usize,
        offset: usize,
    ) -> Result<Option<crate::query::SearchResponse>> {
        use crate::query::{DocAddress, SearchHit, SearchResponse};
        let [reader] = self.segment_readers() else {
            return Ok(None);
        };
        if !reader.has_lazy_postings()
            || reader.num_live_docs() != reader.num_docs()
            || limit == 0
            || offset.saturating_add(limit) > LIMIT
        {
            return Ok(None);
        }
        let mut hits = match self.stored_ranks(reader, query).await? {
            Some(ranks) => ranks,
            None => {
                let rank = || crate::query::impact::rank(reader, query, offset + limit);
                #[cfg(any(target_arch = "wasm32", feature = "native-remote"))]
                let hits = match &self.norms {
                    Some(norms) => norms.score(rank).await?,
                    None => rank().await?,
                };
                #[cfg(not(any(target_arch = "wasm32", feature = "native-remote")))]
                let hits = rank().await?;
                let Some(hits) = hits else {
                    return Ok(None);
                };
                hits.into_iter()
                    .map(|hit| (hit.doc_id, hit.score))
                    .collect()
            }
        };
        hits.truncate(offset + limit);
        let hits: Vec<_> = hits
            .into_iter()
            .skip(offset)
            .map(|(doc, score)| SearchHit {
                address: DocAddress::new(reader.meta().id, doc),
                score,
                matched_fields: Vec::new(),
            })
            .collect();
        Ok(Some(SearchResponse {
            total_hits: hits.len() as u32,
            hits,
        }))
    }

    /// The best [`LIMIT`] documents stored behind a frequent term's postings,
    /// when `query` is that one term.
    async fn stored_ranks(
        &self,
        reader: &SegmentReader,
        query: &dyn crate::query::Query,
    ) -> Result<Option<Vec<(u32, f32)>>> {
        let Some((field, key)) = self.parsed_page_key(query) else {
            return Ok(None);
        };
        let Some(info) = reader.text_term_info(field, key.as_bytes()).await? else {
            return Ok(None);
        };
        if info.doc_freq() < RANK_DF {
            return Ok(None);
        }
        let Some(raw) = reader
            .checked_rank_tail(field, key.as_bytes(), &info)
            .await?
        else {
            return Ok(None);
        };
        let mut hits: Vec<(u32, f32)> = Vec::with_capacity(LIMIT);
        for chunk in raw[CHECK..].chunks_exact(8) {
            let doc = u32::from_le_bytes(chunk[..4].try_into().unwrap());
            let score = f32::from_le_bytes(chunk[4..].try_into().unwrap());
            if doc >= reader.num_docs()
                || !score.is_finite()
                || hits.iter().any(|&(found, _)| found == doc)
                || hits.last().is_some_and(|&(last, lowest)| {
                    lowest < score || (lowest == score && last >= doc)
                })
            {
                return Err(invalid());
            }
            hits.push((doc, score));
        }
        Ok(Some(hits))
    }
}

#[cfg(all(test, feature = "native", feature = "native-remote"))]
mod tests {
    use super::*;
    use crate::directories::{FileHandle, OwnedBytes};
    use crate::segment::{SegmentBuilder, SegmentBuilderConfig, SegmentId};
    use crate::{Document, RamDirectory, SchemaBuilder, dsl::PositionMode};
    use std::{
        io,
        ops::Range,
        path::{Path, PathBuf},
        sync::{
            Arc,
            atomic::{AtomicU64, Ordering::Relaxed},
        },
    };

    #[derive(Default)]
    struct Reads {
        postings: AtomicU64,
        lengths: AtomicU64,
    }

    struct Remote(RamDirectory, Arc<Reads>);
    #[async_trait::async_trait]
    impl Directory for Remote {
        async fn exists(&self, p: &Path) -> io::Result<bool> {
            self.0.exists(p).await
        }
        async fn file_size(&self, p: &Path) -> io::Result<u64> {
            self.0.file_size(p).await
        }
        async fn open_read(&self, p: &Path) -> io::Result<FileHandle> {
            self.0.open_read(p).await
        }
        async fn read_range(&self, p: &Path, r: Range<u64>) -> io::Result<OwnedBytes> {
            self.0.read_range(p, r).await
        }
        async fn list_files(&self, p: &Path) -> io::Result<Vec<PathBuf>> {
            self.0.list_files(p).await
        }
        fn prefers_range_reads(&self) -> bool {
            true
        }
        async fn open_lazy(&self, p: &Path) -> io::Result<FileHandle> {
            let src = self.0.open_read(p).await?;
            let reads = self.1.clone();
            let postings = p.extension().is_some_and(|x| x == "post");
            let norms = p.extension().is_some_and(|x| x == "chunks");
            Ok(FileHandle::lazy(
                src.len(),
                Arc::new(move |range| {
                    if norms && range.end > 40 {
                        reads.lengths.fetch_add(range.end - range.start, Relaxed);
                    }
                    if postings {
                        reads.postings.fetch_add(range.end - range.start, Relaxed);
                    }
                    let result = src.read_bytes_range_sync(range);
                    Box::pin(async move { result })
                }),
            ))
        }
    }

    #[tokio::test]
    async fn sealed_rankings_and_compound_scoring_match_without_norm_page_reads() -> Result<()> {
        check_sealed(false).await?;
        check_sealed(true).await
    }
    async fn check_sealed(impact: bool) -> Result<()> {
        let mut schema = SchemaBuilder::default();
        let field = schema.add_text_field_with_tokenizer(
            "body",
            true,
            false,
            "lex(default: en, stop_words: true, segmenter: joined, stem: none, variants: false)",
        );
        schema.set_positions(field, PositionMode::Full);
        let schema = Arc::new(schema.build());
        let dir = Arc::new(RamDirectory::new());
        let mut builder = SegmentBuilder::new(schema.clone(), SegmentBuilderConfig::default())?;
        for i in 0..if impact { 52500 } else { 1500 } {
            let mut doc = Document::new();
            let mut text = format!(
                "{}{}{}",
                if i % 13 == 1 {
                    "machine machine "
                } else if i % 3 > 0 {
                    "machine "
                } else {
                    ""
                },
                if i % 5 > 0 { "learning " } else { "" },
                "extra ".repeat(if i == 11 { 300 } else { i % 9 + 1 })
            );
            if i % 197 == 5 {
                text.push_str("uncommon ");
            }
            match i {
                0 => text.push_str("absent"),
                11 => text.push_str("overflow"),
                1234 => text.push_str("needle"),
                _ => {}
            }
            doc.add_text(field, &text);
            builder.add_document(doc)?;
        }
        let id = SegmentId::new();
        builder.build(dir.as_ref(), id, None).await?;
        let ids = [id.to_hex()];
        let local = Searcher::open(dir.clone(), schema.clone(), &ids, 8).await?;
        let (terms, mut post) = if impact {
            local
                .write_impact_postings(field, Vec::new(), Vec::new())
                .await?
        } else {
            local
                .write_paged_postings(field, Vec::new(), Vec::new())
                .await?
        };
        let remote = RamDirectory::new();
        for path in dir.list_files_sync(Path::new(""))? {
            remote.write_sync(&path, &dir.read_file_sync(&path)?)?;
        }
        let path = |suffix: &str| PathBuf::from(format!("seg_{}.{suffix}", ids[0]));
        remote.write_sync(&path("terms"), &terms)?;
        remote.write_sync(&path("post"), &post)?;
        let reads = Arc::new(Reads::default());
        let db = Searcher::open(
            Arc::new(Remote(remote.clone(), reads.clone())),
            schema.clone(),
            &ids,
            8,
        )
        .await?;
        for (q, n, offset) in [
            ("machine", 20, 0),
            ("learning", 10, 5),
            ("the machine of", 20, 0),
            ("machine", 25, 0),
            ("machine learning", 20, 0),
            ("machine AND learning", 20, 0),
            ("\"machine learning\"", 20, 0),
            ("learning OR machine", 20, 3),
            ("machine OR learning", 10, 5),
            ("\"machine machine\"", 20, 0),
            ("machine AND learning AND extra", 20, 0),
        ] {
            let expected = local.query_offset(q, n, offset).await?;
            let actual = db.query_offset(q, n, offset).await?;
            assert_eq!(actual.hits.len(), n, "{q}");
            assert_eq!(
                serde_json::to_value(actual).unwrap(),
                serde_json::to_value(expected).unwrap(),
                "{q}"
            );
        }
        let info = db.segment_readers()[0]
            .text_term_info(field, b"machine")
            .await?
            .unwrap();
        assert_eq!(info.is_impact(), impact);
        assert_eq!(reads.lengths.load(Relaxed), 0);
        if impact {
            let (_, extent) = info.external_info().unwrap();
            for (q, n) in [
                ("machine AND needle", 1),
                ("overflow AND machine", 1),
                ("machine AND absent", 0),
            ] {
                reads.postings.store(0, Relaxed);
                let actual = db.query(q, 20).await?;
                let expected = local.query(q, 20).await?;
                assert_eq!(actual.hits.len(), n);
                assert_eq!(
                    serde_json::to_value(actual).unwrap(),
                    serde_json::to_value(expected).unwrap(),
                    "{q}"
                );
                let bytes = reads.postings.load(Relaxed);
                assert!(bytes < extent, "{q}: {bytes} of {extent}");
                assert_eq!(reads.lengths.swap(0, Relaxed), 2, "{q}");
            }
            let reader = &db.segment_readers()[0];
            let parser = db.query_parser();
            for q in [
                "machine AND learning",
                "machine OR learning",
                "\"machine learning\"",
            ] {
                let query = parser.parse(q).unwrap();
                assert!(
                    crate::query::impact::rank(reader, query.as_ref(), 20)
                        .await?
                        .is_some(),
                    "{q}"
                );
            }
            for q in [
                "machine of uncommon learning extra",
                "machine OR needle",
                "learning unindexedword extra",
            ] {
                let query = parser.parse(q).unwrap();
                let ranked = db
                    .norms
                    .as_ref()
                    .unwrap()
                    .score(|| crate::query::impact::rank(reader, query.as_ref(), 20))
                    .await?;
                assert!(ranked.is_some(), "{q}");
                let actual = db.query(q, 20).await?;
                let expected = local.query(q, 20).await?;
                assert_eq!(
                    serde_json::to_value(actual).unwrap(),
                    serde_json::to_value(expected).unwrap(),
                    "{q}"
                );
            }
            let found = reader
                .probe_text_blocks(field, &info, &[0, 1, 2, 3], None)
                .await?
                .unwrap();
            assert_eq!(found, vec![(1, 2), (2, 1)]);
        }
        let range = scoring_range(&info)?.unwrap();
        post[range.start as usize] ^= 1;
        if impact {
            let (base, len) = info.external_info().unwrap();
            post[base as usize + 24] ^= 1;
            assert!(
                crate::structures::postings::impact::visit(
                    &post[base as usize..(base + len) as usize],
                    info.doc_freq(),
                    52500,
                    |_| Ok(())
                )
                .is_err()
            );
            post[base as usize + 24] ^= 1;
            post[base as usize
                + crate::structures::postings::impact::directory_size(info.doc_freq())?] ^= 1;
        } else {
            post[range.start as usize + RANK_SIZE] = 9;
        }
        remote.write_sync(&path("post"), &post)?;
        let bad = Searcher::open(Arc::new(Remote(remote, reads)), schema, &ids, 8).await?;
        assert!(bad.query("machine", 20).await.is_err());
        assert!(bad.query("machine learning", 20).await.is_err());
        Ok(())
    }
}
