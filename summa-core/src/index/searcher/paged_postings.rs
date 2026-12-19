//! Optional scoring tails for sealed, plain-text posting lists. Offsets in
//! TermInfo still address the original block stream, so a merge naturally
//! drops snapshot-specific scores while copying the original encoded blocks.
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
        mut post: P,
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
                ..
            } = &mut info
            {
                let bytes = reader.read_postings(*posting_offset, *posting_len).await?;
                post.write_all(&bytes)?;
                *posting_offset = offset;
                offset = offset.checked_add(*posting_len).ok_or_else(invalid)?;
                *scoring_len = 0;
                if let Some(word) = key.strip_prefix(&field.0.to_le_bytes())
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
                    if *df <= MAX_DF {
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
        Ok((dict.finish()?, post))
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
    let valid = if df > MAX_DF {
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
    pub(super) async fn ranked_prefix(
        &self,
        query: &str,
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
        let Some((field, key)) = self.page_key(query) else {
            return Ok(None);
        };
        let Some(info) = reader.text_term_info(field, key.as_bytes()).await? else {
            return Ok(None);
        };
        if info.doc_freq() < RANK_DF {
            return Ok(None);
        }
        let Some(range) = scoring_range(&info)? else {
            return Ok(None);
        };
        let raw = reader.read_postings(range.start, RANK_SIZE as u64).await?;
        if raw.len() != RANK_SIZE
            || raw[..CHECK]
                != rank_check(
                    reader,
                    field,
                    key.as_bytes(),
                    info.doc_freq(),
                    &raw[CHECK..],
                )
        {
            return Err(invalid());
        }
        let mut hits: Vec<SearchHit> = Vec::with_capacity(LIMIT);
        for chunk in raw[CHECK..].chunks_exact(8) {
            let doc = u32::from_le_bytes(chunk[..4].try_into().unwrap());
            let score = f32::from_le_bytes(chunk[4..].try_into().unwrap());
            if doc >= reader.num_docs()
                || !score.is_finite()
                || hits.iter().any(|hit| hit.address.doc_id == doc)
                || hits.last().is_some_and(|hit| {
                    hit.score < score || (hit.score == score && hit.address.doc_id >= doc)
                })
            {
                return Err(invalid());
            }
            hits.push(SearchHit {
                address: DocAddress::new(reader.meta().id, doc),
                score,
                matched_fields: Vec::new(),
            });
        }
        hits.truncate(offset + limit);
        hits.drain(..offset);
        Ok(Some(SearchResponse {
            total_hits: hits.len() as u32,
            hits,
        }))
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
        sync::Arc,
    };

    // Any scattered read after the 40-byte CHNK header fails the query.
    struct Remote(RamDirectory);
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
            let norms = p.extension().is_some_and(|x| x == "chunks");
            Ok(FileHandle::lazy(
                src.len(),
                Arc::new(move |range| {
                    assert!(
                        !norms || range.end <= 40,
                        "unexpected length column read {range:?}"
                    );
                    let result = src.read_bytes_range_sync(range);
                    Box::pin(async move { result })
                }),
            ))
        }
    }

    #[tokio::test]
    async fn sealed_rankings_and_compound_scoring_match_without_norm_page_reads() -> Result<()> {
        let mut schema = SchemaBuilder::default();
        let field = schema.add_text_field_with_tokenizer("body", true, false, "simple");
        schema.set_positions(field, PositionMode::Full);
        let schema = Arc::new(schema.build());
        let dir = Arc::new(RamDirectory::new());
        let mut builder = SegmentBuilder::new(schema.clone(), SegmentBuilderConfig::default())?;
        for i in 0..1500 {
            let mut doc = Document::new();
            let text = format!(
                "{}{}{}",
                if i % 3 > 0 { "machine " } else { "" },
                if i % 5 > 0 { "learning " } else { "" },
                "extra ".repeat(if i == 11 { 300 } else { i % 9 + 1 })
            );
            doc.add_text(field, &text);
            builder.add_document(doc)?;
        }
        let id = SegmentId::new();
        builder.build(dir.as_ref(), id, None).await?;
        let ids = [id.to_hex()];
        let local = Searcher::open(dir.clone(), schema.clone(), &ids, 8).await?;
        let (terms, mut post) = local
            .write_paged_postings(field, Vec::new(), Vec::new())
            .await?;
        let remote = RamDirectory::new();
        for path in dir.list_files_sync(Path::new(""))? {
            remote.write_sync(&path, &dir.read_file_sync(&path)?)?;
        }
        let path = |suffix: &str| PathBuf::from(format!("seg_{}.{suffix}", ids[0]));
        remote.write_sync(&path("terms"), &terms)?;
        remote.write_sync(&path("post"), &post)?;
        let db = Searcher::open(Arc::new(Remote(remote.clone())), schema.clone(), &ids, 8).await?;
        for (q, n, offset) in [
            ("machine", 20, 0),
            ("learning", 10, 5),
            ("machine", 25, 0),
            ("machine learning", 20, 0),
            ("machine AND learning", 20, 0),
            ("\"machine learning\"", 20, 0),
            ("learning OR machine", 20, 3),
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
        let range = scoring_range(&info)?.unwrap();
        post[range.start as usize] ^= 1;
        post[range.start as usize + RANK_SIZE] = 9;
        remote.write_sync(&path("post"), &post)?;
        let bad = Searcher::open(Arc::new(Remote(remote)), schema, &ids, 8).await?;
        assert!(bad.query("machine", 20).await.is_err());
        assert!(bad.query("machine learning", 20).await.is_err());
        Ok(())
    }
}
