//! Opt-in immutable top-k rows. The caller owns publication, transport and
//! authentication of the generation, including the index and scorer builds.
use super::Searcher;
use crate::query::{DocAddress, QueryDecomposition, SearchHit, SearchResponse};
use crate::{Directory, Error, Field, Result};
use sha2::{Digest, Sha256};
use std::{cmp::Reverse, collections::BinaryHeap};

const MAX_SEGMENTS: usize = 64;
const MAX_TERMS: usize = 128;
const LIMIT: usize = 20;
const HIT: usize = 10;
const ROW: usize = 33 + HIT * LIMIT;

fn invalid() -> Error {
    Error::Query("invalid precomputed first page".into())
}

impl<D: Directory> Searcher<D> {
    pub(super) fn page_key(&self, query: &str) -> Option<(Field, String)> {
        let query = query.trim();
        if query.is_empty()
            || query.len() > 256
            || !query.chars().all(char::is_alphanumeric)
            || !(1..=MAX_SEGMENTS).contains(&self.segment_readers().len())
        {
            return None;
        }
        let parsed = self.query_parser().parse(query).ok()?;
        self.parsed_page_key(parsed.as_ref())
    }

    pub(super) fn parsed_page_key(
        &self,
        parsed: &dyn crate::query::Query,
    ) -> Option<(Field, String)> {
        let parsed = match parsed.should_children() {
            Some([only]) => only.as_ref(),
            _ => parsed,
        };
        let QueryDecomposition::TextTerm(info) = parsed.decompose() else {
            return None;
        };
        let field = self.schema().get_field_entry(info.field)?;
        if field.chunked || field.multi || info.weight != 1.0 || info.global_stats.is_some() {
            return None;
        }
        let term = String::from_utf8(info.term).ok()?;
        (!term.is_empty() && term.len() <= 256 && term.chars().all(char::is_alphanumeric))
            .then_some((info.field, term))
    }

    /// Normalized key for a plain, single-term query. None means use normal search.
    pub fn first_page_term(&self, query: &str) -> Option<String> {
        self.page_key(query).map(|(_, term)| term)
    }

    /// Select up to 128 stable query keys strictly above a global document
    /// frequency percentage. Stream one dictionary entry per segment.
    pub async fn first_page_terms(&self, field: Field, percent: u8) -> Result<Vec<String>> {
        let readers = self.segment_readers();
        if !(1..=MAX_SEGMENTS).contains(&readers.len())
            || percent > 100
            || self.schema().get_field_entry(field).is_none()
            || readers.iter().any(|r| r.num_docs() != r.num_live_docs())
        {
            return Err(Error::Query(
                "expected 1–64 deletion-free segments, a field and percentage".into(),
            ));
        }
        let documents: u64 = readers.iter().map(|r| u64::from(r.num_docs())).sum();
        let mut dictionaries: Vec<_> = readers.iter().map(|r| r.term_dict_iter()).collect();
        let mut pending = BinaryHeap::new();
        for (index, dictionary) in dictionaries.iter_mut().enumerate() {
            if let Some((term, info)) = dictionary.next().await? {
                pending.push(Reverse((term, index, info.doc_freq())));
            }
        }
        let mut selected = BinaryHeap::new();
        while let Some(Reverse((term, mut segment, mut count))) = pending.pop() {
            let mut df = 0u64;
            loop {
                df += u64::from(count);
                if let Some((next, info)) = dictionaries[segment].next().await? {
                    pending.push(Reverse((next, segment, info.doc_freq())));
                }
                if pending
                    .peek()
                    .is_none_or(|Reverse((next, _, _))| *next != term)
                {
                    break;
                }
                let Reverse((_, i, n)) = pending.pop().unwrap();
                segment = i;
                count = n;
            }
            if df * 100 <= documents * u64::from(percent) {
                continue;
            }
            let Some(word) = term.strip_prefix(&field.0.to_le_bytes()) else {
                continue;
            };
            // Binary pair keys and non-idempotent stems cannot be replayed verbatim.
            let Ok(word) = std::str::from_utf8(word) else {
                continue;
            };
            if self
                .page_key(word)
                .is_none_or(|(f, key)| f != field || key != word)
            {
                continue;
            }
            if df > documents {
                return Err(Error::Query("invalid document frequency".into()));
            }
            selected.push((Reverse(df), word.to_owned()));
            if selected.len() > MAX_TERMS {
                selected.pop();
            }
        }
        Ok(selected
            .into_sorted_vec()
            .into_iter()
            .map(|(_, word)| word)
            .collect())
    }

    fn page_digest(&self, query: &str, generation: &[u8], payload: &[u8]) -> Result<[u8; 32]> {
        let (field, term) = self.page_key(query).ok_or_else(invalid)?;
        if generation.len() != 32 {
            return Err(invalid());
        }
        let mut hash = Sha256::new();
        hash.update(b"summa-first-page-v1");
        hash.update(generation);
        hash.update(field.0.to_le_bytes());
        hash.update((term.len() as u32).to_le_bytes());
        hash.update(term.as_bytes());
        for reader in self.segment_readers() {
            hash.update(reader.meta().id.to_le_bytes());
            hash.update(reader.num_docs().to_le_bytes());
        }
        hash.update(payload);
        Ok(hash.finalize().into())
    }

    /// Rank using the ordinary scorer and encode a fixed 233-byte row.
    /// Supply a 32-byte digest covering the immutable snapshot and scorer.
    pub async fn precompute_first_page(&self, query: &str, generation: &[u8]) -> Result<Vec<u8>> {
        if generation.len() != 32 || self.page_key(query).is_none() {
            return Err(invalid());
        }
        let results = self.query_offset(query, LIMIT, 0).await?;
        let mut row = vec![0; ROW];
        row[32] = results.hits.len() as u8;
        for (hit, dst) in results.hits.iter().zip(row[33..].chunks_exact_mut(HIT)) {
            if !hit.matched_fields.is_empty() || !hit.score.is_finite() {
                return Err(invalid());
            }
            let id = hit.address.segment_id_u128().ok_or_else(invalid)?;
            let slot = *self.segment_map().get(&id).ok_or_else(invalid)? as u16;
            dst[..2].copy_from_slice(&slot.to_le_bytes());
            dst[2..6].copy_from_slice(&hit.address.doc_id.to_le_bytes());
            dst[6..].copy_from_slice(&hit.score.to_le_bytes());
        }
        let digest = self.page_digest(query, generation, &row[32..])?;
        row[..32].copy_from_slice(&digest);
        Ok(row)
    }

    /// Validate the entire authenticated row before returning an offset-zero prefix.
    pub fn read_first_page(
        &self,
        query: &str,
        limit: usize,
        generation: &[u8],
        row: &[u8],
    ) -> Result<SearchResponse> {
        if !(1..=LIMIT).contains(&limit)
            || row.len() != ROW
            || row[32] as usize > LIMIT
            || row[..32] != self.page_digest(query, generation, &row[32..])?
        {
            return Err(invalid());
        }
        let count = row[32] as usize;
        let mut hits: Vec<SearchHit> = Vec::with_capacity(count);
        for (i, chunk) in row[33..].chunks_exact(HIT).enumerate() {
            if i >= count {
                if chunk != [0; HIT] {
                    return Err(invalid());
                }
                continue;
            }
            let slot = u16::from_le_bytes(chunk[..2].try_into().unwrap()) as usize;
            let segment = self.segment_readers().get(slot).ok_or_else(invalid)?;
            let doc = u32::from_le_bytes(chunk[2..6].try_into().unwrap());
            let score = f32::from_le_bytes(chunk[6..].try_into().unwrap());
            let address = DocAddress::new(segment.meta().id, doc);
            if doc >= segment.num_docs()
                || !score.is_finite()
                || hits.iter().any(|hit| hit.address == address)
                || hits.last().is_some_and(|hit| {
                    hit.score.total_cmp(&score).is_lt()
                        || (hit.score.to_bits() == score.to_bits()
                            && (hit.address.segment_id_u128(), hit.address.doc_id)
                                >= (address.segment_id_u128(), doc))
                })
            {
                return Err(invalid());
            }
            hits.push(SearchHit {
                address,
                score,
                matched_fields: Vec::new(),
            });
        }
        hits.truncate(limit);
        Ok(SearchResponse {
            total_hits: hits.len() as u32,
            hits,
        })
    }
}
