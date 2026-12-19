//! Exact scoring lengths in posting order for immutable single-term lookups.
//! The publisher authenticates both the snapshot and its derived rows.
use super::Searcher;
use crate::compression::{CompressionLevel, compress};
use crate::{Directory, Error, Field, Result};
use sha2::{Digest, Sha256};

const MAX_COUNT: usize = 1 << 22;
const HEADER: usize = 33;

fn invalid() -> Error {
    Error::Query("invalid posting lengths".into())
}

pub(super) fn push_length(dst: &mut Vec<u8>, length: u16) {
    if length < 255 {
        dst.push(length as u8);
    } else {
        dst.push(255);
        dst.extend_from_slice(&length.to_le_bytes());
    }
}

#[cfg(any(target_arch = "wasm32", feature = "native-remote", test))]
pub(super) fn take_length(src: &mut &[u8]) -> Result<u16> {
    let (&code, rest) = src.split_first().ok_or_else(invalid)?;
    *src = rest;
    if code != 255 {
        return Ok(code.into());
    }
    let (bytes, rest) = src.split_first_chunk::<2>().ok_or_else(invalid)?;
    let length = u16::from_le_bytes(*bytes);
    if length < 255 {
        return Err(invalid());
    }
    *src = rest;
    Ok(length)
}

impl<D: Directory> Searcher<D> {
    fn lengths_digest(&self, field: Field, term: &str, payload: &[u8]) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(b"summa-posting-lengths-v1");
        hash.update(field.0.to_le_bytes());
        hash.update((term.len() as u32).to_le_bytes());
        hash.update(term.as_bytes());
        hash.update([self.segment_readers().len() as u8]);
        for reader in self.segment_readers() {
            hash.update(reader.meta().id.to_le_bytes());
            hash.update(reader.num_docs().to_le_bytes());
        }
        hash.update(payload);
        hash.finalize().into()
    }

    async fn posting_ids(&self, field: Field, term: &str) -> Result<Vec<Vec<u32>>> {
        let mut remaining = MAX_COUNT;
        let mut segments = Vec::new();
        for reader in self.segment_readers() {
            let mut ids = Vec::new();
            if let Some(info) = reader.text_term_info(field, term.as_bytes()).await? {
                let count = info.doc_freq() as usize;
                remaining = remaining.checked_sub(count).ok_or_else(invalid)?;
                if reader.has_text_mapping(field)
                    || reader
                        .doc_lengths(field)
                        .is_none_or(|lengths| lengths.is_quantized())
                {
                    return Err(invalid());
                }
                let list = reader.read_text_postings(field, &info).await?;
                if list.doc_count() as usize != count {
                    return Err(invalid());
                }
                ids.reserve_exact(count);
                let mut cursor = list.iterator();
                for _ in 0..count {
                    let id = cursor.doc();
                    if id >= reader.num_docs() || ids.last().is_some_and(|&last| last >= id) {
                        return Err(invalid());
                    }
                    ids.push(id);
                    cursor.advance();
                }
            }
            segments.push(ids);
        }
        if remaining == MAX_COUNT {
            return Err(invalid());
        }
        Ok(segments)
    }

    /// Build a row offline for one plain term with at most 2^22 postings.
    /// The immutable segment IDs, field and normalized key bind the row.
    pub async fn precompute_posting_lengths(&self, query: &str) -> Result<Vec<u8>> {
        let (field, term) = self.page_key(query).ok_or_else(invalid)?;
        let ids = self.posting_ids(field, &term).await?;
        let gather = || {
            let mut raw = Vec::with_capacity(ids.iter().map(Vec::len).sum());
            for (reader, docs) in self.segment_readers().iter().zip(&ids) {
                if let Some(lengths) = reader.doc_lengths(field) {
                    for &id in docs {
                        push_length(&mut raw, lengths.length(id) as u16);
                    }
                }
            }
            Ok::<_, Error>(raw)
        };
        #[cfg(any(target_arch = "wasm32", feature = "native-remote"))]
        let raw = match &self.norms {
            Some(cache) => cache.score(|| async { gather() }).await?,
            None => gather()?,
        };
        #[cfg(not(any(target_arch = "wasm32", feature = "native-remote")))]
        let raw = gather()?;
        let compressed = compress(&raw, CompressionLevel::FAST)?;
        let packed = compressed.len() < raw.len();
        let body = if packed { compressed } else { raw };
        let mut row = Vec::with_capacity(HEADER + body.len());
        row.resize(32, 0);
        row.push(u8::from(packed));
        row.extend_from_slice(&body);
        let digest = self.lengths_digest(field, &term, &row[32..]);
        row[..32].copy_from_slice(&digest);
        Ok(row)
    }

    /// Run the ordinary scorer with an authenticated length row for this query only.
    #[cfg(any(target_arch = "wasm32", feature = "native-remote"))]
    pub async fn query_with_posting_lengths(
        &mut self,
        query: &str,
        limit: usize,
        offset: usize,
        row: &[u8],
    ) -> Result<crate::query::SearchResponse> {
        super::checked_search_window(limit, offset)?;
        let (field, term) = self.page_key(query).ok_or_else(invalid)?;
        if !(HEADER + 1..=HEADER + MAX_COUNT * 3).contains(&row.len())
            || row[..32] != self.lengths_digest(field, &term, &row[32..])
        {
            return Err(invalid());
        }
        let ids = self.posting_ids(field, &term).await?;
        let count: usize = ids.iter().map(Vec::len).sum();
        let decoded;
        let mut body = match row[32] {
            0 => &row[HEADER..],
            1 => {
                decoded = crate::compression::decompress_limited(&row[HEADER..], count * 3)?;
                &decoded
            }
            _ => return Err(invalid()),
        };
        if !(count..=count * 3).contains(&body.len()) {
            return Err(invalid());
        }
        let mut guards = Vec::new();
        for (reader, docs) in self.segment_readers().iter().zip(ids) {
            if docs.is_empty() {
                continue;
            }
            let values = (0..docs.len())
                .map(|_| take_length(&mut body))
                .collect::<Result<Vec<_>>>()?;
            let lengths = reader.doc_lengths(field).ok_or_else(invalid)?;
            guards.push(lengths.install_posting_lengths(docs, values)?);
        }
        if !body.is_empty() {
            return Err(invalid());
        }
        self.query_offset(query, limit, offset).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_codes_and_rejected_escapes() {
        let mut bytes = Vec::new();
        for n in 0..=u16::MAX {
            push_length(&mut bytes, n);
        }
        let mut input = bytes.as_slice();
        for n in 0..=u16::MAX {
            assert_eq!(take_length(&mut input).unwrap(), n);
        }
        assert!(input.is_empty());
        for mut bad in [&[][..], &[255], &[255, 1], &[255, 254, 0]] {
            assert!(take_length(&mut bad).is_err());
        }
    }
}
