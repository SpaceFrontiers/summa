//! Lazy global statistics for cross-segment IDF computation
//!
//! Provides lazily computed and cached statistics across multiple segments for:
//! - Sparse vector dimensions (for sparse vector queries)
//! - Full-text terms (for BM25/TF-IDF scoring)
//!
//! Key design principles:
//! - **Lazy computation**: IDF values computed on first access, not upfront
//! - **Per-term caching**: Bounded text frequencies and per-dimension sparse IDFs
//! - **Bound to Searcher**: Stats tied to segment snapshot lifetime

use std::hash::BuildHasher;
use std::sync::Arc;

use parking_lot::RwLock;
use rustc_hash::FxHashMap;

use crate::dsl::Field;
use crate::segment::SegmentReader;

// One slot per 16-bit hash across all fields of this snapshot. A positive
// entry replaces any collision, and hits verify the full field and term.
// At most 4 MiB of key bytes plus 65,536 fixed-size entries and table overhead.
const MAX_CACHED_TERM_BYTES: usize = 64;

struct TextFrequency {
    field: Field,
    term: Box<[u8]>,
    df: u64,
}

#[derive(Default)]
struct TextFrequencyCache {
    slots: FxHashMap<u16, TextFrequency>,
}

impl TextFrequencyCache {
    fn slot(field: Field, term: &[u8]) -> u16 {
        rustc_hash::FxBuildHasher.hash_one((field, term)) as u16
    }

    fn get(&self, slot: u16, field: Field, term: &[u8]) -> Option<u64> {
        let entry = self.slots.get(&slot)?;
        (entry.field == field && entry.term.as_ref() == term).then_some(entry.df)
    }

    fn insert(&mut self, slot: u16, field: Field, term: &[u8], df: u64) {
        self.slots.insert(
            slot,
            TextFrequency {
                field,
                term: term.into(),
                df,
            },
        );
    }
}

/// Lazy global statistics bound to a fixed set of segments
///
/// Computes IDF lazily from snapshot statistics.
/// Lifetime is bound to the Searcher that created it, ensuring
/// statistics always match the current segment set.
pub struct LazyGlobalStats {
    /// Segment readers (Arc for shared ownership with Searcher)
    segments: Vec<Arc<SegmentReader>>,
    /// Total documents (computed once on construction)
    total_docs: u64,
    /// Cached sparse IDF values: field_id -> (dim_id -> idf)
    sparse_idf_cache: RwLock<FxHashMap<u32, FxHashMap<u32, f32>>>,
    /// Cached total_vectors per sparse field (computed once per field, not per dim)
    sparse_total_vectors_cache: RwLock<FxHashMap<u32, u64>>,
    /// Cached average field lengths: field_id -> avg_len
    avg_field_len_cache: RwLock<FxHashMap<u32, f32>>,
    /// Positive document frequencies (chunk counts for chunked fields).
    text_df_cache: RwLock<TextFrequencyCache>,
    /// Cached BM25 corpus size per text field (documents, or chunks for a
    /// chunked field), summed over the segments.
    text_corpus_cache: RwLock<FxHashMap<u32, u64>>,
}

impl LazyGlobalStats {
    /// Create new lazy stats bound to a set of segments
    pub fn new(segments: Vec<Arc<SegmentReader>>) -> Self {
        let total_docs: u64 = segments.iter().map(|s| s.num_docs() as u64).sum();
        Self {
            segments,
            total_docs,
            sparse_idf_cache: RwLock::new(FxHashMap::default()),
            sparse_total_vectors_cache: RwLock::new(FxHashMap::default()),
            avg_field_len_cache: RwLock::new(FxHashMap::default()),
            text_df_cache: RwLock::default(),
            text_corpus_cache: RwLock::new(FxHashMap::default()),
        }
    }

    /// Document frequency of a text term summed over every segment (chunk
    /// frequency for a chunked field), cached per term. Uses the synchronous
    /// term dictionary lookup; without the `sync` feature it is 0 and scorers
    /// fall back to per-segment statistics.
    pub fn text_df(&self, field: Field, term: &[u8]) -> u64 {
        if term.len() > MAX_CACHED_TERM_BYTES {
            return self.compute_text_df_bytes(field, term);
        }
        let slot = TextFrequencyCache::slot(field, term);
        if let Some(df) = self.text_df_cache.read().get(slot, field, term) {
            return df;
        }
        let df = self.compute_text_df_bytes(field, term);
        if df > 0 {
            self.text_df_cache.write().insert(slot, field, term, df);
        }
        df
    }

    /// BM25 corpus size of a text field summed over every segment: documents
    /// for a plain field, chunks for a chunked field.
    pub fn text_corpus_size(&self, field: Field) -> u64 {
        if let Some(&size) = self.text_corpus_cache.read().get(&field.0) {
            return size;
        }
        let size: u64 = self
            .segments
            .iter()
            .map(|segment| segment.text_corpus_size(field) as u64)
            .sum();
        self.text_corpus_cache.write().insert(field.0, size);
        size
    }

    /// Materialise the statistics one query needs: per-field corpus size and
    /// average length, and the searcher-wide document frequency of every
    /// `(field, term)` in `terms`. Scorers given these statistics score a
    /// term identically in every segment.
    pub fn text_stats_for(&self, terms: &[(Field, Vec<u8>)]) -> GlobalStats {
        let mut builder = GlobalStatsBuilder::new();
        builder.total_docs = self.total_docs;
        let mut fields_seen: FxHashMap<u32, ()> = FxHashMap::default();
        for (field, term) in terms {
            if fields_seen.insert(field.0, ()).is_none() {
                builder.set_avg_field_len(*field, self.avg_field_len(*field));
                builder.set_text_corpus_size(*field, self.text_corpus_size(*field));
            }
            let df = self.text_df(*field, term);
            if df > 0 {
                builder.add_text_df(*field, String::from_utf8_lossy(term).into_owned(), df);
            }
        }
        builder.build()
    }

    #[cfg(feature = "sync")]
    fn compute_text_df_bytes(&self, field: Field, term: &[u8]) -> u64 {
        self.segments
            .iter()
            .map(|segment| segment.text_doc_freq_sync(field, term).unwrap_or(0) as u64)
            .sum()
    }

    #[cfg(not(feature = "sync"))]
    fn compute_text_df_bytes(&self, _field: Field, _term: &[u8]) -> u64 {
        0
    }

    /// Total documents across all segments
    #[inline]
    pub fn total_docs(&self) -> u64 {
        self.total_docs
    }

    /// Compute IDF weights for multiple sparse dimensions (batch, uses cache)
    ///
    /// More efficient than calling `sparse_idf()` per dimension: resolves
    /// total_vectors once and acquires write lock once for all cache misses.
    pub fn sparse_idf_weights(&self, field: Field, dim_ids: &[u32]) -> Vec<f32> {
        // Fast path: check how many are already cached
        let mut result = vec![0.0f32; dim_ids.len()];
        let mut misses: Vec<usize> = Vec::new();
        {
            let cache = self.sparse_idf_cache.read();
            if let Some(field_cache) = cache.get(&field.0) {
                for (i, &dim_id) in dim_ids.iter().enumerate() {
                    if let Some(&idf) = field_cache.get(&dim_id) {
                        result[i] = idf;
                    } else {
                        misses.push(i);
                    }
                }
            } else {
                misses.extend(0..dim_ids.len());
            }
        }

        if misses.is_empty() {
            return result;
        }

        // Compute N once for all misses (was previously per-dimension)
        let n = self.cached_sparse_n(field);

        // Compute missing IDF values
        let mut new_entries: Vec<(u32, f32)> = Vec::with_capacity(misses.len());
        for &i in &misses {
            let dim_id = dim_ids[i];
            let df = self.compute_sparse_df(field, dim_id);
            let idf = if df > 0 && n > 0 {
                (n as f32 / df as f32).ln().max(0.0)
            } else {
                0.0
            };
            result[i] = idf;
            new_entries.push((dim_id, idf));
        }

        // Batch-insert into cache with single write lock
        {
            let mut cache = self.sparse_idf_cache.write();
            let field_cache = cache.entry(field.0).or_default();
            for (dim_id, idf) in new_entries {
                field_cache.insert(dim_id, idf);
            }
        }

        result
    }

    /// Get cached N = max(total_vectors, total_docs) for a sparse field.
    /// Computed once per field and cached.
    fn cached_sparse_n(&self, field: Field) -> u64 {
        // Fast path
        {
            let cache = self.sparse_total_vectors_cache.read();
            if let Some(&tv) = cache.get(&field.0) {
                return tv.max(self.total_docs);
            }
        }
        // Slow path: compute and cache
        let tv = self.compute_sparse_total_vectors(field);
        self.sparse_total_vectors_cache.write().insert(field.0, tv);
        tv.max(self.total_docs)
    }

    /// Derive BM25 IDF from the same cached document frequency used by
    /// the broker. A second term-keyed cache would duplicate the vocabulary.
    pub fn text_idf(&self, field: Field, term: &str) -> f32 {
        let df = self.text_df(field, term.as_bytes()) as f32;
        if df == 0.0 {
            return 0.0;
        }
        let n = self.text_corpus_size(field) as f32;
        ((n - df + 0.5) / (df + 0.5) + 1.0).ln()
    }

    /// Get or compute average field length for BM25 (lazy + cached)
    pub fn avg_field_len(&self, field: Field) -> f32 {
        // Fast path: check cache
        {
            let cache = self.avg_field_len_cache.read();
            if let Some(&avg) = cache.get(&field.0) {
                return avg;
            }
        }

        // Slow path: compute weighted average across segments
        let mut weighted_sum = 0.0f64;
        let mut total_weight = 0u64;

        for segment in &self.segments {
            let avg_len = segment.avg_field_len(field);
            // Chunked fields average over chunks, not documents.
            let doc_count = segment.text_corpus_size(field) as u64;
            if avg_len > 0.0 && doc_count > 0 {
                weighted_sum += avg_len as f64 * doc_count as f64;
                total_weight += doc_count;
            }
        }

        let avg = if total_weight > 0 {
            (weighted_sum / total_weight as f64) as f32
        } else {
            1.0
        };

        // Cache the result
        {
            let mut cache = self.avg_field_len_cache.write();
            cache.insert(field.0, avg);
        }

        avg
    }

    /// Compute document frequency for a sparse dimension (not cached - internal)
    /// Uses full vector-frequency metadata, independent of top-L nomination pruning.
    fn compute_sparse_df(&self, field: Field, dim_id: u32) -> u64 {
        let mut df = 0u64;
        for segment in &self.segments {
            if let Some(sparse_index) = segment.seismic_index(field) {
                df += sparse_index.doc_count(dim_id) as u64;
            } else if let Some(sparse_index) = segment.sparse_indexes().get(&field.0) {
                df += sparse_index.doc_count(dim_id) as u64;
            }
        }
        df
    }

    /// Compute total sparse vectors for a field across all segments
    /// For multi-valued fields, this may exceed total_docs
    fn compute_sparse_total_vectors(&self, field: Field) -> u64 {
        let mut total = 0u64;
        for segment in &self.segments {
            if let Some(sparse_index) = segment.seismic_index(field) {
                total += sparse_index.total_vectors() as u64;
            } else if let Some(sparse_index) = segment.sparse_indexes().get(&field.0) {
                total += sparse_index.total_vectors as u64;
            }
        }
        total
    }

    /// Number of segments
    pub fn num_segments(&self) -> usize {
        self.segments.len()
    }
}

impl std::fmt::Debug for LazyGlobalStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyGlobalStats")
            .field("total_docs", &self.total_docs)
            .field("num_segments", &self.segments.len())
            .field("sparse_cache_fields", &self.sparse_idf_cache.read().len())
            .field("text_cache_entries", &self.text_df_cache.read().slots.len())
            .finish()
    }
}

/// Text statistics of the whole corpus, given to scorers so that a term scores
/// the same in every segment and shard.
#[derive(Debug)]
pub struct GlobalStats {
    /// Total documents across all segments
    total_docs: u64,
    /// Full-text statistics per field: field_id -> term stats
    text_stats: FxHashMap<u32, TextFieldStats>,
}

/// Statistics for a full-text field
#[derive(Debug, Default)]
pub struct TextFieldStats {
    /// Document frequency per term: term -> doc_count
    pub doc_freqs: FxHashMap<String, u64>,
    /// Average field length (for BM25)
    pub avg_field_len: f32,
    /// BM25 corpus size of the field (documents, or chunks for a chunked
    /// field); 0 = use the index-wide document total.
    pub corpus_size: u64,
}

impl GlobalStats {
    /// Total documents in the index
    #[inline]
    pub fn total_docs(&self) -> u64 {
        self.total_docs
    }

    /// Compute IDF for a full-text term
    #[inline]
    pub fn text_idf(&self, field: Field, term: &str) -> f32 {
        if let Some(stats) = self.text_stats.get(&field.0)
            && let Some(&df) = stats.doc_freqs.get(term)
        {
            let n = if stats.corpus_size > 0 {
                stats.corpus_size as f32
            } else {
                self.total_docs as f32
            };
            let df = df as f32;
            return ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
        }
        0.0
    }

    /// Document frequency recorded for a text term, if any.
    pub fn text_df(&self, field: Field, term: &str) -> Option<u64> {
        self.text_stats
            .get(&field.0)
            .and_then(|stats| stats.doc_freqs.get(term).copied())
    }

    /// BM25 corpus size recorded for a text field (0 when unknown).
    pub fn text_corpus_size(&self, field: Field) -> u64 {
        self.text_stats
            .get(&field.0)
            .map_or(0, |stats| stats.corpus_size)
    }

    /// Text fields with recorded statistics.
    pub fn text_fields(&self) -> impl Iterator<Item = (Field, &TextFieldStats)> {
        self.text_stats
            .iter()
            .map(|(id, stats)| (Field(*id), stats))
    }

    /// Get average field length for BM25
    #[inline]
    pub fn avg_field_len(&self, field: Field) -> f32 {
        self.text_stats
            .get(&field.0)
            .map(|s| s.avg_field_len)
            .unwrap_or(1.0)
    }
}

/// Builder of [`GlobalStats`]
#[derive(Default)]
pub struct GlobalStatsBuilder {
    /// Total documents across all segments
    pub total_docs: u64,
    text_stats: FxHashMap<u32, TextFieldStats>,
}

impl GlobalStatsBuilder {
    /// Create a new builder
    pub fn new() -> Self {
        Self::default()
    }

    /// Add text term document frequency
    pub fn add_text_df(&mut self, field: Field, term: String, doc_count: u64) {
        let stats = self.text_stats.entry(field.0).or_default();
        *stats.doc_freqs.entry(term).or_insert(0) += doc_count;
    }

    /// Set average field length for a text field
    pub fn set_avg_field_len(&mut self, field: Field, avg_len: f32) {
        let stats = self.text_stats.entry(field.0).or_default();
        stats.avg_field_len = avg_len;
    }

    /// Set the BM25 corpus size of a text field (documents or chunks).
    pub fn set_text_corpus_size(&mut self, field: Field, corpus_size: u64) {
        let stats = self.text_stats.entry(field.0).or_default();
        stats.corpus_size = corpus_size;
    }

    /// Build the final GlobalStats
    pub fn build(self) -> GlobalStats {
        GlobalStats {
            total_docs: self.total_docs,
            text_stats: self.text_stats,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_terms_do_not_accumulate_in_the_snapshot() {
        let stats = LazyGlobalStats::new(Vec::new());
        let slot = TextFrequencyCache::slot(Field(0), b"hot");
        stats
            .text_df_cache
            .write()
            .insert(slot, Field(0), b"hot", 7);
        for i in 0..200_000 {
            let token = format!("miss{i:012}");
            assert_eq!(stats.text_df(Field(0), token.as_bytes()), 0);
            assert_eq!(stats.text_idf(Field(0), &token), 0.0);
        }
        assert_eq!(stats.text_df(Field(0), b"hot"), 7);
        assert_eq!(stats.text_df_cache.read().slots.len(), 1);
    }

    #[test]
    fn frequency_cache_collisions_never_substitute_a_different_term_or_field() {
        let mut cache = TextFrequencyCache::default();
        cache.insert(7, Field(1), b"first", 23);
        assert_eq!(cache.get(7, Field(1), b"first"), Some(23));
        assert_eq!(cache.get(7, Field(2), b"first"), None);
        assert_eq!(cache.get(7, Field(1), b"other"), None);
        cache.insert(7, Field(1), b"other", 41);
        assert_eq!(cache.get(7, Field(1), b"first"), None);
        assert_eq!(cache.get(7, Field(1), b"other"), Some(41));
        assert_eq!(cache.slots.len(), 1);
    }

    #[test]
    fn test_text_idf_computation() {
        let mut builder = GlobalStatsBuilder::new();
        builder.total_docs = 10000;
        builder.add_text_df(Field(0), "common".to_string(), 5000);
        builder.add_text_df(Field(0), "rare".to_string(), 10);

        let stats = builder.build();

        let idf_common = stats.text_idf(Field(0), "common");
        let idf_rare = stats.text_idf(Field(0), "rare");

        // Rare term should have higher IDF
        assert!(idf_rare > idf_common);
    }
}
