//! HTTP-based remote index with slice caching

use serde::Serialize;
use std::sync::Arc;
use summa_core::directories::SliceCachingDirectory;
use summa_core::{HttpDirectory, SLICE_CACHE_FILENAME, Searcher};
use wasm_bindgen::prelude::*;

use crate::idb::{cache_key, idb_delete, idb_get, idb_put};
use crate::{DEFAULT_CACHE_SIZE, fetch_bytes};

/// Type alias for our cached HTTP directory
pub type CachedHttpDirectory = SliceCachingDirectory<HttpDirectory>;

/// Remote index that loads data via HTTP with slice caching
#[wasm_bindgen]
pub struct RemoteIndex {
    base_url: String,
    compact_metadata: bool,
    cache_size: usize,
    searcher: Option<Searcher<CachedHttpDirectory>>,
    directory: Option<Arc<CachedHttpDirectory>>,
}

#[wasm_bindgen]
impl RemoteIndex {
    /// Create a new remote index pointing to a URL
    #[wasm_bindgen(constructor)]
    pub fn new(base_url: String) -> Self {
        Self {
            base_url,
            compact_metadata: false,
            cache_size: DEFAULT_CACHE_SIZE,
            searcher: None,
            directory: None,
        }
    }

    /// Create with custom cache size (in bytes)
    #[wasm_bindgen]
    pub fn with_cache_size(base_url: String, cache_size: usize) -> Self {
        Self {
            base_url,
            compact_metadata: false,
            cache_size,
            searcher: None,
            directory: None,
        }
    }

    /// Before loading, opt into .sdir probes and bounded Bloom downloads.
    pub fn set_compact_metadata(&mut self, enabled: bool) -> Result<(), JsValue> {
        if self.searcher.is_some() {
            return Err("Index already loaded".into());
        }
        self.compact_metadata = enabled;
        Ok(())
    }

    /// Load index from URL using summa-core Index with slice caching
    ///
    /// Automatically attempts to load the slice cache file (index.slicecache)
    /// to prefill the cache with hot data, reducing cold-start latency.
    #[wasm_bindgen]
    pub async fn load(&mut self) -> Result<(), JsValue> {
        let cached_dir = self.new_directory();

        // Try to load slice cache file to prefill the cache
        let cache_url = format!(
            "{}/{}",
            self.base_url.trim_end_matches('/'),
            SLICE_CACHE_FILENAME
        );
        if let Ok(cache_data) = fetch_bytes(&cache_url).await {
            let _ = cached_dir.deserialize(&cache_data);
        }

        let cached_dir = Arc::new(cached_dir);

        let searcher = crate::searcher::open(Arc::clone(&cached_dir)).await?;

        self.searcher = Some(searcher);
        self.directory = Some(cached_dir);
        Ok(())
    }

    /// Load index with IndexedDB cache pre-loaded
    ///
    /// This method first loads any cached data from IndexedDB, then opens the index.
    /// This allows previously cached slices to be used during index loading,
    /// reducing network requests on page refresh.
    #[wasm_bindgen]
    pub async fn load_with_idb_cache(&mut self) -> Result<(), JsValue> {
        let cached_dir = self.new_directory();

        // First, try to restore cache from IndexedDB (accumulated from previous sessions)
        let idb_key = cache_key(&self.base_url);
        let mut idb_restored = false;
        if let Ok(Some(idb_data)) = idb_get(&idb_key).await {
            if cached_dir.deserialize(&idb_data).is_ok() {
                log::debug!("Restored slice cache from IndexedDB");
                idb_restored = true;
            }
        }

        // Only fetch .slicecache from server if we didn't restore from IndexedDB
        if !idb_restored {
            let cache_url = format!(
                "{}/{}",
                self.base_url.trim_end_matches('/'),
                SLICE_CACHE_FILENAME
            );
            if let Ok(cache_data) = fetch_bytes(&cache_url).await {
                let _ = cached_dir.deserialize(&cache_data);
            }
        }

        let cached_dir = Arc::new(cached_dir);

        let searcher = crate::searcher::open(Arc::clone(&cached_dir)).await?;

        self.searcher = Some(searcher);
        self.directory = Some(cached_dir);
        Ok(())
    }

    /// Cap the idle document length cache of the loaded snapshot.
    pub fn set_norm_retention(&mut self, bytes: usize) -> Result<(), JsValue> {
        self.searcher
            .as_mut()
            .ok_or("Index not loaded")?
            .set_norm_retention(bytes);
        Ok(())
    }

    /// Get cache statistics
    #[wasm_bindgen]
    pub fn cache_stats(&self) -> JsValue {
        #[derive(Serialize)]
        struct CacheStatsJs {
            total_bytes: usize,
            max_bytes: usize,
            norm_bytes: usize,
            total_slices: usize,
            files_cached: usize,
        }

        if let Some(directory) = &self.directory {
            let stats = directory.stats();
            let js_stats = CacheStatsJs {
                total_bytes: stats.total_bytes,
                max_bytes: stats.max_bytes,
                norm_bytes: self.searcher.as_ref().map_or(0, Searcher::norm_cache_bytes),
                total_slices: stats.total_slices,
                files_cached: stats.files_cached,
            };
            serde_wasm_bindgen::to_value(&js_stats).unwrap_or(JsValue::NULL)
        } else {
            JsValue::NULL
        }
    }

    /// Get network statistics (requests made, bytes transferred, etc.)
    #[wasm_bindgen]
    pub fn network_stats(&self) -> JsValue {
        if let Some(directory) = &self.directory {
            let http_stats = directory.inner().http_stats();
            serde_wasm_bindgen::to_value(&http_stats).unwrap_or(JsValue::NULL)
        } else {
            JsValue::NULL
        }
    }

    /// Reset network statistics
    #[wasm_bindgen]
    pub fn reset_network_stats(&self) {
        if let Some(directory) = &self.directory {
            directory.inner().reset_stats();
        }
    }

    /// Get number of documents
    #[wasm_bindgen]
    pub fn num_docs(&self) -> u32 {
        self.searcher.as_ref().map(|s| s.num_docs()).unwrap_or(0)
    }

    /// Get number of segments
    #[wasm_bindgen]
    pub fn num_segments(&self) -> usize {
        self.searcher
            .as_ref()
            .map(|s| s.segment_readers().len())
            .unwrap_or(0)
    }

    /// Get field names
    #[wasm_bindgen]
    pub fn field_names(&self) -> JsValue {
        crate::searcher::field_names(self.searcher.as_ref().map(Searcher::schema))
    }

    /// Return the normalized first-page lookup key, or undefined for normal search.
    pub fn first_page_term(&self, query: &str) -> Option<String> {
        self.searcher.as_ref()?.first_page_term(query)
    }

    /// Build a compact, exact length row offline for one plain text term.
    pub async fn precompute_posting_lengths(&self, query: &str) -> Result<Vec<u8>, JsValue> {
        self.searcher
            .as_ref()
            .ok_or("Index not loaded")?
            .precompute_posting_lengths(query)
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Score one term with its authenticated length row. Requires exclusive use.
    pub async fn search_with_posting_lengths(
        &mut self,
        query: &str,
        limit: usize,
        offset: usize,
        row: &[u8],
    ) -> Result<JsValue, JsValue> {
        let response = self
            .searcher
            .as_mut()
            .ok_or("Index not loaded")?
            .query_with_posting_lengths(query, limit, offset, row)
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        response
            .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Run the standard scorer once and return a portable 233-byte top-20 row.
    pub async fn precompute_first_page(
        &self,
        query: &str,
        generation: &[u8],
    ) -> Result<Vec<u8>, JsValue> {
        self.searcher
            .as_ref()
            .ok_or("Index not loaded")?
            .precompute_first_page(query, generation)
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Decode a verified first page without reading postings. Only for offset zero.
    pub fn read_first_page(
        &self,
        query: &str,
        limit: usize,
        generation: &[u8],
        row: &[u8],
    ) -> Result<JsValue, JsValue> {
        let response = self
            .searcher
            .as_ref()
            .ok_or("Index not loaded")?
            .read_first_page(query, limit, generation, row)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        response
            .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Search the index
    ///
    /// Accepts both query language syntax (field:term, AND, OR, NOT, grouping)
    /// and simple text (tokenized and searched across default fields).
    ///
    /// Returns `{ hits: [{ address: { segment_id: string, doc_id: number }, score: number }], total_hits: number }`.
    /// Use `get_document(hit.address.segment_id, hit.address.doc_id)` to fetch document content.
    #[wasm_bindgen]
    pub async fn search(&self, query_str: String, limit: usize) -> Result<JsValue, JsValue> {
        self.search_offset(query_str, limit, 0).await
    }

    /// Search with offset for pagination
    #[wasm_bindgen]
    pub async fn search_offset(
        &self,
        query_str: String,
        limit: usize,
        offset: usize,
    ) -> Result<JsValue, JsValue> {
        let searcher = self
            .searcher
            .as_ref()
            .ok_or_else(|| JsValue::from_str("Index not loaded"))?;

        if log::log_enabled!(log::Level::Debug) {
            log::debug!("=== SEARCH START: '{}' offset={} ===", query_str, offset);
            for (i, seg) in searcher.segment_readers().iter().enumerate() {
                let stats = seg.term_dict_stats();
                log::debug!(
                    "  Segment {}: {} blocks, {} sparse entries, {} terms",
                    i,
                    stats.num_blocks,
                    stats.num_sparse_entries,
                    stats.num_entries
                );
            }
        }

        // Reset network stats before search to see only this query's I/O
        if let Some(directory) = &self.directory {
            directory.inner().reset_stats();
        }

        let response = crate::searcher::search_offset(searcher, &query_str, limit, offset).await?;

        if log::log_enabled!(log::Level::Debug) {
            if let Some(directory) = &self.directory {
                let stats = directory.inner().http_stats();
                log::debug!(
                    "=== SEARCH END: {} requests, {} ===",
                    stats.total_requests,
                    summa_core::format_bytes(stats.total_bytes)
                );
                if stats.omitted_operations != 0 {
                    log::debug!(
                        "  {} older HTTP operations omitted",
                        stats.omitted_operations
                    );
                }
                for op in &stats.operations {
                    log::debug!(
                        "  HTTP: {}, {}ms, range={:?}, url={}",
                        summa_core::format_bytes(op.bytes),
                        op.duration_ms,
                        op.range,
                        op.url
                    );
                }
            }
        }

        Ok(response)
    }

    /// Structured search: accepts a query object instead of a query string.
    #[wasm_bindgen(js_name = "searchStructured")]
    pub async fn search_structured(&self, request: JsValue) -> Result<JsValue, JsValue> {
        let searcher = self
            .searcher
            .as_ref()
            .ok_or_else(|| JsValue::from_str("Index not loaded"))?;
        crate::query::execute_structured_search(searcher, request).await
    }

    /// Get a document by its address (segment_id + doc_id)
    ///
    /// Returns the document as a JSON object, or null if not found.
    #[wasm_bindgen]
    pub async fn get_document(&self, segment_id: String, doc_id: u32) -> Result<JsValue, JsValue> {
        self.get_document_inner(segment_id, doc_id, None).await
    }

    /// Get a document by its address, loading only the specified fields.
    ///
    /// `fields_to_load` is a JS array of field name strings, e.g. `["title", "body"]`.
    /// Only the requested fields are returned (skips expensive reads for dense vectors).
    #[wasm_bindgen(js_name = "getDocumentWithFields")]
    pub async fn get_document_with_fields(
        &self,
        segment_id: String,
        doc_id: u32,
        fields_to_load: Vec<String>,
    ) -> Result<JsValue, JsValue> {
        let searcher = self
            .searcher
            .as_ref()
            .ok_or_else(|| JsValue::from_str("Index not loaded"))?;

        let field_ids = crate::resolve_field_ids(searcher.schema(), &fields_to_load)?;
        self.get_document_inner(segment_id, doc_id, Some(field_ids))
            .await
    }

    async fn get_document_inner(
        &self,
        segment_id: String,
        doc_id: u32,
        fields: Option<rustc_hash::FxHashSet<u32>>,
    ) -> Result<JsValue, JsValue> {
        let searcher = self
            .searcher
            .as_ref()
            .ok_or_else(|| JsValue::from_str("Index not loaded"))?;

        crate::searcher::get_document(
            searcher,
            &segment_id,
            doc_id,
            fields.as_ref(),
            "Invalid segment_id hex",
        )
        .await
    }

    /// Get default field names for query parsing
    #[wasm_bindgen]
    pub fn default_fields(&self) -> JsValue {
        crate::searcher::default_fields(self.searcher.as_ref())
    }

    /// Export the current slice cache as bytes
    ///
    /// Returns the serialized cache data that can be stored in IndexedDB
    /// or other persistent storage for later restoration.
    #[wasm_bindgen]
    pub fn export_cache(&self) -> Option<Vec<u8>> {
        self.directory.as_ref().map(|d| d.serialize())
    }

    /// Import a previously exported slice cache
    ///
    /// Merges the cached slices into the current cache, reducing
    /// network requests for previously fetched data.
    #[wasm_bindgen]
    pub fn import_cache(&self, data: &[u8]) -> Result<(), JsValue> {
        let directory = self
            .directory
            .as_ref()
            .ok_or_else(|| JsValue::from_str("Index not loaded"))?;

        directory
            .deserialize(data)
            .map_err(|e| JsValue::from_str(&format!("Failed to import cache: {}", e)))
    }

    /// Save the slice cache to IndexedDB for persistence across sessions
    ///
    /// The cache is stored under a key derived from the base URL.
    #[wasm_bindgen]
    pub async fn save_cache_to_idb(&self) -> Result<(), JsValue> {
        let cache_data = self
            .export_cache()
            .ok_or_else(|| JsValue::from_str("Index not loaded"))?;

        let key = cache_key(&self.base_url);
        idb_put(&key, &cache_data).await
    }

    /// Load the slice cache from IndexedDB
    ///
    /// Call this after load() to restore cached data from a previous session.
    #[wasm_bindgen]
    pub async fn load_cache_from_idb(&self) -> Result<bool, JsValue> {
        let key = cache_key(&self.base_url);

        match idb_get(&key).await? {
            Some(data) => {
                self.import_cache(&data)?;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Clear the persisted cache from IndexedDB
    #[wasm_bindgen]
    pub async fn clear_idb_cache(&self) -> Result<(), JsValue> {
        let key = cache_key(&self.base_url);
        idb_delete(&key).await
    }
}

impl RemoteIndex {
    fn new_directory(&self) -> CachedHttpDirectory {
        let directory =
            SliceCachingDirectory::new(HttpDirectory::new(&self.base_url), self.cache_size)
                .with_range_reads();
        if self.compact_metadata {
            directory.with_compact_metadata()
        } else {
            directory
        }
    }
}
