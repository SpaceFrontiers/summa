//! Opt-in HTTP text search with lazily paged BM25 lengths.
use crate::remote_index::CachedHttpDirectory;
use serde::Serialize;
use std::sync::Arc;
use summa_core::{HttpDirectory, index::PagedTextSearcher};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct PagedRemoteIndex {
    directory: Arc<CachedHttpDirectory>,
    reader: Option<PagedTextSearcher<CachedHttpDirectory>>,
}

#[wasm_bindgen]
impl PagedRemoteIndex {
    #[wasm_bindgen(constructor)]
    pub fn new(url: &str) -> Self {
        Self {
            directory: Arc::new(CachedHttpDirectory::new(
                HttpDirectory::new(url),
                crate::DEFAULT_CACHE_SIZE,
            )),
            reader: None,
        }
    }

    pub async fn load(&mut self) -> Result<(), JsValue> {
        self.reader = Some(
            PagedTextSearcher::open(self.directory.clone())
                .await
                .map_err(|e| JsValue::from_str(&e.to_string()))?,
        );
        Ok(())
    }

    pub fn network_stats(&self) -> Result<JsValue, JsValue> {
        Ok(serde_wasm_bindgen::to_value(
            &self.directory.inner().http_stats(),
        )?)
    }

    pub fn reset_network_stats(&self) {
        self.directory.inner().reset_stats();
    }

    pub fn num_docs(&self) -> u32 {
        self.reader.as_ref().map_or(0, PagedTextSearcher::num_docs)
    }
    pub fn num_segments(&self) -> usize {
        self.reader
            .as_ref()
            .map_or(0, PagedTextSearcher::num_segments)
    }

    pub async fn search(&mut self, query: &str, limit: usize) -> Result<JsValue, JsValue> {
        let reader = self.reader.as_mut().ok_or("Index not loaded")?;
        let result = reader
            .query(query, limit)
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(result.serialize(&serde_wasm_bindgen::Serializer::json_compatible())?)
    }

    pub async fn get_document(&self, segment: &str, doc: u32) -> Result<JsValue, JsValue> {
        let reader = self.reader.as_ref().ok_or("Index not loaded")?;
        let id = u128::from_str_radix(segment, 16)
            .map_err(|_| JsValue::from_str("Invalid segment_id hex"))?;
        let address = summa_core::query::DocAddress::new(id, doc);
        let value = reader
            .get_document(&address)
            .await
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(match value {
            Some(document) => document
                .to_json(reader.schema())
                .serialize(&serde_wasm_bindgen::Serializer::json_compatible())?,
            None => JsValue::NULL,
        })
    }
}
