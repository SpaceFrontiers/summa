//! Restricted read-only searcher. Keep access to provisional lengths private.
use super::*;
use crate::{
    Error, FieldType, IndexMetadata,
    query::{DocAddress, SearchResponse},
};

/// Browser-only reader for one unchunked, U16-normalized text field.
pub struct PagedTextSearcher<D: Directory + 'static>(Searcher<D>);

impl<D: Directory + 'static> PagedTextSearcher<D> {
    /// Open an immutable generation with lazy scoring lengths.
    pub async fn open(directory: Arc<D>) -> Result<Self> {
        let metadata = IndexMetadata::load(directory.as_ref()).await?;
        let field = {
            let mut indexed = metadata.schema.fields().filter(|(_, e)| e.indexed);
            match (indexed.next(), indexed.next()) {
                (Some((field, e)), None) if e.field_type == FieldType::Text && !e.chunked => field,
                _ => {
                    return Err(Error::Schema(
                        "paged search requires one plain indexed text field".into(),
                    ));
                }
            }
        };

        let ids = metadata.segment_ids();
        Ok(Self(
            Searcher::create(
                directory,
                Arc::new(metadata.schema),
                &ids,
                Arc::new(TrainedVectorStructures::default()),
                32,
                Arc::new(crate::segment::SharedStoreCache::new(32 << 20)),
                Some(field),
            )
            .await?,
        ))
    }

    /// Number of visible documents.
    pub fn num_docs(&self) -> u32 {
        self.0.num_docs()
    }

    /// Number of segments searched.
    pub fn num_segments(&self) -> usize {
        self.0.num_segments()
    }

    /// Document schema.
    pub fn schema(&self) -> &Schema {
        self.0.schema()
    }

    /// Read a stored document at the address returned by a query.
    pub async fn get_document(&self, address: &DocAddress) -> Result<Option<crate::Document>> {
        self.0.get_document(address).await
    }

    /// Only a pass that used exact lengths may return scores. Exclusive access
    /// prevents concurrent queries from consuming one another's page faults.
    pub async fn query(&mut self, text: &str, limit: usize) -> Result<SearchResponse> {
        let columns = || {
            self.0.segment_readers().iter().flat_map(|segment| {
                segment
                    .schema()
                    .fields()
                    .filter_map(|(field, _)| segment.doc_lengths(field))
            })
        };
        crate::segment::chunk_map::pages::begin(columns());
        for attempt in 0..8 {
            let response = self.0.query(text, limit).await?;
            if !crate::segment::chunk_map::pages::fill(columns(), attempt).await? {
                return Ok(response);
            }
        }
        Err(Error::Query("norm page retry limit".into()))
    }
}
