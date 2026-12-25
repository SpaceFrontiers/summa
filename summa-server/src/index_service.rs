//! Index service gRPC implementation

use std::sync::Arc;

use log::{debug, info, warn};
use tonic::{Request, Response, Status};

use summa_core::parse_schema;

use crate::converters::convert_proto_to_document;
use crate::proto::index_service_server::IndexService;
use crate::proto::*;
use crate::registry::IndexRegistry;

mod mutations;

#[cfg(test)]
mod tests;

/// Index service implementation
pub struct IndexServiceImpl {
    pub registry: Arc<IndexRegistry>,
}

type Writer = Arc<tokio::sync::RwLock<summa_core::IndexWriter<summa_core::MmapDirectory>>>;

/// The index a run of streamed documents goes to.
struct StreamTarget {
    index_name: String,
    schema: Arc<summa_core::Schema>,
    writer: Writer,
}

/// Queue documents one by one. Every document not indexed is named in the
/// errors, numbered from `first_index`; backpressure ends the batch with one
/// error that covers the rest.
async fn add_documents(
    index_name: &str,
    schema: Arc<summa_core::Schema>,
    writer: &Writer,
    documents: Vec<Vec<FieldEntry>>,
    first_index: u32,
) -> Result<(u32, Vec<DocumentError>), Status> {
    let total = documents.len();
    // Conversion is CPU-bound: keep it off the async runtime.
    let documents = tokio::task::spawn_blocking(move || {
        documents
            .iter()
            .map(|fields| convert_proto_to_document(fields, &schema))
            .collect::<Vec<_>>()
    })
    .await
    .map_err(|e| Status::internal(format!("Conversion task failed: {}", e)))?;

    let mut indexed = 0u32;
    let mut errors = Vec::new();
    // Duplicate primary keys are an expected idempotency conflict: they go to
    // the caller, but neither cause a server log nor hide an actionable error.
    let mut failures = 0u32;
    let mut first_failure = None;
    let writer = writer.read().await;
    for (i, document) in documents.into_iter().enumerate() {
        let mut stop = false;
        let error = match document.map(|document| writer.add_document(document)) {
            Ok(Ok(())) => {
                indexed += 1;
                continue;
            }
            Ok(Err(summa_core::Error::DuplicatePrimaryKey(key))) => {
                format!("Duplicate primary key: {}", key)
            }
            Ok(Err(e @ (summa_core::Error::QueueFull | summa_core::Error::CommitInProgress))) => {
                stop = true;
                failures += 1;
                format!(
                    "Indexing backpressure ({e}) — {} remaining documents skipped",
                    total - i
                )
            }
            Ok(Err(e)) => {
                failures += 1;
                e.to_string()
            }
            Err(e) => {
                failures += 1;
                e.to_string()
            }
        };
        if failures > 0 && first_failure.is_none() {
            first_failure = Some(error.clone());
        }
        errors.push(DocumentError {
            index: first_index + i as u32,
            error,
        });
        if stop {
            break;
        }
    }
    drop(writer);

    // Fail loud: a wedged writer once rejected every document and it was only
    // visible at DEBUG.
    match first_failure {
        Some(sample) if indexed == 0 => log::error!(
            "Batch indexing failed completely: index={index_name}, indexed=0, errors={failures} (first error: {sample})"
        ),
        Some(sample) => warn!(
            "Batch indexed with errors: index={index_name}, indexed={indexed}, errors={failures} (first error: {sample})"
        ),
        None => debug!("Batch indexed documents: index={index_name}, indexed={indexed}"),
    }
    Ok((indexed, errors))
}

#[tonic::async_trait]
impl IndexService for IndexServiceImpl {
    async fn create_index(
        &self,
        request: Request<CreateIndexRequest>,
    ) -> Result<Response<CreateIndexResponse>, Status> {
        let req = request.into_inner();

        if req.schema.is_empty() {
            return Err(Status::invalid_argument("Schema is required"));
        }

        let mut schema = parse_schema(&req.schema)
            .map_err(|e| Status::invalid_argument(format!("Invalid schema: {}", e)))?;

        // The registry name is the canonical index identity — use it as the
        // metrics `index` label even when the SDL block is named differently.
        schema.set_index_name(&req.index_name);
        self.registry.create_index(&req.index_name, schema).await?;

        info!("Created index: {}", req.index_name);

        Ok(Response::new(CreateIndexResponse { success: true }))
    }

    async fn batch_index_documents(
        &self,
        request: Request<BatchIndexDocumentsRequest>,
    ) -> Result<Response<BatchIndexDocumentsResponse>, Status> {
        let req = request.into_inner();

        let index = self.registry.get_or_open_index(&req.index_name).await?;
        let writer = self.registry.get_writer(&req.index_name).await?;

        let documents = req.documents.into_iter().map(|doc| doc.fields).collect();
        let (indexed_count, errors) =
            add_documents(&req.index_name, index.schema_arc(), &writer, documents, 0).await?;
        Ok(Response::new(BatchIndexDocumentsResponse {
            indexed_count,
            error_count: errors.len() as u32,
            errors,
        }))
    }

    async fn delete_documents(
        &self,
        request: Request<DeleteDocumentsRequest>,
    ) -> Result<Response<DocumentMutationResponse>, Status> {
        self.stage_deletions(request.into_inner())
            .await
            .map(Response::new)
    }

    async fn upsert_documents(
        &self,
        request: Request<UpsertDocumentsRequest>,
    ) -> Result<Response<DocumentMutationResponse>, Status> {
        self.stage_upserts(request.into_inner())
            .await
            .map(Response::new)
    }

    async fn index_documents(
        &self,
        request: Request<tonic::Streaming<IndexDocumentRequest>>,
    ) -> Result<Response<IndexDocumentsResponse>, Status> {
        const STREAM_BATCH_SIZE: usize = 512;

        let mut stream = request.into_inner();
        let mut response = IndexDocumentsResponse::default();
        let mut target: Option<StreamTarget> = None;
        let mut batch = Vec::with_capacity(STREAM_BATCH_SIZE);
        let mut batch_start = 0u32;
        loop {
            let request = stream.message().await?;
            let same_index = match (&request, &target) {
                (Some(request), Some(target)) => request.index_name == target.index_name,
                _ => false,
            };
            if let Some(target) = &target
                && !batch.is_empty()
                && (!same_index || batch.len() == STREAM_BATCH_SIZE)
            {
                let documents = std::mem::take(&mut batch);
                let next_start = batch_start + documents.len() as u32;
                let (indexed, errors) = add_documents(
                    &target.index_name,
                    Arc::clone(&target.schema),
                    &target.writer,
                    documents,
                    batch_start,
                )
                .await?;
                response.indexed_count += indexed;
                response.errors.extend(errors);
                batch_start = next_start;
            }
            let Some(request) = request else {
                return Ok(Response::new(response));
            };
            if !same_index {
                let index = self.registry.get_or_open_index(&request.index_name).await?;
                target = Some(StreamTarget {
                    schema: index.schema_arc(),
                    writer: self.registry.get_writer(&request.index_name).await?,
                    index_name: request.index_name,
                });
            }
            batch.push(request.fields);
        }
    }

    async fn commit(
        &self,
        request: Request<CommitRequest>,
    ) -> Result<Response<CommitResponse>, Status> {
        let req = request.into_inner();
        let index = self.registry.get_or_open_index(&req.index_name).await?;
        let writer = self.registry.get_writer(&req.index_name).await?;

        // Admission is cancellable while waiting for the writer. Once we own
        // it, transfer the guard BEFORE the first commit poll. Client deadlines
        // and disconnects then detach only the waiter, never the flush itself.
        // Keeping this guard through reader reload also makes registry shutdown
        // wait for the whole operation (and serializes concurrent commits).
        let mut writer = writer.write_owned().await;
        tokio::spawn(async move {
            let result = async {
                let changed = loop {
                    match writer.commit().await {
                        Err(e @ summa_core::Error::CommitFlushTimeout { .. }) => {
                            warn!("Commit still draining: index={}; {e}; retrying retained generation", req.index_name);
                        }
                        result => break result.map_err(crate::error::summa_error_to_status)?,
                    }
                };

                // Reload even if the requesting client has gone away.
                let reader = index.reader().await.map_err(crate::error::summa_error_to_status)?;
                if changed {
                    reader.reload().await.map_err(crate::error::summa_error_to_status)?;
                }
                let searcher = reader.searcher().await.map_err(crate::error::summa_error_to_status)?;
                info!("Committed: {} (changed={})", req.index_name, changed);
                Ok(Response::new(CommitResponse {
                    success: true,
                    num_docs: searcher.num_docs(),
                }))
            }.await;
            // Detached failures must remain visible to operators. Only flush
            // timeouts are retried, never corruption or publication errors.
            if let Err(error) = &result {
                warn!("Commit failed: index={}; {error}", req.index_name);
            }
            result
        })
        .await
        .map_err(|e| Status::internal(format!("Commit task failed: {e}")))?
    }

    async fn force_merge(
        &self,
        request: Request<ForceMergeRequest>,
    ) -> Result<Response<ForceMergeResponse>, Status> {
        let req = request.into_inner();
        let index = self.registry.get_or_open_index(&req.index_name).await?;
        let writer = self.registry.get_writer(&req.index_name).await?;

        // Match Commit admission: cancellation while waiting starts no work.
        // An admitted request retains its writer guard through reader refresh.
        let mut writer = writer.write_owned().await;
        tokio::spawn(async move {
            let result = async {
                let reload_index = Arc::clone(&index);
                writer
                    .force_merge_with_compaction_and_snapshot_refresh(req.compact, move || {
                        let index = Arc::clone(&reload_index);
                        async move {
                            index.reader().await?.reload().await?;
                            Ok(())
                        }
                    })
                    .await
                    .map_err(crate::error::summa_error_to_status)?;

                let reader = index
                    .reader()
                    .await
                    .map_err(crate::error::summa_error_to_status)?;
                let searcher = reader
                    .searcher()
                    .await
                    .map_err(crate::error::summa_error_to_status)?;

                info!("Force merged: {}", req.index_name);

                Ok(Response::new(ForceMergeResponse {
                    success: true,
                    num_segments: searcher.segment_readers().len() as u32,
                }))
            }
            .await;
            if let Err(error) = &result {
                warn!(
                    "ForceMerge failed: index={}; compact={}; {error}",
                    req.index_name, req.compact
                );
            }
            result
        })
        .await
        .map_err(|error| Status::internal(format!("ForceMerge task failed: {error}")))?
    }

    async fn delete_index(
        &self,
        request: Request<DeleteIndexRequest>,
    ) -> Result<Response<DeleteIndexResponse>, Status> {
        let req = request.into_inner();

        // Serialize the entire transaction with open/create. The lease places
        // `.deleting` before eviction, so an opener that was already in flight
        // cannot resurrect the registry entry after this point.
        let lease = self.registry.begin_delete(&req.index_name).await?;
        // Dropping a JoinHandle detaches its task. If the client cancels this
        // RPC after `.deleting` is installed, shutdown and removal must still
        // complete instead of leaving a live, unreachable writer behind.
        tokio::spawn(async move { lease.complete().await })
            .await
            .map_err(|e| Status::internal(format!("Delete lifecycle task failed: {}", e)))??;

        info!("Deleted index: {}", req.index_name);

        Ok(Response::new(DeleteIndexResponse { success: true }))
    }

    async fn list_indexes(
        &self,
        _request: Request<ListIndexesRequest>,
    ) -> Result<Response<ListIndexesResponse>, Status> {
        let index_names = self.registry.list_indexes().await?;

        debug!("Listed indexes: count={}", index_names.len());

        Ok(Response::new(ListIndexesResponse { index_names }))
    }

    async fn reorder(
        &self,
        request: Request<ReorderRequest>,
    ) -> Result<Response<ReorderResponse>, Status> {
        let req = request.into_inner();
        let index = self.registry.get_or_open_index(&req.index_name).await?;
        let writer = self.registry.get_writer(&req.index_name).await?;

        let reload_index = Arc::clone(&index);
        summa_core::IndexWriter::reorder_with_shared_writer(&writer, move || {
            let index = Arc::clone(&reload_index);
            async move {
                index.reader().await?.reload().await?;
                Ok(())
            }
        })
        .await
        .map_err(crate::error::summa_error_to_status)?;

        let reader = index
            .reader()
            .await
            .map_err(crate::error::summa_error_to_status)?;
        let searcher = reader
            .searcher()
            .await
            .map_err(crate::error::summa_error_to_status)?;

        info!("Reordered: {}", req.index_name);

        Ok(Response::new(ReorderResponse {
            success: true,
            num_segments: searcher.segment_readers().len() as u32,
        }))
    }

    async fn retrain_vector_index(
        &self,
        request: Request<RetrainVectorIndexRequest>,
    ) -> Result<Response<RetrainVectorIndexResponse>, Status> {
        let req = request.into_inner();
        let index = self.registry.get_or_open_index(&req.index_name).await?;
        let writer = self.registry.get_writer(&req.index_name).await?;

        writer
            .write()
            .await
            .retrain_vector_index()
            .await
            .map_err(crate::error::summa_error_to_status)?;

        // New requests must immediately see the atomically published
        // segment/codebook generation. In-flight searchers retain the old pair.
        index
            .reader()
            .await
            .map_err(crate::error::summa_error_to_status)?
            .reload()
            .await
            .map_err(crate::error::summa_error_to_status)?;

        info!("Retrained vector index: {}", req.index_name);

        Ok(Response::new(RetrainVectorIndexResponse { success: true }))
    }

    async fn alter_vector_index(
        &self,
        request: Request<AlterVectorIndexRequest>,
    ) -> Result<Response<AlterVectorIndexResponse>, Status> {
        let req = request.into_inner();
        if req.field_name.is_empty() || req.field_schema.is_empty() {
            return Err(Status::invalid_argument(
                "field_name and field_schema are required",
            ));
        }

        let index = self.registry.get_or_open_index(&req.index_name).await?;
        let schema = index.schema();
        let field = schema
            .get_field(&req.field_name)
            .ok_or_else(|| Status::invalid_argument("unknown vector field"))?;
        let field_name = schema
            .get_field_name(field)
            .ok_or_else(|| Status::internal("schema field has no name"))?;
        let fragment = format!(
            "index AlterVectorIndex {{ field {field_name}: {} }}",
            req.field_schema
        );
        let replacement = parse_schema(&fragment)
            .map_err(|error| Status::invalid_argument(format!("Invalid field_schema: {error}")))?;
        let replacement_field = replacement
            .get_field(field_name)
            .and_then(|field| replacement.get_field_entry(field))
            .ok_or_else(|| {
                Status::invalid_argument("field_schema did not define the target field")
            })?;
        let alter = match replacement_field.field_type {
            summa_core::dsl::FieldType::DenseVector => replacement_field
                .dense_vector_config
                .clone()
                .map(summa_core::dsl::VectorIndexAlter::Dense),
            summa_core::dsl::FieldType::BinaryDenseVector => replacement_field
                .binary_dense_vector_config
                .clone()
                .map(summa_core::dsl::VectorIndexAlter::Binary),
            _ => None,
        }
        .ok_or_else(|| Status::invalid_argument("field_schema must define a vector index"))?;

        let writer = self.registry.get_writer(&req.index_name).await?;
        let outcome = writer
            .write()
            .await
            .alter_vector_index(field, alter)
            .await
            .map_err(crate::error::summa_error_to_status)?;

        index
            .reader()
            .await
            .map_err(crate::error::summa_error_to_status)?
            .reload()
            .await
            .map_err(crate::error::summa_error_to_status)?;

        let state = match outcome.state {
            summa_core::index::AlterVectorIndexState::Built => VectorIndexAlterState::Built,
            summa_core::index::AlterVectorIndexState::DeferredFlat => {
                VectorIndexAlterState::DeferredFlat
            }
            summa_core::index::AlterVectorIndexState::ParametersOnly => {
                VectorIndexAlterState::ParametersOnly
            }
        };
        Ok(Response::new(AlterVectorIndexResponse {
            publication_generation: outcome.publication_generation,
            state: state.into(),
        }))
    }
}
