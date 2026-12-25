"""Async Summa client implementation.

See types.py for Query, Reranker definitions.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import grpc
from google.protobuf.json_format import MessageToDict
from grpc import aio

from . import summa_pb2 as pb
from . import summa_pb2_grpc as pb_grpc
from .types import (
    CandidateScores,
    DocAddress,
    Document,
    DocumentMutationResult,
    FusionCandidate,
    FusionCandidateList,
    IndexInfo,
    OrdinalScore,
    PassageScores,
    QueryTrace,
    RrfContribution,
    SearchHit,
    SearchResponse,
    SearchTimings,
    SearchTrace,
    ShardSearchTrace,
    VectorFieldStats,
)


class SummaClient:
    """Async client for Summa search server.

    Example:
        async with SummaClient("localhost:50051") as client:
            # Create index
            await client.create_index("articles", '''
                index articles {
                    title: text indexed stored
                    body: text indexed stored
                }
            ''')

            # Index documents
            await client.index_documents("articles", [
                {"title": "Hello", "body": "World"},
                {"title": "Foo", "body": "Bar"},
            ])
            await client.commit("articles")

            # Search
            results = await client.search("articles",
                query={"match": {"field": "title", "text": "hello"}})
            for hit in results.hits:
                print(hit.address, hit.score)
    """

    def __init__(
        self,
        address: str = "localhost:50051",
        default_timeout: float | None = None,
    ):
        """Initialize client.

        Args:
            address: Server address in format "host:port"
            default_timeout: Default per-RPC deadline in seconds, applied to
                every call unless overridden by the call's ``timeout=``
                argument. ``None`` = no deadline (current behaviour). On
                expiry the call raises ``grpc.aio.AioRpcError`` with
                ``DEADLINE_EXCEEDED``.
        """
        self.address = address
        self.default_timeout = default_timeout
        self._channel: aio.Channel | None = None
        self._index_stub: pb_grpc.IndexServiceStub | None = None
        self._search_stub: pb_grpc.SearchServiceStub | None = None

    def _deadline(self, timeout: float | None) -> float | None:
        """Effective per-call gRPC deadline in seconds."""
        return timeout if timeout is not None else self.default_timeout

    async def connect(self) -> None:
        """Connect to the server."""
        # Increase message size limits for large responses (e.g., loading content fields)
        options = [
            ("grpc.max_receive_message_length", 50 * 1024 * 1024),  # 50MB
            (
                "grpc.max_send_message_length",
                200 * 1024 * 1024,
            ),  # singleton upsert ceiling
        ]
        # Enable gzip compression for smaller message sizes over the wire
        self._channel = aio.insecure_channel(
            self.address,
            options=options,
            compression=grpc.Compression.Gzip,
        )
        self._index_stub = pb_grpc.IndexServiceStub(self._channel)
        self._search_stub = pb_grpc.SearchServiceStub(self._channel)

    async def close(self) -> None:
        """Close the connection."""
        if self._channel:
            await self._channel.close()
            self._channel = None
            self._index_stub = None
            self._search_stub = None

    async def __aenter__(self) -> SummaClient:
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    def _ensure_connected(self) -> None:
        if self._index_stub is None or self._search_stub is None:
            raise RuntimeError(
                "Client not connected. Use 'async with' or call connect() first."
            )

    # =========================================================================
    # Index Management
    # =========================================================================

    async def create_index(
        self, index_name: str, schema: str, timeout: float | None = None
    ) -> bool:
        """Create a new index.

        Args:
            index_name: Name of the index
            schema: Schema definition in SDL or JSON format

        Returns:
            True if successful

        Example SDL schema:
            index myindex {
                field title: text [indexed, stored]
                field body: text [indexed, stored]
                field score: f64 [stored]
            }

        Example JSON schema:
            {
                "fields": [
                    {"name": "title", "type": "text", "indexed": true, "stored": true}
                ]
            }
        """
        self._ensure_connected()
        request = pb.CreateIndexRequest(index_name=index_name, schema=schema)
        response = await self._index_stub.CreateIndex(
            request, timeout=self._deadline(timeout)
        )
        return response.success

    async def delete_index(self, index_name: str, timeout: float | None = None) -> bool:
        """Delete an index.

        Args:
            index_name: Name of the index to delete

        Returns:
            True if successful
        """
        self._ensure_connected()
        request = pb.DeleteIndexRequest(index_name=index_name)
        response = await self._index_stub.DeleteIndex(
            request, timeout=self._deadline(timeout)
        )
        return response.success

    async def list_indexes(self, timeout: float | None = None) -> list[str]:
        """List all indexes on the server.

        Returns:
            List of index names
        """
        self._ensure_connected()
        request = pb.ListIndexesRequest()
        response = await self._index_stub.ListIndexes(
            request, timeout=self._deadline(timeout)
        )
        return list(response.index_names)

    async def get_index_info(
        self, index_name: str, timeout: float | None = None
    ) -> IndexInfo:
        """Get information about an index.

        Args:
            index_name: Name of the index

        Returns:
            IndexInfo with document count, segments, and schema
        """
        self._ensure_connected()
        request = pb.GetIndexInfoRequest(index_name=index_name)
        response = await self._search_stub.GetIndexInfo(
            request, timeout=self._deadline(timeout)
        )
        vector_stats = [
            VectorFieldStats(
                field_name=vs.field_name,
                vector_type=vs.vector_type,
                total_vectors=vs.total_vectors,
                dimension=vs.dimension,
            )
            for vs in response.vector_stats
        ]
        return IndexInfo(
            index_name=response.index_name,
            num_docs=response.num_docs,
            num_segments=response.num_segments,
            schema=response.schema,
            physical_num_docs=response.physical_num_docs,
            num_deleted_docs=response.num_deleted_docs,
            deleted_ratio=response.deleted_ratio,
            candidate_scoring_version=response.candidate_scoring_version,
            binary_retrieval_version=response.binary_retrieval_version,
            unprepared_candidate_fields=list(response.unprepared_candidate_fields),
            vector_stats=vector_stats,
        )

    # =========================================================================
    # Document Indexing
    # =========================================================================

    async def index_documents(
        self,
        index_name: str,
        documents: list[dict[str, Any]],
        timeout: float | None = None,
    ) -> tuple[int, int, list[dict[str, Any]]]:
        """Index multiple documents in batch.

        Args:
            index_name: Name of the index
            documents: List of documents (dicts with field names as keys)

        Returns:
            Tuple of (indexed_count, error_count, errors) where errors is a list
            of dicts with 'index' (0-based position) and 'error' (message) keys.
        """
        self._ensure_connected()

        named_docs = []
        for doc in documents:
            fields = _to_field_entries(doc)
            named_docs.append(pb.NamedDocument(fields=fields))

        request = pb.BatchIndexDocumentsRequest(
            index_name=index_name, documents=named_docs
        )
        response = await self._index_stub.BatchIndexDocuments(
            request, timeout=self._deadline(timeout)
        )
        errors = [{"index": e.index, "error": e.error} for e in response.errors]
        return response.indexed_count, response.error_count, errors

    async def index_document(
        self,
        index_name: str,
        document: dict[str, Any],
        timeout: float | None = None,
    ) -> None:
        """Index a single document.

        Args:
            index_name: Name of the index
            document: Document as dict with field names as keys
            timeout: Per-call deadline in seconds (overrides ``default_timeout``)
        """
        await self.index_documents(index_name, [document], timeout=timeout)

    async def delete_documents(
        self,
        index_name: str,
        primary_keys: list[str],
        timeout: float | None = None,
    ) -> DocumentMutationResult:
        """Stage exact-key deletions of whole documents, including all chunks.

        Missing keys are accepted. Inspect per-item errors; commit publishes
        accepted operations. Do not blindly retry after an uncertain RPC outcome.
        """
        self._ensure_connected()
        if (
            len(primary_keys) > 100_000
            or sum(len(key.encode("utf-8")) for key in primary_keys) > 8 * 1024 * 1024
        ):
            raise ValueError(
                "deletion request exceeds 100000 keys or 8 MiB of key bytes"
            )
        response = await self._index_stub.DeleteDocuments(
            pb.DeleteDocumentsRequest(index_name=index_name, primary_keys=primary_keys),
            timeout=self._deadline(timeout),
        )
        return DocumentMutationResult(
            response.accepted_count,
            [{"index": error.index, "error": error.error} for error in response.errors],
        )

    async def delete_document(
        self,
        index_name: str,
        primary_key: str,
        timeout: float | None = None,
    ) -> None:
        """Stage one deletion; raises if rejected. Call commit to publish."""
        result = await self.delete_documents(index_name, [primary_key], timeout=timeout)
        if result.errors or result.accepted_count != 1:
            raise RuntimeError(
                result.errors[0]["error"]
                if result.errors
                else "deletion was not accepted"
            )

    async def upsert_documents(
        self,
        index_name: str,
        documents: list[dict[str, Any]],
        timeout: float | None = None,
    ) -> DocumentMutationResult:
        """Stage complete replacements, inserting missing keys. No partial patches.

        Each document must contain its primary key. Inspect per-item errors;
        commit publishes the latest accepted replacement for each key,
        including multiple replacements across calls.
        """
        self._ensure_connected()
        if len(documents) > 1_000:
            raise ValueError("upsert request exceeds 1000 documents")
        request = pb.UpsertDocumentsRequest(
            index_name=index_name,
            documents=[
                pb.NamedDocument(fields=_to_field_entries(doc)) for doc in documents
            ],
        )
        limit_mib = 200 if len(documents) == 1 else 32
        if request.ByteSize() > limit_mib * 1024 * 1024:
            raise ValueError(f"upsert request exceeds {limit_mib} MiB encoded bytes")
        response = await self._index_stub.UpsertDocuments(
            request, timeout=self._deadline(timeout)
        )
        return DocumentMutationResult(
            response.accepted_count,
            [{"index": error.index, "error": error.error} for error in response.errors],
        )

    async def upsert_document(
        self,
        index_name: str,
        document: dict[str, Any],
        timeout: float | None = None,
    ) -> None:
        """Stage one complete replacement; raises if rejected. Commit to publish."""
        result = await self.upsert_documents(index_name, [document], timeout=timeout)
        if result.errors or result.accepted_count != 1:
            raise RuntimeError(
                result.errors[0]["error"]
                if result.errors
                else "upsert was not accepted"
            )

    async def index_documents_stream(
        self,
        index_name: str,
        documents: AsyncIterator[dict[str, Any]],
        timeout: float | None = None,
    ) -> tuple[int, list[dict[str, Any]]]:
        """Stream documents for indexing.

        Args:
            index_name: Name of the index
            documents: Async iterator of documents

        Returns:
            Tuple of (indexed_count, errors) where errors is a list of dicts
            with 'index' and 'error' keys.
        """
        self._ensure_connected()

        async def request_iterator():
            async for doc in documents:
                fields = _to_field_entries(doc)
                yield pb.IndexDocumentRequest(index_name=index_name, fields=fields)

        response = await self._index_stub.IndexDocuments(
            request_iterator(), timeout=self._deadline(timeout)
        )
        errors = [{"index": e.index, "error": e.error} for e in response.errors]
        return response.indexed_count, errors

    async def commit(self, index_name: str, timeout: float | None = None) -> int:
        """Commit pending changes.

        Args:
            index_name: Name of the index

        Returns:
            Total number of documents in the index
        """
        self._ensure_connected()
        request = pb.CommitRequest(index_name=index_name)
        response = await self._index_stub.Commit(
            request, timeout=self._deadline(timeout)
        )
        return response.num_docs

    async def force_merge(
        self, index_name: str, timeout: float | None = None, *, compact: bool = False
    ) -> int:
        """Force merge all segments; compact=True physically removes deleted rows.

        Args:
            index_name: Name of the index

        Returns:
            Number of segments after merge
        """
        self._ensure_connected()
        request = pb.ForceMergeRequest(index_name=index_name, compact=compact)
        response = await self._index_stub.ForceMerge(
            request, timeout=self._deadline(timeout)
        )
        return response.num_segments

    async def reorder(self, index_name: str, timeout: float | None = None) -> int:
        """Run configured text reordering and bounded vector maintenance.

        Coalesces binary ANN runs and repairs Seismic nomination fragmentation.
        Sparse maintenance uses pending debt independently of text reorder flags;
        a bounded pass may leave more work for subsequent background passes.

        Args:
            index_name: Name of the index

        Returns:
            Number of segments after reorder
        """
        self._ensure_connected()
        request = pb.ReorderRequest(index_name=index_name)
        response = await self._index_stub.Reorder(
            request, timeout=self._deadline(timeout)
        )
        return response.num_segments

    async def retrain_vector_index(
        self, index_name: str, timeout: float | None = None
    ) -> bool:
        """Retrain vector index centroids/codebooks from current data.

        Resets the trained ANN structures and rebuilds them from scratch.
        Use this when significant new data has been added and you want
        better centroids, or when the vector distribution has changed.

        Args:
            index_name: Name of the index

        Returns:
            True if successful
        """
        self._ensure_connected()
        request = pb.RetrainVectorIndexRequest(index_name=index_name)
        response = await self._index_stub.RetrainVectorIndex(
            request, timeout=self._deadline(timeout)
        )
        return response.success

    # =========================================================================
    # Search
    # =========================================================================

    async def search(
        self,
        index_name: str,
        *,
        query: dict[str, Any],
        limit: int = 10,
        offset: int = 0,
        fields_to_load: list[str] | None = None,
        reranker: dict[str, Any] | None = None,
        candidate_limit: int = 0,
        l1: dict[str, Any] | None = None,
        score_export: dict[str, Any] | None = None,
        include_rrf_scores: bool = False,
        tracing: bool = False,
        time_budget_ms: int = 0,
        ordinal_window: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> SearchResponse:
        """Search for documents.

        ``query`` is a dict with exactly one key matching the proto Query oneof.

        Args:
            index_name: Name of the index
            query: Query dict with one key: "term", "match", "phrase", "boolean",
                "sparse_vector", "dense_vector", "binary_dense_vector",
                "boost", "range", "prefix", "all", or "fusion".
                Fusion (hybrid union of sub-queries, top-level only):
                {"fusion": {"queries": [{"query": {...}, "weight": 1.0}, ...],
                "method": "rrf" | "normalized_weighted_sum",
                "rrf_k": 60}}
            limit: Maximum number of results
            offset: Offset for pagination
            fields_to_load: List of fields to include in results
            reranker: Reranker dict matching proto Reranker message
            candidate_limit: Shared first-stage candidate pool. Zero uses the
                result window; explicit values are capped at 2x that window.
            include_rrf_scores: Add independent RRF scores and per-branch votes
                to fusion hits, preserving the requested ranking. Default false.
            tracing: Preserve every shard's bounded branch nominations, query
                provenance and selected results in response.trace. Default false.
            time_budget_ms: Optional text execution budget. Check response.truncated
                for early termination. Fusion requires zero.
            ordinal_window: Select stored values near the best ordinals with
                fields, top and radius. Windowed fields are lists aligned with
                hit.field_ordinals. Include their names in fields_to_load.

        Returns:
            SearchResponse with hits

        Examples:
            # Term query (exact single token)
            results = await client.search("articles",
                query={"term": {"field": "title", "term": "hello"}})

            # Match query (full-text, tokenized server-side)
            results = await client.search("articles",
                query={"match": {"field": "title", "text": "what is hemoglobin"}})

            # Boolean query
            results = await client.search("articles",
                query={"boolean": {
                    "must": [{"match": {"field": "title", "text": "hello"}}],
                    "should": [{"match": {"field": "body", "text": "world"}}],
                }})

            # Sparse text query (server-side tokenization) with pruning
            results = await client.search("docs",
                query={"sparse_vector": {
                    "field": "embedding",
                    "text": "machine learning",
                    "pruning": 0.5,
                }},
                fields_to_load=["title", "body"])

            # Sparse vector query (pre-computed)
            results = await client.search("docs",
                query={"sparse_vector": {
                    "field": "embedding",
                    "indices": [1, 5, 10],
                    "values": [0.5, 0.3, 0.2],
                }})

            # Dense vector query with reranker
            results = await client.search("docs",
                query={"dense_vector": {
                    "field": "embedding",
                    "vector": [0.1, 0.2, 0.3],
                    "nprobe": 10,
                }},
                reranker={
                    "field": "embedding",
                    "vector": [0.1, 0.2, 0.3],
                },
                limit=50,
                candidate_limit=100,
                fields_to_load=["title"])

        """
        self._ensure_connected()

        pb_query = _build_query(query)
        pb_reranker = _build_reranker(reranker) if reranker else None

        request = pb.SearchRequest(
            index_name=index_name,
            query=pb_query,
            limit=limit,
            offset=offset,
            fields_to_load=fields_to_load or [],
            reranker=pb_reranker,
            candidate_limit=candidate_limit,
            l1=pb.L1Ranking(**l1) if l1 is not None else None,
            include_rrf_scores=include_rrf_scores,
            tracing=tracing,
            time_budget_ms=time_budget_ms,
            ordinal_window=pb.OrdinalWindow(**ordinal_window)
            if ordinal_window is not None
            else None,
            score_export=pb.ScoreExport(**score_export)
            if score_export is not None
            else None,
        )

        response = await self._search_stub.Search(
            request, timeout=self._deadline(timeout)
        )

        expected_l1 = "formula_v1"
        if (
            score_export
            and score_export.get("seed_document_passages")
            and not response.seeded_document_passages
        ):
            raise RuntimeError(
                "Backend did not acknowledge document passage seeding; upgrade the broker and all backends"
            )
        if l1 is not None and response.ranking_method != expected_l1:
            raise RuntimeError(
                f"L1 requires a backend with {expected_l1} ranking semantics; "
                f"received {response.ranking_method!r}"
            )

        if tracing and not response.HasField("trace"):
            raise RuntimeError("Backend omitted requested search trace; upgrade Summa")
        if include_rrf_scores and any(
            not hit.HasField("rrf_score") for hit in response.hits
        ):
            raise RuntimeError(
                "Backend omitted requested RRF diagnostics; upgrade Summa"
            )

        hits = [
            SearchHit(
                address=DocAddress(
                    segment_id=hit.address.segment_id,
                    doc_id=hit.address.doc_id,
                ),
                score=hit.score,
                rrf_score=hit.rrf_score if hit.HasField("rrf_score") else None,
                rrf_contributions=[
                    RrfContribution(
                        query_index=vote.query_index,
                        query_name=vote.query_name,
                        rank=vote.rank,
                        score=vote.score,
                        ordinal=vote.ordinal if vote.HasField("ordinal") else None,
                    )
                    for vote in hit.rrf_contributions
                ],
                fields={k: _from_field_value_list(v) for k, v in hit.fields.items()},
                field_ordinals={
                    k: list(v.ordinals) for k, v in hit.fields.items() if v.ordinals
                },
                candidate_scores=CandidateScores(
                    document=dict(hit.candidate_scores.document),
                    passages=[
                        PassageScores(
                            ordinal=row.ordinal,
                            scores=dict(row.scores),
                            l1_score=row.l1_score if row.HasField("l1_score") else None,
                        )
                        for row in hit.candidate_scores.passages
                    ],
                    scored_passages=hit.candidate_scores.scored_passages,
                )
                if hit.HasField("candidate_scores")
                else None,
                ordinal_scores=[
                    OrdinalScore(ordinal=os.ordinal, score=os.score)
                    for os in hit.ordinal_scores
                ],
            )
            for hit in response.hits
        ]

        timings = None
        if response.HasField("timings"):
            t = response.timings
            timings = SearchTimings(
                search_us=t.search_us,
                rerank_us=t.rerank_us,
                load_us=t.load_us,
                total_us=t.total_us,
                candidate_scoring_us=t.candidate_scoring_us,
            )

        return SearchResponse(
            hits=hits,
            total_hits=response.total_hits,
            trace=_from_search_trace(response.trace)
            if response.HasField("trace")
            else None,
            took_ms=response.took_ms,
            timings=timings,
            ranking_method=response.ranking_method,
            seeded_document_passages=response.seeded_document_passages,
            truncated=response.truncated,
            missing_partitions=response.missing_partitions,
            fusion_candidates=[
                FusionCandidateList(
                    query_index=branch.query_index,
                    candidates=[
                        FusionCandidate(
                            address=DocAddress(
                                segment_id=hit.address.segment_id,
                                doc_id=hit.address.doc_id,
                            ),
                            score=hit.score,
                            ordinal_scores=[
                                OrdinalScore(ordinal=score.ordinal, score=score.score)
                                for score in hit.ordinal_scores
                            ],
                        )
                        for hit in branch.candidates
                    ],
                )
                for branch in response.fusion_candidates
            ],
        )

    async def get_document(
        self,
        index_name: str,
        address: DocAddress,
        timeout: float | None = None,
    ) -> Document | None:
        """Get a document by address.

        Args:
            index_name: Name of the index
            address: DocAddress from a SearchHit

        Returns:
            Document or None if not found
        """
        self._ensure_connected()
        request = pb.GetDocumentRequest(
            index_name=index_name,
            address=pb.DocAddress(segment_id=address.segment_id, doc_id=address.doc_id),
        )
        try:
            response = await self._search_stub.GetDocument(
                request, timeout=self._deadline(timeout)
            )
            fields = {k: _from_field_value_list(v) for k, v in response.fields.items()}
            return Document(fields=fields)
        except grpc.RpcError as e:
            if e.code() == grpc.StatusCode.NOT_FOUND:
                return None
            raise


# =============================================================================
# Helper functions
# =============================================================================


def _is_sparse_vector(value: list) -> bool:
    """Check if list is a sparse vector: list of (int, float) pairs."""
    if not value:
        return False
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return False
        idx, val = item
        if not isinstance(idx, int) or not isinstance(val, (int, float)):
            return False
    return True


def _is_multi_sparse_vector(value: list) -> bool:
    """Check if list is a multi-value sparse vector: list of sparse vectors."""
    if not value:
        return False
    # All items must be lists and each must be a valid sparse vector
    if not all(isinstance(item, list) for item in value):
        return False
    return all(_is_sparse_vector(item) for item in value)


def _is_dense_vector(value: list) -> bool:
    """Check if list is a dense vector: flat list of numeric values."""
    if not value:
        return False
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)


def _is_multi_dense_vector(value: list) -> bool:
    """Check if list is a multi-value dense vector: list of dense vectors."""
    if not value:
        return False
    # All items must be lists and each must be a valid dense vector
    if not all(isinstance(item, list) for item in value):
        return False
    return all(_is_dense_vector(item) for item in value)


def _sparse_vector_to_proto(value: list) -> pb.SparseVector:
    """Build the protobuf representation used by fields and queries."""
    return pb.SparseVector(
        indices=[int(item[0]) for item in value],
        values=[float(item[1]) for item in value],
    )


def _dense_vector_to_proto(value: list) -> pb.DenseVector:
    """Build a dense protobuf vector with normalized float values."""
    return pb.DenseVector(values=[float(item) for item in value])


def _to_field_entries(doc: dict[str, Any]) -> list[pb.FieldEntry]:
    """Convert document dict to list of FieldEntry for multi-value field support.

    Multi-value fields (list of sparse vectors or list of dense vectors) are
    expanded into multiple FieldEntry with the same name.
    """
    entries = []
    for name, value in doc.items():
        if isinstance(value, list):
            # Check for multi-value sparse vectors: [[(idx, val), ...], ...]
            if _is_multi_sparse_vector(value):
                for sv in value:
                    fv = pb.FieldValue(sparse_vector=_sparse_vector_to_proto(sv))
                    entries.append(pb.FieldEntry(name=name, value=fv))
                continue
            # Check for multi-value dense vectors: [[f1, f2, ...], ...]
            if _is_multi_dense_vector(value):
                for dv in value:
                    fv = pb.FieldValue(dense_vector=_dense_vector_to_proto(dv))
                    entries.append(pb.FieldEntry(name=name, value=fv))
                continue
            # Single sparse vector: [(idx, val), ...]
            if _is_sparse_vector(value):
                fv = pb.FieldValue(sparse_vector=_sparse_vector_to_proto(value))
                entries.append(pb.FieldEntry(name=name, value=fv))
                continue
            # Single dense vector: [f1, f2, ...]
            if _is_dense_vector(value):
                fv = pb.FieldValue(dense_vector=_dense_vector_to_proto(value))
                entries.append(pb.FieldEntry(name=name, value=fv))
                continue
            # Multi-value plain field: ["val1", "val2", ...] -> separate entries
            for item in value:
                entries.append(pb.FieldEntry(name=name, value=_to_field_value(item)))
            continue
        # Single value - use standard conversion
        entries.append(pb.FieldEntry(name=name, value=_to_field_value(value)))
    return entries


def _to_field_value(value: Any) -> pb.FieldValue:
    """Convert Python value to protobuf FieldValue.

    Special handling for vector types:
    - list[(int, float)] -> SparseVector (list of (index, value) tuples)
    - list[float] -> DenseVector (flat list of numeric values)
    - Other lists/dicts -> JSON
    """
    if isinstance(value, str):
        return pb.FieldValue(text=value)
    elif isinstance(value, bool):
        return pb.FieldValue(u64=1 if value else 0)
    elif isinstance(value, int):
        if value >= 0:
            return pb.FieldValue(u64=value)
        else:
            return pb.FieldValue(i64=value)
    elif isinstance(value, float):
        return pb.FieldValue(f64=value)
    elif isinstance(value, bytes):
        return pb.FieldValue(bytes_value=value)
    elif isinstance(value, dict):
        # Dicts are always JSON
        return pb.FieldValue(json_value=json.dumps(value))
    elif isinstance(value, list):
        # Check if it's a sparse vector: list of (index, value) pairs
        if _is_sparse_vector(value):
            return pb.FieldValue(sparse_vector=_sparse_vector_to_proto(value))
        # Check if it's a dense vector: flat list of numeric values
        if _is_dense_vector(value):
            return pb.FieldValue(dense_vector=_dense_vector_to_proto(value))
        # Otherwise treat as JSON
        return pb.FieldValue(json_value=json.dumps(value))
    else:
        return pb.FieldValue(text=str(value))


def _from_field_value(fv: pb.FieldValue) -> Any:
    """Convert protobuf FieldValue to Python value."""
    which = fv.WhichOneof("value")
    if which == "text":
        return fv.text
    elif which == "u64":
        return fv.u64
    elif which == "i64":
        return fv.i64
    elif which == "f64":
        return fv.f64
    elif which == "bytes_value":
        return fv.bytes_value
    elif which == "json_value":
        return json.loads(fv.json_value)
    elif which == "sparse_vector":
        return {
            "indices": list(fv.sparse_vector.indices),
            "values": list(fv.sparse_vector.values),
        }
    elif which == "dense_vector":
        return list(fv.dense_vector.values)
    elif which == "binary_dense_vector":
        return bytes(fv.binary_dense_vector)
    return None


def _from_field_value_list(fvl: pb.FieldValueList) -> Any:
    """Convert protobuf FieldValueList to Python value.

    Windowed values stay in a list aligned with their ordinals. Other
    single-value fields are unwrapped to a scalar.
    """
    values = [_from_field_value(v) for v in fvl.values]
    if len(values) == 1 and not fvl.ordinals:
        return values[0]
    return values


_COMBINER_MAP: dict[str, int] = {
    "log_sum_exp": 0,
    "max": 1,
    "avg": 2,
    "sum": 3,
    "weighted_top_k": 4,
}


def _combiner_to_proto(combiner: str | None) -> int:
    """Convert combiner string to proto MultiValueCombiner enum value."""
    if combiner is None:
        return 0  # LOG_SUM_EXP default
    return _COMBINER_MAP.get(combiner.lower(), 0)


def _build_query(q: dict[str, Any]) -> pb.Query:
    """Recursively convert a Query dict to protobuf Query.

    The dict must have exactly one key matching the proto Query oneof:
    "term", "match", "phrase", "boolean", "sparse_vector", "dense_vector",
    "binary_dense_vector", "boost", "range", "prefix", "all", or "fusion".
    """
    if "term" in q:
        t = q["term"]
        return pb.Query(
            term=pb.TermQuery(
                field=t["field"],
                term=t["term"],
                tokenizer_hint=t.get("tokenizer_hint", ""),
            )
        )

    if "match" in q:
        m = q["match"]
        return pb.Query(
            match=pb.MatchQuery(
                field=m["field"],
                text=m["text"],
                tokenizer_hint=m.get("tokenizer_hint", ""),
                max_terms=m.get("max_terms", 0),
                heap_factor=m.get("heap_factor", 0.0),
                proximity_weight=m.get("proximity_weight", 0.0),
                proximity_window=m.get("proximity_window", 0),
            )
        )

    if "phrase" in q:
        p = q["phrase"]
        return pb.Query(
            phrase=pb.PhraseQuery(
                field=p["field"],
                text=p["text"],
                slop=p.get("slop", 0),
                tokenizer_hint=p.get("tokenizer_hint", ""),
            )
        )

    if "boolean" in q:
        b = q["boolean"]
        return pb.Query(
            boolean=pb.BooleanQuery(
                must=[_build_query(sq) for sq in b.get("must", [])],
                should=[_build_query(sq) for sq in b.get("should", [])],
                must_not=[_build_query(sq) for sq in b.get("must_not", [])],
            )
        )

    if "sparse_vector" in q:
        sv = q["sparse_vector"]
        sparse_vector = {
            "field": sv["field"],
            "indices": sv.get("indices", []),
            "values": sv.get("values", []),
            "text": sv.get("text", ""),
            "combiner": _combiner_to_proto(sv.get("combiner")),
            "heap_factor": sv.get("heap_factor", 0),
            "combiner_temperature": sv.get("combiner_temperature", 0),
            "combiner_top_k": sv.get("combiner_top_k", 0),
            "combiner_decay": sv.get("combiner_decay", 0),
            "weight_threshold": sv.get("weight_threshold", 0),
            "max_query_dims": sv.get("max_query_dims", 0),
            "pruning": sv.get("pruning", 0),
        }
        for option in ("lsp_gamma", "seismic_cut", "seismic_factor", "exhaustive"):
            if option in sv:
                sparse_vector[option] = sv[option]
        return pb.Query(sparse_vector=pb.SparseVectorQuery(**sparse_vector))

    if "dense_vector" in q:
        dv = q["dense_vector"]
        return pb.Query(
            dense_vector=pb.DenseVectorQuery(
                field=dv["field"],
                vector=dv["vector"],
                nprobe=dv.get("nprobe", 0),
                combiner=_combiner_to_proto(dv.get("combiner")),
                combiner_temperature=dv.get("combiner_temperature", 0),
                combiner_top_k=dv.get("combiner_top_k", 0),
                combiner_decay=dv.get("combiner_decay", 0),
            )
        )

    if "max_sim" in q:
        late = q["max_sim"]
        return pb.Query(
            max_sim=pb.MaxSimQuery(field=late["field"], vectors=late["vectors"])
        )

    if "binary_dense_vector" in q:
        bv = q["binary_dense_vector"]
        return pb.Query(
            binary_dense_vector=pb.BinaryDenseVectorQuery(
                field=bv["field"],
                vector=bv["vector"],
                combiner=_combiner_to_proto(bv.get("combiner")),
                combiner_temperature=bv.get("combiner_temperature", 0),
                combiner_top_k=bv.get("combiner_top_k", 0),
                combiner_decay=bv.get("combiner_decay", 0),
                nprobe=bv.get("nprobe", 0),
                prefix_rerank=bv.get("prefix_rerank", 0),
                max_ordinals_per_doc=bv.get("max_ordinals_per_doc", 0),
            )
        )

    if "boost" in q:
        bq = q["boost"]
        return pb.Query(
            boost=pb.BoostQuery(
                query=_build_query(bq["query"]),
                boost=bq["boost"],
            )
        )

    if "range" in q:
        rq = q["range"]
        kwargs: dict[str, Any] = {"field": rq["field"]}
        if "min_u64" in rq:
            kwargs["min_u64"] = int(rq["min_u64"])
        if "max_u64" in rq:
            kwargs["max_u64"] = int(rq["max_u64"])
        if "min_i64" in rq:
            kwargs["min_i64"] = int(rq["min_i64"])
        if "max_i64" in rq:
            kwargs["max_i64"] = int(rq["max_i64"])
        if "min_f64" in rq:
            kwargs["min_f64"] = float(rq["min_f64"])
        if "max_f64" in rq:
            kwargs["max_f64"] = float(rq["max_f64"])
        return pb.Query(range=pb.RangeQuery(**kwargs))

    if "prefix" in q:
        p = q["prefix"]
        return pb.Query(prefix=pb.PrefixQuery(field=p["field"], prefix=p["prefix"]))

    if "all" in q:
        return pb.Query(all=pb.AllQuery())

    if "fusion" in q:
        f = q["fusion"]
        method = f.get("method", "rrf")
        if method == "rrf":
            pb_method = pb.FusionMethod.FUSION_RRF
        elif method == "candidates":
            pb_method = pb.FusionMethod.FUSION_CANDIDATES
        elif method == "normalized_weighted_sum":
            pb_method = pb.FusionMethod.FUSION_NORMALIZED_WEIGHTED_SUM
        else:
            raise ValueError(
                f"Unknown fusion method {method!r}: "
                "expected 'rrf', 'normalized_weighted_sum' or 'candidates'"
            )
        return pb.Query(
            fusion=pb.FusionQuery(
                queries=[
                    pb.WeightedQuery(
                        query=_build_query(wq["query"]),
                        weight=wq.get("weight", 0.0 if wq.get("name") else 1.0),
                        name=wq.get("name", ""),
                        scope={
                            None: pb.SCORE_SCOPE_UNSPECIFIED,
                            "document": pb.SCORE_SCOPE_DOCUMENT,
                            "chunk": pb.SCORE_SCOPE_CHUNK,
                        }[wq.get("scope")],
                        score_only=wq.get("score_only", False),
                        score_depth=wq.get("score_depth", 0),
                    )
                    for wq in f["queries"]
                ],
                filters=[_build_query(q) for q in f.get("filters", [])],
                candidate_depth=f.get("candidate_depth", 0),
                method=pb_method,
                rrf_k=f.get("rrf_k", 0),
                # Chunk combiner; unset -> MAX server-side (chunk-level fusion)
                combiner=_combiner_to_proto(f.get("combiner")),
            )
        )

    # No recognized query key found
    valid_keys = [
        "term",
        "match",
        "boolean",
        "sparse_vector",
        "dense_vector",
        "binary_dense_vector",
        "max_sim",
        "boost",
        "range",
        "prefix",
        "all",
        "fusion",
    ]
    raise ValueError(
        f"Unrecognized query key(s): {set(q.keys()) - set(valid_keys)}. "
        f"Valid keys: {valid_keys}"
    )


def _build_reranker(r: dict[str, Any]) -> pb.Reranker:
    """Convert a Reranker dict to protobuf Reranker."""
    return pb.Reranker(
        field=r["field"],
        vector=r.get("vector", []),
        combiner=_combiner_to_proto(r.get("combiner")),
        combiner_temperature=r.get("combiner_temperature", 0),
        combiner_top_k=r.get("combiner_top_k", 0),
        combiner_decay=r.get("combiner_decay", 0),
        matryoshka_dims=r.get("matryoshka_dims", 0),
        binary_vector=r.get("binary_vector", b""),
        rrf_k=r.get("rrf_k", 0),
        maxsim_vectors=r.get("maxsim_vectors", []),
    )


def _from_trace_candidate(candidate: pb.FusionCandidate) -> FusionCandidate:
    return FusionCandidate(
        address=DocAddress(candidate.address.segment_id, candidate.address.doc_id),
        score=candidate.score,
        ordinal_scores=[
            OrdinalScore(row.ordinal, row.score) for row in candidate.ordinal_scores
        ],
    )


def _from_search_trace(trace: pb.SearchTrace) -> SearchTrace:
    return SearchTrace(
        shards=[
            ShardSearchTrace(
                shard_id=shard.shard_id,
                backend_id=shard.backend_id,
                index_name=shard.index_name,
                ranking_method=shard.ranking_method,
                truncated=shard.truncated,
                filters=[
                    MessageToDict(query, preserving_proto_field_name=True)
                    for query in shard.filters
                ],
                selected=[
                    _from_trace_candidate(candidate) for candidate in shard.selected
                ],
                queries=[
                    QueryTrace(
                        query_index=branch.query_index,
                        query_name=branch.query_name,
                        query=MessageToDict(
                            branch.query, preserving_proto_field_name=True
                        ),
                        scope=branch.scope,
                        score_only=branch.score_only,
                        candidate_depth=branch.candidate_depth,
                        total_seen=branch.total_seen,
                        candidates=[
                            _from_trace_candidate(candidate)
                            for candidate in branch.candidates
                        ],
                    )
                    for branch in shard.queries
                ],
            )
            for shard in trace.shards
        ]
    )
