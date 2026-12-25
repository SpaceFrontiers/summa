"""Fast unit coverage for client-side protobuf conversion and delegation."""

from importlib.metadata import version
from unittest.mock import AsyncMock

import pytest
from summa_client_python import SummaClient, __version__
from summa_client_python.client import (
    _build_query,
    _from_field_value_list,
    _to_field_entries,
)
from summa_client_python.summa_pb2 import FieldValue, FieldValueList


def test_binary_retrieval_controls_survive_protobuf_roundtrip():
    from summa_client_python.summa_pb2 import Query

    query = _build_query(
        {
            "binary_dense_vector": {
                "field": "body",
                "vector": b"\xff",
                "nprobe": 256,
                "prefix_rerank": 4000,
                "max_ordinals_per_doc": 3,
            }
        }
    )
    parsed = Query.FromString(query.SerializeToString()).binary_dense_vector
    assert (parsed.nprobe, parsed.prefix_rerank, parsed.max_ordinals_per_doc) == (
        256,
        4000,
        3,
    )


def test_runtime_version_comes_from_distribution_metadata():
    assert __version__ == version("summa-client-python")


def test_field_entries_preserve_multi_value_and_vector_shapes():
    entries = _to_field_entries(
        {
            "tags": ["rust", "search"],
            "sparse": [[(1, 0.5)], [(2, 0.25)]],
            "dense": [[1, 2.5], [3.0, 4]],
        }
    )

    by_name = {
        name: [entry.value for entry in entries if entry.name == name]
        for name in ("tags", "sparse", "dense")
    }
    assert [value.text for value in by_name["tags"]] == ["rust", "search"]
    assert [
        (list(value.sparse_vector.indices), list(value.sparse_vector.values))
        for value in by_name["sparse"]
    ] == [([1], [0.5]), ([2], [0.25])]
    assert list(by_name["dense"][0].dense_vector.values) == pytest.approx([1.0, 2.5])
    assert list(by_name["dense"][1].dense_vector.values) == pytest.approx([3.0, 4.0])


def test_field_value_lists_keep_scalar_unwrapping_contract():
    assert _from_field_value_list(FieldValueList(values=[])) == []
    assert (
        _from_field_value_list(FieldValueList(values=[FieldValue(text="one")])) == "one"
    )
    assert _from_field_value_list(
        FieldValueList(values=[FieldValue(text="one"), FieldValue(text="two")])
    ) == ["one", "two"]


def test_query_builder_preserves_recursive_fusion_options():
    query = _build_query(
        {
            "fusion": {
                "method": "normalized_weighted_sum",
                "rrf_k": 42,
                "combiner": "max",
                "queries": [
                    {
                        "query": {
                            "boolean": {
                                "must": [
                                    {
                                        "match": {
                                            "field": "title",
                                            "text": "search engine",
                                            "max_terms": 1,
                                            "heap_factor": 0.75,
                                            "proximity_weight": 2,
                                            "proximity_window": 4,
                                        }
                                    }
                                ]
                            }
                        },
                        "weight": 0.75,
                    },
                    {"query": {"all": {}}},
                ],
            }
        }
    )

    assert query.WhichOneof("query") == "fusion"
    assert query.fusion.rrf_k == 42
    assert query.fusion.queries[0].weight == pytest.approx(0.75)
    match = query.fusion.queries[0].query.boolean.must[0].match
    assert (match.max_terms, match.heap_factor) == (1, 0.75)
    assert (match.proximity_weight, match.proximity_window) == (2, 4)


@pytest.mark.asyncio
async def test_search_forwards_budget_and_preserves_windowed_ordinals():
    from summa_client_python import summa_pb2 as pb

    client = SummaClient()
    client._ensure_connected = lambda: None
    client._search_stub = AsyncMock()
    client._search_stub.Search.return_value = pb.SearchResponse(
        hits=[
            pb.SearchHit(
                fields={
                    "span": FieldValueList(
                        values=[FieldValue(text="one")], ordinals=[1]
                    ),
                    "title": FieldValueList(values=[FieldValue(text="book")]),
                }
            )
        ],
        truncated=True,
        missing_partitions=1,
    )
    result = await client.search(
        "docs",
        query={"match": {"field": "body", "text": "needle"}},
        fields_to_load=["span", "title"],
        time_budget_ms=25,
        ordinal_window={"fields": ["span"], "top": 1, "radius": 0},
    )
    sent = client._search_stub.Search.call_args.args[0]
    assert sent.time_budget_ms == 25
    assert sent.ordinal_window == pb.OrdinalWindow(fields=["span"], top=1)
    assert result.hits[0].fields == {"span": ["one"], "title": "book"}
    assert result.hits[0].field_ordinals == {"span": [1]}
    assert result.truncated and result.missing_partitions == 1


def test_sparse_query_preserves_optional_exhaustive_presence():
    unset = _build_query({"sparse_vector": {"field": "embedding"}})
    assert not unset.sparse_vector.HasField("exhaustive")

    exhaustive = _build_query(
        {"sparse_vector": {"field": "embedding", "exhaustive": False}}
    )
    assert exhaustive.sparse_vector.HasField("exhaustive")
    assert exhaustive.sparse_vector.exhaustive is False


@pytest.mark.asyncio
async def test_index_document_delegates_timeout_to_batch_path():
    client = SummaClient(default_timeout=5)
    client.index_documents = AsyncMock(return_value=(1, 0, []))

    await client.index_document("articles", {"title": "Summa"}, timeout=0.25)

    client.index_documents.assert_awaited_once_with(
        "articles", [{"title": "Summa"}], timeout=0.25
    )


@pytest.mark.asyncio
async def test_named_l1_roundtrip_preserves_zero_negative_missing_and_scope():
    from summa_client_python import summa_pb2 as pb

    client = SummaClient("localhost:50051")
    client._ensure_connected = lambda: None
    client._search_stub = AsyncMock()
    client._search_stub.Search.return_value = pb.SearchResponse(
        ranking_method="formula_v1",
        hits=[
            pb.SearchHit(
                score=-0.25,
                candidate_scores=pb.CandidateScores(
                    document={"title": 0.0},
                    passages=[
                        pb.PassageScores(
                            ordinal=7, scores={"dense": -0.5}, l1_score=-0.25
                        )
                    ],
                    scored_passages=1,
                ),
            )
        ],
    )
    result = await client.search(
        "docs",
        query={
            "fusion": {
                "queries": [
                    {
                        "name": "dense",
                        "scope": "chunk",
                        "query": {"dense_vector": {"field": "dense", "vector": [1.0]}},
                    },
                    {
                        "name": "title",
                        "scope": "document",
                        "score_only": True,
                        "query": {"match": {"field": "title", "text": "hemoglobin"}},
                    },
                    {
                        "name": "late",
                        "scope": "document",
                        "score_only": True,
                        "score_depth": 5,
                        "query": {"max_sim": {"field": "late", "vectors": [1.0, 0.5]}},
                    },
                ],
                "candidate_depth": 2,
                "filters": [{"phrase": {"field": "body", "text": "red blood cells"}}],
            }
        },
        l1={
            "formula": "0.5 * dense",
            "backfill": False,
            "missing_values": {"dense": -0.75},
        },
        score_export={},
    )
    sent = client._search_stub.Search.call_args.args[0]
    assert sent.query.fusion.queries[0].weight == 0.0
    assert sent.query.fusion.queries[0].scope == pb.SCORE_SCOPE_CHUNK
    assert sent.query.fusion.queries[1].score_only
    assert sent.query.fusion.queries[1].score_depth == 0
    late = sent.query.fusion.queries[2]
    assert late.score_depth == 5
    assert late.query.max_sim.field == "late"
    assert list(late.query.max_sim.vectors) == [1.0, 0.5]
    assert sent.query.fusion.candidate_depth == 2
    assert sent.query.fusion.filters[0].phrase.text == "red blood cells"
    assert sent.l1.formula == "0.5 * dense"
    assert sent.l1.HasField("backfill")
    assert not sent.l1.backfill
    assert sent.l1.missing_values["dense"] == -0.75
    assert sent.HasField("score_export")
    assert result.ranking_method == "formula_v1"
    raw = result.hits[0].candidate_scores
    assert raw.document == {"title": 0.0}
    assert raw.passages[0].scores == {"dense": -0.5}
    assert raw.passages[0].l1_score == -0.25


@pytest.mark.asyncio
async def test_candidate_export_roundtrip_preserves_branch_identity_and_negative_passage_score():
    from summa_client_python import summa_pb2 as pb

    client = SummaClient("localhost:50051")
    client._ensure_connected = lambda: None
    client._search_stub = AsyncMock()
    client._search_stub.Search.return_value = pb.SearchResponse(
        ranking_method="fusion_candidates_v1",
        fusion_candidates=[
            pb.FusionCandidateList(
                query_index=0,
                candidates=[
                    pb.FusionCandidate(
                        address=pb.DocAddress(segment_id="abc", doc_id=2),
                        score=-0.5,
                        ordinal_scores=[pb.OrdinalScore(ordinal=7, score=-0.25)],
                    )
                ],
            )
        ],
    )
    result = await client.search(
        "docs",
        query={
            "fusion": {
                "method": "candidates",
                "candidate_depth": 12,
                "queries": [
                    {"query": {"match": {"field": "body", "text": "hemoglobin"}}}
                ],
            }
        },
    )
    sent = client._search_stub.Search.call_args.args[0]
    assert sent.query.fusion.method == pb.FUSION_CANDIDATES
    branch = result.fusion_candidates[0]
    assert branch.query_index == 0
    assert branch.candidates[0].address.segment_id == "abc"
    assert branch.candidates[0].score == -0.5
    assert branch.candidates[0].ordinal_scores[0].ordinal == 7
    assert branch.candidates[0].ordinal_scores[0].score == -0.25


@pytest.mark.asyncio
async def test_formula_request_rejects_a_backend_with_legacy_ranking_semantics():
    from summa_client_python import summa_pb2 as pb

    client = SummaClient("localhost:50051")
    client._ensure_connected = lambda: None
    client._search_stub = AsyncMock()
    client._search_stub.Search.return_value = pb.SearchResponse(
        ranking_method="linear_v1"
    )
    with pytest.raises(RuntimeError, match="formula_v1"):
        await client.search("docs", query={"all": {}}, l1={"formula": "dense"})


@pytest.mark.asyncio
async def test_rrf_and_trace_roundtrip_preserves_zero_presence_and_discarded_candidates():
    from summa_client_python import summa_pb2 as pb

    client = SummaClient()
    client._ensure_connected = lambda: None
    client._search_stub = AsyncMock()
    wire = pb.SearchResponse(
        hits=[
            pb.SearchHit(
                score=-3,
                rrf_score=0,
                rrf_contributions=[
                    pb.RrfContribution(
                        query_index=0, query_name="title", rank=1, score=0
                    ),
                    pb.RrfContribution(
                        query_index=1, query_name="body", rank=2, score=0, ordinal=0
                    ),
                ],
            )
        ],
        trace=pb.SearchTrace(
            shards=[
                pb.ShardSearchTrace(
                    shard_id="s",
                    backend_id="b",
                    queries=[
                        pb.QueryTrace(
                            query_name="body",
                            query=pb.Query(
                                term=pb.TermQuery(field="body", term="rust")
                            ),
                            candidate_depth=2,
                            total_seen=100,
                            candidates=[
                                pb.FusionCandidate(
                                    address=pb.DocAddress(segment_id="abc", doc_id=9),
                                    score=-0.5,
                                )
                            ],
                        )
                    ],
                    filters=[pb.Query(all=pb.AllQuery())],
                )
            ]
        ),
    )
    client._search_stub.Search.return_value = pb.SearchResponse.FromString(
        wire.SerializeToString()
    )
    result = await client.search(
        "docs", query={"all": {}}, include_rrf_scores=True, tracing=True
    )
    sent = client._search_stub.Search.call_args.args[0]
    assert sent.include_rrf_scores and sent.tracing
    hit = result.hits[0]
    assert hit.score == -3 and hit.rrf_score == 0
    assert [v.ordinal for v in hit.rrf_contributions] == [None, 0]
    shard = result.trace.shards[0]
    assert (shard.shard_id, shard.backend_id) == ("s", "b")
    assert shard.queries[0].query == {"term": {"field": "body", "term": "rust"}}
    assert shard.queries[0].candidates[0].address.doc_id == 9
    assert shard.queries[0].total_seen == 100
    assert shard.filters == [{"all": {}}]

    client._search_stub.Search.return_value = pb.SearchResponse(hits=[pb.SearchHit()])
    plain = await client.search("docs", query={"all": {}})
    sent = client._search_stub.Search.call_args.args[0]
    assert not sent.include_rrf_scores and not sent.tracing
    assert plain.trace is None and plain.hits[0].rrf_score is None
    assert plain.hits[0].rrf_contributions == []
    with pytest.raises(RuntimeError, match="trace"):
        await client.search("docs", query={"all": {}}, tracing=True)
    with pytest.raises(RuntimeError, match="RRF"):
        await client.search("docs", query={"all": {}}, include_rrf_scores=True)


@pytest.mark.asyncio
async def test_symbolic_formula_roundtrips_and_legacy_coefficients_are_rejected():
    from summa_client_python import summa_pb2 as pb

    client = SummaClient()
    client._ensure_connected = lambda: None
    client._search_stub = AsyncMock()
    client._search_stub.Search.return_value = pb.SearchResponse(
        ranking_method="formula_v1"
    )
    formula = "log1p(title) - 1000 * rrf"
    await client.search("docs", query={"all": {}}, l1={"formula": formula})
    sent = client._search_stub.Search.call_args.args[0]
    copy = pb.SearchRequest.FromString(sent.SerializeToString())
    assert copy.l1.formula == formula
    for legacy in ["weights", "bias", "transforms", "rrf_weight"]:
        with pytest.raises((ValueError, TypeError)):
            await client.search("docs", query={"all": {}}, l1={legacy: {}})
    client._search_stub.Search.return_value = pb.SearchResponse(
        ranking_method="linear_v2"
    )
    with pytest.raises(RuntimeError, match="formula_v1"):
        await client.search("docs", query={"all": {}}, l1={"formula": formula})


@pytest.mark.asyncio
async def test_document_passage_seeding_requires_a_backend_acknowledgment():
    from summa_client_python import summa_pb2 as pb

    client = SummaClient()
    client._ensure_connected = lambda: None
    client._search_stub = AsyncMock()
    client._search_stub.Search.return_value = pb.SearchResponse(
        seeded_document_passages=True
    )
    result = await client.search(
        "docs", query={"all": {}}, score_export={"seed_document_passages": True}
    )
    sent = client._search_stub.Search.call_args.args[0]
    copy = pb.SearchRequest.FromString(sent.SerializeToString())
    assert copy.score_export.seed_document_passages
    assert not copy.score_export.all_passages
    assert result.seeded_document_passages
    client._search_stub.Search.return_value = pb.SearchResponse()
    with pytest.raises(RuntimeError, match="acknowledge document passage seeding"):
        await client.search(
            "docs", query={"all": {}}, score_export={"seed_document_passages": True}
        )
    await client.search("docs", query={"all": {}}, score_export={})


@pytest.mark.asyncio
async def test_compaction_is_opt_in_and_deleted_statistics_are_exposed():
    from summa_client_python import summa_pb2 as pb

    client = SummaClient()
    client._ensure_connected = lambda: None
    client._index_stub = AsyncMock()
    client._index_stub.ForceMerge.return_value = pb.ForceMergeResponse(num_segments=1)
    await client.force_merge("test", timeout=2)
    assert not client._index_stub.ForceMerge.call_args.args[0].compact
    await client.force_merge("test", compact=True)
    request = client._index_stub.ForceMerge.call_args.args[0]
    assert pb.ForceMergeRequest.FromString(request.SerializeToString()).compact
    client._search_stub = AsyncMock()
    client._search_stub.GetIndexInfo.return_value = pb.GetIndexInfoResponse(
        num_docs=3, physical_num_docs=4, num_deleted_docs=1, deleted_ratio=0.25
    )
    info = await client.get_index_info("test")
    assert (info.num_docs, info.physical_num_docs, info.num_deleted_docs) == (3, 4, 1)
    assert info.deleted_ratio == 0.25


@pytest.mark.asyncio
async def test_mutations_preserve_keys_chunks_errors_deadlines_and_explicit_commit():
    from summa_client_python import summa_pb2 as pb

    client = SummaClient(default_timeout=5)
    client._ensure_connected = lambda: None
    client._index_stub = AsyncMock()
    client._index_stub.DeleteDocuments.return_value = pb.DocumentMutationResponse(
        accepted_count=2, errors=[pb.DocumentError(index=1, error="invalid key")]
    )
    result = await client.delete_documents("docs", ["Á", "", "missing"], timeout=0.25)
    assert result.accepted_count == 2
    assert result.errors == [{"index": 1, "error": "invalid key"}]
    call = client._index_stub.DeleteDocuments.call_args
    assert list(call.args[0].primary_keys) == ["Á", "", "missing"]
    assert call.kwargs["timeout"] == 0.25
    client._index_stub.UpsertDocuments.return_value = pb.DocumentMutationResponse(
        accepted_count=1
    )
    await client.upsert_document("docs", {"id": "Á", "body": ["one", "two"]})
    call = client._index_stub.UpsertDocuments.call_args
    assert [
        (entry.name, entry.value.text) for entry in call.args[0].documents[0].fields
    ] == [("id", "Á"), ("body", "one"), ("body", "two")]
    assert call.kwargs["timeout"] == 5
    client._index_stub.Commit.assert_not_called()
    client._index_stub.UpsertDocuments.return_value = pb.DocumentMutationResponse(
        errors=[pb.DocumentError(index=0, error="pending insertion")]
    )
    with pytest.raises(RuntimeError, match="pending insertion"):
        await client.upsert_document("docs", {"id": "Á"})
    client._index_stub.DeleteDocuments.return_value = pb.DocumentMutationResponse(
        errors=[pb.DocumentError(index=0, error="invalid key")]
    )
    with pytest.raises(RuntimeError, match="invalid key"):
        await client.delete_document("docs", "")
    with pytest.raises(ValueError, match="1000 documents"):
        await client.upsert_documents("docs", [{}] * 1001)


def test_sparse_backend_controls_preserve_omission_and_explicit_zero_on_wire():
    from summa_client_python import summa_pb2 as pb

    omitted = _build_query({"sparse_vector": {"field": "sparse"}}).sparse_vector
    assert omitted.heap_factor == 0
    for option in ("lsp_gamma", "seismic_cut", "seismic_factor", "exhaustive"):
        assert not omitted.HasField(option)

    query = _build_query(
        {
            "sparse_vector": {
                "field": "sparse",
                "indices": [1],
                "values": [2.0],
                "heap_factor": 0.8,
                "lsp_gamma": 0,
                "seismic_cut": 10,
                "seismic_factor": 0.0,
                "exhaustive": False,
            }
        }
    )
    restored = pb.Query.FromString(query.SerializeToString()).sparse_vector
    assert restored.heap_factor == pytest.approx(0.8)
    assert restored.lsp_gamma == 0 and restored.HasField("lsp_gamma")
    assert restored.seismic_cut == 10 and restored.HasField("seismic_cut")
    assert restored.seismic_factor == 0 and restored.HasField("seismic_factor")
    assert not restored.exhaustive and restored.HasField("exhaustive")


@pytest.mark.asyncio
async def test_large_singleton_upsert_is_sent_but_large_batch_is_rejected():
    from unittest.mock import AsyncMock

    from summa_client_python import SummaClient
    from summa_client_python import summa_pb2 as pb

    client = SummaClient()
    client._ensure_connected = lambda: None
    client._index_stub = AsyncMock()
    client._index_stub.UpsertDocuments.return_value = pb.DocumentMutationResponse(
        accepted_count=1
    )
    document = {"id": "large", "body": "x" * (34 * 1024 * 1024)}
    await client.upsert_document("docs", document)
    request = client._index_stub.UpsertDocuments.call_args.args[0]
    assert request.ByteSize() > 32 * 1024 * 1024
    with pytest.raises(ValueError, match="32 MiB"):
        await client.upsert_documents("docs", [document, {"id": "small"}])
    assert client._index_stub.UpsertDocuments.call_count == 1
