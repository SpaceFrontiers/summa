//! Integration tests: the real summa-broker binary (static discovery)
//! against in-process mock summa backends.

mod support;

use std::time::Duration;

use prost::Message;
use support::proto::*;
use support::*;

fn backend_spec(id: &str, addr: &str, shard: &str) -> String {
    format!("id={id},addr={addr},shard={shard}")
}

#[tokio::test(flavor = "multi_thread")]
async fn pass_through_is_identical() {
    let mock = MockBackend::new(&["documents"]);
    mock.state.lock().search_response = rich_search_response();
    let addr = mock.spawn().await;
    let broker = spawn_broker(&[backend_spec("a", &addr, "0")], &[]);
    wait_for_indexes(&broker, &["documents"], Duration::from_secs(10)).await;

    let direct = direct_search_client(&addr)
        .await
        .search(simple_search_request("documents"))
        .await
        .unwrap()
        .into_inner();
    let brokered = broker_search_client(&broker)
        .await
        .search(simple_search_request("documents"))
        .await
        .unwrap()
        .into_inner();

    // Proto-equal, not byte-equal: SearchHit.fields is a protobuf map, and a
    // decode/re-encode may serialize map entries in a different order. That
    // ordering carries no meaning in gRPC; everything observable matches.
    assert_eq!(direct, brokered);
    assert_eq!(brokered.total_hits, 1234);
    assert_eq!(brokered.hits.len(), 2);

    // For map-free payloads the forwarding really is byte-identical.
    let hit_free_of_maps = SearchResponse {
        truncated: brokered.truncated,
        hits: vec![],
        total_hits: brokered.total_hits,
        took_ms: brokered.took_ms,
        timings: brokered.timings,

        ..Default::default()
    };
    assert_eq!(
        hit_free_of_maps.encode_to_vec(),
        SearchResponse {
            hits: vec![],
            ..direct
        }
        .encode_to_vec()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn routes_by_index_to_the_right_backend() {
    let mock_a = MockBackend::new(&["documents"]);
    let mock_b = MockBackend::new(&["social"]);
    let addr_a = mock_a.spawn().await;
    let addr_b = mock_b.spawn().await;
    let broker = spawn_broker(
        &[
            backend_spec("a", &addr_a, "0"),
            backend_spec("b", &addr_b, "1"),
        ],
        &[],
    );
    wait_for_indexes(&broker, &["documents", "social"], Duration::from_secs(10)).await;

    let mut search = broker_search_client(&broker).await;
    search
        .search(simple_search_request("documents"))
        .await
        .unwrap();
    search
        .search(simple_search_request("social"))
        .await
        .unwrap();
    assert_eq!(mock_a.state.lock().searches, vec!["documents"]);
    assert_eq!(mock_b.state.lock().searches, vec!["social"]);

    let mut index = broker_index_client(&broker).await;
    index
        .commit(CommitRequest {
            index_name: "social".to_string(),
        })
        .await
        .unwrap();
    assert!(mock_a.state.lock().commits.is_empty());
    assert_eq!(mock_b.state.lock().commits, vec!["social"]);

    // Unknown index is NOT_FOUND at the broker, with its own message.
    let err = search
        .search(simple_search_request("missing"))
        .await
        .unwrap_err();
    assert_eq!(err.code(), tonic::Code::NotFound);
    assert!(err.message().contains("not present on any healthy backend"));
}

#[tokio::test(flavor = "multi_thread")]
async fn ambiguous_index_reads_are_deterministic_and_writes_refused() {
    let mock_a = MockBackend::new(&["social"]);
    let mock_b = MockBackend::new(&["social"]);
    let addr_a = mock_a.spawn().await;
    let addr_b = mock_b.spawn().await;
    let backends = [
        backend_spec("a", &addr_a, "0"),
        backend_spec("b", &addr_b, "1"),
    ];

    // No placement rule: reads go to the lexicographically-first shard,
    // writes are refused.
    let broker = spawn_broker(&backends, &[]);
    wait_for_indexes(&broker, &["social"], Duration::from_secs(10)).await;
    broker_search_client(&broker)
        .await
        .search(simple_search_request("social"))
        .await
        .unwrap();
    assert_eq!(mock_a.state.lock().searches.len(), 1);
    assert_eq!(mock_b.state.lock().searches.len(), 0);
    let err = broker_index_client(&broker)
        .await
        .commit(CommitRequest {
            index_name: "social".to_string(),
        })
        .await
        .unwrap_err();
    assert_eq!(err.code(), tonic::Code::FailedPrecondition);
    assert!(err.message().contains("placement"));
    drop(broker);

    // A placement rule pins both reads and writes to shard 1.
    let broker = spawn_broker(&backends, &["--placement", "social*=1"]);
    wait_for_indexes(&broker, &["social"], Duration::from_secs(10)).await;
    broker_search_client(&broker)
        .await
        .search(simple_search_request("social"))
        .await
        .unwrap();
    broker_index_client(&broker)
        .await
        .commit(CommitRequest {
            index_name: "social".to_string(),
        })
        .await
        .unwrap();
    assert_eq!(mock_b.state.lock().searches.len(), 1);
    assert_eq!(mock_b.state.lock().commits, vec!["social"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn create_index_follows_placement_rules() {
    let mock_a = MockBackend::new(&["documents"]);
    let mock_b = MockBackend::new(&[]);
    let addr_a = mock_a.spawn().await;
    let addr_b = mock_b.spawn().await;
    let broker = spawn_broker(
        &[
            backend_spec("a", &addr_a, "0"),
            backend_spec("b", &addr_b, "1"),
        ],
        &["--placement", "documents*=0", "--placement", "social*=1"],
    );
    wait_for_indexes(&broker, &["documents"], Duration::from_secs(10)).await;

    let mut index = broker_index_client(&broker).await;
    index
        .create_index(CreateIndexRequest {
            index_name: "documents_20260808".to_string(),
            schema: "index documents_20260808 {}".to_string(),
        })
        .await
        .unwrap();
    index
        .create_index(CreateIndexRequest {
            index_name: "social_20260808".to_string(),
            schema: "index social_20260808 {}".to_string(),
        })
        .await
        .unwrap();
    assert_eq!(mock_a.state.lock().creates, vec!["documents_20260808"]);
    assert_eq!(mock_b.state.lock().creates, vec!["social_20260808"]);

    // Unmatched name with default 'single': lands on the shard hosting the
    // fewest indexes (shard 1: one index vs shard 0's two).
    index
        .create_index(CreateIndexRequest {
            index_name: "fresh".to_string(),
            schema: "index fresh {}".to_string(),
        })
        .await
        .unwrap();
    assert_eq!(
        mock_b.state.lock().creates,
        vec!["social_20260808", "fresh"]
    );

    // The broker refreshes its topology right after CreateIndex: the new
    // index becomes routable well before the steady-state poll interval.
    wait_for_indexes(&broker, &["fresh"], Duration::from_secs(5)).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn streaming_index_documents_regroups_by_index() {
    let mock_a = MockBackend::new(&["documents"]);
    let mock_b = MockBackend::new(&["social"]);
    let addr_a = mock_a.spawn().await;
    let addr_b = mock_b.spawn().await;
    let broker = spawn_broker(
        &[
            backend_spec("a", &addr_a, "0"),
            backend_spec("b", &addr_b, "1"),
        ],
        &[],
    );
    wait_for_indexes(&broker, &["documents", "social"], Duration::from_secs(10)).await;

    let doc = |index: &str| IndexDocumentRequest {
        index_name: index.to_string(),
        fields: vec![FieldEntry {
            name: "id".to_string(),
            value: Some(FieldValue {
                value: Some(field_value::Value::Text("x".to_string())),
            }),
        }],
    };
    // documents ×2 → social ×1 → documents ×1: three flushes, re-routed
    // mid-stream exactly like summa-server switches indexes mid-stream.
    let stream = tokio_stream::iter(vec![
        doc("documents"),
        doc("documents"),
        doc("social"),
        doc("documents"),
    ]);
    let response = broker_index_client(&broker)
        .await
        .index_documents(stream)
        .await
        .unwrap()
        .into_inner();

    assert_eq!(response.indexed_count, 4);
    assert_eq!(
        mock_a.state.lock().batches,
        vec![("documents".to_string(), 2), ("documents".to_string(), 1)]
    );
    assert_eq!(mock_b.state.lock().batches, vec![("social".to_string(), 1)]);
}

#[tokio::test(flavor = "multi_thread")]
async fn client_deadline_propagates_and_absence_means_untimed() {
    let mock = MockBackend::new(&["documents"]);
    let addr = mock.spawn().await;
    let broker = spawn_broker(&[backend_spec("a", &addr, "0")], &[]);
    wait_for_indexes(&broker, &["documents"], Duration::from_secs(10)).await;

    let mut client = broker_search_client(&broker).await;

    // With a client deadline: the backend sees a grpc-timeout slightly under it.
    let mut request = tonic::Request::new(simple_search_request("documents"));
    request.set_timeout(Duration::from_secs(30));
    client.search(request).await.unwrap();

    // Without one: the backend sees no grpc-timeout at all (24h admin calls
    // and untimed index-builder channels rely on this).
    client
        .search(simple_search_request("documents"))
        .await
        .unwrap();

    let timeouts = mock.state.lock().search_timeouts.clone();
    assert_eq!(timeouts.len(), 2);
    let with_deadline = timeouts[0].as_ref().expect("first call carries a deadline");
    let micros: u64 = with_deadline
        .strip_suffix(['u', 'm', 'S', 'n', 'M', 'H'])
        .unwrap()
        .parse()
        .unwrap();
    let forwarded = match with_deadline.chars().last().unwrap() {
        'u' => Duration::from_micros(micros),
        'm' => Duration::from_millis(micros),
        'S' => Duration::from_secs(micros),
        'n' => Duration::from_nanos(micros),
        other => panic!("unexpected grpc-timeout unit {other}"),
    };
    assert!(
        forwarded <= Duration::from_secs(30) && forwarded > Duration::from_secs(25),
        "forwarded deadline {forwarded:?} should be shaved slightly below 30s"
    );
    assert!(timeouts[1].is_none(), "second call must carry no deadline");
}

#[tokio::test(flavor = "multi_thread")]
async fn dead_backend_is_evicted_and_recovers() {
    let mock = MockBackend::new(&["documents"]);
    let addr = mock.spawn().await;
    let broker = spawn_broker(
        &[backend_spec("a", &addr, "0")],
        &["--backend-unreachable-grace-secs", "2"],
    );
    wait_for_indexes(&broker, &["documents"], Duration::from_secs(10)).await;

    // Take the backend down: polls fail, grace (2s) elapses, the route drops.
    mock.state.lock().unavailable = true;
    let mut search = broker_search_client(&broker).await;
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    loop {
        let err = search
            .search(simple_search_request("documents"))
            .await
            .err();
        match err {
            // Suspect window: the broker still routes (stale grace) and the
            // backend itself answers UNAVAILABLE.
            Some(status) if status.code() == tonic::Code::Unavailable => {}
            // Evicted: the route is gone entirely.
            Some(status) if status.code() == tonic::Code::NotFound => break,
            other => panic!("unexpected search outcome while backend down: {other:?}"),
        }
        assert!(
            std::time::Instant::now() < deadline,
            "backend was never evicted"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    // Recovery needs two consecutive successful probes.
    mock.state.lock().unavailable = false;
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    loop {
        if search
            .search(simple_search_request("documents"))
            .await
            .is_ok()
        {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "backend never recovered"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn get_index_info_and_get_document_pass_through() {
    let mock = MockBackend::new(&["documents"]);
    let addr = mock.spawn().await;
    let broker = spawn_broker(&[backend_spec("a", &addr, "0")], &[]);
    wait_for_indexes(&broker, &["documents"], Duration::from_secs(10)).await;

    let mut search = broker_search_client(&broker).await;
    let info = search
        .get_index_info(GetIndexInfoRequest {
            index_name: "documents".to_string(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.num_docs, 42);
    assert_eq!(info.num_segments, 3);

    search
        .get_document(GetDocumentRequest {
            index_name: "documents".to_string(),
            address: Some(DocAddress {
                segment_id: String::new(),
                doc_id: 1,
            }),
        })
        .await
        .unwrap();
}

/// Three partitions of `documents` on shards 2, 3 and 4 (a multi-shard
/// placement rule): writes hash by primary key, reads fan out and merge.
async fn partitioned_fixture() -> (Vec<MockBackend>, BrokerProc) {
    partitioned_fixture_with(&[]).await
}

async fn partitioned_fixture_with(extra_args: &[&str]) -> (Vec<MockBackend>, BrokerProc) {
    partitioned_fixture_ruled("documents*=2,3,4", extra_args).await
}

async fn partitioned_fixture_ruled(
    placement: &str,
    extra_args: &[&str],
) -> (Vec<MockBackend>, BrokerProc) {
    let mocks: Vec<MockBackend> = (0..3).map(|_| MockBackend::new(&["documents"])).collect();
    let mut specs = Vec::new();
    for (i, mock) in mocks.iter().enumerate() {
        mock.state.lock().schema =
            "index documents {\n  field id: text<raw_ci> [indexed, stored, fast, primary]\n  field title: text [indexed]\n}"
                .to_string();
        let addr = mock.spawn().await;
        specs.push(backend_spec(&format!("m{i}"), &addr, &(i + 2).to_string()));
    }
    let mut args = vec!["--placement", placement];
    args.extend_from_slice(extra_args);
    let broker = spawn_broker(&specs, &args);
    wait_for_indexes(&broker, &["documents"], Duration::from_secs(10)).await;
    (mocks, broker)
}

fn text_doc(id: &str) -> NamedDocument {
    NamedDocument {
        fields: vec![FieldEntry {
            name: "id".to_string(),
            value: Some(FieldValue {
                value: Some(field_value::Value::Text(id.to_string())),
            }),
        }],
    }
}

fn scored_hit(id: &str, score: f32) -> SearchHit {
    let mut fields = std::collections::HashMap::new();
    fields.insert(
        "id".to_string(),
        FieldValueList {
            values: vec![FieldValue {
                value: Some(field_value::Value::Text(id.to_string())),
            }],
            ordinals: Vec::new(),
        },
    );
    SearchHit {
        score,
        fields,
        ..Default::default()
    }
}

fn hit_id(hit: &SearchHit) -> String {
    match &hit.fields["id"].values[0].value {
        Some(field_value::Value::Text(t)) => t.clone(),
        other => panic!("unexpected id value {other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn partitioned_create_and_commit_fan_out_to_every_partition() {
    let (mocks, broker) = partitioned_fixture().await;
    let mut index = broker_index_client(&broker).await;
    index
        .create_index(CreateIndexRequest {
            index_name: "documents_20260904".to_string(),
            schema: "index documents_20260904 {}".to_string(),
        })
        .await
        .unwrap();
    let commit = index
        .commit(CommitRequest {
            index_name: "documents".to_string(),
        })
        .await
        .unwrap()
        .into_inner();
    assert!(commit.success);
    // Each mock reports 7 docs on commit.
    assert_eq!(commit.num_docs, 21);
    for mock in &mocks {
        let state = mock.state.lock();
        assert_eq!(state.creates, vec!["documents_20260904"]);
        assert_eq!(state.commits, vec!["documents"]);
    }
}

/// FNV-1a 64, restated independently of the broker: the routing contract.
fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Batch writes, upserts and deletes of a weighted partitioned index all
/// land on `fnv1a64(id) % 14` sliced 5:5:4 for `2:5,3:5,4:4`, while an
/// unweighted rule keeps the `fnv1a64(id) % 3` routing existing generations
/// were built with; GetTopology reports the weights.
#[tokio::test(flavor = "multi_thread")]
async fn weighted_partitions_route_batches_upserts_and_deletes_by_weight() {
    use support::broker_proto::GetTopologyRequest;

    let slice_5_5_4 = |key: &str| -> usize {
        match fnv1a64(key.as_bytes()) % 14 {
            0..5 => 0,
            5..10 => 1,
            _ => 2,
        }
    };
    let unweighted = |key: &str| (fnv1a64(key.as_bytes()) % 3) as usize;
    for (placement, expected, weights) in [
        (
            "documents*=2:5,3:5,4:4",
            &slice_5_5_4 as &dyn Fn(&str) -> usize,
            [5, 5, 4],
        ),
        ("documents*=2,3,4", &unweighted, [1, 1, 1]),
    ] {
        let (mocks, broker) = partitioned_fixture_ruled(placement, &[]).await;
        let ids: Vec<String> = (0..1400).map(|i| format!("doc-{i}")).collect();
        let mut client = broker_index_client(&broker).await;
        let response = client
            .batch_index_documents(BatchIndexDocumentsRequest {
                index_name: "documents".to_string(),
                documents: ids[..700].iter().map(|id| text_doc(id)).collect(),
            })
            .await
            .unwrap()
            .into_inner();
        assert_eq!(response.indexed_count, 700);
        let upserted = client
            .upsert_documents(UpsertDocumentsRequest {
                index_name: "documents".to_string(),
                documents: ids[700..].iter().map(|id| text_doc(id)).collect(),
            })
            .await
            .unwrap()
            .into_inner();
        assert_eq!(upserted.accepted_count, 700);
        let deleted = client
            .delete_documents(DeleteDocumentsRequest {
                index_name: "documents".to_string(),
                primary_keys: ids.clone(),
            })
            .await
            .unwrap()
            .into_inner();
        assert_eq!(deleted.accepted_count, 1400);

        let mut written = Vec::new();
        for (partition, mock) in mocks.iter().enumerate() {
            let keys = mock.state.lock().routed_keys.clone();
            for key in &keys {
                assert_eq!(
                    expected(key),
                    partition,
                    "{placement}: '{key}' reached partition {partition}"
                );
            }
            // Each key arrives once as a write and once as a delete.
            assert_eq!(keys.len() % 2, 0);
            written.push(keys.len() / 2);
        }
        assert_eq!(written.iter().sum::<usize>(), 1400, "{placement}");
        if placement.ends_with(":4") {
            assert!(
                written[2] < written[0] && written[2] < written[1],
                "the weight-4 partition gets fewer rows: {written:?}"
            );
        }

        let topology = broker_admin_client(&broker)
            .await
            .get_topology(GetTopologyRequest {
                index_name: "documents".to_string(),
            })
            .await
            .unwrap()
            .into_inner();
        let reported: Vec<(String, u32)> = topology.indexes[0]
            .partitions
            .iter()
            .map(|p| (p.shard_id.clone(), p.weight))
            .collect();
        assert_eq!(
            reported,
            vec![
                ("2".to_string(), weights[0]),
                ("3".to_string(), weights[1]),
                ("4".to_string(), weights[2]),
            ]
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn partitioned_batches_are_hash_routed_by_primary_key() {
    let (mocks, broker) = partitioned_fixture().await;
    let ids: Vec<String> = (0..300).map(|i| format!("doc-{i}")).collect();
    let documents: Vec<NamedDocument> = ids.iter().map(|id| text_doc(id)).collect();
    let response = broker_index_client(&broker)
        .await
        .batch_index_documents(BatchIndexDocumentsRequest {
            index_name: "documents".to_string(),
            documents,
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(response.indexed_count, 300);
    assert_eq!(response.error_count, 0);

    let counts: Vec<usize> = mocks
        .iter()
        .map(|mock| {
            let state = mock.state.lock();
            assert_eq!(state.batches.len(), 1, "one batch per partition");
            state.batches[0].1
        })
        .collect();
    assert_eq!(counts.iter().sum::<usize>(), 300);
    assert!(
        counts.iter().all(|c| *c > 50),
        "FNV-1a should spread 300 keys across 3 partitions, got {counts:?}"
    );

    // Same keys again land on the same partitions: routing is a pure
    // function of the key.
    let documents: Vec<NamedDocument> = ids.iter().map(|id| text_doc(id)).collect();
    broker_index_client(&broker)
        .await
        .batch_index_documents(BatchIndexDocumentsRequest {
            index_name: "documents".to_string(),
            documents,
        })
        .await
        .unwrap();
    for (mock, count) in mocks.iter().zip(&counts) {
        let state = mock.state.lock();
        assert_eq!(state.batches[1].1, *count);
    }

    // A document without the primary key is refused at the broker with its
    // request position, and never reaches a backend.
    let response = broker_index_client(&broker)
        .await
        .batch_index_documents(BatchIndexDocumentsRequest {
            index_name: "documents".to_string(),
            documents: vec![
                text_doc("doc-a"),
                NamedDocument { fields: vec![] },
                text_doc("doc-b"),
            ],
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(response.indexed_count, 2);
    assert_eq!(response.error_count, 1);
    assert_eq!(response.errors.len(), 1);
    assert_eq!(response.errors[0].index, 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn partitioned_stream_routes_each_flush_by_primary_key() {
    let (mocks, broker) = partitioned_fixture().await;
    let stream = tokio_stream::iter((0..100).map(|i| IndexDocumentRequest {
        index_name: "documents".to_string(),
        fields: text_doc(&format!("doc-{i}")).fields,
    }));
    let response = broker_index_client(&broker)
        .await
        .index_documents(stream)
        .await
        .unwrap()
        .into_inner();
    assert_eq!(response.indexed_count, 100);
    let total: usize = mocks
        .iter()
        .map(|m| m.state.lock().batches.iter().map(|b| b.1).sum::<usize>())
        .sum();
    assert_eq!(total, 100);
    assert!(mocks.iter().all(|m| !m.state.lock().batches.is_empty()));
}

#[tokio::test(flavor = "multi_thread")]
async fn partitioned_search_merges_by_score_with_shared_stats() {
    let (mocks, broker) = partitioned_fixture().await;
    let canned = [
        vec![scored_hit("p0-a", 9.0), scored_hit("p0-b", 3.0)],
        vec![
            scored_hit("p1-a", 7.0),
            scored_hit("p1-b", 6.0),
            scored_hit("p1-c", 1.0),
        ],
        vec![scored_hit("p2-a", 8.0)],
    ];
    for (mock, hits) in mocks.iter().zip(canned) {
        let mut state = mock.state.lock();
        state.search_response = SearchResponse {
            hits,
            total_hits: 100,
            took_ms: 5,
            timings: None,
            truncated: false,

            ..Default::default()
        };
    }

    let mut request = simple_search_request("documents");
    request.query = Some(Query {
        query: Some(query::Query::Match(MatchQuery {
            field: "title".to_string(),
            text: "quantum".to_string(),
            ..Default::default()
        })),
    });
    request.offset = 1;
    request.limit = 3;
    let response = broker_search_client(&broker)
        .await
        .search(request)
        .await
        .unwrap()
        .into_inner();
    let ids: Vec<String> = response.hits.iter().map(hit_id).collect();
    // Global order: p0-a 9, p2-a 8, p1-a 7, p1-b 6, p1-c 1, p0-b 3 → offset 1, limit 3.
    assert_eq!(ids, vec!["p2-a", "p1-a", "p1-b"]);
    assert_eq!(response.total_hits, 300);

    for mock in &mocks {
        let state = mock.state.lock();
        assert_eq!(state.search_requests.len(), 1);
        let sent = &state.search_requests[0];
        // Every partition is asked for the full window from the top.
        assert_eq!(sent.offset, 0);
        assert_eq!(sent.limit, 4);
        // ...with the merged corpus statistics attached.
        assert_eq!(sent.text_stats.as_ref().map(|s| s.total_docs), Some(126));
    }

    // A query without text terms skips the statistics round trip.
    broker_search_client(&broker)
        .await
        .search(simple_search_request("documents"))
        .await
        .unwrap();
    for mock in &mocks {
        let state = mock.state.lock();
        assert_eq!(state.search_requests.len(), 2);
        assert!(state.search_requests[1].text_stats.is_none());
        assert_eq!(state.text_stats_requests.len(), 1);
    }

    // Hybrid retrieval is a top-level fusion. GetTextStats cannot execute a
    // FusionQuery, so the broker must send only the BM25 leaf for statistics
    // while preserving the fusion in the actual Search request.
    let mut hybrid = simple_search_request("documents");
    hybrid.query = Some(Query {
        query: Some(query::Query::Fusion(FusionQuery {
            queries: vec![
                WeightedQuery {
                    query: Some(Query {
                        query: Some(query::Query::SparseVector(SparseVectorQuery {
                            field: "sparse_vectors".to_string(),
                            ..Default::default()
                        })),
                    }),
                    weight: 1.0,

                    ..Default::default()
                },
                WeightedQuery {
                    query: Some(Query {
                        query: Some(query::Query::Match(MatchQuery {
                            field: "content".to_string(),
                            text: "quantum".to_string(),
                            ..Default::default()
                        })),
                    }),
                    weight: 1.0,

                    ..Default::default()
                },
            ],
            ..Default::default()
        })),
    });
    // The coordinator asks for branch lists, never already-fused shard ranks.
    for mock in &mocks {
        let mut state = mock.state.lock();
        state.search_response = SearchResponse {
            ranking_method: "fusion_candidates_v1".into(),
            fusion_candidates: (0..2)
                .map(|query_index| FusionCandidateList {
                    query_index,
                    candidates: Vec::new(),
                })
                .collect(),
            ..Default::default()
        };
    }
    broker_search_client(&broker)
        .await
        .search(hybrid)
        .await
        .unwrap();
    for mock in &mocks {
        let state = mock.state.lock();
        assert_eq!(state.search_requests.len(), 3);
        assert!(matches!(
            state.search_requests[2]
                .query
                .as_ref()
                .and_then(|query| query.query.as_ref()),
            Some(query::Query::Fusion(_))
        ));
        assert_eq!(state.text_stats_requests.len(), 2);
        assert!(matches!(
            state.text_stats_requests[1]
                .query
                .as_ref()
                .and_then(|query| query.query.as_ref()),
            Some(query::Query::Match(_))
        ));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn partitioned_reads_aggregate_and_fail_on_any_partition() {
    let (mocks, broker) = partitioned_fixture().await;
    let mut search = broker_search_client(&broker).await;
    let info = search
        .get_index_info(GetIndexInfoRequest {
            index_name: "documents".to_string(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.num_docs, 126);
    assert_eq!(info.num_segments, 9);
    assert!(info.schema.contains("primary"));

    // GetDocument: the partition holding the segment answers.
    mocks[0].state.lock().document_missing = true;
    mocks[1].state.lock().document_missing = true;
    search
        .get_document(GetDocumentRequest {
            index_name: "documents".to_string(),
            address: Some(DocAddress {
                segment_id: "seg".to_string(),
                doc_id: 1,
            }),
        })
        .await
        .unwrap();
    mocks[2].state.lock().document_missing = true;
    let missing = search
        .get_document(GetDocumentRequest {
            index_name: "documents".to_string(),
            address: Some(DocAddress {
                segment_id: "seg".to_string(),
                doc_id: 1,
            }),
        })
        .await
        .unwrap_err();
    assert_eq!(missing.code(), tonic::Code::NotFound);

    // A dead partition makes the whole read fail rather than return a
    // partial answer.
    mocks[1].state.lock().unavailable = true;
    let failed = search
        .search(simple_search_request("documents"))
        .await
        .unwrap_err();
    assert_eq!(failed.code(), tonic::Code::Unavailable);
    assert!(
        failed.message().contains("partition"),
        "{}",
        failed.message()
    );
}

fn quantum_match(index_name: &str) -> SearchRequest {
    let mut request = simple_search_request(index_name);
    request.query = Some(Query {
        query: Some(query::Query::Match(MatchQuery {
            field: "title".to_string(),
            text: "quantum".to_string(),
            ..Default::default()
        })),
    });
    request.limit = 10;
    request
}

#[tokio::test(flavor = "multi_thread")]
async fn partial_partition_reads_serve_the_partitions_that_are_up() {
    let (mocks, broker) = partitioned_fixture_with(&[
        "--partial-partition-reads",
        "--backend-unreachable-grace-secs",
        "2",
    ])
    .await;
    for (i, mock) in mocks.iter().enumerate() {
        mock.state.lock().search_response = SearchResponse {
            hits: vec![scored_hit(&format!("p{i}"), 9.0 - i as f32)],
            total_hits: 100,
            ..Default::default()
        };
    }
    let mut search = broker_search_client(&broker).await;
    let full = search
        .search(quantum_match("documents"))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(full.missing_partitions, 0);
    assert_eq!(full.hits.len(), 3);

    // The partition answers UNAVAILABLE while the broker still routes to it
    // (suspect window): left out of the statistics and of the search.
    mocks[1].state.lock().unavailable = true;
    let partial = search
        .search(quantum_match("documents"))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(partial.missing_partitions, 1);
    assert_eq!(
        partial.hits.iter().map(hit_id).collect::<Vec<_>>(),
        ["p0", "p2"]
    );
    assert_eq!(partial.total_hits, 200);
    for i in [0, 2] {
        let state = mocks[i].state.lock();
        let sent = state.search_requests.last().unwrap();
        // Scores use the statistics of the partitions that answered.
        assert_eq!(sent.text_stats.as_ref().map(|s| s.total_docs), Some(84));
    }
    let stats = search
        .get_text_stats(GetTextStatsRequest {
            index_name: "documents".to_string(),
            query: quantum_match("documents").query,
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(stats.missing_partitions, 1);
    assert_eq!(stats.stats.unwrap().total_docs, 84);

    // Counts, documents that may live on the missing partition and writes
    // stay strict.
    let info = search
        .get_index_info(GetIndexInfoRequest {
            index_name: "documents".to_string(),
        })
        .await
        .unwrap_err();
    assert_eq!(info.code(), tonic::Code::Unavailable);
    for i in [0, 2] {
        mocks[i].state.lock().document_missing = true;
    }
    let document = search
        .get_document(GetDocumentRequest {
            index_name: "documents".to_string(),
            address: Some(DocAddress {
                segment_id: "seg".to_string(),
                doc_id: 1,
            }),
        })
        .await
        .unwrap_err();
    assert_eq!(document.code(), tonic::Code::Unavailable, "{document:?}");
    let commit = broker_index_client(&broker)
        .await
        .commit(CommitRequest {
            index_name: "documents".to_string(),
        })
        .await
        .unwrap_err();
    assert_eq!(commit.code(), tonic::Code::Unavailable, "{commit:?}");

    // Once the broker evicts the backend, the partition has no routable
    // replica and is skipped before any RPC; reads keep succeeding.
    let deadline = std::time::Instant::now() + Duration::from_secs(8);
    while std::time::Instant::now() < deadline {
        let response = search
            .search(quantum_match("documents"))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(response.missing_partitions, 1);
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    // Losing every partition still fails.
    for i in [0, 2] {
        mocks[i].state.lock().unavailable = true;
    }
    let failed = search.search(quantum_match("documents")).await.unwrap_err();
    assert!(
        matches!(
            failed.code(),
            tonic::Code::Unavailable | tonic::Code::NotFound
        ),
        "{failed:?}"
    );

    // Recovery restores complete answers.
    for mock in &mocks {
        mock.state.lock().unavailable = false;
    }
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    loop {
        if let Ok(response) = search.search(quantum_match("documents")).await
            && response.get_ref().missing_partitions == 0
        {
            assert_eq!(response.into_inner().hits.len(), 3);
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "partitions never recovered"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn slow_partitions_are_left_out_after_the_straggler_budget() {
    let (mocks, broker) = partitioned_fixture_with(&[
        "--partial-partition-reads",
        "--partition-straggler-ms",
        "300",
    ])
    .await;
    for (i, mock) in mocks.iter().enumerate() {
        mock.state.lock().search_response = SearchResponse {
            hits: vec![scored_hit(&format!("p{i}"), 9.0 - i as f32)],
            total_hits: 100,
            ..Default::default()
        };
    }
    // A partition still loading its segments answers far beyond the budget.
    mocks[1].state.lock().read_delay = Some(Duration::from_secs(20));
    let mut search = broker_search_client(&broker).await;
    let started = std::time::Instant::now();
    let response = search
        .search(quantum_match("documents"))
        .await
        .unwrap()
        .into_inner();
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "waited {:?} for the slow partition",
        started.elapsed()
    );
    assert_eq!(response.missing_partitions, 1);
    assert_eq!(
        response.hits.iter().map(hit_id).collect::<Vec<_>>(),
        ["p0", "p2"]
    );
    // Partitions within the budget are never dropped.
    mocks[1].state.lock().read_delay = Some(Duration::from_millis(100));
    let response = search
        .search(quantum_match("documents"))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(response.missing_partitions, 0);
    assert_eq!(response.hits.len(), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn partial_partition_reads_cover_coordinated_fusion() {
    let (mocks, broker) = partitioned_fixture_with(&[
        "--partial-partition-reads",
        "--backend-unreachable-grace-secs",
        "2",
    ])
    .await;
    for mock in &mocks {
        mock.state.lock().search_response = SearchResponse {
            ranking_method: "fusion_candidates_v1".into(),
            fusion_candidates: (0..2)
                .map(|query_index| FusionCandidateList {
                    query_index,
                    candidates: Vec::new(),
                })
                .collect(),
            ..Default::default()
        };
    }
    let branch = |query| WeightedQuery {
        query: Some(Query { query: Some(query) }),
        weight: 1.0,
        ..Default::default()
    };
    let mut hybrid = simple_search_request("documents");
    hybrid.query = Some(Query {
        query: Some(query::Query::Fusion(FusionQuery {
            queries: vec![
                branch(query::Query::SparseVector(SparseVectorQuery {
                    field: "sparse_vectors".to_string(),
                    ..Default::default()
                })),
                branch(query::Query::Match(MatchQuery {
                    field: "content".to_string(),
                    text: "quantum".to_string(),
                    ..Default::default()
                })),
            ],
            ..Default::default()
        })),
    });
    let mut search = broker_search_client(&broker).await;
    let full = search.search(hybrid.clone()).await.unwrap().into_inner();
    assert_eq!(full.missing_partitions, 0);
    mocks[2].state.lock().unavailable = true;
    let partial = search.search(hybrid.clone()).await.unwrap().into_inner();
    assert_eq!(partial.missing_partitions, 1);
    // After eviction the partition is skipped at routing, before the plan's
    // statistics round; the coordinated search keeps answering.
    let deadline = std::time::Instant::now() + Duration::from_secs(8);
    while std::time::Instant::now() < deadline {
        let response = search.search(hybrid.clone()).await.unwrap().into_inner();
        assert_eq!(response.missing_partitions, 1);
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// Exercise compressed transport, the three-way decode split and the combined
/// response guard with the same payload; no corpus or external service needed.
#[tokio::test(flavor = "multi_thread")]
async fn configured_coordinator_budget_accepts_large_compressed_partition_responses() {
    const MIB: usize = 1024 * 1024;
    let mocks: Vec<_> = (0..3).map(|_| MockBackend::new(&["documents"])).collect();
    let mut specs = Vec::new();
    for (i, mock) in mocks.iter().enumerate() {
        let mut hit = scored_hit(&format!("doc-{i}"), (3 - i) as f32);
        hit.fields.insert(
            "payload".into(),
            FieldValueList {
                values: vec![FieldValue {
                    value: Some(field_value::Value::Text("x".repeat(24 * MIB))),
                }],
                ordinals: Vec::new(),
            },
        );
        mock.state.lock().search_response = SearchResponse {
            hits: vec![hit],
            total_hits: 1,
            trace: Some(SearchTrace {
                shards: vec![ShardSearchTrace::default()],
            }),
            ..Default::default()
        };
        let addr = mock.spawn().await;
        specs.push(backend_spec(&format!("m{i}"), &addr, &(i + 2).to_string()));
    }
    let mut request = simple_search_request("documents");
    request.tracing = true;
    request.limit = 3;
    let broker = spawn_broker(&specs, &["--placement", "documents*=2,3,4"]);
    wait_for_indexes(&broker, &["documents"], Duration::from_secs(10)).await;
    let error = broker_search_client(&broker)
        .await
        .search(request.clone())
        .await
        .unwrap_err();
    assert_eq!(error.code(), tonic::Code::ResourceExhausted);
    assert!(error.message().contains("decompressing"), "{error}");
    drop(broker);

    let broker = spawn_broker(
        &specs,
        &[
            "--placement",
            "documents*=2,3,4",
            "--coordinator-max-transfer-mb",
            "128",
            "--max-concurrent-searches",
            "8",
        ],
    );
    wait_for_indexes(&broker, &["documents"], Duration::from_secs(10)).await;
    let response = broker_search_client(&broker)
        .await
        .max_decoding_message_size(128 * MIB)
        .search(request.clone())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        response.hits.iter().map(hit_id).collect::<Vec<_>>(),
        ["doc-0", "doc-1", "doc-2"]
    );
    assert_eq!(response.total_hits, 3);
    assert!(!response.truncated);
    assert_eq!(response.trace.unwrap().shards.len(), 3);
    for hit in response.hits {
        let Some(field_value::Value::Text(payload)) = &hit.fields["payload"].values[0].value else {
            panic!("missing source payload");
        };
        assert_eq!(payload.len(), 24 * MIB);
    }
    // Raising the budget must still reject a shard above its share of 128 MiB.
    mocks[0].state.lock().search_response.hits[0]
        .fields
        .get_mut("payload")
        .unwrap()
        .values[0]
        .value = Some(field_value::Value::Text("x".repeat(43 * MIB)));
    let error = broker_search_client(&broker)
        .await
        .search(request)
        .await
        .unwrap_err();
    assert_eq!(error.code(), tonic::Code::ResourceExhausted);
    assert!(error.message().contains("decompressing"), "{error}");
}

#[tokio::test]
async fn pointwise_default_page_includes_hits_with_and_without_tracing() {
    let (mocks, broker) = partitioned_fixture().await;
    for (i, mock) in mocks.iter().enumerate() {
        mock.state.lock().search_response = SearchResponse {
            hits: vec![scored_hit(&format!("shard{i}"), 1.)],
            total_hits: 1,
            ..Default::default()
        };
    }
    let mut client = broker_search_client(&broker).await;
    for tracing in [false, true] {
        for mock in &mocks {
            mock.state.lock().search_response.trace = tracing.then(|| SearchTrace {
                shards: vec![ShardSearchTrace::default()],
            });
        }
        for offset in [0, 1] {
            let mut request = simple_search_request("documents");
            request.limit = 0;
            request.offset = offset;
            request.tracing = tracing;
            let response = client.search(request).await.unwrap().into_inner();
            assert_eq!(response.total_hits, mocks.len() as u64);
            assert_eq!(response.hits.len(), mocks.len() - offset as usize);
            for mock in &mocks {
                let state = mock.state.lock();
                let sent = state.search_requests.last().unwrap();
                assert_eq!((sent.offset, sent.limit), (0, offset + 10));
            }
        }
    }
}
