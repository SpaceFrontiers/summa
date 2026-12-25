//! Request budget and RPC boundary regressions.

use super::validation::MAX_FUSION_SUB_QUERIES;
use super::*;
use tonic::Code;

#[tokio::test]
async fn binary_retrieval_bounds_fail_before_index_open_or_admission() {
    let temp = tempfile::tempdir().unwrap();
    let service = SearchServiceImpl::new(
        Arc::new(IndexRegistry::new(temp.path().into(), Default::default())),
        1,
        limits(),
    );
    let _permit = try_acquire_search_permit(&service.search_permits).unwrap();
    for (field, options) in [
        (
            "nprobe",
            crate::proto::BinaryDenseVectorQuery {
                nprobe: 65_537,
                ..Default::default()
            },
        ),
        (
            "prefix_rerank",
            crate::proto::BinaryDenseVectorQuery {
                prefix_rerank: 65_537,
                ..Default::default()
            },
        ),
        (
            "max_ordinals_per_doc",
            crate::proto::BinaryDenseVectorQuery {
                max_ordinals_per_doc: 65,
                ..Default::default()
            },
        ),
    ] {
        let error = service
            .search(Request::new(SearchRequest {
                index_name: "absent".into(),
                query: Some(Query {
                    query: Some(query::Query::BinaryDenseVector(options)),
                }),
                ..Default::default()
            }))
            .await
            .unwrap_err();
        assert_eq!(error.code(), Code::InvalidArgument);
        assert!(error.message().contains(field), "{error}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn binary_passage_limit_bounds_fusion_export_and_keeps_document_scores() {
    let temp = tempfile::tempdir().unwrap();
    let registry = Arc::new(IndexRegistry::new(temp.path().into(), Default::default()));
    let mut schema = summa_core::Schema::builder();
    let binary = schema.add_binary_dense_vector_field("binary", 8, true, false);
    schema.set_multi(binary, true);
    registry
        .create_index("binary-test", schema.build())
        .await
        .unwrap();
    let writer = registry.get_writer("binary-test").await.unwrap();
    {
        let mut writer = writer.write().await;
        let mut document = summa_core::Document::new();
        for _ in 0..2000 {
            document.add_binary_dense_vector(binary, vec![255]);
        }
        writer.add_document(document).unwrap();
        writer.commit().await.unwrap();
    }
    let index = registry.get_or_open_index("binary-test").await.unwrap();
    index.reader().await.unwrap().reload().await.unwrap();
    let service = SearchServiceImpl::new(registry.clone(), 1, limits());
    let result = service
        .search(Request::new(SearchRequest {
            index_name: "binary-test".into(),
            limit: 1,
            query: Some(Query {
                query: Some(query::Query::Fusion(FusionQuery {
                    candidate_depth: 1,
                    method: crate::proto::FusionMethod::FusionCandidates as i32,
                    queries: vec![WeightedQuery {
                        name: "body_binary".into(),
                        scope: crate::proto::ScoreScope::Chunk as i32,
                        query: Some(Query {
                            query: Some(query::Query::BinaryDenseVector(
                                crate::proto::BinaryDenseVectorQuery {
                                    field: "binary".into(),
                                    vector: vec![255],
                                    combiner: crate::proto::MultiValueCombiner::CombinerMax as i32,
                                    max_ordinals_per_doc: 3,
                                    ..Default::default()
                                },
                            )),
                        }),
                        ..Default::default()
                    }],
                    ..Default::default()
                })),
            }),
            ..Default::default()
        }))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(result.hits.len(), 1);
    assert_eq!(result.fusion_candidates.len(), 1);
    let candidate = &result.fusion_candidates[0];
    assert_eq!(candidate.candidates.len(), 1);
    assert_eq!(candidate.candidates[0].score, 1.0);
    assert_eq!(candidate.candidates[0].ordinal_scores.len(), 3);
    registry.shutdown().await.unwrap();
}

#[test]
fn text_stats_accepts_broker_flattened_terms_but_keeps_aggregate_limit() {
    let shape = QueryShapeLimits::default();
    // The broker flattens text leaves from valid nested/fused searches into
    // one Boolean container. Statistics extraction never scores that Boolean.
    let request = |count| GetTextStatsRequest {
        index_name: "test-index".into(),
        query: Some(Query {
            query: Some(query::Query::Boolean(BooleanQuery {
                should: (0..count)
                    .map(|_| Query {
                        query: Some(query::Query::Term(TermQuery {
                            field: "title".into(),
                            term: "summa".into(),
                            ..Default::default()
                        })),
                    })
                    .collect(),
                ..Default::default()
            })),
        }),
    };
    validate_text_stats_request(&request(shape.max_boolean_clauses + 1), &shape).unwrap();
    assert_eq!(
        validate_text_stats_request(&request(shape.max_query_nodes), &shape)
            .unwrap_err()
            .code(),
        Code::InvalidArgument,
    );
}

#[tokio::test]
async fn text_stats_validates_shape_before_opening_index() {
    let temp = tempfile::tempdir().unwrap();
    let service = SearchServiceImpl::new(
        Arc::new(IndexRegistry::new(temp.path().into(), Default::default())),
        1,
        SearchLimits {
            shape: QueryShapeLimits {
                max_query_depth: 1,
                ..QueryShapeLimits::default()
            },
            ..SearchLimits::default()
        },
    );
    let error = service
        .get_text_stats(Request::new(GetTextStatsRequest {
            index_name: "absent".into(),
            query: Some(Query {
                query: Some(query::Query::Boolean(BooleanQuery {
                    must: vec![all_query()],
                    ..Default::default()
                })),
            }),
        }))
        .await
        .unwrap_err();
    assert_eq!(error.code(), Code::InvalidArgument);
    assert!(error.message().contains("nesting depth"));
}

#[tokio::test]
async fn text_stats_shares_search_admission_and_releases_permits_on_error() {
    let temp = tempfile::tempdir().unwrap();
    let service = SearchServiceImpl::new(
        Arc::new(IndexRegistry::new(temp.path().into(), Default::default())),
        1,
        SearchLimits::default(),
    );
    let request = || {
        Request::new(GetTextStatsRequest {
            index_name: "absent".into(),
            query: Some(all_query()),
        })
    };
    let permit = try_acquire_search_permit(&service.search_permits).unwrap();
    assert_eq!(
        service.get_text_stats(request()).await.unwrap_err().code(),
        Code::ResourceExhausted,
    );
    drop(permit);
    assert_eq!(
        service.get_text_stats(request()).await.unwrap_err().code(),
        Code::NotFound,
    );
    assert_eq!(service.search_permits.available_permits(), 1);
}

#[tokio::test]
async fn test_rejected_searches_are_not_progress_but_answered_ones_are() {
    let temp = tempfile::tempdir().unwrap();
    let service = SearchServiceImpl::new(
        Arc::new(IndexRegistry::new(temp.path().into(), Default::default())),
        1,
        SearchLimits::default(),
    );
    let monitor = service.stall_monitor();
    let stall_after = std::time::Duration::from_millis(50);
    let request = || {
        Request::new(SearchRequest {
            index_name: "absent".into(),
            query: Some(all_query()),
            limit: 1,
            ..Default::default()
        })
    };

    // Wedged pool work holds the only permit: searches are rejected and the
    // stall persists, naming the held search.
    let wedged = service.progress.admit(
        try_acquire_search_permit(&service.search_permits).unwrap(),
        "social",
    );
    assert!(
        monitor.check(stall_after).is_none(),
        "starts the exhaustion clock"
    );
    tokio::time::sleep(stall_after * 2).await;
    assert_eq!(
        service.search(request()).await.unwrap_err().code(),
        Code::ResourceExhausted
    );
    let report = monitor
        .check(stall_after)
        .expect("exhausted admission without progress");
    assert_eq!(report.in_flight.len(), 1);
    assert_eq!(report.in_flight[0].index, "social");

    // An admitted search that answers (here: the index is absent) is progress.
    drop(wedged);
    assert_eq!(
        service.search(request()).await.unwrap_err().code(),
        Code::NotFound
    );
    assert_eq!(service.search_permits.available_permits(), 1);
    let _held = service.progress.admit(
        try_acquire_search_permit(&service.search_permits).unwrap(),
        "social",
    );
    assert!(monitor.check(stall_after).is_none());
    tokio::time::sleep(stall_after / 2).await;
    assert!(
        monitor.check(stall_after).is_none(),
        "a search completed within the stall interval"
    );
}

fn all_query() -> Query {
    Query {
        query: Some(query::Query::All(AllQuery::default())),
    }
}

fn ordinary_request() -> SearchRequest {
    SearchRequest {
        index_name: "test-index".to_string(),
        query: Some(all_query()),
        ..Default::default()
    }
}

fn fusion_request(sub_queries: usize, candidate_limit: u32) -> SearchRequest {
    SearchRequest {
        index_name: "test-index".to_string(),
        candidate_limit,
        query: Some(Query {
            query: Some(query::Query::Fusion(FusionQuery {
                queries: (0..sub_queries)
                    .map(|_| WeightedQuery {
                        query: Some(all_query()),
                        weight: 1.0,

                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            })),
        }),
        ..Default::default()
    }
}

fn limits() -> SearchLimits {
    SearchLimits::default()
}

#[test]
fn search_budget_applies_defaults() {
    let budget = validate_search_budget(&ordinary_request(), &limits()).unwrap();

    assert_eq!(budget.final_limit, limits().default_search_limit);
    assert_eq!(budget.offset, 0);
    assert_eq!(budget.search_limit, limits().default_search_limit);
    assert_eq!(budget.candidate_limit, limits().default_search_limit);
}

#[test]
fn search_budget_honors_configured_limits() {
    let tight = SearchLimits {
        default_search_limit: 5,
        max_search_limit: 20,
        max_search_window: 30,
        max_candidate_limit: 30,
        ..SearchLimits::default()
    };

    let budget = validate_search_budget(&ordinary_request(), &tight).unwrap();
    assert_eq!(budget.final_limit, 5);

    let mut over_limit = ordinary_request();
    over_limit.limit = 21;
    assert_eq!(
        validate_search_budget(&over_limit, &tight)
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );

    let mut over_window = ordinary_request();
    over_window.limit = 20;
    over_window.offset = 11;
    assert_eq!(
        validate_search_budget(&over_window, &tight)
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );

    let mut over_candidates = ordinary_request();
    over_candidates.candidate_limit = 31;
    assert_eq!(
        validate_search_budget(&over_candidates, &tight)
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );
}

#[test]
fn query_shape_honors_configured_limits() {
    let tight = SearchLimits {
        shape: QueryShapeLimits {
            max_query_depth: 2,
            max_fields_to_load: 1,
            ..QueryShapeLimits::default()
        },
        ..SearchLimits::default()
    };

    // Depth 3 (two boolean wrappers around the leaf) exceeds the
    // configured depth of 2 but is fine under the defaults.
    let mut nested = all_query();
    for _ in 0..2 {
        nested = Query {
            query: Some(query::Query::Boolean(BooleanQuery {
                must: vec![nested],
                ..Default::default()
            })),
        };
    }
    let mut deep_req = ordinary_request();
    deep_req.query = Some(nested);
    assert_eq!(
        validate_search_budget(&deep_req, &tight)
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );
    assert!(validate_search_budget(&deep_req, &limits()).is_ok());

    // Two selected fields exceed the configured cap of 1.
    let mut wide_req = ordinary_request();
    wide_req.fields_to_load = vec!["a".to_owned(), "b".to_owned()];
    assert_eq!(
        validate_search_budget(&wide_req, &tight)
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );
    assert!(validate_search_budget(&wide_req, &limits()).is_ok());
}

#[test]
fn search_budget_rejects_missing_or_oversized_index_name() {
    let mut req = ordinary_request();
    req.index_name.clear();
    assert_eq!(
        validate_search_budget(&req, &limits()).unwrap_err().code(),
        Code::InvalidArgument
    );

    req.index_name = "x".repeat(limits().shape.max_index_name_bytes + 1);
    assert_eq!(
        validate_search_budget(&req, &limits()).unwrap_err().code(),
        Code::InvalidArgument
    );
}

#[test]
fn search_budget_rejects_excessive_final_limit() {
    let mut req = ordinary_request();
    req.limit = (limits().max_search_limit + 1) as u32;

    let err = validate_search_budget(&req, &limits()).unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
}

#[test]
fn search_budget_accounts_for_offset_and_bounds_the_result_window() {
    let mut req = ordinary_request();
    req.limit = 100;
    req.offset = 400;
    let budget = validate_search_budget(&req, &limits()).unwrap();
    assert_eq!(budget.final_limit, 100);
    assert_eq!(budget.offset, 400);
    assert_eq!(budget.search_limit, 500);

    req.limit = limits().default_search_limit as u32;
    req.offset = (limits().max_search_window - limits().default_search_limit) as u32;
    assert!(validate_search_budget(&req, &limits()).is_ok());

    req.offset += 1;
    let err = validate_search_budget(&req, &limits()).unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
}

#[test]
fn search_budget_caps_candidate_depth_at_two_x_the_result_window() {
    let mut ordinary_default = ordinary_request();
    ordinary_default.limit = 300;
    assert_eq!(
        validate_search_budget(&ordinary_default, &limits())
            .unwrap()
            .candidate_limit,
        300
    );

    let mut default_req = ordinary_request();
    default_req.limit = limits().max_search_limit as u32;
    assert_eq!(
        validate_search_budget(&default_req, &limits())
            .unwrap()
            .candidate_limit,
        limits().max_search_limit
    );

    let mut excessive_req = ordinary_request();
    excessive_req.limit = 100;
    excessive_req.candidate_limit = 201;
    let err = validate_search_budget(&excessive_req, &limits()).unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);

    let mut impossible_page = ordinary_request();
    impossible_page.limit = 10;
    impossible_page.offset = 1_000;
    impossible_page.candidate_limit = 100;
    let err = validate_search_budget(&impossible_page, &limits()).unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
}

#[test]
fn explicit_l1_depth_may_exceed_the_oversubscribed_window_up_to_the_floor() {
    let with_depth = |depth: u32| {
        let mut req = named_l1_request();
        req.limit = 10;
        req.candidate_limit = 0;
        let Some(Query {
            query: Some(query::Query::Fusion(fusion)),
        }) = req.query.as_mut()
        else {
            unreachable!()
        };
        fusion.candidate_depth = depth;
        validate_search_budget(&req, &limits())
    };
    let floor = summa_core::query::MIN_EXPLICIT_CANDIDATE_DEPTH as u32;
    let budget = with_depth(floor).unwrap();
    // The window and its candidate limit stay as requested.
    assert_eq!((budget.search_limit, budget.candidate_limit), (10, 10));
    assert_eq!(
        with_depth(floor + 1).unwrap_err().code(),
        Code::InvalidArgument
    );
    // Implicit depth is still the candidate limit, bounded at twice the window.
    assert!(with_depth(0).is_ok());
    let mut ordinary = ordinary_request();
    ordinary.limit = 10;
    ordinary.candidate_limit = 21;
    assert_eq!(
        validate_search_budget(&ordinary, &limits())
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );
}

#[test]
fn explicit_candidate_budget_is_not_expanded_again() {
    let mut request = ordinary_request();
    request.limit = 100;
    request.candidate_limit = 100;
    let budget = validate_search_budget(&request, &limits()).unwrap();
    assert_eq!(budget.search_limit, 100);
    assert_eq!(budget.candidate_limit, 100);
}

#[test]
fn search_admission_rejects_overload_without_queueing() {
    let permits = Arc::new(Semaphore::new(1));
    let permit = try_acquire_search_permit(&permits).unwrap();

    let err = try_acquire_search_permit(&permits).unwrap_err();
    assert_eq!(err.code(), Code::ResourceExhausted);

    drop(permit);
    assert!(try_acquire_search_permit(&permits).is_ok());
}

#[test]
fn fusion_budget_rejects_more_than_two_x_the_result_window() {
    let mut req = fusion_request(2, 201);
    req.limit = 100;

    let err = validate_search_budget(&req, &limits()).unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
}

#[test]
fn fusion_and_reranker_share_one_candidate_pool() {
    let mut req = fusion_request(2, 0);
    req.limit = 100;
    req.reranker = Some(Reranker::default());

    let budget = validate_search_budget(&req, &limits()).unwrap();
    assert_eq!(budget.candidate_limit, 100);
}

#[test]
fn fusion_budget_rejects_too_many_sub_queries_before_conversion() {
    let req = fusion_request(MAX_FUSION_SUB_QUERIES + 1, 50);

    let err = validate_search_budget(&req, &limits()).unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
}

#[test]
fn fusion_budget_rejects_excessive_fetch_and_aggregate_work() {
    let excessive_fetch = fusion_request(2, (limits().max_candidate_limit + 1) as u32);
    assert_eq!(
        validate_search_budget(&excessive_fetch, &limits())
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );

    let mut excessive_aggregate = fusion_request(5, limits().max_candidate_limit as u32);
    excessive_aggregate.limit = limits().max_search_limit as u32;
    excessive_aggregate.offset = (limits().max_search_window - limits().max_search_limit) as u32;
    assert_eq!(
        validate_search_budget(&excessive_aggregate, &limits())
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );
}

#[test]
fn fusion_default_candidate_pool_is_checked_and_capped() {
    let mut req = fusion_request(2, 0);
    req.limit = limits().max_search_limit as u32;
    req.reranker = Some(Reranker::default());

    let budget = validate_search_budget(&req, &limits()).unwrap();
    assert_eq!(budget.candidate_limit, limits().max_search_limit);
}

#[test]
fn fusion_budget_rejects_non_finite_or_negative_scoring_parameters() {
    for rrf_k in [f32::NAN, f32::INFINITY, -1.0] {
        let mut req = fusion_request(2, 50);
        let Some(query::Query::Fusion(fusion)) =
            req.query.as_mut().and_then(|query| query.query.as_mut())
        else {
            unreachable!();
        };
        fusion.rrf_k = rrf_k;
        assert_eq!(
            validate_search_budget(&req, &limits()).unwrap_err().code(),
            Code::InvalidArgument
        );
    }

    for weight in [f32::NAN, f32::INFINITY, -1.0] {
        let mut req = fusion_request(2, 50);
        let Some(query::Query::Fusion(fusion)) =
            req.query.as_mut().and_then(|query| query.query.as_mut())
        else {
            unreachable!();
        };
        fusion.queries[0].weight = weight;
        assert_eq!(
            validate_search_budget(&req, &limits()).unwrap_err().code(),
            Code::InvalidArgument
        );
    }
}

#[test]
fn request_shape_rejects_field_and_boolean_amplification() {
    let mut too_many_fields = ordinary_request();
    too_many_fields.fields_to_load = vec![String::new(); limits().shape.max_fields_to_load + 1];
    assert_eq!(
        validate_search_budget(&too_many_fields, &limits())
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );

    let mut too_many_clauses = ordinary_request();
    too_many_clauses.query = Some(Query {
        query: Some(query::Query::Boolean(BooleanQuery {
            must: (0..=limits().shape.max_boolean_clauses)
                .map(|_| all_query())
                .collect(),
            ..Default::default()
        })),
    });
    assert_eq!(
        validate_search_budget(&too_many_clauses, &limits())
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );
}

#[test]
fn request_shape_rejects_depth_node_text_and_vector_expansion() {
    let mut nested = all_query();
    for _ in 0..limits().shape.max_query_depth {
        nested = Query {
            query: Some(query::Query::Boost(Box::new(BoostQuery {
                query: Some(Box::new(nested)),
                boost: 1.0,
            }))),
        };
    }
    let mut excessive_depth = ordinary_request();
    excessive_depth.query = Some(nested);
    assert_eq!(
        validate_search_budget(&excessive_depth, &limits())
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );

    // 1 root + 128 Boolean children + 128 leaves exceeds the node budget,
    // while each Boolean and the aggregate clause count remain legal.
    let branches = (0..limits().shape.max_boolean_clauses)
        .map(|_| Query {
            query: Some(query::Query::Boolean(BooleanQuery {
                must: vec![all_query()],
                ..Default::default()
            })),
        })
        .collect();
    let mut excessive_nodes = ordinary_request();
    excessive_nodes.query = Some(Query {
        query: Some(query::Query::Boolean(BooleanQuery {
            should: branches,
            ..Default::default()
        })),
    });
    assert_eq!(
        validate_search_budget(&excessive_nodes, &limits())
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );

    let mut excessive_text = ordinary_request();
    excessive_text.query = Some(Query {
        query: Some(query::Query::Match(MatchQuery {
            field: "body".to_owned(),
            text: "x".repeat(limits().shape.max_query_text_bytes + 1),
            tokenizer_hint: String::new(),
            proximity_weight: 0.0,
            proximity_window: 0,
            heap_factor: 0.0,
            max_terms: 0,
        })),
    });
    assert_eq!(
        validate_search_budget(&excessive_text, &limits())
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );

    let mut excessive_phrase = ordinary_request();
    excessive_phrase.query = Some(Query {
        query: Some(query::Query::Phrase(crate::proto::PhraseQuery {
            field: "body".to_owned(),
            text: "x".repeat(limits().shape.max_query_text_bytes + 1),
            slop: 0,
            tokenizer_hint: String::new(),
        })),
    });
    assert_eq!(
        validate_search_budget(&excessive_phrase, &limits())
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );

    let mut oversized_hint = ordinary_request();
    oversized_hint.query = Some(Query {
        query: Some(query::Query::Match(MatchQuery {
            field: "body".to_owned(),
            text: "x".to_owned(),
            tokenizer_hint: "en,".repeat(limits().shape.max_query_text_bytes),
            proximity_weight: 0.0,
            proximity_window: 0,
            heap_factor: 0.0,
            max_terms: 0,
        })),
    });
    assert_eq!(
        validate_search_budget(&oversized_hint, &limits())
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );

    let mut excessive_vector = ordinary_request();
    excessive_vector.query = Some(Query {
        query: Some(query::Query::DenseVector(DenseVectorQuery {
            field: "embedding".to_owned(),
            vector: vec![0.0; limits().shape.max_dense_query_dims + 1],
            ..Default::default()
        })),
    });
    assert_eq!(
        validate_search_budget(&excessive_vector, &limits())
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );
}

#[test]
fn metrics_use_only_canonical_schema_labels() {
    let mut builder = summa_core::SchemaBuilder::default();
    builder.add_text_field("title", true, true);
    let mut schema = builder.build();

    assert_eq!(UNKNOWN_INDEX_LABEL, "unknown");
    assert_eq!(canonical_metric_index_label(&schema), UNKNOWN_INDEX_LABEL);
    schema.set_index_name("known-index");
    assert_eq!(canonical_metric_index_label(&schema), "known-index");
}

fn named_l1_request() -> SearchRequest {
    SearchRequest {
        index_name: "l1-test".into(),
        limit: 1,
        query: Some(Query {
            query: Some(query::Query::Fusion(FusionQuery {
                queries: vec![
                    WeightedQuery {
                        name: "title".into(),
                        scope: ScoreScope::Document as i32,
                        query: Some(Query {
                            query: Some(query::Query::Match(MatchQuery {
                                field: "title".into(),
                                text: "candidate".into(),
                                ..Default::default()
                            })),
                        }),
                        ..Default::default()
                    },
                    WeightedQuery {
                        name: "body".into(),
                        scope: ScoreScope::Chunk as i32,
                        query: Some(Query {
                            query: Some(query::Query::Match(MatchQuery {
                                field: "body".into(),
                                text: "hemoglobin".into(),
                                ..Default::default()
                            })),
                        }),
                        ..Default::default()
                    },
                ],
                filters: vec![Query {
                    query: Some(query::Query::Phrase(crate::proto::PhraseQuery {
                        field: "body".into(),
                        text: "red blood cells".into(),
                        ..Default::default()
                    })),
                }],
                candidate_depth: 1,
                ..Default::default()
            })),
        }),
        l1: Some(L1Ranking {
            formula: "body".into(),
            ..Default::default()
        }),
        score_export: Some(ScoreExport::default()),
        fields_to_load: vec!["title".into()],
        ..Default::default()
    }
}

#[tokio::test]
async fn l1_invalid_formula_fails_before_opening_index_or_acquiring_capacity() {
    let temp = tempfile::tempdir().unwrap();
    let service = SearchServiceImpl::new(
        Arc::new(IndexRegistry::new(temp.path().into(), Default::default())),
        1,
        limits(),
    );
    let _permit = try_acquire_search_permit(&service.search_permits).unwrap();
    let mut request = named_l1_request();
    for formula in [
        "body + 0.2 * missing_branch".to_owned(),
        String::new(),
        "1/0".to_owned(),
        format!("{}body{}", "(".repeat(33), ")".repeat(33)),
    ] {
        request.l1.as_mut().unwrap().formula = formula;
        let error = service
            .search(Request::new(request.clone()))
            .await
            .unwrap_err();
        assert_eq!(error.code(), Code::InvalidArgument);
    }
}

#[test]
fn l1_disabled_backfill_rejects_all_passages_before_admission() {
    let mut request = named_l1_request();
    request.l1.as_mut().unwrap().backfill = Some(false);
    request.score_export.as_mut().unwrap().all_passages = true;
    assert!(
        validate_search_budget(&request, &limits())
            .unwrap_err()
            .message()
            .contains("all_passages diagnostics require backfill")
    );
}

#[test]
fn l1_requires_a_formula_and_rejects_ambiguous_branches_and_rank_fusion_options() {
    let request = named_l1_request();
    validate_search_budget(&request, &limits()).unwrap();
    let mut bad = request.clone();
    bad.l1.as_mut().unwrap().formula.clear();
    assert!(validate_search_budget(&bad, &limits()).is_err());
    let mut bad = request.clone();
    bad.l1.as_mut().unwrap().formula = "sqrt(-1)".into();
    assert!(validate_search_budget(&bad, &limits()).is_err());
    let mut bad = request.clone();
    let Some(query::Query::Fusion(fusion)) = bad.query.as_mut().unwrap().query.as_mut() else {
        unreachable!()
    };
    fusion.queries[0].name = "body".into();
    assert!(validate_search_budget(&bad, &limits()).is_err());
    let mut bad = request.clone();
    let Some(query::Query::Fusion(fusion)) = bad.query.as_mut().unwrap().query.as_mut() else {
        unreachable!()
    };
    fusion.rrf_k = 60.0;
    assert!(validate_search_budget(&bad, &limits()).is_err());
    let mut bad = request;
    let Some(query::Query::Fusion(fusion)) = bad.query.as_mut().unwrap().query.as_mut() else {
        unreachable!()
    };
    for branch in &mut fusion.queries {
        branch.score_only = true;
    }
    assert!(validate_search_budget(&bad, &limits()).is_err());
}

#[test]
fn l1_keeps_existing_fusion_combiners_and_rejects_unknown_values() {
    for combiner in 0..=4 {
        let mut request = named_l1_request();
        let Some(query::Query::Fusion(fusion)) = request.query.as_mut().unwrap().query.as_mut()
        else {
            unreachable!()
        };
        fusion.combiner = combiner;
        validate_search_budget(&request, &limits()).unwrap();
    }
    let mut request = named_l1_request();
    let Some(query::Query::Fusion(fusion)) = request.query.as_mut().unwrap().query.as_mut() else {
        unreachable!()
    };
    fusion.combiner = 900;
    assert!(
        validate_search_budget(&request, &limits())
            .unwrap_err()
            .message()
            .contains("unknown fusion combiner")
    );
}

async fn l1_service_fixture() -> (tempfile::TempDir, Arc<IndexRegistry>, SearchServiceImpl) {
    let temp = tempfile::tempdir().unwrap();
    let registry = Arc::new(IndexRegistry::new(temp.path().into(), Default::default()));
    let mut schema = summa_core::Schema::builder();
    let title = schema.add_text_field_with_tokenizer("title", true, true, "simple");
    let body = schema.add_text_field_with_tokenizer("body", true, false, "simple");
    let rerank = schema.add_dense_vector_field("rerank", 2, true, false);
    schema.set_chunked(body, true);
    schema.set_positions(body, summa_core::dsl::PositionMode::TokenPosition);
    registry
        .create_index("l1-test", schema.build())
        .await
        .unwrap();
    let writer = registry.get_writer("l1-test").await.unwrap();
    {
        let mut writer = writer.write().await;
        for (heading, text) in [
            (
                "candidate candidate candidate",
                "red blood cells general medicine",
            ),
            ("candidate", "red blood cells hemoglobin hemoglobin"),
            ("candidate", "hemoglobin hemoglobin hemoglobin hemoglobin"),
        ] {
            let mut document = summa_core::Document::new();
            document.add_text(title, heading);
            document.add_text(body, text);
            document.add_dense_vector(
                rerank,
                if heading.contains("candidate candidate") {
                    vec![1.0, 0.0]
                } else {
                    vec![0.0, 1.0]
                },
            );
            writer.add_document(document).unwrap();
        }
        writer.commit().await.unwrap();
    }
    let index = registry.get_or_open_index("l1-test").await.unwrap();
    index.reader().await.unwrap().reload().await.unwrap();
    let service = SearchServiceImpl::new(registry.clone(), 1, limits());
    (temp, registry, service)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn document_only_nomination_seeds_real_passages_without_organic_body_votes() {
    let (_temp, registry, service) = l1_service_fixture().await;
    for ranked in [false, true] {
        let mut request = named_l1_request();
        request.include_rrf_scores = true;
        if !ranked {
            request.l1 = None;
        }
        request
            .score_export
            .as_mut()
            .unwrap()
            .seed_document_passages = true;
        let Some(query::Query::Fusion(fusion)) = request.query.as_mut().unwrap().query.as_mut()
        else {
            unreachable!()
        };
        fusion.queries[1].score_only = true;
        let response = service
            .search(Request::new(request.clone()))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(response.hits.len(), 1);
        let hit = &response.hits[0];
        assert!(response.seeded_document_passages);
        assert_eq!(hit.address.as_ref().unwrap().doc_id, 0);
        let raw = hit.candidate_scores.as_ref().unwrap();
        assert_eq!(raw.scored_passages, 1);
        assert_eq!(raw.passages[0].ordinal, 0);
        assert_eq!(raw.passages[0].scores["body"], 0.0);
        assert_eq!(hit.rrf_contributions.len(), 1);
        assert!(
            hit.rrf_contributions
                .iter()
                .all(|vote| vote.query_name == "title" && vote.ordinal.is_none())
        );
        request
            .score_export
            .as_mut()
            .unwrap()
            .seed_document_passages = false;
        let unseeded = service
            .search(Request::new(request))
            .await
            .unwrap()
            .into_inner();
        assert!(!unseeded.seeded_document_passages);
        assert!(
            unseeded.hits[0]
                .candidate_scores
                .as_ref()
                .unwrap()
                .passages
                .is_empty()
        );
        assert_eq!(hit.rrf_contributions, unseeded.hits[0].rrf_contributions);
    }
    let mut invalid = named_l1_request();
    invalid
        .score_export
        .as_mut()
        .unwrap()
        .seed_document_passages = true;
    invalid.l1.as_mut().unwrap().backfill = Some(false);
    assert!(validate_search_budget(&invalid, &limits()).is_err());
    registry.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn l1_rpc_backfills_the_union_before_top_k_and_preserves_required_phrases() {
    let (_temp, registry, service) = l1_service_fixture().await;
    let ranked = service
        .search(Request::new(named_l1_request()))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(ranked.ranking_method, "formula_v1");
    assert_eq!(ranked.hits.len(), 1);
    assert_eq!(
        ranked.hits[0].address.as_ref().unwrap().doc_id,
        1,
        "the model selects from the whole union; the quote-less document remains excluded"
    );
    let raw = ranked.hits[0].candidate_scores.as_ref().unwrap();
    assert!(
        raw.document["title"] > 0.0,
        "title score is backfilled although title top-1 nominated another doc"
    );
    assert_eq!(raw.passages[0].scores["body"], ranked.hits[0].score);
    assert_eq!(raw.passages[0].l1_score, Some(ranked.hits[0].score));
    let mut export = named_l1_request();
    export.l1 = None;
    export.limit = 10;
    export.score_export.as_mut().unwrap().all_passages = true;
    let all = service
        .search(Request::new(export))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(all.ranking_method, "feature_export_v2");
    assert_eq!(all.hits.len(), 2);
    let other = all
        .hits
        .iter()
        .find(|hit| hit.address.as_ref().unwrap().doc_id == 0)
        .unwrap();
    assert_eq!(
        other.candidate_scores.as_ref().unwrap().passages[0].scores["body"],
        0.0,
        "a valid nonmatch is exported as zero"
    );
    let mut too_small = named_l1_request();
    too_small.l1 = None;
    assert_eq!(
        service
            .search(Request::new(too_small))
            .await
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );
    let info = service
        .get_index_info(Request::new(GetIndexInfoRequest {
            index_name: "l1-test".into(),
        }))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.candidate_scoring_version, 4);
    assert_eq!(info.binary_retrieval_version, 1);
    assert!(info.unprepared_candidate_fields.is_empty());
    registry.shutdown().await.unwrap();
}

/// `named_l1_request` without its filter, plus a MaxSim branch.
fn late_l1_request(score_depth: u32) -> SearchRequest {
    let mut request = named_l1_request();
    let Some(query::Query::Fusion(fusion)) = request.query.as_mut().unwrap().query.as_mut() else {
        unreachable!()
    };
    fusion.filters.clear();
    fusion.candidate_depth = 3;
    fusion.queries.push(WeightedQuery {
        name: "late".into(),
        scope: ScoreScope::Document as i32,
        score_only: true,
        score_depth,
        query: Some(Query {
            query: Some(query::Query::MaxSim(crate::proto::MaxSimQuery {
                field: "rerank".into(),
                vectors: vec![1.0, 0.0, 0.6, 0.8],
            })),
        }),
        ..Default::default()
    });
    request.limit = 3;
    request.l1.as_mut().unwrap().formula = "late + 0 * title".into();
    request
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn maxsim_branch_ranks_with_the_formula_and_obeys_its_score_depth() {
    let (_temp, registry, service) = l1_service_fixture().await;
    let search = async |request: SearchRequest| {
        let hits = service
            .search(Request::new(request))
            .await
            .unwrap()
            .into_inner()
            .hits;
        hits.into_iter()
            .map(|hit| {
                let late = hit.candidate_scores.unwrap().document.get("late").copied();
                (hit.address.unwrap().doc_id, hit.score, late)
            })
            .collect::<Vec<_>>()
    };
    // Document 0 stores [1, 0], the others [0, 1]: 1 + 0.6 against 0 + 0.8.
    let all = search(late_l1_request(0)).await;
    assert_eq!(all.len(), 3);
    assert_eq!(all[0].0, 0);
    assert!((all[0].1 - 1.6).abs() < 1e-2);
    assert!(all[1..].iter().all(|hit| (hit.1 - 0.8).abs() < 1e-2));
    // The first of each nominating branch: 0 by title, 2 by body.
    let mut first = search(late_l1_request(1)).await;
    first.sort_by_key(|hit| hit.0);
    let scored: Vec<_> = first.iter().map(|hit| hit.2.is_some()).collect();
    assert_eq!(scored, [true, false, true]);

    let mut nominating = late_l1_request(0);
    let mut depth = late_l1_request(4);
    for request in [&mut nominating, &mut depth] {
        let Some(query::Query::Fusion(fusion)) = request.query.as_mut().unwrap().query.as_mut()
        else {
            unreachable!()
        };
        fusion.queries[2].score_only = false;
    }
    for (request, reason) in [(nominating, "score_only"), (depth, "score_depth")] {
        let status = service.search(Request::new(request)).await.unwrap_err();
        assert_eq!(status.code(), Code::InvalidArgument);
        assert!(status.message().contains(reason), "{status}");
    }
    registry.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fusion_fast_only_type_filter_preserves_rrf_formula_and_export_matches() {
    let temp = tempfile::tempdir().unwrap();
    let registry = Arc::new(IndexRegistry::new(temp.path().into(), Default::default()));
    let mut schema = summa_core::Schema::builder();
    let title = schema.add_text_field_with_tokenizer("title", true, false, "simple");
    let body = schema.add_text_field_with_tokenizer("body", true, false, "simple");
    schema.set_chunked(body, true);
    let kind = schema.add_text_field_with_tokenizer("type", false, false, "raw_ci");
    schema.set_fast(kind, true);
    let issued = schema.add_i64_field("issued_at", false, false);
    schema.set_fast(issued, true);
    registry
        .create_index("l1-test", schema.build())
        .await
        .unwrap();
    let writer = registry.get_writer("l1-test").await.unwrap();
    {
        let mut writer = writer.write().await;
        for value in [
            "journal-article",
            "journal-article",
            "journal-article",
            "book",
        ] {
            let mut document = summa_core::Document::new();
            document.add_text(kind, value);
            document.add_i64(issued, 2026);
            document.add_text(
                title,
                if value == "book" {
                    "other"
                } else {
                    "candidate"
                },
            );
            document.add_text(
                body,
                if value == "book" {
                    "other"
                } else {
                    "hemoglobin"
                },
            );
            writer.add_document(document).unwrap();
        }
        writer.commit().await.unwrap();
    }
    let index = registry.get_or_open_index("l1-test").await.unwrap();
    index.reader().await.unwrap().reload().await.unwrap();
    let service = SearchServiceImpl::new(registry.clone(), 1, limits());
    let kind = Query {
        query: Some(query::Query::Term(crate::proto::TermQuery {
            field: "type".into(),
            term: "journal-article".into(),
            ..Default::default()
        })),
    };
    let date = Query {
        query: Some(query::Query::Range(crate::proto::RangeQuery {
            field: "issued_at".into(),
            min_i64: Some(2025),
            ..Default::default()
        })),
    };
    let plain = service
        .search(Request::new(SearchRequest {
            index_name: "l1-test".into(),
            query: Some(kind.clone()),
            limit: 3,
            ..Default::default()
        }))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(plain.hits.len(), 3);
    for mode in ["rrf", "formula", "export", "candidates"] {
        let mut baseline = None;
        for filters in [
            vec![],
            vec![date.clone()],
            vec![kind.clone()],
            vec![date.clone(), kind.clone()],
        ] {
            let mut request = named_l1_request();
            request.limit = 3;
            request.tracing = true;
            request.l1.as_mut().unwrap().formula = "title + body".into();
            if mode != "formula" {
                request.l1 = None;
            }
            if mode == "rrf" || mode == "candidates" {
                request.score_export = None;
            }
            let Some(query::Query::Fusion(fusion)) = request.query.as_mut().unwrap().query.as_mut()
            else {
                unreachable!()
            };
            fusion.filters = filters;
            fusion.candidate_depth = if mode == "rrf" { 0 } else { 3 };
            if mode == "candidates" {
                fusion.method = FusionMethod::FusionCandidates as i32;
            }
            let response = service
                .search(Request::new(request))
                .await
                .unwrap()
                .into_inner();
            assert_eq!(response.hits.len(), 3, "{mode}");
            if let Some(expected) = &baseline {
                assert_eq!(
                    &response.hits, expected,
                    "{mode}: an eligibility-only filter preserves scores and ordinals"
                );
            } else {
                baseline = Some(response.hits.clone());
            }
            let trace = response.trace.unwrap();
            assert!(
                trace.shards[0]
                    .queries
                    .iter()
                    .all(|q| q.candidates.len() == 3),
                "{mode}: all branches retain matching candidates"
            );
        }
    }
    registry.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fusion_exclusion_only_filters_remove_self_before_candidate_selection() {
    let temp = tempfile::tempdir().unwrap();
    let registry = Arc::new(IndexRegistry::new(temp.path().into(), Default::default()));
    let mut schema = summa_core::Schema::builder();
    let title = schema.add_text_field_with_tokenizer("title", true, false, "simple");
    let id = schema.add_text_field_with_tokenizer("id", true, true, "simple");
    registry
        .create_index("l1-test", schema.build())
        .await
        .unwrap();
    let writer = registry.get_writer("l1-test").await.unwrap();
    {
        let mut writer = writer.write().await;
        for (identity, text) in [
            ("self", "candidate candidate candidate"),
            ("allowed", "candidate candidate"),
            ("other", "candidate"),
        ] {
            let mut document = summa_core::Document::new();
            document.add_text(id, identity);
            document.add_text(title, text);
            writer.add_document(document).unwrap();
        }
        writer.commit().await.unwrap();
    }
    let index = registry.get_or_open_index("l1-test").await.unwrap();
    index.reader().await.unwrap().reload().await.unwrap();
    let service = SearchServiceImpl::new(registry, 1, limits());
    for explicit_all in [false, true] {
        for mode in ["rrf", "linear", "export"] {
            for (excluded, expected) in [
                (vec!["self"], Some(1)),
                (vec!["absent"], Some(0)),
                (vec!["self", "allowed", "other"], None),
            ] {
                let mut request = named_l1_request();
                request.fields_to_load = vec!["id".into()];
                request.l1.as_mut().unwrap().formula = "title".into();
                if mode != "linear" {
                    request.l1 = None;
                }
                if mode == "rrf" {
                    request.score_export = None;
                }
                let Some(query::Query::Fusion(fusion)) =
                    request.query.as_mut().unwrap().query.as_mut()
                else {
                    unreachable!()
                };
                fusion.queries.truncate(1);
                fusion.candidate_depth = if mode == "rrf" { 0 } else { 1 };
                fusion.filters = vec![Query {
                    query: Some(query::Query::Boolean(crate::proto::BooleanQuery {
                        must: if explicit_all {
                            vec![Query {
                                query: Some(query::Query::All(crate::proto::AllQuery {})),
                            }]
                        } else {
                            vec![]
                        },
                        must_not: excluded
                            .iter()
                            .map(|value| Query {
                                query: Some(query::Query::Term(crate::proto::TermQuery {
                                    field: "id".into(),
                                    term: (*value).into(),
                                    ..Default::default()
                                })),
                            })
                            .collect(),
                        ..Default::default()
                    })),
                }];
                let result = service
                    .search(Request::new(request))
                    .await
                    .unwrap()
                    .into_inner();
                assert_eq!(
                    result.hits.len(),
                    usize::from(expected.is_some()),
                    "{mode}, {excluded:?}"
                );
                if let Some(expected) = expected {
                    assert_eq!(
                        result.hits[0].address.as_ref().unwrap().doc_id,
                        expected,
                        "{mode}, {excluded:?}"
                    );
                    if mode != "rrf" {
                        let scores = result.hits[0].candidate_scores.as_ref().unwrap();
                        assert_eq!(
                            scores.document.len(),
                            1,
                            "filters must not become scoring features"
                        );
                        assert!(scores.document["title"] > 0.0);
                    }
                }
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rrf_diagnostics_preserve_linear_scores_and_exclude_backfilled_votes() {
    let (_temp, registry, service) = l1_service_fixture().await;
    let plain = service
        .search(Request::new(named_l1_request()))
        .await
        .unwrap()
        .into_inner();
    assert!(plain.hits[0].rrf_score.is_none());
    assert!(plain.hits[0].rrf_contributions.is_empty());
    let mut request = named_l1_request();
    request.include_rrf_scores = true;
    let explained = service
        .search(Request::new(request))
        .await
        .unwrap()
        .into_inner();
    let hit = &explained.hits[0];
    assert_eq!(hit.address, plain.hits[0].address);
    assert_eq!(hit.score.to_bits(), plain.hits[0].score.to_bits());
    assert_eq!(hit.candidate_scores, plain.hits[0].candidate_scores);
    assert_eq!(hit.rrf_score, Some(1.0 / 61.0));
    assert_eq!(hit.rrf_contributions.len(), 1);
    let vote = &hit.rrf_contributions[0];
    assert_eq!(
        (
            vote.query_index,
            vote.query_name.as_str(),
            vote.ordinal,
            vote.rank
        ),
        (1, "body", Some(0), 1)
    );
    assert_eq!(vote.score, 1.0 / 61.0);
    registry.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tracing_keeps_l1_discarded_candidates_and_query_provenance() {
    let (_temp, registry, service) = l1_service_fixture().await;
    let plain = service
        .search(Request::new(named_l1_request()))
        .await
        .unwrap()
        .into_inner();
    assert!(plain.trace.is_none());
    let mut request = named_l1_request();
    request.tracing = true;
    let traced = service
        .search(Request::new(request.clone()))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(traced.hits, plain.hits);
    let trace = traced.trace.unwrap();
    assert_eq!(trace.shards.len(), 1);
    let shard = &trace.shards[0];
    assert_eq!(shard.index_name, "l1-test");
    assert_eq!(shard.queries.len(), 2);
    let Some(query::Query::Fusion(fusion)) = request.query.as_ref().unwrap().query.as_ref() else {
        unreachable!()
    };
    assert_eq!(shard.filters, fusion.filters);
    for (i, branch) in shard.queries.iter().enumerate() {
        assert_eq!(branch.query, fusion.queries[i].query);
        assert_eq!(branch.candidate_depth, 1);
        assert_eq!(branch.candidates.len(), 1);
        assert_eq!(
            branch.candidates[0].address.as_ref().unwrap().doc_id,
            i as u32
        );
    }
    assert_eq!(shard.selected.len(), 1);
    assert_eq!(shard.selected[0].address, plain.hits[0].address);
    assert!(
        traced.fusion_candidates.is_empty(),
        "trace holds nomination data once"
    );
    request.include_rrf_scores = true;
    let both = service
        .search(Request::new(request))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(both.trace, Some(trace));
    assert!(both.fusion_candidates.is_empty());
    assert_eq!(both.hits[0].rrf_contributions.len(), 1);
    registry.shutdown().await.unwrap();
}

#[test]
fn rrf_request_rejects_partial_scoring_and_nonfusion_before_admission() {
    let mut request = named_l1_request();
    request.include_rrf_scores = true;
    request.time_budget_ms = 1;
    assert!(
        validate_search_budget(&request, &limits())
            .unwrap_err()
            .message()
            .contains("complete")
    );
    request.time_budget_ms = 0;
    request.l1 = None;
    request.score_export = None;
    request.query = Some(Query {
        query: Some(query::Query::All(crate::proto::AllQuery {})),
    });
    assert!(
        validate_search_budget(&request, &limits())
            .unwrap_err()
            .message()
            .contains("fusion")
    );
}

#[test]
fn trace_budget_counts_discarded_candidates_and_encoded_query_metadata() {
    let mut budget = response::SearchResponseBudget::with_maximum(512);
    let oversized = vec![
        summa_core::query::SearchResult {
            segment_id: 1,
            doc_id: 0,
            score: 1.0,
            positions: Vec::new()
        };
        summa_core::query::MAX_FUSION_CANDIDATE_SLOTS + 1
    ];
    assert!(
        candidate_scoring::export_candidates(&oversized, &mut budget)
            .unwrap_err()
            .message()
            .contains("candidate")
    );
    let response = SearchResponse {
        trace: Some(SearchTrace {
            shards: vec![ShardSearchTrace {
                index_name: "x".repeat(513),
                ..Default::default()
            }],
        }),
        ..Default::default()
    };
    assert!(
        response::SearchResponseBudget::with_maximum(512)
            .check_response(&response)
            .is_err()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rrf_and_tracing_preserve_reranker_selection_and_pre_rerank_votes() {
    let (_temp, registry, service) = l1_service_fixture().await;
    let mut request = named_l1_request();
    request.l1 = None;
    request.score_export = None;
    request.candidate_limit = 2;
    let Some(query::Query::Fusion(fusion)) = request.query.as_mut().unwrap().query.as_mut() else {
        unreachable!()
    };
    fusion.candidate_depth = 0;
    request.reranker = Some(Reranker {
        field: "rerank".into(),
        vector: vec![1.0, 0.0],
        ..Default::default()
    });
    let plain = service
        .search(Request::new(request.clone()))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(plain.hits[0].address.as_ref().unwrap().doc_id, 0);
    request.include_rrf_scores = true;
    request.tracing = true;
    let traced = service
        .search(Request::new(request))
        .await
        .unwrap()
        .into_inner();
    let hit = &traced.hits[0];
    assert_eq!(hit.address, plain.hits[0].address);
    assert_eq!(hit.score.to_bits(), plain.hits[0].score.to_bits());
    assert_eq!(hit.rrf_score, Some(1.0 / 61.0));
    assert_eq!(hit.rrf_contributions.len(), 1);
    assert_eq!(hit.rrf_contributions[0].query_name, "title");
    let shard = &traced.trace.unwrap().shards[0];
    assert_eq!(shard.queries[0].candidates.len(), 2);
    assert_eq!(
        shard.queries[1].candidates[0]
            .address
            .as_ref()
            .unwrap()
            .doc_id,
        1
    );
    assert_eq!(shard.selected[0].address, hit.address);
    registry.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rrf_in_symbolic_formula_participates_before_passage_selection() {
    let (_temp, registry, service) = l1_service_fixture().await;
    let mut request = named_l1_request();
    request.limit = 2;
    let Some(query::Query::Fusion(fusion)) = request.query.as_mut().unwrap().query.as_mut() else {
        unreachable!()
    };
    fusion.candidate_depth = 2;
    let base = service
        .search(Request::new(request.clone()))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(base.hits[0].address.as_ref().unwrap().doc_id, 1);
    request.include_rrf_scores = true;
    request.tracing = true;
    for weight in [0.0, 3.0, -1000.0] {
        request.l1.as_mut().unwrap().formula = format!("body + {weight} * rrf");
        let result = service
            .search(Request::new(request.clone()))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(result.ranking_method, "formula_v1");
        assert_eq!(
            result.hits[0].address.as_ref().unwrap().doc_id,
            if weight < 0.0 { 0 } else { 1 }
        );
        for hit in &result.hits {
            let original = base
                .hits
                .iter()
                .find(|old| old.address == hit.address)
                .unwrap();
            let expected_rrf: f32 = if hit.address.as_ref().unwrap().doc_id == 0 {
                1.0 / 61.0
            } else {
                1.0 / 61.0 + 1.0 / 62.0
            };
            assert_eq!(hit.rrf_score, Some(expected_rrf));
            assert_eq!(
                hit.score,
                (f64::from(original.score) + weight * f64::from(expected_rrf)) as f32
            );
            let raw = hit.candidate_scores.as_ref().unwrap();
            let before = original.candidate_scores.as_ref().unwrap();
            assert_eq!(raw.document, before.document);
            for row in &raw.passages {
                let old = before
                    .passages
                    .iter()
                    .find(|old| old.ordinal == row.ordinal)
                    .unwrap();
                assert_eq!(row.scores, old.scores);
                let rrf: f32 = hit
                    .rrf_contributions
                    .iter()
                    .filter(|vote| vote.ordinal.is_none() || vote.ordinal == Some(row.ordinal))
                    .map(|vote| vote.score)
                    .sum();
                assert_eq!(
                    row.l1_score.unwrap(),
                    (f64::from(old.l1_score.unwrap()) + weight * f64::from(rrf)) as f32
                );
                assert_eq!(
                    hit.ordinal_scores
                        .iter()
                        .find(|score| score.ordinal == row.ordinal)
                        .unwrap()
                        .score,
                    row.l1_score.unwrap()
                );
            }
        }
    }
    request.l1.as_mut().unwrap().formula = "1 / 0".into();
    assert_eq!(
        service
            .search(Request::new(request))
            .await
            .unwrap_err()
            .code(),
        Code::InvalidArgument
    );
    registry.shutdown().await.unwrap();
}

#[tokio::test]
async fn payload_backends_hydrate_rpc_results_and_survive_other_index_deletion() {
    use summa_core::directories::{PayloadReadBackend, PayloadReadService};
    let mut backends = vec![PayloadReadBackend::Pool];
    if cfg!(all(target_os = "linux", feature = "io-uring")) {
        backends.push(PayloadReadBackend::IoUring);
    }
    for backend in backends {
        let temp = tempfile::tempdir().unwrap();
        let payload = PayloadReadService::with_buffer_budget(backend, 8 * 1024 * 1024).unwrap();
        let registry = Arc::new(
            IndexRegistry::new(
                temp.path().into(),
                summa_core::IndexConfig {
                    num_threads: 1,
                    num_indexing_threads: 1,
                    store_cache_budget_bytes: 0,
                    ..Default::default()
                },
            )
            .with_payload_reads(Some(payload.clone()), false),
        );
        let mut schema = summa_core::SchemaBuilder::default();
        let body = schema.add_text_field("body", true, true);
        let schema = schema.build();
        for name in ["first", "second"] {
            registry.create_index(name, schema.clone()).await.unwrap();
            let writer = registry.get_writer(name).await.unwrap();
            let mut writer = writer.write().await;
            for _ in 0..40 {
                let mut document = summa_core::Document::new();
                document.add_text(body, "payload value");
                writer.add_document(document).unwrap();
            }
            writer.commit().await.unwrap();
        }
        let rpc = SearchServiceImpl::new(registry.clone(), 2, SearchLimits::default());
        let request = || {
            Request::new(SearchRequest {
                index_name: "second".into(),
                query: Some(all_query()),
                limit: 40,
                fields_to_load: vec!["body".into()],
                ..Default::default()
            })
        };
        let first = rpc.search(request()).await.unwrap().into_inner();
        assert_eq!(first.hits.len(), 40);
        for hit in &first.hits {
            assert_eq!(hit.fields.len(), 1);
            assert_eq!(hit.fields["body"].values.len(), 1);
            assert_eq!(
                hit.fields["body"].values[0].value,
                Some(crate::proto::field_value::Value::Text(
                    "payload value".into()
                ))
            );
        }
        assert!(payload.stats().submitted > 0);
        registry
            .begin_delete("first")
            .await
            .unwrap()
            .complete()
            .await
            .unwrap();
        assert!(!temp.path().join("first").exists());
        let after = rpc.search(request()).await.unwrap().into_inner();
        assert_eq!(first.hits, after.hits);
        registry.shutdown().await.unwrap();
        assert_eq!(payload.stats().active, 0);
        assert_eq!(payload.stats().idle_buffer_bytes, 0);
        assert_eq!(payload.stats().quarantined_bytes, 0);
    }
}

/// 70 filler tokens shared by every document: a query over all of them plus
/// one rare token exceeds `MAX_QUERY_TERMS` with the rare token last.
fn match_cap_fillers() -> Vec<String> {
    (0..69).map(|i| format!("filler{i}")).collect()
}

/// "common" is in every document, "mid" in half, "rare" only in doc 7.
/// `capped` repeats `body` with a schema-level `query<max_terms: 1>`.
async fn match_cap_fixture() -> (tempfile::TempDir, Arc<IndexRegistry>, SearchServiceImpl) {
    let temp = tempfile::tempdir().unwrap();
    let registry = Arc::new(IndexRegistry::new(temp.path().into(), Default::default()));
    let mut schema = summa_core::Schema::builder();
    let body = schema.add_text_field_with_tokenizer("body", true, true, "simple");
    let capped = schema.add_text_field_with_tokenizer("capped", true, false, "simple");
    schema.set_text_max_terms(capped, Some(1));
    registry
        .create_index("match-cap", schema.build())
        .await
        .unwrap();
    let writer = registry.get_writer("match-cap").await.unwrap();
    {
        let mut writer = writer.write().await;
        for doc in 0..8 {
            let mut words = vec!["common".to_string()];
            if doc % 2 == 0 {
                words.push("mid".into());
            }
            if doc == 7 {
                words.push("rare".into());
            }
            words.extend(match_cap_fillers());
            let text = words.join(" ");
            let mut document = summa_core::Document::new();
            document.add_text(body, &text);
            document.add_text(capped, &text);
            writer.add_document(document).unwrap();
        }
        writer.commit().await.unwrap();
    }
    let index = registry.get_or_open_index("match-cap").await.unwrap();
    index.reader().await.unwrap().reload().await.unwrap();
    let service = SearchServiceImpl::new(registry.clone(), 1, limits());
    (temp, registry, service)
}

fn match_query(field: &str, text: &str, max_terms: u32) -> Query {
    Query {
        query: Some(query::Query::Match(MatchQuery {
            field: field.into(),
            text: text.into(),
            max_terms,
            ..Default::default()
        })),
    }
}

async fn converted_match(
    registry: &IndexRegistry,
    query: &Query,
    rarity: Option<crate::converters::TermRarity<'_>>,
) -> String {
    let index = registry.get_or_open_index("match-cap").await.unwrap();
    let searcher = index.reader().await.unwrap().searcher().await.unwrap();
    let rarity = rarity.unwrap_or(crate::converters::TermRarity::Index(
        searcher.global_stats(),
    ));
    crate::converters::convert_query_with_rarity(
        query,
        searcher.schema(),
        Some(searcher.global_stats()),
        rarity,
        None,
        &QueryShapeLimits::default(),
    )
    .unwrap()
    .to_string()
}

async fn match_hits(service: &SearchServiceImpl, query: Query) -> Vec<(u32, u32)> {
    let response = service
        .search(Request::new(SearchRequest {
            index_name: "match-cap".into(),
            query: Some(query),
            limit: 10,
            ..Default::default()
        }))
        .await
        .unwrap()
        .into_inner();
    response
        .hits
        .iter()
        .map(|hit| (hit.address.as_ref().unwrap().doc_id, hit.score.to_bits()))
        .collect()
}

/// `MatchQuery.max_terms` is resolved once, at conversion, against
/// index-wide document frequencies: the result is the plain query over the
/// rarest tokens (no per-segment `~max_terms` marker that would disable the
/// text fast paths and L1 decomposition) and scores like that query.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn match_max_terms_keeps_the_index_rarest_tokens_as_a_plain_query() {
    let (_temp, registry, service) = match_cap_fixture().await;
    let capped = match_query("body", "common mid rare", 1);
    let rare = match_query("body", "rare", 0);
    let converted = converted_match(&registry, &capped, None).await;
    assert_eq!(converted, converted_match(&registry, &rare, None).await);
    assert!(!converted.contains("max_terms"), "{converted}");
    assert_eq!(
        match_hits(&service, capped).await,
        match_hits(&service, rare).await
    );
    let two = converted_match(&registry, &match_query("body", "common mid rare", 2), None).await;
    assert_eq!(
        two,
        converted_match(&registry, &match_query("body", "mid rare", 0), None).await,
        "kept tokens retain query order"
    );
    registry.shutdown().await.unwrap();
}

/// Behind the broker every shard ranks rarity by the same cross-shard
/// statistics, so all shards keep the same tokens.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn match_max_terms_ranks_by_broker_statistics_when_supplied() {
    let (_temp, registry, _service) = match_cap_fixture().await;
    let index = registry.get_or_open_index("match-cap").await.unwrap();
    let schema = index.schema().clone();
    let body = schema.get_field("body").unwrap();
    let mut builder = summa_core::query::GlobalStatsBuilder::new();
    builder.total_docs = 1000;
    builder.add_text_df(body, "common".into(), 1);
    builder.add_text_df(body, "mid".into(), 500);
    builder.add_text_df(body, "rare".into(), 900);
    let shared = builder.build(0);
    let converted = converted_match(
        &registry,
        &match_query("body", "common mid rare", 1),
        Some(crate::converters::TermRarity::Shared(&shared)),
    )
    .await;
    assert_eq!(
        converted,
        converted_match(&registry, &match_query("body", "common", 0), None).await
    );
    registry.shutdown().await.unwrap();
}

/// Statistics collection sees every token of a capped match query: the
/// broker must merge frequencies for all of them before shards choose.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn text_stats_report_every_token_of_a_capped_match_query() {
    let (_temp, registry, service) = match_cap_fixture().await;
    let stats = service
        .get_text_stats(Request::new(GetTextStatsRequest {
            index_name: "match-cap".into(),
            query: Some(match_query("body", "common mid rare", 1)),
        }))
        .await
        .unwrap()
        .into_inner()
        .stats
        .unwrap();
    let mut terms: Vec<String> = stats.fields[0]
        .terms
        .iter()
        .map(|term| String::from_utf8(term.term.clone()).unwrap())
        .collect();
    terms.sort();
    assert_eq!(terms, ["common", "mid", "rare"]);
    registry.shutdown().await.unwrap();
}

/// A text field's `query<max_terms: N>` caps match queries that leave
/// `max_terms` unset; an explicit request value overrides it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn schema_max_terms_caps_match_queries_unless_the_request_overrides_it() {
    let (_temp, registry, _service) = match_cap_fixture().await;
    assert_eq!(
        converted_match(
            &registry,
            &match_query("capped", "common mid rare", 0),
            None
        )
        .await,
        converted_match(&registry, &match_query("capped", "rare", 0), None).await
    );
    assert_eq!(
        converted_match(
            &registry,
            &match_query("capped", "common mid rare", 2),
            None
        )
        .await,
        // The expected side needs an explicit cap too, or the schema's 1 applies.
        converted_match(&registry, &match_query("capped", "mid rare", 2), None).await
    );
    registry.shutdown().await.unwrap();
}

/// Without a request or schema cap a long match query keeps its
/// `DEFAULT_TEXT_MAX_TERMS` rarest tokens; an explicit cap may reach the
/// engine's `MAX_QUERY_TERMS`. Either way the discriminating token at the end
/// survives.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn long_match_queries_keep_the_rarest_tokens_by_default_and_up_to_the_engine_limit() {
    let (_temp, registry, service) = match_cap_fixture().await;
    let mut words = match_cap_fillers();
    words.push("rare".into());
    let text = words.join(" ");
    for (max_terms, kept) in [
        (0, summa_core::query::DEFAULT_TEXT_MAX_TERMS),
        (64, summa_core::query::MAX_QUERY_TERMS),
    ] {
        let long = match_query("body", &text, max_terms);
        let converted = converted_match(&registry, &long, None).await;
        assert_eq!(converted.matches("Term(").count(), kept, "{converted}");
        assert!(converted.contains("\"rare\""), "{converted}");
        assert_eq!(match_hits(&service, long).await[0].0, 7);
    }
    registry.shutdown().await.unwrap();
}

#[tokio::test]
async fn ordinal_window_shape_is_validated_before_index_open() {
    let temp = tempfile::tempdir().unwrap();
    let service = SearchServiceImpl::new(
        Arc::new(IndexRegistry::new(temp.path().into(), Default::default())),
        1,
        limits(),
    );
    let window = |fields: &[&str], top, radius| OrdinalWindow {
        fields: fields.iter().map(|field| field.to_string()).collect(),
        top,
        radius,
    };
    for (window, expected) in [
        (window(&[], 5, 1), "must name at least one field"),
        (
            window(&["uris"], 5, 1),
            "'uris' must also be in fields_to_load",
        ),
        (window(&["span"], 0, 1), "top must be 1..=64"),
        (window(&["span"], 65, 1), "top must be 1..=64"),
        (window(&["span"], 5, 17), "radius must be at most 16"),
    ] {
        let error = service
            .search(Request::new(SearchRequest {
                index_name: "absent".into(),
                query: Some(all_query()),
                fields_to_load: vec!["span".into()],
                ordinal_window: Some(window),
                ..Default::default()
            }))
            .await
            .unwrap_err();
        assert_eq!(error.code(), Code::InvalidArgument);
        assert!(error.message().contains(expected), "{error}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ordinal_window_returns_only_values_near_the_best_ordinals() {
    let temp = tempfile::tempdir().unwrap();
    let registry = Arc::new(IndexRegistry::new(temp.path().into(), Default::default()));
    let mut schema = summa_core::Schema::builder();
    let binary = schema.add_binary_dense_vector_field("binary", 8, true, true);
    schema.set_multi(binary, true);
    registry
        .create_index("window-test", schema.build())
        .await
        .unwrap();
    let writer = registry.get_writer("window-test").await.unwrap();
    {
        let mut writer = writer.write().await;
        let mut document = summa_core::Document::new();
        for ordinal in 0..2000 {
            document.add_binary_dense_vector(binary, vec![if ordinal == 1000 { 255 } else { 0 }]);
        }
        writer.add_document(document).unwrap();
        writer.commit().await.unwrap();
    }
    let index = registry.get_or_open_index("window-test").await.unwrap();
    index.reader().await.unwrap().reload().await.unwrap();
    let service = SearchServiceImpl::new(registry.clone(), 1, limits());
    let search = |ordinal_window: Option<OrdinalWindow>| {
        let service = &service;
        async move {
            service
                .search(Request::new(SearchRequest {
                    index_name: "window-test".into(),
                    limit: 1,
                    query: Some(Query {
                        query: Some(query::Query::BinaryDenseVector(
                            crate::proto::BinaryDenseVectorQuery {
                                field: "binary".into(),
                                vector: vec![255],
                                combiner: crate::proto::MultiValueCombiner::CombinerMax as i32,
                                max_ordinals_per_doc: 3,
                                ..Default::default()
                            },
                        )),
                    }),
                    fields_to_load: vec!["binary".into()],
                    ordinal_window,
                    ..Default::default()
                }))
                .await
                .unwrap()
                .into_inner()
        }
    };

    let whole = search(None).await;
    let field = &whole.hits[0].fields["binary"];
    assert_eq!(field.values.len(), 2000);
    assert!(field.ordinals.is_empty());

    let windowed = search(Some(OrdinalWindow {
        fields: vec!["binary".into()],
        top: 1,
        radius: 1,
    }))
    .await;
    let hit = &windowed.hits[0];
    assert!(hit.ordinal_scores.iter().any(|row| row.ordinal == 1000));
    let field = &hit.fields["binary"];
    assert_eq!(field.ordinals, vec![999, 1000, 1001]);
    assert_eq!(field.values.len(), 3);
    registry.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn common_filter_obeys_broker_rarity() {
    let (_temp, registry, service) = match_cap_fixture().await;
    let index = registry.get_or_open_index("match-cap").await.unwrap();
    let schema = index.schema();
    let field = schema.get_field("body").unwrap();
    let mut builder = summa_core::query::GlobalStatsBuilder::new();
    builder.total_docs = 1000;
    builder.set_text_corpus_size(field, 1000);
    builder.set_avg_field_len(field, 71.0);
    builder.add_text_df(field, "common".into(), 8);
    builder.add_text_df(field, "rare".into(), 900);
    let stats = text_stats_to_proto(&builder.build(0), &schema);
    let answer = service
        .search(Request::new(SearchRequest {
            index_name: "match-cap".into(),
            limit: 10,
            text_stats: Some(stats),
            query: Some(Query {
                query: Some(query::Query::Fusion(FusionQuery {
                    queries: vec![WeightedQuery {
                        query: Some(match_query("body", "common", 0)),
                        ..Default::default()
                    }],
                    filters: vec![match_query("body", "common rare", 1)],
                    method: FusionMethod::FusionCandidates as i32,
                    ..Default::default()
                })),
            }),
            ..Default::default()
        }))
        .await
        .unwrap()
        .into_inner();
    registry.shutdown().await.unwrap();
    assert_eq!(answer.hits.len(), 8);
}

#[test]
fn ordinary_fusion_rejects_an_ignored_time_budget() {
    let mut request = named_l1_request();
    request.l1 = None;
    request.score_export = None;
    request.time_budget_ms = 1;
    assert!(
        validate_search_budget(&request, &limits())
            .unwrap_err()
            .message()
            .contains("time_budget_ms")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ordinary_fusion_uses_shared_bm25_with_and_without_tracing() {
    let (_temp, registry, service) = match_cap_fixture().await;
    let schema = registry
        .get_or_open_index("match-cap")
        .await
        .unwrap()
        .schema();
    let field = schema.get_field("body").unwrap();
    let mut builder = summa_core::query::GlobalStatsBuilder::new();
    builder.total_docs = 1000;
    builder.set_text_corpus_size(field, 1000);
    builder.set_avg_field_len(field, 71.0);
    builder.add_text_df(field, "mid".into(), 4);
    builder.add_text_df(field, "rare".into(), 900);
    let mut request = SearchRequest {
        index_name: "match-cap".into(),
        limit: 5,
        query: Some(Query {
            query: Some(query::Query::Fusion(FusionQuery {
                queries: vec![WeightedQuery {
                    query: Some(match_query("body", "mid rare", 0)),
                    ..Default::default()
                }],
                ..Default::default()
            })),
        }),
        ..Default::default()
    };
    let local = service
        .search(Request::new(request.clone()))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(local.hits[0].address.as_ref().unwrap().doc_id, 7);
    request.text_stats = Some(text_stats_to_proto(&builder.build(0), &schema));
    let plain = service
        .search(Request::new(request.clone()))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(plain.hits[4].address.as_ref().unwrap().doc_id, 7);
    request.tracing = true;
    let traced = service
        .search(Request::new(request))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(plain.hits, traced.hits);
    registry.shutdown().await.unwrap();
}
