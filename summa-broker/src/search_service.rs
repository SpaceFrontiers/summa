//! SearchService routing: reads go to a routable replica of the shard
//! hosting the index. Pointwise queries are forwarded; top-level fusion is
//! coordinated using the core-owned scoring and fusion algorithms.
//!
//! A partitioned index fans reads out: `Search` first collects the text
//! statistics of the query's terms from every partition and sends the sum
//! back with each partition's request (so BM25 scores are comparable across
//! partitions), then uses `ranking` for global fusion/L1 selection or
//! `partition::merge_search_responses` for comparable pointwise scores. `GetDocument` asks every
//! partition, `GetIndexInfo` and `GetTextStats` aggregate.
//!
//! With `--partial-partition-reads`, `Search` and `GetTextStats` skip
//! partitions without a routable replica or answering UNAVAILABLE and report
//! them in `missing_partitions`; statistics and hits then come from the same
//! remaining partitions. Any other failure, or losing every partition, still
//! fails the read.

use std::sync::Arc;
use std::time::Instant;

use tonic::{Request, Response, Status};

use crate::client::{capacity_exhausted, forward_timeout};
use crate::context::{BrokerContext, code_label};
use crate::metrics as m;
use crate::partition;
use crate::routes::{Route, Target, record_backend, record_partial};
use summa_broker::proto::summa::search_service_server::SearchService;
use summa_broker::proto::summa::{
    GetDocumentRequest, GetDocumentResponse, GetIndexInfoRequest, GetIndexInfoResponse,
    GetTextStatsRequest, GetTextStatsResponse, SearchRequest, SearchResponse,
};

/// summa-server refuses result windows above this; a partitioned search
/// widens every partition's window to `offset + limit`, which must fit.
const MAX_PARTITION_WINDOW: u32 = 10_000;

pub struct BrokerSearchService {
    pub ctx: Arc<BrokerContext>,
}

/// Await every partition call in order. With a straggler budget, the calls
/// still running `budget` after the first success are cancelled and replaced
/// by `straggled(i)`, so a partial read answers from the partitions that kept
/// up instead of waiting out the client deadline for a slow one.
async fn gather<R, F>(
    calls: Vec<F>,
    straggler: Option<std::time::Duration>,
    succeeded: impl Fn(&R) -> bool,
    straggled: impl Fn(usize) -> R,
) -> Vec<R>
where
    F: std::future::Future<Output = R>,
{
    use futures::StreamExt;
    let Some(budget) = straggler else {
        return futures::future::join_all(calls).await;
    };
    let total = calls.len();
    let mut pending: futures::stream::FuturesUnordered<_> = calls
        .into_iter()
        .enumerate()
        .map(|(i, call)| async move { (i, call.await) })
        .collect();
    let mut results: Vec<Option<R>> = (0..total).map(|_| None).collect();
    let mut deadline: Option<tokio::time::Instant> = None;
    loop {
        let next = match deadline {
            Some(at) => match tokio::time::timeout_at(at, pending.next()).await {
                Ok(next) => next,
                Err(_) => break,
            },
            None => pending.next().await,
        };
        let Some((i, result)) = next else { break };
        if deadline.is_none() && succeeded(&result) {
            deadline = Some(tokio::time::Instant::now() + budget);
        }
        results[i] = Some(result);
    }
    results
        .into_iter()
        .enumerate()
        .map(|(i, result)| result.unwrap_or_else(|| straggled(i)))
        .collect()
}

fn straggled_status(budget: Option<std::time::Duration>) -> Status {
    Status::unavailable(format!(
        "partition did not answer within {} ms of the first partition",
        budget.map_or(0, |budget| budget.as_millis())
    ))
}

/// Whether a failed partition may be left out of a partial read.
fn partition_droppable(partial: bool, route: &Route, status: &Status) -> bool {
    partial && route.is_partitioned() && status.code() == tonic::Code::Unavailable
}

/// One unary read RPC sent whole to every target of the route. All must
/// succeed, except that a partial read (`$partial`) drops partitions that
/// answer UNAVAILABLE and returns their shards; it fails if none answers.
macro_rules! forward_read {
    ($self:ident, $req:expr, $timeout:expr, $route:expr, $method:ident, $rpc_name:literal, $partial:expr) => {{
        let req = $req;
        let index_name = req.index_name.clone();
        let route: &Route = $route;
        let calls: Vec<_> = route
            .targets()
            .iter()
            .map(|target| {
                let mut outbound = Request::new(req.clone());
                if let Some(t) = $timeout {
                    outbound.set_timeout(t);
                }
                let mut client = target.channels.search.clone();
                let target: Target = target.clone();
                async move {
                    let started = Instant::now();
                    let result = client.$method(outbound).await;
                    (target, started, result)
                }
            })
            .collect();
        let straggler = if $partial {
            $self.ctx.partition_straggler
        } else {
            None
        };
        let gathered = gather(
            calls,
            straggler,
            |(_, _, result)| result.is_ok(),
            |i| {
                (
                    route.targets()[i].clone(),
                    Instant::now(),
                    Err(straggled_status(straggler)),
                )
            },
        )
        .await;
        let mut responses = Vec::with_capacity(route.targets().len());
        let mut lost: Vec<String> = Vec::new();
        let mut last_failure = None;
        for (target, started, result) in gathered {
            let code = result
                .as_ref()
                .map(|_| tonic::Code::Ok)
                .unwrap_or_else(|s| s.code());
            record_backend(&target.backend_id, $rpc_name, started, code);
            match result {
                Ok(response) => responses.push(response.into_inner()),
                Err(status) if partition_droppable($partial, route, &status) => {
                    lost.push(target.shard.clone());
                    last_failure = Some(partition::partition_failure(
                        &index_name,
                        &target.shard,
                        status,
                    ));
                }
                Err(status) if route.is_partitioned() => {
                    return Err(partition::partition_failure(
                        &index_name,
                        &target.shard,
                        status,
                    ));
                }
                Err(status) => return Err(status),
            }
        }
        match last_failure {
            Some(failure) if responses.is_empty() => Err(failure),
            _ => Ok::<_, Status>((responses, lost)),
        }
    }};
}

impl BrokerSearchService {
    /// Admission for one search on every target of the route: try_acquire
    /// (never queue), so overload is reported immediately with the same
    /// message summa-server uses.
    fn admit(
        &self,
        index_name: &str,
        route: &Route,
    ) -> Result<Vec<tokio::sync::OwnedSemaphorePermit>, Status> {
        let mut permits = Vec::with_capacity(route.targets().len() + 1);
        if let Some(global) = &self.ctx.global_search_permits {
            permits.push(global.clone().try_acquire_owned().map_err(|_| {
                metrics::counter!(
                    m::ADMISSION_REJECTED,
                    "index" => index_name.to_string(), "scope" => "global"
                )
                .increment(1);
                capacity_exhausted()
            })?);
        }
        for target in route.targets() {
            permits.push(
                target
                    .channels
                    .search_permits
                    .clone()
                    .try_acquire_owned()
                    .map_err(|_| {
                        metrics::counter!(
                            m::ADMISSION_REJECTED,
                            "index" => index_name.to_string(), "scope" => "backend"
                        )
                        .increment(1);
                        capacity_exhausted()
                    })?,
            );
        }
        Ok(permits)
    }

    /// Returns the route narrowed to the partitions that supplied statistics,
    /// so a partial read scores and searches the same partitions.
    async fn attach_text_stats(
        &self,
        req: &mut SearchRequest,
        timeout: Option<std::time::Duration>,
        route: &Route,
    ) -> Result<Route, Status> {
        // Shared BM25 statistics: every partition scores with the sum.
        if req.text_stats.is_none()
            && let Some(query) = req.query.as_ref().and_then(partition::text_stats_query)
        {
            let (stats, lost) = forward_read!(
                self,
                GetTextStatsRequest {
                    index_name: req.index_name.clone(),
                    query: Some(query),
                },
                timeout,
                route,
                get_text_stats,
                "get_text_stats",
                self.ctx.partial_partition_reads
            )?;
            let stats = stats
                .into_iter()
                .map(|response| {
                    response.stats.ok_or_else(|| {
                        Status::failed_precondition("a shard omitted requested BM25 statistics")
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            req.text_stats = Some(partition::merge_text_stats(stats));
            return Ok(route.without(&lost));
        }
        Ok(route.clone())
    }

    async fn search_coordinated(
        &self,
        req: SearchRequest,
        timeout: Option<std::time::Duration>,
        route: &Route,
        permits: Vec<tokio::sync::OwnedSemaphorePermit>,
    ) -> Result<SearchResponse, Status> {
        let started = Instant::now();
        let mut plan = crate::ranking::CoordinatorPlan::new(
            req,
            route.targets().len(),
            self.ctx.coordinator_max_transfer,
        )?;
        let planned = route.targets().len();
        let route = &self
            .attach_text_stats(&mut plan.shard_request, timeout, route)
            .await?;
        // The plan counts the routed targets; partitions unroutable before the
        // statistics round were never part of it.
        plan.lose_shards(planned - route.targets().len())?;
        let partial = self.ctx.partial_partition_reads;
        let remaining = || {
            timeout
                .map(|budget| {
                    budget
                        .checked_sub(started.elapsed())
                        .filter(|duration| !duration.is_zero())
                        .ok_or_else(|| {
                            Status::deadline_exceeded("coordinator search deadline expired")
                        })
                })
                .transpose()
        };
        let rpc_timeout = remaining()?;
        // Bound the sum of concurrently decoded responses, including compressed
        // transports. No unbounded per-shard allowance is multiplied by fan-out.
        let decode_limit = self.ctx.coordinator_max_transfer / route.targets().len();
        let tracing = plan.shard_request.tracing;
        let calls: Vec<_> = route
            .targets()
            .iter()
            .map(|target| {
                let mut outbound = Request::new(plan.shard_request.clone());
                let index_name = plan.shard_request.index_name.clone();
                if let Some(timeout) = rpc_timeout {
                    outbound.set_timeout(timeout);
                }
                let mut client = target
                    .channels
                    .search
                    .clone()
                    .max_decoding_message_size(decode_limit);
                async move {
                    let call_started = Instant::now();
                    let result = client.search(outbound).await;
                    let code = result
                        .as_ref()
                        .map(|_| tonic::Code::Ok)
                        .unwrap_or_else(|status| status.code());
                    record_backend(&target.backend_id, "search", call_started, code);
                    let shard = target.shard.clone();
                    let result = result
                        .and_then(|response| {
                            let mut response = response.into_inner();
                            crate::ranking::stamp_trace(
                                &mut response,
                                &target.shard,
                                &target.backend_id,
                                tracing,
                            )?;
                            Ok(response)
                        })
                        .map_err(|status| {
                            if route.is_partitioned() {
                                partition::partition_failure(&index_name, &target.shard, status)
                            } else {
                                status
                            }
                        });
                    (shard, result)
                }
            })
            .collect();
        let straggler = if partial {
            self.ctx.partition_straggler
        } else {
            None
        };
        let gathered = gather(
            calls,
            straggler,
            |(_, result)| result.is_ok(),
            |i| {
                let shard = &route.targets()[i].shard;
                (
                    shard.clone(),
                    Err(partition::partition_failure(
                        &plan.shard_request.index_name,
                        shard,
                        straggled_status(straggler),
                    )),
                )
            },
        )
        .await;
        let mut responses = Vec::with_capacity(route.targets().len());
        let mut lost = Vec::new();
        let mut last_failure = None;
        for (shard, result) in gathered {
            match result {
                Ok(response) => responses.push(response),
                Err(status) if partition_droppable(partial, route, &status) => {
                    lost.push(shard);
                    last_failure = Some(status);
                }
                Err(status) => return Err(status),
            }
        }
        if responses.is_empty()
            && let Some(failure) = last_failure
        {
            return Err(failure);
        }
        plan.lose_shards(lost.len())?;
        let missing: Vec<String> = route.missing().iter().chain(&lost).cloned().collect();
        record_partial(&plan.shard_request.index_name, "search", &missing);
        let timeout = remaining()?;
        let selection = tokio::task::spawn_blocking(move || {
            // Cancellation must not release admission while ranking still runs.
            let _permits = permits;
            let scoring_started = Instant::now();
            let mut response = plan.finish(responses)?;
            response.missing_partitions = missing.len() as u32;
            let timings = response.timings.get_or_insert_with(Default::default);
            timings.candidate_scoring_us = timings
                .candidate_scoring_us
                .saturating_add(scoring_started.elapsed().as_micros() as u64);
            timings.total_us = started.elapsed().as_micros() as u64;
            response.took_ms = timings.total_us / 1000;
            Ok::<_, Status>(response)
        });
        let selected = if let Some(timeout) = timeout {
            tokio::time::timeout(timeout, selection)
                .await
                .map_err(|_| Status::deadline_exceeded("coordinator ranking deadline expired"))?
        } else {
            selection.await
        };
        selected.map_err(|_| Status::internal("coordinator ranking worker failed"))?
    }

    async fn search_partitioned(
        &self,
        mut req: SearchRequest,
        timeout: Option<std::time::Duration>,
        route: &Route,
    ) -> Result<SearchResponse, Status> {
        let offset = req.offset;
        let limit = crate::ranking::page_limit(req.limit);
        let window = offset.saturating_add(limit);
        if window > MAX_PARTITION_WINDOW {
            return Err(Status::invalid_argument(format!(
                "offset + limit = {window} exceeds the {MAX_PARTITION_WINDOW} window a partitioned index can merge"
            )));
        }
        let route = &self.attach_text_stats(&mut req, timeout, route).await?;
        req.offset = 0;
        req.limit = window;
        let index_name = req.index_name.clone();
        let expected_method = crate::ranking::expected_export_method(&req);
        let (responses, lost) = forward_read!(
            self,
            req,
            timeout,
            route,
            search,
            "search",
            self.ctx.partial_partition_reads
        )?;
        let missing: Vec<String> = route.missing().iter().chain(&lost).cloned().collect();
        record_partial(&index_name, "search", &missing);
        if expected_method.is_some_and(|expected| {
            responses
                .iter()
                .any(|response| response.ranking_method != expected)
        }) {
            return Err(Status::failed_precondition(
                "a shard does not support the requested candidate scoring contract; complete the Summa rollout",
            ));
        }
        let mut response =
            partition::merge_search_responses(responses, offset as usize, limit as usize)?;
        response.missing_partitions = missing.len() as u32;
        Ok(response)
    }
}

#[tonic::async_trait]
impl SearchService for BrokerSearchService {
    async fn search(
        &self,
        request: Request<SearchRequest>,
    ) -> Result<Response<SearchResponse>, Status> {
        self.ctx.check_admission()?;
        let timeout = forward_timeout(request.metadata());
        let req = request.into_inner();
        let index_name = req.index_name.clone();
        let started = Instant::now();

        let result: Result<SearchResponse, Status> = async {
            let route = self.ctx.read_route(&req.index_name)?;
            let permits = self.admit(&index_name, &route)?;
            if crate::ranking::handles(&req) {
                return self.search_coordinated(req, timeout, &route, permits).await;
            }
            let _permits = permits;
            match &route {
                Route::Single(target) => {
                    let expected_method = crate::ranking::expected_export_method(&req);
                    let mut outbound = Request::new(req);
                    if let Some(t) = timeout {
                        outbound.set_timeout(t);
                    }
                    let call_started = Instant::now();
                    let result = target.channels.search.clone().search(outbound).await;
                    let code = result
                        .as_ref()
                        .map(|_| tonic::Code::Ok)
                        .unwrap_or_else(|s| s.code());
                    record_backend(&target.backend_id, "search", call_started, code);
                    result.and_then(|r| {
                        let response = r.into_inner();
                        if expected_method
                            .is_some_and(|expected| response.ranking_method != expected)
                        {
                            return Err(Status::failed_precondition(
                                "backend lacks requested candidate scoring contract",
                            ));
                        }
                        Ok(response)
                    })
                }
                Route::Partitioned { .. } => self.search_partitioned(req, timeout, &route).await,
            }
        }
        .await;

        let status_label = match &result {
            Ok(_) => "ok",
            Err(status) => code_label(status.code()),
        };
        metrics::histogram!(
            m::SEARCH_DURATION,
            "index" => index_name.clone(), "status" => status_label,
        )
        .record(started.elapsed().as_secs_f64());
        metrics::counter!(
            m::SEARCH_REQUESTS,
            "index" => index_name, "status" => status_label,
        )
        .increment(1);

        result.map(Response::new)
    }

    async fn get_document(
        &self,
        request: Request<GetDocumentRequest>,
    ) -> Result<Response<GetDocumentResponse>, Status> {
        self.ctx.check_admission()?;
        let timeout = forward_timeout(request.metadata());
        let req = request.into_inner();
        let route = self.ctx.read_route(&req.index_name)?;
        // A document address names a segment, which lives on exactly one
        // partition: ask every partition, the one that has it answers.
        let calls = route.targets().iter().map(|target| {
            let mut outbound = Request::new(req.clone());
            if let Some(t) = timeout {
                outbound.set_timeout(t);
            }
            let mut client = target.channels.search.clone();
            let target: Target = target.clone();
            async move {
                let started = Instant::now();
                let result = client.get_document(outbound).await;
                (target, started, result)
            }
        });
        let mut not_found: Option<Status> = None;
        let mut failure: Option<Status> = None;
        for (target, started, result) in futures::future::join_all(calls).await {
            let code = result
                .as_ref()
                .map(|_| tonic::Code::Ok)
                .unwrap_or_else(|s| s.code());
            record_backend(&target.backend_id, "get_document", started, code);
            match result {
                Ok(response) => return Ok(Response::new(response.into_inner())),
                Err(status) if status.code() == tonic::Code::NotFound => {
                    not_found.get_or_insert(status);
                }
                Err(status) => {
                    failure.get_or_insert(if route.is_partitioned() {
                        partition::partition_failure(&req.index_name, &target.shard, status)
                    } else {
                        status
                    });
                }
            }
        }
        if failure.is_none() && !route.missing().is_empty() {
            // The document may live on a partition this read could not reach.
            return Err(Status::unavailable(format!(
                "index '{}': document not found on the reachable partitions; partition(s) [{}] are unavailable",
                req.index_name,
                route.missing().join(", ")
            )));
        }
        Err(failure
            .or(not_found)
            .unwrap_or_else(|| Status::not_found("document not found")))
    }

    async fn get_text_stats(
        &self,
        request: Request<GetTextStatsRequest>,
    ) -> Result<Response<GetTextStatsResponse>, Status> {
        self.ctx.check_admission()?;
        let timeout = forward_timeout(request.metadata());
        let req = request.into_inner();
        let route = self.ctx.read_route(&req.index_name)?;
        let index_name = req.index_name.clone();
        let (responses, lost) = forward_read!(
            self,
            req,
            timeout,
            &route,
            get_text_stats,
            "get_text_stats",
            self.ctx.partial_partition_reads
        )?;
        let missing: Vec<String> = route.missing().iter().chain(&lost).cloned().collect();
        record_partial(&index_name, "get_text_stats", &missing);
        let stats = if route.is_partitioned() {
            Some(partition::merge_text_stats(
                responses.into_iter().filter_map(|r| r.stats).collect(),
            ))
        } else {
            responses.into_iter().next().and_then(|r| r.stats)
        };
        Ok(Response::new(GetTextStatsResponse {
            stats,
            missing_partitions: missing.len() as u32,
        }))
    }

    async fn get_index_info(
        &self,
        request: Request<GetIndexInfoRequest>,
    ) -> Result<Response<GetIndexInfoResponse>, Status> {
        self.ctx.check_admission()?;
        let timeout = forward_timeout(request.metadata());
        let req = request.into_inner();
        let route = self.ctx.read_route(&req.index_name)?;
        // Counts and schema must describe the whole index: never partial.
        if let Some(shard) = route.missing().first() {
            return Err(partition::partition_failure(
                &req.index_name,
                shard,
                Status::unavailable("no routable replica"),
            ));
        }
        let (responses, _) = forward_read!(
            self,
            req,
            timeout,
            &route,
            get_index_info,
            "get_index_info",
            false
        )?;
        Ok(Response::new(partition::merge_index_info(responses)))
    }
}
