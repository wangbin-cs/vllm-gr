// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

//! GR Beam frontend for tokenized Generate RPCs.
#[allow(dead_code)]
mod proto {
    include!(concat!(env!("OUT_DIR"), "/gr_proto.rs"));
}

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use gr_batcher::{
    Batch, BatchExpiry, Error, GrBatcher, GrEngine, Lifo, Limits, RequestId, Results,
    ThresholdTrigger,
};
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status, codegen::BoxStream};
use tracing::info;
use uuid::Uuid;
use vllm_engine_core_client::gr::{GrBeamOutput, GrBeamParams, GrPrompt};
use vllm_engine_core_client::{EngineCoreClient, EngineCoreClientConfig, TransportMode};

use pb::vllm_engine_server::{VllmEngine, VllmEngineServer};
use proto::vllm::grpc::engine as pb;

#[derive(Debug)]
pub struct Config {
    pub listen: SocketAddr,
    pub handshake_addresses: Vec<String>,
    pub vocab_size: u32,
    pub beam_widths: Vec<u32>,
    pub candidate_widths: Vec<u32>,
    pub result_width: u32,
    pub batch_sizes: Vec<usize>,
    pub trigger_size: usize,
    pub flush_ms: u64,
    pub ready_ttl_ms: u64,
    pub capacity: usize,
}

// Widths and decode budget are fixed at startup. Only equal penalties can share a batch.
type Batcher = GrBatcher<u64, GrBeamOutput>;
struct Replica {
    index: usize,
    client: EngineCoreClient,
    params: GrBeamParams,
}

#[tonic::async_trait]
impl GrEngine<u64, GrBeamOutput> for Replica {
    async fn execute_batch(&self, batch: Batch<u64>) -> Results<GrBeamOutput> {
        let mut params = self.params.clone();
        params.length_penalty = f64::from_bits(batch.key);
        let prompts: Vec<_> = batch
            .members
            .into_iter()
            .map(|m| GrPrompt {
                request_id: m.id.0.to_string(),
                token_ids: m.tokens,
                trie_id: m.trie_id,
            })
            .collect();
        let samples = prompts.len();
        let handle = self.client.submit_gr_batch(prompts, params).await.map_err(|e| {
            tracing::error!(%e,"GR submission failed");
            Error::EngineTimeout
        })?;
        info!(replica=self.index,batch=%batch.id,engine_batch=%handle.batch_id(),samples,"GR batch submitted");
        let outputs = handle.wait().await.map_err(|e| match e {
            vllm_engine_core_client::Error::GrBatch { message } => Error::Engine(message),
            _ => Error::EngineTimeout,
        })?;
        outputs
            .into_iter()
            .map(|row| {
                let id = row.request_id.parse().map_err(|_| Error::InvalidResults)?;
                Ok((RequestId(id), row))
            })
            .collect()
    }
    async fn abort_batch(&self, _: Uuid) -> Result<(), Error> {
        // Client::abort closes its local stream before the core is idle.
        // Keep polling the original terminal response during quarantine.
        Err(Error::EngineTimeout)
    }
}

struct Service {
    batcher: Batcher,
    params: GrBeamParams,
    health: Vec<tokio::sync::watch::Receiver<bool>>,
}

fn status(e: Error) -> Status {
    let msg = e.to_string();
    match e {
        Error::Duplicate => Status::already_exists(msg),
        Error::Full => Status::resource_exhausted(msg),
        Error::Closed | Error::NoEngines => Status::unavailable(msg),
        Error::InvalidRequest | Error::Oversized | Error::NoLegalBatch => {
            Status::invalid_argument(msg)
        }
        Error::Expired | Error::EngineTimeout => Status::deadline_exceeded(msg),
        Error::Cancelled => Status::cancelled(msg),
        _ => Status::internal(msg),
    }
}

fn convert(
    req: pb::GenerateRequest,
    params: &GrBeamParams,
) -> Result<gr_batcher::Request<u64>, Status> {
    let invalid = Status::invalid_argument;
    if req.stream || req.mm_inputs.is_some() || req.kv_transfer_params.is_some() {
        return Err(invalid("expected a terminal tokenized GR request"));
    }
    let opts = req.beam_search.ok_or_else(|| invalid("beam_search required"))?;
    let s = req.sampling_params.ok_or_else(|| invalid("sampling_params required"))?;
    let expected = pb::SamplingParams {
        temperature: s.temperature,
        ignore_eos: true,
        max_tokens: Some(params.max_tokens),
        n: s.n,
        top_p: s.top_p,
        repetition_penalty: s.repetition_penalty,
        skip_special_tokens: s.skip_special_tokens,
        spaces_between_special_tokens: s.spaces_between_special_tokens,
        ..Default::default()
    };
    if s != expected
        || s.temperature.unwrap_or_default() != 0.0
        || ![0., 1.].contains(&s.top_p)
        || ![0., 1.].contains(&s.repetition_penalty)
        || ![0, params.beam_width].contains(&s.n)
    {
        return Err(invalid("unsupported GR sampling parameters"));
    }
    let penalty = opts.length_penalty.unwrap_or(1.);
    if !penalty.is_finite()
        || opts.include_parent_beam_indices
        || !["", "default"].contains(&opts.constraint_resource_id.as_str())
        || opts.beam_width.max(s.n) != params.beam_width
        || (opts.beam_width != 0 && opts.beam_width != params.beam_width)
        || opts.result_width.unwrap_or(params.result_width) != params.result_width
        || (!opts.dynamic_beam_widths.is_empty()
            && Some(&opts.dynamic_beam_widths) != params.dynamic_beam_widths.as_ref())
    {
        return Err(invalid(
            "beam_search differs from the configured GR profile",
        ));
    }
    let Some(pb::generate_request::Input::Tokenized(input)) = req.input else {
        return Err(invalid("tokenized input required"));
    };
    let tokens = match input.input_ids_i64_le {
        Some(bytes) if input.input_ids.is_empty() && !bytes.is_empty() && bytes.len() % 8 == 0 => {
            bytes
                .chunks_exact(8)
                .map(|x| i64::from_le_bytes(x.try_into().unwrap()))
                .collect()
        }
        None if !input.input_ids.is_empty() => input.input_ids.into_iter().map(i64::from).collect(),
        _ => return Err(invalid("provide exactly one nonempty token array")),
    };
    Ok(gr_batcher::Request {
        caller_id: if req.request_id.is_empty() {
            Uuid::new_v4().to_string()
        } else {
            req.request_id
        },
        key: penalty.to_bits(),
        tokens,
        trie_id: req.trie_id.unwrap_or_default(),
        cost: None,
    })
}

/// Both columns are already validated little-endian buffers. Move them
/// into prost so only the final transport encoding writes the bytes again.
fn packed_item(request_id: String, prompt_tokens: u32, row: GrBeamOutput) -> pb::BatchGenerateItem {
    pb::BatchGenerateItem {
        request_id,
        binary_beams: Some(pb::BinaryBeamBatchOutput {
            count: row.count,
            steps: row.steps,
            prompt_tokens,
            output_ids_i32_le: row.token_ids,
            cumulative_logprobs_f32_le: Some(row.cumulative_logprobs),
            parent_beam_indices_i32_le: None,
        }),
        ..Default::default()
    }
}

fn responses(row: GrBeamOutput, prompt_tokens: u32) -> BoxStream<pb::GenerateResponse> {
    let steps = row.steps;
    Box::pin(futures::stream::iter((0..row.count).map(move |index| {
        let i = index as usize;
        let width = steps as usize * 4;
        // EngineCoreClient already checked both column lengths and all scores.
        let ids = row.token_ids[i * width..(i + 1) * width]
            .chunks_exact(4)
            .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
            .collect();
        let score =
            f32::from_le_bytes(row.cumulative_logprobs[i * 4..i * 4 + 4].try_into().unwrap());
        let complete = pb::GenerateComplete {
            index,
            output_ids: ids,
            finish_reason: "length".into(),
            prompt_tokens,
            completion_tokens: steps,
            cumulative_logprob: Some(score.into()),
            ..Default::default()
        };
        Ok(pb::GenerateResponse {
            response: Some(pb::generate_response::Response::Complete(complete)),
        })
    })))
}

#[tonic::async_trait]
impl VllmEngine for Service {
    async fn generate(
        &self,
        req: Request<pb::GenerateRequest>,
    ) -> Result<Response<BoxStream<pb::GenerateResponse>>, Status> {
        let request = convert(req.into_inner(), &self.params)?;
        let n = request.tokens.len() as u32;
        let ticket = self.batcher.generate(request).map_err(status)?;
        tracing::debug!(id = ticket.id().0, "GR request admitted");
        let row = ticket.wait().await.map_err(status)?;
        Ok(Response::new(responses(row, n)))
    }

    async fn generate_batch(
        &self,
        req: Request<pb::BatchGenerateRequest>,
    ) -> Result<Response<pb::BatchGenerateResponse>, Status> {
        let pb::BatchGenerateRequest {
            batch_id,
            requests,
            binary_beam_output,
        } = req.into_inner();
        if !binary_beam_output {
            return Err(Status::unimplemented(
                "GR GenerateBatch requires binary_beam_output=true",
            ));
        }
        if !(1..=8).contains(&requests.len()) {
            return Err(Status::invalid_argument("expected 1 to 8 GR requests"));
        }
        let requests = requests
            .into_iter()
            .map(|r| convert(r, &self.params))
            .collect::<Result<Vec<_>, _>>()?;
        let identities: Vec<_> =
            requests.iter().map(|r| (r.caller_id.clone(), r.tokens.len() as u32)).collect();
        let tickets = self.batcher.generate_batch(requests).map_err(status)?;
        // Preserve caller order even when the engine returns rows out of order.
        let items = futures::future::try_join_all(
            tickets.into_iter().zip(identities).map(|(ticket, (id, n))| async move {
                ticket.wait().await.map(|row| packed_item(id, n, row))
            }),
        )
        .await
        .map_err(status)?;
        let batch_id = if batch_id.is_empty() {
            Uuid::new_v4().simple().to_string()
        } else {
            batch_id
        };
        Ok(Response::new(pb::BatchGenerateResponse { batch_id, items }))
    }

    async fn abort(
        &self,
        _: Request<pb::AbortRequest>,
    ) -> Result<Response<pb::AbortResponse>, Status> {
        Err(Status::unimplemented("Abort is not supported in GR mode"))
    }
    async fn health_check(
        &self,
        _: Request<pb::HealthCheckRequest>,
    ) -> Result<Response<pb::HealthCheckResponse>, Status> {
        Ok(Response::new(pb::HealthCheckResponse {
            healthy: self.health.iter().all(|h| *h.borrow()),
            message: String::new(),
        }))
    }
}

fn validate_addresses(addresses: &[String]) -> Result<()> {
    ensure!(!addresses.is_empty(), "at least one GR replica is required");
    for (i, address) in addresses.iter().enumerate() {
        ensure!(!address.trim().is_empty(), "empty GR handshake address");
        ensure!(
            !addresses[..i].contains(address),
            "duplicate GR handshake address {address}"
        );
    }
    Ok(())
}

pub async fn serve(args: Config, shutdown: CancellationToken) -> Result<()> {
    ensure!(
        args.listen.ip().is_loopback(),
        "GR smoke listener requires loopback"
    );
    ensure!(
        args.batch_sizes.contains(&1) && args.ready_ttl_ms > 0,
        "Generate requires batch size 1 and positive ready TTL"
    );
    let params = GrBeamParams {
        beam_width: args.beam_widths.iter().copied().max().unwrap_or_default(),
        max_tokens: args.beam_widths.len() as u32,
        result_width: args.result_width,
        length_penalty: 1.,
        dynamic_beam_widths: Some(args.beam_widths),
        candidate_width: args.candidate_widths.first().copied(),
        per_parent_beam_widths: Some(args.candidate_widths),
    };
    params.validate()?;
    validate_addresses(&args.handshake_addresses)?;
    let connect = futures::future::try_join_all(args.handshake_addresses.into_iter().map(
        |address| async move {
            let mut config = EngineCoreClientConfig::new_single(&address);
            if let TransportMode::HandshakeOwner { ready_timeout, .. } = &mut config.transport_mode
            {
                *ready_timeout = Duration::from_secs(240);
            }
            EngineCoreClient::connect(config)
                .await
                .with_context(|| format!("GR replica {address}"))
        },
    ));
    let clients = tokio::select! {
        result = connect => result?,
        _ = shutdown.cancelled() => return Ok(()),
    };
    // A ready batch is eligible for every replica. Use their common limits.
    let mut max_prompt_tokens = usize::MAX;
    let mut max_batch_tokens = usize::MAX;
    for (index, client) in clients.iter().enumerate() {
        let ready = client.ready_response();
        ensure!(
            args.batch_sizes.iter().all(|n| *n as u64 <= ready.max_num_seqs),
            "batch size exceeds replica {index} capacity"
        );
        max_prompt_tokens = max_prompt_tokens
            .min(client.max_model_len().saturating_sub(params.max_tokens) as usize);
        max_batch_tokens = max_batch_tokens.min(ready.max_num_batched_tokens as usize);
    }
    let limits = Limits {
        batch_sizes: args.batch_sizes,
        max_prompt_tokens,
        max_batch_tokens,
        vocab_size: args.vocab_size,
        capacity: args.capacity,
    };
    let (batcher, rx) = Batcher::new(
        limits,
        ThresholdTrigger {
            samples: args.trigger_size,
            max_wait: Duration::from_millis(args.flush_ms),
            ..Default::default()
        },
    )?;
    let svc = Service {
        batcher: batcher.clone(),
        params: params.clone(),
        health: clients.iter().map(EngineCoreClient::subscribe_health).collect(),
    };
    let replicas: Vec<_> = clients
        .into_iter()
        .enumerate()
        .map(|(index, client)| {
            Arc::new(Replica {
                index,
                client,
                params: params.clone(),
            })
        })
        .collect();
    let engines: Vec<Arc<dyn GrEngine<u64, GrBeamOutput>>> =
        replicas.iter().map(|r| r.clone() as _).collect();
    let mut driver = tokio::spawn(rx.run(
        engines,
        Lifo,
        BatchExpiry(Duration::from_millis(args.ready_ttl_ms)),
        Duration::from_secs(90),
    ));
    info!(listen=%args.listen,replicas=replicas.len(),"starting GR gRPC frontend");
    let server = tonic::transport::Server::builder()
        .add_service(VllmEngineServer::new(svc))
        .serve_with_shutdown(args.listen, shutdown.cancelled());
    let outcome = tokio::select! {
        result=server=>{
            batcher.close();
            driver.await??;
            result.map_err(anyhow::Error::from)
        }
        stopped=&mut driver=>{stopped??;Ok(())}
    };
    let shutdowns = replicas
        .into_iter()
        .filter_map(|r| Arc::try_unwrap(r).ok())
        .map(|r| r.client.shutdown());
    for result in futures::future::join_all(shutdowns).await {
        result?;
    }
    outcome
}

#[cfg(test)]
mod tests {
    use futures::StreamExt;

    use super::*;

    #[test]
    fn requires_unique_nonempty_replica_addresses() {
        assert!(validate_addresses(&[]).is_err());
        assert!(validate_addresses(&[" ".into()]).is_err());
        let addr = "tcp://127.0.0.1:27945".to_string();
        assert!(validate_addresses(&[addr.clone(), addr.clone()]).is_err());
        assert!(validate_addresses(&[addr, "tcp://127.0.0.1:27946".into()]).is_ok());
    }

    #[tokio::test]
    async fn health_check_includes_every_replica() {
        let (batcher, _rx) = Batcher::new(
            Limits {
                batch_sizes: vec![1, 2, 4],
                max_prompt_tokens: 8,
                max_batch_tokens: 32,
                vocab_size: 100,
                capacity: 4,
            },
            ThresholdTrigger::default(),
        )
        .unwrap();
        let (tx, health) = tokio::sync::watch::channel(true);
        let svc = Service {
            batcher,
            params: params(),
            health: vec![tokio::sync::watch::channel(true).1, health],
        };
        for healthy in [true, false, true] {
            tx.send(healthy).unwrap();
            let response =
                svc.health_check(Request::new(pb::HealthCheckRequest::default())).await.unwrap();
            assert_eq!(response.into_inner().healthy, healthy);
        }
    }

    fn params() -> GrBeamParams {
        GrBeamParams {
            beam_width: 2,
            max_tokens: 1,
            result_width: 1,
            length_penalty: 1.,
            dynamic_beam_widths: None,
            candidate_width: None,
            per_parent_beam_widths: None,
        }
    }

    fn request(id: u32) -> pb::GenerateRequest {
        pb::GenerateRequest {
            request_id: id.to_string(),
            beam_search: Some(pb::BeamSearchOptions {
                beam_width: 2,
                ..Default::default()
            }),
            sampling_params: Some(pb::SamplingParams {
                max_tokens: Some(1),
                ignore_eos: true,
                ..Default::default()
            }),
            input: Some(pb::generate_request::Input::Tokenized(pb::TokenizedInput {
                input_ids: vec![id],
                ..Default::default()
            })),
            ..Default::default()
        }
    }

    #[test]
    fn rejects_conflicting_tokens_and_beam_profiles() {
        let mut req = request(1);
        req.input = Some(pb::generate_request::Input::Tokenized(pb::TokenizedInput {
            input_ids: vec![1],
            input_ids_i64_le: Some(1_i64.to_le_bytes().to_vec()),
            ..Default::default()
        }));
        assert!(convert(req, &params()).is_err());
        let mut req = request(2);
        req.beam_search.as_mut().unwrap().beam_width = 3;
        assert!(convert(req, &params()).is_err());
    }

    #[tokio::test]
    async fn two_rpcs_share_one_batch_and_receive_their_own_results() {
        let (batcher, mut rx) = Batcher::new(
            Limits {
                batch_sizes: vec![1, 2],
                max_prompt_tokens: 8,
                max_batch_tokens: 16,
                vocab_size: 100,
                capacity: 4,
            },
            ThresholdTrigger {
                samples: 2,
                ..Default::default()
            },
        )
        .unwrap();
        let svc = Service {
            batcher,
            params: params(),
            health: vec![tokio::sync::watch::channel(true).1],
        };
        let call = async |id| {
            let mut stream = svc.generate(Request::new(request(id))).await.unwrap().into_inner();
            let msg = stream.next().await.unwrap().unwrap();
            let Some(pb::generate_response::Response::Complete(row)) = msg.response else {
                panic!("expected terminal response");
            };
            assert_eq!(row.output_ids, [id]);
            assert_eq!(row.cumulative_logprob, Some(-1.5));
            assert!(stream.next().await.is_none());
        };
        let engine = async {
            let (batch, done) = rx.next_batch().await.unwrap();
            assert_eq!(batch.members.len(), 2);
            done.finish(Ok(batch
                .members
                .into_iter()
                .rev()
                .map(|m| {
                    (
                        m.id,
                        GrBeamOutput {
                            request_id: m.id.0.to_string(),
                            count: 1,
                            steps: 1,
                            token_ids: (m.tokens[0] as u32).to_le_bytes().to_vec(),
                            cumulative_logprobs: (-1.5_f32).to_le_bytes().to_vec(),
                        },
                    )
                })
                .collect()));
        };
        tokio::join!(call(1), call(2), engine);
    }

    #[test]
    fn packed_output_reuses_both_column_allocations() {
        let row = GrBeamOutput {
            request_id: "internal".into(),
            count: 1,
            steps: 1,
            token_ids: 37_u32.to_le_bytes().to_vec(),
            cumulative_logprobs: (-1.5_f32).to_le_bytes().to_vec(),
        };
        let ids = row.token_ids.as_ptr();
        let scores = row.cumulative_logprobs.as_ptr();
        let item = packed_item("external".into(), 4097, row);
        assert_eq!(item.request_id, "external");
        assert!(item.responses.is_empty() && item.beams.is_none());
        let beams = item.binary_beams.unwrap();
        assert_eq!(beams.output_ids_i32_le.as_ptr(), ids);
        assert_eq!(
            beams.cumulative_logprobs_f32_le.as_ref().unwrap().as_ptr(),
            scores
        );
        assert_eq!(
            (beams.count, beams.steps, beams.prompt_tokens),
            (1, 1, 4097)
        );
    }

    #[tokio::test]
    async fn packed_rpc_preserves_external_ids_order_and_column_bytes() {
        let (batcher, mut rx) = Batcher::new(
            Limits {
                batch_sizes: vec![1, 2, 4],
                max_prompt_tokens: 8,
                max_batch_tokens: 32,
                vocab_size: 100,
                capacity: 4,
            },
            ThresholdTrigger::default(),
        )
        .unwrap();
        let svc = Service {
            batcher,
            params: params(),
            health: vec![tokio::sync::watch::channel(true).1],
        };
        let mut msg = pb::BatchGenerateRequest {
            batch_id: "external".into(),
            requests: vec![request(7), request(3)],
            binary_beam_output: false,
        };
        assert_eq!(
            svc.generate_batch(Request::new(msg.clone())).await.unwrap_err().code(),
            tonic::Code::Unimplemented
        );
        assert_eq!(svc.batcher.outstanding(), 0);
        msg.binary_beam_output = true;
        let rpc = svc.generate_batch(Request::new(msg));
        let engine = async {
            let (batch, done) = rx.next_batch().await.unwrap();
            assert_eq!(batch.members.len(), 2);
            done.finish(Ok(batch
                .members
                .into_iter()
                .rev()
                .map(|m| {
                    (
                        m.id,
                        GrBeamOutput {
                            request_id: m.id.0.to_string(),
                            count: 1,
                            steps: 1,
                            token_ids: (m.tokens[0] as u32).to_le_bytes().to_vec(),
                            cumulative_logprobs: (-1.5_f32).to_le_bytes().to_vec(),
                        },
                    )
                })
                .collect()));
        };
        let (response, ()) = tokio::join!(rpc, engine);
        let response = response.unwrap().into_inner();
        assert_eq!(response.batch_id, "external");
        assert_eq!(response.items.len(), 2);
        for (item, id) in response.items.into_iter().zip([7u32, 3]) {
            assert_eq!(item.request_id, id.to_string());
            let beams = item.binary_beams.unwrap();
            assert_eq!(beams.output_ids_i32_le, id.to_le_bytes());
            assert_eq!(
                beams.cumulative_logprobs_f32_le.unwrap(),
                (-1.5_f32).to_le_bytes()
            );
        }
    }
}
