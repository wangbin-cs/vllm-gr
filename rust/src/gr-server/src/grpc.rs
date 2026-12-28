// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

//! GR Beam frontend for tokenized Generate RPCs.
#[allow(dead_code)]
mod proto {
    include!(concat!(env!("OUT_DIR"), "/gr_proto.rs"));
}

use crate::inference::{Cache, Inference};
use anyhow::Result;
use futures::StreamExt;
use gr_batcher::Error;
use pb::vllm_engine_server::VllmEngine;
pub(crate) use pb::vllm_engine_server::VllmEngineServer;
use proto::vllm::grpc::engine as pb;
use std::sync::Arc;
use tonic::{Request, Response, Status, codegen::BoxStream};
use uuid::Uuid;
use vllm_engine_core_client::gr::{GrBeamOutput, GrBeamParams};

pub(crate) struct Service {
    pub inference: Inference,
    pub cache: Option<Arc<Cache>>,
    pub params: GrBeamParams,
    pub health: Vec<tokio::sync::watch::Receiver<bool>>,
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
        let (mut rows, lease) =
            self.inference.run(vec![request], self.cache.as_deref()).await.map_err(status)?;
        let stream = responses(rows.pop().ok_or_else(|| status(Error::InvalidResults))?, n);
        Ok(Response::new(Box::pin(stream.map(move |row| {
            let _keep = &lease;
            row
        }))))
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
        let (rows, _lease) =
            self.inference.run(requests, self.cache.as_deref()).await.map_err(status)?;
        let items = identities
            .into_iter()
            .zip(rows)
            .map(|((id, n), row)| packed_item(id, n, row))
            .collect();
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

#[cfg(test)]
mod tests {
    use futures::StreamExt;

    use super::*;
    use crate::{config::validate_addresses, inference::Batcher};
    use gr_batcher::{Limits, ThresholdTrigger};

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
            inference: Inference::Batched(batcher.clone()),
            cache: None,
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
            inference: Inference::Batched(batcher.clone()),
            cache: None,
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
            inference: Inference::Batched(batcher.clone()),
            cache: Some(Arc::new(Cache::new(gr_result_cache::CacheConfig {
                capacity: 4.try_into().unwrap(),
                model_version: "v1".into(),
                trie_version: "t1".into(),
            }))),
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
        assert_eq!(batcher.outstanding(), 0);
        msg.binary_beam_output = true;
        let rpc = svc.generate_batch(Request::new(msg.clone()));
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

        // A closed driver makes an accidental cache miss observable.
        batcher.close();
        msg.batch_id = "second".into();
        msg.requests[0].request_id = "new".into();
        let cached = svc.generate_batch(Request::new(msg.clone())).await.unwrap().into_inner();
        assert_eq!(cached.batch_id, "second");
        assert_eq!(cached.items[0].request_id, "new");
        assert_eq!(
            cached.items[0].binary_beams.as_ref().unwrap().output_ids_i32_le,
            7u32.to_le_bytes()
        );
        let mut invalid = msg.clone();
        invalid.requests[1].request_id = "new".into();
        assert_eq!(
            svc.generate_batch(Request::new(invalid)).await.unwrap_err().code(),
            tonic::Code::InvalidArgument
        );
        let mut changed = msg.clone();
        changed.requests[0].trie_id = Some(91);
        let mut reversed = msg.clone();
        reversed.requests.reverse();
        let mut penalty = msg.clone();
        for req in &mut penalty.requests {
            req.beam_search.as_mut().unwrap().length_penalty = Some(2.0);
        }
        for miss in [changed, reversed, penalty] {
            assert_eq!(
                svc.generate_batch(Request::new(miss)).await.unwrap_err().code(),
                tonic::Code::Unavailable
            );
        }
        let cache = svc.cache.as_ref().unwrap();
        assert_eq!(cache.acquire().await.counts(), (1, 4));
        cache.replace(None).await;
        assert_eq!(
            svc.generate_batch(Request::new(msg)).await.unwrap_err().code(),
            tonic::Code::Unavailable
        );
    }
}
