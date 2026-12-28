// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

//! Tokenized, fixed-length GR Beam batches (vllm_gr/v1/beam/batch_contracts.py).
use std::collections::HashSet;
use std::time::{SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use futures::StreamExt;
use rmpv::Value;
use serde::Deserialize;
use serde_with::{Bytes as Binary, serde_as};
use uuid::Uuid;

use crate::protocol::encode_msgpack;
use crate::protocol::output::EngineCoreFinishReason;
use crate::protocol::request::EngineCoreRequest;
use crate::protocol::tensor::WireNdArray;
use crate::{EngineCoreOutputStream, Error, Result};

const VERSION: u32 = 2;

#[derive(Debug, Default, serde::Serialize, Deserialize)]
struct GrSampling {
    temperature: f32,
    max_tokens: u32,
    ignore_eos: bool,
    detokenize: bool,
    output_kind: u8,
    skip_reading_prefix_cache: bool,
}

pub(crate) fn invalid(message: impl Into<String>) -> Error {
    Error::GrBatch {
        message: message.into(),
    }
}

#[derive(Debug, Clone)]
pub struct GrPrompt {
    pub request_id: String,
    pub token_ids: Vec<i64>,
    pub trie_id: u32,
}

/// Resolved engine settings shared by every member of a batch.
#[derive(Debug, Clone)]
pub struct GrBeamParams {
    pub beam_width: u32,
    pub max_tokens: u32,
    pub result_width: u32,
    pub length_penalty: f64,
    pub dynamic_beam_widths: Option<Vec<u32>>,
    pub candidate_width: Option<u32>,
    pub per_parent_beam_widths: Option<Vec<u32>>,
}

impl GrBeamParams {
    pub fn validate(&self) -> Result<()> {
        let valid = |x| (1..=1024).contains(&x);
        if !valid(self.beam_width)
            || self.max_tokens == 0
            || !self.length_penalty.is_finite()
            || self.candidate_width.is_some_and(|k| !valid(k))
        {
            return Err(invalid(
                "invalid beam width, candidate width, length penalty or token budget",
            ));
        }
        for schedule in
            [&self.dynamic_beam_widths, &self.per_parent_beam_widths].into_iter().flatten()
        {
            if schedule.len() != self.max_tokens as usize
                || schedule.len() > 3
                || schedule.iter().any(|&x| !valid(x))
            {
                return Err(invalid("invalid beam width schedule"));
            }
        }
        let retained = |i| self.dynamic_beam_widths.as_ref().map_or(self.beam_width, |v| v[i]);
        if self.dynamic_beam_widths.iter().flatten().any(|&x| x > self.beam_width)
            || !(1..=retained(self.max_tokens as usize - 1)).contains(&self.result_width)
        {
            return Err(invalid("invalid retained or result width"));
        }
        if let Some(widths) = &self.per_parent_beam_widths {
            if widths[0] != retained(0)
                || widths
                    .iter()
                    .enumerate()
                    .skip(1)
                    .any(|(i, k)| retained(i) > retained(i - 1) * k)
            {
                return Err(invalid("insufficient per-parent candidates"));
            }
        } else if let Some(k) = self.candidate_width
            && self.dynamic_beam_widths.iter().flatten().any(|&x| x > k)
        {
            return Err(invalid("candidate width below retained width"));
        }
        Ok(())
    }
}

fn member_id(id: &str, index: usize) -> String {
    if index == 0 {
        id.to_owned()
    } else {
        format!("{id}-{index}")
    }
}

pub(crate) struct Pending {
    pub id: String,
    ids: Vec<String>,
    params: GrBeamParams,
}

impl Pending {
    pub(crate) fn encode(
        prompts: Vec<GrPrompt>,
        params: GrBeamParams,
        client_index: u32,
        max_len: u32,
    ) -> Result<(Self, Bytes, Vec<Bytes>)> {
        params.validate()?;
        if !(1..=8).contains(&prompts.len())
            || prompts.iter().map(|p| &p.request_id).collect::<HashSet<_>>().len() != prompts.len()
        {
            return Err(invalid("expected 1..8 prompts with unique request IDs"));
        }
        let id = Uuid::new_v4().simple().to_string();
        let mut frames = Vec::with_capacity(prompts.len());
        let mut ids = Vec::with_capacity(prompts.len());
        let mut items = Vec::with_capacity(prompts.len());
        let arrival_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| invalid(e.to_string()))?
            .as_secs_f64();
        for (index, p) in prompts.into_iter().enumerate() {
            let n = p.token_ids.len();
            if p.request_id.is_empty()
                || n == 0
                || n > max_len.saturating_sub(params.max_tokens) as usize
                || p.token_ids.iter().any(|&t| t < 0)
            {
                return Err(invalid(format!(
                    "invalid ID, tokens or model length for item {index}"
                )));
            }
            let mut tokens = WireNdArray::from_i64(vec![n], p.token_ids).map_err(invalid)?;
            // Auxiliary frame numbers are one-based across the entire batch.
            tokens.extract_aux_frame(&mut frames, 0);
            ids.push(p.request_id.clone());
            let request = EngineCoreRequest {
                request_id: member_id(&id, index),
                external_req_id: Some(p.request_id),
                client_index,
                arrival_time,
                prompt_token_ids: Some(tokens),
                sampling_params: Some(GrSampling {
                    temperature: 0.,
                    max_tokens: params.max_tokens,
                    ignore_eos: true,
                    detokenize: false,
                    output_kind: 2,
                    skip_reading_prefix_cache: false,
                }),
                ..Default::default()
            };
            items.push((index, request, p.trie_id));
        }
        // msgspec array_like structs are positional, including trailing defaults.
        let beam = (
            params.beam_width,
            params.max_tokens,
            0.0,
            Vec::<u32>::new(),
            true,
            "default",
            params.length_penalty,
            None::<String>,
            &params.dynamic_beam_widths,
            params.candidate_width,
            &params.per_parent_beam_widths,
        );
        let options = (params.result_width, false, true, false);
        let payload = encode_msgpack(&(VERSION, &id, items, beam, options))?;
        Ok((Self { id, ids, params }, payload.into(), frames))
    }
}

/// Raw little-endian columns, in request order. One score per row.
#[derive(Debug, Clone, PartialEq)]
pub struct GrBeamOutput {
    pub request_id: String,
    pub count: u32,
    pub steps: u32,
    pub token_ids: Vec<u8>,
    pub cumulative_logprobs: Vec<u8>,
}

#[serde_as]
#[derive(Deserialize)]
struct Columns {
    #[serde(rename = "type")]
    kind: String,
    count: u32,
    steps: u32,
    #[serde_as(as = "Binary")]
    token_ids: Vec<u8>,
    #[serde_as(as = "Binary")]
    cumulative_logprobs: Vec<u8>,
}

type Item = (usize, String, Columns);
type Failure = (String, String, Option<usize>);
#[derive(Deserialize)]
struct Terminal(u32, String, Option<(Vec<Item>,)>, Option<Failure>);

impl Pending {
    fn decode(self, value: Value) -> Result<Vec<GrBeamOutput>> {
        let Terminal(version, id, output, failure) =
            rmpv::ext::from_value(value).map_err(|e| invalid(e.to_string()))?;
        if version != VERSION || id != self.id {
            return Err(invalid("wrong GR version or batch ID"));
        }
        let items = match (output, failure) {
            (Some((items,)), None) if items.len() == self.ids.len() => items,
            (None, Some((code, message, index))) => {
                return Err(invalid(format!("{code} at {index:?}: {message}")));
            }
            _ => return Err(invalid("invalid terminal GR envelope or item count")),
        };
        items
            .into_iter()
            .zip(self.ids)
            .enumerate()
            .map(|(i, ((index, key, c), request_id))| {
                if index != i
                    || key != member_id(&id, i)
                    || c.kind != "complete_beams_v1"
                    || !(1..=self.params.result_width).contains(&c.count)
                    || c.steps != self.params.max_tokens
                    || c.token_ids.len() != 4 * c.count as usize * c.steps as usize
                    || c.cumulative_logprobs.len() != 4 * c.count as usize
                    || c.token_ids.chunks_exact(4).any(|v| v[3] & 128 != 0)
                    || c.cumulative_logprobs
                        .chunks_exact(4)
                        .any(|v| !f32::from_le_bytes(v.try_into().unwrap()).is_finite())
                {
                    return Err(invalid(format!("invalid GR item {i}")));
                }
                Ok(GrBeamOutput {
                    request_id,
                    count: c.count,
                    steps: c.steps,
                    token_ids: c.token_ids,
                    cumulative_logprobs: c.cumulative_logprobs,
                })
            })
            .collect()
    }
}

/// One registered batch. Dropping it before completion schedules an abort.
pub struct GrBatchHandle {
    pub(crate) pending: Pending,
    pub(crate) stream: EngineCoreOutputStream,
}

impl GrBatchHandle {
    pub fn batch_id(&self) -> &str {
        &self.pending.id
    }

    pub async fn wait(self) -> Result<Vec<GrBeamOutput>> {
        let mut outputs = self.stream.into_outputs();
        while let Some(output) = outputs.next().await {
            let output = output?.output;
            match output.finish_reason {
                None => continue,
                Some(EngineCoreFinishReason::Abort) => {
                    return Err(Error::GrAborted {
                        batch_id: self.pending.id,
                    });
                }
                _ => {}
            }
            if let Some(e) = output.error {
                return Err(invalid(e.message));
            }
            let result = output
                .gr_batch_result
                .ok_or_else(|| invalid("missing terminal gr_batch_result"))?;
            return self.pending.decode(*result);
        }
        Err(invalid("GR stream closed before terminal output"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> GrBeamParams {
        GrBeamParams {
            beam_width: 4,
            max_tokens: 2,
            result_width: 2,
            length_penalty: 0.,
            dynamic_beam_widths: Some(vec![2, 4]),
            candidate_width: Some(2),
            per_parent_beam_widths: Some(vec![2, 2]),
        }
    }

    #[test]
    fn reject_invalid_inputs_before_registration() {
        let p = GrPrompt {
            request_id: "id".into(),
            token_ids: vec![1, 2, 3],
            trie_id: 0,
        };
        assert!(Pending::encode(vec![p.clone(), p.clone()], params(), 0, 5).is_err());
        assert!(Pending::encode(vec![p.clone()], params(), 0, 4).is_err());
        let mut bad = params();
        bad.per_parent_beam_widths = Some(vec![2, 1]);
        assert!(Pending::encode(vec![p.clone()], bad, 0, 5).is_err());
        assert!(Pending::encode(vec![p], params(), 0, 5).is_ok());
    }

    #[test]
    fn reject_wrong_batch_and_corrupt_binary_columns() {
        let pending = || Pending {
            id: "id".into(),
            ids: vec!["caller".into()],
            params: params(),
        };
        let terminal = |id: &str, index: usize, len: usize, score: f32| {
            let columns = Value::Map(vec![
                ("type".into(), "complete_beams_v1".into()),
                ("count".into(), 1.into()),
                ("steps".into(), 2.into()),
                ("token_ids".into(), Value::Binary(vec![0; len])),
                (
                    "cumulative_logprobs".into(),
                    Value::Binary(score.to_le_bytes().to_vec()),
                ),
            ]);
            rmpv::ext::to_value((2, id, (vec![(index, id, columns)],), Value::Nil)).unwrap()
        };
        assert!(pending().decode(terminal("id", 0, 8, -1.)).is_ok());
        assert!(pending().decode(terminal("other", 0, 8, -1.)).is_err());
        assert!(pending().decode(terminal("id", 1, 8, -1.)).is_err());
        assert!(pending().decode(terminal("id", 0, 7, -1.)).is_err());
        assert!(pending().decode(terminal("id", 0, 8, f32::NAN)).is_err());
        let error = rmpv::ext::to_value((
            2,
            "id",
            Value::Nil,
            ("admission_rejected", "invalid batch", Value::Nil),
        ))
        .unwrap();
        assert!(pending().decode(error).unwrap_err().to_string().contains("admission_rejected"));
    }
}
