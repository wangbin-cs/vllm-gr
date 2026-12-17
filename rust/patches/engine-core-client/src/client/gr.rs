// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

use std::num::NonZeroU32;

use crate::gr::{GrBatchHandle, GrBeamParams, GrPrompt, Pending, invalid};
use crate::protocol::request::EngineCoreRequestType;
use crate::{EngineCoreClient, EngineCoreOutputStream, Result};

impl EngineCoreClient {
    /// Submit a single GR v2 batch to the selected independent replica.
    /// Only the first internal request ID owns the terminal result and abort.
    pub async fn submit_gr_batch(
        &self,
        prompts: Vec<GrPrompt>,
        params: GrBeamParams,
    ) -> Result<GrBatchHandle> {
        if self.engine_count() != 1 || self.data_parallel_size() != 1 {
            return Err(invalid("GR requires one independent engine per client"));
        }
        let limits = self.ready_response();
        if prompts.len() as u64 > limits.max_num_seqs
            || prompts.iter().map(|p| p.token_ids.len() as u64).sum::<u64>()
                > limits.max_num_batched_tokens
        {
            return Err(invalid(
                "GR batch exceeds engine sequence or prefill budget",
            ));
        }
        let (pending, payload, frames) = Pending::encode(
            prompts,
            params,
            self.config.client_index,
            self.max_model_len(),
        )?;
        let (engine, rx) =
            self.inner.register_request(pending.id.clone(), None, None, NonZeroU32::MIN)?;
        // Arm drop cancellation before the first await, as in call().
        let stream = EngineCoreOutputStream::new(
            pending.id.clone(),
            engine.engine_index().unwrap_or(0),
            self.abort_tx.clone(),
            rx,
        );
        if let Err(error) = self
            .inner
            .send_encoded_to_engine(
                &engine,
                EngineCoreRequestType::SubmitGrSession,
                payload,
                frames,
            )
            .await
        {
            self.inner.rollback_request(&pending.id);
            return Err(error);
        }
        Ok(GrBatchHandle { pending, stream })
    }
}
