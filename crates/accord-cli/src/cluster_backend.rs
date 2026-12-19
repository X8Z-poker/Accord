//! Test-only `CompletionBackend` protocol adapter wired to `accord-engine::ClusterCoordinator`
//! (`ACRD v1`) for loopback E2E protocol verification. Never compiled into the live CLI binary.

use crate::gateway::{
    ChatCompletionRequest, CompletionBackend, CompletionSession, TurnStep, render_chat_prompt,
};
use accord_engine::ClusterCoordinator;
use accord_wire::ActivationQuant;
use anyhow::{Result, bail, ensure};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const GEN_SUFFIX: &str = "<|im_start|>assistant\n";

/// Deterministic test tokenizer for protocol-level Gateway <-> `ClusterCoordinator` E2E tests.
pub fn tokenize_rendered_text(text: &str) -> Vec<u32> {
    let mut ids = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let end = (i + 4).min(bytes.len());
        let mut word = 0u32;
        for &b in &bytes[i..end] {
            word = (word << 8) | (b as u32);
        }
        ids.push(word.max(1));
        i = end;
    }
    if ids.is_empty() {
        ids.push(1);
    }
    ids
}

fn deterministic_embed(tokens: &[u32], row_width: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens.len() * row_width];
    for (row, &tok) in tokens.iter().enumerate() {
        for col in 0..row_width {
            let v = (((tok as usize).wrapping_add(col * 17)) % 64) as f32;
            out[row * row_width + col] = (v - 32.0) * 0.03125;
        }
    }
    out
}

/// Test-only `ACRD v1` protocol completion backend backed by `accord-engine::ClusterCoordinator`.
pub struct CoordinatorCompletionBackend {
    coord: Arc<Mutex<ClusterCoordinator>>,
    quant: ActivationQuant,
    save_ram_budget_per_stage: u64,
    park_ram_budget_per_stage: u64,
    last_restored_pos: Arc<Mutex<Vec<(String, u32)>>>,
}

impl CoordinatorCompletionBackend {
    pub fn new(
        coord: ClusterCoordinator,
        quant: ActivationQuant,
        save_ram_budget_per_stage: u64,
        park_ram_budget_per_stage: u64,
    ) -> Self {
        Self {
            coord: Arc::new(Mutex::new(coord)),
            quant,
            save_ram_budget_per_stage,
            park_ram_budget_per_stage,
            last_restored_pos: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn coordinator_handle(&self) -> Arc<Mutex<ClusterCoordinator>> {
        Arc::clone(&self.coord)
    }

    pub fn restored_positions(&self) -> Vec<(String, u32)> {
        self.last_restored_pos.lock().unwrap().clone()
    }
}

impl CompletionBackend for CoordinatorCompletionBackend {
    fn count_prompt_tokens(&self, req: &ChatCompletionRequest) -> Result<usize> {
        let rendered = render_chat_prompt(req);
        Ok(tokenize_rendered_text(&rendered).len())
    }

    fn start_turn(
        &self,
        req: &ChatCompletionRequest,
        owner_id: &str,
        max_output_tokens: usize,
        cancel: Arc<AtomicBool>,
    ) -> Result<Box<dyn CompletionSession>> {
        ensure!(
            !cancel.load(Ordering::Relaxed),
            "request cancelled before stage prefill"
        );
        let rendered = render_chat_prompt(req);
        let prompt_ids = tokenize_rendered_text(&rendered);
        let gen_suffix_ids = tokenize_rendered_text(GEN_SUFFIX);

        let mut coord = self.coord.lock().unwrap_or_else(|e| e.into_inner());
        if coord.is_tainted() {
            let next_epoch = coord.plan_epoch().saturating_add(1);
            coord.reset_session(next_epoch, false)?;
        }

        let prefill = coord.prefill_with_prefix_cache(
            owner_id,
            &prompt_ids,
            &gen_suffix_ids,
            deterministic_embed,
            self.quant,
            &[],
            self.save_ram_budget_per_stage,
            false,
        )?;
        self.last_restored_pos
            .lock()
            .unwrap()
            .push((owner_id.to_string(), prefill.restored_pos));
        let initial_seed = prefill
            .final_hidden
            .first()
            .copied()
            .unwrap_or(0.0)
            .to_bits();
        drop(coord);

        Ok(Box::new(CoordinatorSession {
            coord: Arc::clone(&self.coord),
            quant: self.quant,
            owner_id: owner_id.to_string(),
            full_turn_ids: prompt_ids,
            park_ram_budget_per_stage: self.park_ram_budget_per_stage,
            max_output_tokens,
            generated: 0,
            seed: initial_seed,
        }))
    }
}

struct CoordinatorSession {
    coord: Arc<Mutex<ClusterCoordinator>>,
    quant: ActivationQuant,
    owner_id: String,
    full_turn_ids: Vec<u32>,
    park_ram_budget_per_stage: u64,
    max_output_tokens: usize,
    generated: usize,
    seed: u32,
}

impl CompletionSession for CoordinatorSession {
    fn next_step(&mut self, cancel: &AtomicBool) -> Result<TurnStep> {
        if cancel.load(Ordering::Relaxed) {
            bail!("turn cancelled by client disconnect or timeout");
        }
        if self.generated >= self.max_output_tokens {
            return Ok(TurnStep::Finished {
                finish_reason: "length".to_string(),
            });
        }
        let next_tok = (self.seed.wrapping_add(self.generated as u32) % 26) + 97;
        let mut coord = self.coord.lock().unwrap_or_else(|e| e.into_inner());
        let outcome = coord.run_speculative_window(
            &[next_tok],
            deterministic_embed,
            self.quant,
            &[],
            |window_toks, _hidden, _taps| (window_toks.len(), None),
        )?;
        self.full_turn_ids.extend_from_slice(&outcome.accepted_tokens);
        self.generated += 1;

        let ch = char::from(b'a' + ((next_tok - 97) as u8 % 26));
        Ok(TurnStep::Token(ch.to_string()))
    }

    fn finalize_turn(&mut self) -> Result<()> {
        let mut coord = self.coord.lock().unwrap_or_else(|e| e.into_inner());
        let park = if self.park_ram_budget_per_stage > 0 {
            Some((
                self.owner_id.as_str(),
                self.full_turn_ids.as_slice(),
                self.park_ram_budget_per_stage,
            ))
        } else {
            None
        };
        let _ = coord.finalize_turn(deterministic_embed, self.quant, park)?;
        Ok(())
    }

    fn abort_turn(&mut self) {
        let mut coord = self.coord.lock().unwrap_or_else(|e| e.into_inner());
        if coord.is_tainted() {
            let next_epoch = coord.plan_epoch().saturating_add(1);
            let _ = coord.reset_session(next_epoch, false);
        } else if coord.finalize_turn(deterministic_embed, self.quant, None).is_err() {
            let next_epoch = coord.plan_epoch().saturating_add(1);
            let _ = coord.reset_session(next_epoch, false);
        }
    }
}
