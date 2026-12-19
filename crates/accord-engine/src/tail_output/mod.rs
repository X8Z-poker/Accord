//! `ACRD 0.6.0` `TailOutput` and same-process `HeadOutput` topology detection, decode-step
//! execution, and `HeadOutput` pending-token turn-flush helpers over `WireOp::StageOutputStep`.
//!
//! Decouples pipeline position (`Head` / `Stage` / `Tail`) from functional capabilities
//! (`CAP_IN_PLACE_HEAD_EMBED`, `CAP_STAGE_OUTPUT_STEP`, `CAP_TOKENIZER`, `CAP_NO_HIDDEN_OUT`).
//! Both `TailOutput` (`stages[N-1]`) and `HeadOutput` (`stages[0]`, `N >= 2`) complete inference
//! via `WireOp::StageOutputStep` (`op = 23`).

mod flush;
#[cfg(test)]
mod head_pipe_tests;
#[cfg(test)]
mod head_tests;
mod prefill;

use crate::coordinator::ClusterCoordinator;
use crate::leader_client::LeaderSampleParams;
use accord_wire::{
    AuxBlock, CAP_IN_PLACE_HEAD_EMBED, CAP_NATIVE_DRAFT, CAP_STAGE_OUTPUT_STEP, CAP_TOKENIZER,
    ForwardWindowReq, NO_PENDING_TOKEN, OpHeader, StageOutputStepReq, StageOutputStepRsp, TapBlock,
    TapDescriptor, WireDType, WireOp, compute_row_width,
    encode_forward_window_req_from_slices_into, encode_stage_output_step_req_from_slices_into,
};
use anyhow::{Context, bail, ensure};

/// Active cluster output/draft placement topology (`op = 23`, `WireOp::StageOutputStep`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputTopology {
    /// Final stage (`stages[N-1]`, including `N == 1`) executes `StageOutputStep` (`op = 23`).
    TailOutput,
    /// Multi-stage U-turn (`N >= 2`): `stages[0]` executes `StageOutputStep` (`op = 23`) while
    /// `stages[1..N]` run pure transformer layers (`StageRole::Stage`).
    HeadOutput,
}

/// Omit `recent_tokens` from wire requests when `repeat_penalty` is effectively `1.0` (disabled).
pub(crate) fn effective_recent_tokens_slice(params: &LeaderSampleParams) -> &[u32] {
    if (params.repeat_penalty - 1.0).abs() <= 1e-6 {
        &[]
    } else {
        &params.recent_tokens
    }
}

impl ClusterCoordinator {
    /// Detect the active `op = 23` output topology strictly (fail-closed when ambiguous or absent).
    pub fn detect_output_topology(&self) -> anyhow::Result<OutputTopology> {
        let n = self.stages.len();
        ensure!(n > 0, "cluster has no connected stages");
        let last = n - 1;
        if n == 1 {
            ensure!(
                (self.stages[0].ready.capabilities & CAP_STAGE_OUTPUT_STEP) != 0,
                "single-stage cluster does not advertise CAP_STAGE_OUTPUT_STEP"
            );
            return Ok(OutputTopology::TailOutput);
        }
        for mid in 1..last {
            ensure!(
                (self.stages[mid].ready.capabilities & CAP_STAGE_OUTPUT_STEP) == 0,
                "middle stage {mid} must not advertise CAP_STAGE_OUTPUT_STEP"
            );
        }
        let head_out = (self.stages[0].ready.capabilities & CAP_STAGE_OUTPUT_STEP) != 0;
        let tail_out = (self.stages[last].ready.capabilities & CAP_STAGE_OUTPUT_STEP) != 0;
        match (head_out, tail_out) {
            (false, true) => Ok(OutputTopology::TailOutput),
            (true, false) => Ok(OutputTopology::HeadOutput),
            (true, true) => bail!(
                "ambiguous output topology: both Stage 0 and Stage {last} advertise CAP_STAGE_OUTPUT_STEP"
            ),
            (false, false) => bail!(
                "no stage advertises CAP_STAGE_OUTPUT_STEP (expected Stage 0 for HeadOutput or Stage {last} for TailOutput)"
            ),
        }
    }

    /// Return the active output topology (`TailOutput` or `HeadOutput`), defaulting to
    /// `TailOutput` when queried before `CAP_STAGE_OUTPUT_STEP` is active.
    pub fn output_topology(&self) -> OutputTopology {
        self.detect_output_topology().unwrap_or(OutputTopology::TailOutput)
    }

    /// Stage index that owns `WireOp::StageOutputStep` (`0` for `HeadOutput`, `N - 1` for `TailOutput`).
    pub fn output_stage_index(&self) -> usize {
        match self.output_topology() {
            OutputTopology::HeadOutput => 0,
            OutputTopology::TailOutput => self.stages.len().saturating_sub(1),
        }
    }

    /// True when the cluster has an unambiguous `CAP_STAGE_OUTPUT_STEP` owner (`TailOutput` or `HeadOutput`).
    pub fn supports_output_step(&self) -> bool {
        self.detect_output_topology().is_ok()
    }

    /// Backwards-compatible alias for [`Self::supports_output_step`].
    pub fn supports_tail_output(&self) -> bool {
        self.supports_output_step()
    }

    /// True when the output stage advertises native in-stage speculative drafting (`CAP_NATIVE_DRAFT`).
    pub fn tail_supports_native_draft(&self) -> bool {
        let Ok(topo) = self.detect_output_topology() else {
            return false;
        };
        let idx = match topo {
            OutputTopology::HeadOutput => 0,
            OutputTopology::TailOutput => self.stages.len() - 1,
        };
        (self.stages[idx].ready.capabilities & CAP_NATIVE_DRAFT) != 0
    }

    /// Default `max_draft_tokens` (`max_window - 1` when `CAP_NATIVE_DRAFT` is advertised, `0` otherwise).
    pub fn tail_default_max_draft(&self) -> u32 {
        if self.tail_supports_native_draft() {
            self.max_window.saturating_sub(1)
        } else {
            0
        }
    }

    /// Return the stage index that owns `LeaderChatPrepare` (`CAP_TOKENIZER`),
    /// preferring `output_stage_index()` when it advertises `CAP_TOKENIZER`.
    pub fn tokenizer_stage_index(&self) -> usize {
        if let Ok(topo) = self.detect_output_topology() {
            let out_idx = match topo {
                OutputTopology::HeadOutput => 0,
                OutputTopology::TailOutput => self.stages.len() - 1,
            };
            if (self.stages[out_idx].ready.capabilities & CAP_TOKENIZER) != 0 {
                return out_idx;
            }
        }
        if let Some(idx) = self
            .stages
            .iter()
            .rposition(|s| (s.ready.capabilities & CAP_TOKENIZER) != 0)
        {
            return idx;
        }
        0
    }

    /// Dispatch a single `WireOp::StageOutputStep` (`op = 23`) RPC to the active output stage.
    pub fn dispatch_stage_output_step(
        &mut self,
        req: &StageOutputStepReq,
    ) -> anyhow::Result<StageOutputStepRsp> {
        self.ensure_healthy()?;
        let topo = self.detect_output_topology()?;
        let out_idx = match topo {
            OutputTopology::HeadOutput => 0,
            OutputTopology::TailOutput => self.stages.len() - 1,
        };
        let hidden_dim = self.manifest.body.hidden_dim;
        let max_window = self.max_window;
        let res = self.stages[out_idx].exchange_stage_output_step(req, hidden_dim, max_window);
        if res.is_err() {
            self.taint_stage_and_drop_channel(out_idx);
        }
        res
    }

    /// Execute one speculative decode window in `TailOutput` or `HeadOutput` mode.
    #[allow(clippy::too_many_arguments)]
    pub fn step_tail_output(
        &mut self,
        window_tokens: &[u32],
        quant: WireDType,
        requested_taps: &[TapDescriptor],
        params: &LeaderSampleParams,
        max_draft_tokens: u32,
        aux_in: &[AuxBlock],
    ) -> anyhow::Result<StageOutputStepRsp> {
        self.ensure_healthy()?;
        self.check_quant(quant)?;
        self.validate_requested_taps_against_manifest(requested_taps)?;
        let topology = self.detect_output_topology()?;
        ensure!(
            !window_tokens.is_empty() && window_tokens.len() <= self.max_window as usize,
            "window_tokens len {} out of range 1..={}",
            window_tokens.len(),
            self.max_window
        );
        ensure!(
            window_tokens.iter().all(|&t| t != NO_PENDING_TOKEN),
            "window_tokens contains NO_PENDING_TOKEN"
        );

        let hidden_dim = self.manifest.body.hidden_dim;
        let row_width = compute_row_width(hidden_dim, self.manifest.body.hc_n)?;
        let row_width_u32 = u32::try_from(row_width).context("row_width overflow")?;
        let n_tok = u32::try_from(window_tokens.len()).context("window_tokens len overflow")?;
        let pos = self.slot().forwarded_pos;
        let upstream_rollback = self.slot().uncommitted_spec_tail;
        let eff_max_draft = max_draft_tokens.min(self.max_window.saturating_sub(1));
        let n_stages = self.stages.len();
        let out_idx = match topology {
            OutputTopology::HeadOutput => 0,
            OutputTopology::TailOutput => n_stages - 1,
        };

        let mut mutated = false;
        let step_res = (|| -> anyhow::Result<StageOutputStepRsp> {
            let recent_tokens = effective_recent_tokens_slice(params);
            let rsp = if n_stages == 1 {
                self.op_seq = self.op_seq.checked_add(1).context("op_seq overflow")?;
                let hdr = OpHeader::new(
                    self.plan_epoch,
                    self.req_id,
                    self.op_seq,
                    pos,
                    self.active_slot,
                    WireDType::None,
                    0,
                );
                let req_flags = StageOutputStepReq::wire_flags_for(
                    WireDType::None,
                    0,
                    !aux_in.is_empty(),
                );
                let max_window = self.max_window;
                mutated = true;
                let res = self.stages[out_idx].exchange_stage_output_step_with(
                    &hdr,
                    req_flags,
                    max_window,
                    |buf| {
                        encode_stage_output_step_req_from_slices_into(
                            &hdr,
                            0,
                            n_tok,
                            row_width_u32,
                            eff_max_draft,
                            params.temperature,
                            params.top_p,
                            params.min_p,
                            params.top_k,
                            params.repeat_penalty,
                            params.seed,
                            params.top_logprobs,
                            recent_tokens,
                            window_tokens,
                            &[],
                            &[],
                            aux_in,
                            hidden_dim,
                            buf,
                        )
                    },
                );
                if res.is_err() {
                    self.taint_stage_and_drop_channel(out_idx);
                }
                res?
            } else {
                ensure!(
                    (self.stages[0].ready.capabilities & CAP_IN_PLACE_HEAD_EMBED) != 0,
                    "Stage 0 must advertise CAP_IN_PLACE_HEAD_EMBED for {topology:?} decode"
                );
                let expected_end = pos.checked_add(n_tok).context("window pos overflow")?;
                let mut cur_hidden = Vec::<u8>::new();
                let mut cur_dtype = WireDType::None;
                let mut collected_taps = Vec::<TapBlock>::new();
                let mut cur_aux = Vec::<AuxBlock>::new();
                let fwd_end = match topology {
                    OutputTopology::HeadOutput => n_stages,
                    OutputTopology::TailOutput => n_stages - 1,
                };

                for si in 0..fwd_end {
                    let op_seq = self.next_op_seq()?;
                    let mut stage_taps = if topology == OutputTopology::HeadOutput && si == 0 {
                        Vec::new()
                    } else {
                        self.stages[si].filter_owned_taps(requested_taps)
                    };
                    for st_tap in &mut stage_taps {
                        st_tap.n_rows = n_tok;
                    }
                    let stage_rollback = if topology == OutputTopology::HeadOutput && si == 0 {
                        0
                    } else {
                        upstream_rollback
                    };
                    let req_dtype = if si == 0 { WireDType::None } else { cur_dtype };
                    let hdr = OpHeader::new(
                        self.plan_epoch,
                        self.req_id,
                        op_seq,
                        pos,
                        self.active_slot,
                        req_dtype,
                        0,
                    );
                    let req_tokens: &[u32] = if si == 0 { window_tokens } else { &[] };
                    let req_hidden: &[u8] = if si == 0 { &[] } else { &cur_hidden };
                    let req_aux: &[AuxBlock] = if si == 0 { aux_in } else { &cur_aux };
                    let req_flags = ForwardWindowReq::wire_flags_for(
                        req_dtype,
                        stage_rollback,
                        !req_tokens.is_empty(),
                        !req_aux.is_empty(),
                    );
                    mutated = true;
                    let fwd_rsp = self.stages[si].exchange_activation_with(
                        WireOp::ForwardWindow,
                        req_flags,
                        quant.flag_bits(),
                        &hdr,
                        n_tok,
                        n_tok,
                        row_width_u32,
                        hidden_dim,
                        expected_end,
                        &stage_taps,
                        quant,
                        |buf| {
                            encode_forward_window_req_from_slices_into(
                                &hdr,
                                stage_rollback,
                                n_tok,
                                row_width_u32,
                                &stage_taps,
                                req_tokens,
                                req_hidden,
                                req_aux,
                                hidden_dim,
                                buf,
                            )
                        },
                    )?;
                    collected_taps.extend(fwd_rsp.taps);
                    cur_hidden = fwd_rsp.hidden_encoded;
                    cur_dtype = fwd_rsp.hdr.dtype;
                    cur_aux = fwd_rsp.aux;
                }
                if collected_taps.len() > 1 {
                    collected_taps.sort_by_key(|t| (t.desc.tap_order, t.desc.layer_id));
                }

                self.op_seq = self.op_seq.checked_add(1).context("op_seq overflow")?;
                let hdr = OpHeader::new(
                    self.plan_epoch,
                    self.req_id,
                    self.op_seq,
                    pos,
                    self.active_slot,
                    cur_dtype,
                    0,
                );
                let req_flags =
                    StageOutputStepReq::wire_flags_for(cur_dtype, 0, !cur_aux.is_empty());
                let max_window = self.max_window;
                mutated = true;
                let res = self.stages[out_idx].exchange_stage_output_step_with(
                    &hdr,
                    req_flags,
                    max_window,
                    |buf| {
                        encode_stage_output_step_req_from_slices_into(
                            &hdr,
                            0,
                            n_tok,
                            row_width_u32,
                            eff_max_draft,
                            params.temperature,
                            params.top_p,
                            params.min_p,
                            params.top_k,
                            params.repeat_penalty,
                            params.seed,
                            params.top_logprobs,
                            recent_tokens,
                            window_tokens,
                            &collected_taps,
                            &cur_hidden,
                            &cur_aux,
                            hidden_dim,
                            buf,
                        )
                    },
                );
                if res.is_err() {
                    self.taint_stage_and_drop_channel(out_idx);
                }
                res?
            };

            let committed_in_window = (rsp.accepted_count as usize) + 1;
            ensure!(
                committed_in_window <= window_tokens.len(),
                "StageOutputStepRsp accepted_count + 1 ({committed_in_window}) > window_tokens.len() ({})",
                window_tokens.len()
            );
            Ok(rsp)
        })();

        let rsp = self.finish_mutated(step_res, mutated)?;

        let committed_in_window = (rsp.accepted_count as usize) + 1;
        let slot = self.slot_mut();
        slot.forwarded_pos = rsp.hdr.position;
        slot.uncommitted_spec_tail = rsp.upstream_rollback_tokens;
        slot.tail_stage_rolled_back = topology == OutputTopology::TailOutput;
        slot.committed_tokens
            .extend_from_slice(&window_tokens[..committed_in_window]);
        slot.active_requested_taps = requested_taps.to_vec();
        slot.pending_token = rsp
            .emitted
            .last()
            .filter(|t| !t.is_eos && !t.is_stop)
            .map(|t| t.token_id);
        Ok(rsp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefill::{
        OpSeqAllocator, TailOutputFinalStep, run_sequential_tail_output_prefill,
    };
    use crate::coordinator::{PipelineRoutingMode, StageConnectTarget};
    use crate::vault_cache::{ClusterManifest, ManifestBody, ManifestStageSpec};
    use accord_wire::{
        ActivationRsp, CAP_NATIVE_DRAFT, CAP_NO_HIDDEN_OUT, CAP_OUTPUT_HEAD, OP_FLAG_NO_HIDDEN_OUT,
        OP_FLAG_PREFILL_FINAL, PrefillChunkReq, StageRole, hex_encode_32,
    };
    use accord_wire_c::{
        AcrdEmittedToken, AcrdForwardView, AcrdOutputStepResult, AcrdSamplingParams,
        AcrdServerConfig, AcrdStageCallbacks, AcrdStageConfig, acrd_serve_stage_tcp,
    };
    use std::ffi::{CString, c_char, c_int, c_void};
    use std::net::{IpAddr, Ipv4Addr, SocketAddr};
    use std::sync::mpsc;
    use std::time::Duration;

    struct Stage0Ctx {
        port_tx: Option<mpsc::Sender<u16>>,
        last_rollback: u32,
    }

    struct Stage1Ctx {
        port_tx: Option<mpsc::Sender<u16>>,
        step_calls: u32,
        emitted: Vec<AcrdEmittedToken>,
        next_tokens: Vec<u32>,
    }

    unsafe extern "C" fn s0_listen(ctx: *mut c_void, port: u16) {
        let c = unsafe { &mut *(ctx as *mut Stage0Ctx) };
        if let Some(tx) = c.port_tx.take() {
            let _ = tx.send(port);
        }
    }

    unsafe extern "C" fn s0_forward(
        ctx: *mut c_void,
        req: *const AcrdForwardView,
        out_hidden_f32: *mut f32,
        out_hidden_cap: usize,
        out_rows: *mut u32,
        out_new_pos: *mut u32,
        _err_buf: *mut c_char,
        _err_cap: usize,
    ) -> c_int {
        let c = unsafe { &mut *(ctx as *mut Stage0Ctx) };
        let r = unsafe { &*req };
        if r.is_prefill == 0 {
            c.last_rollback = r.rollback_tokens;
        }
        let toks = unsafe { std::slice::from_raw_parts(r.token_ids, r.n_tokens as usize) };
        let rw = r.row_width as usize;
        assert!(toks.len() * rw <= out_hidden_cap);
        let out = unsafe { std::slice::from_raw_parts_mut(out_hidden_f32, toks.len() * rw) };
        for (ti, &tok) in toks.iter().enumerate() {
            for d in 0..rw {
                out[ti * rw + d] = ((tok % 17) as f32) * 0.125 + (d % 4) as f32 * 0.0625;
            }
        }
        unsafe {
            *out_rows = r.n_tokens;
            *out_new_pos = r.position + r.n_tokens;
        }
        0
    }

    unsafe extern "C" fn s1_listen(ctx: *mut c_void, port: u16) {
        let c = unsafe { &mut *(ctx as *mut Stage1Ctx) };
        if let Some(tx) = c.port_tx.take() {
            let _ = tx.send(port);
        }
    }

    unsafe extern "C" fn s1_forward(
        _ctx: *mut c_void,
        req: *const AcrdForwardView,
        _out_hidden_f32: *mut f32,
        _out_hidden_cap: usize,
        out_rows: *mut u32,
        out_new_pos: *mut u32,
        _err_buf: *mut c_char,
        _err_cap: usize,
    ) -> c_int {
        let r = unsafe { &*req };
        unsafe {
            *out_rows = if (r.op_flags & OP_FLAG_NO_HIDDEN_OUT) != 0 {
                0
            } else {
                r.n_tokens
            };
            *out_new_pos = r.position + r.n_tokens;
        }
        0
    }

    unsafe extern "C" fn s1_output_step(
        ctx: *mut c_void,
        req: *const AcrdForwardView,
        _sampling: *const AcrdSamplingParams,
        _max_draft: u32,
        out_res: *mut AcrdOutputStepResult,
        _err_buf: *mut c_char,
        _err_cap: usize,
    ) -> c_int {
        let c = unsafe { &mut *(ctx as *mut Stage1Ctx) };
        let r = unsafe { &*req };
        c.step_calls += 1;
        c.emitted.clear();
        let o = unsafe { &mut *out_res };
        if (r.op_flags & OP_FLAG_PREFILL_FINAL) != 0 {
            c.emitted.push(AcrdEmittedToken {
                token_id: 500,
                item_flags: 0,
                piece_utf8: b"Hi".as_ptr(),
                piece_len: 2,
            });
            c.next_tokens = vec![500, 501, 502, 503];
            o.new_committed_pos = r.position + r.n_tokens;
            o.accepted_count = 0;
            o.upstream_rollback_tokens = 0;
        } else {
            // Accept 1 of 3 drafted tokens -> emit 2 tokens, tell Stage 0 to rollback 2.
            c.emitted.push(AcrdEmittedToken {
                token_id: 501,
                item_flags: 0,
                piece_utf8: b"!".as_ptr(),
                piece_len: 1,
            });
            c.emitted.push(AcrdEmittedToken {
                token_id: 600,
                item_flags: 0,
                piece_utf8: b"?".as_ptr(),
                piece_len: 1,
            });
            c.next_tokens = vec![600, 601, 602, 603];
            o.new_committed_pos = r.position + 2;
            o.accepted_count = 1;
            o.upstream_rollback_tokens = r.n_tokens.saturating_sub(2);
        }
        o.emitted = c.emitted.as_ptr();
        o.emitted_count = c.emitted.len();
        o.next_window_tokens = c.next_tokens.as_ptr();
        o.next_window_len = c.next_tokens.len();
        0
    }

    unsafe extern "C" fn s1_chat_prepare(
        _ctx: *mut c_void,
        _req_json: *const c_char,
        _req_len: usize,
        rsp_buf: *mut c_char,
        rsp_cap: usize,
        out_len: *mut usize,
        _err_buf: *mut c_char,
        _err_cap: usize,
    ) -> c_int {
        let json = br#"{"prompt_ids":[1,2,3,4,5,6,7,8,9,10],"generation_suffix_ids":[],"eos_ids":[2],"vocab_size":1024}"#;
        if json.len() > rsp_cap {
            return -1;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(json.as_ptr(), rsp_buf as *mut u8, json.len());
            *out_len = json.len();
        }
        0
    }

    #[test]
    fn coordinator_two_stage_tail_output_c_abi_tcp_e2e() {
        let secret0 = [0x11u8; 32];
        let secret1 = [0x22u8; 32];
        let slice0_sha = [0xAAu8; 32];
        let slice1_sha = [0xBBu8; 32];
        let body = ManifestBody {
            protocol_version: accord_wire::ACRD_VERSION,
            model_id: "test-tail-output".into(),
            arch: "qwen35moe".into(),
            hidden_dim: 64,
            hc_n: 1,
            wire_quant: WireDType::Q8_0,
            source_shard_digests: vec![hex_encode_32(&[0x55u8; 32])],
            auxiliary_digests: std::collections::BTreeMap::new(),
            stages: vec![
                ManifestStageSpec {
                    stage_id: 0,
                    island_id: "sub_node".into(),
                    unit_id: "cpu0".into(),
                    role: StageRole::Head,
                    first_layer: 0,
                    end_layer: 8,
                    slice_sha256: hex_encode_32(&slice0_sha),
                    owned_tap_layers: Vec::new(),
                    disk_spill: false,
                },
                ManifestStageSpec {
                    stage_id: 1,
                    island_id: "main_gpu".into(),
                    unit_id: "gpu0".into(),
                    role: StageRole::Tail,
                    first_layer: 8,
                    end_layer: 40,
                    slice_sha256: hex_encode_32(&slice1_sha),
                    owned_tap_layers: Vec::new(),
                    disk_spill: false,
                },
            ],
        };
        let manifest = ClusterManifest::from_body(body).unwrap();
        let manifest_id = manifest.manifest_id;

        let (tx0, rx0) = mpsc::channel();
        let (tx1, rx1) = mpsc::channel();

        let t0 = std::thread::spawn(move || {
            let listen = CString::new("127.0.0.1:0").unwrap();
            let wid = CString::new("sub_node.stage_0").unwrap();
            let mut ctx = Box::new(Stage0Ctx {
                port_tx: Some(tx0),
                last_rollback: 99,
            });
            let ctx_ptr = (&mut *ctx as *mut Stage0Ctx) as *mut c_void;
            let srv_cfg = AcrdServerConfig {
                abi_version: accord_wire_c::ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
                listen_addr: listen.as_ptr(),
                peer_id: wid.as_ptr(),
                allowed_initiator_id: std::ptr::null(),
                secret: secret0.as_ptr(),
                secret_len: secret0.len(),
                secret_file_path: std::ptr::null(),
                io_timeout_secs: 10,
                reserved0: 0,
                on_listening: Some(s0_listen),
                on_listening_ctx: ctx_ptr,
            };
            let stage_cfg = AcrdStageConfig {
                abi_version: accord_wire_c::ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdStageConfig>() as u32,
                stage_id: 0,
                role: StageRole::Head as u8,
                wire_quant: WireDType::Q8_0 as u8,
                max_slots: 1,
                reserved0: 0,
                first_layer: 0,
                end_layer: 8,
                hidden_dim: 64,
                hc_n: 1,
                max_chunk: 16,
                max_window: 8,
                plan_epoch: 1,
                capabilities: CAP_IN_PLACE_HEAD_EMBED,
                manifest_id,
                slice_sha256: slice0_sha,
                owned_tap_layers: std::ptr::null(),
                n_owned_taps: 0,
            };
            let cb = AcrdStageCallbacks {
                abi_version: accord_wire_c::ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdStageCallbacks>() as u32,
                user_ctx: ctx_ptr,
                on_listening: None,
                on_forward: Some(s0_forward),
                on_stage_output_step: None,
                on_finalize_turn: None,
                on_reset: None,
                on_save_state: None,
                on_restore_state: None,
                on_chat_prepare_json: None,
                on_collect_taps: None,
            };
            assert_eq!(
                unsafe { acrd_serve_stage_tcp(&srv_cfg, &stage_cfg, &cb, std::ptr::null()) },
                0
            );
            ctx.last_rollback
        });

        let t1 = std::thread::spawn(move || {
            let listen = CString::new("127.0.0.1:0").unwrap();
            let wid = CString::new("main_gpu.stage_1").unwrap();
            let mut ctx = Box::new(Stage1Ctx {
                port_tx: Some(tx1),
                step_calls: 0,
                emitted: Vec::new(),
                next_tokens: Vec::new(),
            });
            let ctx_ptr = (&mut *ctx as *mut Stage1Ctx) as *mut c_void;
            let srv_cfg = AcrdServerConfig {
                abi_version: accord_wire_c::ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
                listen_addr: listen.as_ptr(),
                peer_id: wid.as_ptr(),
                allowed_initiator_id: std::ptr::null(),
                secret: secret1.as_ptr(),
                secret_len: secret1.len(),
                secret_file_path: std::ptr::null(),
                io_timeout_secs: 10,
                reserved0: 0,
                on_listening: Some(s1_listen),
                on_listening_ctx: ctx_ptr,
            };
            let stage_cfg = AcrdStageConfig {
                abi_version: accord_wire_c::ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdStageConfig>() as u32,
                stage_id: 1,
                role: StageRole::Tail as u8,
                wire_quant: WireDType::Q8_0 as u8,
                max_slots: 1,
                reserved0: 0,
                first_layer: 8,
                end_layer: 40,
                hidden_dim: 64,
                hc_n: 1,
                max_chunk: 16,
                max_window: 8,
                plan_epoch: 1,
                capabilities: CAP_TOKENIZER
                    | CAP_OUTPUT_HEAD
                    | CAP_NATIVE_DRAFT
                    | CAP_STAGE_OUTPUT_STEP
                    | CAP_NO_HIDDEN_OUT,
                manifest_id,
                slice_sha256: slice1_sha,
                owned_tap_layers: std::ptr::null(),
                n_owned_taps: 0,
            };
            let cb = AcrdStageCallbacks {
                abi_version: accord_wire_c::ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdStageCallbacks>() as u32,
                user_ctx: ctx_ptr,
                on_listening: None,
                on_forward: Some(s1_forward),
                on_stage_output_step: Some(s1_output_step),
                on_finalize_turn: None,
                on_reset: None,
                on_save_state: None,
                on_restore_state: None,
                on_chat_prepare_json: Some(s1_chat_prepare),
                on_collect_taps: None,
            };
            assert_eq!(
                unsafe { acrd_serve_stage_tcp(&srv_cfg, &stage_cfg, &cb, std::ptr::null()) },
                0
            );
            ctx.step_calls
        });

        let p0 = rx0.recv_timeout(Duration::from_secs(5)).unwrap();
        let p1 = rx1.recv_timeout(Duration::from_secs(5)).unwrap();
        let targets = vec![
            StageConnectTarget::tcp(
                0,
                "sub_node",
                "sub_node.stage_0",
                StageRole::Head,
                SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), p0),
                secret0.to_vec(),
            ),
            StageConnectTarget::tcp(
                1,
                "main_gpu",
                "main_gpu.stage_1",
                StageRole::Tail,
                SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), p1),
                secret1.to_vec(),
            ),
        ];

        let mut coord = ClusterCoordinator::connect(
            "host_0",
            manifest,
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            16,
            8,
            Duration::from_secs(10),
        )
        .unwrap();
        assert_eq!(coord.output_topology(), OutputTopology::TailOutput);
        assert_eq!(coord.tokenizer_stage_index(), 1);

        // 1. ChatPrepare routes automatically to Stage 1 (CAP_TOKENIZER)!
        let prep = coord
            .leader_prepare_chat(&accord_wire::LeaderChatPrepareReq {
                messages: Vec::new(),
                enable_thinking: None,
            })
            .unwrap();
        assert_eq!(prep.prompt_ids.len(), 10);

        // 2. Multi-chunk prefill (20 tokens with max_chunk=16 -> chunk0=16 NO_HIDDEN_OUT, chunk1=4 PREFILL_FINAL)
        let prompt: Vec<u32> = (1..=20).collect();
        let params = LeaderSampleParams::default();
        let pf = coord
            .prefill_tail_output(&prompt, WireDType::Q8_0, &[], &params, 3, &[])
            .unwrap();
        assert_eq!(pf.emitted[0].token_id, 500);
        assert_eq!(pf.next_window_tokens, vec![500, 501, 502, 503]);
        assert_eq!(coord.forwarded_pos(), 20);

        // 3. Decode step 1 -> accepts 1 of 3 drafts, returns upstream_rollback=2
        let s1 = coord
            .step_tail_output(&pf.next_window_tokens, WireDType::Q8_0, &[], &params, 3, &[])
            .unwrap();
        assert_eq!(s1.accepted_count, 1);
        assert_eq!(s1.upstream_rollback_tokens, 2);
        assert_eq!(coord.forwarded_pos(), 22);

        // 4. Decode step 2 -> automatically piggybacks rollback_tokens=2 to Stage 0!
        let s2 = coord
            .step_tail_output(&s1.next_window_tokens, WireDType::Q8_0, &[], &params, 3, &[])
            .unwrap();
        assert_eq!(s2.accepted_count, 1);
        assert_eq!(coord.forwarded_pos(), 24);

        coord.shutdown_all();
        let last_s0_rb = t0.join().unwrap();
        let s1_calls = t1.join().unwrap();
        assert_eq!(last_s0_rb, 2, "Stage 0 must receive piggybacked rollback_tokens=2");
        assert_eq!(s1_calls, 3, "Stage 1 should handle 1 prefill_final + 2 decode steps");
    }

    #[test]
    fn tail_output_taints_on_stage_output_step_correlation_failure_and_post_stage0_fault() {
        use accord_wire::{
            AuthenticatedChannel, FrameBounds, LeaderDraftTokenOut, PeerCredentialPolicy,
            ReadyAck, ReplayGuard, hex_encode_32, sha256,
        };
        use std::collections::BTreeMap;
        use std::net::TcpListener;
        use std::thread;
        use std::time::Duration;

        let sha0 = sha256(b"tail-taint-s0");
        let sha1 = sha256(b"tail-taint-s1");
        let sec0 = b"tail-taint-secret-0-32-bytes!!!!".to_vec();
        let sec1 = b"tail-taint-secret-1-32-bytes!!!!".to_vec();
        let manifest = ClusterManifest::from_body(ManifestBody {
            protocol_version: 1,
            model_id: "tail-taint-test".into(),
            arch: "qwen3next".into(),
            source_shard_digests: vec![hex_encode_32(&sha0)],
            auxiliary_digests: BTreeMap::new(),
            hidden_dim: 32,
            hc_n: 1,
            wire_quant: WireDType::Q8_0,
            stages: vec![
                ManifestStageSpec {
                    stage_id: 0,
                    island_id: "isl_0".into(),
                    unit_id: "gpu0".into(),
                    role: StageRole::Head,
                    first_layer: 0,
                    end_layer: 2,
                    slice_sha256: hex_encode_32(&sha0),
                    owned_tap_layers: vec![],
                    disk_spill: false,
                },
                ManifestStageSpec {
                    stage_id: 1,
                    island_id: "isl_1".into(),
                    unit_id: "gpu0".into(),
                    role: StageRole::Tail,
                    first_layer: 2,
                    end_layer: 4,
                    slice_sha256: hex_encode_32(&sha1),
                    owned_tap_layers: vec![],
                    disk_spill: false,
                },
            ],
        })
        .unwrap();
        let mid = manifest.manifest_id;

        let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a0 = l0.local_addr().unwrap();
        let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a1 = l1.local_addr().unwrap();

        let make_ready = move |stage_id: u16, role: StageRole, first: u32, end: u32, sha: [u8; 32], caps: u64, ep: u64| {
            ReadyAck {
                stage_id,
                role,
                first_layer: first,
                end_layer: end,
                slice_sha256: sha,
                manifest_id: mid,
                plan_epoch: ep,
                hidden_dim: 32,
                hc_n: 1,
                max_chunk: 16,
                max_window: 8,
                max_slots: 1,
                capabilities: caps,
                owned_tap_layers: vec![],
            }
        };

        let s0_sec = sec0.clone();
        let t0 = thread::spawn(move || {
            let bounds = FrameBounds::new(32, 1, 16, 8, 0).unwrap();
            let policy = PeerCredentialPolicy::host_to_stage("host_0", "stage_0", StageRole::Head);
            let mut replay = ReplayGuard::new(32);
            let (sock, _) = l0.accept().unwrap();
            let mut ch = AuthenticatedChannel::accept_responder(
                sock, &s0_sec, &policy, bounds, &mut replay,
            )
            .unwrap();
            let (h, _) = ch.recv_frame().unwrap().unwrap();
            assert_eq!(h.op, WireOp::HelloReady);
            ch.send_frame(
                WireOp::HelloReady,
                0,
                &make_ready(0, StageRole::Head, 0, 2, sha0, CAP_IN_PLACE_HEAD_EMBED, 1)
                    .encode()
                    .unwrap(),
            )
            .unwrap();

            // Connection stays up through ResetSession (Stage 0 is clean during Stage 1 correlation failure).
            let (h, pay) = ch.recv_frame().unwrap().unwrap();
            assert_eq!(h.op, WireOp::ResetSession);
            let rreq = accord_wire::ResetSessionReq::decode(pay).unwrap();
            let rrsp = accord_wire::ResetSessionRsp {
                hdr: rreq.hdr,
                cleared_snapshots: rreq.clear_snapshots,
                quarantine_lifted: true,
            };
            ch.send_frame(WireOp::ResetSession, 0, &rrsp.encode().unwrap())
                .unwrap();

            // Phase 2: prefill_tail_output_for_owner succeeds on Stage 0 (mutating Stage 0!),
            // then Stage 1 fails with a bad reply.
            let (h, pay) = ch.recv_frame().unwrap().unwrap();
            assert_eq!(h.op, WireOp::PrefillChunk);
            let preq = PrefillChunkReq::decode(pay, h.flags, 32).unwrap();
            let mut hid = Vec::new();
            accord_wire::encode_rows(
                WireDType::Q8_0,
                &vec![0.0f32; (preq.n_tokens as usize) * 32],
                preq.n_tokens as usize,
                32,
                &mut hid,
            )
            .unwrap();
            let mut rhdr = preq.hdr;
            rhdr.dtype = WireDType::Q8_0;
            rhdr.position = preq.hdr.position + preq.n_tokens;
            let arsp = ActivationRsp {
                hdr: rhdr,
                out_rows: preq.n_tokens,
                row_width: 32,
                hidden_encoded: hid,
                taps: vec![],
                aux: vec![],
            };
            ch.send_frame(
                WireOp::PrefillChunk,
                arsp.wire_flags(),
                &arsp.encode(32).unwrap(),
            )
            .unwrap();
        });

        let s1_sec = sec1.clone();
        let t1 = thread::spawn(move || {
            let bounds = FrameBounds::new(32, 1, 16, 8, 0).unwrap();
            let policy = PeerCredentialPolicy::host_to_stage("host_0", "stage_1", StageRole::Tail);
            let mut replay = ReplayGuard::new(32);
            let tail_caps = CAP_STAGE_OUTPUT_STEP | CAP_OUTPUT_HEAD | CAP_NO_HIDDEN_OUT;

            // Conn 1: StageOutputStep returns mismatched op_seq -> MUST taint + drop Stage 1 channel!
            let (sock, _) = l1.accept().unwrap();
            let mut ch = AuthenticatedChannel::accept_responder(
                sock, &s1_sec, &policy, bounds, &mut replay,
            )
            .unwrap();
            let (h, _) = ch.recv_frame().unwrap().unwrap();
            assert_eq!(h.op, WireOp::HelloReady);
            ch.send_frame(
                WireOp::HelloReady,
                0,
                &make_ready(1, StageRole::Tail, 2, 4, sha1, tail_caps, 1)
                    .encode()
                    .unwrap(),
            )
            .unwrap();
            let (h, pay) = ch.recv_frame().unwrap().unwrap();
            assert_eq!(h.op, WireOp::StageOutputStep);
            let req = StageOutputStepReq::decode(pay, h.flags, 32).unwrap();
            let mut bad_hdr = req.hdr;
            bad_hdr.dtype = WireDType::None;
            bad_hdr.op_seq += 55;
            let bad_rsp = StageOutputStepRsp {
                hdr: bad_hdr,
                accepted_count: 0,
                upstream_rollback_tokens: 0,
                emitted: vec![LeaderDraftTokenOut {
                    token_id: 1,
                    is_eos: false,
                    is_stop: false,
                    piece_bytes: b"x".to_vec(),
                    logprobs: vec![],
                }],
                next_window_tokens: vec![1],
                aux_out: vec![],
            };
            ch.send_frame(WireOp::StageOutputStep, 0, &bad_rsp.encode().unwrap())
                .unwrap();
            drop(ch);

            // Conn 2: ResetSession recovers epoch 2, then prefill_tail_output_for_owner sends
            // StageOutputStep after Stage 0 succeeded; Stage 1 returns corrupt bytes -> MUST taint!
            let (sock, _) = l1.accept().unwrap();
            let mut ch = AuthenticatedChannel::accept_responder(
                sock, &s1_sec, &policy, bounds, &mut replay,
            )
            .unwrap();
            let (h, _) = ch.recv_frame().unwrap().unwrap();
            assert_eq!(h.op, WireOp::HelloReady);
            ch.send_frame(
                WireOp::HelloReady,
                0,
                &make_ready(1, StageRole::Tail, 2, 4, sha1, tail_caps, 1)
                    .encode()
                    .unwrap(),
            )
            .unwrap();
            let (h, pay) = ch.recv_frame().unwrap().unwrap();
            assert_eq!(h.op, WireOp::ResetSession);
            let rreq = accord_wire::ResetSessionReq::decode(pay).unwrap();
            let rrsp = accord_wire::ResetSessionRsp {
                hdr: rreq.hdr,
                cleared_snapshots: rreq.clear_snapshots,
                quarantine_lifted: true,
            };
            ch.send_frame(WireOp::ResetSession, 0, &rrsp.encode().unwrap())
                .unwrap();

            let (h, _) = ch.recv_frame().unwrap().unwrap();
            assert_eq!(h.op, WireOp::StageOutputStep);
            ch.send_frame(WireOp::StageOutputStep, 0, b"corrupt")
                .unwrap();
            drop(ch);
        });

        let targets = vec![
            StageConnectTarget::tcp(0, "isl_0", "stage_0", StageRole::Head, a0, sec0),
            StageConnectTarget::tcp(1, "isl_1", "stage_1", StageRole::Tail, a1, sec1),
        ];
        let mut coord = ClusterCoordinator::connect(
            "host_0",
            manifest,
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            16,
            8,
            Duration::from_secs(5),
        )
        .unwrap();

        // 1. Direct dispatch_stage_output_step OpHeader mismatch -> tainted + Stage 1 channel dropped.
        let mut hid = Vec::new();
        accord_wire::encode_rows(WireDType::Q8_0, &[0.0f32; 32], 1, 32, &mut hid).unwrap();
        let req = StageOutputStepReq {
            hdr: OpHeader::new(1, 1, 1, 0, 0, WireDType::Q8_0, OP_FLAG_PREFILL_FINAL),
            rollback_tokens: 0,
            n_tokens: 1,
            row_width: 32,
            max_draft_tokens: 2,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            repeat_penalty: 1.0,
            seed: 0,
            top_logprobs: 0,
            recent_tokens: vec![],
            token_ids: vec![7],
            remote_taps: vec![],
            hidden_encoded: hid,
            aux: vec![],
        };
        assert!(coord.dispatch_stage_output_step(&req).is_err());
        assert!(coord.is_tainted());
        assert!(coord.stages[1].channel.is_none());

        // Recover via ResetSession(epoch 2).
        let next = coord.next_recovery_epoch().unwrap();
        coord.reset_session(next, false).unwrap();
        assert!(!coord.is_tainted());

        // 2. Multi-stage prefill_tail_output_for_owner: Stage 0 mutates, Stage 1 returns corrupt
        //    StageOutputStep reply -> MUST taint coordinator + drop Stage 1 channel!
        assert!(
            coord
                .prefill_tail_output_for_owner(
                    "u0",
                    &[1, 2, 3, 4],
                    WireDType::Q8_0,
                    &[],
                    &LeaderSampleParams::default(),
                    2,
                    &[],
                )
                .is_err()
        );
        assert!(coord.is_tainted());
        assert!(coord.stages[1].channel.is_none());

        t0.join().unwrap();
        t1.join().unwrap();
    }

    #[test]
    fn coordinator_two_stage_tail_output_forwards_remote_taps_across_prefill_chunks_and_decode() {
        use crate::ref_backend::ReferenceStageBackend;
        use crate::worker::{StageWorkerConfig, StageWorkerSession};
        use accord_wire::{
            AuthenticatedChannel, PeerCredentialPolicy, ReplayGuard, hex_encode_32, sha256,
        };
        use std::net::TcpListener;

        let secret0 = [0x31u8; 32];
        let secret1 = [0x32u8; 32];
        let slice0_sha = sha256(b"tail-taps-s0");
        let slice1_sha = sha256(b"tail-taps-s1");
        let body = ManifestBody {
            protocol_version: accord_wire::ACRD_VERSION,
            model_id: "test-tail-taps".into(),
            arch: "qwen4exp".into(),
            hidden_dim: 64,
            hc_n: 1,
            wire_quant: WireDType::Q8_0,
            source_shard_digests: vec![hex_encode_32(&[0x77u8; 32])],
            auxiliary_digests: std::collections::BTreeMap::new(),
            stages: vec![
                ManifestStageSpec {
                    stage_id: 0,
                    island_id: "sub_node".into(),
                    unit_id: "cpu0".into(),
                    role: StageRole::Head,
                    first_layer: 0,
                    end_layer: 8,
                    slice_sha256: hex_encode_32(&slice0_sha),
                    owned_tap_layers: vec![5],
                    disk_spill: false,
                },
                ManifestStageSpec {
                    stage_id: 1,
                    island_id: "main_gpu".into(),
                    unit_id: "gpu0".into(),
                    role: StageRole::Tail,
                    first_layer: 8,
                    end_layer: 48,
                    slice_sha256: hex_encode_32(&slice1_sha),
                    owned_tap_layers: Vec::new(),
                    disk_spill: false,
                },
            ],
        };
        let manifest = ClusterManifest::from_body(body).unwrap();
        let manifest_id = manifest.manifest_id;

        // Stage 0: Rust ReferenceStageBackend owning tap layer 5 in [0..8).
        let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a0 = l0.local_addr().unwrap();
        let t0 = std::thread::spawn(move || -> anyhow::Result<()> {
            let (sock, _) = l0.accept()?;
            let cfg = StageWorkerConfig {
                stage_id: 0,
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 8,
                slice_sha256: slice0_sha,
                manifest_id,
                initial_plan_epoch: 1,
                hidden_dim: 64,
                hc_n: 1,
                max_chunk: 16,
                max_window: 8,
                max_slots: 1,
                owned_tap_layers: vec![5],
            };
            let bounds = cfg.frame_bounds()?;
            let policy =
                PeerCredentialPolicy::host_to_stage("host_0", "sub_node.stage_0", StageRole::Head);
            let mut replay = ReplayGuard::new(32);
            let mut ch =
                AuthenticatedChannel::accept_responder(sock, &secret0, &policy, bounds, &mut replay)?;
            let mut sess = StageWorkerSession::new(cfg, ReferenceStageBackend::new(0, 0, 8, 64));
            sess.serve(&mut ch)
        });

        // Stage 1: C-ABI Tail worker capturing all remote_taps received on prefill & step!
        struct TapTailCtx {
            port_tx: Option<mpsc::Sender<u16>>,
            prefill_chunk_taps: Vec<(u32, u32, u32, usize)>,
            step_taps: Vec<(bool, u32, u32, u32, u16, usize)>,
            emitted: Vec<AcrdEmittedToken>,
            next_tokens: Vec<u32>,
        }
        unsafe extern "C" fn t1_listen(ctx: *mut c_void, port: u16) {
            let c = unsafe { &mut *(ctx as *mut TapTailCtx) };
            if let Some(tx) = c.port_tx.take() {
                let _ = tx.send(port);
            }
        }
        unsafe extern "C" fn t1_fwd(
            ctx: *mut c_void,
            req: *const AcrdForwardView,
            _out_hidden_f32: *mut f32,
            _out_hidden_cap: usize,
            out_rows: *mut u32,
            out_new_pos: *mut u32,
            _err_buf: *mut c_char,
            _err_cap: usize,
        ) -> c_int {
            let c = unsafe { &mut *(ctx as *mut TapTailCtx) };
            let r = unsafe { &*req };
            if r.n_remote_taps > 0 {
                let views = unsafe { std::slice::from_raw_parts(r.remote_taps, r.n_remote_taps) };
                for tv in views {
                    let elems = (tv.n_rows as usize) * (tv.tap_width as usize);
                    let slice = unsafe { std::slice::from_raw_parts(tv.data_f32, elems) };
                    let nonzero = slice.iter().filter(|&&v| v != 0.0).count();
                    c.prefill_chunk_taps
                        .push((tv.layer_id, tv.n_rows, tv.tap_width, nonzero));
                }
            }
            unsafe {
                *out_rows = 0;
                *out_new_pos = r.position + r.n_tokens;
            }
            0
        }
        unsafe extern "C" fn t1_step(
            ctx: *mut c_void,
            req: *const AcrdForwardView,
            _sampling: *const AcrdSamplingParams,
            _max_draft: u32,
            out_res: *mut AcrdOutputStepResult,
            _err_buf: *mut c_char,
            _err_cap: usize,
        ) -> c_int {
            let c = unsafe { &mut *(ctx as *mut TapTailCtx) };
            let r = unsafe { &*req };
            if r.n_remote_taps > 0 {
                let views = unsafe { std::slice::from_raw_parts(r.remote_taps, r.n_remote_taps) };
                for tv in views {
                    let elems = (tv.n_rows as usize) * (tv.tap_width as usize);
                    let slice = unsafe { std::slice::from_raw_parts(tv.data_f32, elems) };
                    let nonzero = slice.iter().filter(|&&v| v != 0.0).count();
                    c.step_taps.push((
                        r.is_prefill != 0,
                        tv.layer_id,
                        tv.n_rows,
                        tv.tap_width,
                        tv.owner_stage_id,
                        nonzero,
                    ));
                }
            }
            c.emitted.clear();
            c.emitted.push(AcrdEmittedToken {
                token_id: 700,
                item_flags: 0,
                piece_utf8: b"a".as_ptr(),
                piece_len: 1,
            });
            c.next_tokens = vec![700, 701, 702, 703];
            let o = unsafe { &mut *out_res };
            o.new_committed_pos = r.position + r.n_tokens;
            o.accepted_count = 0;
            o.upstream_rollback_tokens = 0;
            o.emitted = c.emitted.as_ptr();
            o.emitted_count = c.emitted.len();
            o.next_window_tokens = c.next_tokens.as_ptr();
            o.next_window_len = c.next_tokens.len();
            0
        }

        let (tx1, rx1) = mpsc::channel();
        let t1 = std::thread::spawn(move || {
            let listen = CString::new("127.0.0.1:0").unwrap();
            let wid = CString::new("main_gpu.stage_1").unwrap();
            let mut ctx = Box::new(TapTailCtx {
                port_tx: Some(tx1),
                prefill_chunk_taps: Vec::new(),
                step_taps: Vec::new(),
                emitted: Vec::new(),
                next_tokens: Vec::new(),
            });
            let ctx_ptr = (&mut *ctx as *mut TapTailCtx) as *mut c_void;
            let srv_cfg = AcrdServerConfig {
                abi_version: accord_wire_c::ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
                listen_addr: listen.as_ptr(),
                peer_id: wid.as_ptr(),
                allowed_initiator_id: std::ptr::null(),
                secret: secret1.as_ptr(),
                secret_len: secret1.len(),
                secret_file_path: std::ptr::null(),
                io_timeout_secs: 10,
                reserved0: 0,
                on_listening: Some(t1_listen),
                on_listening_ctx: ctx_ptr,
            };
            let stage_cfg = AcrdStageConfig {
                abi_version: accord_wire_c::ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdStageConfig>() as u32,
                stage_id: 1,
                role: StageRole::Tail as u8,
                wire_quant: WireDType::Q8_0 as u8,
                max_slots: 1,
                reserved0: 0,
                first_layer: 8,
                end_layer: 48,
                hidden_dim: 64,
                hc_n: 1,
                max_chunk: 16,
                max_window: 8,
                plan_epoch: 1,
                capabilities: CAP_TOKENIZER
                    | CAP_OUTPUT_HEAD
                    | CAP_NATIVE_DRAFT
                    | CAP_STAGE_OUTPUT_STEP
                    | CAP_NO_HIDDEN_OUT,
                manifest_id,
                slice_sha256: slice1_sha,
                owned_tap_layers: std::ptr::null(),
                n_owned_taps: 0,
            };
            let cb = AcrdStageCallbacks {
                abi_version: accord_wire_c::ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdStageCallbacks>() as u32,
                user_ctx: ctx_ptr,
                on_listening: None,
                on_forward: Some(t1_fwd),
                on_stage_output_step: Some(t1_step),
                on_finalize_turn: None,
                on_reset: None,
                on_save_state: None,
                on_restore_state: None,
                on_chat_prepare_json: None,
                on_collect_taps: None,
            };
            assert_eq!(
                unsafe { acrd_serve_stage_tcp(&srv_cfg, &stage_cfg, &cb, std::ptr::null()) },
                0
            );
            (ctx.prefill_chunk_taps, ctx.step_taps)
        });

        let p1 = rx1.recv_timeout(Duration::from_secs(5)).unwrap();
        let targets = vec![
            StageConnectTarget::tcp(
                0,
                "sub_node",
                "sub_node.stage_0",
                StageRole::Head,
                a0,
                secret0.to_vec(),
            ),
            StageConnectTarget::tcp(
                1,
                "main_gpu",
                "main_gpu.stage_1",
                StageRole::Tail,
                SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), p1),
                secret1.to_vec(),
            ),
        ];
        let mut coord = ClusterCoordinator::connect(
            "host_0",
            manifest,
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            16,
            8,
            Duration::from_secs(10),
        )
        .unwrap();

        let tap_descs = vec![TapDescriptor {
            layer_id: 5,
            tap_order: 0,
            dtype: WireDType::Q8_0,
            owner_stage_id: 0,
            tap_width: 64,
            n_rows: 1,
        }];
        let prompt: Vec<u32> = (1..=20).collect();
        let params = LeaderSampleParams::default();
        let pf = coord
            .prefill_tail_output(&prompt, WireDType::Q8_0, &tap_descs, &params, 3, &[])
            .unwrap();
        let _step = coord
            .step_tail_output(&pf.next_window_tokens, WireDType::Q8_0, &tap_descs, &params, 3, &[])
            .unwrap();

        coord.shutdown_all();
        t0.join().unwrap().unwrap();
        let (pf_chunk_taps, step_taps) = t1.join().unwrap();

        // Intermediate prefill chunk 0 (16 tokens) delivered layer 5 tap via PrefillChunkReq.aux!
        assert_eq!(pf_chunk_taps.len(), 1);
        assert_eq!((pf_chunk_taps[0].0, pf_chunk_taps[0].1, pf_chunk_taps[0].2), (5, 16, 64));
        assert!(pf_chunk_taps[0].3 > 0, "expected non-zero decoded tap activations");

        // Prefill final chunk 1 (4 tokens) + Decode step (4 tokens) delivered layer 5 via StageOutputStepReq.remote_taps!
        assert_eq!(step_taps.len(), 2);
        assert_eq!(
            (step_taps[0].0, step_taps[0].1, step_taps[0].2, step_taps[0].3, step_taps[0].4),
            (true, 5, 4, 64, 0)
        );
        assert!(step_taps[0].5 > 0);
        assert_eq!(
            (step_taps[1].0, step_taps[1].1, step_taps[1].2, step_taps[1].3, step_taps[1].4),
            (false, 5, 4, 64, 0)
        );
        assert!(step_taps[1].5 > 0);
    }

    #[derive(Clone, Debug, Default)]
    struct MockTailAudit {
        prefill_positions: Vec<(u32, u32, u8, Vec<(u32, u32)>)>,
        step_positions: Vec<(u32, u32, u8, Vec<(u32, u32)>)>,
        op_seqs: Vec<u64>,
        save_calls: Vec<(u32, bool)>,
        restore_calls: Vec<(u32, bool)>,
        reset_calls: usize,
        last_final_hidden: Vec<u8>,
        step_recent_lens: Vec<usize>,
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_stateful_tail_mock(
        manifest_id: [u8; 32],
        stage_id: u16,
        responder_id: &'static str,
        first_layer: u32,
        end_layer: u32,
        slice_sha: [u8; 32],
        max_chunk: u32,
        secret: Vec<u8>,
        fault_on_prefill_chunk: Option<usize>,
    ) -> (
        SocketAddr,
        std::sync::Arc<std::sync::Mutex<MockTailAudit>>,
        std::thread::JoinHandle<anyhow::Result<()>>,
    ) {
        use crate::ref_backend::ReferenceStageBackend;
        use crate::worker::{SnapshotSaveOutcome, StageBackend};
        use accord_wire::{
            AuthenticatedChannel, ErrorRspPayload, FinalizeTurnReq, FinalizeTurnRsp, FrameBounds,
            LeaderDraftTokenOut, OP_FLAG_TAIL_REDUCE, PeerCredentialPolicy, ReadyAck, ReplayGuard,
            ResetSessionReq, ResetSessionRsp, RestoreStateReq, RestoreStateRsp, SaveStateReq,
            SaveStateRsp, ShutdownReq, ShutdownRsp, WireErrorCode, decode_rows, encode_rows,
        };
        use std::net::TcpListener;
        use std::sync::{Arc, Mutex};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let audit = Arc::new(Mutex::new(MockTailAudit::default()));
        let audit_srv = Arc::clone(&audit);
        let handle = std::thread::spawn(move || -> anyhow::Result<()> {
            let (sock, _) = listener.accept()?;
            let bounds = FrameBounds::new(32, 1, max_chunk, 8, 4)?;
            let policy = PeerCredentialPolicy::host_to_stage("host_0", responder_id, StageRole::Tail);
            let mut replay = ReplayGuard::new(64);
            let mut ch = AuthenticatedChannel::accept_responder(
                sock, &secret, &policy, bounds, &mut replay,
            )?;
            let mut backend = ReferenceStageBackend::new(stage_id as u8, first_layer, end_layer, 32);
            let mut prefill_seen = 0usize;
            let mut cur_pos = 0u32;
            loop {
                let Some((fh, pay)) = ch.recv_frame()? else {
                    break;
                };
                match fh.op {
                    WireOp::HelloReady => {
                        let ready = ReadyAck {
                            stage_id,
                            role: StageRole::Tail,
                            max_slots: 1,
                            first_layer,
                            end_layer,
                            slice_sha256: slice_sha,
                            manifest_id,
                            plan_epoch: 1,
                            capabilities: CAP_STAGE_OUTPUT_STEP
                                | CAP_OUTPUT_HEAD
                                | CAP_NATIVE_DRAFT
                                | CAP_NO_HIDDEN_OUT,
                            hidden_dim: 32,
                            hc_n: 1,
                            max_chunk,
                            max_window: 8,
                            owned_tap_layers: Vec::new(),
                        };
                        ch.send_frame(WireOp::HelloReady, 0, &ready.encode()?)?;
                    }
                    WireOp::ResetSession => {
                        let req = ResetSessionReq::decode(pay)?;
                        backend.reset_session(req.should_clear_snapshots())?;
                        cur_pos = 0;
                        audit_srv.lock().unwrap().reset_calls += 1;
                        let rsp = ResetSessionRsp {
                            hdr: req.hdr,
                            cleared_snapshots: req.clear_snapshots,
                            quarantine_lifted: true,
                        };
                        ch.send_frame(WireOp::ResetSession, 0, &rsp.encode()?)?;
                    }
                    WireOp::SaveState => {
                        let req = SaveStateReq::decode(pay)?;
                        let is_park = req.hdr.is_park();
                        let outcome = if req.ram_budget_bytes == 0 {
                            let used = backend.discard_snapshot(req.snapshot_id)?;
                            SnapshotSaveOutcome::BudgetMiss { used_ram_bytes: used }
                        } else if is_park {
                            backend.park_snapshot(
                                req.snapshot_id,
                                req.hdr.position,
                                req.prefix_hash,
                                req.ram_budget_bytes,
                            )?
                        } else {
                            backend.save_snapshot(
                                req.snapshot_id,
                                req.hdr.position,
                                req.prefix_hash,
                                req.ram_budget_bytes,
                            )?
                        };
                        let (saved, used_ram_bytes) = match outcome {
                            SnapshotSaveOutcome::Saved { used_ram_bytes } => (true, used_ram_bytes),
                            SnapshotSaveOutcome::BudgetMiss { used_ram_bytes } => {
                                (false, used_ram_bytes)
                            }
                        };
                        if saved {
                            audit_srv
                                .lock()
                                .unwrap()
                                .save_calls
                                .push((req.hdr.position, is_park));
                        }
                        let rsp = SaveStateRsp {
                            hdr: req.hdr,
                            snapshot_id: req.snapshot_id,
                            prefix_hash: req.prefix_hash,
                            saved,
                            used_ram_bytes,
                        };
                        ch.send_frame(WireOp::SaveState, 0, &rsp.encode()?)?;
                    }
                    WireOp::RestoreState => {
                        let req = RestoreStateReq::decode(pay)?;
                        let is_park = req.hdr.is_park();
                        let res = if is_park {
                            backend.unpark_snapshot(req.snapshot_id, req.expected_prefix_hash)?
                        } else {
                            backend.restore_snapshot(req.snapshot_id, req.expected_prefix_hash)?
                        };
                        if let Some((pos, hash)) = res {
                            cur_pos = pos;
                            audit_srv.lock().unwrap().restore_calls.push((pos, is_park));
                            let mut hdr = req.hdr;
                            hdr.position = pos;
                            let rsp = RestoreStateRsp {
                                hdr,
                                snapshot_id: req.snapshot_id,
                                prefix_hash: hash,
                                restored: true,
                            };
                            ch.send_frame(WireOp::RestoreState, 0, &rsp.encode()?)?;
                        } else {
                            let err = ErrorRspPayload {
                                code: WireErrorCode::SnapshotMissing,
                                plan_epoch: req.hdr.plan_epoch,
                                req_id: req.hdr.req_id,
                                op_seq: req.hdr.op_seq,
                                slot_id: req.hdr.slot_id,
                                message: "missing snapshot".into(),
                            };
                            ch.send_frame(WireOp::ErrorRsp, 0, &err.encode()?)?;
                        }
                    }
                    WireOp::PrefillChunk => {
                        let req = PrefillChunkReq::decode(pay, fh.flags, 32)?;
                        if fault_on_prefill_chunk == Some(prefill_seen) {
                            drop(ch);
                            return Ok(());
                        }
                        ensure!(
                            req.hdr.position == cur_pos,
                            "mock tail PrefillChunk pos {} != expected {cur_pos}",
                            req.hdr.position
                        );
                        prefill_seen += 1;
                        let mut x_in = vec![0.0f32; (req.n_tokens as usize) * 32];
                        decode_rows(
                            req.hdr.dtype,
                            &req.hidden_encoded,
                            req.n_tokens as usize,
                            32,
                            &mut x_in,
                        )?;
                        let _ = backend.prefill_chunk(
                            req.hdr.position,
                            req.n_tokens,
                            32,
                            &req.token_ids,
                            &x_in,
                            None,
                            &[],
                            false,
                        )?;
                        let aux_taps: Vec<(u32, u32)> = req
                            .aux
                            .iter()
                            .filter(|a| a.is_remote_tap())
                            .map(|a| (a.target_layer, a.dim0))
                            .collect();
                        cur_pos = req.hdr.position + req.n_tokens;
                        {
                            let mut a = audit_srv.lock().unwrap();
                            a.op_seqs.push(req.hdr.op_seq);
                            a.prefill_positions.push((
                                req.hdr.position,
                                req.n_tokens,
                                req.hdr.op_flags,
                                aux_taps,
                            ));
                        }
                        let no_hid = req.hdr.no_hidden_out();
                        let (out_dtype, out_rows, out_flags, hidden_encoded) = if no_hid {
                            (WireDType::None, 0u32, OP_FLAG_NO_HIDDEN_OUT, Vec::new())
                        } else {
                            let mut enc = Vec::new();
                            encode_rows(req.hdr.dtype, &[0.0f32; 32], 1, 32, &mut enc)?;
                            (req.hdr.dtype, 1u32, OP_FLAG_TAIL_REDUCE, enc)
                        };
                        let rsp = ActivationRsp {
                            hdr: OpHeader::new(
                                1,
                                req.hdr.req_id,
                                req.hdr.op_seq,
                                cur_pos,
                                req.hdr.slot_id,
                                out_dtype,
                                out_flags,
                            ),
                            out_rows,
                            row_width: 32,
                            hidden_encoded,
                            taps: Vec::new(),
                            aux: Vec::new(),
                        };
                        ch.send_frame(WireOp::PrefillChunk, rsp.wire_flags(), &rsp.encode(32)?)?;
                    }
                    WireOp::StageOutputStep => {
                        let req = StageOutputStepReq::decode(pay, fh.flags, 32)?;
                        let mut x_in = vec![0.0f32; (req.n_tokens as usize) * 32];
                        decode_rows(
                            req.hdr.dtype,
                            &req.hidden_encoded,
                            req.n_tokens as usize,
                            32,
                            &mut x_in,
                        )?;
                        let is_prefill = req.hdr.prefill_final();
                        if is_prefill {
                            ensure!(
                                req.hdr.position == cur_pos,
                                "mock tail StageOutputStep prefill pos {} != expected {cur_pos}",
                                req.hdr.position
                            );
                            let _ = backend.prefill_chunk(
                                req.hdr.position,
                                req.n_tokens,
                                32,
                                &req.token_ids,
                                &x_in,
                                None,
                                &[],
                                false,
                            )?;
                            cur_pos = req.hdr.position + req.n_tokens;
                        } else {
                            ensure!(
                                req.hdr.position == cur_pos,
                                "mock tail StageOutputStep decode pos {} != expected {cur_pos}",
                                req.hdr.position
                            );
                            let _ = backend.forward_window(
                                req.hdr.position,
                                req.rollback_tokens,
                                req.n_tokens,
                                32,
                                &req.token_ids,
                                &x_in,
                                None,
                                &[],
                            )?;
                            cur_pos = req.hdr.position + 2;
                        }
                        let step_taps: Vec<(u32, u32)> = req
                            .remote_taps
                            .iter()
                            .map(|t| (t.desc.layer_id, t.desc.n_rows))
                            .collect();
                        {
                            let mut a = audit_srv.lock().unwrap();
                            a.op_seqs.push(req.hdr.op_seq);
                            a.step_positions.push((
                                req.hdr.position,
                                req.n_tokens,
                                req.hdr.op_flags,
                                step_taps,
                            ));
                            a.last_final_hidden = req.hidden_encoded.clone();
                            a.step_recent_lens.push(req.recent_tokens.len());
                        }
                        let (accepted_count, upstream_rollback_tokens, emitted, next_window_tokens) =
                            if is_prefill {
                                (
                                    0u32,
                                    0u32,
                                    vec![LeaderDraftTokenOut {
                                        token_id: 500,
                                        is_eos: false,
                                        is_stop: false,
                                        piece_bytes: b"Hi".to_vec(),
                                        logprobs: Vec::new(),
                                    }],
                                    vec![500, 501, 502],
                                )
                            } else {
                                (
                                    1u32,
                                    req.n_tokens.saturating_sub(2),
                                    vec![
                                        LeaderDraftTokenOut {
                                            token_id: 501,
                                            is_eos: false,
                                            is_stop: false,
                                            piece_bytes: b"!".to_vec(),
                                            logprobs: Vec::new(),
                                        },
                                        LeaderDraftTokenOut {
                                            token_id: 600,
                                            is_eos: false,
                                            is_stop: false,
                                            piece_bytes: b".".to_vec(),
                                            logprobs: Vec::new(),
                                        },
                                    ],
                                    vec![600, 601, 602],
                                )
                            };
                        let rsp = StageOutputStepRsp {
                            hdr: OpHeader::control(
                                1,
                                req.hdr.req_id,
                                req.hdr.op_seq,
                                cur_pos,
                                req.hdr.slot_id,
                            ),
                            accepted_count,
                            emitted,
                            next_window_tokens,
                            upstream_rollback_tokens,
                            aux_out: Vec::new(),
                        };
                        ch.send_frame(WireOp::StageOutputStep, rsp.wire_flags(), &rsp.encode()?)?;
                    }
                    WireOp::FinalizeTurn => {
                        let req = FinalizeTurnReq::decode_with_flags(pay, fh.flags)?;
                        let flushed = req.flush_pending_token != NO_PENDING_TOKEN;
                        let (new_pos, out_dtype, out_hid) = if flushed {
                            let mut row = vec![0.0f32; 32];
                            decode_rows(req.hdr.dtype, &req.pending_hidden_encoded, 1, 32, &mut row)?;
                            let (p, out) = backend.finalize_turn(
                                req.hdr.position,
                                Some((req.flush_pending_token, &row)),
                                32,
                            )?;
                            let mut enc = Vec::new();
                            encode_rows(req.hdr.dtype, &out.unwrap(), 1, 32, &mut enc)?;
                            (p, req.hdr.dtype, enc)
                        } else {
                            let (p, _) = backend.finalize_turn(req.hdr.position, None, 32)?;
                            (p, WireDType::None, Vec::new())
                        };
                        cur_pos = new_pos;
                        let rsp = FinalizeTurnRsp {
                            hdr: OpHeader::new(
                                1,
                                req.hdr.req_id,
                                req.hdr.op_seq,
                                new_pos,
                                req.hdr.slot_id,
                                out_dtype,
                                if flushed { accord_wire::OP_FLAG_FLUSHED } else { 0 },
                            ),
                            flushed,
                            row_width: 32,
                            flushed_hidden_encoded: out_hid,
                        };
                        ch.send_frame(WireOp::FinalizeTurn, rsp.wire_flags(), &rsp.encode()?)?;
                    }
                    WireOp::Shutdown => {
                        let req = ShutdownReq::decode(pay)?;
                        let rsp = ShutdownRsp { hdr: req.hdr };
                        ch.send_frame(WireOp::Shutdown, 0, &rsp.encode()?)?;
                        break;
                    }
                    other => anyhow::bail!("unexpected op {other:?} in stateful tail mock"),
                }
            }
            Ok(())
        });
        (addr, audit, handle)
    }

    #[test]
    fn tail_output_two_and_three_stage_pipelined_prefill_with_taps_and_parity() {
        use crate::ref_backend::ReferenceStageBackend;
        use crate::worker::{StageWorkerConfig, StageWorkerSession};
        use accord_wire::{
            ACRD_VERSION, AuthenticatedChannel, PeerCredentialPolicy, ReplayGuard, sha256,
        };
        use std::collections::BTreeMap;
        use std::net::TcpListener;

        let spawn_upstream = |mid: [u8; 32],
                              stage_id: u16,
                              responder_id: &'static str,
                              role: StageRole,
                              first: u32,
                              end: u32,
                              sha: [u8; 32],
                              taps: Vec<u32>,
                              secret: Vec<u8>| {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let a = l.local_addr().unwrap();
            let h = std::thread::spawn(move || -> anyhow::Result<()> {
                let (sock, _) = l.accept()?;
                let cfg = StageWorkerConfig {
                    stage_id,
                    role,
                    first_layer: first,
                    end_layer: end,
                    slice_sha256: sha,
                    manifest_id: mid,
                    initial_plan_epoch: 1,
                    hidden_dim: 32,
                    hc_n: 1,
                    max_chunk: 8,
                    max_window: 8,
                    max_slots: 1,
                    owned_tap_layers: taps,
                };
                let bounds = cfg.frame_bounds()?;
                let policy = PeerCredentialPolicy::host_to_stage("host_0", responder_id, role);
                let mut replay = ReplayGuard::new(64);
                let mut ch = AuthenticatedChannel::accept_responder(
                    sock, &secret, &policy, bounds, &mut replay,
                )?;
                let mut sess = StageWorkerSession::new(
                    cfg,
                    ReferenceStageBackend::new(stage_id as u8, first, end, 32),
                );
                sess.serve(&mut ch)
            });
            (a, h)
        };

        // 1. 2-stage pipelined prefill vs sequential parity (20 tokens -> 3 chunks [8, 8, 4]).
        let run_2stage = |pipelined: bool| {
            let sha0 = sha256(b"to-pipe2-s0");
            let sha1 = sha256(b"to-pipe2-s1");
            let sec0 = b"to-pipe2-sec-0-head-32-bytes----".to_vec();
            let sec1 = b"to-pipe2-sec-1-tail-32-bytes----".to_vec();
            let manifest = ClusterManifest::from_body(ManifestBody {
                protocol_version: ACRD_VERSION,
                model_id: "tail-pipe-2".into(),
                arch: "qwen4exp".into(),
                source_shard_digests: vec![hex_encode_32(&sha0)],
                auxiliary_digests: BTreeMap::new(),
                hidden_dim: 32,
                hc_n: 1,
                wire_quant: WireDType::Q8_0,
                stages: vec![
                    ManifestStageSpec {
                        stage_id: 0,
                        island_id: "n0".into(),
                        unit_id: "cpu0".into(),
                        role: StageRole::Head,
                        first_layer: 0,
                        end_layer: 2,
                        slice_sha256: hex_encode_32(&sha0),
                        owned_tap_layers: vec![1],
                        disk_spill: false,
                    },
                    ManifestStageSpec {
                        stage_id: 1,
                        island_id: "n1".into(),
                        unit_id: "gpu0".into(),
                        role: StageRole::Tail,
                        first_layer: 2,
                        end_layer: 4,
                        slice_sha256: hex_encode_32(&sha1),
                        owned_tap_layers: vec![],
                        disk_spill: false,
                    },
                ],
            })
            .unwrap();
            let mid = manifest.manifest_id;
            let (a0, h0) = spawn_upstream(
                mid, 0, "n0.s0", StageRole::Head, 0, 2, sha0, vec![1], sec0.clone(),
            );
            let (a1, audit, h1) =
                spawn_stateful_tail_mock(mid, 1, "n1.s1", 2, 4, sha1, 8, sec1.clone(), None);
            let targets = vec![
                StageConnectTarget::tcp(0, "n0", "n0.s0", StageRole::Head, a0, sec0),
                StageConnectTarget::tcp(1, "n1", "n1.s1", StageRole::Tail, a1, sec1),
            ];
            let mut coord = ClusterCoordinator::connect(
                "host_0",
                manifest,
                1,
                &targets,
                PipelineRoutingMode::HostRelay,
                8,
                8,
                Duration::from_secs(5),
            )
            .unwrap();
            let taps = vec![TapDescriptor {
                layer_id: 1,
                tap_order: 0,
                dtype: WireDType::Q8_0,
                owner_stage_id: 0,
                tap_width: 32,
                n_rows: 1,
            }];
            let prompt: Vec<u32> = (100..120).collect();
            let params = LeaderSampleParams::default();
            if pipelined {
                let pf = coord
                    .prefill_tail_output_for_owner("u0", &prompt, WireDType::Q8_0, &taps, &params, 2, &[])
                    .unwrap();
                assert_eq!(pf.hdr.position, 20);
                assert_eq!(coord.forwarded_pos(), 20);
            } else {
                let chunks: Vec<&[u32]> = prompt.chunks(8).collect();
                let mut op_seq = 0u64;
                let mut alloc = OpSeqAllocator::new(1, 1, &mut op_seq, 0, vec![8, 8]);
                let (res, mutated) = run_sequential_tail_output_prefill(
                    &mut coord.stages,
                    &mut alloc,
                    &coord.cancel_token,
                    &prompt,
                    &chunks,
                    0,
                    32,
                    32,
                    8,
                    WireDType::Q8_0,
                    &taps,
                    &[],
                    false,
                    Some(TailOutputFinalStep {
                        params: &params,
                        max_draft_tokens: 2,
                    }),
                );
                assert!(mutated);
                assert_eq!(res.unwrap().final_pos, 20);
            }
            coord.shutdown_all();
            h0.join().unwrap().unwrap();
            h1.join().unwrap().unwrap();
            audit.lock().unwrap().clone()
        };

        let pipe2 = run_2stage(true);
        let seq2 = run_2stage(false);
        assert_eq!(pipe2.prefill_positions.len(), 2);
        assert_eq!(pipe2.prefill_positions[0], (0, 8, OP_FLAG_NO_HIDDEN_OUT, vec![(1, 8)]));
        assert_eq!(pipe2.prefill_positions[1], (8, 8, OP_FLAG_NO_HIDDEN_OUT, vec![(1, 8)]));
        assert_eq!(pipe2.step_positions, vec![(16, 4, OP_FLAG_PREFILL_FINAL, vec![(1, 4)])]);
        assert!(pipe2.op_seqs.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(pipe2.last_final_hidden, seq2.last_final_hidden);

        // 2. 3-stage pipelined prefill (26 tokens -> 4 chunks [8, 8, 8, 2]) with taps from Stage 0 & Stage 1!
        let sha0 = sha256(b"to-pipe3-s0");
        let sha1 = sha256(b"to-pipe3-s1");
        let sha2 = sha256(b"to-pipe3-s2");
        let sec0 = b"to-pipe3-sec-0-head-32-bytes----".to_vec();
        let sec1 = b"to-pipe3-sec-1-mid--32-bytes----".to_vec();
        let sec2 = b"to-pipe3-sec-2-tail-32-bytes----".to_vec();
        let manifest = ClusterManifest::from_body(ManifestBody {
            protocol_version: ACRD_VERSION,
            model_id: "tail-pipe-3".into(),
            arch: "qwen4exp".into(),
            source_shard_digests: vec![hex_encode_32(&sha0)],
            auxiliary_digests: BTreeMap::new(),
            hidden_dim: 32,
            hc_n: 1,
            wire_quant: WireDType::Q8_0,
            stages: vec![
                ManifestStageSpec {
                    stage_id: 0,
                    island_id: "n0".into(),
                    unit_id: "cpu0".into(),
                    role: StageRole::Head,
                    first_layer: 0,
                    end_layer: 2,
                    slice_sha256: hex_encode_32(&sha0),
                    owned_tap_layers: vec![1],
                    disk_spill: false,
                },
                ManifestStageSpec {
                    stage_id: 1,
                    island_id: "n1".into(),
                    unit_id: "cpu0".into(),
                    role: StageRole::Stage,
                    first_layer: 2,
                    end_layer: 4,
                    slice_sha256: hex_encode_32(&sha1),
                    owned_tap_layers: vec![3],
                    disk_spill: false,
                },
                ManifestStageSpec {
                    stage_id: 2,
                    island_id: "n2".into(),
                    unit_id: "gpu0".into(),
                    role: StageRole::Tail,
                    first_layer: 4,
                    end_layer: 6,
                    slice_sha256: hex_encode_32(&sha2),
                    owned_tap_layers: vec![],
                    disk_spill: false,
                },
            ],
        })
        .unwrap();
        let mid = manifest.manifest_id;
        let (a0, h0) = spawn_upstream(
            mid, 0, "n0.s0", StageRole::Head, 0, 2, sha0, vec![1], sec0.clone(),
        );
        let (a1, h1) = spawn_upstream(
            mid, 1, "n1.s1", StageRole::Stage, 2, 4, sha1, vec![3], sec1.clone(),
        );
        let (a2, audit3, h2) =
            spawn_stateful_tail_mock(mid, 2, "n2.s2", 4, 6, sha2, 8, sec2.clone(), None);
        let targets = vec![
            StageConnectTarget::tcp(0, "n0", "n0.s0", StageRole::Head, a0, sec0),
            StageConnectTarget::tcp(1, "n1", "n1.s1", StageRole::Stage, a1, sec1),
            StageConnectTarget::tcp(2, "n2", "n2.s2", StageRole::Tail, a2, sec2),
        ];
        let mut coord = ClusterCoordinator::connect(
            "host_0",
            manifest,
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            8,
            8,
            Duration::from_secs(5),
        )
        .unwrap();
        let taps = vec![
            TapDescriptor {
                layer_id: 1,
                tap_order: 0,
                dtype: WireDType::Q8_0,
                owner_stage_id: 0,
                tap_width: 32,
                n_rows: 1,
            },
            TapDescriptor {
                layer_id: 3,
                tap_order: 1,
                dtype: WireDType::Q8_0,
                owner_stage_id: 1,
                tap_width: 32,
                n_rows: 1,
            },
        ];
        let prompt: Vec<u32> = (1..=26).collect();
        let pf = coord
            .prefill_tail_output_for_owner(
                "u3",
                &prompt,
                WireDType::Q8_0,
                &taps,
                &LeaderSampleParams::default(),
                2,
                &[],
            )
            .unwrap();
        assert_eq!(pf.hdr.position, 26);
        assert_eq!(coord.forwarded_pos(), 26);
        coord.shutdown_all();
        h0.join().unwrap().unwrap();
        h1.join().unwrap().unwrap();
        h2.join().unwrap().unwrap();

        let a3 = audit3.lock().unwrap();
        assert_eq!(a3.prefill_positions.len(), 3);
        assert_eq!(
            a3.prefill_positions[0],
            (0, 8, OP_FLAG_NO_HIDDEN_OUT, vec![(1, 8), (3, 8)])
        );
        assert_eq!(
            a3.prefill_positions[1],
            (8, 8, OP_FLAG_NO_HIDDEN_OUT, vec![(1, 8), (3, 8)])
        );
        assert_eq!(
            a3.prefill_positions[2],
            (16, 8, OP_FLAG_NO_HIDDEN_OUT, vec![(1, 8), (3, 8)])
        );
        assert_eq!(
            a3.step_positions,
            vec![(24, 2, OP_FLAG_PREFILL_FINAL, vec![(1, 2), (3, 2)])]
        );
        assert!(a3.op_seqs.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn tail_output_mid_pipeline_error_aborts_cleanly_and_taints_coordinator() {
        use crate::ref_backend::ReferenceStageBackend;
        use crate::worker::{StageWorkerConfig, StageWorkerSession};
        use accord_wire::{
            ACRD_VERSION, AuthenticatedChannel, ErrorRspPayload, FrameBounds, PeerCredentialPolicy,
            ReadyAck, ReplayGuard, WireErrorCode, sha256,
        };
        use std::collections::BTreeMap;
        use std::net::TcpListener;

        for fault_mid_stage in [true, false] {
            let sha0 = sha256(b"to-fault-s0");
            let sha1 = sha256(b"to-fault-s1");
            let sha2 = sha256(b"to-fault-s2");
            let sec0 = b"to-fault-sec-0-head-32-bytes----".to_vec();
            let sec1 = b"to-fault-sec-1-mid--32-bytes----".to_vec();
            let sec2 = b"to-fault-sec-2-tail-32-bytes----".to_vec();
            let manifest = ClusterManifest::from_body(ManifestBody {
                protocol_version: ACRD_VERSION,
                model_id: "tail-pipe-fault".into(),
                arch: "qwen4exp".into(),
                source_shard_digests: vec![hex_encode_32(&sha0)],
                auxiliary_digests: BTreeMap::new(),
                hidden_dim: 32,
                hc_n: 1,
                wire_quant: WireDType::Q8_0,
                stages: vec![
                    ManifestStageSpec {
                        stage_id: 0,
                        island_id: "n0".into(),
                        unit_id: "cpu0".into(),
                        role: StageRole::Head,
                        first_layer: 0,
                        end_layer: 2,
                        slice_sha256: hex_encode_32(&sha0),
                        owned_tap_layers: vec![],
                        disk_spill: false,
                    },
                    ManifestStageSpec {
                        stage_id: 1,
                        island_id: "n1".into(),
                        unit_id: "cpu0".into(),
                        role: StageRole::Stage,
                        first_layer: 2,
                        end_layer: 4,
                        slice_sha256: hex_encode_32(&sha1),
                        owned_tap_layers: vec![],
                        disk_spill: false,
                    },
                    ManifestStageSpec {
                        stage_id: 2,
                        island_id: "n2".into(),
                        unit_id: "gpu0".into(),
                        role: StageRole::Tail,
                        first_layer: 4,
                        end_layer: 6,
                        slice_sha256: hex_encode_32(&sha2),
                        owned_tap_layers: vec![],
                        disk_spill: false,
                    },
                ],
            })
            .unwrap();
            let mid = manifest.manifest_id;

            let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
            let a0 = l0.local_addr().unwrap();
            let s0_sec = sec0.clone();
            let h0 = std::thread::spawn(move || {
                let (sock, _) = l0.accept().unwrap();
                let cfg = StageWorkerConfig {
                    stage_id: 0,
                    role: StageRole::Head,
                    first_layer: 0,
                    end_layer: 2,
                    slice_sha256: sha0,
                    manifest_id: mid,
                    initial_plan_epoch: 1,
                    hidden_dim: 32,
                    hc_n: 1,
                    max_chunk: 8,
                    max_window: 8,
                    max_slots: 1,
                    owned_tap_layers: vec![],
                };
                let bounds = cfg.frame_bounds().unwrap();
                let policy = PeerCredentialPolicy::host_to_stage("host_0", "n0.s0", StageRole::Head);
                let mut replay = ReplayGuard::new(64);
                let mut ch = AuthenticatedChannel::accept_responder(
                    sock, &s0_sec, &policy, bounds, &mut replay,
                )
                .unwrap();
                let mut sess = StageWorkerSession::new(cfg, ReferenceStageBackend::new(0, 0, 2, 32));
                let _ = sess.serve(&mut ch);
            });

            let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
            let a1 = l1.local_addr().unwrap();
            let s1_sec = sec1.clone();
            let h1 = std::thread::spawn(move || {
                let (sock, _) = l1.accept().unwrap();
                let bounds = FrameBounds::new(32, 1, 8, 8, 0).unwrap();
                let policy = PeerCredentialPolicy::host_to_stage("host_0", "n1.s1", StageRole::Stage);
                let mut replay = ReplayGuard::new(64);
                let mut ch = AuthenticatedChannel::accept_responder(
                    sock, &s1_sec, &policy, bounds, &mut replay,
                )
                .unwrap();
                let mut seen = 0usize;
                while let Ok(Some((fh, pay))) = ch.recv_frame() {
                    match fh.op {
                        WireOp::HelloReady => {
                            let ready = ReadyAck {
                                stage_id: 1,
                                role: StageRole::Stage,
                                max_slots: 1,
                                first_layer: 2,
                                end_layer: 4,
                                slice_sha256: sha1,
                                manifest_id: mid,
                                plan_epoch: 1,
                                capabilities: 0,
                                hidden_dim: 32,
                                hc_n: 1,
                                max_chunk: 8,
                                max_window: 8,
                                owned_tap_layers: vec![],
                            };
                            ch.send_frame(WireOp::HelloReady, 0, &ready.encode().unwrap())
                                .unwrap();
                        }
                        WireOp::PrefillChunk => {
                            let req = PrefillChunkReq::decode(pay, fh.flags, 32).unwrap();
                            if fault_mid_stage && seen == 1 {
                                let err = ErrorRspPayload {
                                    code: WireErrorCode::InternalError,
                                    plan_epoch: req.hdr.plan_epoch,
                                    req_id: req.hdr.req_id,
                                    op_seq: req.hdr.op_seq,
                                    slot_id: req.hdr.slot_id,
                                    message: "injected mid-stage failure".into(),
                                };
                                let _ = ch.send_frame(WireOp::ErrorRsp, 0, &err.encode().unwrap());
                                break;
                            }
                            seen += 1;
                            let mut hdr = req.hdr;
                            hdr.position = req.hdr.position + req.n_tokens;
                            let rsp = ActivationRsp {
                                hdr,
                                out_rows: req.n_tokens,
                                row_width: 32,
                                hidden_encoded: req.hidden_encoded,
                                taps: vec![],
                                aux: vec![],
                            };
                            let _ = ch.send_frame(
                                WireOp::PrefillChunk,
                                rsp.wire_flags(),
                                &rsp.encode(32).unwrap(),
                            );
                        }
                        _ => break,
                    }
                }
            });

            let (a2, _audit2, h2) = spawn_stateful_tail_mock(
                mid,
                2,
                "n2.s2",
                4,
                6,
                sha2,
                8,
                sec2.clone(),
                if fault_mid_stage { None } else { Some(1) },
            );

            let targets = vec![
                StageConnectTarget::tcp(0, "n0", "n0.s0", StageRole::Head, a0, sec0),
                StageConnectTarget::tcp(1, "n1", "n1.s1", StageRole::Stage, a1, sec1),
                StageConnectTarget::tcp(2, "n2", "n2.s2", StageRole::Tail, a2, sec2),
            ];
            let mut coord = ClusterCoordinator::connect(
                "host_0",
                manifest,
                1,
                &targets,
                PipelineRoutingMode::HostRelay,
                8,
                8,
                Duration::from_secs(5),
            )
            .unwrap();
            let prompt: Vec<u32> = (1..=32).collect(); // 4 chunks of 8
            let err = coord
                .prefill_tail_output_for_owner(
                    "u_fault",
                    &prompt,
                    WireDType::Q8_0,
                    &[],
                    &LeaderSampleParams::default(),
                    2,
                    &[],
                )
                .unwrap_err();
            let _ = err;
            assert!(coord.is_tainted(), "mid-pipeline error must taint coordinator");
            if fault_mid_stage {
                assert!(coord.stages[1].channel.is_none());
            } else {
                assert!(coord.stages[2].channel.is_none());
            }
            coord.shutdown_all();
            h0.join().unwrap();
            h1.join().unwrap();
            let _ = h2.join().unwrap();
        }
    }

    #[test]
    fn tail_output_multiturn_prefix_reuse_live_user_end_park_and_mismatch() {
        use crate::ref_backend::ReferenceStageBackend;
        use crate::worker::{StageWorkerConfig, StageWorkerSession};
        use accord_wire::{
            ACRD_VERSION, AuthenticatedChannel, PeerCredentialPolicy, ReplayGuard, sha256,
        };
        use std::collections::BTreeMap;
        use std::net::TcpListener;

        let sha0 = sha256(b"to-mt-s0");
        let sha1 = sha256(b"to-mt-s1");
        let sec0 = b"to-mt-secret-0-head-32-bytes----".to_vec();
        let sec1 = b"to-mt-secret-1-tail-32-bytes----".to_vec();
        let manifest = ClusterManifest::from_body(ManifestBody {
            protocol_version: ACRD_VERSION,
            model_id: "tail-multiturn".into(),
            arch: "qwen4exp".into(),
            source_shard_digests: vec![hex_encode_32(&sha0)],
            auxiliary_digests: BTreeMap::new(),
            hidden_dim: 32,
            hc_n: 1,
            wire_quant: WireDType::Q8_0,
            stages: vec![
                ManifestStageSpec {
                    stage_id: 0,
                    island_id: "n0".into(),
                    unit_id: "cpu0".into(),
                    role: StageRole::Head,
                    first_layer: 0,
                    end_layer: 2,
                    slice_sha256: hex_encode_32(&sha0),
                    owned_tap_layers: vec![],
                    disk_spill: false,
                },
                ManifestStageSpec {
                    stage_id: 1,
                    island_id: "n1".into(),
                    unit_id: "gpu0".into(),
                    role: StageRole::Tail,
                    first_layer: 2,
                    end_layer: 4,
                    slice_sha256: hex_encode_32(&sha1),
                    owned_tap_layers: vec![],
                    disk_spill: false,
                },
            ],
        })
        .unwrap();
        let mid = manifest.manifest_id;

        let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a0 = l0.local_addr().unwrap();
        let s0_sec = sec0.clone();
        let h0 = std::thread::spawn(move || -> anyhow::Result<()> {
            let (sock, _) = l0.accept()?;
            let cfg = StageWorkerConfig {
                stage_id: 0,
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 2,
                slice_sha256: sha0,
                manifest_id: mid,
                initial_plan_epoch: 1,
                hidden_dim: 32,
                hc_n: 1,
                max_chunk: 256,
                max_window: 8,
                max_slots: 1,
                owned_tap_layers: vec![],
            };
            let bounds = cfg.frame_bounds()?;
            let policy = PeerCredentialPolicy::host_to_stage("host_0", "n0.s0", StageRole::Head);
            let mut replay = ReplayGuard::new(64);
            let mut ch =
                AuthenticatedChannel::accept_responder(sock, &s0_sec, &policy, bounds, &mut replay)?;
            let mut sess = StageWorkerSession::new(cfg, ReferenceStageBackend::new(0, 0, 2, 32));
            sess.serve(&mut ch)
        });

        let (a1, audit, h1) =
            spawn_stateful_tail_mock(mid, 1, "n1.s1", 2, 4, sha1, 256, sec1.clone(), None);
        let targets = vec![
            StageConnectTarget::tcp(0, "n0", "n0.s0", StageRole::Head, a0, sec0),
            StageConnectTarget::tcp(1, "n1", "n1.s1", StageRole::Tail, a1, sec1),
        ];
        let mut coord = ClusterCoordinator::connect(
            "host_0",
            manifest,
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            256,
            8,
            Duration::from_secs(5),
        )
        .unwrap();

        let params = LeaderSampleParams::default();
        let gen_suffix: Vec<u32> = vec![901, 902, 903, 904, 905];
        let budget = 1024 * 1024u64;

        // Flag parser defaults OFF and enables only on explicit truthy values.
        assert!(!prefill::parse_prefill_user_end_save_flag(None));
        assert!(!prefill::parse_prefill_user_end_save_flag(Some("0")));
        assert!(!prefill::parse_prefill_user_end_save_flag(Some("false")));
        assert!(!prefill::parse_prefill_user_end_save_flag(Some("off")));
        assert!(prefill::parse_prefill_user_end_save_flag(Some("1")));
        assert!(prefill::parse_prefill_user_end_save_flag(Some("true")));
        assert!(prefill::parse_prefill_user_end_save_flag(Some(" ON ")));
        assert!(prefill::parse_prefill_user_end_save_flag(Some("yes")));

        // Turn 0 (default OFF): 515 user tokens + 5 gen_suffix = 520 tokens -> NO SaveState and
        // NO 5-token Phase-2 split; prefill finishes directly in one TailOutput range.
        let user1: Vec<u32> = (1..=515).collect();
        let mut prompt1 = user1.clone();
        prompt1.extend_from_slice(&gen_suffix);
        let pf0 = coord
            .prefill_tail_output_with_prefix_cache_inner(
                "alice",
                &prompt1,
                &gen_suffix,
                WireDType::Q8_0,
                &[],
                &params,
                2,
                &[],
                budget,
                false,
            )
            .unwrap();
        assert_eq!(pf0.hdr.position, 520);
        assert!(coord.checkpoints().is_empty());
        {
            let a = audit.lock().unwrap();
            assert!(a.save_calls.is_empty(), "default OFF must skip pre-gen SaveState");
            assert_eq!(a.step_positions.last().unwrap().1, 8, "520 = 256 + 256 + 8 (no 5-tok Phase-2)");
        }
        let _ = coord
            .finalize_turn_with_leader_embed(WireDType::Q8_0, None)
            .unwrap();
        // Switch owner briefly to reset active slot before testing opt-in ON from pos 0.
        let _ = coord
            .prefill_tail_output_with_prefix_cache_inner(
                "reset_owner",
                &[1, 2],
                &[],
                WireDType::Q8_0,
                &[],
                &params,
                2,
                &[],
                0,
                false,
            )
            .unwrap();
        let _ = coord
            .finalize_turn_with_leader_embed(WireDType::Q8_0, None)
            .unwrap();
        audit.lock().unwrap().reset_calls = 0;

        // Turn 1 (opt-in ON): 515 user tokens + 5 generation_suffix = 520 tokens -> saves p_user_end at 515!
        let pf1 = coord
            .prefill_tail_output_with_prefix_cache_inner(
                "alice",
                &prompt1,
                &gen_suffix,
                WireDType::Q8_0,
                &[],
                &params,
                2,
                &[],
                budget,
                true,
            )
            .unwrap();
        assert_eq!(pf1.hdr.position, 520);
        assert_eq!(coord.forwarded_pos(), 520);
        assert_eq!(coord.checkpoints().len(), 1);
        assert_eq!(audit.lock().unwrap().save_calls, vec![(515, false)]);
        audit.lock().unwrap().reset_calls = 0;

        // Decode 1 step (+2 committed: [500, 501], pending=600) + FinalizeTurn (flushes 600 -> pos=523).
        let _step = coord
            .step_tail_output(&pf1.next_window_tokens, WireDType::Q8_0, &[], &params, 2, &[])
            .unwrap();
        let (fin_pos, _) = coord
            .finalize_turn_with_leader_embed(WireDType::Q8_0, None)
            .unwrap();
        assert_eq!(fin_pos, 523);
        let committed_523 = coord.committed_tokens().to_vec();
        assert_eq!(committed_523.len(), 523);

        // Also Park at 523 so both live (523) and Park checkpoint (523) exist!
        let parked_id = coord
            .park_committed_state("alice", &committed_523, budget)
            .unwrap();
        assert!(parked_id.is_some());
        assert_eq!(audit.lock().unwrap().save_calls, vec![(515, false), (523, true)]);

        // Turn 2a (LIVE HIT preferred over Park on tie -> 0 restores, 0 resets, prefill starts at 523!):
        let mut prompt2a = committed_523.clone();
        prompt2a.extend_from_slice(&[701, 702, 703]);
        prompt2a.extend_from_slice(&gen_suffix);
        let pf2a = coord
            .prefill_tail_output_with_prefix_cache_inner(
                "alice",
                &prompt2a,
                &gen_suffix,
                WireDType::Q8_0,
                &[],
                &params,
                2,
                &[],
                budget,
                true,
            )
            .unwrap();
        assert_eq!(pf2a.hdr.position, 531);
        {
            let a = audit.lock().unwrap();
            assert!(a.restore_calls.is_empty(), "live hit on tie must skip RestoreState");
            assert_eq!(a.reset_calls, 0);
            assert_eq!(a.step_positions.last().unwrap().0, 526);
            assert_eq!(a.step_positions.last().unwrap().1, 5);
        }
        let _ = coord
            .finalize_turn_with_leader_embed(WireDType::Q8_0, None)
            .unwrap();

        // Turn 2b (p_user_end CHECKPOINT HIT after <think> strip / edit at 515!):
        let mut prompt2b = user1.clone();
        prompt2b.extend_from_slice(&[801, 802]);
        prompt2b.extend_from_slice(&gen_suffix);
        let pf2b = coord
            .prefill_tail_output_with_prefix_cache_inner(
                "alice",
                &prompt2b,
                &gen_suffix,
                WireDType::Q8_0,
                &[],
                &params,
                2,
                &[],
                budget,
                true,
            )
            .unwrap();
        assert_eq!(pf2b.hdr.position, 522);
        {
            let a = audit.lock().unwrap();
            assert_eq!(a.restore_calls, vec![(515, false)]);
            assert_eq!(a.reset_calls, 0);
            assert_eq!(a.step_positions.last().unwrap().0, 517);
            assert_eq!(a.step_positions.last().unwrap().1, 5);
        }
        let _ = coord
            .finalize_turn_with_leader_embed(WireDType::Q8_0, None)
            .unwrap();

        // Turn 2c (1-token delta after p_user_end with terminal_hidden=None -> MUST still hit 515!):
        let mut prompt2c = user1.clone();
        prompt2c.push(9999);
        let pf2c = coord
            .prefill_tail_output_with_prefix_cache(
                "alice",
                &prompt2c,
                &[],
                WireDType::Q8_0,
                &[],
                &params,
                2,
                &[],
                budget,
            )
            .unwrap();
        assert_eq!(pf2c.hdr.position, 516);
        assert_eq!(audit.lock().unwrap().restore_calls.last(), Some(&(515, false)));
        let _ = coord
            .finalize_turn_with_leader_embed(WireDType::Q8_0, None)
            .unwrap();

        // Turn 3 (switch owner to "bob" -> reset, then back to "alice" -> Park UNPARK hit at 523!):
        let pf_bob = coord
            .prefill_tail_output_with_prefix_cache(
                "bob",
                &[40, 41, 42, 43],
                &[],
                WireDType::Q8_0,
                &[],
                &params,
                2,
                &[],
                budget,
            )
            .unwrap();
        assert_eq!(pf_bob.hdr.position, 4);
        assert_eq!(audit.lock().unwrap().reset_calls, 1);
        let _ = coord
            .finalize_turn_with_leader_embed(WireDType::Q8_0, None)
            .unwrap();

        let mut prompt3 = committed_523.clone();
        prompt3.extend_from_slice(&[750, 751]);
        let pf3 = coord
            .prefill_tail_output_with_prefix_cache(
                "alice",
                &prompt3,
                &[],
                WireDType::Q8_0,
                &[],
                &params,
                2,
                &[],
                budget,
            )
            .unwrap();
        assert_eq!(pf3.hdr.position, 525);
        {
            let a = audit.lock().unwrap();
            assert_eq!(a.restore_calls.last(), Some(&(523, true)));
            assert_eq!(a.step_positions.last().unwrap().0, 523);
            assert_eq!(a.step_positions.last().unwrap().1, 2);
        }
        let _ = coord
            .finalize_turn_with_leader_embed(WireDType::Q8_0, None)
            .unwrap();

        // Turn 4 (mismatch fallback -> ResetSession + full prefill from pos 0!):
        let resets_before = audit.lock().unwrap().reset_calls;
        let pf4 = coord
            .prefill_tail_output_with_prefix_cache(
                "alice",
                &[9001, 9002, 9003, 9004],
                &[],
                WireDType::Q8_0,
                &[],
                &params,
                2,
                &[],
                budget,
            )
            .unwrap();
        assert_eq!(pf4.hdr.position, 4);
        {
            let a = audit.lock().unwrap();
            assert_eq!(a.reset_calls, resets_before + 1);
            assert_eq!(a.step_positions.last().unwrap().0, 0);
            assert_eq!(a.step_positions.last().unwrap().1, 4);
        }

        coord.shutdown_all();
        h0.join().unwrap().unwrap();
        h1.join().unwrap().unwrap();
    }

    #[test]
    fn tail_output_heterogeneous_subchunking_and_recent_tokens_skip() {
        use crate::ref_backend::ReferenceStageBackend;
        use crate::worker::{StageWorkerConfig, StageWorkerSession};
        use accord_wire::{
            ACRD_VERSION, AuthenticatedChannel, PeerCredentialPolicy, ReplayGuard, sha256,
        };
        use std::collections::BTreeMap;
        use std::net::TcpListener;

        let run_case = |s0_chunk: u32, s1_chunk: u32, prompt_len: usize, repeat_penalty: f32| {
            let sha0 = sha256(b"to-het-s0");
            let sha1 = sha256(b"to-het-s1");
            let sec0 = b"to-het-secret-0-head-32-bytes---".to_vec();
            let sec1 = b"to-het-secret-1-tail-32-bytes---".to_vec();
            let manifest = ClusterManifest::from_body(ManifestBody {
                protocol_version: ACRD_VERSION,
                model_id: "tail-het".into(),
                arch: "qwen4exp".into(),
                source_shard_digests: vec![hex_encode_32(&sha0)],
                auxiliary_digests: BTreeMap::new(),
                hidden_dim: 32,
                hc_n: 1,
                wire_quant: WireDType::Q8_0,
                stages: vec![
                    ManifestStageSpec {
                        stage_id: 0,
                        island_id: "n0".into(),
                        unit_id: "mobile0".into(),
                        role: StageRole::Head,
                        first_layer: 0,
                        end_layer: 2,
                        slice_sha256: hex_encode_32(&sha0),
                        owned_tap_layers: vec![1],
                        disk_spill: false,
                    },
                    ManifestStageSpec {
                        stage_id: 1,
                        island_id: "n1".into(),
                        unit_id: "gpu0".into(),
                        role: StageRole::Tail,
                        first_layer: 2,
                        end_layer: 4,
                        slice_sha256: hex_encode_32(&sha1),
                        owned_tap_layers: vec![],
                        disk_spill: false,
                    },
                ],
            })
            .unwrap();
            let mid = manifest.manifest_id;
            let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
            let a0 = l0.local_addr().unwrap();
            let s0_sec = sec0.clone();
            let h0 = std::thread::spawn(move || -> anyhow::Result<()> {
                let (sock, _) = l0.accept()?;
                let cfg = StageWorkerConfig {
                    stage_id: 0,
                    role: StageRole::Head,
                    first_layer: 0,
                    end_layer: 2,
                    slice_sha256: sha0,
                    manifest_id: mid,
                    initial_plan_epoch: 1,
                    hidden_dim: 32,
                    hc_n: 1,
                    max_chunk: s0_chunk,
                    max_window: 8,
                    max_slots: 1,
                    owned_tap_layers: vec![1],
                };
                let bounds = cfg.frame_bounds()?;
                let policy = PeerCredentialPolicy::host_to_stage("host_0", "n0.s0", StageRole::Head);
                let mut replay = ReplayGuard::new(64);
                let mut ch = AuthenticatedChannel::accept_responder(
                    sock, &s0_sec, &policy, bounds, &mut replay,
                )?;
                let mut sess = StageWorkerSession::new(cfg, ReferenceStageBackend::new(0, 0, 2, 32));
                sess.serve(&mut ch)
            });
            let (a1, audit, h1) = spawn_stateful_tail_mock(
                mid, 1, "n1.s1", 2, 4, sha1, s1_chunk, sec1.clone(), None,
            );
            let targets = vec![
                StageConnectTarget::tcp(0, "n0", "n0.s0", StageRole::Head, a0, sec0),
                StageConnectTarget::tcp(1, "n1", "n1.s1", StageRole::Tail, a1, sec1),
            ];
            let mut coord = ClusterCoordinator::connect(
                "host_0",
                manifest,
                1,
                &targets,
                PipelineRoutingMode::HostRelay,
                s0_chunk.max(s1_chunk),
                8,
                Duration::from_secs(5),
            )
            .unwrap();
            let taps = vec![TapDescriptor {
                layer_id: 1,
                tap_order: 0,
                dtype: WireDType::Q8_0,
                owner_stage_id: 0,
                tap_width: 32,
                n_rows: 1,
            }];
            let prompt: Vec<u32> = (1..=(prompt_len as u32)).collect();
            let params = LeaderSampleParams {
                repeat_penalty,
                recent_tokens: vec![11, 22, 33, 44],
                ..LeaderSampleParams::default()
            };
            let pf = coord
                .prefill_tail_output_for_owner("u_het", &prompt, WireDType::Q8_0, &taps, &params, 2, &[])
                .unwrap();
            assert_eq!(pf.hdr.position, prompt_len as u32);
            let _ = coord
                .step_tail_output(&pf.next_window_tokens, WireDType::Q8_0, &taps, &params, 2, &[])
                .unwrap();
            coord.shutdown_all();
            h0.join().unwrap().unwrap();
            h1.join().unwrap().unwrap();
            audit.lock().unwrap().clone()
        };

        // 1. Small upstream (max_chunk=16) + Large GPU Tail (max_chunk=48) with 80 tokens:
        //    Tail receives ONE 48-token PrefillChunk + ONE 32-token StageOutputStep (not clamped to 16!).
        let small_head = run_case(16, 48, 80, 1.0);
        assert_eq!(small_head.prefill_positions, vec![(0, 48, OP_FLAG_NO_HIDDEN_OUT, vec![(1, 48)])]);
        assert_eq!(small_head.step_positions[0], (48, 32, OP_FLAG_PREFILL_FINAL, vec![(1, 32)]));
        // repeat_penalty == 1.0 -> recent_tokens omitted on both prefill-final and decode step.
        assert_eq!(small_head.step_recent_lens, vec![0, 0]);

        // 2. Large upstream (max_chunk=48) + Small Tail (max_chunk=16) with 56 tokens:
        //    Tail sub-chunks 48 -> [16, 16, 16] discard + 8 -> StageOutputStep, with taps sliced per sub-chunk.
        let small_tail = run_case(48, 16, 56, 1.15);
        assert_eq!(
            small_tail.prefill_positions,
            vec![
                (0, 16, OP_FLAG_NO_HIDDEN_OUT, vec![(1, 16)]),
                (16, 16, OP_FLAG_NO_HIDDEN_OUT, vec![(1, 16)]),
                (32, 16, OP_FLAG_NO_HIDDEN_OUT, vec![(1, 16)]),
            ]
        );
        assert_eq!(small_tail.step_positions[0], (48, 8, OP_FLAG_PREFILL_FINAL, vec![(1, 8)]));
        // repeat_penalty != 1.0 -> recent_tokens preserved on both prefill-final and decode step.
        assert_eq!(small_tail.step_recent_lens, vec![4, 4]);
    }
}
