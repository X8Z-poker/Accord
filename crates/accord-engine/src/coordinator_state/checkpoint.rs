//! Prefix checkpoint persistence (`SaveState` / `RestoreState` + `OP_FLAG_PARK`) for `ClusterCoordinator`.
//!
//! Inputs: owner ID, saved token IDs, forwarded position, RAM budgets, and checkpoint records.
//! Outputs: published snapshot IDs or confirmed restore booleans across all cluster stages.
//! Invariants: enforces per-island RAM budgets and aborts/cleans up partial saves or partial restores.

use super::stage_ops::{
    abort_one_stage_save, join_stage_results, restore_one_stage, save_one_stage,
};
use super::{STAGE_PING_TIMEOUT, STAGE_SAVE_STATE_TIMEOUT};
use crate::coordinator::ClusterCoordinator;
use crate::prefix_index::{CheckpointRecord, compute_prefix_hash};
use accord_wire::{OP_FLAG_PARK, RestoreStateReq, SaveStateReq, SaveStateRsp, WireDType};
use anyhow::{bail, ensure};
use std::collections::BTreeMap;
use std::time::Duration;

impl ClusterCoordinator {
    pub(crate) fn try_save_all_stages(
        &mut self,
        owner_id: &str,
        saved_ids: &[u32],
        forwarded_pos: u32,
        ram_budget_per_stage: u64,
        park: bool,
        terminal_hidden: Option<(Vec<f32>, u32)>,
    ) -> anyhow::Result<Option<u64>> {
        self.try_save_all_stages_with_timeout(
            owner_id,
            saved_ids,
            forwarded_pos,
            ram_budget_per_stage,
            park,
            terminal_hidden,
            STAGE_SAVE_STATE_TIMEOUT,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_save_all_stages_with_timeout(
        &mut self,
        owner_id: &str,
        saved_ids: &[u32],
        forwarded_pos: u32,
        ram_budget_per_stage: u64,
        park: bool,
        terminal_hidden: Option<(Vec<f32>, u32)>,
        save_timeout: Duration,
    ) -> anyhow::Result<Option<u64>> {
        ensure!(!save_timeout.is_zero(), "save_state timeout must be non-zero");
        ensure!(!self.cancel_token.is_cancelled(), "save/park cancelled");
        let abort_timeout = save_timeout.min(STAGE_PING_TIMEOUT);
        let snapshot_id = self.checkpoints.alloc_snapshot_id()?;
        let prefix_hash = compute_prefix_hash(saved_ids);
        let op_flags = if park { OP_FLAG_PARK } else { 0 };

        let mut island_resident: BTreeMap<String, u64> = BTreeMap::new();
        for st in &self.stages {
            *island_resident.entry(st.spec.island_id.clone()).or_insert(0) = island_resident
                .get(&st.spec.island_id)
                .copied()
                .unwrap_or(0)
                .saturating_add(st.resident_ram_bytes);
        }

        let pre_save_ram: Vec<u64> = self.stages.iter().map(|s| s.resident_ram_bytes).collect();
        let mut reqs = Vec::with_capacity(self.stages.len());
        for stage_idx in 0..self.stages.len() {
            let island_id = &self.stages[stage_idx].spec.island_id;
            let island_cap = self
                .island_ram_budgets
                .get(island_id)
                .copied()
                .unwrap_or(u64::MAX);
            let other_stages_on_island = island_resident
                .get(island_id)
                .copied()
                .unwrap_or(0)
                .saturating_sub(pre_save_ram[stage_idx]);
            let max_for_this_stage = island_cap.saturating_sub(other_stages_on_island);
            let eff_budget = ram_budget_per_stage.min(max_for_this_stage);

            let hdr = self.next_op_header_at(forwarded_pos, WireDType::None, op_flags)?;
            let req = SaveStateReq {
                hdr,
                snapshot_id,
                prefix_hash,
                ram_budget_bytes: eff_budget,
            };
            let payload = req.encode()?;
            reqs.push((hdr, payload));
        }

        let stage_results: Vec<anyhow::Result<SaveStateRsp>> = if self.stages.len() <= 1 {
            self.stages
                .iter_mut()
                .zip(&reqs)
                .map(|(st, (hdr, payload))| {
                    save_one_stage(
                        st,
                        hdr,
                        payload,
                        forwarded_pos,
                        snapshot_id,
                        prefix_hash,
                        save_timeout,
                    )
                })
                .collect()
        } else {
            std::thread::scope(|sc| {
                let handles: Vec<_> = self
                    .stages
                    .iter_mut()
                    .zip(&reqs)
                    .map(|(st, (hdr, payload))| {
                        sc.spawn(move || {
                            save_one_stage(
                                st,
                                hdr,
                                payload,
                                forwarded_pos,
                                snapshot_id,
                                prefix_hash,
                                save_timeout,
                            )
                        })
                    })
                    .collect();
                join_stage_results(handles, "SaveState")
            })
        };

        let mut saved_stages = Vec::new();
        let mut new_stage_ram: Vec<(usize, u64)> = Vec::new();
        let mut all_saved = true;
        let mut first_err: Option<anyhow::Error> = None;

        for (stage_idx, res) in stage_results.into_iter().enumerate() {
            match res {
                Ok(rsp) => {
                    if rsp.saved {
                        saved_stages.push(stage_idx);
                        new_stage_ram.push((stage_idx, rsp.used_ram_bytes));
                    } else {
                        all_saved = false;
                    }
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }

        if let Some(err) = first_err {
            let targets: Vec<(usize, u32, u64)> = saved_stages
                .iter()
                .map(|&idx| (idx, forwarded_pos, pre_save_ram[idx]))
                .collect();
            let _ = self.abort_partial_saves_with_timeout(
                park,
                snapshot_id,
                prefix_hash,
                &targets,
                abort_timeout,
            );
            self.requires_snapshot_clear = true;
            self.tainted = true;
            return Err(err);
        }

        if all_saved {
            let mut post_island_ram: BTreeMap<&str, u64> = BTreeMap::new();
            for &(idx, used) in &new_stage_ram {
                let isl = self.stages[idx].spec.island_id.as_str();
                *post_island_ram.entry(isl).or_insert(0) =
                    post_island_ram.get(isl).copied().unwrap_or(0).saturating_add(used);
            }
            for (isl, total) in post_island_ram {
                if let Some(&cap) = self.island_ram_budgets.get(isl)
                    && total > cap
                {
                    all_saved = false;
                    break;
                }
            }
        }

        if all_saved {
            let mut total_ram = 0u64;
            for (idx, used) in new_stage_ram {
                self.stages[idx].resident_ram_bytes = used;
                total_ram = total_ram.saturating_add(used);
            }
            let (th, trows) = match terminal_hidden {
                Some((h, r)) => (Some(h), r),
                None => (None, 0),
            };
            self.checkpoints.publish(CheckpointRecord {
                snapshot_id,
                owner_id: owner_id.to_string(),
                manifest_id: self.manifest.manifest_id,
                plan_epoch: self.plan_epoch,
                saved_ids: saved_ids.to_vec(),
                forwarded_pos,
                prefix_hash,
                is_parked: park,
                total_ram_bytes: total_ram,
                terminal_hidden: th,
                terminal_out_rows: trows,
            });
            Ok(Some(snapshot_id))
        } else {
            let targets: Vec<(usize, u32, u64)> = saved_stages
                .iter()
                .map(|&idx| (idx, forwarded_pos, pre_save_ram[idx]))
                .collect();
            let cleanup_ok = self.abort_partial_saves_with_timeout(
                park,
                snapshot_id,
                prefix_hash,
                &targets,
                abort_timeout,
            );
            if !cleanup_ok {
                self.requires_snapshot_clear = true;
                self.tainted = true;
                bail!("failed to confirm partial-save abort cleanup across all saved stages");
            }
            Ok(None)
        }
    }

    fn abort_partial_saves(
        &mut self,
        park: bool,
        snapshot_id: u64,
        prefix_hash: [u8; 32],
        targets: &[(usize, u32, u64)],
    ) -> bool {
        self.abort_partial_saves_with_timeout(
            park,
            snapshot_id,
            prefix_hash,
            targets,
            STAGE_PING_TIMEOUT,
        )
    }

    fn abort_partial_saves_with_timeout(
        &mut self,
        park: bool,
        snapshot_id: u64,
        prefix_hash: [u8; 32],
        targets: &[(usize, u32, u64)],
        timeout: Duration,
    ) -> bool {
        let op_flags = if park { OP_FLAG_PARK } else { 0 };
        let mut all_ok = true;
        let mut work = vec![None; self.stages.len()];
        for &(stage_idx, expected_pos, max_expected_ram) in targets {
            let Ok(hdr) = self.next_op_header_at(expected_pos, WireDType::None, op_flags) else {
                all_ok = false;
                continue;
            };
            let abort_req = SaveStateReq {
                hdr,
                snapshot_id,
                prefix_hash,
                ram_budget_bytes: 0,
            };
            let Ok(payload) = abort_req.encode() else {
                all_ok = false;
                continue;
            };
            if stage_idx < work.len() {
                work[stage_idx] = Some((hdr, payload, expected_pos, max_expected_ram));
            } else {
                all_ok = false;
            }
        }

        if targets.len() <= 1 {
            for (st, item) in self.stages.iter_mut().zip(&work) {
                if let Some((hdr, payload, expected_pos, max_expected_ram)) = item {
                    all_ok &= abort_one_stage_save(
                        st,
                        hdr,
                        payload,
                        *expected_pos,
                        *max_expected_ram,
                        snapshot_id,
                        prefix_hash,
                        timeout,
                    );
                }
            }
        } else {
            let results: Vec<bool> = std::thread::scope(|sc| {
                let handles: Vec<_> = self
                    .stages
                    .iter_mut()
                    .zip(&work)
                    .filter_map(|(st, item)| {
                        let (hdr, payload, expected_pos, max_expected_ram) = item.as_ref()?;
                        Some(sc.spawn(move || {
                            abort_one_stage_save(
                                st,
                                hdr,
                                payload,
                                *expected_pos,
                                *max_expected_ram,
                                snapshot_id,
                                prefix_hash,
                                timeout,
                            )
                        }))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or(false))
                    .collect()
            });
            for ok in results {
                all_ok &= ok;
            }
        }
        all_ok
    }

    pub(crate) fn try_restore_all_stages(
        &mut self,
        rec: &CheckpointRecord,
    ) -> anyhow::Result<bool> {
        let op_flags = if rec.is_parked { OP_FLAG_PARK } else { 0 };
        let pre_restore_pos = self
            .slot()
            .forwarded_pos
            .checked_add(self.slot().uncommitted_spec_tail)
            .ok_or_else(|| anyhow::anyhow!("pre_restore_pos overflow"))?;
        let mut stage_positions = vec![pre_restore_pos; self.stages.len()];
        let mut all_restored = true;
        let mut mutated = false;

        let res = (|| -> anyhow::Result<()> {
            ensure!(!self.cancel_token.is_cancelled(), "restore/unpark cancelled");
            let mut reqs = Vec::with_capacity(self.stages.len());
            for _ in 0..self.stages.len() {
                let hdr = self.next_op_header_at(rec.forwarded_pos, WireDType::None, op_flags)?;
                let req = RestoreStateReq {
                    hdr,
                    snapshot_id: rec.snapshot_id,
                    expected_prefix_hash: rec.prefix_hash,
                };
                let payload = req.encode()?;
                reqs.push((hdr, payload));
            }
            mutated = true;

            let results: Vec<anyhow::Result<(bool, u32)>> = if self.stages.len() <= 1 {
                self.stages
                    .iter_mut()
                    .zip(&reqs)
                    .map(|(st, (hdr, payload))| {
                        restore_one_stage(st, hdr, payload, pre_restore_pos, rec)
                    })
                    .collect()
            } else {
                std::thread::scope(|sc| {
                    let handles: Vec<_> = self
                        .stages
                        .iter_mut()
                        .zip(&reqs)
                        .map(|(st, (hdr, payload))| {
                            sc.spawn(move || {
                                restore_one_stage(st, hdr, payload, pre_restore_pos, rec)
                            })
                        })
                        .collect();
                    join_stage_results(handles, "RestoreState")
                })
            };

            for (stage_idx, r) in results.into_iter().enumerate() {
                let (restored, pos) = r?;
                if !restored {
                    all_restored = false;
                }
                stage_positions[stage_idx] = pos;
            }
            Ok(())
        })();

        self.finish_mutated(res, mutated)?;

        if !all_restored {
            self.checkpoints.remove_snapshot(rec.snapshot_id);
            let targets: Vec<(usize, u32, u64)> = self
                .stages
                .iter()
                .enumerate()
                .map(|(i, s)| (i, stage_positions[i], s.resident_ram_bytes))
                .collect();
            let cleanup_ok =
                self.abort_partial_saves(rec.is_parked, rec.snapshot_id, rec.prefix_hash, &targets);
            if !cleanup_ok {
                self.requires_snapshot_clear = true;
                self.tainted = true;
                bail!(
                    "partial-restore snapshot reclamation unconfirmed; call reset_session(new_epoch, true)"
                );
            }
            self.reset_active_state_all_stages_with_quarantine(mutated)?;
        }
        Ok(all_restored)
    }

    /// Persist a `Park` (`SaveState` + `OP_FLAG_PARK`) snapshot of the already-finalized active slot.
    pub fn park_committed_state(
        &mut self,
        owner_id: &str,
        expected_ids: &[u32],
        ram_budget_per_stage: u64,
    ) -> anyhow::Result<Option<u64>> {
        ensure!(
            !self.tainted,
            "cannot park tainted cluster plan_epoch {}",
            self.plan_epoch
        );
        ensure!(!self.cancel_token.is_cancelled(), "park cancelled");
        let slot = self.slot();
        ensure!(
            slot.pending_token.is_none() && slot.uncommitted_spec_tail == 0,
            "cannot park before FinalizeTurn completes"
        );
        ensure!(
            slot.active_owner_id.as_deref() == Some(owner_id),
            "park owner_id {owner_id:?} does not match active owner {:?}",
            slot.active_owner_id
        );
        ensure!(
            slot.committed_tokens.as_slice() == expected_ids,
            "park expected_ids do not match live committed history"
        );
        if ram_budget_per_stage == 0 || expected_ids.is_empty() {
            return Ok(None);
        }
        let pos = slot.forwarded_pos;
        let term = self.last_tail_hidden_row().map(|h| (h.to_vec(), 1));
        self.try_save_all_stages(
            owner_id,
            expected_ids,
            pos,
            ram_budget_per_stage,
            true,
            term,
        )
    }
}
