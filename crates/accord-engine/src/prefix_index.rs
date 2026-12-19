//! Host single-arbiter prefix checkpoint index (`SaveState`/`RestoreState`/`Park`/`Unpark`)
//! matching by longest exact token-ID prefix `saved_ids[0..p] == new_ids[0..p]` per
//! `(owner_id, manifest_id, plan_epoch)` without trusting client `conv_id`.

use accord_wire::{SHA256_BYTES, sha256};

/// Compute canonical SHA-256 over little-endian token IDs `[u32]`.
pub fn compute_prefix_hash(token_ids: &[u32]) -> [u8; SHA256_BYTES] {
    let mut bytes = Vec::with_capacity(token_ids.len() * 4);
    for &t in token_ids {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    sha256(&bytes)
}

/// Split `new_ids` right before the variable generation suffix (e.g.
/// `<|im_start|>assistant\n<think>\n`) so initial prefill can checkpoint `0..p_user_end`.
pub fn find_user_end_split_index(new_ids: &[u32], generation_suffix: &[u32]) -> usize {
    if !generation_suffix.is_empty() && new_ids.ends_with(generation_suffix) {
        new_ids.len() - generation_suffix.len()
    } else {
        new_ids.len()
    }
}

/// Host-visible checkpoint metadata published ONLY after ALL stages ACK completion.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckpointRecord {
    pub snapshot_id: u64,
    pub owner_id: String,
    pub manifest_id: [u8; SHA256_BYTES],
    pub plan_epoch: u64,
    pub saved_ids: Vec<u32>,
    pub forwarded_pos: u32,
    pub prefix_hash: [u8; SHA256_BYTES],
    pub is_parked: bool,
    pub total_ram_bytes: u64,
    /// Terminal hidden row(s) at `saved_ids.last()` so full-length exact hits (`saved_ids == new_ids`)
    /// can return exact logits without re-prefilling or returning empty output.
    pub terminal_hidden: Option<Vec<f32>>,
    pub terminal_out_rows: u32,
}

/// Default maximum retained prefix checkpoints in `PrefixCheckpointIndex`.
pub const DEFAULT_MAX_CHECKPOINTS: usize = 256;

/// Single-arbiter Host prefix checkpoint index matching by longest exact token-ID prefix
/// `saved_ids[0..p] == new_ids[0..p]` per `(owner_id, manifest_id, plan_epoch)`.
#[derive(Debug)]
pub struct PrefixCheckpointIndex {
    next_snapshot_id: u64,
    max_entries: usize,
    records: Vec<CheckpointRecord>,
}

impl Default for PrefixCheckpointIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl PrefixCheckpointIndex {
    pub fn new() -> Self {
        Self::with_max_entries(DEFAULT_MAX_CHECKPOINTS)
    }

    pub fn with_max_entries(max_entries: usize) -> Self {
        Self {
            next_snapshot_id: 1,
            max_entries,
            records: Vec::new(),
        }
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn alloc_snapshot_id(&mut self) -> anyhow::Result<u64> {
        let id = self.next_snapshot_id;
        self.next_snapshot_id = self
            .next_snapshot_id
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("snapshot_id counter exhausted"))?;
        Ok(id)
    }

    pub fn publish(&mut self, record: CheckpointRecord) {
        self.records.retain(|r| r.snapshot_id != record.snapshot_id);
        self.records.push(record);
        if self.records.len() > self.max_entries {
            let excess = self.records.len() - self.max_entries;
            self.records.drain(..excess);
        }
    }

    pub fn remove_snapshot(&mut self, snapshot_id: u64) {
        self.records.retain(|r| r.snapshot_id != snapshot_id);
    }

    pub fn clear_all(&mut self) {
        self.records.clear();
    }

    pub fn retag_epoch(&mut self, new_epoch: u64) {
        for rec in &mut self.records {
            rec.plan_epoch = new_epoch;
        }
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Find the longest exact prefix checkpoint where `saved_ids[0..p] == new_ids[0..p]`
    /// for `(owner_id, manifest_id, plan_epoch)`.
    ///
    /// Supports full-length exact hits (`p == new_ids.len()`) whenever `terminal_hidden` is stored;
    /// otherwise selects the longest strict prefix (`p < new_ids.len()`).
    pub fn find_longest_exact_prefix(
        &self,
        owner_id: &str,
        manifest_id: &[u8; SHA256_BYTES],
        plan_epoch: u64,
        new_ids: &[u32],
    ) -> Option<&CheckpointRecord> {
        self.records
            .iter()
            .filter(|r| {
                r.owner_id == owner_id
                    && &r.manifest_id == manifest_id
                    && r.plan_epoch == plan_epoch
                    && !r.saved_ids.is_empty()
                    && r.saved_ids.len() <= new_ids.len()
                    && (r.saved_ids.len() < new_ids.len() || r.terminal_hidden.is_some())
                    && new_ids[..r.saved_ids.len()] == r.saved_ids[..]
            })
            .max_by_key(|r| (r.saved_ids.len(), r.snapshot_id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_record(snapshot_id: u64, saved_ids: Vec<u32>) -> CheckpointRecord {
        CheckpointRecord {
            snapshot_id,
            owner_id: "local".to_string(),
            manifest_id: [1u8; SHA256_BYTES],
            plan_epoch: 1,
            prefix_hash: compute_prefix_hash(&saved_ids),
            forwarded_pos: saved_ids.len() as u32,
            saved_ids,
            is_parked: true,
            total_ram_bytes: 64,
            terminal_hidden: None,
            terminal_out_rows: 0,
        }
    }

    #[test]
    fn publish_evicts_oldest_entries_above_max_entries() {
        let mut idx = PrefixCheckpointIndex::with_max_entries(3);
        assert_eq!(idx.max_entries(), 3);
        assert_eq!(PrefixCheckpointIndex::new().max_entries(), DEFAULT_MAX_CHECKPOINTS);

        for id in 1..=5u64 {
            idx.publish(mk_record(id, vec![id as u32, 99]));
        }
        assert_eq!(idx.len(), 3);

        let manifest = [1u8; SHA256_BYTES];
        // Oldest entries (1, 2) were evicted; latest entries (3, 4, 5) remain.
        assert!(idx.find_longest_exact_prefix("local", &manifest, 1, &[1, 99, 0]).is_none());
        assert!(idx.find_longest_exact_prefix("local", &manifest, 1, &[2, 99, 0]).is_none());
        for id in 3..=5u64 {
            let found = idx
                .find_longest_exact_prefix("local", &manifest, 1, &[id as u32, 99, 0])
                .expect("latest checkpoint should remain");
            assert_eq!(found.snapshot_id, id);
        }

        // Re-publishing an existing snapshot_id refreshes its age so snapshot 4 becomes oldest.
        idx.publish(mk_record(3, vec![3, 99]));
        idx.publish(mk_record(6, vec![6, 99]));
        assert_eq!(idx.len(), 3);
        assert!(idx.find_longest_exact_prefix("local", &manifest, 1, &[4, 99, 0]).is_none());
        assert!(idx.find_longest_exact_prefix("local", &manifest, 1, &[3, 99, 0]).is_some());
        assert!(idx.find_longest_exact_prefix("local", &manifest, 1, &[5, 99, 0]).is_some());
        assert!(idx.find_longest_exact_prefix("local", &manifest, 1, &[6, 99, 0]).is_some());
    }
}
