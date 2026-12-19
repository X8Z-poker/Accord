//! `ACRD v1` stage state checkpoint and session reset control envelopes:
//! `SaveState` (`op = 8`), `RestoreState` (`op = 9`), and `ResetSession` (`op = 12`).
//!
//! Input: `OpHeader`, snapshot IDs, SHA-256 prefix digests, RAM budgets, or wire bytes.
//! Output: fixed-size encoded control arrays and validated request/response structs.
//! Invariants: exact fixed byte lengths, strict boolean (`0`/`1`) decoding, and
//! `OP_FLAG_CLEAR_SNAPS` consistency.

use super::RESET_ALL_SLOTS;
use crate::crypto::SHA256_BYTES;
use crate::cursor::{read_bool, read_hash32, read_u64_le};
use crate::protocol::{OP_FLAG_CLEAR_SNAPS, OP_HEADER_BYTES, OpHeader};
use anyhow::ensure;

/// Unified `SaveState` + `Park` request (`op = 8`; `OP_FLAG_PARK` indicates Park,
/// `hdr.position = expected_forwarded_pos`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SaveStateReq {
    pub hdr: OpHeader,
    pub snapshot_id: u64,
    pub prefix_hash: [u8; SHA256_BYTES],
    pub ram_budget_bytes: u64,
}

impl SaveStateReq {
    pub const BYTES: usize = OP_HEADER_BYTES + 48;

    pub const fn is_park(&self) -> bool {
        self.hdr.is_park()
    }

    pub fn encode(&self) -> anyhow::Result<[u8; Self::BYTES]> {
        let mut out = [0u8; Self::BYTES];
        out[..OP_HEADER_BYTES].copy_from_slice(&self.hdr.encode()?);
        let mut off = OP_HEADER_BYTES;
        out[off..off + 8].copy_from_slice(&self.snapshot_id.to_le_bytes());
        off += 8;
        out[off..off + SHA256_BYTES].copy_from_slice(&self.prefix_hash);
        off += SHA256_BYTES;
        out[off..off + 8].copy_from_slice(&self.ram_budget_bytes.to_le_bytes());
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(buf.len() == Self::BYTES, "SaveStateReq length mismatch");
        let hdr = OpHeader::decode(&buf[..OP_HEADER_BYTES])?;
        let mut off = OP_HEADER_BYTES;
        let snapshot_id = read_u64_le(buf, &mut off)?;
        let prefix_hash = read_hash32(buf, &mut off)?;
        let ram_budget_bytes = read_u64_le(buf, &mut off)?;
        Ok(Self {
            hdr,
            snapshot_id,
            prefix_hash,
            ram_budget_bytes,
        })
    }
}

/// Response to `SaveStateReq` (`hdr.position = forwarded_pos`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SaveStateRsp {
    pub hdr: OpHeader,
    pub snapshot_id: u64,
    pub prefix_hash: [u8; SHA256_BYTES],
    pub saved: bool,
    pub used_ram_bytes: u64,
}

impl SaveStateRsp {
    pub const BYTES: usize = OP_HEADER_BYTES + 49;

    pub fn encode(&self) -> anyhow::Result<[u8; Self::BYTES]> {
        let mut out = [0u8; Self::BYTES];
        out[..OP_HEADER_BYTES].copy_from_slice(&self.hdr.encode()?);
        let mut off = OP_HEADER_BYTES;
        out[off..off + 8].copy_from_slice(&self.snapshot_id.to_le_bytes());
        off += 8;
        out[off..off + SHA256_BYTES].copy_from_slice(&self.prefix_hash);
        off += SHA256_BYTES;
        out[off] = u8::from(self.saved);
        off += 1;
        out[off..off + 8].copy_from_slice(&self.used_ram_bytes.to_le_bytes());
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(buf.len() == Self::BYTES, "SaveStateRsp length mismatch");
        let hdr = OpHeader::decode(&buf[..OP_HEADER_BYTES])?;
        let mut off = OP_HEADER_BYTES;
        let snapshot_id = read_u64_le(buf, &mut off)?;
        let prefix_hash = read_hash32(buf, &mut off)?;
        let saved = read_bool(buf, &mut off, "saved")?;
        let used_ram_bytes = read_u64_le(buf, &mut off)?;
        Ok(Self {
            hdr,
            snapshot_id,
            prefix_hash,
            saved,
            used_ram_bytes,
        })
    }
}

/// Unified `RestoreState` + `Unpark` request (`op = 9`; `OP_FLAG_PARK` indicates Unpark).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestoreStateReq {
    pub hdr: OpHeader,
    pub snapshot_id: u64,
    pub expected_prefix_hash: [u8; SHA256_BYTES],
}

impl RestoreStateReq {
    pub const BYTES: usize = OP_HEADER_BYTES + 40;

    pub const fn is_park(&self) -> bool {
        self.hdr.is_park()
    }

    pub fn encode(&self) -> anyhow::Result<[u8; Self::BYTES]> {
        let mut out = [0u8; Self::BYTES];
        out[..OP_HEADER_BYTES].copy_from_slice(&self.hdr.encode()?);
        out[OP_HEADER_BYTES..OP_HEADER_BYTES + 8].copy_from_slice(&self.snapshot_id.to_le_bytes());
        out[OP_HEADER_BYTES + 8..].copy_from_slice(&self.expected_prefix_hash);
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(buf.len() == Self::BYTES, "RestoreStateReq length mismatch");
        let hdr = OpHeader::decode(&buf[..OP_HEADER_BYTES])?;
        let mut off = OP_HEADER_BYTES;
        let snapshot_id = read_u64_le(buf, &mut off)?;
        let expected_prefix_hash = read_hash32(buf, &mut off)?;
        Ok(Self {
            hdr,
            snapshot_id,
            expected_prefix_hash,
        })
    }
}

/// Response to `RestoreStateReq` (`hdr.position = forwarded_pos`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestoreStateRsp {
    pub hdr: OpHeader,
    pub snapshot_id: u64,
    pub restored: bool,
    pub prefix_hash: [u8; SHA256_BYTES],
}

impl RestoreStateRsp {
    pub const BYTES: usize = OP_HEADER_BYTES + 41;

    pub fn encode(&self) -> anyhow::Result<[u8; Self::BYTES]> {
        let mut out = [0u8; Self::BYTES];
        out[..OP_HEADER_BYTES].copy_from_slice(&self.hdr.encode()?);
        let mut off = OP_HEADER_BYTES;
        out[off..off + 8].copy_from_slice(&self.snapshot_id.to_le_bytes());
        off += 8;
        out[off] = u8::from(self.restored);
        off += 1;
        out[off..off + SHA256_BYTES].copy_from_slice(&self.prefix_hash);
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(buf.len() == Self::BYTES, "RestoreStateRsp length mismatch");
        let hdr = OpHeader::decode(&buf[..OP_HEADER_BYTES])?;
        let mut off = OP_HEADER_BYTES;
        let snapshot_id = read_u64_le(buf, &mut off)?;
        let restored = read_bool(buf, &mut off, "restored")?;
        let prefix_hash = read_hash32(buf, &mut off)?;
        Ok(Self {
            hdr,
            snapshot_id,
            restored,
            prefix_hash,
        })
    }
}

/// Request envelope for `WireOp::ResetSession` (`op = 12`).
///
/// `hdr.slot_id == RESET_ALL_SLOTS (u16::MAX)` resets all slots; otherwise resets the targeted
/// `slot_id`. `OP_FLAG_CLEAR_SNAPS` and `clear_snapshots` indicate snapshot eviction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResetSessionReq {
    pub hdr: OpHeader,
    pub clear_snapshots: bool,
}

impl ResetSessionReq {
    pub const BYTES: usize = OP_HEADER_BYTES + 1;

    pub const fn new(mut hdr: OpHeader, clear_snapshots: bool) -> Self {
        if clear_snapshots {
            hdr.op_flags |= OP_FLAG_CLEAR_SNAPS;
        }
        Self {
            hdr,
            clear_snapshots,
        }
    }

    pub const fn resets_all_slots(&self) -> bool {
        self.hdr.slot_id == RESET_ALL_SLOTS
    }

    pub const fn should_clear_snapshots(&self) -> bool {
        self.clear_snapshots || self.hdr.clear_snaps()
    }

    pub fn encode(&self) -> anyhow::Result<[u8; Self::BYTES]> {
        if self.hdr.clear_snaps() {
            ensure!(
                self.clear_snapshots,
                "ResetSessionReq OP_FLAG_CLEAR_SNAPS set while clear_snapshots == false"
            );
        }
        let mut out = [0u8; Self::BYTES];
        out[..OP_HEADER_BYTES].copy_from_slice(&self.hdr.encode()?);
        out[OP_HEADER_BYTES] = u8::from(self.clear_snapshots);
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(buf.len() == Self::BYTES, "ResetSessionReq length mismatch");
        let hdr = OpHeader::decode(&buf[..OP_HEADER_BYTES])?;
        let mut off = OP_HEADER_BYTES;
        let clear_snapshots = read_bool(buf, &mut off, "clear_snapshots")?;
        if hdr.clear_snaps() {
            ensure!(
                clear_snapshots,
                "ResetSessionReq OP_FLAG_CLEAR_SNAPS set while clear_snapshots == false"
            );
        }
        Ok(Self {
            hdr,
            clear_snapshots,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResetSessionRsp {
    pub hdr: OpHeader,
    pub cleared_snapshots: bool,
    pub quarantine_lifted: bool,
}

impl ResetSessionRsp {
    pub const BYTES: usize = OP_HEADER_BYTES + 2;

    pub fn encode(&self) -> anyhow::Result<[u8; Self::BYTES]> {
        let mut out = [0u8; Self::BYTES];
        out[..OP_HEADER_BYTES].copy_from_slice(&self.hdr.encode()?);
        out[OP_HEADER_BYTES] = u8::from(self.cleared_snapshots);
        out[OP_HEADER_BYTES + 1] = u8::from(self.quarantine_lifted);
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(buf.len() == Self::BYTES, "ResetSessionRsp length mismatch");
        let hdr = OpHeader::decode(&buf[..OP_HEADER_BYTES])?;
        let mut off = OP_HEADER_BYTES;
        let cleared_snapshots = read_bool(buf, &mut off, "cleared_snapshots")?;
        let quarantine_lifted = read_bool(buf, &mut off, "quarantine_lifted")?;
        Ok(Self {
            hdr,
            cleared_snapshots,
            quarantine_lifted,
        })
    }
}
