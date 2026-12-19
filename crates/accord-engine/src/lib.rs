//! Subprocess/IPC `ACRD v1` stage runtime, multi-stage coordinator, vault/cache integrity,
//! OS process lifetime guards, and `shm://` slot transport for Accord.

mod cache_lock;
pub mod coordinator;
mod coordinator_prefill;
mod coordinator_prefill_range;
mod coordinator_prefix;
mod coordinator_state;
mod coordinator_window;
pub mod leader_client;
pub mod os_guard;
#[cfg(unix)]
mod os_guard_unix;
mod prefill;
pub mod prefix_index;
pub mod ref_backend;
pub mod shm;
mod shm_os;
mod slot_state;
pub mod stage_client;
pub mod tail_output;
pub(crate) use accord_wire::tcp_tune;
pub mod vault_cache;
pub mod worker;
mod worker_activation;
mod worker_leader;
mod worker_snapshot;

pub use coordinator::{
    CancellationToken, ClusterCoordinator, PipelineRoutingMode, PrefillOutcome,
    SpeculativeWindowOutcome, StageConnectTarget, StageTransport,
};
pub use leader_client::LeaderSampleParams;
pub use prefill::describe_prefill_subsplit;
pub use tail_output::OutputTopology;
pub use os_guard::{ChildSpawnSpec, SupervisedProcess, install_child_parent_death_watchdog};
pub use prefix_index::{
    CheckpointRecord, PrefixCheckpointIndex, compute_prefix_hash, find_user_end_split_index,
};
pub use ref_backend::ReferenceStageBackend;
pub use shm::{SHM_HEADER_BYTES, ShmSlotChannel, ShmSlotState, parse_shm_uri};
pub use vault_cache::{
    CachePinGuard, ClusterManifest, ManifestBody, ManifestStageSpec, SliceCache,
    compute_file_sha256_streaming, parse_hex_sha256, verify_file_digest_streaming,
};
pub use worker::{
    DelayedAckTuning, SnapshotSaveOutcome, StageBackend, StageWorkerConfig, StageWorkerSession,
    rearm_linux_quickack, tune_tcp_stream,
};
