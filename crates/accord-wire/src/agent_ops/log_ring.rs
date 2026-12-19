//! Thread-safe bounded in-memory log ring shared by `accord-cli` and `accord-ios-agent`.
//!
//! Inputs: timestamped log lines tagged with `AgentLogRole`, plus `AgentLogsReq` pull queries.
//! Outputs: monotonic sequence numbers and bounded `AgentLogsRsp` slices within `MAX_AGENT_RPC_BYTES`.
//! Invariants: strictly enforces both `AGENT_LOG_RING_MAX_LINES` and `AGENT_LOG_RING_MAX_BYTES`,
//! truncates oversized lines on UTF-8 char boundaries, and never produces an `AgentLogsRsp` whose
//! serialized `AgentControlRsp::Logs` exceeds `MAX_AGENT_RPC_BYTES`.

use super::telemetry::{
    AGENT_LOG_RING_MAX_BYTES, AGENT_LOG_RING_MAX_LINES, AGENT_LOG_RSP_MAX_BYTES, AgentLogLine,
    AgentLogRole, AgentLogsReq, AgentLogsRsp, MAX_AGENT_LOG_LINE_BYTES, MAX_AGENT_LOG_TAIL_LINES,
};
use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug)]
struct RingEntry {
    role: AgentLogRole,
    bytes: usize,
    line: AgentLogLine,
}

#[derive(Debug)]
struct RingInner {
    max_lines: usize,
    max_bytes: usize,
    total_bytes: usize,
    next_seq: u64,
    evicted_through_seq: u64,
    entries: VecDeque<RingEntry>,
}

/// Thread-safe bounded in-memory log ring shared by `accord-cli` and `accord-ios-agent`.
///
/// Sequence invariant:
/// - Sequence numbers are strictly monotonic and start at `1` (`next_seq` starts at `1`).
/// - After pushing the first line (`seq = 1`), `next_seq == 2`.
/// - Querying with `since_seq: Some(s)` returns matching entries with `line.seq >= s`, and sets
///   `truncated = true` if any line at or after `s` was already evicted (`s > 0 && s < oldest_seq`),
///   or if matching entries had to be trimmed by `tail_lines` or the response byte budget.
#[derive(Clone, Debug)]
pub struct AgentLogRing {
    inner: Arc<Mutex<RingInner>>,
}

impl Default for AgentLogRing {
    fn default() -> Self {
        Self::new()
    }
}

impl AgentLogRing {
    /// Create a ring with the standard protocol limits (`2,000` lines and `512 KiB`).
    pub fn new() -> Self {
        Self::with_limits(AGENT_LOG_RING_MAX_LINES, AGENT_LOG_RING_MAX_BYTES)
    }

    /// Create a ring with explicit line and byte limits.
    pub fn with_limits(max_lines: usize, max_bytes: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(RingInner {
                max_lines,
                max_bytes,
                total_bytes: 0,
                next_seq: 1,
                evicted_through_seq: 0,
                entries: VecDeque::new(),
            })),
        }
    }

    /// Append a line with an explicit millisecond UNIX timestamp and return its assigned `seq`.
    /// Callers should tag lines with `AgentLogRole::{Agent, Stage, Expert}`.
    pub fn push(
        &self,
        role: AgentLogRole,
        source: impl Into<String>,
        ts_ms: u64,
        text: impl AsRef<str>,
    ) -> u64 {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let seq = inner.next_seq;
        inner.next_seq = inner.next_seq.saturating_add(1);
        if inner.max_lines == 0 || inner.max_bytes == 0 {
            inner.evicted_through_seq = inner.evicted_through_seq.max(seq);
            return seq;
        }
        let raw_source = source.into();
        let source = truncate_utf8(&raw_source, MAX_AGENT_LOG_LINE_BYTES.min(inner.max_bytes));
        let text_budget = MAX_AGENT_LOG_LINE_BYTES.min(inner.max_bytes.saturating_sub(source.len()));
        let text = truncate_utf8(text.as_ref(), text_budget);
        let entry_bytes = source.len().saturating_add(text.len());
        while let Some(front) = inner.entries.front() {
            if inner.entries.len() < inner.max_lines
                && inner.total_bytes.saturating_add(entry_bytes) <= inner.max_bytes
            {
                break;
            }
            let evicted_bytes = front.bytes;
            let evicted_seq = front.line.seq;
            inner.entries.pop_front();
            inner.total_bytes = inner.total_bytes.saturating_sub(evicted_bytes);
            inner.evicted_through_seq = inner.evicted_through_seq.max(evicted_seq);
        }
        inner.total_bytes = inner.total_bytes.saturating_add(entry_bytes);
        inner.entries.push_back(RingEntry {
            role,
            bytes: entry_bytes,
            line: AgentLogLine {
                seq,
                ts_ms,
                source,
                text,
            },
        });
        seq
    }

    /// Append a line stamped with the current system clock in milliseconds since UNIX epoch.
    pub fn push_now(
        &self,
        role: AgentLogRole,
        source: impl Into<String>,
        text: impl AsRef<str>,
    ) -> u64 {
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
            .unwrap_or(0);
        self.push(role, source, ts_ms, text)
    }

    /// Query matching lines using the default `AGENT_LOG_RSP_MAX_BYTES` response budget.
    pub fn query(&self, req: &AgentLogsReq) -> AgentLogsRsp {
        self.query_with_max_bytes(req, AGENT_LOG_RSP_MAX_BYTES)
    }

    /// Query matching lines using an explicit serialized JSON byte budget for the `lines` array.
    pub fn query_with_max_bytes(
        &self,
        req: &AgentLogsReq,
        max_response_bytes: usize,
    ) -> AgentLogsRsp {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let next_seq = inner.next_seq;
        let max_lines = req.tail_lines.min(MAX_AGENT_LOG_TAIL_LINES) as usize;
        let mut truncated = false;
        let min_seq = match req.since_seq {
            Some(s) => {
                if s > 0 && s <= inner.evicted_through_seq {
                    truncated = true;
                }
                s
            }
            None => 0,
        };
        let mut selected = Vec::new();
        let mut used_bytes = 0usize;
        for entry in inner.entries.iter().rev() {
            if entry.line.seq < min_seq {
                break;
            }
            if req.role != AgentLogRole::All && entry.role != req.role {
                continue;
            }
            if selected.len() >= max_lines {
                truncated = true;
                break;
            }
            let line_bytes = json_byte_len(&entry.line);
            let sep = usize::from(!selected.is_empty());
            if used_bytes.saturating_add(sep).saturating_add(line_bytes) > max_response_bytes {
                truncated = true;
                break;
            }
            used_bytes = used_bytes.saturating_add(sep).saturating_add(line_bytes);
            selected.push(entry.line.clone());
        }
        selected.reverse();
        AgentLogsRsp {
            lines: selected,
            next_seq,
            truncated,
        }
    }

    pub fn next_seq(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .next_seq
    }

    pub fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_bytes
    }
}

fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_owned()
}

struct ByteCounter(usize);

impl io::Write for ByteCounter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0 = self.0.saturating_add(buf.len());
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn json_byte_len(line: &AgentLogLine) -> usize {
    let mut counter = ByteCounter(0);
    if serde_json::to_writer(&mut counter, line).is_ok() {
        counter.0
    } else {
        line.source.len().saturating_add(line.text.len()).saturating_add(64)
    }
}
