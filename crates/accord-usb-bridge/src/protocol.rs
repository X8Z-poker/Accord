//! Frozen AOA USB tunnel wire protocol framing and streaming decoder.
//!
//! Input: channel IDs, flag bits, payload slices, and arbitrary raw USB bulk read chunks.
//! Output: 8-byte little-endian `AU` tunnel frames and resynchronized decoded `TunnelFrame`s.
//! Invariants: matches Android `UsbTunnelProtocol.kt` byte-for-byte (`MAX_USB_CHUNK = 16384`,
//! `MAX_PAYLOAD_LEN = 16376`), rejects payloads exceeding `MAX_PAYLOAD_LEN`, and resyncs on
//! magic `[0x41, 0x55]` when garbage bytes precede a valid header.

use anyhow::{Result, bail};

/// AOA control request: query supported AOA protocol version (device-to-host, 2-byte LE u16).
pub const AOA_GET_PROTOCOL: u8 = 51;
/// AOA control request: send NUL-terminated identification string (host-to-device).
pub const AOA_SEND_STRING: u8 = 52;
/// AOA control request: switch device into Android Open Accessory mode (host-to-device).
pub const AOA_START: u8 = 53;

/// Frozen AOA identification strings (`index 0..=5`), sent NUL-terminated during `AOA_SEND_STRING`.
pub const AOA_STRINGS: [(u16, &str); 6] = [
    (0, "Accord"),
    (1, "AccordWorker"),
    (2, "Accord USB Bulk Worker Bridge"),
    (3, "1.0"),
    (4, "https://accord.local"),
    (5, "0001"),
];

/// Two-byte frame magic (`"AU"`).
pub const FRAME_MAGIC: [u8; 2] = [0x41, 0x55];
/// Fixed little-endian tunnel header length in bytes.
pub const HEADER_LEN: usize = 8;
/// Maximum single USB bulk transfer size (header + payload).
pub const MAX_USB_CHUNK: usize = 16_384;
/// Maximum payload length accepted by the tunnel decoder (`16384 - 8`).
pub const MAX_PAYLOAD_LEN: usize = MAX_USB_CHUNK - HEADER_LEN;
/// Maximum host-to-device bulk OUT wire transfer size (`16383 B`).
/// Not a multiple of 512 B / 1024 B USB packet sizes, avoiding spurious host OUT ZLPs
/// when `SHORT_PACKET_TERMINATE=1` is enabled.
pub const MAX_TX_WIRE_LEN: usize = MAX_USB_CHUNK - 1;
/// Maximum payload length for host-to-device TX frames (`16383 - 8 = 16375 B`).
pub const MAX_TX_PAYLOAD_LEN: usize = MAX_TX_WIRE_LEN - HEADER_LEN;
/// Target WinUSB bulk IN transfer buffer size (64 KiB, matching Android `UsbTxBatcher`).
pub const MAX_RX_USB_TRANSFER: usize = 65_536;
/// USB 2.0 High-Speed bulk endpoint maximum packet size (512 B).
pub const USB_HIGH_SPEED_PACKET_LEN: usize = 512;
/// Fixed 8-byte zero-payload `CH_CONTROL / FLAG_SINK` frame appended when a wire batch
/// lands on an exact 512 B USB packet boundary so bulk transfers always end with a short packet.
pub const SHORT_PACKET_PAD_FRAME: [u8; HEADER_LEN] = [
    FRAME_MAGIC[0],
    FRAME_MAGIC[1],
    CH_CONTROL,
    FLAG_SINK,
    0,
    0,
    0,
    0,
];

/// Channel ID for the Agent RPC service (default local TCP `:30550`).
pub const CH_AGENT: u8 = 0x01;
/// Channel ID for the Stage worker service (default local TCP `:30551`).
pub const CH_STAGE: u8 = 0x02;
/// Channel ID for the Expert Parallel worker service (default local TCP `:30552`).
pub const CH_EP: u8 = 0x03;
/// Channel ID for control frames (`PING`, `PONG`, `SINK`).
pub const CH_CONTROL: u8 = 0xFE;

/// Default local TCP port for Agent RPC (`CH_AGENT`).
pub const DEFAULT_AGENT_PORT: u16 = 30_550;
/// Default local TCP port for Stage worker (`CH_STAGE`).
pub const DEFAULT_STAGE_PORT: u16 = 30_551;
/// Default local TCP port for EP worker (`CH_EP`).
pub const DEFAULT_EP_PORT: u16 = 30_552;

/// Open a logical TCP stream on a channel (`payload = 4B stream_id LE`).
pub const FLAG_OPEN: u8 = 0x01;
/// Carry `1..=16376` raw TCP stream bytes on a channel.
pub const FLAG_DATA: u8 = 0x02;
/// Close a logical TCP stream (`payload = 0B` wildcard or `4B stream_id LE`).
pub const FLAG_CLOSE: u8 = 0x04;
/// Echo request on `CH_CONTROL`; receiver replies `FLAG_PONG` with identical payload.
pub const FLAG_PING: u8 = 0x08;
/// Echo reply on `CH_CONTROL` with identical payload to the matching `FLAG_PING`.
pub const FLAG_PONG: u8 = 0x10;
/// Unidirectional throughput sink on `CH_CONTROL`; receiver discards payload immediately.
pub const FLAG_SINK: u8 = 0x20;

const KNOWN_FLAGS_MASK: u8 =
    FLAG_OPEN | FLAG_DATA | FLAG_CLOSE | FLAG_PING | FLAG_PONG | FLAG_SINK;

/// Decoded 8-byte tunnel header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub channel: u8,
    pub flags: u8,
    pub payload_len: u32,
}

/// Complete tunnel frame (header fields + owned payload).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TunnelFrame {
    pub channel: u8,
    pub flags: u8,
    pub payload: Vec<u8>,
}

impl TunnelFrame {
    /// Construct a `FLAG_OPEN` frame carrying a 4-byte little-endian `stream_id`.
    pub fn open(channel: u8, stream_id: u32) -> Self {
        Self {
            channel,
            flags: FLAG_OPEN,
            payload: stream_id.to_le_bytes().to_vec(),
        }
    }

    /// Construct a `FLAG_DATA` frame carrying raw stream bytes.
    pub fn data(channel: u8, payload: Vec<u8>) -> Self {
        Self {
            channel,
            flags: FLAG_DATA,
            payload,
        }
    }

    /// Construct a `FLAG_CLOSE` frame carrying an optional 4-byte little-endian `stream_id`.
    pub fn close(channel: u8, stream_id: Option<u32>) -> Self {
        let payload = match stream_id {
            Some(id) => id.to_le_bytes().to_vec(),
            None => Vec::new(),
        };
        Self {
            channel,
            flags: FLAG_CLOSE,
            payload,
        }
    }

    /// Construct a `FLAG_PING` frame on `CH_CONTROL`.
    pub fn ping(payload: Vec<u8>) -> Self {
        Self {
            channel: CH_CONTROL,
            flags: FLAG_PING,
            payload,
        }
    }

    /// Construct a `FLAG_PONG` frame on `CH_CONTROL`.
    pub fn pong(payload: Vec<u8>) -> Self {
        Self {
            channel: CH_CONTROL,
            flags: FLAG_PONG,
            payload,
        }
    }

    /// Construct a `FLAG_SINK` frame on `CH_CONTROL`.
    pub fn sink(payload: Vec<u8>) -> Self {
        Self {
            channel: CH_CONTROL,
            flags: FLAG_SINK,
            payload,
        }
    }

    /// Extract a 4-byte little-endian `stream_id` if the payload is exactly 4 bytes.
    pub fn stream_id_le(&self) -> Option<u32> {
        if self.payload.len() == 4 {
            Some(u32::from_le_bytes([
                self.payload[0],
                self.payload[1],
                self.payload[2],
                self.payload[3],
            ]))
        } else {
            None
        }
    }
}

/// Encode a single header + payload directly into `out` (appending `8 + payload.len()` bytes).
pub fn encode_frame_into(
    channel: u8,
    flags: u8,
    payload: &[u8],
    out: &mut Vec<u8>,
) -> Result<()> {
    if payload.len() > MAX_PAYLOAD_LEN {
        bail!(
            "tunnel payload length {} exceeds MAX_PAYLOAD_LEN ({})",
            payload.len(),
            MAX_PAYLOAD_LEN
        );
    }
    let len_u32 = payload.len() as u32;
    out.reserve(HEADER_LEN + payload.len());
    out.extend_from_slice(&FRAME_MAGIC);
    out.push(channel);
    out.push(flags);
    out.extend_from_slice(&len_u32.to_le_bytes());
    out.extend_from_slice(payload);
    Ok(())
}

/// Append an 8-byte zero-payload `CH_CONTROL / FLAG_SINK` frame whenever `wire_buf` lands on a
/// 512 B USB packet multiple, guaranteeing short-packet termination without stalling `WinUsb_ReadPipe`
/// or emitting spurious host-OUT ZLPs. Returns `true` if padding was appended.
pub fn append_short_packet_pad_if_needed(wire_buf: &mut Vec<u8>) -> bool {
    if !wire_buf.is_empty() && wire_buf.len().is_multiple_of(USB_HIGH_SPEED_PACKET_LEN) {
        wire_buf.extend_from_slice(&SHORT_PACKET_PAD_FRAME);
        true
    } else {
        false
    }
}

/// Encode a `TunnelFrame` into a newly allocated wire buffer.
pub fn encode_frame(frame: &TunnelFrame) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(HEADER_LEN + frame.payload.len());
    encode_frame_into(frame.channel, frame.flags, &frame.payload, &mut buf)?;
    Ok(buf)
}

/// Returns `true` if `ch` is one of the frozen AOA tunnel channel IDs.
pub fn is_valid_channel(ch: u8) -> bool {
    matches!(ch, CH_AGENT | CH_STAGE | CH_EP | CH_CONTROL)
}

/// Decode and validate an 8-byte tunnel header.
pub fn decode_header(raw: &[u8; HEADER_LEN]) -> Result<FrameHeader> {
    if raw[0] != FRAME_MAGIC[0] || raw[1] != FRAME_MAGIC[1] {
        bail!("invalid tunnel magic: [{:#04x}, {:#04x}]", raw[0], raw[1]);
    }
    let channel = raw[2];
    if !is_valid_channel(channel) {
        bail!("invalid tunnel channel: {channel:#04x}");
    }
    let flags = raw[3];
    if flags.count_ones() != 1 || (flags & !KNOWN_FLAGS_MASK) != 0 {
        bail!("invalid tunnel flags: {flags:#04x}");
    }
    let payload_len = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if (payload_len as usize) > MAX_PAYLOAD_LEN {
        bail!(
            "tunnel payload length {} exceeds MAX_PAYLOAD_LEN ({})",
            payload_len,
            MAX_PAYLOAD_LEN
        );
    }
    Ok(FrameHeader {
        channel,
        flags,
        payload_len,
    })
}

/// Streaming decoder handling partial reads, coalesced frames, and magic resynchronization.
#[derive(Debug, Default)]
pub struct StreamDecoder {
    buf: Vec<u8>,
    pos: usize,
    resync_discarded_bytes: u64,
    invalid_headers: u64,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self {
            buf: Vec::with_capacity(MAX_USB_CHUNK * 2),
            pos: 0,
            resync_discarded_bytes: 0,
            invalid_headers: 0,
        }
    }

    /// Append newly received USB bulk bytes.
    pub fn push(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        if self.pos == self.buf.len() {
            self.buf.clear();
            self.pos = 0;
        } else if self.pos >= MAX_USB_CHUNK {
            self.compact();
        }
        self.buf.extend_from_slice(bytes);
    }

    /// Total garbage bytes discarded during magic resynchronization.
    pub fn resync_discarded_bytes(&self) -> u64 {
        self.resync_discarded_bytes
    }

    /// Total candidate magic headers rejected due to invalid length or flags.
    pub fn invalid_headers(&self) -> u64 {
        self.invalid_headers
    }

    /// Remaining unparsed buffered bytes.
    pub fn buffered_len(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    /// Streaming zero-copy decode: when the internal residual buffer is empty, invokes `on_frame`
    /// directly on borrowed slices of `bytes` without copying into `self.buf`. Any trailing
    /// partial frame or resync noise falls back to the internal buffer seamlessly.
    pub fn feed_with<F>(&mut self, bytes: &[u8], mut on_frame: F)
    where
        F: FnMut(u8, u8, &[u8]),
    {
        if bytes.is_empty() {
            return;
        }
        if self.pos == self.buf.len() {
            self.buf.clear();
            self.pos = 0;
            let mut off = 0;
            while bytes.len() - off >= HEADER_LEN {
                if bytes[off] != FRAME_MAGIC[0] || bytes[off + 1] != FRAME_MAGIC[1] {
                    break;
                }
                let hdr_bytes: [u8; HEADER_LEN] = bytes[off..off + HEADER_LEN].try_into().unwrap();
                let Ok(hdr) = decode_header(&hdr_bytes) else {
                    break;
                };
                let total_len = HEADER_LEN + (hdr.payload_len as usize);
                if bytes.len() - off < total_len {
                    break;
                }
                on_frame(hdr.channel, hdr.flags, &bytes[off + HEADER_LEN..off + total_len]);
                off += total_len;
            }
            if off == bytes.len() {
                return;
            }
            self.buf.extend_from_slice(&bytes[off..]);
        } else {
            self.push(bytes);
        }
        self.drain_buffered_with(&mut on_frame);
    }

    fn drain_buffered_with<F>(&mut self, on_frame: &mut F)
    where
        F: FnMut(u8, u8, &[u8]),
    {
        while let Some((ch, flags, start, end)) = self.next_frame_range() {
            on_frame(ch, flags, &self.buf[start..end]);
            self.pos = end;
            self.compact_if_empty();
        }
    }

    /// Attempt to decode the next complete frame from the internal buffer.
    pub fn next_frame(&mut self) -> Option<TunnelFrame> {
        let (channel, flags, start, end) = self.next_frame_range()?;
        let payload = self.buf[start..end].to_vec();
        self.pos = end;
        self.compact_if_empty();
        Some(TunnelFrame {
            channel,
            flags,
            payload,
        })
    }

    fn next_frame_range(&mut self) -> Option<(u8, u8, usize, usize)> {
        loop {
            let slice = &self.buf[self.pos..];
            if slice.len() < 2 {
                if slice.len() == 1 && slice[0] != FRAME_MAGIC[0] {
                    self.pos += 1;
                    self.resync_discarded_bytes += 1;
                    self.compact_if_empty();
                }
                return None;
            }

            if slice[0] != FRAME_MAGIC[0] || slice[1] != FRAME_MAGIC[1] {
                if let Some(rel) = find_magic(slice) {
                    self.pos += rel;
                    self.resync_discarded_bytes += rel as u64;
                } else {
                    let keep = usize::from(*slice.last().unwrap_or(&0) == FRAME_MAGIC[0]);
                    let discard = slice.len() - keep;
                    self.pos += discard;
                    self.resync_discarded_bytes += discard as u64;
                    self.compact();
                    return None;
                }
            }

            let aligned = &self.buf[self.pos..];
            if aligned.len() < HEADER_LEN {
                return None;
            }

            let hdr_bytes: [u8; HEADER_LEN] = aligned[..HEADER_LEN].try_into().ok()?;
            let hdr = match decode_header(&hdr_bytes) {
                Ok(h) => h,
                Err(_) => {
                    // False magic inside garbage stream; advance by 1 byte and keep resyncing.
                    self.pos += 1;
                    self.resync_discarded_bytes += 1;
                    self.invalid_headers += 1;
                    continue;
                }
            };

            let total_len = HEADER_LEN + (hdr.payload_len as usize);
            if aligned.len() < total_len {
                return None;
            }

            let start = self.pos + HEADER_LEN;
            let end = self.pos + total_len;
            return Some((hdr.channel, hdr.flags, start, end));
        }
    }

    fn compact(&mut self) {
        if self.pos > 0 {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
    }

    fn compact_if_empty(&mut self) {
        if self.pos == self.buf.len() {
            self.buf.clear();
            self.pos = 0;
        }
    }
}

fn find_magic(slice: &[u8]) -> Option<usize> {
    slice
        .windows(2)
        .position(|w| w[0] == FRAME_MAGIC[0] && w[1] == FRAME_MAGIC[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_all_frame_types() {
        let frames = vec![
            TunnelFrame::open(CH_EP, 42),
            TunnelFrame::data(CH_EP, b"hello accord".to_vec()),
            TunnelFrame::close(CH_EP, Some(42)),
            TunnelFrame::close(CH_STAGE, None),
            TunnelFrame::ping(vec![0xAB; 64]),
            TunnelFrame::pong(vec![0xCD; 128]),
            TunnelFrame::sink(vec![0xEF; MAX_PAYLOAD_LEN]),
        ];

        for frame in frames {
            let wire = encode_frame(&frame).expect("encode should succeed");
            assert!(wire.len() <= MAX_USB_CHUNK);
            assert_eq!(&wire[0..2], b"AU");
            assert_eq!(wire[2], frame.channel);
            assert_eq!(wire[3], frame.flags);
            let len = u32::from_le_bytes(wire[4..8].try_into().unwrap()) as usize;
            assert_eq!(len, frame.payload.len());

            let mut dec = StreamDecoder::new();
            dec.push(&wire);
            let decoded = dec.next_frame().expect("frame should decode");
            assert_eq!(decoded, frame);
            assert!(dec.next_frame().is_none());
            assert_eq!(dec.resync_discarded_bytes(), 0);
        }
    }

    #[test]
    fn rejects_payload_over_max_len() {
        let oversized = vec![0u8; MAX_PAYLOAD_LEN + 1];
        assert!(encode_frame(&TunnelFrame::data(CH_EP, oversized)).is_err());

        let mut bad_hdr = [0u8; HEADER_LEN];
        bad_hdr[0..2].copy_from_slice(&FRAME_MAGIC);
        bad_hdr[2] = CH_EP;
        bad_hdr[3] = FLAG_DATA;
        bad_hdr[4..8].copy_from_slice(&((MAX_PAYLOAD_LEN as u32) + 1).to_le_bytes());
        assert!(decode_header(&bad_hdr).is_err());
    }

    #[test]
    fn handles_coalesced_and_split_reads_across_16k_boundaries() {
        let f1 = TunnelFrame::data(CH_EP, (0..10_000).map(|i| (i % 251) as u8).collect());
        let f2 = TunnelFrame::data(CH_STAGE, (0..12_000).map(|i| ((i * 7) % 253) as u8).collect());
        let f3 = TunnelFrame::ping(vec![1, 2, 3, 4, 5]);

        let mut stream = Vec::new();
        stream.extend(encode_frame(&f1).unwrap());
        stream.extend(encode_frame(&f2).unwrap());
        stream.extend(encode_frame(&f3).unwrap());

        let mut dec = StreamDecoder::new();
        let mut out = Vec::new();
        // Feed in awkward chunk sizes crossing the 16 KiB boundary and magic boundary.
        let chunk_sizes = [1, 1, 5, 16_384, 3, 4096, 100_000];
        let mut off = 0;
        let mut ci = 0;
        while off < stream.len() {
            let take = chunk_sizes[ci % chunk_sizes.len()].min(stream.len() - off);
            dec.push(&stream[off..off + take]);
            while let Some(fr) = dec.next_frame() {
                out.push(fr);
            }
            off += take;
            ci += 1;
        }
        assert_eq!(out, vec![f1, f2, f3]);
        assert_eq!(dec.buffered_len(), 0);
    }

    #[test]
    fn resyncs_over_garbage_and_false_magic_invalid_length() {
        let valid = TunnelFrame::pong(b"ok-after-noise".to_vec());
        let mut wire = Vec::new();
        // Leading noise ending in 0x41 (half magic) followed by a false magic with len > 16376.
        wire.extend_from_slice(&[0x00, 0xFF, 0x12, 0x41]);
        wire.extend_from_slice(&FRAME_MAGIC);
        wire.push(CH_EP);
        wire.push(FLAG_DATA);
        wire.extend_from_slice(&(99_999u32).to_le_bytes());
        wire.extend_from_slice(b"junk");
        wire.extend(encode_frame(&valid).unwrap());

        let mut dec = StreamDecoder::new();
        // Split right after the standalone 0x41 byte to exercise partial-magic retention.
        dec.push(&wire[..4]);
        assert!(dec.next_frame().is_none());
        dec.push(&wire[4..]);
        let got = dec.next_frame().expect("should resync to valid frame");
        assert_eq!(got, valid);
        assert!(dec.invalid_headers() >= 1);
        assert!(dec.resync_discarded_bytes() >= 16);
    }

    #[test]
    fn rejects_invalid_channel_and_multi_bit_flags_during_resync() {
        assert!(is_valid_channel(CH_AGENT));
        assert!(is_valid_channel(CH_STAGE));
        assert!(is_valid_channel(CH_EP));
        assert!(is_valid_channel(CH_CONTROL));
        assert!(!is_valid_channel(0x00));
        assert!(!is_valid_channel(0x04));
        assert!(!is_valid_channel(0xFF));

        // Invalid channel (0x77) with otherwise valid magic/flags/len must be rejected.
        let bad_ch = [FRAME_MAGIC[0], FRAME_MAGIC[1], 0x77, FLAG_DATA, 4, 0, 0, 0];
        assert!(decode_header(&bad_ch).is_err());

        // Multi-bit flag combination (FLAG_OPEN | FLAG_DATA = 0x03) must be rejected.
        let bad_multi = [
            FRAME_MAGIC[0],
            FRAME_MAGIC[1],
            CH_EP,
            FLAG_OPEN | FLAG_DATA,
            4,
            0,
            0,
            0,
        ];
        assert!(decode_header(&bad_multi).is_err());

        // Unknown single high bit (0x80) and zero flags (0x00) must be rejected.
        let bad_high = [FRAME_MAGIC[0], FRAME_MAGIC[1], CH_EP, 0x80, 0, 0, 0, 0];
        let bad_zero = [FRAME_MAGIC[0], FRAME_MAGIC[1], CH_EP, 0x00, 0, 0, 0, 0];
        assert!(decode_header(&bad_high).is_err());
        assert!(decode_header(&bad_zero).is_err());

        // StreamDecoder must skip false headers with invalid channel or multi-bit flags and resync.
        let valid = TunnelFrame::data(CH_STAGE, b"clean-frame".to_vec());
        let mut wire = Vec::new();
        wire.extend_from_slice(&bad_ch);
        wire.extend_from_slice(&bad_multi);
        wire.extend_from_slice(&bad_high);
        wire.extend(encode_frame(&valid).unwrap());

        let mut dec = StreamDecoder::new();
        dec.push(&wire);
        let got = dec.next_frame().expect("should resync past bad channel/flags");
        assert_eq!(got, valid);
        assert_eq!(dec.invalid_headers(), 3);
        assert!(dec.next_frame().is_none());
    }
}
