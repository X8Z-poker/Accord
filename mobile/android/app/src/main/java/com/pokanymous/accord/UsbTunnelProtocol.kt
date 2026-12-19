package com.pokanymous.accord

/**
 * Pure-JVM wire codec for the Accord USB AOA Raw Bulk Tunnel.
 *
 * Wire layout (8-byte little-endian header, max total frame 16,384 bytes):
 *   [0..2]  magic       = 0x41, 0x55 ("AU")
 *   [2]     channel     = u8 (0x01 Agent, 0x02 Stage, 0x03 EP, 0xFE Control)
 *   [3]     flags       = u8 (0x01 OPEN, 0x02 DATA, 0x04 CLOSE, 0x08 PING, 0x10 PONG, 0x20 SINK)
 *   [4..8]  payload_len = u32 little-endian (0..=16376)
 *   [8..]   payload     = payload_len bytes
 */
object UsbTunnelProtocol {

    const val MAGIC_0: Byte = 0x41 // 'A'
    const val MAGIC_1: Byte = 0x55 // 'U'

    const val HEADER_SIZE: Int = 8
    const val MAX_USB_CHUNK: Int = 16384
    const val MAX_PAYLOAD_LEN: Int = MAX_USB_CHUNK - HEADER_SIZE // 16376

    const val CHANNEL_AGENT: Int = 0x01
    const val CHANNEL_STAGE: Int = 0x02
    const val CHANNEL_EP: Int = 0x03
    const val CHANNEL_CONTROL: Int = 0xFE

    const val FLAG_OPEN: Int = 0x01
    const val FLAG_DATA: Int = 0x02
    const val FLAG_CLOSE: Int = 0x04
    const val FLAG_PING: Int = 0x08
    const val FLAG_PONG: Int = 0x10
    const val FLAG_SINK: Int = 0x20

    const val KNOWN_FLAGS_MASK: Int =
        FLAG_OPEN or FLAG_DATA or FLAG_CLOSE or FLAG_PING or FLAG_PONG or FLAG_SINK

    fun isValidChannel(channel: Int): Boolean =
        channel == CHANNEL_AGENT ||
            channel == CHANNEL_STAGE ||
            channel == CHANNEL_EP ||
            channel == CHANNEL_CONTROL

    fun isValidFlags(flags: Int): Boolean =
        flags != 0 && (flags and (flags - 1)) == 0 && (flags and KNOWN_FLAGS_MASK.inv()) == 0

    val EMPTY_BYTES: ByteArray = ByteArray(0)

    /**
     * Writes the 8-byte `"AU"` tunnel header into [dst] starting at [offset].
     * Returns total frame length (`HEADER_SIZE + payloadLen`).
     *
     * Enables zero-copy framing: callers can read payload bytes directly into `dst`
     * at `offset + HEADER_SIZE` and stamp the header in-place.
     */
    fun writeHeader(
        dst: ByteArray,
        offset: Int = 0,
        channel: Int,
        flags: Int,
        payloadLen: Int,
    ): Int {
        require(payloadLen in 0..MAX_PAYLOAD_LEN) {
            "Payload length $payloadLen out of range 0..$MAX_PAYLOAD_LEN"
        }
        require(offset >= 0 && offset + HEADER_SIZE <= dst.size) {
            "Header slice [$offset, ${offset + HEADER_SIZE}) out of bounds for size ${dst.size}"
        }
        dst[offset] = MAGIC_0
        dst[offset + 1] = MAGIC_1
        dst[offset + 2] = (channel and 0xFF).toByte()
        dst[offset + 3] = (flags and 0xFF).toByte()
        dst[offset + 4] = (payloadLen and 0xFF).toByte()
        dst[offset + 5] = ((payloadLen ushr 8) and 0xFF).toByte()
        dst[offset + 6] = ((payloadLen ushr 16) and 0xFF).toByte()
        dst[offset + 7] = ((payloadLen ushr 24) and 0xFF).toByte()
        return HEADER_SIZE + payloadLen
    }

    /**
     * Encodes a single tunnel frame into [outBuf] starting at index 0.
     * Returns total written bytes (`HEADER_SIZE + length`).
     */
    fun encodeFrame(
        channel: Int,
        flags: Int,
        payload: ByteArray,
        offset: Int = 0,
        length: Int = payload.size,
        outBuf: ByteArray,
    ): Int {
        require(length in 0..MAX_PAYLOAD_LEN) {
            "Payload length $length out of range 0..$MAX_PAYLOAD_LEN"
        }
        require(offset >= 0 && offset + length <= payload.size) {
            "Payload slice [$offset, ${offset + length}) out of bounds for size ${payload.size}"
        }
        val totalLen = HEADER_SIZE + length
        require(outBuf.size >= totalLen) {
            "Output buffer size ${outBuf.size} smaller than required frame size $totalLen"
        }

        writeHeader(outBuf, 0, channel, flags, length)
        if (length > 0) {
            System.arraycopy(payload, offset, outBuf, HEADER_SIZE, length)
        }
        return totalLen
    }

    /**
     * Convenience helper that allocates an exact-sized frame byte array (`<= 16384` B).
     */
    fun encodeFrameToByteArray(
        channel: Int,
        flags: Int,
        payload: ByteArray = EMPTY_BYTES,
        offset: Int = 0,
        length: Int = payload.size,
    ): ByteArray {
        val out = ByteArray(HEADER_SIZE + length)
        encodeFrame(channel, flags, payload, offset, length, out)
        return out
    }

    fun encodeStreamIdPayload(streamId: Int): ByteArray {
        return byteArrayOf(
            (streamId and 0xFF).toByte(),
            ((streamId ushr 8) and 0xFF).toByte(),
            ((streamId ushr 16) and 0xFF).toByte(),
            ((streamId ushr 24) and 0xFF).toByte(),
        )
    }

    fun decodeStreamIdPayload(payload: ByteArray, offset: Int = 0, length: Int = payload.size - offset): Int? {
        if (length != 4 || offset < 0 || offset + 4 > payload.size) return null
        return (payload[offset].toInt() and 0xFF) or
            ((payload[offset + 1].toInt() and 0xFF) shl 8) or
            ((payload[offset + 2].toInt() and 0xFF) shl 16) or
            ((payload[offset + 3].toInt() and 0xFF) shl 24)
    }

    fun readLeU32(buf: ByteArray, offset: Int): Int {
        return (buf[offset].toInt() and 0xFF) or
            ((buf[offset + 1].toInt() and 0xFF) shl 8) or
            ((buf[offset + 2].toInt() and 0xFF) shl 16) or
            ((buf[offset + 3].toInt() and 0xFF) shl 24)
    }

    /**
     * Streaming frame decoder supporting single-frame reads, coalesced multi-frame reads,
     * split reads across arbitrary chunk boundaries, and `[0x41, 0x55]` magic resync.
     */
    class StreamFrameParser(
        private val onFrame: (channel: Int, flags: Int, payloadBuf: ByteArray, payloadOffset: Int, payloadLen: Int) -> Unit,
    ) {
        private var buf = ByteArray(MAX_USB_CHUNK * 2)
        private var head = 0
        private var tail = 0

        var resyncBytesDropped: Long = 0L
            private set

        fun reset() {
            head = 0
            tail = 0
        }

        fun bufferedBytes(): Int = tail - head

        fun feed(data: ByteArray, offset: Int = 0, length: Int = data.size) {
            if (length <= 0) return
            require(offset >= 0 && offset + length <= data.size) {
                "Input slice [$offset, ${offset + length}) out of bounds for size ${data.size}"
            }

            if (head == tail) {
                var pos = offset
                val end = offset + length
                while (end - pos >= HEADER_SIZE &&
                    data[pos] == MAGIC_0 &&
                    data[pos + 1] == MAGIC_1
                ) {
                    val channel = data[pos + 2].toInt() and 0xFF
                    val flags = data[pos + 3].toInt() and 0xFF
                    val payloadLen = readLeU32(data, pos + 4)
                    if (!isValidChannel(channel) || !isValidFlags(flags) || payloadLen < 0 || payloadLen > MAX_PAYLOAD_LEN) {
                        break
                    }
                    val frameLen = HEADER_SIZE + payloadLen
                    if (end - pos < frameLen) {
                        break
                    }
                    onFrame(channel, flags, data, pos + HEADER_SIZE, payloadLen)
                    pos += frameLen
                }
                if (pos == end) {
                    return
                }
                appendToBuffer(data, pos, end - pos)
            } else {
                appendToBuffer(data, offset, length)
            }

            drainBuffer()
        }

        private fun appendToBuffer(data: ByteArray, offset: Int, length: Int) {
            val unread = tail - head
            if (buf.size - tail < length) {
                if (unread > 0 && head > 0) {
                    System.arraycopy(buf, head, buf, 0, unread)
                }
                head = 0
                tail = unread
                if (buf.size - tail < length) {
                    val newCap = maxOf(buf.size * 2, tail + length)
                    val grown = ByteArray(newCap)
                    if (unread > 0) {
                        System.arraycopy(buf, 0, grown, 0, unread)
                    }
                    buf = grown
                }
            }
            System.arraycopy(data, offset, buf, tail, length)
            tail += length
        }

        private fun drainBuffer() {
            while (true) {
                val avail = tail - head
                if (avail < 2) {
                    if (avail == 1 && buf[head] != MAGIC_0) {
                        head = 0
                        tail = 0
                        resyncBytesDropped += 1L
                    }
                    return
                }

                if (buf[head] != MAGIC_0 || buf[head + 1] != MAGIC_1) {
                    val magicIdx = findMagic(buf, head + 1, tail)
                    if (magicIdx >= 0) {
                        resyncBytesDropped += (magicIdx - head).toLong()
                        head = magicIdx
                    } else {
                        val keepLast = buf[tail - 1] == MAGIC_0
                        val dropCount = if (keepLast) avail - 1 else avail
                        resyncBytesDropped += dropCount.toLong()
                        if (keepLast) {
                            buf[0] = MAGIC_0
                            head = 0
                            tail = 1
                        } else {
                            head = 0
                            tail = 0
                        }
                        return
                    }
                }

                val remaining = tail - head
                if (remaining < HEADER_SIZE) {
                    return
                }

                val channel = buf[head + 2].toInt() and 0xFF
                val flags = buf[head + 3].toInt() and 0xFF
                val payloadLen = readLeU32(buf, head + 4)
                if (!isValidChannel(channel) || !isValidFlags(flags) || payloadLen < 0 || payloadLen > MAX_PAYLOAD_LEN) {
                    head += 1
                    resyncBytesDropped += 1L
                    continue
                }

                val frameLen = HEADER_SIZE + payloadLen
                if (remaining < frameLen) {
                    return
                }

                val payloadStart = head + HEADER_SIZE
                head += frameLen
                onFrame(channel, flags, buf, payloadStart, payloadLen)

                if (head == tail) {
                    head = 0
                    tail = 0
                    return
                }
            }
        }

        private fun findMagic(array: ByteArray, from: Int, to: Int): Int {
            var i = from
            val limit = to - 1
            while (i < limit) {
                if (array[i] == MAGIC_0 && array[i + 1] == MAGIC_1) {
                    return i
                }
                i++
            }
            return -1
        }
    }
}
