package com.pokanymous.accord

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class UsbTunnelProtocolTest {

    private data class DecodedFrame(
        val channel: Int,
        val flags: Int,
        val payload: ByteArray,
    )

    @Test
    fun encodeHeaderMatchesFrozenLittleEndianWireLayout() {
        val payload = byteArrayOf(0x11, 0x22, 0x33)
        val out = ByteArray(UsbTunnelProtocol.MAX_USB_CHUNK)
        val total = UsbTunnelProtocol.encodeFrame(
            channel = UsbTunnelProtocol.CHANNEL_EP,
            flags = UsbTunnelProtocol.FLAG_DATA,
            payload = payload,
            outBuf = out,
        )
        assertEquals(11, total)
        assertArrayEquals(
            byteArrayOf(
                0x41, 0x55, // "AU"
                0x03,       // EP channel
                0x02,       // FLAG_DATA
                0x03, 0x00, 0x00, 0x00, // payload_len = 3 LE
                0x11, 0x22, 0x33,
            ),
            out.copyOfRange(0, total),
        )
    }

    @Test
    fun streamIdLittleEndianRoundTripIncludingHighBit() {
        val values = intArrayOf(0, 1, 42, 0x01020304, 0x7FFFFFFF, -1, 0xDEADBEEF.toInt())
        for (v in values) {
            val encoded = UsbTunnelProtocol.encodeStreamIdPayload(v)
            assertEquals(4, encoded.size)
            assertEquals(v, UsbTunnelProtocol.decodeStreamIdPayload(encoded))
        }
        assertNull(UsbTunnelProtocol.decodeStreamIdPayload(ByteArray(0)))
        assertNull(UsbTunnelProtocol.decodeStreamIdPayload(ByteArray(3)))
        assertNull(UsbTunnelProtocol.decodeStreamIdPayload(ByteArray(5)))
    }

    @Test
    fun decodesCoalescedAndSplitFramesAcrossArbitraryBoundaries() {
        val f1 = UsbTunnelProtocol.encodeFrameToByteArray(
            UsbTunnelProtocol.CHANNEL_AGENT,
            UsbTunnelProtocol.FLAG_OPEN,
            UsbTunnelProtocol.encodeStreamIdPayload(7),
        )
        val f2Payload = ByteArray(500) { (it * 31).toByte() }
        val f2 = UsbTunnelProtocol.encodeFrameToByteArray(
            UsbTunnelProtocol.CHANNEL_STAGE,
            UsbTunnelProtocol.FLAG_DATA,
            f2Payload,
        )
        val f3 = UsbTunnelProtocol.encodeFrameToByteArray(
            UsbTunnelProtocol.CHANNEL_CONTROL,
            UsbTunnelProtocol.FLAG_PING,
            byteArrayOf(0x01, 0x02, 0x03, 0x04, 0x05),
        )
        val combined = f1 + f2 + f3

        for (chunkSize in intArrayOf(1, 3, 7, 13, 64, combined.size)) {
            val decoded = mutableListOf<DecodedFrame>()
            val parser = UsbTunnelProtocol.StreamFrameParser { ch, fl, buf, off, len ->
                decoded.add(DecodedFrame(ch, fl, buf.copyOfRange(off, off + len)))
            }
            var pos = 0
            while (pos < combined.size) {
                val n = minOf(chunkSize, combined.size - pos)
                parser.feed(combined, pos, n)
                pos += n
            }
            assertEquals("chunkSize=$chunkSize", 3, decoded.size)
            assertEquals(UsbTunnelProtocol.CHANNEL_AGENT, decoded[0].channel)
            assertEquals(UsbTunnelProtocol.FLAG_OPEN, decoded[0].flags)
            assertEquals(7, UsbTunnelProtocol.decodeStreamIdPayload(decoded[0].payload))

            assertEquals(UsbTunnelProtocol.CHANNEL_STAGE, decoded[1].channel)
            assertEquals(UsbTunnelProtocol.FLAG_DATA, decoded[1].flags)
            assertArrayEquals(f2Payload, decoded[1].payload)

            assertEquals(UsbTunnelProtocol.CHANNEL_CONTROL, decoded[2].channel)
            assertEquals(UsbTunnelProtocol.FLAG_PING, decoded[2].flags)
            assertArrayEquals(byteArrayOf(0x01, 0x02, 0x03, 0x04, 0x05), decoded[2].payload)
            assertEquals(0, parser.bufferedBytes())
            assertEquals(0L, parser.resyncBytesDropped)
        }
    }

    @Test
    fun resyncsAcrossGarbageSplitMagicAndOversizedPayloadLen() {
        val valid = UsbTunnelProtocol.encodeFrameToByteArray(
            UsbTunnelProtocol.CHANNEL_CONTROL,
            UsbTunnelProtocol.FLAG_SINK,
            byteArrayOf(0x5A, 0x5B),
        )

        val chunk1 = byteArrayOf(0x00, 0xFF.toByte(), 0x12, UsbTunnelProtocol.MAGIC_0)
        val falseHeaderRest = byteArrayOf(
            UsbTunnelProtocol.MAGIC_1,
            0x01,
            0x02,
            0xFA.toByte(), 0x3F, 0x00, 0x00, // 16378 > 16376
        )
        val chunk2 = falseHeaderRest + valid

        val decoded = mutableListOf<DecodedFrame>()
        val parser = UsbTunnelProtocol.StreamFrameParser { ch, fl, buf, off, len ->
            decoded.add(DecodedFrame(ch, fl, buf.copyOfRange(off, off + len)))
        }
        parser.feed(chunk1)
        parser.feed(chunk2)

        assertEquals(1, decoded.size)
        assertEquals(UsbTunnelProtocol.CHANNEL_CONTROL, decoded[0].channel)
        assertEquals(UsbTunnelProtocol.FLAG_SINK, decoded[0].flags)
        assertArrayEquals(byteArrayOf(0x5A, 0x5B), decoded[0].payload)
        assertTrue(parser.resyncBytesDropped > 0L)
    }

    @Test
    fun resyncsPastFalseMagicWithZeroOrUnknownFlags() {
        val valid = UsbTunnelProtocol.encodeFrameToByteArray(
            UsbTunnelProtocol.CHANNEL_CONTROL,
            UsbTunnelProtocol.FLAG_PING,
            byteArrayOf(0x42),
        )
        val zeroFlagsHeader = byteArrayOf(
            UsbTunnelProtocol.MAGIC_0, UsbTunnelProtocol.MAGIC_1,
            0x01, 0x00,
            0x00, 0x00, 0x00, 0x00,
        )
        val unknownFlagsHeader = byteArrayOf(
            UsbTunnelProtocol.MAGIC_0, UsbTunnelProtocol.MAGIC_1,
            0x01, 0xFF.toByte(),
            0x00, 0x00, 0x00, 0x00,
        )
        val combined = zeroFlagsHeader + unknownFlagsHeader + valid

        val decoded = mutableListOf<DecodedFrame>()
        val parser = UsbTunnelProtocol.StreamFrameParser { ch, fl, buf, off, len ->
            decoded.add(DecodedFrame(ch, fl, buf.copyOfRange(off, off + len)))
        }
        parser.feed(combined)

        assertEquals(1, decoded.size)
        assertEquals(UsbTunnelProtocol.CHANNEL_CONTROL, decoded[0].channel)
        assertEquals(UsbTunnelProtocol.FLAG_PING, decoded[0].flags)
        assertArrayEquals(byteArrayOf(0x42), decoded[0].payload)
        assertEquals(16L, parser.resyncBytesDropped)
    }

    @Test
    fun resyncsPastUnknownChannelAndMultiBitFlags() {
        assertFalse(UsbTunnelProtocol.isValidChannel(0x00))
        assertFalse(UsbTunnelProtocol.isValidChannel(0x99))
        assertTrue(UsbTunnelProtocol.isValidChannel(UsbTunnelProtocol.CHANNEL_AGENT))
        assertTrue(UsbTunnelProtocol.isValidChannel(UsbTunnelProtocol.CHANNEL_STAGE))
        assertTrue(UsbTunnelProtocol.isValidChannel(UsbTunnelProtocol.CHANNEL_EP))
        assertTrue(UsbTunnelProtocol.isValidChannel(UsbTunnelProtocol.CHANNEL_CONTROL))

        assertFalse(UsbTunnelProtocol.isValidFlags(0x00))
        assertFalse(UsbTunnelProtocol.isValidFlags(UsbTunnelProtocol.FLAG_OPEN or UsbTunnelProtocol.FLAG_DATA))
        assertFalse(UsbTunnelProtocol.isValidFlags(UsbTunnelProtocol.FLAG_PING or UsbTunnelProtocol.FLAG_PONG))
        assertTrue(UsbTunnelProtocol.isValidFlags(UsbTunnelProtocol.FLAG_DATA))
        assertTrue(UsbTunnelProtocol.isValidFlags(UsbTunnelProtocol.FLAG_SINK))

        val valid = UsbTunnelProtocol.encodeFrameToByteArray(
            UsbTunnelProtocol.CHANNEL_EP,
            UsbTunnelProtocol.FLAG_DATA,
            byteArrayOf(0x77, 0x88.toByte()),
        )
        val unknownChannelHeader = byteArrayOf(
            UsbTunnelProtocol.MAGIC_0, UsbTunnelProtocol.MAGIC_1,
            0x99.toByte(), UsbTunnelProtocol.FLAG_DATA.toByte(),
            0x00, 0x00, 0x00, 0x00,
        )
        val multiBitFlagsHeader = byteArrayOf(
            UsbTunnelProtocol.MAGIC_0, UsbTunnelProtocol.MAGIC_1,
            UsbTunnelProtocol.CHANNEL_AGENT.toByte(),
            (UsbTunnelProtocol.FLAG_OPEN or UsbTunnelProtocol.FLAG_DATA).toByte(),
            0x00, 0x00, 0x00, 0x00,
        )
        val combined = unknownChannelHeader + multiBitFlagsHeader + valid

        for (chunkSize in intArrayOf(1, 5, combined.size)) {
            val decoded = mutableListOf<DecodedFrame>()
            val parser = UsbTunnelProtocol.StreamFrameParser { ch, fl, buf, off, len ->
                decoded.add(DecodedFrame(ch, fl, buf.copyOfRange(off, off + len)))
            }
            var pos = 0
            while (pos < combined.size) {
                val n = minOf(chunkSize, combined.size - pos)
                parser.feed(combined, pos, n)
                pos += n
            }

            assertEquals("chunkSize=$chunkSize", 1, decoded.size)
            assertEquals(UsbTunnelProtocol.CHANNEL_EP, decoded[0].channel)
            assertEquals(UsbTunnelProtocol.FLAG_DATA, decoded[0].flags)
            assertArrayEquals(byteArrayOf(0x77, 0x88.toByte()), decoded[0].payload)
            assertEquals("chunkSize=$chunkSize", 16L, parser.resyncBytesDropped)
            assertEquals(0, parser.bufferedBytes())
        }
    }

    @Test
    fun handlesMaxPayloadBoundary16376Bytes() {
        val maxPayload = ByteArray(UsbTunnelProtocol.MAX_PAYLOAD_LEN) { (it and 0xFF).toByte() }
        val encoded = UsbTunnelProtocol.encodeFrameToByteArray(
            UsbTunnelProtocol.CHANNEL_EP,
            UsbTunnelProtocol.FLAG_DATA,
            maxPayload,
        )
        assertEquals(UsbTunnelProtocol.MAX_USB_CHUNK, encoded.size)

        val decoded = mutableListOf<DecodedFrame>()
        val parser = UsbTunnelProtocol.StreamFrameParser { ch, fl, buf, off, len ->
            decoded.add(DecodedFrame(ch, fl, buf.copyOfRange(off, off + len)))
        }
        parser.feed(encoded)
        assertEquals(1, decoded.size)
        assertEquals(UsbTunnelProtocol.MAX_PAYLOAD_LEN, decoded[0].payload.size)
        assertArrayEquals(maxPayload, decoded[0].payload)
    }

    @Test
    fun writeHeaderInPlaceMatchesEncodeFrameToByteArrayByteForByte() {
        val cases = listOf(
            Triple(UsbTunnelProtocol.CHANNEL_CONTROL, UsbTunnelProtocol.FLAG_PING, 0),
            Triple(UsbTunnelProtocol.CHANNEL_AGENT, UsbTunnelProtocol.FLAG_OPEN, 4),
            Triple(UsbTunnelProtocol.CHANNEL_STAGE, UsbTunnelProtocol.FLAG_DATA, 500),
            Triple(UsbTunnelProtocol.CHANNEL_EP, UsbTunnelProtocol.FLAG_DATA, UsbTunnelProtocol.MAX_PAYLOAD_LEN - 1),
            Triple(UsbTunnelProtocol.CHANNEL_EP, UsbTunnelProtocol.FLAG_DATA, UsbTunnelProtocol.MAX_PAYLOAD_LEN),
        )
        for ((channel, flags, len) in cases) {
            val payload = ByteArray(len) { ((it * 17 + channel) and 0xFF).toByte() }
            val expected = UsbTunnelProtocol.encodeFrameToByteArray(channel, flags, payload)

            // Offset 0 zero-copy framing (exact hot-path layout used by TCP reader)
            val pooledBuf = ByteArray(UsbTunnelProtocol.MAX_USB_CHUNK)
            System.arraycopy(payload, 0, pooledBuf, UsbTunnelProtocol.HEADER_SIZE, len)
            val totalLen = UsbTunnelProtocol.writeHeader(
                dst = pooledBuf,
                offset = 0,
                channel = channel,
                flags = flags,
                payloadLen = len,
            )
            assertEquals(expected.size, totalLen)
            assertArrayEquals(expected, pooledBuf.copyOfRange(0, totalLen))

            // Non-zero offset header stamping
            val offset = 13
            val shifted = ByteArray(offset + expected.size + 5)
            System.arraycopy(payload, 0, shifted, offset + UsbTunnelProtocol.HEADER_SIZE, len)
            val shiftedTotal = UsbTunnelProtocol.writeHeader(
                dst = shifted,
                offset = offset,
                channel = channel,
                flags = flags,
                payloadLen = len,
            )
            assertEquals(expected.size, shiftedTotal)
            assertArrayEquals(expected, shifted.copyOfRange(offset, offset + shiftedTotal))
        }
    }
}
