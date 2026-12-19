package com.pokanymous.accord

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.net.Socket
import java.util.concurrent.ArrayBlockingQueue

class UsbTxBatcherAndPoolTest {

    private class RecordingOutputStream(
        private val failOnCall: Int = -1,
    ) : OutputStream() {
        val writes = mutableListOf<ByteArray>()

        override fun write(b: Int) {
            write(byteArrayOf(b.toByte()), 0, 1)
        }

        override fun write(b: ByteArray, off: Int, len: Int) {
            if (failOnCall >= 0 && writes.size == failOnCall) {
                throw IOException("simulated USB write error")
            }
            writes.add(b.copyOfRange(off, off + len))
        }
    }

    private data class DecodedFrame(
        val channel: Int,
        val flags: Int,
        val payload: ByteArray,
    )

    private fun makePooledDataFrame(
        pool: BoundedByteArrayPool,
        channel: Int,
        payloadLen: Int,
        seed: Int,
    ): Pair<PooledFrame, ByteArray> {
        val buf = pool.borrow()
        val payload = ByteArray(payloadLen) { ((it * 13 + seed) and 0xFF).toByte() }
        System.arraycopy(payload, 0, buf, UsbTunnelProtocol.HEADER_SIZE, payloadLen)
        val totalLen = UsbTunnelProtocol.writeHeader(
            dst = buf,
            offset = 0,
            channel = channel,
            flags = UsbTunnelProtocol.FLAG_DATA,
            payloadLen = payloadLen,
        )
        return PooledFrame(buf, totalLen, pooled = true, pool = pool) to payload
    }

    @Test
    fun singleFrameWritesImmediatelyWithoutCoalescingStall() {
        val pool = BoundedByteArrayPool(UsbTunnelProtocol.MAX_USB_CHUNK, maxPooled = 8)
        val queue = ArrayBlockingQueue<PooledFrame>(16)
        val batcher = UsbTxBatcher()
        val out = RecordingOutputStream()

        val (frame, payload) = makePooledDataFrame(pool, UsbTunnelProtocol.CHANNEL_AGENT, 256, seed = 7)
        val expected = UsbTunnelProtocol.encodeFrameToByteArray(
            UsbTunnelProtocol.CHANNEL_AGENT,
            UsbTunnelProtocol.FLAG_DATA,
            payload,
        )
        queue.put(frame)

        val written = batcher.writeNextBatch(queue, out)
        assertEquals(expected.size, written)
        assertEquals(1, out.writes.size)
        assertArrayEquals(expected, out.writes[0])
        assertFalse(batcher.hasPendingFrame())
        assertTrue(frame.isReleased())
        assertEquals(1, pool.availableCount())
    }

    @Test
    fun batchesFourFullFramesInto65532BytesAndPreservesPendingFrameOrder() {
        val pool = BoundedByteArrayPool(UsbTunnelProtocol.MAX_USB_CHUNK, maxPooled = 16)
        val queue = ArrayBlockingQueue<PooledFrame>(16)
        val batcher = UsbTxBatcher()
        val out = RecordingOutputStream()

        val maxTxPayload = UsbTunnelProtocol.MAX_PAYLOAD_LEN - 1 // 16,375 B (wire 16,383 B)
        val framesAndPayloads = (0 until 5).map { idx ->
            makePooledDataFrame(pool, UsbTunnelProtocol.CHANNEL_EP, maxTxPayload, seed = idx + 1)
        }
        for ((frame, _) in framesAndPayloads) {
            queue.put(frame)
        }

        // First batch: 4 * 16,383 = 65,532 B <= 65,535 B; 5th frame saved as pendingFrame.
        val firstWritten = batcher.writeNextBatch(queue, out)
        assertEquals(4 * 16_383, firstWritten)
        assertTrue(firstWritten <= UsbTxBatcher.DEFAULT_MAX_TX_BATCH_BYTES)
        assertEquals(1, out.writes.size)
        assertEquals(65_532, out.writes[0].size)
        assertTrue(batcher.hasPendingFrame())
        assertEquals(0, queue.size)

        // First 4 pooled buffers released immediately; 5th (pending) is still held.
        for (i in 0 until 4) {
            assertTrue("frame $i should be released", framesAndPayloads[i].first.isReleased())
        }
        assertFalse("pending frame 4 must not be released early", framesAndPayloads[4].first.isReleased())
        assertEquals(4, pool.availableCount())

        // Enqueue a 6th frame (reusing one of the 4 returned pooled buffers) and flush next batch:
        // pending frame 4 must precede frame 5.
        val (frame5, payload5) = makePooledDataFrame(pool, UsbTunnelProtocol.CHANNEL_STAGE, 1_024, seed = 99)
        assertEquals("6th frame should reuse a pooled buffer", 3, pool.availableCount())
        queue.put(frame5)

        val secondWritten = batcher.writeNextBatch(queue, out)
        assertEquals(16_383 + (UsbTunnelProtocol.HEADER_SIZE + 1_024), secondWritten)
        assertEquals(2, out.writes.size)
        assertFalse(batcher.hasPendingFrame())
        assertTrue(framesAndPayloads[4].first.isReleased())
        assertTrue(frame5.isReleased())
        assertEquals(5, pool.availableCount())

        // Verify exact FIFO byte stream order across both USB writes via StreamFrameParser.
        val decoded = mutableListOf<DecodedFrame>()
        val parser = UsbTunnelProtocol.StreamFrameParser { ch, fl, buf, off, len ->
            decoded.add(DecodedFrame(ch, fl, buf.copyOfRange(off, off + len)))
        }
        for (usbWrite in out.writes) {
            // Simulate host reading in 16,384-byte USB bulk chunks.
            var pos = 0
            while (pos < usbWrite.size) {
                val n = minOf(UsbTunnelProtocol.MAX_USB_CHUNK, usbWrite.size - pos)
                parser.feed(usbWrite, pos, n)
                pos += n
            }
        }

        assertEquals(6, decoded.size)
        assertEquals(0L, parser.resyncBytesDropped)
        assertEquals(0, parser.bufferedBytes())
        for (i in 0 until 5) {
            assertEquals(UsbTunnelProtocol.CHANNEL_EP, decoded[i].channel)
            assertEquals(UsbTunnelProtocol.FLAG_DATA, decoded[i].flags)
            assertArrayEquals("frame $i payload mismatch", framesAndPayloads[i].second, decoded[i].payload)
        }
        assertEquals(UsbTunnelProtocol.CHANNEL_STAGE, decoded[5].channel)
        assertEquals(UsbTunnelProtocol.FLAG_DATA, decoded[5].flags)
        assertArrayEquals(payload5, decoded[5].payload)
    }

    @Test
    fun respectsExact65535ByteBatchCapAndSplitsAt65536Bytes() {
        val pool = BoundedByteArrayPool(UsbTunnelProtocol.MAX_USB_CHUNK, maxPooled = 16)
        val queue = ArrayBlockingQueue<PooledFrame>(16)
        val batcher = UsbTxBatcher()
        val out = RecordingOutputStream()

        // 4 * 16,383 = 65,532 B; adding a 3-byte? Minimum frame is 8 B header.
        // Build 3 * 16,383 (= 49,149 B) + 1 * 16,386? No, max frame is 16,383 B.
        // Build 4 frames of wire sizes: 16,383 + 16,383 + 16,383 + 16,386? Keep each <= 16,383:
        // 3 * 16,383 (49,149) + 16,378 (65,527) + 8 (empty frame) = exact 65,535 B!
        val sizes = intArrayOf(16_375, 16_375, 16_375, 16_370, 0) // wire: 16383*3 + 16378 + 8 = 65,535
        for ((idx, payloadLen) in sizes.withIndex()) {
            val (frame, _) = makePooledDataFrame(pool, UsbTunnelProtocol.CHANNEL_EP, payloadLen, seed = idx)
            queue.put(frame)
        }
        // Plus one more 8-byte frame that would push total to 65,543 > 65,535.
        val (overflowFrame, _) = makePooledDataFrame(pool, UsbTunnelProtocol.CHANNEL_AGENT, 0, seed = 42)
        queue.put(overflowFrame)

        val w1 = batcher.writeNextBatch(queue, out)
        assertEquals(65_535, w1)
        // Batch hit exact maxBatchBytes (65,535), so overflowFrame stays in queue untouched.
        assertFalse(batcher.hasPendingFrame())
        assertEquals(1, queue.size)
        assertFalse(overflowFrame.isReleased())

        val w2 = batcher.writeNextBatch(queue, out)
        assertEquals(8, w2)
        assertFalse(batcher.hasPendingFrame())
        assertEquals(0, queue.size)
        assertTrue(overflowFrame.isReleased())
        assertEquals(6, pool.availableCount())

        // Exact 65,536 B total across 5 frames must split so the write stays strictly < 65,536 B.
        pool.clear()
        val exact64kSizes = intArrayOf(16_375, 16_375, 16_375, 16_371, 0) // wire: 49149 + 16379 + 8 = 65,536
        for ((idx, payloadLen) in exact64kSizes.withIndex()) {
            val (frame, _) = makePooledDataFrame(pool, UsbTunnelProtocol.CHANNEL_EP, payloadLen, seed = idx + 10)
            queue.put(frame)
        }
        val w3 = batcher.writeNextBatch(queue, out)
        assertEquals(65_528, w3)
        assertTrue(w3 < 65_536)
        assertTrue(batcher.hasPendingFrame())

        val w4 = batcher.writeNextBatch(queue, out)
        assertEquals(8, w4)
        assertFalse(batcher.hasPendingFrame())
        assertEquals(5, pool.availableCount())
    }

    @Test
    fun boundedPoolNeverBlocksHandlesOverflowAndPreventsDoubleReturn() {
        val pool = BoundedByteArrayPool(bufferSize = UsbTunnelProtocol.MAX_USB_CHUNK, maxPooled = 3)
        assertEquals(0, pool.availableCount())

        // Borrow 5 buffers from empty pool -> never blocks, allocates distinct 16 KiB buffers.
        val borrowed = List(5) { pool.borrow() }
        for (buf in borrowed) {
            assertEquals(UsbTunnelProtocol.MAX_USB_CHUNK, buf.size)
        }
        for (i in borrowed.indices) {
            for (j in i + 1 until borrowed.size) {
                assertNotSame(borrowed[i], borrowed[j])
            }
        }

        // Wrong-sized buffer is rejected cleanly.
        assertFalse(pool.release(ByteArray(128)))
        assertEquals(0, pool.availableCount())

        // Release all 5: first 3 stored, extra 2 safely dropped without blocking.
        assertTrue(pool.release(borrowed[0]))
        assertTrue(pool.release(borrowed[1]))
        assertTrue(pool.release(borrowed[2]))
        assertFalse(pool.release(borrowed[3]))
        assertFalse(pool.release(borrowed[4]))
        assertEquals(3, pool.availableCount())

        // Double-release on PooledFrame & PooledChunk returns buffer at most once (no aliasing!).
        pool.clear()
        val bufA = pool.borrow()
        val frame = PooledFrame(bufA, 16, pooled = true, pool = pool)
        assertTrue(frame.release())
        assertFalse(frame.release())
        assertEquals(1, pool.availableCount())

        val firstBorrow = pool.borrow()
        val secondBorrow = pool.borrow()
        assertSame(bufA, firstBorrow)
        assertNotSame(firstBorrow, secondBorrow)

        pool.clear()
        val bufB = pool.borrow()
        val chunk = PooledChunk(bufB, 32, pooled = true, pool = pool)
        assertTrue(chunk.release())
        assertFalse(chunk.release())
        assertEquals(1, pool.availableCount())

        // Non-pooled items are no-ops on release.
        val nonPooled = PooledFrame(ByteArray(8), 8, pooled = false)
        assertFalse(nonPooled.release())
        assertEquals(1, pool.availableCount())
    }

    @Test
    fun errorAndDrainPathsReleasePendingAndQueuedBuffersWithoutLeaks() {
        val pool = BoundedByteArrayPool(UsbTunnelProtocol.MAX_USB_CHUNK, maxPooled = 16)
        val queue = ArrayBlockingQueue<PooledFrame>(16)
        val batcher = UsbTxBatcher()
        val failingOut = RecordingOutputStream(failOnCall = 0)

        val frames = (0 until 5).map { idx ->
            makePooledDataFrame(pool, UsbTunnelProtocol.CHANNEL_EP, 16_375, seed = idx).first
        }
        frames.forEach { queue.put(it) }

        var threw = false
        try {
            batcher.writeNextBatch(queue, failingOut)
        } catch (_: IOException) {
            threw = true
        }
        assertTrue(threw)
        assertTrue(batcher.hasPendingFrame())
        // 4 consumed frames already released before write(); 5th is held as pendingFrame.
        assertEquals(4, pool.availableCount())

        batcher.releasePending()
        assertFalse(batcher.hasPendingFrame())
        assertTrue(frames[4].isReleased())
        assertEquals(5, pool.availableCount())

        // Drain helpers safely release queued frames and chunks.
        pool.clear()
        val qFrames = ArrayBlockingQueue<PooledFrame>(8)
        repeat(3) { qFrames.put(PooledFrame(pool.borrow(), 16, pooled = true, pool = pool)) }
        drainAndReleaseFrames(qFrames)
        assertEquals(0, qFrames.size)
        assertEquals(3, pool.availableCount())

        pool.clear()
        val qChunks = ArrayBlockingQueue<PooledChunk>(8)
        repeat(4) { qChunks.put(PooledChunk(pool.borrow(), 16, pooled = true, pool = pool)) }
        qChunks.put(PooledChunk(UsbTunnelProtocol.EMPTY_BYTES, 0, pooled = false))
        drainAndReleaseChunks(qChunks)
        assertEquals(0, qChunks.size)
        assertEquals(4, pool.availableCount())
    }

    @Test
    fun threadPriorityBoostAndLoopbackSocketConfigAreJvmSafe() {
        val originalPriority = Thread.currentThread().priority
        try {
            boostUsbThreadPriority()
            assertEquals(Thread.MAX_PRIORITY, Thread.currentThread().priority)
        } finally {
            Thread.currentThread().priority = originalPriority
        }

        Socket().use { socket ->
            configureLoopbackSocket(socket)
            assertTrue(socket.tcpNoDelay)
            assertTrue(socket.sendBufferSize > 0)
            assertTrue(socket.receiveBufferSize > 0)
        }
    }

    @Test
    fun defaultBufferPoolCapacitySupportsLargePrefillWithoutThrashing() {
        assertEquals(512, DEFAULT_BUFFER_POOL_CAPACITY)
        val pool = BoundedByteArrayPool(
            bufferSize = UsbTunnelProtocol.MAX_USB_CHUNK,
            maxPooled = DEFAULT_BUFFER_POOL_CAPACITY,
        )
        // A 1 MiB Prefill RPC spans 65 * 16 KiB chunks; 512 slots holds them all with room to spare.
        val borrowed = List(128) { pool.borrow() }
        for (buf in borrowed) {
            assertTrue(pool.release(buf))
        }
        assertEquals(128, pool.availableCount())
    }

    @Test
    fun usbTxBatcherPads512ByteMultiplesWithEmptySinkFrameOnSingleAndCoalescedWrites() {
        val pool = BoundedByteArrayPool(UsbTunnelProtocol.MAX_USB_CHUNK, maxPooled = 32)
        val queue = ArrayBlockingQueue<PooledFrame>(32)
        val batcher = UsbTxBatcher()
        val out = RecordingOutputStream()

        // 1. Single-frame exact multiples of 512 B: 512, 4096, 8192, 16384 wire bytes.
        val singleWireSizes = intArrayOf(512, 4_096, 8_192, 16_384)
        for ((idx, wireLen) in singleWireSizes.withIndex()) {
            val payloadLen = wireLen - UsbTunnelProtocol.HEADER_SIZE
            val (frame, expectedPayload) = makePooledDataFrame(pool, UsbTunnelProtocol.CHANNEL_EP, payloadLen, seed = idx + 1)
            queue.put(frame)

            val written = batcher.writeNextBatch(queue, out)
            assertEquals("wireLen=$wireLen must append 8 B SINK pad", wireLen + 8, written)
            assertTrue(written % USB_HS_PACKET_SIZE != 0)
            assertEquals(written, out.writes.last().size)
            assertTrue(frame.isReleased())

            val decoded = mutableListOf<DecodedFrame>()
            val parser = UsbTunnelProtocol.StreamFrameParser { ch, fl, buf, off, len ->
                decoded.add(DecodedFrame(ch, fl, buf.copyOfRange(off, off + len)))
            }
            parser.feed(out.writes.last())
            assertEquals(2, decoded.size)
            assertEquals(UsbTunnelProtocol.CHANNEL_EP, decoded[0].channel)
            assertEquals(UsbTunnelProtocol.FLAG_DATA, decoded[0].flags)
            assertArrayEquals(expectedPayload, decoded[0].payload)
            assertEquals(UsbTunnelProtocol.CHANNEL_CONTROL, decoded[1].channel)
            assertEquals(UsbTunnelProtocol.FLAG_SINK, decoded[1].flags)
            assertEquals(0, decoded[1].payload.size)
            assertEquals(0L, parser.resyncBytesDropped)
        }

        // 2. Coalesced multi-frame batch landing on exact 65,024 B (127 * 512 B):
        //    3 * 16,384 (49,152) + 15,872 (31 * 512) = 65,024 B -> padded to 65,032 B.
        out.writes.clear()
        val multiWireSizes = intArrayOf(16_384, 16_384, 16_384, 15_872)
        val expectedPayloads = mutableListOf<ByteArray>()
        for ((idx, wireLen) in multiWireSizes.withIndex()) {
            val (frame, payload) = makePooledDataFrame(
                pool,
                UsbTunnelProtocol.CHANNEL_STAGE,
                wireLen - UsbTunnelProtocol.HEADER_SIZE,
                seed = idx + 50,
            )
            expectedPayloads.add(payload)
            queue.put(frame)
        }
        val written = batcher.writeNextBatch(queue, out)
        assertEquals(65_032, written)
        assertEquals(1, out.writes.size)
        assertTrue(written % USB_HS_PACKET_SIZE != 0)

        val decoded = mutableListOf<DecodedFrame>()
        val parser = UsbTunnelProtocol.StreamFrameParser { ch, fl, buf, off, len ->
            decoded.add(DecodedFrame(ch, fl, buf.copyOfRange(off, off + len)))
        }
        parser.feed(out.writes[0])
        assertEquals(5, decoded.size)
        for (i in 0 until 4) {
            assertArrayEquals(expectedPayloads[i], decoded[i].payload)
        }
        assertEquals(UsbTunnelProtocol.CHANNEL_CONTROL, decoded[4].channel)
        assertEquals(UsbTunnelProtocol.FLAG_SINK, decoded[4].flags)
        assertEquals(0, decoded[4].payload.size)
    }

    @Test
    fun readAndFrameTcpBatchDrainsAvailableBytesIntoSingleCoalescedFrame() {
        val chunkPool = BoundedByteArrayPool(UsbTunnelProtocol.MAX_USB_CHUNK, maxPooled = 16)
        val batchPool = BoundedByteArrayPool(UsbTxBatcher.DEFAULT_MAX_TX_BATCH_BYTES, maxPooled = 8)
        val maxPayload = UsbTunnelProtocol.MAX_PAYLOAD_LEN - 1 // 16,375 B
        val readBuf = ByteArray(maxPayload * 4)

        // Simulate a socket delivering 40,000 B across two 20,000 B chunks where the 2nd is immediately available.
        val burst = ByteArray(40_000) { ((it * 29 + 3) and 0xFF).toByte() }
        val splitInput = object : InputStream() {
            private var pos = 0
            override fun read(): Int = if (pos < burst.size) (burst[pos++].toInt() and 0xFF) else -1
            override fun available(): Int = burst.size - pos
            override fun read(b: ByteArray, off: Int, len: Int): Int {
                if (pos >= burst.size) return -1
                val take = minOf(len, 20_000, burst.size - pos)
                System.arraycopy(burst, pos, b, off, take)
                pos += take
                return take
            }
        }

        val frame = readAndFrameTcpBatch(splitInput, readBuf, UsbTunnelProtocol.CHANNEL_EP, chunkPool, batchPool, maxPayload)!!
        assertEquals(UsbTxBatcher.DEFAULT_MAX_TX_BATCH_BYTES, frame.buf.size)
        // 40,000 B -> 3 tunnel frames (16,375 + 16,375 + 7,250) + 3 * 8 B headers = 40,024 B.
        assertEquals(40_000 + 3 * UsbTunnelProtocol.HEADER_SIZE, frame.length)

        // Verify UsbTxBatcher writes the whole pre-framed batch in a single write and StreamFrameParser reconstructs exact bytes.
        val queue = ArrayBlockingQueue<PooledFrame>(8)
        queue.put(frame)
        val out = RecordingOutputStream()
        val batcher = UsbTxBatcher()
        val written = batcher.writeNextBatch(queue, out)
        assertEquals(frame.length, written)
        assertEquals(1, out.writes.size)
        assertTrue(frame.isReleased())
        assertEquals(1, batchPool.availableCount())
        assertEquals(0, chunkPool.availableCount())

        val reassembled = java.io.ByteArrayOutputStream()
        val parser = UsbTunnelProtocol.StreamFrameParser { ch, fl, buf, off, len ->
            assertEquals(UsbTunnelProtocol.CHANNEL_EP, ch)
            assertEquals(UsbTunnelProtocol.FLAG_DATA, fl)
            reassembled.write(buf, off, len)
        }
        parser.feed(out.writes[0])
        assertArrayEquals(burst, reassembled.toByteArray())

        // Small single-frame read (<= maxPayload) uses the 16 KiB chunkPool.
        val small = ByteArray(1_024) { (it and 0xFF).toByte() }
        val smallFrame = readAndFrameTcpBatch(
            ByteArrayInputStream(small),
            readBuf,
            UsbTunnelProtocol.CHANNEL_AGENT,
            chunkPool,
            batchPool,
            maxPayload,
        )!!
        assertEquals(UsbTunnelProtocol.MAX_USB_CHUNK, smallFrame.buf.size)
        assertEquals(1_024 + UsbTunnelProtocol.HEADER_SIZE, smallFrame.length)
        assertTrue(smallFrame.release())
        assertEquals(1, chunkPool.availableCount())
    }

    @Test
    fun tcpWriteCoalescerBatchesQueuedChunksAndHonorsCloseSentinel() {
        val pool = BoundedByteArrayPool(UsbTunnelProtocol.MAX_USB_CHUNK, maxPooled = 16)
        val queue = ArrayBlockingQueue<PooledChunk>(16)
        val sentinel = PooledChunk(UsbTunnelProtocol.EMPTY_BYTES, 0, pooled = false)
        val coalescer = TcpWriteCoalescer(maxBatchBytes = 32_768)
        val out = RecordingOutputStream()

        val p1 = ByteArray(10_000) { (it and 0xFF).toByte() }
        val p2 = ByteArray(12_000) { ((it * 3) and 0xFF).toByte() }
        val p3 = ByteArray(15_000) { ((it * 7) and 0xFF).toByte() } // p1 + p2 + p3 = 37,000 > 32,768 -> deferred

        fun enqueueChunk(data: ByteArray): PooledChunk {
            val b = pool.borrow()
            System.arraycopy(data, 0, b, 0, data.size)
            return PooledChunk(b, data.size, pooled = true, pool = pool).also { queue.put(it) }
        }

        val c1 = enqueueChunk(p1)
        val c2 = enqueueChunk(p2)
        val c3 = enqueueChunk(p3)
        queue.put(sentinel)

        // First call coalesces c1 + c2 into 1 write (22,000 B) and holds c3 as pending.
        assertTrue(coalescer.writeNextBatch(queue, out, sentinel))
        assertEquals(1, out.writes.size)
        assertEquals(22_000, out.writes[0].size)
        assertTrue(c1.isReleased())
        assertTrue(c2.isReleased())
        assertFalse(c3.isReleased())
        assertTrue(coalescer.hasPendingChunk())
        assertEquals(2, pool.availableCount())

        // Second call writes pending c3 (15,000 B), sees sentinel, releases c3, and returns false to close cleanly.
        assertFalse(coalescer.writeNextBatch(queue, out, sentinel))
        assertEquals(2, out.writes.size)
        assertEquals(15_000, out.writes[1].size)
        assertTrue(c3.isReleased())
        assertFalse(coalescer.hasPendingChunk())
        assertEquals(3, pool.availableCount())

        assertArrayEquals(p1 + p2, out.writes[0])
        assertArrayEquals(p3, out.writes[1])
    }
}
