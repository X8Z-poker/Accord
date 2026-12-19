package com.pokanymous.accord

import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.hardware.usb.UsbAccessory
import android.hardware.usb.UsbManager
import android.os.Build
import android.os.ParcelFileDescriptor
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.Socket
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicIntegerArray
import java.util.concurrent.atomic.AtomicIntegerFieldUpdater
import java.util.concurrent.atomic.AtomicLong

/**
 * Pure-Kotlin Android Open Accessory (AOA) Raw USB Bulk bridge for the Accord USB AOA Raw Bulk Tunnel.
 *
 * Enforces android_f_accessory.c kernel constraints:
 * - Single dedicated RX thread reading with an exact 16,384-byte buffer (`BULK_BUFFER_SIZE`).
 * - Single dedicated TX thread coalescing queued frames (each <= 16,383 bytes) into batches up to
 *   65,535 bytes so one `acc_write()` syscall fills the 4 x 16 KiB kernel TX ring without ending
 *   on a 64 KiB boundary.
 * - Bounded 16 KiB buffer pooling on both TCP-read -> USB-TX and USB-RX -> TCP-write hot paths.
 * - Per-channel local loopback TCP sockets (127.0.0.1) with TCP_NODELAY and 256 KiB buffers.
 */
class UsbAccessoryBridge(
    context: Context,
    private val onStateChanged: (UsbBridgeState) -> Unit,
    private val onBridgeStopped: () -> Unit,
) {
    private val appContext = context.applicationContext
    private val usbManager: UsbManager? =
        appContext.getSystemService(Context.USB_SERVICE) as? UsbManager

    private val stateLock = Any()
    private val running = AtomicBoolean(false)
    private val waitingPermission = AtomicBoolean(false)
    private val nextSessionId = AtomicLong(0L)

    private val rxBytes = AtomicLong(0L)
    private val txBytes = AtomicLong(0L)

    private val bufferPool = BoundedByteArrayPool(
        bufferSize = UsbTunnelProtocol.MAX_USB_CHUNK,
        maxPooled = DEFAULT_BUFFER_POOL_CAPACITY,
    )
    private val txBatchPool = BoundedByteArrayPool(
        bufferSize = MAX_TX_BATCH_BYTES,
        maxPooled = TX_BATCH_POOL_CAPACITY,
    )
    private val txQueue = ArrayBlockingQueue<PooledFrame>(TX_QUEUE_CAPACITY)
    private val priorityControlQueue = ConcurrentLinkedQueue<PooledFrame>()
    private val activeStreams = ConcurrentHashMap<Int, ChannelStream>()
    private val activeStreamIds = AtomicIntegerArray(3)

    @Volatile
    private var currentSessionId: Long = 0L

    @Volatile
    private var currentAccessory: UsbAccessory? = null

    @Volatile
    private var parcelFd: ParcelFileDescriptor? = null

    @Volatile
    private var rxThread: Thread? = null

    @Volatile
    private var txThread: Thread? = null

    private class ChannelStream(
        val sessionId: Long,
        val channel: Int,
        val streamId: Int,
        val writeQueue: ArrayBlockingQueue<PooledChunk> = ArrayBlockingQueue(CHANNEL_WRITE_QUEUE_CAPACITY),
        val closed: AtomicBoolean = AtomicBoolean(false),
        @Volatile var closedByPeer: Boolean = false,
        @Volatile var socket: Socket? = null,
        @Volatile var outputStream: OutputStream? = null,
        @Volatile var writerThread: Thread? = null,
        @Volatile var readerThread: Thread? = null,
    )

    fun isConnected(): Boolean = running.get()

    fun isActiveOrWaiting(): Boolean = running.get() || waitingPermission.get()

    fun requestConnect(preferredAccessory: UsbAccessory? = null): Boolean {
        val manager = usbManager ?: run {
            emitState(
                UsbBridgeState(
                    status = UsbBridgeStatus.ERROR,
                    lastError = "UsbManager unavailable on this device",
                )
            )
            return false
        }

        val accessory = resolveTargetAccessory(manager, preferredAccessory)
        if (accessory == null) {
            waitingPermission.set(false)
            emitState(
                UsbBridgeState(
                    status = UsbBridgeStatus.DISCONNECTED,
                    lastError = "No Accord USB AOA accessory attached",
                )
            )
            WorkerRuntime.appendLog("USB AOA: no matching AccordWorker accessory attached.")
            return false
        }

        synchronized(stateLock) {
            if (running.get() && currentAccessory == accessory) {
                return true
            }
        }

        if (!manager.hasPermission(accessory)) {
            waitingPermission.set(true)
            emitState(
                UsbBridgeState(
                    status = UsbBridgeStatus.WAITING_PERMISSION,
                    accessoryLabel = formatAccessoryLabel(accessory),
                )
            )
            WorkerRuntime.appendLog("USB AOA: requesting user permission for ${formatAccessoryLabel(accessory)}…")
            val permIntent = Intent(actionUsbPermission(appContext)).setPackage(appContext.packageName)
            val mutableFlag = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                PendingIntent.FLAG_MUTABLE
            } else {
                0
            }
            val piFlags = PendingIntent.FLAG_UPDATE_CURRENT or mutableFlag
            val pendingIntent = PendingIntent.getBroadcast(
                appContext,
                REQ_USB_PERMISSION,
                permIntent,
                piFlags,
            )
            manager.requestPermission(accessory, pendingIntent)
            return true
        }

        return openAccessory(accessory)
    }

    fun handlePermissionResult(intent: Intent) {
        waitingPermission.set(false)
        val accessory = extractAccessory(intent)
        val granted = intent.getBooleanExtra(UsbManager.EXTRA_PERMISSION_GRANTED, false)
        if (!granted || accessory == null) {
            WorkerRuntime.appendLog("USB AOA: permission denied by user.", forceError = true)
            emitState(
                UsbBridgeState(
                    status = UsbBridgeStatus.DISCONNECTED,
                    lastError = "USB permission denied",
                )
            )
            onBridgeStopped()
            return
        }
        if (!isMatchingAccordAccessory(accessory)) {
            WorkerRuntime.appendLog("USB AOA: ignoring non-Accord accessory (${formatAccessoryLabel(accessory)}).")
            emitState(UsbBridgeState(status = UsbBridgeStatus.DISCONNECTED))
            onBridgeStopped()
            return
        }
        if (!openAccessory(accessory)) {
            onBridgeStopped()
        }
    }

    fun handleAccessoryDetached(accessory: UsbAccessory?) {
        val active = currentAccessory
        if (accessory == null || active == null || accessory == active) {
            disconnect("USB accessory detached")
        }
    }

    private fun openAccessory(accessory: UsbAccessory): Boolean {
        val manager = usbManager ?: return false

        // If replacing an active session, close the prior PFD and wait briefly for the old
        // RX thread to exit outside stateLock so two RX threads never overlap on rx_req[0].
        val priorThreads: Pair<Thread?, Thread?>? = synchronized(stateLock) {
            if (running.get() || parcelFd != null) {
                teardownLocked("Restarting USB AOA bridge", emitDisconnected = false)
            } else {
                null
            }
        }
        if (priorThreads != null) {
            val (oldRx, oldTx) = priorThreads
            try {
                oldRx?.join(PRIOR_RX_JOIN_MS)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
            try {
                oldTx?.join(PRIOR_TX_JOIN_MS)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }

        synchronized(stateLock) {
            if (running.get()) {
                teardownLocked("Restarting USB AOA bridge", emitDisconnected = false)
            }

            val pfd = try {
                manager.openAccessory(accessory)
            } catch (e: Exception) {
                WorkerRuntime.appendLog("USB AOA: openAccessory failed: ${e.message}", forceError = true)
                emitState(
                    UsbBridgeState(
                        status = UsbBridgeStatus.ERROR,
                        accessoryLabel = formatAccessoryLabel(accessory),
                        lastError = "openAccessory failed: ${e.message}",
                    )
                )
                return false
            }

            if (pfd == null) {
                WorkerRuntime.appendLog("USB AOA: openAccessory returned null.", forceError = true)
                emitState(
                    UsbBridgeState(
                        status = UsbBridgeStatus.ERROR,
                        accessoryLabel = formatAccessoryLabel(accessory),
                        lastError = "openAccessory returned null",
                    )
                )
                return false
            }

            val sessionId = nextSessionId.incrementAndGet()
            currentSessionId = sessionId
            waitingPermission.set(false)
            currentAccessory = accessory
            parcelFd = pfd
            rxBytes.set(0L)
            txBytes.set(0L)
            WorkerRuntime.resetUsbCounters()
            drainAndReleaseFrames(txQueue)
            drainPriorityControlQueue()
            activeStreams.clear()
            clearActiveStreamIds()
            running.set(true)

            val label = formatAccessoryLabel(accessory)
            WorkerRuntime.appendLog("USB AOA: connected to $label (raw 16 KiB bulk tunnel).")
            emitState(
                UsbBridgeState(
                    status = UsbBridgeStatus.CONNECTED,
                    accessoryLabel = label,
                    rxBytes = 0L,
                    txBytes = 0L,
                    activeChannels = 0,
                )
            )

            val fd = pfd.fileDescriptor
            val tx = Thread({ runTxLoop(sessionId, fd) }, "accord-usb-tx-$sessionId").apply { isDaemon = true }
            val rx = Thread({ runRxLoop(sessionId, fd) }, "accord-usb-rx-$sessionId").apply { isDaemon = true }
            txThread = tx
            rxThread = rx
            tx.start()
            rx.start()
            return true
        }
    }

    fun disconnect(reason: String = "USB bridge disconnected") {
        val wasActiveOrWaiting: Boolean
        synchronized(stateLock) {
            wasActiveOrWaiting = running.get() || waitingPermission.get() || parcelFd != null
            waitingPermission.set(false)
            teardownLocked(reason, emitDisconnected = true)
        }
        if (wasActiveOrWaiting) {
            onBridgeStopped()
        }
    }

    private fun disconnectIfSessionMatches(sessionId: Long, reason: String) {
        val toreDown: Boolean
        synchronized(stateLock) {
            if (currentSessionId != sessionId || !running.get()) {
                return
            }
            waitingPermission.set(false)
            teardownLocked(reason, emitDisconnected = true)
            toreDown = true
        }
        if (toreDown) {
            onBridgeStopped()
        }
    }

    private fun teardownLocked(reason: String, emitDisconnected: Boolean): Pair<Thread?, Thread?> {
        val wasRunning = running.getAndSet(false)
        currentSessionId = 0L
        closeAllStreams()
        drainAndReleaseFrames(txQueue)
        drainPriorityControlQueue()

        val tx = txThread
        val rx = rxThread
        val pfd = parcelFd
        txThread = null
        rxThread = null
        parcelFd = null
        currentAccessory = null

        tx?.interrupt()
        try {
            pfd?.close()
        } catch (_: Exception) {
            // Closing PFD unblocks FileInputStream.read() on RX thread.
        }
        rx?.interrupt()

        if (wasRunning) {
            WorkerRuntime.appendLog("USB AOA: $reason (RX=${SystemDiagnostics.formatBytes(rxBytes.get())}, TX=${SystemDiagnostics.formatBytes(txBytes.get())}).")
        }
        if (emitDisconnected) {
            emitState(
                UsbBridgeState(
                    status = UsbBridgeStatus.DISCONNECTED,
                    rxBytes = rxBytes.get(),
                    txBytes = txBytes.get(),
                    activeChannels = 0,
                )
            )
        }
        return rx to tx
    }

    private fun runRxLoop(sessionId: Long, fd: java.io.FileDescriptor) {
        boostUsbThreadPriority()
        val input = FileInputStream(fd)
        // CRITICAL: android_f_accessory.c requires read() buffer length == 16,384 bytes.
        val rxBuf = ByteArray(UsbTunnelProtocol.MAX_USB_CHUNK)
        val parser = UsbTunnelProtocol.StreamFrameParser { ch, flags, payloadBuf, payloadOffset, payloadLen ->
            handleFrame(sessionId, ch, flags, payloadBuf, payloadOffset, payloadLen)
        }

        try {
            while (running.get() && currentSessionId == sessionId) {
                val n = input.read(rxBuf, 0, UsbTunnelProtocol.MAX_USB_CHUNK)
                if (n < 0) {
                    break
                }
                if (n == 0) {
                    continue
                }
                rxBytes.addAndGet(n.toLong())
                WorkerRuntime.addUsbRxBytes(n.toLong())
                parser.feed(rxBuf, 0, n)
            }
        } catch (e: IOException) {
            if (running.get() && currentSessionId == sessionId) {
                WorkerRuntime.appendLog("USB AOA RX ended: ${e.message}")
            }
        } catch (e: Exception) {
            if (running.get() && currentSessionId == sessionId) {
                WorkerRuntime.appendLog("USB AOA RX error: ${e.message}", forceError = true)
            }
        } finally {
            disconnectIfSessionMatches(sessionId, "USB RX link closed")
        }
    }

    private fun runTxLoop(sessionId: Long, fd: java.io.FileDescriptor) {
        boostUsbThreadPriority()
        val output = FileOutputStream(fd)
        val batcher = UsbTxBatcher(MAX_TX_BATCH_BYTES)
        try {
            while (running.get() && currentSessionId == sessionId) {
                val written = try {
                    batcher.writeNextBatch(
                        queue = txQueue,
                        output = output,
                        shouldContinue = {
                            running.get() && currentSessionId == sessionId
                        },
                        shouldEmit = { frame ->
                            isStreamActive(frame.channel, frame.streamId)
                        },
                        pollPriorityFrame = {
                            priorityControlQueue.poll()
                        },
                    )
                } catch (_: InterruptedException) {
                    break
                }
                if (written <= 0) {
                    break
                }
                txBytes.addAndGet(written.toLong())
                WorkerRuntime.addUsbTxBytes(written.toLong())
            }
        } catch (e: IOException) {
            if (running.get() && currentSessionId == sessionId) {
                WorkerRuntime.appendLog("USB AOA TX ended: ${e.message}")
            }
        } catch (e: Exception) {
            if (running.get() && currentSessionId == sessionId) {
                WorkerRuntime.appendLog("USB AOA TX error: ${e.message}", forceError = true)
            }
        } finally {
            batcher.releasePending()
            disconnectIfSessionMatches(sessionId, "USB TX link closed")
        }
    }

    private fun handleFrame(
        sessionId: Long,
        channel: Int,
        flags: Int,
        payloadBuf: ByteArray,
        payloadOffset: Int,
        payloadLen: Int,
    ) {
        if (channel == UsbTunnelProtocol.CHANNEL_CONTROL) {
            when (flags) {
                UsbTunnelProtocol.FLAG_PING -> {
                    val pong = UsbTunnelProtocol.encodeFrameToByteArray(
                        channel = UsbTunnelProtocol.CHANNEL_CONTROL,
                        flags = UsbTunnelProtocol.FLAG_PONG,
                        payload = payloadBuf,
                        offset = payloadOffset,
                        length = payloadLen,
                    )
                    enqueuePriorityControlFrame(PooledFrame(pong, pong.size, pooled = false))
                }

                UsbTunnelProtocol.FLAG_SINK -> {
                    // Discard immediately for zero-allocation USB throughput benchmarking.
                }

                UsbTunnelProtocol.FLAG_PONG -> {
                    // No-op on node side.
                }
            }
            return
        }

        when (flags) {
            UsbTunnelProtocol.FLAG_OPEN -> {
                val streamId = UsbTunnelProtocol.decodeStreamIdPayload(payloadBuf, payloadOffset, payloadLen)
                if (streamId == null) {
                    WorkerRuntime.appendLog("USB AOA: malformed OPEN on ch=$channel (len=$payloadLen).", forceError = true)
                    return
                }
                handleChannelOpen(sessionId, channel, streamId)
            }

            UsbTunnelProtocol.FLAG_DATA -> {
                if (payloadLen <= 0) return
                handleChannelData(channel, payloadBuf, payloadOffset, payloadLen)
            }

            UsbTunnelProtocol.FLAG_CLOSE -> {
                val closeStreamId = if (payloadLen == 4) {
                    UsbTunnelProtocol.decodeStreamIdPayload(payloadBuf, payloadOffset, 4)
                } else {
                    null
                }
                handleChannelClose(channel, closeStreamId)
            }
        }
    }

    private fun handleChannelOpen(sessionId: Long, channel: Int, streamId: Int) {
        activeStreams.remove(channel)?.let { old ->
            old.closedByPeer = true
            closeStreamQuietly(old)
        }

        val slot = channelSlot(channel)
        if (slot >= 0) {
            activeStreamIds.set(slot, streamId)
        }
        val stream = ChannelStream(
            sessionId = sessionId,
            channel = channel,
            streamId = streamId,
        )
        val writer = Thread(
            { runTcpWriterLoop(stream) },
            "accord-usb-ch-tx-$channel-$streamId",
        ).apply {
            isDaemon = true
        }
        stream.writerThread = writer
        activeStreams[channel] = stream
        WorkerRuntime.setUsbActiveChannels(activeStreams.size)
        emitStatsImmediate()
        writer.start()
    }

    private fun handleChannelData(channel: Int, payloadBuf: ByteArray, payloadOffset: Int, payloadLen: Int) {
        val stream = activeStreams[channel] ?: return
        if (stream.closed.get() || stream.closedByPeer) return
        val chunk = if (payloadLen <= bufferPool.bufferSize) {
            val buf = bufferPool.borrow()
            System.arraycopy(payloadBuf, payloadOffset, buf, 0, payloadLen)
            PooledChunk(buf, payloadLen, pooled = true, pool = bufferPool)
        } else {
            val copy = payloadBuf.copyOfRange(payloadOffset, payloadOffset + payloadLen)
            PooledChunk(copy, copy.size, pooled = false)
        }
        if (!stream.writeQueue.offer(chunk)) {
            chunk.release()
            if (activeStreams.remove(channel, stream)) {
                clearActiveStreamIdIfMatches(channel, stream.streamId)
                WorkerRuntime.appendLog(
                    "USB AOA: ch=$channel write queue full; closing stalled stream ${stream.streamId}.",
                    forceError = true,
                )
                closeStreamQuietly(stream)
                enqueueCloseFrame(channel, stream.streamId)
                emitStatsImmediate()
            }
        } else if (stream.closed.get()) {
            // Stream closed concurrently right before offer(); drain safely so no pooled buffer is stranded.
            drainAndReleaseChunks(stream.writeQueue)
        }
    }

    private fun handleChannelClose(channel: Int, closeStreamId: Int?) {
        val stream = activeStreams[channel] ?: return
        if (closeStreamId != null && stream.streamId != closeStreamId) {
            return
        }
        if (activeStreams.remove(channel, stream)) {
            clearActiveStreamIdIfMatches(channel, stream.streamId)
            stream.closedByPeer = true
            if (stream.writeQueue.isEmpty() && stream.outputStream == null) {
                closeStreamQuietly(stream)
            } else if (!stream.writeQueue.offer(CLOSE_SENTINEL)) {
                closeStreamQuietly(stream)
            }
            emitStatsImmediate()
        }
    }

    private fun runTcpWriterLoop(stream: ChannelStream) {
        boostUsbThreadPriority()
        val coalescer = TcpWriteCoalescer(TCP_WRITE_COALESCE_BYTES)
        try {
            val port = resolveLocalPort(stream.channel)
            if (port !in 1..65535) {
                val channelLabel = when (stream.channel) {
                    UsbTunnelProtocol.CHANNEL_AGENT -> "Agent"
                    UsbTunnelProtocol.CHANNEL_STAGE -> "Stage"
                    UsbTunnelProtocol.CHANNEL_EP -> "Expert"
                    else -> "channel ${stream.channel}"
                }
                WorkerRuntime.appendLog(
                    "USB AOA: $channelLabel channel (${stream.channel}) requires a fixed non-zero local port (1..65535); sending CLOSE.",
                    forceError = true,
                )
                return
            }

            val socket = Socket()
            stream.socket = socket
            if (stream.closed.get() || !running.get() || currentSessionId != stream.sessionId) {
                return
            }

            try {
                configureLoopbackSocket(socket)
                val loopbackV4 = InetAddress.getByAddress(byteArrayOf(127, 0, 0, 1))
                socket.connect(InetSocketAddress(loopbackV4, port), TCP_CONNECT_TIMEOUT_MS)
            } catch (e: Exception) {
                if (!stream.closed.get() && !stream.closedByPeer && running.get() && currentSessionId == stream.sessionId) {
                    WorkerRuntime.appendLog(
                        "USB AOA: ch=${stream.channel} connect 127.0.0.1:$port failed (${e.message}); sending CLOSE."
                    )
                }
                return
            }

            val outStream = try {
                socket.getOutputStream()
            } catch (_: Exception) {
                return
            }
            stream.outputStream = outStream

            if (stream.closed.get() || !running.get() || currentSessionId != stream.sessionId) {
                return
            }

            if (!stream.closedByPeer) {
                val reader = Thread(
                    { runTcpReaderLoop(stream, socket) },
                    "accord-usb-ch-${stream.channel}-${stream.streamId}",
                ).apply {
                    isDaemon = true
                }
                stream.readerThread = reader
                if (stream.closed.get() || !running.get() || currentSessionId != stream.sessionId) {
                    return
                }
                reader.start()
            }

            while (running.get() && !stream.closed.get() && currentSessionId == stream.sessionId) {
                val keepGoing = try {
                    coalescer.writeNextBatch(
                        queue = stream.writeQueue,
                        output = outStream,
                        closeSentinel = CLOSE_SENTINEL,
                        shouldContinue = {
                            running.get() && !stream.closed.get() && currentSessionId == stream.sessionId
                        },
                    )
                } catch (_: InterruptedException) {
                    break
                }
                if (!keepGoing) {
                    break
                }
            }
        } catch (_: IOException) {
            // Local socket write failure / reset / close.
        } finally {
            coalescer.releasePending()
            failStreamAndNotifyPeer(stream)
        }
    }

    private fun runTcpReaderLoop(stream: ChannelStream, socket: Socket) {
        boostUsbThreadPriority()
        val readBuf = ByteArray(MAX_TCP_READ_BATCH_BYTES)
        try {
            val input = socket.getInputStream()
            while (running.get() && currentSessionId == stream.sessionId && !stream.closed.get() && !stream.closedByPeer) {
                val frame = readAndFrameTcpBatch(
                    input = input,
                    readBuf = readBuf,
                    channel = stream.channel,
                    chunkPool = bufferPool,
                    batchPool = txBatchPool,
                    maxPayloadPerFrame = MAX_TX_PAYLOAD_LEN,
                    streamId = stream.streamId,
                ) ?: break
                if (!running.get() || currentSessionId != stream.sessionId || stream.closed.get() || stream.closedByPeer) {
                    frame.release()
                    break
                }
                try {
                    txQueue.put(frame)
                } catch (e: InterruptedException) {
                    frame.release()
                    throw e
                }
            }
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        } catch (_: IOException) {
            // Normal socket EOF / reset / local close.
        } finally {
            // If peer closed gracefully, let writerThread drain queued data to CLOSE_SENTINEL before closing the socket.
            if (!stream.closedByPeer || stream.closed.get()) {
                failStreamAndNotifyPeer(stream)
            }
        }
    }

    private fun failStreamAndNotifyPeer(stream: ChannelStream) {
        closeStreamQuietly(stream)
        if (currentSessionId != stream.sessionId) {
            return
        }
        val removed = activeStreams.remove(stream.channel, stream)
        if (removed) {
            clearActiveStreamIdIfMatches(stream.channel, stream.streamId)
            if (!stream.closedByPeer && running.get() && currentSessionId == stream.sessionId) {
                enqueueCloseFrameFromTcpThread(stream.sessionId, stream.channel, stream.streamId)
            }
            emitStatsImmediate()
        }
    }

    private fun resolveLocalPort(channel: Int): Int {
        val config = WorkerConfig.load(appContext)
        return resolveLocalPortForConfig(channel, config)
    }

    private fun enqueuePriorityControlFrame(frame: PooledFrame) {
        if (!running.get()) {
            frame.release()
            return
        }
        if (!txQueue.offer(frame)) {
            priorityControlQueue.add(frame)
            txQueue.offer(WAKE_SENTINEL)
        }
    }

    private fun drainPriorityControlQueue() {
        while (true) {
            val item = priorityControlQueue.poll() ?: break
            item.release()
        }
    }

    private fun channelSlot(channel: Int): Int = when (channel) {
        UsbTunnelProtocol.CHANNEL_AGENT -> 0
        UsbTunnelProtocol.CHANNEL_STAGE -> 1
        UsbTunnelProtocol.CHANNEL_EP -> 2
        else -> -1
    }

    private fun isStreamActive(channel: Int, streamId: Int): Boolean {
        if (streamId == 0) return true
        val slot = channelSlot(channel)
        if (slot < 0) return true
        return activeStreamIds.get(slot) == streamId
    }

    private fun clearActiveStreamIdIfMatches(channel: Int, streamId: Int) {
        val slot = channelSlot(channel)
        if (slot >= 0) {
            activeStreamIds.compareAndSet(slot, streamId, 0)
        }
    }

    private fun clearActiveStreamIds() {
        for (i in 0 until activeStreamIds.length()) {
            activeStreamIds.set(i, 0)
        }
    }

    private fun enqueueCloseFrame(channel: Int, streamId: Int) {
        val bytes = UsbTunnelProtocol.encodeFrameToByteArray(
            channel = channel,
            flags = UsbTunnelProtocol.FLAG_CLOSE,
            payload = UsbTunnelProtocol.encodeStreamIdPayload(streamId),
        )
        enqueuePriorityControlFrame(PooledFrame(bytes, bytes.size, pooled = false))
    }

    private fun enqueueCloseFrameFromTcpThread(sessionId: Long, channel: Int, streamId: Int) {
        if (!running.get() || currentSessionId != sessionId) return
        val bytes = UsbTunnelProtocol.encodeFrameToByteArray(
            channel = channel,
            flags = UsbTunnelProtocol.FLAG_CLOSE,
            payload = UsbTunnelProtocol.encodeStreamIdPayload(streamId),
        )
        val frame = PooledFrame(bytes, bytes.size, pooled = false)
        try {
            if (!txQueue.offer(frame, TCP_CLOSE_ENQUEUE_TIMEOUT_MS, TimeUnit.MILLISECONDS)) {
                frame.release()
            }
        } catch (_: InterruptedException) {
            frame.release()
            Thread.currentThread().interrupt()
        }
    }

    private fun closeAllStreams() {
        val snapshot = activeStreams.values.toList()
        activeStreams.clear()
        clearActiveStreamIds()
        for (stream in snapshot) {
            stream.closedByPeer = true
            closeStreamQuietly(stream)
        }
    }

    private fun closeStreamQuietly(stream: ChannelStream) {
        stream.closed.set(true)
        drainAndReleaseChunks(stream.writeQueue)
        try {
            stream.socket?.close()
        } catch (_: Exception) {
            // Ignore.
        }
        val current = Thread.currentThread()
        if (stream.writerThread !== current) {
            stream.writerThread?.interrupt()
        }
        if (stream.readerThread !== current) {
            stream.readerThread?.interrupt()
        }
    }

    private fun emitStatsImmediate() {
        val acc = currentAccessory
        val activeCount = activeStreams.size
        WorkerRuntime.setUsbActiveChannels(activeCount)
        val status = when {
            running.get() -> UsbBridgeStatus.CONNECTED
            waitingPermission.get() -> UsbBridgeStatus.WAITING_PERMISSION
            else -> UsbBridgeStatus.DISCONNECTED
        }
        emitState(
            UsbBridgeState(
                status = status,
                accessoryLabel = acc?.let { formatAccessoryLabel(it) },
                rxBytes = rxBytes.get(),
                txBytes = txBytes.get(),
                activeChannels = activeCount,
            )
        )
    }

    private fun emitState(state: UsbBridgeState) {
        onStateChanged(state)
    }

    private fun resolveTargetAccessory(
        manager: UsbManager,
        preferred: UsbAccessory?,
    ): UsbAccessory? {
        if (preferred != null && isMatchingAccordAccessory(preferred)) {
            return preferred
        }
        val list = manager.accessoryList ?: return null
        return list.firstOrNull { isMatchingAccordAccessory(it) }
    }

    companion object {
        const val ACCESSORY_MANUFACTURER = "Accord"
        const val ACCESSORY_MODEL = "AccordWorker"

        private val CLOSE_SENTINEL = PooledChunk(UsbTunnelProtocol.EMPTY_BYTES, 0, pooled = false)
        private val WAKE_SENTINEL = PooledFrame(UsbTunnelProtocol.EMPTY_BYTES, 0, pooled = false)

        private const val REQ_USB_PERMISSION = 2001
        private const val TX_QUEUE_CAPACITY = 256
        private const val CHANNEL_WRITE_QUEUE_CAPACITY = 256
        private const val TX_BATCH_POOL_CAPACITY = 64
        private const val MAX_TX_BATCH_BYTES = UsbTxBatcher.DEFAULT_MAX_TX_BATCH_BYTES
        private const val MAX_TX_PAYLOAD_LEN = UsbTunnelProtocol.MAX_PAYLOAD_LEN - 1
        private const val MAX_TCP_READ_BATCH_BYTES = MAX_TX_PAYLOAD_LEN * 4
        private const val TCP_WRITE_COALESCE_BYTES = 65_536
        private const val TCP_CONNECT_TIMEOUT_MS = 2000
        private const val TCP_CLOSE_ENQUEUE_TIMEOUT_MS = 200L
        private const val PRIOR_RX_JOIN_MS = 300L
        private const val PRIOR_TX_JOIN_MS = 200L

        fun actionUsbPermission(context: Context): String =
            "${context.packageName}.action.USB_PERMISSION"

        fun isMatchingAccordAccessory(accessory: UsbAccessory): Boolean {
            return accessory.manufacturer == ACCESSORY_MANUFACTURER &&
                accessory.model == ACCESSORY_MODEL
        }

        fun formatAccessoryLabel(accessory: UsbAccessory): String {
            val model = accessory.model?.takeIf { it.isNotBlank() } ?: "Accessory"
            val ver = accessory.version?.takeIf { it.isNotBlank() }
            return if (ver != null) "$model ($ver)" else model
        }

        fun resolveLocalPortForConfig(channel: Int, config: WorkerConfig): Int {
            return when (channel) {
                UsbTunnelProtocol.CHANNEL_AGENT -> if (config.bindPort in 1..65535) config.bindPort else 0
                UsbTunnelProtocol.CHANNEL_STAGE -> if (config.stagePort in 1..65535) config.stagePort else 0
                UsbTunnelProtocol.CHANNEL_EP -> if (config.expertPort in 1..65535) config.expertPort else 0
                else -> 0
            }
        }

        fun extractAccessory(intent: Intent?): UsbAccessory? {
            if (intent == null) return null
            return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                intent.getParcelableExtra(UsbManager.EXTRA_ACCESSORY, UsbAccessory::class.java)
            } else {
                @Suppress("DEPRECATION")
                intent.getParcelableExtra(UsbManager.EXTRA_ACCESSORY)
            }
        }
    }
}

internal const val LOOPBACK_SOCKET_BUFFER_BYTES: Int = 262_144
internal const val DEFAULT_BUFFER_POOL_CAPACITY: Int = 512
internal const val USB_HS_PACKET_SIZE: Int = 512

/**
 * Non-blocking bounded pool of fixed-size byte arrays (e.g., 16,384 B USB chunks).
 *
 * `borrow()` never blocks: it polls the pool and falls back to allocating a fresh array when empty.
 * `release()` never blocks: it offers the array back and discards overflow or wrong-sized arrays.
 */
internal class BoundedByteArrayPool(
    val bufferSize: Int,
    val maxPooled: Int,
) {
    init {
        require(bufferSize > 0) { "bufferSize must be > 0 (got $bufferSize)" }
        require(maxPooled > 0) { "maxPooled must be > 0 (got $maxPooled)" }
    }

    private val queue = ArrayBlockingQueue<ByteArray>(maxPooled)

    fun availableCount(): Int = queue.size

    fun borrow(): ByteArray = queue.poll() ?: ByteArray(bufferSize)

    fun release(buf: ByteArray): Boolean {
        if (buf.size != bufferSize) return false
        return queue.offer(buf)
    }

    fun clear() {
        queue.clear()
    }
}

/**
 * Lightweight queued USB TX frame with lock-free idempotent buffer return via
 * [AtomicIntegerFieldUpdater] (zero extra `AtomicBoolean` wrapper allocation per frame).
 */
internal class PooledFrame(
    val buf: ByteArray,
    val length: Int,
    val pooled: Boolean,
    private val pool: BoundedByteArrayPool? = null,
    val channel: Int = 0,
    val streamId: Int = 0,
) {
    @Volatile
    @JvmField
    internal var releasedFlag: Int = 0

    fun isReleased(): Boolean = releasedFlag != 0

    fun release(): Boolean {
        if (!pooled || pool == null) return false
        if (!RELEASED_UPDATER.compareAndSet(this, 0, 1)) return false
        return pool.release(buf)
    }

    companion object {
        private val RELEASED_UPDATER: AtomicIntegerFieldUpdater<PooledFrame> =
            AtomicIntegerFieldUpdater.newUpdater(PooledFrame::class.java, "releasedFlag")
    }
}

/**
 * Lightweight queued USB RX -> TCP chunk with lock-free idempotent buffer return via
 * [AtomicIntegerFieldUpdater] (zero extra `AtomicBoolean` wrapper allocation per chunk).
 */
internal class PooledChunk(
    val buf: ByteArray,
    val length: Int,
    val pooled: Boolean,
    private val pool: BoundedByteArrayPool? = null,
) {
    @Volatile
    @JvmField
    internal var releasedFlag: Int = 0

    fun isReleased(): Boolean = releasedFlag != 0

    fun release(): Boolean {
        if (!pooled || pool == null) return false
        if (!RELEASED_UPDATER.compareAndSet(this, 0, 1)) return false
        return pool.release(buf)
    }

    companion object {
        private val RELEASED_UPDATER: AtomicIntegerFieldUpdater<PooledChunk> =
            AtomicIntegerFieldUpdater.newUpdater(PooledChunk::class.java, "releasedFlag")
    }
}

/**
 * Reads up to [readBuf.size] bytes from [input] (draining immediately-available bytes via
 * `input.available()` without extra blocking) and frames them into a single [PooledFrame]
 * (16 KiB chunk buffer for <= [maxPayloadPerFrame], or a pre-framed 64 KiB batch buffer for bursts).
 */
@Throws(IOException::class)
internal fun readAndFrameTcpBatch(
    input: InputStream,
    readBuf: ByteArray,
    channel: Int,
    chunkPool: BoundedByteArrayPool,
    batchPool: BoundedByteArrayPool,
    maxPayloadPerFrame: Int = UsbTunnelProtocol.MAX_PAYLOAD_LEN - 1,
    streamId: Int = 0,
): PooledFrame? {
    var totalRead = input.read(readBuf, 0, readBuf.size)
    if (totalRead < 0) return null
    while (totalRead == 0) {
        totalRead = input.read(readBuf, 0, readBuf.size)
        if (totalRead < 0) return null
    }
    while (totalRead < readBuf.size) {
        val avail = try {
            input.available()
        } catch (_: IOException) {
            0
        }
        if (avail <= 0) break
        val toRead = minOf(avail, readBuf.size - totalRead)
        val extra = input.read(readBuf, totalRead, toRead)
        if (extra <= 0) break
        totalRead += extra
    }

    if (totalRead <= maxPayloadPerFrame) {
        val buf = chunkPool.borrow()
        System.arraycopy(readBuf, 0, buf, UsbTunnelProtocol.HEADER_SIZE, totalRead)
        val totalLen = UsbTunnelProtocol.writeHeader(
            dst = buf,
            offset = 0,
            channel = channel,
            flags = UsbTunnelProtocol.FLAG_DATA,
            payloadLen = totalRead,
        )
        return PooledFrame(
            buf = buf,
            length = totalLen,
            pooled = true,
            pool = chunkPool,
            channel = channel,
            streamId = streamId,
        )
    }

    val batchBuf = batchPool.borrow()
    var srcPos = 0
    var dstPos = 0
    while (srcPos < totalRead) {
        val chunkLen = minOf(maxPayloadPerFrame, totalRead - srcPos)
        val frameLen = UsbTunnelProtocol.writeHeader(
            dst = batchBuf,
            offset = dstPos,
            channel = channel,
            flags = UsbTunnelProtocol.FLAG_DATA,
            payloadLen = chunkLen,
        )
        System.arraycopy(readBuf, srcPos, batchBuf, dstPos + UsbTunnelProtocol.HEADER_SIZE, chunkLen)
        srcPos += chunkLen
        dstPos += frameLen
    }
    return PooledFrame(
        buf = batchBuf,
        length = dstPos,
        pooled = true,
        pool = batchPool,
        channel = channel,
        streamId = streamId,
    )
}

/**
 * Coalesces already-queued inbound TCP chunks into a single `output.write()` up to [maxBatchBytes]
 * while keeping single-chunk writes zero-copy and honoring [closeSentinel] in FIFO order.
 */
internal class TcpWriteCoalescer(
    val maxBatchBytes: Int = 65_536,
) {
    private val batchBuf = ByteArray(maxBatchBytes)
    private var pendingChunk: PooledChunk? = null

    fun hasPendingChunk(): Boolean = pendingChunk != null

    @Throws(IOException::class, InterruptedException::class)
    fun writeNextBatch(
        queue: ArrayBlockingQueue<PooledChunk>,
        output: OutputStream,
        closeSentinel: PooledChunk,
        shouldContinue: () -> Boolean = { true },
    ): Boolean {
        val first = pendingChunk?.also { pendingChunk = null } ?: queue.take()
        if (first === closeSentinel) {
            return false
        }
        if (!shouldContinue()) {
            first.release()
            return false
        }

        val second = queue.poll()
        if (second == null) {
            try {
                output.write(first.buf, 0, first.length)
            } finally {
                first.release()
            }
            return true
        }
        if (second === closeSentinel) {
            try {
                output.write(first.buf, 0, first.length)
            } finally {
                first.release()
            }
            return false
        }

        if (first.length + second.length > maxBatchBytes) {
            pendingChunk = second
            try {
                output.write(first.buf, 0, first.length)
            } finally {
                first.release()
            }
            return true
        }

        var batchLen = 0
        try {
            System.arraycopy(first.buf, 0, batchBuf, 0, first.length)
            batchLen = first.length
        } finally {
            first.release()
        }
        try {
            System.arraycopy(second.buf, 0, batchBuf, batchLen, second.length)
            batchLen += second.length
        } finally {
            second.release()
        }

        var sawClose = false
        while (batchLen < maxBatchBytes) {
            val extra = queue.poll() ?: break
            if (extra === closeSentinel) {
                sawClose = true
                break
            }
            if (batchLen + extra.length > maxBatchBytes) {
                pendingChunk = extra
                break
            }
            try {
                System.arraycopy(extra.buf, 0, batchBuf, batchLen, extra.length)
                batchLen += extra.length
            } finally {
                extra.release()
            }
        }

        if (!shouldContinue()) {
            releasePending()
            return false
        }
        output.write(batchBuf, 0, batchLen)
        return !sawClose
    }

    fun releasePending() {
        val pending = pendingChunk
        pendingChunk = null
        pending?.release()
    }
}

/**
 * Coalesces already-queued TX frames into a single write up to [maxBatchBytes] (default 65,535 B,
 * strictly below 65,536 B so `acc_write()` populates its 4 x 16 KiB kernel TX ring without ending
 * on a 64 KiB boundary).
 *
 * Whenever a transfer length lands on an exact 512 B USB High-Speed packet multiple, appends an
 * 8-byte zero-payload `CH_CONTROL / FLAG_SINK` frame so `f_accessory.c` (which omits `req->zero`)
 * always terminates the host `WinUsb_ReadPipe` with a short packet instead of stalling.
 */
internal class UsbTxBatcher(
    val maxBatchBytes: Int = DEFAULT_MAX_TX_BATCH_BYTES,
) {
    init {
        require(maxBatchBytes in UsbTunnelProtocol.MAX_USB_CHUNK..65_535) {
            "maxBatchBytes must be in ${UsbTunnelProtocol.MAX_USB_CHUNK}..65535 (got $maxBatchBytes)"
        }
    }

    private val batchBuf = ByteArray(maxBatchBytes + UsbTunnelProtocol.HEADER_SIZE)
    private var pendingFrame: PooledFrame? = null

    fun hasPendingFrame(): Boolean = pendingFrame != null

    private fun pollActiveFrame(
        queue: ArrayBlockingQueue<PooledFrame>,
        shouldEmit: (PooledFrame) -> Boolean,
    ): PooledFrame? {
        while (true) {
            val candidate = queue.poll() ?: return null
            if (candidate.length == 0 || !shouldEmit(candidate)) {
                candidate.release()
                continue
            }
            return candidate
        }
    }

    @Throws(IOException::class, InterruptedException::class)
    fun writeNextBatch(
        queue: ArrayBlockingQueue<PooledFrame>,
        output: OutputStream,
        shouldContinue: () -> Boolean = { true },
        shouldEmit: (PooledFrame) -> Boolean = { true },
        pollPriorityFrame: () -> PooledFrame? = { null },
    ): Int {
        val first: PooledFrame
        while (true) {
            if (!shouldContinue()) {
                releasePending()
                return 0
            }
            val pending = pendingFrame
            if (pending != null) {
                pendingFrame = null
                if (pending.length == 0 || !shouldEmit(pending)) {
                    pending.release()
                    continue
                }
                first = pending
                break
            }
            val priority = pollPriorityFrame()
            if (priority != null) {
                return try {
                    writeGuarded(priority.buf, priority.length, output)
                } finally {
                    priority.release()
                }
            }
            val taken = queue.take()
            if (!shouldContinue()) {
                taken.release()
                return 0
            }
            if (taken.length == 0 || !shouldEmit(taken)) {
                taken.release()
                continue
            }
            first = taken
            break
        }

        // Fast path: write single queued frame immediately with zero coalescing stall.
        val second = pollActiveFrame(queue, shouldEmit)
        if (second == null) {
            return try {
                writeGuarded(first.buf, first.length, output)
            } finally {
                first.release()
            }
        }

        if (first.length + second.length > maxBatchBytes) {
            pendingFrame = second
            return try {
                writeGuarded(first.buf, first.length, output)
            } finally {
                first.release()
            }
        }

        var batchLen = 0
        try {
            System.arraycopy(first.buf, 0, batchBuf, 0, first.length)
            batchLen = first.length
        } finally {
            first.release()
        }

        try {
            System.arraycopy(second.buf, 0, batchBuf, batchLen, second.length)
            batchLen += second.length
        } finally {
            second.release()
        }

        while (batchLen < maxBatchBytes) {
            val extra = pollActiveFrame(queue, shouldEmit) ?: break
            if (batchLen + extra.length > maxBatchBytes) {
                pendingFrame = extra
                break
            }
            try {
                System.arraycopy(extra.buf, 0, batchBuf, batchLen, extra.length)
                batchLen += extra.length
            } finally {
                extra.release()
            }
        }

        if (!shouldContinue()) {
            releasePending()
            return 0
        }

        return writeGuarded(batchBuf, batchLen, output)
    }

    @Throws(IOException::class)
    private fun writeGuarded(src: ByteArray, len: Int, output: OutputStream): Int {
        if (len > 0 && len % USB_HS_PACKET_SIZE == 0) {
            if (src !== batchBuf) {
                System.arraycopy(src, 0, batchBuf, 0, len)
            }
            System.arraycopy(SHORT_PACKET_PAD_FRAME, 0, batchBuf, len, SHORT_PACKET_PAD_FRAME.size)
            val paddedLen = len + SHORT_PACKET_PAD_FRAME.size
            output.write(batchBuf, 0, paddedLen)
            return paddedLen
        }
        output.write(src, 0, len)
        return len
    }

    fun releasePending() {
        val pending = pendingFrame
        pendingFrame = null
        pending?.release()
    }

    companion object {
        const val DEFAULT_MAX_TX_BATCH_BYTES: Int = 65_535
        internal val SHORT_PACKET_PAD_FRAME: ByteArray = UsbTunnelProtocol.encodeFrameToByteArray(
            channel = UsbTunnelProtocol.CHANNEL_CONTROL,
            flags = UsbTunnelProtocol.FLAG_SINK,
            payload = UsbTunnelProtocol.EMPTY_BYTES,
        )
    }
}

internal fun drainAndReleaseFrames(queue: ArrayBlockingQueue<PooledFrame>) {
    while (true) {
        val item = queue.poll() ?: break
        item.release()
    }
}

internal fun drainAndReleaseChunks(queue: ArrayBlockingQueue<PooledChunk>) {
    while (true) {
        val item = queue.poll() ?: break
        item.release()
    }
}

internal fun boostUsbThreadPriority() {
    try {
        Thread.currentThread().priority = Thread.MAX_PRIORITY
    } catch (_: Throwable) {
        // Ignore if runtime rejects thread priority update.
    }
    try {
        android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_URGENT_AUDIO)
    } catch (_: Throwable) {
        // Android runtime unavailable (e.g. JVM unit tests) or permission restricted.
    }
}

internal fun configureLoopbackSocket(socket: Socket) {
    try {
        socket.tcpNoDelay = true
    } catch (_: Exception) {
        // Ignore.
    }
    try {
        socket.sendBufferSize = LOOPBACK_SOCKET_BUFFER_BYTES
    } catch (_: Exception) {
        // Ignore OS clamp / unsupported option.
    }
    try {
        socket.receiveBufferSize = LOOPBACK_SOCKET_BUFFER_BYTES
    } catch (_: Exception) {
        // Ignore OS clamp / unsupported option.
    }
}
