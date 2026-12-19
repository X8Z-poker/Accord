package com.pokanymous.accord

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.sync.Mutex
import org.json.JSONObject
import java.io.File
import java.nio.charset.StandardCharsets
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

enum class WorkerState {
    IDLE,
    STAGE_AGENT,
    SELFTEST;

    val isRunning: Boolean get() = this != IDLE
}

enum class LogFilter {
    ALL,
    ERRORS,
}

enum class SelftestStatus {
    NOT_RUN,
    RUNNING,
    PASS,
    FAIL,
}

data class LogEntry(
    val timestamp: String,
    val message: String,
    val isError: Boolean,
) {
    fun formatLine(): String = "[$timestamp] $message"
}

data class PairedHostEntry(
    val hostId: String,
    val islandId: String,
    val cacheDir: String,
    val isLastHost: Boolean,
)

data class StageCacheReport(
    val totalBytes: Long = 0L,
    val sliceCount: Int = 0,
    val tempCount: Int = 0,
)

data class StorageUsage(
    val epCacheBytes: Long = 0L,
)

enum class UsbBridgeStatus {
    DISCONNECTED,
    WAITING_PERMISSION,
    CONNECTED,
    ERROR,
}

data class UsbBridgeState(
    val status: UsbBridgeStatus = UsbBridgeStatus.DISCONNECTED,
    val accessoryLabel: String? = null,
    val rxBytes: Long = 0L,
    val txBytes: Long = 0L,
    val activeChannels: Int = 0,
    val lastError: String? = null,
) {
    val isActiveOrWaiting: Boolean
        get() = status == UsbBridgeStatus.CONNECTED || status == UsbBridgeStatus.WAITING_PERMISSION
}

/**
 * Thread-safe runtime state holder bridging WorkerForegroundService and MainActivity.
 */
object WorkerRuntime {

    private const val MAX_LOG_LINES = 2000

    /**
     * Shared lifecycle mutex serializing process transitions and cache/unlink operations
     * across WorkerForegroundService and MainActivity.
     */
    val lifecycleMutex = Mutex()

    private val cacheBusyCount = AtomicInteger(0)

    private val _workerState = MutableStateFlow(WorkerState.IDLE)
    val workerState: StateFlow<WorkerState> = _workerState.asStateFlow()

    private val _statusDetail = MutableStateFlow("Idle")
    val statusDetail: StateFlow<String> = _statusDetail.asStateFlow()

    private val _selftestStatus = MutableStateFlow(SelftestStatus.NOT_RUN)
    val selftestStatus: StateFlow<SelftestStatus> = _selftestStatus.asStateFlow()

    private val _supportedBackends = MutableStateFlow(WorkerConfig.DEFAULT_SUPPORTED_BACKENDS)
    val supportedBackends: StateFlow<List<String>> = _supportedBackends.asStateFlow()

    @Volatile
    private var capabilitiesQueried: Boolean = false

    private val _diagnostics = MutableStateFlow<SystemDiagnosticsSnapshot?>(null)
    val diagnostics: StateFlow<SystemDiagnosticsSnapshot?> = _diagnostics.asStateFlow()

    private val _pairedHosts = MutableStateFlow<List<PairedHostEntry>>(emptyList())
    val pairedHosts: StateFlow<List<PairedHostEntry>> = _pairedHosts.asStateFlow()

    private val _stageCache = MutableStateFlow(StageCacheReport())
    val stageCache: StateFlow<StageCacheReport> = _stageCache.asStateFlow()

    private val _storageUsage = MutableStateFlow(StorageUsage())
    val storageUsage: StateFlow<StorageUsage> = _storageUsage.asStateFlow()

    private val _autoStopReason = MutableStateFlow<String?>(null)
    val autoStopReason: StateFlow<String?> = _autoStopReason.asStateFlow()

    private val _isCacheBusy = MutableStateFlow(false)
    val isCacheBusy: StateFlow<Boolean> = _isCacheBusy.asStateFlow()

    private val _usbState = MutableStateFlow(UsbBridgeState())
    val usbState: StateFlow<UsbBridgeState> = _usbState.asStateFlow()

    // Lock-free USB hot-path counters polled by UI only when visible (never pushed at 4 Hz from USB threads).
    private val usbRxBytesCounter = AtomicLong(0L)
    private val usbTxBytesCounter = AtomicLong(0L)
    private val usbActiveChannelsCounter = AtomicInteger(0)

    private val _logVersion = MutableStateFlow(0L)
    val logVersion: StateFlow<Long> = _logVersion.asStateFlow()

    private val logTimeFormat: ThreadLocal<SimpleDateFormat> =
        ThreadLocal.withInitial { SimpleDateFormat("HH:mm:ss", Locale.US) }
    private val exportTimeFormat: ThreadLocal<SimpleDateFormat> =
        ThreadLocal.withInitial { SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US) }

    private val logLock = Any()
    private val logBuffer = ArrayDeque<LogEntry>(MAX_LOG_LINES)

    private val processLock = Any()
    @Volatile
    private var currentProcess: Process? = null

    fun setWorkerState(state: WorkerState, detail: String) {
        _workerState.value = state
        _statusDetail.value = detail
    }

    fun setSelftestStatus(status: SelftestStatus) {
        _selftestStatus.value = status
    }

    fun setSupportedBackends(backends: List<String>) {
        capabilitiesQueried = true
        _supportedBackends.value = WorkerConfig.normalizeSupportedBackends(backends)
    }

    fun hasQueriedCapabilities(): Boolean = capabilitiesQueried

    fun updateDiagnostics(snapshot: SystemDiagnosticsSnapshot) {
        _diagnostics.value = snapshot
    }

    fun setAutoStopReason(reason: String?) {
        _autoStopReason.value = reason
    }

    fun updateUsbState(state: UsbBridgeState) {
        _usbState.value = state
    }

    fun resetUsbCounters() {
        usbRxBytesCounter.set(0L)
        usbTxBytesCounter.set(0L)
        usbActiveChannelsCounter.set(0)
    }

    fun addUsbRxBytes(delta: Long) {
        usbRxBytesCounter.addAndGet(delta)
    }

    fun addUsbTxBytes(delta: Long) {
        usbTxBytesCounter.addAndGet(delta)
    }

    fun setUsbActiveChannels(count: Int) {
        usbActiveChannelsCounter.set(count)
    }

    fun usbRxBytes(): Long = usbRxBytesCounter.get()

    fun usbTxBytes(): Long = usbTxBytesCounter.get()

    fun usbActiveChannels(): Int = usbActiveChannelsCounter.get()

    fun beginCacheOp() {
        val count = cacheBusyCount.incrementAndGet()
        _isCacheBusy.value = count > 0
    }

    fun endCacheOp() {
        val count = cacheBusyCount.updateAndGet { prev -> if (prev > 0) prev - 1 else 0 }
        _isCacheBusy.value = count > 0
    }

    fun setActiveProcess(process: Process?) {
        synchronized(processLock) {
            currentProcess = process
        }
    }

    fun clearActiveProcessIfSame(process: Process) {
        synchronized(processLock) {
            if (currentProcess === process) {
                currentProcess = null
            }
        }
    }

    fun getActiveProcess(): Process? = synchronized(processLock) { currentProcess }

    fun appendLog(rawLine: String, forceError: Boolean = false) {
        val line = rawLine.trimEnd('\r', '\n')
        if (line.isEmpty()) return
        val upper = line.uppercase(Locale.US)
        val isError = forceError ||
            upper.contains("ERROR") ||
            upper.contains("ERR:") ||
            upper.contains("FAIL") ||
            upper.contains("PANIC") ||
            upper.contains("FATAL") ||
            upper.contains("EXCEPTION")

        val ts = logTimeFormat.get()!!.format(Date())
        val entry = LogEntry(
            timestamp = ts,
            message = line,
            isError = isError,
        )
        synchronized(logLock) {
            if (logBuffer.size >= MAX_LOG_LINES) {
                logBuffer.removeFirst()
            }
            logBuffer.addLast(entry)
        }
        _logVersion.value = _logVersion.value + 1L
    }

    fun clearLogs() {
        synchronized(logLock) {
            logBuffer.clear()
        }
        _logVersion.value = _logVersion.value + 1L
    }

    fun getFilteredLogs(filter: LogFilter): List<LogEntry> {
        synchronized(logLock) {
            return when (filter) {
                LogFilter.ALL -> logBuffer.toList()
                LogFilter.ERRORS -> logBuffer.filter { it.isError }
            }
        }
    }

    fun formatFilteredLogsText(filter: LogFilter): String {
        val entries = getFilteredLogs(filter)
        if (entries.isEmpty()) return ""
        return entries.joinToString("\n") { it.formatLine() }
    }

    fun exportLogsToFile(context: Context, filter: LogFilter): File {
        val logsDir = File(context.cacheDir, "logs")
        if (!logsDir.exists()) {
            logsDir.mkdirs()
        }
        val stamp = exportTimeFormat.get()!!.format(Date())
        val outFile = File(logsDir, "accord-logs-$stamp.txt")
        val content = formatFilteredLogsText(filter).ifEmpty { "(no logs)" }
        outFile.writeText(content + "\n", StandardCharsets.UTF_8)
        return outFile
    }

    fun refreshPairedHosts(binaryManager: NativeBinaryManager) {
        if (!binaryManager.accordBinary.isFile) {
            _pairedHosts.value = emptyList()
            return
        }
        try {
            val res = binaryManager.runShortCommand(binaryManager.buildLinkLsCommand(), timeoutSeconds = 10L)
            if (res.exitCode != 0) {
                if (res.stderr.isNotBlank()) {
                    appendLog("link ls failed (exit ${res.exitCode}): ${res.stderr.trim()}", forceError = true)
                }
                return
            }
            val parsed = parseLinkLsJson(res.stdout)
            _pairedHosts.value = parsed
        } catch (e: Exception) {
            appendLog("Failed to list paired hosts: ${e.message}", forceError = true)
        }
    }

    fun refreshCacheStats(binaryManager: NativeBinaryManager) {
        binaryManager.ensureDirectories()
        val epBytes = SystemDiagnostics.directorySizeBytes(binaryManager.epCacheDir)
        _storageUsage.value = StorageUsage(epCacheBytes = epBytes)

        if (!binaryManager.accordBinary.isFile) {
            val fallbackBytes = SystemDiagnostics.directorySizeBytes(binaryManager.stageCacheDir)
            _stageCache.value = StageCacheReport(totalBytes = fallbackBytes)
            return
        }

        try {
            val res = binaryManager.runShortCommand(binaryManager.buildCacheLsCommand(), timeoutSeconds = 10L)
            if (res.exitCode == 0) {
                _stageCache.value = parseCacheLsJson(res.stdout)
                return
            }
        } catch (_: Exception) {
            // Fall back to direct directory size inspection.
        }
        val fallbackBytes = SystemDiagnostics.directorySizeBytes(binaryManager.stageCacheDir)
        _stageCache.value = StageCacheReport(totalBytes = fallbackBytes)
    }

    private fun parseLinkLsJson(rawJson: String): List<PairedHostEntry> {
        val trimmed = rawJson.trim()
        if (trimmed.isEmpty()) return emptyList()
        val root = JSONObject(trimmed)
        val arr = root.optJSONArray("worker_links") ?: return emptyList()
        val out = ArrayList<PairedHostEntry>(arr.length())
        for (i in 0 until arr.length()) {
            val obj = arr.optJSONObject(i) ?: continue
            out.add(
                PairedHostEntry(
                    hostId = obj.optString("host_id", ""),
                    islandId = obj.optString("island_id", ""),
                    cacheDir = obj.optString("cache_dir", ""),
                    isLastHost = obj.optBoolean("is_last_host", false),
                )
            )
        }
        return out
    }

    private fun parseCacheLsJson(rawJson: String): StageCacheReport {
        val trimmed = rawJson.trim()
        if (trimmed.isEmpty()) return StageCacheReport()
        val root = JSONObject(trimmed)
        return StageCacheReport(
            totalBytes = root.optLong("total_bytes", 0L),
            sliceCount = root.optInt("slice_count", 0),
            tempCount = root.optInt("temp_count", 0),
        )
    }
}
