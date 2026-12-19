package com.pokanymous.accord

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ServiceInfo
import android.hardware.usb.UsbAccessory
import android.hardware.usb.UsbManager
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.withLock
import java.io.BufferedReader
import java.io.InputStreamReader
import java.nio.charset.StandardCharsets
import java.util.Locale

class WorkerForegroundService : Service() {

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    private lateinit var binaryManager: NativeBinaryManager
    private lateinit var usbBridge: UsbAccessoryBridge

    private val lockGuard = Any()
    private val notifLock = Any()

    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private var lastNotificationText: String? = null

    private var processWatchJob: Job? = null
    private var guardMonitorJob: Job? = null

    @Volatile
    private var activeProcessIsAgent: Boolean = false

    @Volatile
    private var isForegroundActive: Boolean = false

    @Volatile
    private var lastStartId: Int = -1

    private val usbPermissionReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent?.action != UsbAccessoryBridge.actionUsbPermission(this@WorkerForegroundService)) {
                return
            }
            serviceScope.launch {
                WorkerRuntime.lifecycleMutex.withLock {
                    usbBridge.handlePermissionResult(intent)
                    if (usbBridge.isActiveOrWaiting()) {
                        acquireWakeLockOnly()
                        refreshLiveNotification()
                    } else {
                        releaseLocksIfIdle()
                        finishServiceIfIdleLocked()
                    }
                }
            }
        }
    }

    private val usbDetachedReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent?.action != UsbManager.ACTION_USB_ACCESSORY_DETACHED) {
                return
            }
            val detached = UsbAccessoryBridge.extractAccessory(intent)
            serviceScope.launch {
                usbBridge.handleAccessoryDetached(detached)
            }
        }
    }

    override fun onCreate() {
        super.onCreate()
        binaryManager = NativeBinaryManager(this)
        binaryManager.ensureDirectories()
        createNotificationChannel()

        val usbNotifKeyLock = Any()
        var lastUsbNotifKey: Pair<UsbBridgeStatus, String?>? = null
        usbBridge = UsbAccessoryBridge(
            context = this,
            onStateChanged = { state ->
                WorkerRuntime.updateUsbState(state)
                val key = state.status to state.accessoryLabel
                val changed = synchronized(usbNotifKeyLock) {
                    if (key != lastUsbNotifKey) {
                        lastUsbNotifKey = key
                        true
                    } else {
                        false
                    }
                }
                if (changed) {
                    serviceScope.launch { refreshLiveNotification() }
                }
            },
            onBridgeStopped = {
                serviceScope.launch {
                    WorkerRuntime.lifecycleMutex.withLock {
                        releaseLocksIfIdle()
                        refreshLiveNotification()
                        finishServiceIfIdleLocked()
                    }
                }
            },
        )

        ContextCompat.registerReceiver(
            this,
            usbPermissionReceiver,
            IntentFilter(UsbAccessoryBridge.actionUsbPermission(this)),
            ContextCompat.RECEIVER_NOT_EXPORTED,
        )
        ContextCompat.registerReceiver(
            this,
            usbDetachedReceiver,
            IntentFilter(UsbManager.ACTION_USB_ACCESSORY_DETACHED),
            ContextCompat.RECEIVER_EXPORTED,
        )
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        lastStartId = startId
        val action = intent?.action
        when (action) {
            ACTION_START_AGENT -> {
                promoteToForeground("Starting Accord Standby…")
                serviceScope.launch { startStandbyAgent() }
            }

            ACTION_PAIR_AND_START_AGENT -> {
                val hostAddr = intent.getStringExtra(EXTRA_HOST_ADDR).orEmpty().trim()
                val joinCode = intent.getStringExtra(EXTRA_JOIN_CODE).orEmpty().trim()
                promoteToForeground("Pairing with host…")
                serviceScope.launch { pairAndStartAgent(hostAddr, joinCode) }
            }

            ACTION_RUN_SELFTEST -> {
                promoteToForeground("Testing Engine…")
                serviceScope.launch { runEngineSelftest() }
            }

            ACTION_USB_CONNECT -> {
                val accessory = UsbAccessoryBridge.extractAccessory(intent)
                promoteToForeground("Connecting USB AOA bridge…")
                serviceScope.launch { connectUsbBridge(accessory) }
            }

            ACTION_USB_DISCONNECT -> {
                serviceScope.launch { disconnectUsbBridge() }
            }

            ACTION_STOP_WORKER -> {
                val stopAll = intent.getBooleanExtra(EXTRA_STOP_ALL, false)
                serviceScope.launch {
                    if (stopAll) {
                        usbBridge.disconnect("Stopped from notification")
                    }
                    stopActiveWorker(reason = "Stopped by user", isAutoStop = false)
                }
            }

            else -> {
                if (!WorkerRuntime.workerState.value.isRunning && !usbBridge.isActiveOrWaiting()) {
                    stopSelfResult(startId)
                }
            }
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        try {
            unregisterReceiver(usbPermissionReceiver)
        } catch (_: Exception) {
            // Ignore if not registered.
        }
        try {
            unregisterReceiver(usbDetachedReceiver)
        } catch (_: Exception) {
            // Ignore if not registered.
        }

        val proc = WorkerRuntime.getActiveProcess()
        val isAgent = activeProcessIsAgent
        if (proc != null) {
            WorkerRuntime.clearActiveProcessIfSame(proc)
        }
        guardMonitorJob?.cancel()
        guardMonitorJob = null
        processWatchJob?.cancel()
        processWatchJob = null
        activeProcessIsAgent = false
        synchronized(notifLock) {
            isForegroundActive = false
            lastNotificationText = null
        }

        releaseLocksForce()
        if (WorkerRuntime.selftestStatus.value == SelftestStatus.RUNNING) {
            WorkerRuntime.setSelftestStatus(SelftestStatus.NOT_RUN)
        }
        WorkerRuntime.setWorkerState(WorkerState.IDLE, "Idle")
        serviceScope.cancel()

        val bridgeRef = usbBridge
        // Avoid blocking the Main Thread with socket I/O, USB fd close, or process waitFor() in onDestroy().
        Thread(
            {
                bridgeRef.disconnect("Service destroyed")
                if (proc != null) {
                    binaryManager.terminateProcessGracefully(
                        proc,
                        tryAgentControlStop = isAgent,
                        waitMillis = 2000L,
                    )
                }
            },
            "accord-teardown",
        ).start()

        super.onDestroy()
    }

    private suspend fun connectUsbBridge(accessory: UsbAccessory?) {
        WorkerRuntime.lifecycleMutex.withLock {
            val active = usbBridge.requestConnect(accessory)
            if (active) {
                acquireWakeLockOnly()
                refreshLiveNotification()
            } else {
                releaseLocksIfIdle()
                finishServiceIfIdleLocked()
            }
        }
    }

    private suspend fun disconnectUsbBridge() {
        usbBridge.disconnect("Disconnected by user")
        WorkerRuntime.lifecycleMutex.withLock {
            releaseLocksIfIdle()
            refreshLiveNotification()
            finishServiceIfIdleLocked()
        }
    }

    private suspend fun startStandbyAgent() {
        WorkerRuntime.lifecycleMutex.withLock {
            if (WorkerRuntime.isCacheBusy.value) {
                WorkerRuntime.appendLog("Cannot start Standby while cache cleanup is in progress.", forceError = true)
                finishServiceIfIdleLocked()
                return
            }
            if (WorkerRuntime.workerState.value.isRunning) {
                WorkerRuntime.appendLog("A node process is already running; stop it first.")
                return
            }

            val supportedBackends = resolveSupportedBackends()
            val hexagonSupported = WorkerConfig.supportsHexagon(supportedBackends)
            val rawConfig = WorkerConfig.load(this)
            val resolvedBackend = WorkerConfig.resolveBackendSelection(rawConfig.backend, supportedBackends)
            val config = if (resolvedBackend != rawConfig.backend) {
                rawConfig.copy(backend = resolvedBackend).also { WorkerConfig.save(this, it) }
            } else {
                rawConfig
            }
            val portCheck = WorkerConfig.validatePortsForSubmit(
                config.bindPort.toString(),
                config.stagePort.toString(),
                config.expertPort.toString(),
            )
            if (!portCheck.isValid) {
                WorkerRuntime.appendLog(portCheck.firstError ?: "Invalid port configuration.", forceError = true)
                finishServiceIfIdleLocked()
                return
            }
            if (!prepareBinariesAndLocalToml(config)) {
                finishServiceIfIdleLocked()
                return
            }

            val cmd = binaryManager.buildStandbyAgentCommand(config)
            WorkerRuntime.setAutoStopReason(null)
            val transcodeSuffix = if (hexagonSupported) {
                ", hexagonTranscode=${config.hexagonTranscode.cliValue}"
            } else {
                ""
            }
            WorkerRuntime.appendLog(
                "Starting Accord Standby on 0.0.0.0:${config.bindPort} " +
                    "(backend=${config.backend}$transcodeSuffix, " +
                    "threads=${config.epThreads}, " +
                    "ssdCache=${if (config.epCacheEnabled) "on" else "off"}, plugin=${binaryManager.pluginName})"
            )
            launchManagedProcessLocked(
                command = cmd,
                config = config,
                hexagonSupported = hexagonSupported,
                targetState = WorkerState.STAGE_AGENT,
                detail = "Standby :${config.bindPort}",
                isAgent = true,
                refreshHostsOnPattern = false,
            )
        }
    }

    private suspend fun pairAndStartAgent(hostAddr: String, joinCode: String) {
        WorkerRuntime.lifecycleMutex.withLock {
            if (hostAddr.isEmpty() || joinCode.isEmpty()) {
                WorkerRuntime.appendLog("Pair Host requires both Host Address and Pair Code.", forceError = true)
                finishServiceIfIdleLocked()
                return
            }
            if (WorkerRuntime.isCacheBusy.value) {
                WorkerRuntime.appendLog("Cannot pair while cache cleanup is in progress.", forceError = true)
                finishServiceIfIdleLocked()
                return
            }

            // `accord link into` stays running in standby after pairing, so stop any active process first.
            if (WorkerRuntime.workerState.value.isRunning) {
                WorkerRuntime.appendLog("Stopping active process before pairing with $hostAddr…")
                stopActiveProcessLocked()
            }

            val supportedBackends = resolveSupportedBackends()
            val hexagonSupported = WorkerConfig.supportsHexagon(supportedBackends)
            val rawConfig = WorkerConfig.load(this)
            val resolvedBackend = WorkerConfig.resolveBackendSelection(rawConfig.backend, supportedBackends)
            val config = if (resolvedBackend != rawConfig.backend) {
                rawConfig.copy(backend = resolvedBackend).also { WorkerConfig.save(this, it) }
            } else {
                rawConfig
            }
            val portCheck = WorkerConfig.validatePortsForSubmit(
                config.bindPort.toString(),
                config.stagePort.toString(),
                config.expertPort.toString(),
            )
            if (!portCheck.isValid) {
                WorkerRuntime.appendLog(portCheck.firstError ?: "Invalid port configuration.", forceError = true)
                finishServiceIfIdleLocked()
                return
            }
            if (!prepareBinariesAndLocalToml(config)) {
                finishServiceIfIdleLocked()
                return
            }

            val cmd = binaryManager.buildPairAndStandbyCommand(config, hostAddr, joinCode)
            WorkerRuntime.setAutoStopReason(null)
            val transcodeSuffix = if (hexagonSupported) {
                ", hexagonTranscode=${config.hexagonTranscode.cliValue}"
            } else {
                ""
            }
            WorkerRuntime.appendLog(
                "Pairing with host $hostAddr as island '${config.islandName}' " +
                    "(bind 0.0.0.0:${config.bindPort}, backend=${config.backend}$transcodeSuffix)…"
            )
            launchManagedProcessLocked(
                command = cmd,
                config = config,
                hexagonSupported = hexagonSupported,
                targetState = WorkerState.STAGE_AGENT,
                detail = "Pairing… (waiting for host)",
                isAgent = true,
                refreshHostsOnPattern = true,
                pairedDetail = "Standby (paired) :${config.bindPort}",
            )
        }
    }

    private fun resolveSupportedBackends(): List<String> {
        if (!WorkerRuntime.hasQueriedCapabilities()) {
            val queried = binaryManager.querySupportedBackends()
            WorkerRuntime.setSupportedBackends(queried)
            return queried
        }
        return WorkerRuntime.supportedBackends.value
    }

    private suspend fun runEngineSelftest() {
        WorkerRuntime.lifecycleMutex.withLock {
            if (WorkerRuntime.isCacheBusy.value) {
                WorkerRuntime.appendLog("Cannot test engine while cache cleanup is in progress.", forceError = true)
                finishServiceIfIdleLocked()
                return
            }
            if (WorkerRuntime.workerState.value.isRunning) {
                WorkerRuntime.appendLog("Stop the active process before testing the engine.")
                return
            }

            val binaries = binaryManager.inspectBinaries()
            if (!binaries.enginePresent) {
                WorkerRuntime.setSelftestStatus(SelftestStatus.FAIL)
                WorkerRuntime.appendLog(
                    "Missing native engine binary: ${binaries.engineBinary.absolutePath}",
                    forceError = true
                )
                finishServiceIfIdleLocked()
                return
            }

            val supportedBackends = resolveSupportedBackends()
            val hexagonSupported = WorkerConfig.supportsHexagon(supportedBackends)
            val config = WorkerConfig.load(this)
            val backendArg = WorkerConfig.selftestBackendArg(config.backend, supportedBackends)
            val cmd = binaryManager.buildEngineSelftestCommand(config, supportedBackends)
            WorkerRuntime.setSelftestStatus(SelftestStatus.RUNNING)
            val transcodeSuffix = if (hexagonSupported && backendArg == "hexagon") {
                ", hexagonTranscode=${config.hexagonTranscode.cliValue}"
            } else {
                ""
            }
            WorkerRuntime.appendLog(
                "Running engine self-test (backend=$backendArg$transcodeSuffix, threads=${config.epThreads})…"
            )

            try {
                val process = binaryManager.createProcessBuilder(
                    command = cmd,
                    mergeStderr = true,
                    config = config,
                    hexagonSupported = hexagonSupported,
                ).start()
                WorkerRuntime.setActiveProcess(process)
                activeProcessIsAgent = false
                acquireLocks()
                WorkerRuntime.setWorkerState(WorkerState.SELFTEST, "Testing Engine…")
                updateNotification("Testing Engine ($backendArg)…")

                processWatchJob = serviceScope.launch {
                    var sawPassToken = false
                    try {
                        BufferedReader(
                            InputStreamReader(process.inputStream, StandardCharsets.UTF_8)
                        ).use { reader ->
                            reader.lineSequence().forEach { line ->
                                WorkerRuntime.appendLog(line)
                                val upper = line.uppercase(Locale.US)
                                if (upper.contains("[PASS]") || upper.contains("ALL PASS")) {
                                    sawPassToken = true
                                }
                            }
                        }
                    } catch (e: Exception) {
                        WorkerRuntime.appendLog("Engine self-test stream read ended: ${e.message}", forceError = true)
                    }

                    val exitCode = try {
                        process.waitFor()
                    } catch (_: InterruptedException) {
                        -1
                    }
                    val passed = exitCode == 0 && sawPassToken
                    WorkerRuntime.setSelftestStatus(if (passed) SelftestStatus.PASS else SelftestStatus.FAIL)
                    WorkerRuntime.appendLog(
                        if (passed) {
                            "Engine self-test PASSED (exit=0)."
                        } else {
                            "Engine self-test FAILED (exit=$exitCode, passMarker=$sawPassToken)."
                        },
                        forceError = !passed
                    )

                    WorkerRuntime.lifecycleMutex.withLock {
                        onProcessExitedLocked(process)
                    }
                }
            } catch (e: Exception) {
                WorkerRuntime.setSelftestStatus(SelftestStatus.FAIL)
                WorkerRuntime.appendLog("Failed to launch engine self-test: ${e.message}", forceError = true)
                finishServiceIfIdleLocked()
            }
        }
    }

    private fun prepareBinariesAndLocalToml(config: WorkerConfig): Boolean {
        val binaries = binaryManager.inspectBinaries()
        if (!binaries.accordPresent) {
            WorkerRuntime.appendLog(
                "Missing native accord CLI binary: ${binaries.accordBinary.absolutePath}",
                forceError = true
            )
            return false
        }
        val linkResult = binaryManager.syncEnginePluginSymlink()
        if (linkResult.isFailure) {
            WorkerRuntime.appendLog(
                linkResult.exceptionOrNull()?.message ?: "Failed to symlink engine plugin binary",
                forceError = true
            )
            return false
        }
        return try {
            binaryManager.syncLocalToml(config)
            true
        } catch (e: Exception) {
            WorkerRuntime.appendLog("Failed to sync local.toml: ${e.message}", forceError = true)
            false
        }
    }

    private fun launchManagedProcessLocked(
        command: List<String>,
        config: WorkerConfig,
        hexagonSupported: Boolean,
        targetState: WorkerState,
        detail: String,
        isAgent: Boolean,
        refreshHostsOnPattern: Boolean,
        pairedDetail: String? = null,
    ) {
        try {
            val process = binaryManager.createProcessBuilder(
                command = command,
                mergeStderr = true,
                config = config,
                hexagonSupported = hexagonSupported,
            ).start()
            WorkerRuntime.setActiveProcess(process)
            activeProcessIsAgent = isAgent
            acquireLocks()
            WorkerRuntime.setWorkerState(targetState, detail)
            updateNotification(buildLiveSummaryText(detail))
            startGuardMonitorLocked()

            processWatchJob = serviceScope.launch {
                var refreshedAfterPair = false
                var transitionedToPaired = false
                try {
                    BufferedReader(
                        InputStreamReader(process.inputStream, StandardCharsets.UTF_8)
                    ).use { reader ->
                        reader.lineSequence().forEach { line ->
                            WorkerRuntime.appendLog(line)
                            if (pairedDetail != null && !transitionedToPaired && line.contains("Linked as ")) {
                                transitionedToPaired = true
                                if (WorkerRuntime.getActiveProcess() === process) {
                                    WorkerRuntime.setWorkerState(targetState, pairedDetail)
                                    refreshLiveNotification()
                                }
                            }
                            if (refreshHostsOnPattern && !refreshedAfterPair) {
                                val lower = line.lowercase(Locale.US)
                                if (line.contains("Linked as ") || lower.contains("paired") || lower.contains("standby") || lower.contains("listening")) {
                                    refreshedAfterPair = true
                                    serviceScope.launch {
                                        delay(400L)
                                        WorkerRuntime.refreshPairedHosts(binaryManager)
                                    }
                                }
                            }
                        }
                    }
                } catch (e: Exception) {
                    WorkerRuntime.appendLog("Process log stream closed: ${e.message}")
                }

                val exitCode = try {
                    process.waitFor()
                } catch (_: InterruptedException) {
                    -1
                }
                WorkerRuntime.appendLog(
                    "Node process exited (code=$exitCode).",
                    forceError = exitCode != 0
                )

                WorkerRuntime.lifecycleMutex.withLock {
                    onProcessExitedLocked(process)
                }
            }
        } catch (e: Exception) {
            WorkerRuntime.appendLog("Failed to launch node process: ${e.message}", forceError = true)
            finishServiceIfIdleLocked()
        }
    }

    private suspend fun stopActiveWorker(reason: String, isAutoStop: Boolean) {
        WorkerRuntime.lifecycleMutex.withLock {
            if (isAutoStop) {
                WorkerRuntime.setAutoStopReason(reason)
                WorkerRuntime.appendLog("AUTO-STOP: $reason", forceError = true)
            } else {
                WorkerRuntime.appendLog(reason)
            }
            stopActiveProcessLocked()
            finishServiceIfIdleLocked()
        }
    }

    private suspend fun stopActiveProcessLocked() {
        guardMonitorJob?.cancel()
        guardMonitorJob = null

        val proc = WorkerRuntime.getActiveProcess()
        val isAgent = activeProcessIsAgent
        if (proc != null) {
            binaryManager.terminateProcessGracefully(proc, tryAgentControlStop = isAgent)
            WorkerRuntime.clearActiveProcessIfSame(proc)
        }
        processWatchJob?.cancel()
        processWatchJob = null
        activeProcessIsAgent = false

        if (WorkerRuntime.selftestStatus.value == SelftestStatus.RUNNING) {
            WorkerRuntime.setSelftestStatus(SelftestStatus.NOT_RUN)
        }
        WorkerRuntime.setWorkerState(WorkerState.IDLE, "Idle")
        releaseLocksIfIdle()
        refreshLiveNotification()
        WorkerRuntime.refreshPairedHosts(binaryManager)
        WorkerRuntime.refreshCacheStats(binaryManager)
    }

    private fun onProcessExitedLocked(exitedProcess: Process) {
        if (WorkerRuntime.getActiveProcess() !== exitedProcess) {
            return
        }
        WorkerRuntime.clearActiveProcessIfSame(exitedProcess)
        guardMonitorJob?.cancel()
        guardMonitorJob = null
        activeProcessIsAgent = false

        if (WorkerRuntime.selftestStatus.value == SelftestStatus.RUNNING) {
            WorkerRuntime.setSelftestStatus(SelftestStatus.NOT_RUN)
        }
        WorkerRuntime.setWorkerState(WorkerState.IDLE, "Idle")
        releaseLocksIfIdle()
        refreshLiveNotification()
        WorkerRuntime.refreshPairedHosts(binaryManager)
        WorkerRuntime.refreshCacheStats(binaryManager)
        finishServiceIfIdleLocked()
    }

    private fun finishServiceIfIdleLocked() {
        if (!WorkerRuntime.workerState.value.isRunning && !usbBridge.isActiveOrWaiting()) {
            val targetStartId = lastStartId
            val stopped = if (targetStartId > 0) {
                stopSelfResult(targetStartId)
            } else {
                stopSelf()
                true
            }
            if (stopped && isForegroundActive) {
                synchronized(notifLock) {
                    if (isForegroundActive) {
                        ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
                        isForegroundActive = false
                        lastNotificationText = null
                    }
                }
            }
        }
    }

    private fun startGuardMonitorLocked() {
        guardMonitorJob?.cancel()
        guardMonitorJob = serviceScope.launch {
            while (isActive && WorkerRuntime.workerState.value.isRunning) {
                val diag = SystemDiagnostics.collect(this@WorkerForegroundService)
                WorkerRuntime.updateDiagnostics(diag)
                val config = WorkerConfig.load(this@WorkerForegroundService)

                val detail = buildLiveSummaryText(WorkerRuntime.statusDetail.value)
                val batLabel = if (diag.batteryPercent >= 0) "${diag.batteryPercent}%" else "--%"
                val chgLabel = if (diag.isCharging) "charging" else "battery"
                updateNotification("$detail • ${diag.thermalLevel.label} • $batLabel ($chgLabel)")

                if (config.thermalGuardEnabled && diag.thermalLevel.isSevereOrWorse) {
                    val reason = "Thermal status reached ${diag.thermalLevel.label}; node stopped to protect device."
                    serviceScope.launch { stopActiveWorker(reason, isAutoStop = true) }
                    break
                }

                if (config.chargingGuardEnabled &&
                    !diag.isCharging &&
                    diag.batteryPercent in 0 until config.lowBatteryPercent
                ) {
                    val reason =
                        "Battery dropped to ${diag.batteryPercent}% while unplugged (threshold ${config.lowBatteryPercent}%); node stopped."
                    serviceScope.launch { stopActiveWorker(reason, isAutoStop = true) }
                    break
                }

                delay(GUARD_POLL_INTERVAL_MS)
            }
        }
    }

    private fun acquireWakeLockOnly() {
        synchronized(lockGuard) {
            try {
                if (wakeLock == null) {
                    val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager
                    wakeLock = pm?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Accord::WakeLock")?.apply {
                        setReferenceCounted(false)
                    }
                }
                if (wakeLock?.isHeld == false) {
                    wakeLock?.acquire()
                }
            } catch (_: Exception) {
                // Best-effort lock acquisition.
            }
        }
    }

    private fun acquireLocks() {
        synchronized(lockGuard) {
            acquireWakeLockOnly()

            try {
                if (wifiLock == null) {
                    val wm = applicationContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
                    val lockMode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        WifiManager.WIFI_MODE_FULL_LOW_LATENCY
                    } else {
                        @Suppress("DEPRECATION")
                        WifiManager.WIFI_MODE_FULL_HIGH_PERF
                    }
                    wifiLock = wm?.createWifiLock(lockMode, "Accord::WifiLock")?.apply {
                        setReferenceCounted(false)
                    }
                }
                if (wifiLock?.isHeld == false) {
                    wifiLock?.acquire()
                }
            } catch (_: Exception) {
                // Some emulators or devices without Wi-Fi may not support WifiLock.
            }
        }
    }

    private fun releaseLocksIfIdle() {
        synchronized(lockGuard) {
            if (!WorkerRuntime.workerState.value.isRunning) {
                try {
                    if (wifiLock?.isHeld == true) {
                        wifiLock?.release()
                    }
                } catch (_: Exception) {
                    // Ignore already-released lock.
                }
            }
            if (!WorkerRuntime.workerState.value.isRunning && !usbBridge.isActiveOrWaiting()) {
                try {
                    if (wakeLock?.isHeld == true) {
                        wakeLock?.release()
                    }
                } catch (_: Exception) {
                    // Ignore already-released lock.
                }
            }
        }
    }

    private fun releaseLocksForce() {
        synchronized(lockGuard) {
            try {
                if (wakeLock?.isHeld == true) {
                    wakeLock?.release()
                }
            } catch (_: Exception) {
                // Ignore already-released lock.
            }
            try {
                if (wifiLock?.isHeld == true) {
                    wifiLock?.release()
                }
            } catch (_: Exception) {
                // Ignore already-released lock.
            }
        }
    }

    private fun buildLiveSummaryText(fallback: String): String {
        val workerRunning = WorkerRuntime.workerState.value.isRunning
        val usb = WorkerRuntime.usbState.value
        val usbSuffix = when (usb.status) {
            UsbBridgeStatus.CONNECTED -> "USB AOA (${usb.accessoryLabel ?: "Connected"})"
            UsbBridgeStatus.WAITING_PERMISSION -> "USB AOA (Waiting Permission)"
            else -> null
        }
        return when {
            workerRunning && usbSuffix != null -> "${WorkerRuntime.statusDetail.value} • $usbSuffix"
            workerRunning -> WorkerRuntime.statusDetail.value
            usbSuffix != null -> usbSuffix
            else -> fallback
        }
    }

    private fun refreshLiveNotification() {
        if (!isForegroundActive) return
        if (!WorkerRuntime.workerState.value.isRunning && !usbBridge.isActiveOrWaiting()) return
        updateNotification(buildLiveSummaryText(getString(R.string.app_name)))
    }

    private fun promoteToForeground(contentText: String) {
        val effectiveText = if (isForegroundActive &&
            (WorkerRuntime.workerState.value.isRunning || usbBridge.isActiveOrWaiting())
        ) {
            buildLiveSummaryText(contentText)
        } else {
            contentText
        }
        val notification = buildNotification(effectiveText)
        val serviceType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE
        } else {
            0
        }
        synchronized(notifLock) {
            ServiceCompat.startForeground(this, NOTIFICATION_ID, notification, serviceType)
            isForegroundActive = true
            lastNotificationText = effectiveText
        }
    }

    private fun updateNotification(contentText: String) {
        if (!isForegroundActive) return
        synchronized(notifLock) {
            if (!isForegroundActive) return
            if (contentText == lastNotificationText) return
            val nm = getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return
            lastNotificationText = contentText
            nm.notify(NOTIFICATION_ID, buildNotification(contentText))
        }
    }

    private fun buildNotification(contentText: String): Notification {
        val openIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val contentPendingIntent = PendingIntent.getActivity(
            this,
            REQ_OPEN_APP,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        val stopIntent = Intent(this, WorkerForegroundService::class.java).apply {
            action = ACTION_STOP_WORKER
            putExtra(EXTRA_STOP_ALL, true)
        }
        val stopPendingIntent = PendingIntent.getService(
            this,
            REQ_STOP_WORKER,
            stopIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_stat_accord)
            .setContentTitle(getString(R.string.app_name))
            .setContentText(contentText)
            .setStyle(NotificationCompat.BigTextStyle().bigText(contentText))
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(contentPendingIntent)
            .addAction(0, getString(R.string.notif_action_stop), stopPendingIntent)
            .build()
    }

    private fun createNotificationChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return
        val channel = NotificationChannel(
            CHANNEL_ID,
            getString(R.string.notif_channel_name),
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = getString(R.string.notif_channel_desc)
            setShowBadge(false)
        }
        nm.createNotificationChannel(channel)
    }

    companion object {
        private const val CHANNEL_ID = "accord_service"
        private const val NOTIFICATION_ID = 47801
        private const val REQ_OPEN_APP = 1001
        private const val REQ_STOP_WORKER = 1002
        private const val GUARD_POLL_INTERVAL_MS = 5000L

        const val ACTION_START_AGENT = "com.pokanymous.accord.action.START_AGENT"
        const val ACTION_PAIR_AND_START_AGENT = "com.pokanymous.accord.action.PAIR_AND_START_AGENT"
        const val ACTION_RUN_SELFTEST = "com.pokanymous.accord.action.RUN_SELFTEST"
        const val ACTION_USB_CONNECT = "com.pokanymous.accord.action.USB_CONNECT"
        const val ACTION_USB_DISCONNECT = "com.pokanymous.accord.action.USB_DISCONNECT"
        const val ACTION_STOP_WORKER = "com.pokanymous.accord.action.STOP_WORKER"

        const val EXTRA_HOST_ADDR = "extra_host_addr"
        const val EXTRA_JOIN_CODE = "extra_join_code"
        const val EXTRA_STOP_ALL = "extra_stop_all"

        fun startStandbyAgent(context: Context) {
            val intent = Intent(context, WorkerForegroundService::class.java).apply {
                action = ACTION_START_AGENT
            }
            ContextCompat.startForegroundService(context, intent)
        }

        fun startPairAndAgent(context: Context, hostAddr: String, joinCode: String) {
            val intent = Intent(context, WorkerForegroundService::class.java).apply {
                action = ACTION_PAIR_AND_START_AGENT
                putExtra(EXTRA_HOST_ADDR, hostAddr)
                putExtra(EXTRA_JOIN_CODE, joinCode)
            }
            ContextCompat.startForegroundService(context, intent)
        }

        fun runEngineSelftest(context: Context) {
            val intent = Intent(context, WorkerForegroundService::class.java).apply {
                action = ACTION_RUN_SELFTEST
            }
            ContextCompat.startForegroundService(context, intent)
        }

        fun stopWorker(context: Context) {
            val intent = Intent(context, WorkerForegroundService::class.java).apply {
                action = ACTION_STOP_WORKER
                putExtra(EXTRA_STOP_ALL, false)
            }
            context.startService(intent)
        }

        fun connectUsb(context: Context, accessory: UsbAccessory? = null) {
            val intent = Intent(context, WorkerForegroundService::class.java).apply {
                action = ACTION_USB_CONNECT
                if (accessory != null) {
                    putExtra(UsbManager.EXTRA_ACCESSORY, accessory)
                }
            }
            ContextCompat.startForegroundService(context, intent)
        }

        fun disconnectUsb(context: Context) {
            val intent = Intent(context, WorkerForegroundService::class.java).apply {
                action = ACTION_USB_DISCONNECT
            }
            context.startService(intent)
        }
    }
}
