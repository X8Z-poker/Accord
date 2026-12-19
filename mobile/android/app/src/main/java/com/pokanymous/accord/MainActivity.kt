package com.pokanymous.accord

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.drawable.GradientDrawable
import android.hardware.usb.UsbManager
import android.os.Build
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.core.widget.doAfterTextChanged
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.google.android.material.button.MaterialButton
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.card.MaterialCardView
import com.google.android.material.chip.Chip
import com.google.android.material.chip.ChipDrawable
import com.google.android.material.chip.ChipGroup
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.textfield.TextInputEditText
import com.google.android.material.textfield.TextInputLayout
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.util.Locale

class MainActivity : AppCompatActivity() {

    private lateinit var binaryManager: NativeBinaryManager

    private var currentConfig: WorkerConfig = WorkerConfig()
    private var supportedBackends: List<String> = WorkerConfig.DEFAULT_SUPPORTED_BACKENDS
    private var currentBackendChoices: List<String> = emptyList()
    private var currentLogFilter: LogFilter = LogFilter.ALL
    private var isStandbyOverlayActive: Boolean = false
    private var logsDirtyWhileStandby: Boolean = false
    private var diagnosticsDirtyWhileStandby: Boolean = false
    private var lastLogRenderMs: Long = 0L
    private var pendingLogRenderJob: Job? = null
    private var lastRenderedUsbRx: Long = -1L
    private var lastRenderedUsbTx: Long = -1L
    private var lastRenderedUsbChannels: Int = -1
    private var isAdvancedExpanded: Boolean = false
    private var isApplyingUiValues: Boolean = false
    private var binaryWarningMessage: String? = null

    // Header & banners
    private lateinit var contentColumn: LinearLayout
    private lateinit var tvStatusPill: TextView
    private lateinit var cardWarningBanner: MaterialCardView
    private lateinit var tvWarningBanner: TextView

    // Primary Control Card
    private lateinit var btnToggleStandby: MaterialButton
    private lateinit var btnPairHost: MaterialButton
    private lateinit var btnLowPowerStandby: MaterialButton
    private lateinit var btnRefreshPairedHosts: MaterialButton
    private lateinit var tvPairedHosts: TextView

    // USB AOA Direct Bridge
    private lateinit var tvUsbStatusBadge: TextView
    private lateinit var tvUsbDetail: TextView
    private lateinit var tvUsbCounters: TextView
    private lateinit var switchUsbAutoConnect: MaterialSwitch
    private lateinit var btnUsbConnect: MaterialButton
    private lateinit var btnUsbDisconnect: MaterialButton

    // Diagnostics
    private lateinit var btnRefreshDiagnostics: MaterialButton
    private lateinit var tvDiagRam: TextView
    private lateinit var tvDiagThermal: TextView
    private lateinit var tvDiagBattery: TextView
    private lateinit var switchThermalGuard: MaterialSwitch
    private lateinit var switchChargingGuard: MaterialSwitch
    private lateinit var etLowBatteryPct: TextInputEditText

    // Collapsible Advanced Settings
    private lateinit var layoutAdvancedHeader: LinearLayout
    private lateinit var tvAdvancedToggle: TextView
    private lateinit var layoutAdvancedBody: LinearLayout
    private lateinit var tilIslandName: TextInputLayout
    private lateinit var etIslandName: TextInputEditText
    private lateinit var tilBindPort: TextInputLayout
    private lateinit var etBindPort: TextInputEditText
    private lateinit var tilStagePort: TextInputLayout
    private lateinit var etStagePort: TextInputEditText
    private lateinit var tilExpertPort: TextInputLayout
    private lateinit var etExpertPort: TextInputEditText
    private lateinit var chipGroupBackend: ChipGroup
    private lateinit var layoutHexagonTranscode: LinearLayout
    private lateinit var toggleHexagonTranscode: MaterialButtonToggleGroup
    private lateinit var btnTranscodeOff: MaterialButton
    private lateinit var btnTranscodeLossless: MaterialButton
    private lateinit var btnTranscodeApprox: MaterialButton
    private lateinit var tvHexagonTranscodeHint: TextView
    private lateinit var etEpThreads: TextInputEditText
    private lateinit var switchEpCache: MaterialSwitch
    private lateinit var tilEpCacheMaxGib: TextInputLayout
    private lateinit var etEpCacheMaxGib: TextInputEditText
    private lateinit var tvEpCacheSize: TextView
    private lateinit var btnClearEpCache: MaterialButton
    private lateinit var tvStageCacheInfo: TextView
    private lateinit var btnClearStageCache: MaterialButton
    private lateinit var btnUnlinkAll: MaterialButton
    private lateinit var btnRunSelftest: MaterialButton
    private lateinit var tvSelftestBadge: TextView

    // Standby Overlay & Logs & Footer
    private lateinit var standbyOverlay: FrameLayout
    private lateinit var switchAutoScroll: MaterialSwitch
    private lateinit var chipGroupLogFilter: ChipGroup
    private lateinit var btnCopyLogs: MaterialButton
    private lateinit var btnShareLogs: MaterialButton
    private lateinit var btnClearLogs: MaterialButton
    private lateinit var scrollLogViewer: ScrollView
    private lateinit var tvLogContent: TextView
    private lateinit var tvFooter: TextView

    private val requestNotificationPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { _ ->
            // Notification permission is optional for execution; service still runs in foreground.
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        binaryManager = NativeBinaryManager(this)

        bindViews()
        applyEdgeToEdgeInsets()
        loadInitialConfigIntoViews()
        setupListeners()
        setupBackHandler()
        maybeRequestNotificationPermission()
        initializeEnvironmentAsync()
        observeRuntimeState()
        handleUsbIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleUsbIntent(intent)
    }

    private fun handleUsbIntent(intent: Intent?) {
        if (intent?.action != UsbManager.ACTION_USB_ACCESSORY_ATTACHED) return
        val accessory = UsbAccessoryBridge.extractAccessory(intent) ?: return
        if (!UsbAccessoryBridge.isMatchingAccordAccessory(accessory)) return
        if (currentConfig.usbAoaAutoConnect) {
            if (currentConfig.stagePort <= 0 || currentConfig.expertPort <= 0) {
                val msg = "USB AOA requires fixed non-zero Stage and Expert ports (1..65535); auto-connect skipped."
                WorkerRuntime.appendLog(msg, forceError = true)
                Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
                return
            }
            WorkerRuntime.appendLog("USB AOA attached (${UsbAccessoryBridge.formatAccessoryLabel(accessory)}); auto-connecting…")
            WorkerForegroundService.connectUsb(this, accessory)
        } else {
            WorkerRuntime.appendLog("USB AOA attached (${UsbAccessoryBridge.formatAccessoryLabel(accessory)}); auto-connect is OFF.")
        }
    }

    private fun bindViews() {
        contentColumn = findViewById(R.id.contentColumn)
        tvStatusPill = findViewById(R.id.tvStatusPill)
        cardWarningBanner = findViewById(R.id.cardWarningBanner)
        tvWarningBanner = findViewById(R.id.tvWarningBanner)

        btnToggleStandby = findViewById(R.id.btnToggleStandby)
        btnPairHost = findViewById(R.id.btnPairHost)
        btnLowPowerStandby = findViewById(R.id.btnLowPowerStandby)
        btnRefreshPairedHosts = findViewById(R.id.btnRefreshPairedHosts)
        tvPairedHosts = findViewById(R.id.tvPairedHosts)

        tvUsbStatusBadge = findViewById(R.id.tvUsbStatusBadge)
        tvUsbDetail = findViewById(R.id.tvUsbDetail)
        tvUsbCounters = findViewById(R.id.tvUsbCounters)
        switchUsbAutoConnect = findViewById(R.id.switchUsbAutoConnect)
        btnUsbConnect = findViewById(R.id.btnUsbConnect)
        btnUsbDisconnect = findViewById(R.id.btnUsbDisconnect)

        btnRefreshDiagnostics = findViewById(R.id.btnRefreshDiagnostics)
        tvDiagRam = findViewById(R.id.tvDiagRam)
        tvDiagThermal = findViewById(R.id.tvDiagThermal)
        tvDiagBattery = findViewById(R.id.tvDiagBattery)
        switchThermalGuard = findViewById(R.id.switchThermalGuard)
        switchChargingGuard = findViewById(R.id.switchChargingGuard)
        etLowBatteryPct = findViewById(R.id.etLowBatteryPct)

        layoutAdvancedHeader = findViewById(R.id.layoutAdvancedHeader)
        tvAdvancedToggle = findViewById(R.id.tvAdvancedToggle)
        layoutAdvancedBody = findViewById(R.id.layoutAdvancedBody)
        tilIslandName = findViewById(R.id.tilIslandName)
        etIslandName = findViewById(R.id.etIslandName)
        tilBindPort = findViewById(R.id.tilBindPort)
        etBindPort = findViewById(R.id.etBindPort)
        tilStagePort = findViewById(R.id.tilStagePort)
        etStagePort = findViewById(R.id.etStagePort)
        tilExpertPort = findViewById(R.id.tilExpertPort)
        etExpertPort = findViewById(R.id.etExpertPort)
        chipGroupBackend = findViewById(R.id.chipGroupBackend)
        layoutHexagonTranscode = findViewById(R.id.layoutHexagonTranscode)
        toggleHexagonTranscode = findViewById(R.id.toggleHexagonTranscode)
        btnTranscodeOff = findViewById(R.id.btnTranscodeOff)
        btnTranscodeLossless = findViewById(R.id.btnTranscodeLossless)
        btnTranscodeApprox = findViewById(R.id.btnTranscodeApprox)
        tvHexagonTranscodeHint = findViewById(R.id.tvHexagonTranscodeHint)
        etEpThreads = findViewById(R.id.etEpThreads)
        switchEpCache = findViewById(R.id.switchEpCache)
        tilEpCacheMaxGib = findViewById(R.id.tilEpCacheMaxGib)
        etEpCacheMaxGib = findViewById(R.id.etEpCacheMaxGib)
        tvEpCacheSize = findViewById(R.id.tvEpCacheSize)
        btnClearEpCache = findViewById(R.id.btnClearEpCache)
        tvStageCacheInfo = findViewById(R.id.tvStageCacheInfo)
        btnClearStageCache = findViewById(R.id.btnClearStageCache)
        btnUnlinkAll = findViewById(R.id.btnUnlinkAll)
        btnRunSelftest = findViewById(R.id.btnRunSelftest)
        tvSelftestBadge = findViewById(R.id.tvSelftestBadge)

        standbyOverlay = findViewById(R.id.standbyOverlay)
        switchAutoScroll = findViewById(R.id.switchAutoScroll)
        chipGroupLogFilter = findViewById(R.id.chipGroupLogFilter)
        btnCopyLogs = findViewById(R.id.btnCopyLogs)
        btnShareLogs = findViewById(R.id.btnShareLogs)
        btnClearLogs = findViewById(R.id.btnClearLogs)
        scrollLogViewer = findViewById(R.id.scrollLogViewer)
        tvLogContent = findViewById(R.id.tvLogContent)
        tvFooter = findViewById(R.id.tvFooter)
    }

    private fun applyEdgeToEdgeInsets() {
        val baseLeft = contentColumn.paddingLeft
        val baseTop = contentColumn.paddingTop
        val baseRight = contentColumn.paddingRight
        val baseBottom = contentColumn.paddingBottom
        ViewCompat.setOnApplyWindowInsetsListener(contentColumn) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            view.setPadding(
                baseLeft + bars.left,
                baseTop + bars.top,
                baseRight + bars.right,
                baseBottom + bars.bottom,
            )
            insets
        }
    }

    private fun loadInitialConfigIntoViews() {
        isApplyingUiValues = true
        try {
            currentConfig = WorkerConfig.load(this)

            switchThermalGuard.isChecked = currentConfig.thermalGuardEnabled
            switchChargingGuard.isChecked = currentConfig.chargingGuardEnabled
            etLowBatteryPct.setText(currentConfig.lowBatteryPercent.toString())
            switchUsbAutoConnect.isChecked = currentConfig.usbAoaAutoConnect

            etIslandName.setText(currentConfig.islandName)
            etBindPort.setText(currentConfig.bindPort.toString())
            etStagePort.setText(currentConfig.stagePort.toString())
            etExpertPort.setText(currentConfig.expertPort.toString())

            etEpThreads.setText(currentConfig.epThreads.toString())
            renderBackendChoices(WorkerRuntime.supportedBackends.value)
            toggleHexagonTranscode.check(
                when (currentConfig.hexagonTranscode) {
                    HexagonTranscodeMode.OFF -> R.id.btnTranscodeOff
                    HexagonTranscodeMode.LOSSLESS -> R.id.btnTranscodeLossless
                    HexagonTranscodeMode.APPROX -> R.id.btnTranscodeApprox
                }
            )
            renderHexagonTranscodeHint(currentConfig.hexagonTranscode)
            switchEpCache.isChecked = currentConfig.epCacheEnabled
            etEpCacheMaxGib.setText(WorkerConfig.formatTomlFloat(currentConfig.epCacheMaxGiB))
            tilEpCacheMaxGib.visibility = if (currentConfig.epCacheEnabled) View.VISIBLE else View.GONE

            applySectionExpansionUi()
            tvFooter.text = "Accord v${BuildConfig.VERSION_NAME} • ${BuildConfig.ACCORD_ENGINE_PLUGIN_NAME}"
        } finally {
            isApplyingUiValues = false
        }
    }

    private fun setupListeners() {
        btnLowPowerStandby.setOnClickListener { setStandbyOverlayEnabled(true) }
        standbyOverlay.setOnClickListener { setStandbyOverlayEnabled(false) }

        // Primary Control Card
        btnToggleStandby.setOnClickListener {
            if (WorkerRuntime.workerState.value == WorkerState.STAGE_AGENT) {
                WorkerForegroundService.stopWorker(this)
                return@setOnClickListener
            }
            val islandCheck = WorkerConfig.validateIslandIdForSubmit(etIslandName.text?.toString())
            if (!islandCheck.isValid) {
                tilIslandName.error = islandCheck.error
                if (!isAdvancedExpanded) {
                    isAdvancedExpanded = true
                    applySectionExpansionUi()
                }
                Toast.makeText(this, islandCheck.error, Toast.LENGTH_LONG).show()
                return@setOnClickListener
            }
            if (etIslandName.text?.toString() != islandCheck.normalized) {
                isApplyingUiValues = true
                etIslandName.setText(islandCheck.normalized)
                isApplyingUiValues = false
            }
            tilIslandName.error = null
            if (validatePortsForAction() == null) {
                return@setOnClickListener
            }
            persistConfigFromUi()
            WorkerForegroundService.startStandbyAgent(this)
        }

        btnPairHost.setOnClickListener {
            if (validatePortsForAction() == null) {
                return@setOnClickListener
            }
            persistConfigFromUi()
            showPairHostDialog()
        }

        btnRefreshPairedHosts.setOnClickListener {
            lifecycleScope.launch(Dispatchers.IO) {
                WorkerRuntime.refreshPairedHosts(binaryManager)
            }
        }

        // USB AOA Direct Bridge
        switchUsbAutoConnect.setOnCheckedChangeListener { _, _ -> persistConfigFromUi() }
        btnUsbConnect.setOnClickListener {
            if (validatePortsForAction(requireFixedStageAndExpert = true) == null) {
                return@setOnClickListener
            }
            persistConfigFromUi()
            WorkerForegroundService.connectUsb(this)
        }
        btnUsbDisconnect.setOnClickListener {
            WorkerForegroundService.disconnectUsb(this)
        }

        // Diagnostics
        btnRefreshDiagnostics.setOnClickListener { refreshDiagnosticsAndStorage() }
        switchThermalGuard.setOnCheckedChangeListener { _, _ -> persistConfigFromUi() }
        switchChargingGuard.setOnCheckedChangeListener { _, _ -> persistConfigFromUi() }
        etLowBatteryPct.doAfterTextChanged { persistConfigFromUi() }

        // Collapsible sections
        layoutAdvancedHeader.setOnClickListener {
            isAdvancedExpanded = !isAdvancedExpanded
            applySectionExpansionUi()
        }

        // Advanced: Identity & Ports + Engine & EP Settings
        etIslandName.doAfterTextChanged { persistConfigFromUi() }
        etBindPort.doAfterTextChanged { persistConfigFromUi() }
        etStagePort.doAfterTextChanged { persistConfigFromUi() }
        etExpertPort.doAfterTextChanged { persistConfigFromUi() }
        etEpThreads.doAfterTextChanged { persistConfigFromUi() }
        etEpCacheMaxGib.doAfterTextChanged { persistConfigFromUi() }

        chipGroupBackend.setOnCheckedStateChangeListener { _, checkedIds ->
            if (!isApplyingUiValues && checkedIds.isNotEmpty()) {
                persistConfigFromUi()
            }
        }

        toggleHexagonTranscode.addOnButtonCheckedListener { _, _, isChecked ->
            if (isChecked && !isApplyingUiValues) {
                persistConfigFromUi()
            }
        }

        switchEpCache.setOnCheckedChangeListener { _, checked ->
            tilEpCacheMaxGib.visibility = if (checked) View.VISIBLE else View.GONE
            persistConfigFromUi()
        }

        // Maintenance & Diagnostics
        btnClearEpCache.setOnClickListener {
            confirmAndClearDirectoryCache(
                title = "Clear EP Cache?",
                message = "Deletes cached expert weights in accord/ep-cache.",
                targetDir = binaryManager.epCacheDir,
                label = "EP cache",
            )
        }

        btnClearStageCache.setOnClickListener { confirmAndClearStageCache() }

        btnUnlinkAll.setOnClickListener { confirmAndUnlinkAllHosts() }

        btnRunSelftest.setOnClickListener {
            persistConfigFromUi()
            WorkerForegroundService.runEngineSelftest(this)
        }

        // Logs controls
        chipGroupLogFilter.setOnCheckedStateChangeListener { _, checkedIds ->
            val id = checkedIds.firstOrNull() ?: R.id.chipLogAll
            currentLogFilter = when (id) {
                R.id.chipLogErrors -> LogFilter.ERRORS
                else -> LogFilter.ALL
            }
            renderLogs()
        }

        btnCopyLogs.setOnClickListener {
            val text = WorkerRuntime.formatFilteredLogsText(currentLogFilter)
            if (text.isEmpty()) {
                Toast.makeText(this, "No logs to copy.", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            copyToClipboard("Accord Logs", text)
            Toast.makeText(this, "Logs copied to clipboard.", Toast.LENGTH_SHORT).show()
        }

        btnShareLogs.setOnClickListener { shareLogsAsFile() }
        btnClearLogs.setOnClickListener { WorkerRuntime.clearLogs() }
    }

    private fun applySectionExpansionUi() {
        layoutAdvancedBody.visibility = if (isAdvancedExpanded) View.VISIBLE else View.GONE
        tvAdvancedToggle.text = getString(if (isAdvancedExpanded) R.string.toggle_hide else R.string.toggle_show)
    }

    private fun setupBackHandler() {
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (isStandbyOverlayActive) {
                    setStandbyOverlayEnabled(false)
                } else {
                    isEnabled = false
                    onBackPressedDispatcher.onBackPressed()
                }
            }
        })
    }

    private fun maybeRequestNotificationPermission() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val granted = ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.POST_NOTIFICATIONS
            ) == PackageManager.PERMISSION_GRANTED
            if (!granted) {
                requestNotificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
            }
        }
    }

    private fun initializeEnvironmentAsync() {
        lifecycleScope.launch(Dispatchers.IO) {
            binaryManager.ensureDirectories()
            val binaries = binaryManager.inspectBinaries()
            if (binaries.enginePresent) {
                val res = binaryManager.syncEnginePluginSymlink()
                if (res.isFailure) {
                    WorkerRuntime.appendLog(
                        res.exceptionOrNull()?.message ?: "Failed to create engine plugin symlink.",
                        forceError = true
                    )
                }
                val queriedBackends = binaryManager.querySupportedBackends()
                WorkerRuntime.setSupportedBackends(queriedBackends)
                WorkerRuntime.appendLog("Engine backends: ${queriedBackends.joinToString(", ")}")
            } else {
                WorkerRuntime.setSupportedBackends(WorkerConfig.DEFAULT_SUPPORTED_BACKENDS)
            }
            val missing = buildList {
                if (!binaries.accordPresent) add("libaccord.so")
                if (!binaries.enginePresent) add("libaccord_engine.so")
            }
            binaryWarningMessage = if (missing.isEmpty()) {
                null
            } else {
                "Missing native binaries in APK jniLibs/arm64-v8a: ${missing.joinToString(", ")}"
            }

            val diag = SystemDiagnostics.collect(this@MainActivity)
            WorkerRuntime.updateDiagnostics(diag)
            WorkerRuntime.refreshPairedHosts(binaryManager)
            WorkerRuntime.refreshCacheStats(binaryManager)

            withContext(Dispatchers.Main) {
                renderBackendChoices(WorkerRuntime.supportedBackends.value)
                updateWarningBanner(diag, WorkerRuntime.autoStopReason.value)
            }
        }
    }

    private fun observeRuntimeState() {
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                launch {
                    WorkerRuntime.workerState.collect { state ->
                        renderWorkerState(state, WorkerRuntime.isCacheBusy.value)
                    }
                }
                launch {
                    WorkerRuntime.isCacheBusy.collect { busy ->
                        renderWorkerState(WorkerRuntime.workerState.value, busy)
                    }
                }
                launch {
                    WorkerRuntime.diagnostics.collect { diag ->
                        if (diag != null) {
                            if (isStandbyOverlayActive) {
                                diagnosticsDirtyWhileStandby = true
                            } else {
                                renderDiagnostics(diag)
                                updateWarningBanner(diag, WorkerRuntime.autoStopReason.value)
                            }
                        }
                    }
                }
                launch {
                    WorkerRuntime.autoStopReason.collect { reason ->
                        updateWarningBanner(WorkerRuntime.diagnostics.value, reason)
                    }
                }
                launch {
                    WorkerRuntime.pairedHosts.collect { hosts ->
                        renderPairedHosts(hosts)
                    }
                }
                launch {
                    WorkerRuntime.stageCache.collect { report ->
                        tvStageCacheInfo.text =
                            "${SystemDiagnostics.formatBytes(report.totalBytes)} " +
                                "(${report.sliceCount} slices, ${report.tempCount} temp)"
                    }
                }
                launch {
                    WorkerRuntime.storageUsage.collect { usage ->
                        tvEpCacheSize.text =
                            "${getString(R.string.label_ep_cache_size)}: " +
                                SystemDiagnostics.formatBytes(usage.epCacheBytes)
                    }
                }
                launch {
                    WorkerRuntime.supportedBackends.collect { backends ->
                        renderBackendChoices(backends)
                    }
                }
                launch {
                    WorkerRuntime.selftestStatus.collect { status ->
                        renderSelftestBadge(status)
                    }
                }
                launch {
                    WorkerRuntime.usbState.collect { usb ->
                        renderUsbState(usb)
                    }
                }
                // Poll lock-free USB byte counters every 1.5s only while UI is visible (never during standby).
                launch {
                    while (isActive) {
                        if (!isStandbyOverlayActive &&
                            WorkerRuntime.usbState.value.status == UsbBridgeStatus.CONNECTED
                        ) {
                            renderUsbCountersIfChanged(
                                WorkerRuntime.usbRxBytes(),
                                WorkerRuntime.usbTxBytes(),
                                WorkerRuntime.usbActiveChannels(),
                            )
                        }
                        delay(1_500L)
                    }
                }
                launch {
                    WorkerRuntime.logVersion.collect {
                        scheduleRenderLogs()
                    }
                }
                // Periodic foreground diagnostics refresh only when the background service monitor
                // is idle and the standby overlay is not covering the UI.
                launch {
                    while (isActive) {
                        if (!WorkerRuntime.workerState.value.isRunning && !isStandbyOverlayActive) {
                            val diag = withContext(Dispatchers.IO) {
                                SystemDiagnostics.collect(this@MainActivity)
                            }
                            WorkerRuntime.updateDiagnostics(diag)
                        }
                        delay(10_000L)
                    }
                }
            }
        }
    }

    private fun renderBackendChoices(backends: List<String>) {
        val normalizedSupported = WorkerConfig.normalizeSupportedBackends(backends)
        supportedBackends = normalizedSupported
        val capabilitiesReady = WorkerRuntime.hasQueriedCapabilities()
        val selectedBackend: String
        val choices: List<String>
        if (capabilitiesReady) {
            choices = WorkerConfig.buildBackendChoices(normalizedSupported)
            val resolved = WorkerConfig.resolveBackendSelection(currentConfig.backend, normalizedSupported)
            if (resolved != currentConfig.backend) {
                currentConfig = currentConfig.copy(backend = resolved)
                WorkerConfig.save(this, currentConfig)
            }
            selectedBackend = resolved
        } else {
            val savedBackend = WorkerConfig.normalizeBackend(currentConfig.backend)
            val baseChoices = WorkerConfig.buildBackendChoices(normalizedSupported)
            choices = if (savedBackend in baseChoices) baseChoices else baseChoices + savedBackend
            selectedBackend = savedBackend
        }

        val editable = !WorkerRuntime.workerState.value.isRunning
        val prevApplying = isApplyingUiValues
        isApplyingUiValues = true
        try {
            if (choices != currentBackendChoices) {
                currentBackendChoices = choices
                chipGroupBackend.removeAllViews()
                for (token in choices) {
                    val chip = Chip(this).apply {
                        setChipDrawable(
                            ChipDrawable.createFromAttributes(
                                this@MainActivity,
                                null,
                                0,
                                com.google.android.material.R.style.Widget_Material3_Chip_Filter,
                            )
                        )
                        id = View.generateViewId()
                        tag = token
                        text = WorkerConfig.backendDisplayLabel(token)
                        isCheckable = true
                        isEnabled = editable
                    }
                    chipGroupBackend.addView(chip)
                }
            }
            for (i in 0 until chipGroupBackend.childCount) {
                val chip = chipGroupBackend.getChildAt(i) as? Chip ?: continue
                chip.isEnabled = editable
                if (chip.tag == selectedBackend && chipGroupBackend.checkedChipId != chip.id) {
                    chipGroupBackend.check(chip.id)
                }
            }
        } finally {
            isApplyingUiValues = prevApplying
        }

        layoutHexagonTranscode.visibility =
            if (WorkerConfig.supportsHexagon(normalizedSupported)) View.VISIBLE else View.GONE
    }

    private fun selectedBackendFromUi(): String {
        val checkedId = chipGroupBackend.checkedChipId
        val chip = if (checkedId != View.NO_ID) chipGroupBackend.findViewById<Chip>(checkedId) else null
        val rawTag = chip?.tag as? String
        if (!WorkerRuntime.hasQueriedCapabilities()) {
            return WorkerConfig.normalizeBackend(rawTag ?: currentConfig.backend)
        }
        return WorkerConfig.resolveBackendSelection(rawTag ?: currentConfig.backend, supportedBackends)
    }

    private fun persistConfigFromUi() {
        if (isApplyingUiValues) return
        val backend = selectedBackendFromUi()
        val hexagonTranscode = when (toggleHexagonTranscode.checkedButtonId) {
            R.id.btnTranscodeOff -> HexagonTranscodeMode.OFF
            R.id.btnTranscodeApprox -> HexagonTranscodeMode.APPROX
            else -> HexagonTranscodeMode.LOSSLESS
        }
        renderHexagonTranscodeHint(hexagonTranscode)

        val islandValidation = WorkerConfig.validateIslandIdForSubmit(etIslandName.text?.toString())
        tilIslandName.error = islandValidation.error
        val safeIslandName = if (islandValidation.isValid) {
            islandValidation.normalized
        } else {
            currentConfig.islandName
        }

        val portValidation = WorkerConfig.validatePortsForSubmit(
            etBindPort.text?.toString(),
            etStagePort.text?.toString(),
            etExpertPort.text?.toString(),
        )
        tilBindPort.error = portValidation.bindError
        tilStagePort.error = portValidation.stageError
        tilExpertPort.error = portValidation.expertError

        val updated = currentConfig.copy(
            islandName = safeIslandName,
            bindPort = if (portValidation.isValid) portValidation.bindPort!! else currentConfig.bindPort,
            stagePort = if (portValidation.isValid) portValidation.stagePort!! else currentConfig.stagePort,
            expertPort = if (portValidation.isValid) portValidation.expertPort!! else currentConfig.expertPort,
            backend = backend,
            hexagonTranscode = hexagonTranscode,
            epThreads = WorkerConfig.parseThreads(etEpThreads.text?.toString(), currentConfig.epThreads),
            epCacheEnabled = switchEpCache.isChecked,
            epCacheMaxGiB = WorkerConfig.parseNonNegativeDecimal(etEpCacheMaxGib.text?.toString(), currentConfig.epCacheMaxGiB),
            thermalGuardEnabled = switchThermalGuard.isChecked,
            chargingGuardEnabled = switchChargingGuard.isChecked,
            lowBatteryPercent = WorkerConfig.parseLowBatteryPercent(
                etLowBatteryPct.text?.toString(),
                currentConfig.lowBatteryPercent
            ),
            usbAoaAutoConnect = switchUsbAutoConnect.isChecked,
        )
        currentConfig = updated
        WorkerConfig.save(this, updated)
    }

    private fun renderWorkerState(state: WorkerState, cacheBusy: Boolean) {
        val (pillTextRes, pillColorRes) = when (state) {
            WorkerState.IDLE -> R.string.status_idle to R.color.status_idle_bg
            WorkerState.STAGE_AGENT -> R.string.status_standby to R.color.status_running_bg
            WorkerState.SELFTEST -> R.string.status_selftest to R.color.status_selftest_bg
        }
        tvStatusPill.text = getString(pillTextRes)
        setPillColor(tvStatusPill, pillColorRes)

        val editable = !state.isRunning

        // Primary Control Card
        btnToggleStandby.text = getString(
            if (state == WorkerState.STAGE_AGENT) R.string.btn_stop_node else R.string.btn_start_node
        )
        btnToggleStandby.isEnabled = !cacheBusy && (state == WorkerState.IDLE || state == WorkerState.STAGE_AGENT)
        btnPairHost.isEnabled = !cacheBusy && (state == WorkerState.IDLE || state == WorkerState.STAGE_AGENT)

        // Advanced Settings fields (locked while a process is running)
        etIslandName.isEnabled = editable
        etBindPort.isEnabled = editable
        etStagePort.isEnabled = editable
        etExpertPort.isEnabled = editable
        for (i in 0 until chipGroupBackend.childCount) {
            chipGroupBackend.getChildAt(i).isEnabled = editable
        }
        btnTranscodeOff.isEnabled = editable
        btnTranscodeLossless.isEnabled = editable
        btnTranscodeApprox.isEnabled = editable
        etEpThreads.isEnabled = editable
        switchEpCache.isEnabled = editable
        etEpCacheMaxGib.isEnabled = editable
        btnClearEpCache.isEnabled = editable && !cacheBusy
        btnClearStageCache.isEnabled = editable && !cacheBusy
        btnUnlinkAll.isEnabled = editable && !cacheBusy
        btnRunSelftest.isEnabled = !cacheBusy && state == WorkerState.IDLE
    }

    private fun renderHexagonTranscodeHint(mode: HexagonTranscodeMode) {
        val resId = when (mode) {
            HexagonTranscodeMode.OFF -> R.string.hint_hexagon_transcode_off
            HexagonTranscodeMode.LOSSLESS -> R.string.hint_hexagon_transcode_lossless
            HexagonTranscodeMode.APPROX -> R.string.hint_hexagon_transcode_approx
        }
        tvHexagonTranscodeHint.text = getString(resId)
    }

    private fun renderDiagnostics(diag: SystemDiagnosticsSnapshot) {
        tvDiagRam.text = String.format(
            Locale.US,
            "%s: %.2f GiB total • %.2f GiB available • %.2f GiB safe budget",
            getString(R.string.label_ram),
            diag.memTotalGiB,
            diag.memAvailableGiB,
            diag.safeRamBudgetGiB,
        )
        tvDiagThermal.text = "${getString(R.string.label_thermal)}: ${diag.thermalLevel.label}"
        val pctStr = if (diag.batteryPercent >= 0) "${diag.batteryPercent}%" else "--%"
        val tempStr = diag.batteryTempC?.let { String.format(Locale.US, "%.1f°C", it) } ?: "--°C"
        val powerStr = if (diag.isCharging) "Charging" else "Unplugged"
        tvDiagBattery.text = "${getString(R.string.label_battery)}: $pctStr • $tempStr • $powerStr"
    }

    private fun updateWarningBanner(diag: SystemDiagnosticsSnapshot?, autoStopReason: String?) {
        val messages = mutableListOf<String>()
        binaryWarningMessage?.let { messages.add(it) }
        if (!autoStopReason.isNullOrBlank()) {
            messages.add("Auto-stopped: $autoStopReason")
        }
        if (diag != null) {
            if (diag.thermalLevel.isElevated) {
                messages.add("Device thermal status is ${diag.thermalLevel.label}.")
            }
            if (!diag.isCharging && diag.batteryPercent in 0 until currentConfig.lowBatteryPercent) {
                messages.add(
                    "Battery is low (${diag.batteryPercent}%, unplugged; guard threshold ${currentConfig.lowBatteryPercent}%)."
                )
            }
        }
        if (messages.isEmpty()) {
            cardWarningBanner.visibility = View.GONE
        } else {
            tvWarningBanner.text = messages.joinToString("\n")
            cardWarningBanner.visibility = View.VISIBLE
        }
    }

    private fun renderPairedHosts(hosts: List<PairedHostEntry>) {
        if (hosts.isEmpty()) {
            tvPairedHosts.text = getString(R.string.paired_hosts_empty)
            return
        }
        tvPairedHosts.text = hosts.joinToString("\n") { h ->
            val lastTag = if (h.isLastHost) " [last]" else ""
            "• ${h.islandId} -> ${h.hostId}$lastTag"
        }
    }

    private fun renderSelftestBadge(status: SelftestStatus) {
        val (textRes, colorRes) = when (status) {
            SelftestStatus.NOT_RUN -> R.string.selftest_not_run to R.color.status_idle_bg
            SelftestStatus.RUNNING -> R.string.selftest_running to R.color.status_selftest_bg
            SelftestStatus.PASS -> R.string.selftest_pass to R.color.status_pass_bg
            SelftestStatus.FAIL -> R.string.selftest_fail to R.color.status_fail_bg
        }
        tvSelftestBadge.text = getString(textRes)
        setPillColor(tvSelftestBadge, colorRes)
    }

    private fun renderUsbState(usb: UsbBridgeState) {
        val (badgeRes, colorRes) = when (usb.status) {
            UsbBridgeStatus.DISCONNECTED -> R.string.usb_status_disconnected to R.color.status_idle_bg
            UsbBridgeStatus.WAITING_PERMISSION -> R.string.usb_status_waiting to R.color.status_selftest_bg
            UsbBridgeStatus.CONNECTED -> R.string.usb_status_connected to R.color.status_running_bg
            UsbBridgeStatus.ERROR -> R.string.usb_status_error to R.color.status_fail_bg
        }
        tvUsbStatusBadge.text = getString(badgeRes)
        setPillColor(tvUsbStatusBadge, colorRes)

        tvUsbDetail.text = when (usb.status) {
            UsbBridgeStatus.CONNECTED -> "Connected: ${usb.accessoryLabel ?: "AccordWorker"}"
            UsbBridgeStatus.WAITING_PERMISSION -> "Waiting for USB permission: ${usb.accessoryLabel ?: "AccordWorker"}"
            UsbBridgeStatus.ERROR -> usb.lastError ?: "USB bridge error"
            UsbBridgeStatus.DISCONNECTED -> usb.lastError ?: "Disconnected (plug USB cable from Accord host)"
        }

        val rx = if (usb.status == UsbBridgeStatus.CONNECTED) WorkerRuntime.usbRxBytes() else usb.rxBytes
        val tx = if (usb.status == UsbBridgeStatus.CONNECTED) WorkerRuntime.usbTxBytes() else usb.txBytes
        val ch = if (usb.status == UsbBridgeStatus.CONNECTED) WorkerRuntime.usbActiveChannels() else usb.activeChannels
        renderUsbCountersIfChanged(rx, tx, ch)

        btnUsbConnect.isEnabled = usb.status != UsbBridgeStatus.CONNECTED
        btnUsbDisconnect.isEnabled = usb.isActiveOrWaiting
    }

    private fun renderUsbCountersIfChanged(rxBytes: Long, txBytes: Long, activeChannels: Int) {
        if (rxBytes == lastRenderedUsbRx &&
            txBytes == lastRenderedUsbTx &&
            activeChannels == lastRenderedUsbChannels
        ) {
            return
        }
        lastRenderedUsbRx = rxBytes
        lastRenderedUsbTx = txBytes
        lastRenderedUsbChannels = activeChannels
        tvUsbCounters.text =
            "RX: ${SystemDiagnostics.formatBytes(rxBytes)} • " +
                "TX: ${SystemDiagnostics.formatBytes(txBytes)} • " +
                "Active streams: $activeChannels"
    }

    private fun scheduleRenderLogs() {
        if (isStandbyOverlayActive) {
            logsDirtyWhileStandby = true
            return
        }
        val now = android.os.SystemClock.elapsedRealtime()
        val elapsed = now - lastLogRenderMs
        if (elapsed >= LOG_RENDER_DEBOUNCE_MS) {
            pendingLogRenderJob?.cancel()
            pendingLogRenderJob = null
            renderLogs()
        } else if (pendingLogRenderJob?.isActive != true) {
            val waitMs = LOG_RENDER_DEBOUNCE_MS - elapsed
            pendingLogRenderJob = lifecycleScope.launch {
                delay(waitMs)
                if (!isStandbyOverlayActive) {
                    renderLogs()
                } else {
                    logsDirtyWhileStandby = true
                }
            }
        }
    }

    private fun renderLogs() {
        lastLogRenderMs = android.os.SystemClock.elapsedRealtime()
        logsDirtyWhileStandby = false
        val text = WorkerRuntime.formatFilteredLogsText(currentLogFilter)
        tvLogContent.text = text.ifEmpty { getString(R.string.logs_empty) }
        if (switchAutoScroll.isChecked) {
            scrollLogViewer.post {
                scrollLogViewer.fullScroll(View.FOCUS_DOWN)
            }
        }
    }

    private fun validatePortsForAction(
        requireFixedStageAndExpert: Boolean = false,
    ): WorkerConfig.PortValidation? {
        val portCheck = WorkerConfig.validatePortsForSubmit(
            etBindPort.text?.toString(),
            etStagePort.text?.toString(),
            etExpertPort.text?.toString(),
            requireFixedStageAndExpert = requireFixedStageAndExpert,
        )
        tilBindPort.error = portCheck.bindError
        tilStagePort.error = portCheck.stageError
        tilExpertPort.error = portCheck.expertError
        if (!portCheck.isValid) {
            if (!isAdvancedExpanded) {
                isAdvancedExpanded = true
                applySectionExpansionUi()
            }
            Toast.makeText(this, portCheck.firstError, Toast.LENGTH_LONG).show()
            return null
        }
        return portCheck
    }

    private fun refreshDiagnosticsAndStorage() {
        lifecycleScope.launch(Dispatchers.IO) {
            val diag = SystemDiagnostics.collect(this@MainActivity)
            WorkerRuntime.updateDiagnostics(diag)
            WorkerRuntime.refreshCacheStats(binaryManager)
        }
    }

    private fun showPairHostDialog() {
        val view = LayoutInflater.from(this).inflate(R.layout.dialog_pair_host, null)
        val etAddr = view.findViewById<TextInputEditText>(R.id.etDialogPairHostAddr)
        val etCode = view.findViewById<TextInputEditText>(R.id.etDialogPairJoinCode)
        val tilIsland = view.findViewById<TextInputLayout>(R.id.tilDialogPairIslandName)
        val etIsland = view.findViewById<TextInputEditText>(R.id.etDialogPairIslandName)
        etAddr.setText(currentConfig.pairHostAddr)
        etIsland.setText(currentConfig.islandName)
        etIsland.doAfterTextChanged { editable ->
            tilIsland.error = WorkerConfig.validateIslandIdForSubmit(editable?.toString()).error
        }

        val dialog = MaterialAlertDialogBuilder(this)
            .setTitle(R.string.dialog_pair_title)
            .setView(view)
            .setNegativeButton(R.string.btn_cancel, null)
            .setPositiveButton(R.string.btn_pair_and_start, null)
            .create()

        dialog.setOnShowListener {
            val positive = dialog.getButton(android.content.DialogInterface.BUTTON_POSITIVE)
            positive.setOnClickListener {
                val hostAddr = etAddr.text?.toString()?.trim().orEmpty()
                val joinCode = etCode.text?.toString()?.trim().orEmpty()
                val islandCheck = WorkerConfig.validateIslandIdForSubmit(etIsland.text?.toString())
                tilIsland.error = islandCheck.error
                if (!islandCheck.isValid) {
                    return@setOnClickListener
                }
                if (hostAddr.isEmpty() || joinCode.isEmpty()) {
                    Toast.makeText(
                        this,
                        "Enter both Host Address and Pair Code.",
                        Toast.LENGTH_SHORT
                    ).show()
                    return@setOnClickListener
                }
                isApplyingUiValues = true
                etIslandName.setText(islandCheck.normalized)
                tilIslandName.error = null
                isApplyingUiValues = false
                currentConfig = currentConfig.copy(
                    pairHostAddr = hostAddr,
                    islandName = islandCheck.normalized,
                )
                WorkerConfig.save(this, currentConfig)
                dialog.dismiss()
                WorkerForegroundService.startPairAndAgent(this, hostAddr, joinCode)
            }
        }
        dialog.show()
    }

    private fun confirmAndUnlinkAllHosts() {
        if (WorkerRuntime.workerState.value.isRunning) {
            Toast.makeText(this, "Stop the running node before unlinking hosts.", Toast.LENGTH_SHORT).show()
            return
        }
        MaterialAlertDialogBuilder(this)
            .setTitle("Unlink All Hosts?")
            .setMessage("Removes all paired host records from this device.")
            .setNegativeButton(R.string.btn_cancel, null)
            .setPositiveButton(R.string.btn_unlink_all) { _, _ ->
                lifecycleScope.launch(Dispatchers.IO) {
                    WorkerRuntime.lifecycleMutex.withLock {
                        if (WorkerRuntime.workerState.value.isRunning) {
                            WorkerRuntime.appendLog("Skipped unlink: node started before lock acquired.")
                            return@withLock
                        }
                        WorkerRuntime.beginCacheOp()
                        try {
                            if (!binaryManager.accordBinary.isFile) {
                                WorkerRuntime.appendLog("libaccord.so not found; cannot run link out.", forceError = true)
                                return@withLock
                            }
                            val res = binaryManager.runShortCommand(binaryManager.buildLinkOutAllCommand())
                            if (res.exitCode == 0) {
                                WorkerRuntime.appendLog("Unlinked all paired hosts.")
                            } else {
                                WorkerRuntime.appendLog(
                                    "link out --all failed (exit ${res.exitCode}): ${res.stderr.trim()}",
                                    forceError = true
                                )
                            }
                            WorkerRuntime.refreshPairedHosts(binaryManager)
                            WorkerRuntime.refreshCacheStats(binaryManager)
                        } finally {
                            WorkerRuntime.endCacheOp()
                        }
                    }
                }
            }
            .show()
    }

    private fun confirmAndClearStageCache() {
        if (WorkerRuntime.workerState.value.isRunning) {
            Toast.makeText(this, "Stop the running node before clearing cache.", Toast.LENGTH_SHORT).show()
            return
        }
        MaterialAlertDialogBuilder(this)
            .setTitle("Clear Stage Slice Cache?")
            .setMessage("Prunes all cached GGUF stage slices and temporary files.")
            .setNegativeButton(R.string.btn_cancel, null)
            .setPositiveButton(R.string.btn_clear_stage_cache) { _, _ ->
                lifecycleScope.launch(Dispatchers.IO) {
                    WorkerRuntime.lifecycleMutex.withLock {
                        if (WorkerRuntime.workerState.value.isRunning) {
                            WorkerRuntime.appendLog("Skipped stage cache clear: node is running.")
                            return@withLock
                        }
                        WorkerRuntime.beginCacheOp()
                        try {
                            if (binaryManager.accordBinary.isFile) {
                                val res = binaryManager.runShortCommand(binaryManager.buildCachePruneAllCommand())
                                if (res.exitCode == 0) {
                                    WorkerRuntime.appendLog("Cleared stage slice cache.")
                                } else {
                                    WorkerRuntime.appendLog(
                                        "cache prune --all failed (exit ${res.exitCode}): ${res.stderr.trim()}",
                                        forceError = true
                                    )
                                }
                            } else {
                                val freed = SystemDiagnostics.clearDirectoryContents(binaryManager.stageCacheDir)
                                WorkerRuntime.appendLog(
                                    "Cleared stage cache directory (${SystemDiagnostics.formatBytes(freed)})."
                                )
                            }
                            WorkerRuntime.refreshCacheStats(binaryManager)
                        } finally {
                            WorkerRuntime.endCacheOp()
                        }
                    }
                }
            }
            .show()
    }

    private fun confirmAndClearDirectoryCache(
        title: String,
        message: String,
        targetDir: java.io.File,
        label: String,
    ) {
        if (WorkerRuntime.workerState.value.isRunning) {
            Toast.makeText(this, "Stop the running node before clearing $label.", Toast.LENGTH_SHORT).show()
            return
        }
        MaterialAlertDialogBuilder(this)
            .setTitle(title)
            .setMessage(message)
            .setNegativeButton(R.string.btn_cancel, null)
            .setPositiveButton(R.string.btn_clear) { _, _ ->
                lifecycleScope.launch(Dispatchers.IO) {
                    WorkerRuntime.lifecycleMutex.withLock {
                        if (WorkerRuntime.workerState.value.isRunning) {
                            WorkerRuntime.appendLog("Skipped clearing $label: node is running.")
                            return@withLock
                        }
                        WorkerRuntime.beginCacheOp()
                        try {
                            val freed = SystemDiagnostics.clearDirectoryContents(targetDir)
                            WorkerRuntime.appendLog(
                                "Cleared $label (${SystemDiagnostics.formatBytes(freed)} freed)."
                            )
                            WorkerRuntime.refreshCacheStats(binaryManager)
                        } finally {
                            WorkerRuntime.endCacheOp()
                        }
                    }
                }
            }
            .show()
    }

    private fun setStandbyOverlayEnabled(enabled: Boolean) {
        isStandbyOverlayActive = enabled
        standbyOverlay.visibility = if (enabled) View.VISIBLE else View.GONE
        val params = window.attributes
        params.screenBrightness = if (enabled) 0.01f else WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
        window.attributes = params
        if (enabled) {
            window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        } else {
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }

        val controller = WindowCompat.getInsetsController(window, window.decorView)
        if (enabled) {
            pendingLogRenderJob?.cancel()
            pendingLogRenderJob = null
            controller.systemBarsBehavior =
                WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            controller.hide(WindowInsetsCompat.Type.systemBars())
        } else {
            controller.show(WindowInsetsCompat.Type.systemBars())
            if (logsDirtyWhileStandby) {
                renderLogs()
            }
            if (diagnosticsDirtyWhileStandby) {
                diagnosticsDirtyWhileStandby = false
                WorkerRuntime.diagnostics.value?.let { diag ->
                    renderDiagnostics(diag)
                    updateWarningBanner(diag, WorkerRuntime.autoStopReason.value)
                }
            }
            if (WorkerRuntime.usbState.value.status == UsbBridgeStatus.CONNECTED) {
                renderUsbCountersIfChanged(
                    WorkerRuntime.usbRxBytes(),
                    WorkerRuntime.usbTxBytes(),
                    WorkerRuntime.usbActiveChannels(),
                )
            }
        }
    }

    private fun shareLogsAsFile() {
        lifecycleScope.launch {
            val file = try {
                withContext(Dispatchers.IO) {
                    WorkerRuntime.exportLogsToFile(this@MainActivity, currentLogFilter)
                }
            } catch (e: Exception) {
                Toast.makeText(this@MainActivity, "Failed to export logs: ${e.message}", Toast.LENGTH_SHORT).show()
                return@launch
            }
            val uri = FileProvider.getUriForFile(
                this@MainActivity,
                "${packageName}.fileprovider",
                file
            )
            val shareIntent = Intent(Intent.ACTION_SEND).apply {
                type = "text/plain"
                putExtra(Intent.EXTRA_SUBJECT, "Accord Logs")
                putExtra(Intent.EXTRA_STREAM, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            startActivity(Intent.createChooser(shareIntent, "Share Accord Logs"))
        }
    }

    private fun copyToClipboard(label: String, text: String) {
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager ?: return
        cm.setPrimaryClip(ClipData.newPlainText(label, text))
    }

    private fun setPillColor(view: TextView, colorRes: Int) {
        val color = ContextCompat.getColor(this, colorRes)
        val drawable = (view.background?.mutate() as? GradientDrawable)
            ?: GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = 999f
            }
        drawable.setColor(color)
        view.background = drawable
    }

    companion object {
        private const val LOG_RENDER_DEBOUNCE_MS = 250L
    }
}
