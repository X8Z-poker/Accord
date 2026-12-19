// WorkerViewModel.swift
//
// MIT License. `@Observable` main-actor state and safe C-ABI wrapper around
// `libaccord_ios_agent.a` and the statically linked Accord engine library.

import Darwin
import Foundation
import Metal
import Observation
import SwiftUI
import UIKit
import UniformTypeIdentifiers

enum LogFilter: String, CaseIterable, Identifiable {
    case all = "All"
    case errors = "Errors"

    var id: String { rawValue }
}

enum SelftestStatus: Equatable {
    case idle
    case running
    case passed
    case failed(String)
}

struct MemoryDiagnostics: Decodable, Equatable {
    let physicalBytes: UInt64
    let procAvailableBytes: UInt64
    let safeBudgetBytes: UInt64
    let entitlementSuspectedMissing: Bool

    enum CodingKeys: String, CodingKey {
        case physicalBytes = "physical_bytes"
        case procAvailableBytes = "proc_available_bytes"
        case safeBudgetBytes = "safe_budget_bytes"
        case entitlementSuspectedMissing = "entitlement_suspected_missing"
    }
}

struct AgentStatusSnapshot: Decodable, Equatable {
    let running: Bool
    let listenAddr: String
    let islandId: String
    let pairedHosts: [String]
    let workerBusy: Bool
    let activeHost: String?
    let activeWorkerRole: String?
    let stagePort: UInt16?
    let expertPort: UInt16?
    let cacheBytes: UInt64
    let cacheFiles: UInt64

    enum CodingKeys: String, CodingKey {
        case running
        case listenAddr = "listen_addr"
        case islandId = "island_id"
        case pairedHosts = "paired_hosts"
        case workerBusy = "worker_busy"
        case activeHost = "active_host"
        case activeWorkerRole = "active_worker_role"
        case stagePort = "stage_port"
        case expertPort = "expert_port"
        case cacheBytes = "cache_bytes"
        case cacheFiles = "cache_files"
    }
}

struct JoinHostResult: Decodable, Equatable {
    let islandId: String
    let hostId: String
    let pairedHosts: [String]

    enum CodingKeys: String, CodingKey {
        case islandId = "island_id"
        case hostId = "host_id"
        case pairedHosts = "paired_hosts"
    }
}

struct WorkerLogEntry: Identifiable, Equatable, Sendable {
    let id = UUID()
    let timestamp: Date
    let level: Int
    let message: String
}

/// Lazy UTF-8 `.txt` export item for `ShareLink`. Formatting happens only when
/// the user invokes the share sheet, avoiding string allocations during live streaming.
struct LogExportDocument: Transferable, Sendable {
    let entries: [WorkerLogEntry]

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(exportedContentType: .plainText) { doc in
            let url = FileManager.default.temporaryDirectory
                .appendingPathComponent("accord-logs.txt")
            let body: String
            if doc.entries.isEmpty {
                body = "(No logs captured yet.)\n"
            } else {
                let formatter = DateFormatter()
                formatter.locale = Locale(identifier: "en_US_POSIX")
                formatter.dateFormat = "HH:mm:ss"
                body = doc.entries.map { entry in
                    "[\(formatter.string(from: entry.timestamp))] \(entry.message)"
                }.joined(separator: "\n") + "\n"
            }
            try Data(body.utf8).write(to: url, options: .atomic)
            return SentTransferredFile(url)
        }
    }
}

/// Thread-safe callback trampoline retained for the exact lifetime of a running
/// `accord_ios_agent_handle_t*`. Released only after `accord_ios_agent_stop()` joins.
private final class AgentCallbackContext: @unchecked Sendable {
    weak var viewModel: WorkerViewModel?

    init(viewModel: WorkerViewModel) {
        self.viewModel = viewModel
    }
}

private func accordLogCallback(
    _ ctx: UnsafeMutableRawPointer?,
    _ level: Int32,
    _ msgPtr: UnsafePointer<CChar>?
) {
    guard let ctx, let msgPtr else { return }
    let message = String(cString: msgPtr)
    let box = Unmanaged<AgentCallbackContext>.fromOpaque(ctx).takeUnretainedValue()
    Task { @MainActor [weak vm = box.viewModel] in
        vm?.appendLog(level: Int(level), message: message)
    }
}

private func accordStatusCallback(
    _ ctx: UnsafeMutableRawPointer?,
    _ jsonPtr: UnsafePointer<CChar>?
) {
    guard let ctx, let jsonPtr else { return }
    let jsonString = String(cString: jsonPtr)
    let box = Unmanaged<AgentCallbackContext>.fromOpaque(ctx).takeUnretainedValue()
    Task { @MainActor [weak vm = box.viewModel] in
        vm?.applyStatusJson(jsonString)
    }
}

/// Owns a running `accord_ios_agent_handle_t*` and its retained callback context.
/// Ensures deterministic stop-then-release even on unexpected deallocation.
private final class ActiveAgentBox: @unchecked Sendable {
    private var handle: OpaquePointer?
    private var callbackContext: Unmanaged<AgentCallbackContext>?

    init(handle: OpaquePointer, callbackContext: Unmanaged<AgentCallbackContext>) {
        self.handle = handle
        self.callbackContext = callbackContext
    }

    var rawHandle: OpaquePointer? {
        handle
    }

    func stopAndRelease() {
        if let h = handle {
            handle = nil
            accord_ios_agent_stop(h)
        }
        if let ctx = callbackContext {
            callbackContext = nil
            ctx.release()
        }
    }

    deinit {
        stopAndRelease()
    }
}

/// Owns a heap-allocated cooperative stop flag passed to `accord_ios_run_engine_worker`.
/// Retained by both `WorkerViewModel` (for stop signaling) and the background worker
/// closure so the pointer cannot be deallocated until after `accord_ios_run_engine_worker` returns.
private final class MetalWorkerRunHandle: @unchecked Sendable {
    private let stopFlag: UnsafeMutablePointer<UInt8>

    init() {
        let ptr = UnsafeMutablePointer<UInt8>.allocate(capacity: 1)
        ptr.initialize(to: 0)
        self.stopFlag = ptr
    }

    var stopFlagPointer: UnsafePointer<UInt8> {
        UnsafePointer(stopFlag)
    }

    func requestStop() {
        accord_ios_set_stop_flag(stopFlag, 1)
    }

    deinit {
        stopFlag.deinitialize(count: 1)
        stopFlag.deallocate()
    }
}

/// Retains `NotificationCenter` observer tokens for event-driven thermal and battery
/// telemetry updates and unregisters them deterministically on deallocation (zero timers).
private final class TelemetryObserverBag: @unchecked Sendable {
    private let lock = NSLock()
    private var tokens: [NSObjectProtocol] = []

    func add(_ token: NSObjectProtocol) {
        lock.lock()
        tokens.append(token)
        lock.unlock()
    }

    func removeAll() {
        lock.lock()
        let current = tokens
        tokens.removeAll()
        lock.unlock()
        for token in current {
            NotificationCenter.default.removeObserver(token)
        }
    }

    deinit {
        removeAll()
    }
}

private enum SettingsKey {
    static let islandName = "com.pokanymous.accord.islandName"
    static let bindPortText = "com.pokanymous.accord.bindPortText"
    static let stagePortText = "com.pokanymous.accord.stagePortText"
    static let agentExpertPortText = "com.pokanymous.accord.agentExpertPortText"
    static let epCacheEnabled = "com.pokanymous.accord.epCacheEnabled"
    static let epCacheMaxGiBText = "com.pokanymous.accord.epCacheMaxGiBText"
    static let pairHostAddr = "com.pokanymous.accord.pairHostAddr"
}

@MainActor
@Observable
final class WorkerViewModel {
    static let defaultIslandName = "ipad-worker"
    static let islandIdAllowedPattern = "[A-Za-z0-9_-]{1,64}"
    static let islandIdAllowedHint = "Allowed: A-Z, a-z, 0-9, _, - (1–64 chars; spaces become '-')"

    /// Trims outer whitespace and replaces internal whitespace runs with hyphens (`-`).
    static func normalizeIslandSpaces(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        let parts = trimmed.components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty }
        return parts.joined(separator: "-")
    }

    /// Returns `true` iff `id` strictly matches ASCII `[A-Za-z0-9_-]{1,64}`.
    static func isValidIslandId(_ id: String) -> Bool {
        let scalars = id.unicodeScalars
        guard !scalars.isEmpty, scalars.count <= 64 else { return false }
        return scalars.allSatisfy { s in
            (s.value >= 0x30 && s.value <= 0x39)
                || (s.value >= 0x41 && s.value <= 0x5A)
                || (s.value >= 0x61 && s.value <= 0x7A)
                || s.value == 0x5F
                || s.value == 0x2D
        }
    }

    /// Normalizes spaces to `-` and validates against `[A-Za-z0-9_-]{1,64}` before submission.
    static func validateIslandIdForSubmit(
        _ raw: String,
        fallback: String = defaultIslandName
    ) -> (normalized: String, error: String?) {
        let normalized = normalizeIslandSpaces(raw)
        if normalized.isEmpty {
            return (fallback, nil)
        }
        if normalized.unicodeScalars.count > 64 {
            return (normalized, "Island ID must be at most 64 characters (\(islandIdAllowedPattern)).")
        }
        if !isValidIslandId(normalized) {
            return (normalized, "Use only ASCII letters, digits, '_', or '-' (\(islandIdAllowedPattern), no spaces).")
        }
        return (normalized, nil)
    }

    var islandNameValidationError: String? {
        Self.validateIslandIdForSubmit(islandName).error
    }

    // Unified Accord agent identity & ports
    var islandName: String = defaultIslandName {
        didSet { persistString(islandName, forKey: SettingsKey.islandName) }
    }
    var bindPortText: String = "30550" {
        didSet { persistString(bindPortText, forKey: SettingsKey.bindPortText) }
    }
    var stagePortText: String = "30551" {
        didSet { persistString(stagePortText, forKey: SettingsKey.stagePortText) }
    }
    var agentExpertPortText: String = "30552" {
        didSet { persistString(agentExpertPortText, forKey: SettingsKey.agentExpertPortText) }
    }

    // EP Local SSD Cache (synced to <ACCORD_HOME>/local.toml)
    var epCacheEnabled: Bool = false {
        didSet {
            persistBool(epCacheEnabled, forKey: SettingsKey.epCacheEnabled)
            guard !isRestoringSettings, isBootstrapped else { return }
            _ = syncLocalToml(strict: false)
        }
    }
    var epCacheMaxGiBText: String = "8.0" {
        didSet {
            persistString(epCacheMaxGiBText, forKey: SettingsKey.epCacheMaxGiBText)
            guard !isRestoringSettings, isBootstrapped, epCacheEnabled else { return }
            _ = syncLocalToml(strict: false)
        }
    }
    var epCacheBytes: UInt64 = 0
    var epCacheFiles: UInt64 = 0
    var isClearingEpCache: Bool = false
    var isClearingSliceCache: Bool = false
    var isUnlinkingHosts: Bool = false

    // Engine Self-Test state
    var isSelftestRunning: Bool = false
    var selftestStatus: SelftestStatus = .idle

    // Live memory diagnostics & unified agent state
    var memoryDiag: MemoryDiagnostics?
    var currentFootprintBytes: UInt64?
    var metalWorkingSetBytes: UInt64 = 0
    var status: AgentStatusSnapshot?
    var isRunning: Bool = false
    var isBusyTransition: Bool = false
    var isStandbyMode: Bool = false {
        didSet {
            if oldValue && !isStandbyMode {
                flushDeferredStandbyLogs()
                refreshMemoryDiagnostics()
            }
        }
    }
    var backgroundInterruptedWarning: Bool = false
    var isBootstrapped: Bool = false

    // Pair with Host sheet state
    var isPairSheetPresented: Bool = false
    var pairHostAddr: String = "" {
        didSet { persistString(pairHostAddr, forKey: SettingsKey.pairHostAddr) }
    }
    var pairJoinCode: String = ""
    var isPairing: Bool = false
    var pairErrorMessage: String?
    var pairSuccessMessage: String?

    // Banner feedback & console log
    var lastError: String?
    var lastNotice: String?
    var logs: [WorkerLogEntry] = []
    var logFilter: LogFilter = .all
    var logAutoScroll: Bool = true

    var isAnyWorkerBusy: Bool {
        isSelftestRunning
            || isRunning
            || isBusyTransition
            || isClearingEpCache
            || isClearingSliceCache
            || isUnlinkingHosts
    }

    var keepsScreenAwake: Bool {
        isRunning || isSelftestRunning
    }

    var isServingMetalEP: Bool {
        status?.workerBusy == true && status?.activeWorkerRole?.lowercased() == "expert"
    }

    var unifiedStatusLabel: String {
        if isBusyTransition {
            return "Stopping"
        }
        if isSelftestRunning {
            return "Testing Engine"
        }
        if isRunning {
            if status?.workerBusy == true {
                switch status?.activeWorkerRole?.lowercased() {
                case "expert":
                    return "Running Metal EP"
                case "stage":
                    return "Running Stage"
                default:
                    return "Running Stage"
                }
            }
            return "Standby"
        }
        return "Idle"
    }

    var unifiedStatusColor: Color {
        if isBusyTransition {
            return .orange
        }
        if isSelftestRunning {
            return .blue
        }
        if isRunning {
            return status?.workerBusy == true ? .green : .blue
        }
        return .secondary
    }

    var standbyTitle: String {
        if status?.workerBusy == true {
            switch status?.activeWorkerRole?.lowercased() {
            case "expert":
                return "METAL EP ACTIVE"
            case "stage":
                return "STAGE ACTIVE"
            default:
                return "ACCORD ACTIVE"
            }
        }
        return "ACCORD STANDBY"
    }

    var filteredLogs: [WorkerLogEntry] {
        switch logFilter {
        case .all:
            return logs
        case .errors:
            return logs.filter { $0.level >= 2 }
        }
    }

    private var activeAgent: ActiveAgentBox?
    @ObservationIgnored private var pollTimer: Timer?
    @ObservationIgnored private var pollIntervalSecs: TimeInterval = 0
    @ObservationIgnored private var hasQueriedMetalWorkingSet = false
    @ObservationIgnored private let telemetryObservers = TelemetryObserverBag()
    @ObservationIgnored private var isRefreshingMemoryDiag = false
    @ObservationIgnored private var deferredStandbyLogs: [WorkerLogEntry] = []
    @ObservationIgnored private let stderrCapture = StderrPipeCapture()
    @ObservationIgnored private var isRestoringSettings = false
    private let maxLogEntries = 2_000
    private let logTrimBatchSize = 200
    private static let mainLogTimeFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "HH:mm:ss"
        return formatter
    }()
    private nonisolated static let workerQueue = DispatchQueue(
        label: "com.pokanymous.accord.metal-worker",
        qos: .userInteractive,
        attributes: .concurrent
    )

    init() {
        restorePersistedSettings()
    }

    func bootstrapIfNeeded() {
        guard !isBootstrapped else { return }
        isBootstrapped = true

        // Ensure C/C++ temporary files (such as engine self-test loopback secret files)
        // always resolve inside the iOS app sandbox temporary directory.
        let existingTmpDir = Darwin.getenv("TMPDIR").map { String(cString: $0) } ?? ""
        if existingTmpDir.isEmpty {
            NSTemporaryDirectory().withCString { ptr in
                _ = Darwin.setenv("TMPDIR", ptr, 1)
            }
        }

        // Capture stderr so C/C++ diagnostics and `--selftest` output
        // appear in the Recent Logs card on sideloaded devices without Xcode.
        _ = stderrCapture.startIfNeeded { [weak self] lines in
            Task { @MainActor [weak self] in
                self?.appendCapturedStderrLines(lines)
            }
        }

        do {
            let homeURL = try resolveAccordHomeDirectory()
            var errBuf = [CChar](repeating: 0, count: 1024)
            let rc = homeURL.path.withCString { pathPtr in
                accord_ios_set_home_dir(pathPtr, &errBuf, errBuf.count)
            }
            if rc != 0 {
                let errMsg = Self.decodeCString(errBuf, fallback: "Failed to initialize Accord home directory (code \(rc)).")
                lastError = errMsg
                appendLog(level: 2, message: errMsg)
            } else {
                appendLog(level: 0, message: "Accord home directory configured.")
                _ = syncLocalToml(strict: false)
            }
        } catch {
            let msg = "Failed to create Application Support/Accord directory: \(error.localizedDescription)"
            lastError = msg
            appendLog(level: 2, message: msg)
        }

        // Cache Metal's static recommended working set once at app launch (never poked on
        // telemetry RPCs or timers to avoid MOB-06 GPU interference), then publish initial
        // thermal/battery state and subscribe to event-driven OS notifications (zero timers).
        cacheMetalWorkingSetOnce()
        installEventDrivenDeviceTelemetryObservers()

        refreshMemoryDiagnostics()
        refreshEpCacheStats()
    }

    private func cacheMetalWorkingSetOnce() {
        guard !hasQueriedMetalWorkingSet else { return }
        hasQueriedMetalWorkingSet = true
        let workingSet = Self.queryMetalRecommendedWorkingSetBytes()
        if metalWorkingSetBytes != workingSet {
            metalWorkingSetBytes = workingSet
        }
    }

    private func installEventDrivenDeviceTelemetryObservers() {
        UIDevice.current.isBatteryMonitoringEnabled = true
        pushDeviceTelemetrySnapshot()

        let center = NotificationCenter.default
        let names: [Notification.Name] = [
            ProcessInfo.thermalStateDidChangeNotification,
            UIDevice.batteryLevelDidChangeNotification,
            UIDevice.batteryStateDidChangeNotification,
        ]
        for name in names {
            let token = center.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor [weak self] in
                    self?.pushDeviceTelemetrySnapshot()
                }
            }
            telemetryObservers.add(token)
        }
    }

    private func pushDeviceTelemetrySnapshot() {
        let thermal = Self.thermalStateLabel(ProcessInfo.processInfo.thermalState)
        let device = UIDevice.current
        let level = device.batteryLevel
        let batteryPct: Int32 = level < 0
            ? -1
            : Int32((min(max(level, 0.0), 1.0) * 100.0).rounded())
        let charging: Int32
        switch device.batteryState {
        case .charging, .full:
            charging = 1
        case .unplugged:
            charging = 0
        case .unknown:
            charging = -1
        @unknown default:
            charging = -1
        }
        let workingSet = metalWorkingSetBytes
        thermal.withCString { thermalPtr in
            accord_ios_agent_set_device_telemetry(thermalPtr, batteryPct, charging, workingSet)
        }
    }

    private nonisolated static func thermalStateLabel(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal:
            return "nominal"
        case .fair:
            return "fair"
        case .serious:
            return "serious"
        case .critical:
            return "critical"
        @unknown default:
            return "unknown"
        }
    }

    func refreshMemoryDiagnostics() {
        cacheMetalWorkingSetOnce()
        guard !isRefreshingMemoryDiag else { return }
        isRefreshingMemoryDiag = true

        Task.detached(priority: .utility) {
            let footprint = Self.readCurrentPhysFootprintBytes()
            var decodedDiag: MemoryDiagnostics? = nil
            var parseErr: String? = nil
            if let json = Self.callJsonBufferAPI({ buf, cap, outLen in
                accord_ios_memory_diag_json(buf, cap, outLen)
            }) {
                do {
                    decodedDiag = try JSONDecoder().decode(MemoryDiagnostics.self, from: Data(json.utf8))
                } catch {
                    parseErr = error.localizedDescription
                }
            }
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isRefreshingMemoryDiag = false
                if self.currentFootprintBytes != footprint {
                    self.currentFootprintBytes = footprint
                }
                if let decodedDiag, self.memoryDiag != decodedDiag {
                    self.memoryDiag = decodedDiag
                } else if let parseErr {
                    self.appendLog(level: 1, message: "Memory diagnostics parse error: \(parseErr)")
                }
            }
        }
    }

    func refreshEpCacheStats() {
        guard let cacheDir = try? resolveEpCacheDirectory(create: false) else {
            epCacheBytes = 0
            epCacheFiles = 0
            return
        }
        Task.detached(priority: .utility) {
            let stats = Self.scanDirectoryStats(at: cacheDir)
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.epCacheBytes = stats.bytes
                self.epCacheFiles = stats.files
            }
        }
    }

    func clearEpCache() {
        guard !isRunning,
              !isBusyTransition,
              !isSelftestRunning,
              !isClearingEpCache,
              !isClearingSliceCache,
              !isUnlinkingHosts,
              !isPairing,
              status?.workerBusy != true else {
            if isRunning || isBusyTransition || isSelftestRunning || status?.workerBusy == true {
                lastError = "Stop the running node before clearing EP cache."
            }
            return
        }
        bootstrapIfNeeded()
        lastError = nil
        lastNotice = nil

        let cacheDir: URL
        do {
            cacheDir = try resolveEpCacheDirectory(create: false)
        } catch {
            let msg = "Failed to locate EP cache directory: \(error.localizedDescription)"
            lastError = msg
            appendLog(level: 2, message: msg)
            return
        }

        isClearingEpCache = true
        Task.detached(priority: .userInitiated) {
            let result = Self.purgeDirectoryContents(at: cacheDir)
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isClearingEpCache = false
                if let err = result.errorMessage {
                    self.lastError = err
                    self.appendLog(level: 2, message: err)
                } else {
                    let formatted = Self.formatBytes(result.freedBytes)
                    self.lastNotice = "Cleared EP SSD cache (\(formatted) freed)."
                    self.appendLog(level: 0, message: "Cleared EP SSD cache (\(formatted) freed).")
                }
                self.refreshEpCacheStats()
            }
        }
    }

    @discardableResult
    func syncLocalToml(strict: Bool) -> Bool {
        let homeURL: URL
        do {
            homeURL = try resolveAccordHomeDirectory()
        } catch {
            if strict {
                let msg = "Failed to resolve Accord home directory for local.toml: \(error.localizedDescription)"
                lastError = msg
                appendLog(level: 2, message: msg)
            }
            return false
        }

        var lines: [String] = [
            "# Managed by Accord for iOS",
            "[local]",
            "backend = \"metal\"",
        ]

        if epCacheEnabled {
            let maxCacheArg = Self.parseEpCacheMaxGiBArg(epCacheMaxGiBText)
            let boundedGiB: String?
            switch maxCacheArg {
            case .unlimited:
                boundedGiB = nil
            case .bounded(let formatted):
                boundedGiB = formatted
            case .invalid:
                if strict {
                    let msg = "Max Cache (GiB) must be empty, 0 (unlimited), or a positive number (for example, 8.0)."
                    lastError = msg
                    appendLog(level: 2, message: msg)
                }
                return false
            }

            let cacheDir: URL
            do {
                cacheDir = try resolveEpCacheDirectory(create: true)
            } catch {
                let msg = "Failed to prepare EP SSD cache directory: \(error.localizedDescription)"
                if strict {
                    lastError = msg
                    appendLog(level: 2, message: msg)
                } else {
                    appendLog(level: 1, message: msg)
                }
                return false
            }

            let escapedDir = Self.escapeTomlBasicString(cacheDir.path)
            lines.append("expert_cache_dir = \"\(escapedDir)\"")
            if let boundedGiB {
                lines.append("expert_cache_max_gib = \(boundedGiB)")
            }
        }

        let tomlContent = lines.joined(separator: "\n") + "\n"
        let tomlURL = homeURL.appendingPathComponent("local.toml", isDirectory: false)
        do {
            try Data(tomlContent.utf8).write(to: tomlURL, options: .atomic)
            return true
        } catch {
            let msg = "Failed to write local.toml: \(error.localizedDescription)"
            if strict {
                lastError = msg
                appendLog(level: 2, message: msg)
            } else {
                appendLog(level: 1, message: msg)
            }
            return false
        }
    }

    func handleScenePhaseChange(_ phase: ScenePhase) {
        switch phase {
        case .active:
            refreshMemoryDiagnostics()
            refreshEpCacheStats()
            pollStatusOnce()
        case .inactive:
            break
        case .background:
            if keepsScreenAwake {
                backgroundInterruptedWarning = true
                appendLog(level: 1, message: "App moved to background. iOS suspends Metal GPU execution outside foreground.")
            }
        @unknown default:
            break
        }
    }

    func toggleAgent() {
        if isRunning {
            stopAgent()
        } else {
            startAgent()
        }
    }

    private func validateAgentPorts() -> (ports: (bindPort: UInt16, stagePort: UInt16, expertPort: UInt16)?, error: String?) {
        guard let bindPort = parsePort(bindPortText, allowEmpty: false, allowZero: false) else {
            return (nil, "Bind port must be an integer between 1 and 65535.")
        }
        guard let stagePort = parsePort(stagePortText, allowEmpty: true, allowZero: true) else {
            return (nil, "Stage port must be empty, 0 (bind+1), or between 1 and 65535.")
        }
        guard let expertPort = parsePort(agentExpertPortText, allowEmpty: true, allowZero: true) else {
            return (nil, "Expert port must be empty, 0 (auto), or between 1 and 65535.")
        }
        let effectiveStagePort: UInt16? = stagePort != 0
            ? stagePort
            : (bindPort < UInt16.max ? bindPort + 1 : nil)
        if let effStage = effectiveStagePort, effStage == bindPort {
            return (nil, "Stage port must differ from Bind port.")
        }
        if expertPort != 0 && expertPort == bindPort {
            return (nil, "Expert port must differ from Bind port.")
        }
        if let effStage = effectiveStagePort, expertPort != 0, effStage == expertPort {
            if stagePort == 0 {
                return (nil, "Expert port (\(expertPort)) conflicts with Stage port (bind+1 = \(effStage)).")
            }
            return (nil, "Expert port must differ from Stage port.")
        }
        return ((bindPort, stagePort, expertPort), nil)
    }

    func startAgent() {
        guard !isRunning,
              !isBusyTransition,
              !isSelftestRunning,
              !isClearingEpCache,
              !isClearingSliceCache,
              !isUnlinkingHosts,
              !isPairing else {
            return
        }
        bootstrapIfNeeded()
        lastError = nil
        lastNotice = nil
        backgroundInterruptedWarning = false

        let portValidation = validateAgentPorts()
        guard let ports = portValidation.ports else {
            lastError = portValidation.error
            return
        }
        let bindPort = ports.bindPort
        let stagePort = ports.stagePort
        let expertPort = ports.expertPort

        // Sync `<ACCORD_HOME>/local.toml` so unified Stage & Metal EP dispatch picks up
        // Metal backend and optional EP Local SSD Cache settings cleanly.
        guard syncLocalToml(strict: true) else {
            return
        }
        // Pre-create `<ACCORD_HOME>/ep-mmap-slabs` excluded from iCloud backup so managed
        // Metal EP workers launched by the agent use a backup-excluded slab directory.
        _ = try? resolveEpMmapSlabDirectory(create: true)

        let islandCheck = Self.validateIslandIdForSubmit(islandName)
        if let err = islandCheck.error {
            lastError = err
            return
        }
        let effectiveIsland = islandCheck.normalized
        if islandName != effectiveIsland {
            islandName = effectiveIsland
        }
        let bindAddr = "0.0.0.0:\(bindPort)"

        let cbBox = AgentCallbackContext(viewModel: self)
        let retainedCtx = Unmanaged.passRetained(cbBox)
        var vtable = accord_ios_make_engine_vtable()
        var errBuf = [CChar](repeating: 0, count: 1024)

        let rawHandle: OpaquePointer? = bindAddr.withCString { bindPtr in
            effectiveIsland.withCString { islandPtr in
                withUnsafePointer(to: &vtable) { vtablePtr in
                    accord_ios_agent_start(
                        bindPtr,
                        islandPtr,
                        stagePort,
                        expertPort,
                        vtablePtr,
                        accordLogCallback,
                        accordStatusCallback,
                        retainedCtx.toOpaque(),
                        &errBuf,
                        errBuf.count
                    )
                }
            }
        }

        guard let handle = rawHandle else {
            retainedCtx.release()
            let errMsg = Self.decodeCString(errBuf, fallback: "Failed to start Accord.")
            lastError = errMsg
            appendLog(level: 2, message: errMsg)
            return
        }

        activeAgent = ActiveAgentBox(handle: handle, callbackContext: retainedCtx)
        isRunning = true
        lastNotice = "Accord listening on \(bindAddr)."
        let stageLabel = stagePort == 0
            ? (bindPort < UInt16.max ? "\(bindPort + 1) (bind+1)" : "auto")
            : String(stagePort)
        let expertLabel = expertPort == 0 ? "auto" : String(expertPort)
        let cacheLabel = epCacheEnabled ? "ssd-cache" : "zero-disk"
        appendLog(
            level: 0,
            message: "Started Accord on \(bindAddr) (island: \(effectiveIsland), stage_port: \(stageLabel), expert_port: \(expertLabel), ep_cache: \(cacheLabel))."
        )

        startStatusPolling()
        pollStatusOnce()
        refreshMemoryDiagnostics()
    }

    func stopAgent() {
        guard let box = activeAgent, !isBusyTransition else {
            isRunning = false
            return
        }

        isBusyTransition = true
        isStandbyMode = false
        stopStatusPolling()

        // Transfer ownership off MainActor so thread join never stalls UI rendering.
        activeAgent = nil

        Task.detached(priority: .userInitiated) {
            box.stopAndRelease()
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isRunning = false
                self.isBusyTransition = false
                if let current = self.status {
                    self.status = AgentStatusSnapshot(
                        running: false,
                        listenAddr: current.listenAddr,
                        islandId: current.islandId,
                        pairedHosts: current.pairedHosts,
                        workerBusy: false,
                        activeHost: nil,
                        activeWorkerRole: nil,
                        stagePort: current.stagePort,
                        expertPort: current.expertPort,
                        cacheBytes: current.cacheBytes,
                        cacheFiles: current.cacheFiles
                    )
                }
                self.lastNotice = "Accord stopped."
                self.appendLog(level: 0, message: "Accord stopped and Metal resources released.")
                self.refreshMemoryDiagnostics()
                self.refreshEpCacheStats()
            }
        }
    }

    func pairWithHost() {
        guard !isPairing,
              !isBusyTransition,
              !isSelftestRunning,
              !isClearingEpCache,
              !isClearingSliceCache,
              !isUnlinkingHosts else {
            if !isPairing {
                pairErrorMessage = "Wait for the active operation to finish before pairing."
            }
            return
        }
        bootstrapIfNeeded()
        pairErrorMessage = nil
        pairSuccessMessage = nil

        let hostAddr = pairHostAddr.trimmingCharacters(in: .whitespacesAndNewlines)
        let joinCode = pairJoinCode.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !hostAddr.isEmpty else {
            pairErrorMessage = "Enter the Host address (for example, 192.0.2.10:30551)."
            return
        }
        guard !joinCode.isEmpty else {
            pairErrorMessage = "Enter the 8-character Base32 join code shown by accord link open."
            return
        }
        let portValidation = validateAgentPorts()
        guard let ports = portValidation.ports else {
            pairErrorMessage = portValidation.error
            return
        }
        let listenPort = ports.bindPort

        let islandCheck = Self.validateIslandIdForSubmit(islandName)
        if let err = islandCheck.error {
            pairErrorMessage = err
            return
        }
        let effectiveIsland = islandCheck.normalized
        if islandName != effectiveIsland {
            islandName = effectiveIsland
        }

        let existingBox = activeAgent
        if existingBox != nil || isRunning {
            activeAgent = nil
            isBusyTransition = true
            isStandbyMode = false
            stopStatusPolling()
            appendLog(level: 0, message: "Stopping active Accord node before pairing with \(hostAddr)...")
        }
        isPairing = true

        Task.detached(priority: .userInitiated) {
            if let existingBox {
                existingBox.stopAndRelease()
            }
            var outBuf = [CChar](repeating: 0, count: 16384)
            var errBuf = [CChar](repeating: 0, count: 1024)
            let rc: Int32 = hostAddr.withCString { hostPtr in
                joinCode.withCString { codePtr in
                    effectiveIsland.withCString { islandPtr in
                        accord_ios_join_host(
                            hostPtr,
                            codePtr,
                            islandPtr,
                            listenPort,
                            &outBuf,
                            outBuf.count,
                            &errBuf,
                            errBuf.count
                        )
                    }
                }
            }
            let outJson = Self.decodeCString(outBuf, fallback: "")
            let errMsg = Self.decodeCString(errBuf, fallback: "Pairing failed with error code \(rc).")

            await MainActor.run { [weak self] in
                guard let self else { return }
                if existingBox != nil || self.isBusyTransition {
                    self.isBusyTransition = false
                    self.isRunning = false
                    if let current = self.status {
                        self.status = AgentStatusSnapshot(
                            running: false,
                            listenAddr: current.listenAddr,
                            islandId: current.islandId,
                            pairedHosts: current.pairedHosts,
                            workerBusy: false,
                            activeHost: nil,
                            activeWorkerRole: nil,
                            stagePort: current.stagePort,
                            expertPort: current.expertPort,
                            cacheBytes: current.cacheBytes,
                            cacheFiles: current.cacheFiles
                        )
                    }
                }
                self.isPairing = false
                if rc == 0 {
                    if let data = outJson.data(using: .utf8),
                       let parsed = try? JSONDecoder().decode(JoinHostResult.self, from: data) {
                        self.pairSuccessMessage = "Paired with \(parsed.hostId) on island '\(parsed.islandId)'."
                        self.lastNotice = self.pairSuccessMessage
                        self.appendLog(level: 0, message: "Paired with host \(parsed.hostId) (island: \(parsed.islandId)).")
                        if let existing = self.status {
                            self.status = AgentStatusSnapshot(
                                running: existing.running,
                                listenAddr: existing.listenAddr,
                                islandId: parsed.islandId,
                                pairedHosts: parsed.pairedHosts,
                                workerBusy: existing.workerBusy,
                                activeHost: existing.activeHost,
                                activeWorkerRole: existing.activeWorkerRole,
                                stagePort: existing.stagePort,
                                expertPort: existing.expertPort,
                                cacheBytes: existing.cacheBytes,
                                cacheFiles: existing.cacheFiles
                            )
                        } else {
                            self.status = AgentStatusSnapshot(
                                running: self.isRunning,
                                listenAddr: "0.0.0.0:\(listenPort)",
                                islandId: parsed.islandId,
                                pairedHosts: parsed.pairedHosts,
                                workerBusy: false,
                                activeHost: nil,
                                activeWorkerRole: nil,
                                stagePort: nil,
                                expertPort: nil,
                                cacheBytes: 0,
                                cacheFiles: 0
                            )
                        }
                    } else {
                        self.pairSuccessMessage = "Paired successfully."
                        self.lastNotice = "Paired with Host."
                        self.appendLog(level: 0, message: "Paired with Host \(hostAddr).")
                    }
                    self.pairJoinCode = ""
                    self.startAgent()
                    if self.isRunning {
                        self.isPairSheetPresented = false
                    } else if let startErr = self.lastError {
                        self.pairErrorMessage = startErr
                    }
                } else {
                    self.pairErrorMessage = errMsg
                    self.appendLog(level: 2, message: "Pairing failed: \(errMsg)")
                }
            }
        }
    }

    func clearCache() {
        guard !isRunning,
              !isBusyTransition,
              !isSelftestRunning,
              !isClearingEpCache,
              !isClearingSliceCache,
              !isUnlinkingHosts,
              !isPairing,
              status?.workerBusy != true else {
            if isRunning || isBusyTransition || isSelftestRunning || status?.workerBusy == true {
                lastError = "Stop the running node before clearing slice cache."
            }
            return
        }
        bootstrapIfNeeded()
        lastError = nil
        lastNotice = nil

        isClearingSliceCache = true
        Task.detached(priority: .userInitiated) {
            var freedBytes: UInt64 = 0
            var errBuf = [CChar](repeating: 0, count: 1024)
            let rc = accord_ios_clear_cache(&freedBytes, &errBuf, errBuf.count)
            let freedTotal = freedBytes
            let errMsg = Self.decodeCString(errBuf, fallback: "Failed to clear slice cache (code \(rc)).")

            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isClearingSliceCache = false
                if rc == 0 {
                    let formatted = Self.formatBytes(freedTotal)
                    self.lastNotice = "Cleared slice cache (\(formatted) freed)."
                    self.appendLog(level: 0, message: "Cleared slice cache (\(formatted) freed).")
                    if let current = self.status {
                        self.status = AgentStatusSnapshot(
                            running: current.running,
                            listenAddr: current.listenAddr,
                            islandId: current.islandId,
                            pairedHosts: current.pairedHosts,
                            workerBusy: current.workerBusy,
                            activeHost: current.activeHost,
                            activeWorkerRole: current.activeWorkerRole,
                            stagePort: current.stagePort,
                            expertPort: current.expertPort,
                            cacheBytes: 0,
                            cacheFiles: 0
                        )
                    }
                    self.pollStatusOnce()
                } else {
                    self.lastError = errMsg
                    self.appendLog(level: 2, message: errMsg)
                }
            }
        }
    }

    func unlinkAllHosts() {
        guard !isRunning,
              !isBusyTransition,
              !isSelftestRunning,
              !isClearingEpCache,
              !isClearingSliceCache,
              !isUnlinkingHosts,
              !isPairing,
              status?.workerBusy != true else {
            if isRunning || isBusyTransition || isSelftestRunning || status?.workerBusy == true {
                lastError = "Stop the running node before unlinking hosts."
            }
            return
        }
        bootstrapIfNeeded()
        lastError = nil
        lastNotice = nil

        isUnlinkingHosts = true
        Task.detached(priority: .userInitiated) {
            var errBuf = [CChar](repeating: 0, count: 1024)
            let rc = accord_ios_unlink_all(&errBuf, errBuf.count)
            let errMsg = Self.decodeCString(errBuf, fallback: "Failed to unlink paired hosts (code \(rc)).")

            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isUnlinkingHosts = false
                if rc == 0 {
                    self.lastNotice = "Removed all paired hosts."
                    self.appendLog(level: 0, message: "Unlinked all paired hosts.")
                    if let current = self.status {
                        self.status = AgentStatusSnapshot(
                            running: current.running,
                            listenAddr: current.listenAddr,
                            islandId: current.islandId,
                            pairedHosts: [],
                            workerBusy: current.workerBusy,
                            activeHost: nil,
                            activeWorkerRole: current.activeWorkerRole,
                            stagePort: current.stagePort,
                            expertPort: current.expertPort,
                            cacheBytes: current.cacheBytes,
                            cacheFiles: current.cacheFiles
                        )
                    }
                    self.pollStatusOnce()
                } else {
                    self.lastError = errMsg
                    self.appendLog(level: 2, message: errMsg)
                }
            }
        }
    }

    func copyLogs() {
        let targetLogs = filteredLogs
        guard !targetLogs.isEmpty else { return }
        let formatter = Self.mainLogTimeFormatter
        let text = targetLogs.map { entry in
            "[\(formatter.string(from: entry.timestamp))] \(entry.message)"
        }.joined(separator: "\n")
        UIPasteboard.general.string = text
        lastError = nil
        lastNotice = "Copied \(targetLogs.count) log line\(targetLogs.count == 1 ? "" : "s") to clipboard."
    }

    func runEngineSelftest() {
        guard !isAnyWorkerBusy else {
            return
        }
        bootstrapIfNeeded()
        lastError = nil
        let title = "Engine Self-Test"
        lastNotice = "Running \(title)..."
        backgroundInterruptedWarning = false
        isSelftestRunning = true
        selftestStatus = .running

        let args = [
            Self.linkedEnginePluginName(),
            "--accord-expert-worker",
            "--backend", "metal",
            "--selftest",
        ]
        appendLog(level: 0, message: "Starting \(title) (--backend metal --selftest)...")
        let runHandle = MetalWorkerRunHandle()

        Self.launchInProcessWorker(args: args, runHandle: runHandle) { [weak self] rc, errMsg in
            guard let self else { return }
            self.isSelftestRunning = false
            if rc == 0 {
                self.selftestStatus = .passed
                self.lastNotice = "\(title) PASSED."
                self.appendLog(level: 0, message: "\(title) finished: PASS (rc=0).")
            } else {
                let msg = errMsg.isEmpty ? "\(title) failed with exit code \(rc)." : errMsg
                self.selftestStatus = .failed(msg)
                self.lastError = "\(title) FAILED: \(msg)"
                self.appendLog(level: 2, message: "\(title) finished: FAIL (\(msg)).")
            }
            self.refreshMemoryDiagnostics()
            self.refreshEpCacheStats()
        }
    }

    private nonisolated static func launchInProcessWorker(
        args: [String],
        runHandle: MetalWorkerRunHandle,
        completion: @escaping @MainActor (Int32, String) -> Void
    ) {
        Self.workerQueue.async {
            let mutArgv: [UnsafeMutablePointer<CChar>?] = args.map { arg in
                arg.withCString { Darwin.strdup($0) }
            }
            defer {
                for ptr in mutArgv {
                    if let ptr {
                        Darwin.free(ptr)
                    }
                }
            }

            if mutArgv.contains(where: { $0 == nil }) {
                Task { @MainActor in
                    completion(-1, "Out of memory allocating worker arguments.")
                }
                return
            }

            let constArgv: [UnsafePointer<CChar>?] = mutArgv.map { ptr in
                ptr.map { UnsafePointer($0) }
            }

            var errBuf = [CChar](repeating: 0, count: 1024)
            let rc: Int32 = constArgv.withUnsafeBufferPointer { argvBuf in
                errBuf.withUnsafeMutableBufferPointer { errPtr in
                    accord_ios_run_engine_worker(
                        Int32(constArgv.count),
                        argvBuf.baseAddress,
                        nil,
                        runHandle.stopFlagPointer,
                        errPtr.baseAddress,
                        errPtr.count
                    )
                }
            }
            // Keep `runHandle` alive strictly past `accord_ios_run_engine_worker` return.
            withExtendedLifetime(runHandle) {}
            Darwin.fflush(Darwin.stderr)

            let errMsg = Self.decodeCString(errBuf, fallback: "")
            Task { @MainActor in
                completion(rc, errMsg)
            }
        }
    }

    private func activeStderrLogTag() -> (role: UInt8, source: String) {
        if isSelftestRunning || status?.activeWorkerRole?.lowercased() == "expert" {
            return (UInt8(ACCORD_IOS_LOG_ROLE_EXPERT), "expert")
        }
        if status?.workerBusy == true && status?.activeWorkerRole?.lowercased() == "stage" {
            return (UInt8(ACCORD_IOS_LOG_ROLE_STAGE), "stage")
        }
        return (UInt8(ACCORD_IOS_LOG_ROLE_AGENT), "stderr")
    }

    private func appendCapturedStderrLines(_ lines: [String]) {
        var batch: [WorkerLogEntry] = []
        batch.reserveCapacity(lines.count)
        let now = Date()
        let (logRole, logSource) = activeStderrLogTag()
        for raw in lines {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            logSource.withCString { srcPtr in
                trimmed.withCString { linePtr in
                    accord_ios_agent_push_log(logRole, srcPtr, linePtr)
                }
            }
            let upper = trimmed.uppercased()
            let level: Int
            if upper.contains("ERROR")
                || upper.contains("ERR:")
                || upper.contains("FAIL")
                || upper.contains("PANIC")
                || upper.contains("FATAL")
                || upper.contains("EXCEPTION") {
                level = 2
            } else if upper.contains("[SKIP]") || upper.contains("WARNING") {
                level = 1
            } else {
                level = 0
            }
            batch.append(WorkerLogEntry(timestamp: now, level: level, message: trimmed))
        }
        guard !batch.isEmpty else { return }
        if isStandbyMode {
            deferredStandbyLogs.append(contentsOf: batch)
            trimLogBuffer(&deferredStandbyLogs)
            return
        }
        logs.append(contentsOf: batch)
        trimLogBuffer(&logs)
    }

    func appendLog(level: Int, message: String) {
        let trimmed = message.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let entry = WorkerLogEntry(timestamp: Date(), level: level, message: trimmed)
        if isStandbyMode {
            deferredStandbyLogs.append(entry)
            trimLogBuffer(&deferredStandbyLogs)
            return
        }
        logs.append(entry)
        trimLogBuffer(&logs)
    }

    private func trimLogBuffer(_ buffer: inout [WorkerLogEntry]) {
        if buffer.count > maxLogEntries + logTrimBatchSize {
            buffer.removeFirst(buffer.count - maxLogEntries)
        }
    }

    private func flushDeferredStandbyLogs() {
        guard !deferredStandbyLogs.isEmpty else { return }
        let pending = deferredStandbyLogs
        deferredStandbyLogs.removeAll(keepingCapacity: false)
        logs.append(contentsOf: pending)
        trimLogBuffer(&logs)
    }

    func applyStatusJson(_ json: String) {
        guard let data = json.data(using: .utf8),
              let decoded = try? JSONDecoder().decode(AgentStatusSnapshot.self, from: data) else {
            return
        }
        let wasBusy = status?.workerBusy == true
        if status != decoded {
            status = decoded
        }
        if !isBusyTransition && isRunning != decoded.running {
            isRunning = decoded.running
        }
        if isRunning && wasBusy != decoded.workerBusy {
            startStatusPolling()
        }
    }

    private func startStatusPolling() {
        let desiredInterval: TimeInterval = (status?.workerBusy == true) ? 15.0 : 10.0
        if pollTimer != nil && pollIntervalSecs == desiredInterval {
            return
        }
        stopStatusPolling()
        pollIntervalSecs = desiredInterval
        // Status snapshots are pushed by Rust `accordStatusCallback`; this timer refreshes
        // memory telemetry at low cadence only while the dashboard is visible (never in standby).
        pollTimer = Timer.scheduledTimer(withTimeInterval: desiredInterval, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, !self.isStandbyMode else { return }
                self.refreshMemoryDiagnostics()
            }
        }
    }

    private func stopStatusPolling() {
        pollTimer?.invalidate()
        pollTimer = nil
        pollIntervalSecs = 0
    }

    private func pollStatusOnce() {
        guard let handle = activeAgent?.rawHandle else { return }
        if let json = Self.callJsonBufferAPI({ buf, cap, outLen in
            accord_ios_agent_status_json(handle, buf, cap, outLen)
        }) {
            applyStatusJson(json)
        }
    }

    private func restorePersistedSettings() {
        isRestoringSettings = true
        defer { isRestoringSettings = false }

        let defaults = UserDefaults.standard
        if let v = defaults.string(forKey: SettingsKey.islandName) {
            islandName = v
        }
        if let v = defaults.string(forKey: SettingsKey.bindPortText) {
            bindPortText = v
        }
        if let v = defaults.string(forKey: SettingsKey.stagePortText) {
            stagePortText = v
        }
        if let v = defaults.string(forKey: SettingsKey.agentExpertPortText) {
            agentExpertPortText = v
        }
        if defaults.object(forKey: SettingsKey.epCacheEnabled) != nil {
            epCacheEnabled = defaults.bool(forKey: SettingsKey.epCacheEnabled)
        }
        if let v = defaults.string(forKey: SettingsKey.epCacheMaxGiBText) {
            epCacheMaxGiBText = v
        }
        if let v = defaults.string(forKey: SettingsKey.pairHostAddr) {
            pairHostAddr = v
        }
    }

    private func persistString(_ value: String, forKey key: String) {
        guard !isRestoringSettings else { return }
        UserDefaults.standard.set(value, forKey: key)
    }

    private func persistBool(_ value: Bool, forKey key: String) {
        guard !isRestoringSettings else { return }
        UserDefaults.standard.set(value, forKey: key)
    }

    private func resolveAccordHomeDirectory() throws -> URL {
        let appSupport = try FileManager.default.url(
            for: .applicationSupportDirectory,
            in: .userDomainMask,
            appropriateFor: nil,
            create: true
        )
        var accordDir = appSupport.appendingPathComponent("Accord", isDirectory: true)
        try FileManager.default.createDirectory(at: accordDir, withIntermediateDirectories: true)
        var resourceValues = URLResourceValues()
        resourceValues.isExcludedFromBackup = true
        try accordDir.setResourceValues(resourceValues)
        return accordDir
    }

    private func resolveExcludedAccordSubdirectory(named name: String, create: Bool) throws -> URL {
        let accordDir = try resolveAccordHomeDirectory()
        let subdir = accordDir.appendingPathComponent(name, isDirectory: true)
        if create {
            try FileManager.default.createDirectory(at: subdir, withIntermediateDirectories: true)
            var resourceValues = URLResourceValues()
            resourceValues.isExcludedFromBackup = true
            var mutableURL = subdir
            try mutableURL.setResourceValues(resourceValues)
        }
        return subdir
    }

    private func resolveEpCacheDirectory(create: Bool) throws -> URL {
        try resolveExcludedAccordSubdirectory(named: "ep-cache", create: create)
    }

    private func resolveEpMmapSlabDirectory(create: Bool) throws -> URL {
        try resolveExcludedAccordSubdirectory(named: "ep-mmap-slabs", create: create)
    }

    private func parsePort(_ raw: String, allowEmpty: Bool, allowZero: Bool) -> UInt16? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            return allowEmpty ? 0 : nil
        }
        guard let value = UInt16(trimmed) else {
            return nil
        }
        if value == 0 {
            return allowZero ? 0 : nil
        }
        return value
    }

    private nonisolated static func queryMetalRecommendedWorkingSetBytes() -> UInt64 {
        guard let device = MTLCreateSystemDefaultDevice() else {
            return 0
        }
        return UInt64(device.recommendedMaxWorkingSetSize)
    }

    private nonisolated static func readCurrentPhysFootprintBytes() -> UInt64? {
        var info = task_vm_info_data_t()
        let capacity = MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size
        var count = mach_msg_type_number_t(capacity)
        let kr: kern_return_t = withUnsafeMutablePointer(to: &info) { infoPtr in
            infoPtr.withMemoryRebound(to: integer_t.self, capacity: capacity) { intPtr in
                task_info(
                    mach_task_self_,
                    task_flavor_t(TASK_VM_INFO),
                    intPtr,
                    &count
                )
            }
        }
        guard kr == KERN_SUCCESS else { return nil }
        return UInt64(info.phys_footprint)
    }

    private nonisolated static func scanDirectoryStats(at url: URL) -> (bytes: UInt64, files: UInt64) {
        let fm = FileManager.default
        guard fm.fileExists(atPath: url.path) else {
            return (0, 0)
        }
        if (try? url.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink) == true {
            return (0, 0)
        }
        guard let enumerator = fm.enumerator(
            at: url,
            includingPropertiesForKeys: [.isSymbolicLinkKey, .isRegularFileKey, .fileSizeKey],
            options: []
        ) else {
            return (0, 0)
        }
        var totalBytes: UInt64 = 0
        var fileCount: UInt64 = 0
        for case let itemURL as URL in enumerator {
            guard let values = try? itemURL.resourceValues(forKeys: [.isSymbolicLinkKey, .isRegularFileKey, .fileSizeKey]) else {
                continue
            }
            if values.isSymbolicLink == true {
                enumerator.skipDescendants()
                continue
            }
            guard values.isRegularFile == true else {
                continue
            }
            if let size = values.fileSize, size > 0 {
                totalBytes &+= UInt64(size)
            }
            fileCount &+= 1
        }
        return (totalBytes, fileCount)
    }

    private nonisolated static func purgeDirectoryContents(at url: URL) -> (freedBytes: UInt64, errorMessage: String?) {
        let fm = FileManager.default
        guard fm.fileExists(atPath: url.path) else {
            return (0, nil)
        }
        let before = scanDirectoryStats(at: url)
        do {
            let items = try fm.contentsOfDirectory(at: url, includingPropertiesForKeys: nil)
            for item in items {
                try fm.removeItem(at: item)
            }
            var resourceValues = URLResourceValues()
            resourceValues.isExcludedFromBackup = true
            var mutableURL = url
            try? mutableURL.setResourceValues(resourceValues)
            return (before.bytes, nil)
        } catch {
            return (0, "Failed to clear EP SSD cache: \(error.localizedDescription)")
        }
    }

    private nonisolated static func callJsonBufferAPI(
        _ body: (UnsafeMutablePointer<CChar>, Int, UnsafeMutablePointer<Int>) -> Int32
    ) -> String? {
        var capacity = 8192
        for _ in 0..<2 {
            var buf = [CChar](repeating: 0, count: capacity)
            var outLen: Int = 0
            let rc = buf.withUnsafeMutableBufferPointer { ptr -> Int32 in
                guard let base = ptr.baseAddress else { return -1 }
                return body(base, ptr.count, &outLen)
            }
            if rc == 0 {
                if outLen > 0 && outLen < buf.count {
                    let bytes = buf.prefix(outLen).map { UInt8(bitPattern: $0) }
                    return String(decoding: bytes, as: UTF8.self)
                }
                return decodeCString(buf, fallback: "")
            }
            if outLen > capacity && outLen < 4 * 1024 * 1024 {
                capacity = outLen + 1
                continue
            }
            break
        }
        return nil
    }

    private nonisolated static func escapeTomlBasicString(_ value: String) -> String {
        var out = ""
        out.reserveCapacity(value.count + 4)
        for scalar in value.unicodeScalars {
            switch scalar {
            case "\\":
                out.append("\\\\")
            case "\"":
                out.append("\\\"")
            case "\n":
                out.append("\\n")
            case "\r":
                out.append("\\r")
            case "\t":
                out.append("\\t")
            default:
                if scalar.value < 0x20 || scalar.value == 0x7F {
                    out.append(String(format: "\\u%04X", scalar.value))
                } else {
                    out.unicodeScalars.append(scalar)
                }
            }
        }
        return out
    }

    private enum EpCacheMaxGiBParsed {
        case unlimited
        case bounded(String)
        case invalid
    }

    private nonisolated static func parseEpCacheMaxGiBArg(_ raw: String) -> EpCacheMaxGiBParsed {
        let normalized = raw
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: ",", with: ".")
        if normalized.isEmpty {
            return .unlimited
        }
        guard let value = Double(normalized),
              value.isFinite,
              value >= 0.0 else {
            return .invalid
        }
        if value == 0.0 {
            return .unlimited
        }
        let safe = max(value, 0.001)
        var formatted = String(format: "%.3f", locale: Locale(identifier: "en_US_POSIX"), safe)
        while formatted.hasSuffix("0") {
            let candidate = String(formatted.dropLast())
            if candidate.hasSuffix(".") {
                break
            }
            formatted = candidate
        }
        return .bounded(formatted)
    }

    private nonisolated static func linkedEnginePluginName() -> String {
        guard let ptr = accord_ios_engine_plugin_name() else {
            return "accord-engine-worker"
        }
        let name = String(cString: ptr).trimmingCharacters(in: .whitespacesAndNewlines)
        return name.isEmpty ? "accord-engine-worker" : name
    }

    private nonisolated static func decodeCString(_ buffer: [CChar], fallback: String) -> String {
        let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        let decoded = String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        return decoded.isEmpty ? fallback : decoded
    }

    nonisolated static var appVersionSummary: String {
        let info = Bundle.main.infoDictionary
        let version = info?["CFBundleShortVersionString"] as? String ?? "0.6.0"
        let build = info?["CFBundleVersion"] as? String ?? "1"
        return "Accord v\(version) (build \(build))"
    }

    nonisolated static func formatBytes(_ bytes: UInt64) -> String {
        let gib = Double(bytes) / Double(1024 * 1024 * 1024)
        if gib >= 1.0 {
            return String(format: "%.2f GiB", gib)
        }
        let mib = Double(bytes) / Double(1024 * 1024)
        if mib >= 1.0 {
            return String(format: "%.1f MiB", mib)
        }
        let kib = Double(bytes) / 1024.0
        if kib >= 1.0 {
            return String(format: "%.1f KiB", kib)
        }
        return "\(bytes) B"
    }
}
