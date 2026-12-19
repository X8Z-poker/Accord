// ContentView.swift
//
// MIT License. Unified single-screen control interface for Accord on iOS / iPadOS 17.0+.

import SwiftUI

struct ContentView: View {
    @Bindable var viewModel: WorkerViewModel
    @State private var isAdvancedExpanded = false
    @State private var confirmClearEpCache = false
    @State private var confirmClearSliceCache = false
    @State private var confirmUnlinkAll = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 16) {
                    if viewModel.memoryDiag?.entitlementSuspectedMissing == true {
                        entitlementWarningBanner
                    }

                    if viewModel.backgroundInterruptedWarning {
                        backgroundWarningBanner
                    }

                    if let error = viewModel.lastError {
                        feedbackBanner(text: error, tint: .red, icon: "exclamationmark.triangle.fill")
                    } else if let notice = viewModel.lastNotice {
                        feedbackBanner(text: notice, tint: .blue, icon: "info.circle.fill")
                    }

                    foregroundGuidanceRow
                    PrimaryControlCardView(viewModel: viewModel)
                    MemoryDiagnosticsCardView(viewModel: viewModel)
                    AdvancedSettingsCardView(
                        viewModel: viewModel,
                        isAdvancedExpanded: $isAdvancedExpanded,
                        confirmClearEpCache: $confirmClearEpCache,
                        confirmClearSliceCache: $confirmClearSliceCache,
                        confirmUnlinkAll: $confirmUnlinkAll
                    )
                    LogConsoleCardView(viewModel: viewModel)

                    Text(WorkerViewModel.appVersionSummary)
                        .font(.caption2)
                        .foregroundStyle(.tertiary)
                        .padding(.top, 2)
                        .padding(.bottom, 8)
                }
                .padding()
                .frame(maxWidth: 780)
                .frame(maxWidth: .infinity)
            }
            .navigationTitle("Accord")
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button {
                        viewModel.refreshMemoryDiagnostics()
                        viewModel.refreshEpCacheStats()
                    } label: {
                        Label("Refresh", systemImage: "arrow.clockwise")
                    }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    HStack(spacing: 10) {
                        unifiedStatusPill
                        Button {
                            viewModel.isStandbyMode = true
                        } label: {
                            Image(systemName: "moon.fill")
                        }
                        .accessibilityLabel("Standby")
                        .disabled(!viewModel.isRunning)
                    }
                }
            }
        }
        .sheet(isPresented: $viewModel.isPairSheetPresented) {
            pairWithHostSheet
        }
        .fullScreenCover(isPresented: $viewModel.isStandbyMode) {
            LowPowerStandbyView(viewModel: viewModel)
        }
        .alert("Clear EP Cache?", isPresented: $confirmClearEpCache) {
            Button("Cancel", role: .cancel) {}
            Button("Clear", role: .destructive) {
                viewModel.clearEpCache()
            }
        } message: {
            Text("Deletes cached expert weights in Application Support/Accord/ep-cache.")
        }
        .alert("Clear Slice Cache?", isPresented: $confirmClearSliceCache) {
            Button("Cancel", role: .cancel) {}
            Button("Clear Slice Cache", role: .destructive) {
                viewModel.clearCache()
            }
        } message: {
            Text("Prunes all cached GGUF stage slices and temporary files.")
        }
        .alert("Unlink All Hosts?", isPresented: $confirmUnlinkAll) {
            Button("Cancel", role: .cancel) {}
            Button("Unlink All", role: .destructive) {
                viewModel.unlinkAllHosts()
            }
        } message: {
            Text("This removes all saved Host pairing credentials on this device. You will need to pair again with accord link open.")
        }
    }

    private var unifiedStatusPill: some View {
        let color = viewModel.unifiedStatusColor
        return HStack(spacing: 6) {
            Circle()
                .fill(color)
                .frame(width: 8, height: 8)
            Text(viewModel.unifiedStatusLabel)
                .font(.caption.weight(.semibold))
                .foregroundStyle(color)
                .lineLimit(1)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(color.opacity(0.14), in: Capsule())
    }

    private var entitlementWarningBanner: some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: "exclamationmark.octagon.fill")
                .font(.title2)
                .foregroundStyle(.white)
            VStack(alignment: .leading, spacing: 4) {
                Text("Increased Memory Limit Missing")
                    .font(.headline)
                    .foregroundStyle(.white)
                Text("Your signing tool stripped com.apple.developer.kernel.increased-memory-limit, cutting usable Metal memory roughly in half. Re-sign with AltStore Classic 2.2+ or Xcode Personal Team.")
                    .font(.subheadline)
                    .foregroundStyle(.white.opacity(0.95))
            }
        }
        .padding()
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.red.gradient, in: RoundedRectangle(cornerRadius: 14))
    }

    private var backgroundWarningBanner: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.orange)
            VStack(alignment: .leading, spacing: 2) {
                Text("Foreground Required for Metal GPU")
                    .font(.subheadline.weight(.semibold))
                Text("iOS pauses Metal execution when the app leaves the foreground. Keep Accord visible or use Low-Power Standby with Guided Access.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Button("Dismiss") {
                viewModel.backgroundInterruptedWarning = false
            }
            .font(.caption)
        }
        .padding(12)
        .background(Color.orange.opacity(0.14), in: RoundedRectangle(cornerRadius: 12))
    }

    private var foregroundGuidanceRow: some View {
        HStack(spacing: 8) {
            Image(systemName: "sun.max.fill")
                .font(.caption)
                .foregroundStyle(.secondary)
            Text("Keep Accord in the foreground while serving. Use Low-Power Standby to dim the screen.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 10))
    }

    private func feedbackBanner(text: String, tint: Color, icon: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: icon)
                .foregroundStyle(tint)
            Text(text)
                .font(.subheadline)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(12)
        .background(tint.opacity(0.12), in: RoundedRectangle(cornerRadius: 12))
    }

    private var pairWithHostSheet: some View {
        NavigationStack {
            Form {
                Section {
                    TextField("Host IP:Port (e.g. 192.0.2.10:30551)", text: $viewModel.pairHostAddr)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .keyboardType(.URL)
                    TextField("8-char Base32 Join Code", text: $viewModel.pairJoinCode)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .keyboardType(.asciiCapable)
                    TextField("Island ID (e.g. ipad-worker)", text: $viewModel.islandName)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .keyboardType(.asciiCapable)
                } header: {
                    Text("Pair with Host (accord link open)")
                } footer: {
                    VStack(alignment: .leading, spacing: 4) {
                        if let err = viewModel.islandNameValidationError {
                            Text(err)
                                .foregroundStyle(.red)
                        } else {
                            Text("Island ID — \(WorkerViewModel.islandIdAllowedHint)")
                        }
                        Text("Run accord link open on your Accord Host machine, then enter its LAN address and 8-character Base32 code here.")
                    }
                }

                if let err = viewModel.pairErrorMessage {
                    Section {
                        Text(err)
                            .foregroundStyle(.red)
                            .font(.subheadline)
                    }
                }
                if let ok = viewModel.pairSuccessMessage {
                    Section {
                        Text(ok)
                            .foregroundStyle(.green)
                            .font(.subheadline)
                    }
                }

                Section {
                    Button {
                        viewModel.pairWithHost()
                    } label: {
                        HStack {
                            if viewModel.isPairing {
                                ProgressView()
                            }
                            Text(viewModel.isPairing ? "Pairing..." : "Pair & Start")
                                .frame(maxWidth: .infinity)
                        }
                    }
                    .disabled(
                        viewModel.isPairing
                            || viewModel.isBusyTransition
                            || viewModel.isSelftestRunning
                            || viewModel.isClearingEpCache
                            || viewModel.isClearingSliceCache
                            || viewModel.isUnlinkingHosts
                    )
                }
            }
            .navigationTitle("Pair with Host")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Done") {
                        viewModel.isPairSheetPresented = false
                    }
                }
            }
        }
    }
}

private struct PrimaryControlCardView: View {
    let viewModel: WorkerViewModel

    var body: some View {
        let startDisabled = viewModel.isBusyTransition
            || viewModel.isSelftestRunning
            || viewModel.isClearingEpCache
            || viewModel.isClearingSliceCache
            || viewModel.isUnlinkingHosts
            || viewModel.isPairing

        VStack(alignment: .leading, spacing: 14) {
            Button {
                viewModel.toggleAgent()
            } label: {
                HStack(spacing: 8) {
                    if viewModel.isBusyTransition {
                        ProgressView()
                            .tint(.white)
                    } else {
                        Image(systemName: viewModel.isRunning ? "stop.fill" : "play.fill")
                    }
                    Text(
                        viewModel.isBusyTransition
                            ? "Stopping..."
                            : (viewModel.isRunning ? "Stop" : "Start")
                    )
                    .font(.headline)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 12)
            }
            .buttonStyle(.borderedProminent)
            .tint(viewModel.isRunning ? .red : .accentColor)
            .disabled(startDisabled)

            if viewModel.isRunning {
                activePortsSummary
            } else {
                Text("Serves both pipeline stages and Metal Expert Parallelism automatically for paired Accord Hosts.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Button {
                viewModel.pairErrorMessage = nil
                viewModel.pairSuccessMessage = nil
                viewModel.isPairSheetPresented = true
            } label: {
                Label("Pair Host…", systemImage: "link.badge.plus")
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 8)
            }
            .buttonStyle(.bordered)
            .disabled(startDisabled)

            Divider()

            VStack(alignment: .leading, spacing: 6) {
                Text("Paired Hosts")
                    .font(.subheadline.weight(.semibold))

                let hosts = viewModel.status?.pairedHosts ?? []
                if hosts.isEmpty {
                    Text("No paired hosts yet. Run accord link open on your Host, then tap Pair Host…")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(hosts, id: \.self) { host in
                        HStack(spacing: 8) {
                            Image(systemName: viewModel.status?.activeHost == host ? "bolt.circle.fill" : "desktopcomputer")
                                .foregroundStyle(viewModel.status?.activeHost == host ? .green : .secondary)
                            Text(host)
                                .font(.system(.caption, design: .monospaced))
                            Spacer()
                            if viewModel.status?.activeHost == host {
                                Text("Active")
                                    .font(.caption2.weight(.semibold))
                                    .foregroundStyle(.green)
                            }
                        }
                    }
                }
            }

            Button {
                viewModel.isStandbyMode = true
            } label: {
                Label("Enter Low-Power Standby", systemImage: "moon.stars.fill")
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 8)
            }
            .buttonStyle(.bordered)
            .disabled(!viewModel.isRunning)
        }
        .padding()
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 14))
    }

    @ViewBuilder
    private var activePortsSummary: some View {
        let listen = viewModel.status?.listenAddr ?? "0.0.0.0:\(viewModel.bindPortText)"
        let stagePort = viewModel.status?.stagePort
        let expertPort = viewModel.status?.expertPort
        let detail: String = {
            if let sp = stagePort, let ep = expertPort {
                return "Listening on \(listen) (Stage \(sp), EP \(ep))"
            }
            if let sp = stagePort {
                return "Listening on \(listen) (Stage \(sp))"
            }
            if let ep = expertPort {
                return "Listening on \(listen) (EP \(ep))"
            }
            return "Listening on \(listen)"
        }()
        Text(detail)
            .font(.system(.caption, design: .monospaced))
            .foregroundStyle(.secondary)
    }
}

private struct MemoryDiagnosticsCardView: View {
    let viewModel: WorkerViewModel

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Memory Diagnostics", systemImage: "memorychip")
                    .font(.headline)
                Spacer()
                Text("Metal")
                    .font(.caption.weight(.semibold))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(Color.accentColor.opacity(0.15), in: Capsule())
            }

            if let diag = viewModel.memoryDiag {
                Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 8) {
                    GridRow {
                        Text("Physical RAM")
                            .foregroundStyle(.secondary)
                        Text(WorkerViewModel.formatBytes(diag.physicalBytes))
                            .fontWeight(.medium)
                            .monospacedDigit()
                    }
                    GridRow {
                        Text("Jetsam Available")
                            .foregroundStyle(.secondary)
                        Text(WorkerViewModel.formatBytes(diag.procAvailableBytes))
                            .fontWeight(.medium)
                            .monospacedDigit()
                    }
                    GridRow {
                        Text("Current Footprint")
                            .foregroundStyle(.secondary)
                        Text(
                            viewModel.currentFootprintBytes.map(WorkerViewModel.formatBytes)
                                ?? "Unavailable"
                        )
                        .fontWeight(.medium)
                        .monospacedDigit()
                    }
                    GridRow {
                        Text("Metal Working Set")
                            .foregroundStyle(.secondary)
                        Text(
                            viewModel.metalWorkingSetBytes > 0
                                ? WorkerViewModel.formatBytes(viewModel.metalWorkingSetBytes)
                                : "Unavailable"
                        )
                        .fontWeight(.medium)
                        .monospacedDigit()
                    }
                    GridRow {
                        Text("Safe Budget")
                            .foregroundStyle(.secondary)
                        Text(WorkerViewModel.formatBytes(diag.safeBudgetBytes))
                            .fontWeight(.semibold)
                            .foregroundStyle(diag.entitlementSuspectedMissing ? .orange : .green)
                            .monospacedDigit()
                    }
                }
                .font(.subheadline)
            } else {
                Text("Memory telemetry unavailable.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
        }
        .padding()
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 14))
    }
}

private struct AdvancedSettingsCardView: View {
    @Bindable var viewModel: WorkerViewModel
    @Binding var isAdvancedExpanded: Bool
    @Binding var confirmClearEpCache: Bool
    @Binding var confirmClearSliceCache: Bool
    @Binding var confirmUnlinkAll: Bool

    var body: some View {
        let agentInputsLocked = viewModel.isRunning || viewModel.isBusyTransition
        let maintenanceLocked = viewModel.isAnyWorkerBusy
            || viewModel.isPairing
            || viewModel.status?.workerBusy == true
        let cacheInputsLocked = maintenanceLocked

        DisclosureGroup(isExpanded: $isAdvancedExpanded) {
            VStack(alignment: .leading, spacing: 16) {
                // 1. Identity & Ports
                VStack(alignment: .leading, spacing: 10) {
                    Text("Identity & Ports")
                        .font(.subheadline.weight(.semibold))

                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text("Island ID")
                                .frame(width: 96, alignment: .leading)
                                .foregroundStyle(.secondary)
                            TextField("ipad-worker", text: $viewModel.islandName)
                                .textFieldStyle(.roundedBorder)
                                .textInputAutocapitalization(.never)
                                .autocorrectionDisabled()
                                .keyboardType(.asciiCapable)
                                .disabled(agentInputsLocked)
                        }
                        if let err = viewModel.islandNameValidationError {
                            Text(err)
                                .font(.caption2)
                                .foregroundStyle(.red)
                        } else {
                            Text(WorkerViewModel.islandIdAllowedHint)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                    }
                    HStack {
                        Text("Bind Port")
                            .frame(width: 96, alignment: .leading)
                            .foregroundStyle(.secondary)
                        TextField("30550", text: $viewModel.bindPortText)
                            .textFieldStyle(.roundedBorder)
                            .keyboardType(.numberPad)
                            .disabled(agentInputsLocked)
                    }
                    HStack {
                        Text("Stage Port")
                            .frame(width: 96, alignment: .leading)
                            .foregroundStyle(.secondary)
                        TextField("30551 (0 = bind+1)", text: $viewModel.stagePortText)
                            .textFieldStyle(.roundedBorder)
                            .keyboardType(.numberPad)
                            .disabled(agentInputsLocked)
                    }
                    HStack {
                        Text("Expert Port")
                            .frame(width: 96, alignment: .leading)
                            .foregroundStyle(.secondary)
                        TextField("30552 (0 = auto)", text: $viewModel.agentExpertPortText)
                            .textFieldStyle(.roundedBorder)
                            .keyboardType(.numberPad)
                            .disabled(agentInputsLocked)
                    }
                }
                .font(.subheadline)
                .padding(.top, 10)

                Divider()

                // 2. EP Local SSD Cache
                VStack(alignment: .leading, spacing: 10) {
                    Text("EP Local SSD Cache")
                        .font(.subheadline.weight(.semibold))

                    Toggle("Enable Local SSD Cache", isOn: $viewModel.epCacheEnabled)
                        .font(.subheadline)
                        .disabled(cacheInputsLocked)

                    if viewModel.epCacheEnabled {
                        HStack {
                            Text("Max Cache (GiB)")
                                .frame(width: 116, alignment: .leading)
                                .foregroundStyle(.secondary)
                            TextField("8.0 (0 = unlimited)", text: $viewModel.epCacheMaxGiBText)
                                .textFieldStyle(.roundedBorder)
                                .keyboardType(.decimalPad)
                                .disabled(cacheInputsLocked)
                        }
                        .font(.subheadline)

                        Text("Stores verified expert weights in Application Support/Accord/ep-cache (excluded from iCloud backup) and syncs to local.toml.")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    } else {
                        Text("Zero-disk mode is active by default. Enable to cache expert weights on local SSD across sessions.")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }

                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("EP Cache Usage")
                                .font(.subheadline.weight(.medium))
                            Text("\(WorkerViewModel.formatBytes(viewModel.epCacheBytes)) (\(viewModel.epCacheFiles) file\(viewModel.epCacheFiles == 1 ? "" : "s"))")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .monospacedDigit()
                        }
                        Spacer()
                        Button("Clear EP Cache") {
                            confirmClearEpCache = true
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(maintenanceLocked)
                    }
                }

                Divider()

                // 3. Cache & Pairing Maintenance
                VStack(alignment: .leading, spacing: 10) {
                    Text("Cache & Pairing Maintenance")
                        .font(.subheadline.weight(.semibold))

                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Stage Slice Cache")
                                .font(.subheadline.weight(.medium))
                            let bytes = viewModel.status?.cacheBytes ?? 0
                            let files = viewModel.status?.cacheFiles ?? 0
                            Text("\(WorkerViewModel.formatBytes(bytes)) (\(files) file\(files == 1 ? "" : "s"))")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .monospacedDigit()
                        }
                        Spacer()
                        Button("Clear Slice Cache") {
                            confirmClearSliceCache = true
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(maintenanceLocked)
                    }

                    Button(role: .destructive) {
                        confirmUnlinkAll = true
                    } label: {
                        Label("Unlink All Hosts", systemImage: "link.badge.minus")
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 6)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(maintenanceLocked)
                }

                Divider()

                // 4. Diagnostics
                VStack(alignment: .leading, spacing: 12) {
                    Text("Diagnostics")
                        .font(.subheadline.weight(.semibold))

                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("Engine Self-Test")
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(.secondary)
                            Spacer()
                            statusBadge(for: viewModel.selftestStatus)
                        }

                        Button {
                            viewModel.runEngineSelftest()
                        } label: {
                            HStack(spacing: 6) {
                                if viewModel.isSelftestRunning {
                                    ProgressView()
                                } else {
                                    Image(systemName: "checkmark.seal")
                                }
                                Text(viewModel.isSelftestRunning ? "Running..." : "Test Engine")
                                    .fontWeight(.medium)
                            }
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 8)
                        }
                        .buttonStyle(.bordered)
                        .disabled(viewModel.isAnyWorkerBusy)

                        if case .failed(let reason) = viewModel.selftestStatus {
                            Text(reason)
                                .font(.caption)
                                .foregroundStyle(.red)
                        } else {
                            Text("Runs --backend metal --selftest to verify Metal compute parity and loopback health.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
        } label: {
            Label("Advanced Settings", systemImage: "slider.horizontal.3")
                .font(.headline)
                .foregroundStyle(.primary)
        }
        .padding()
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 14))
    }

    @ViewBuilder
    private func statusBadge(for status: SelftestStatus) -> some View {
        switch status {
        case .idle:
            EmptyView()
        case .running:
            Text("RUNNING")
                .font(.caption2.weight(.bold))
                .foregroundStyle(.blue)
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(Color.blue.opacity(0.14), in: Capsule())
        case .passed:
            Text("PASS")
                .font(.caption2.weight(.bold))
                .foregroundStyle(.green)
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(Color.green.opacity(0.16), in: Capsule())
        case .failed:
            Text("FAIL")
                .font(.caption2.weight(.bold))
                .foregroundStyle(.red)
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(Color.red.opacity(0.16), in: Capsule())
        }
    }
}

private struct LogConsoleCardView: View {
    @Bindable var viewModel: WorkerViewModel

    var body: some View {
        let displayedLogs = viewModel.filteredLogs

        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Label("Recent Logs", systemImage: "terminal")
                    .font(.headline)
                Spacer()
                ShareLink(
                    item: LogExportDocument(entries: displayedLogs),
                    preview: SharePreview("Accord Logs", image: Image(systemName: "doc.text"))
                ) {
                    Label("Share", systemImage: "square.and.arrow.up")
                        .font(.caption)
                }
                .disabled(displayedLogs.isEmpty)

                Button {
                    viewModel.copyLogs()
                } label: {
                    Label("Copy", systemImage: "doc.on.doc")
                        .font(.caption)
                }
                .disabled(displayedLogs.isEmpty)

                Button("Clear") {
                    viewModel.logs.removeAll()
                }
                .font(.caption)
                .disabled(viewModel.logs.isEmpty)
            }

            HStack(spacing: 10) {
                Picker("Log Filter", selection: $viewModel.logFilter) {
                    ForEach(LogFilter.allCases) { filter in
                        Text(filter.rawValue).tag(filter)
                    }
                }
                .pickerStyle(.segmented)
                .controlSize(.small)

                Button {
                    viewModel.logAutoScroll.toggle()
                } label: {
                    Label("Auto", systemImage: viewModel.logAutoScroll ? "arrow.down.to.line.circle.fill" : "arrow.down.to.line.circle")
                        .font(.caption)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .tint(viewModel.logAutoScroll ? .accentColor : .secondary)
            }

            if displayedLogs.isEmpty {
                Text(
                    viewModel.logs.isEmpty
                        ? "No logs yet. Tap Start, pair with a Host, or run Test Engine in Advanced Settings."
                        : "No log lines match the \(viewModel.logFilter.rawValue) filter."
                )
                .font(.caption)
                .foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.vertical, 12)
            } else {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 4) {
                            ForEach(displayedLogs) { entry in
                                HStack(alignment: .top, spacing: 6) {
                                    Text(entry.timestamp, style: .time)
                                        .foregroundStyle(.secondary)
                                    Text(entry.message)
                                        .foregroundStyle(entry.level >= 2 ? .red : (entry.level == 1 ? .orange : .primary))
                                        .textSelection(.enabled)
                                }
                                .font(.system(.caption2, design: .monospaced))
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .id(entry.id)
                            }
                            Color.clear
                                .frame(height: 1)
                                .id("log-bottom-anchor")
                        }
                    }
                    .frame(minHeight: 140, maxHeight: 280)
                    .onChange(of: displayedLogs.last?.id) { _, _ in
                        if viewModel.logAutoScroll {
                            proxy.scrollTo("log-bottom-anchor", anchor: .bottom)
                        }
                    }
                    .onChange(of: viewModel.logFilter) { _, _ in
                        if viewModel.logAutoScroll {
                            proxy.scrollTo("log-bottom-anchor", anchor: .bottom)
                        }
                    }
                    .onChange(of: viewModel.logAutoScroll) { _, enabled in
                        if enabled {
                            proxy.scrollTo("log-bottom-anchor", anchor: .bottom)
                        }
                    }
                }
            }
        }
        .padding()
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 14))
    }
}
