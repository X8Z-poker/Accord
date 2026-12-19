// LowPowerStandbyView.swift
//
// MIT License. Pure black full-screen dim overlay for long foreground Accord sessions.
// Minimizes OLED/display power and glare while keeping iOS Metal execution active.

import SwiftUI

struct LowPowerStandbyView: View {
    let viewModel: WorkerViewModel
    @State private var standbyFootprintBytes: UInt64?
    @State private var standbySafeBudgetBytes: UInt64?

    var body: some View {
        ZStack {
            Color.black
                .ignoresSafeArea()

            VStack(spacing: 20) {
                Spacer()

                let isActive = viewModel.status?.workerBusy == true
                Image(systemName: isActive ? "bolt.fill" : "moon.fill")
                    .font(.system(size: 28))
                    .foregroundStyle(isActive ? Color.green.opacity(0.65) : Color.white.opacity(0.28))

                Text(viewModel.standbyTitle)
                    .font(.system(.headline, design: .monospaced))
                    .foregroundStyle(Color.white.opacity(0.55))

                VStack(spacing: 8) {
                    if let activeHost = viewModel.status?.activeHost, !activeHost.isEmpty {
                        statusLine(label: "Host", value: activeHost)
                    } else if let listen = viewModel.status?.listenAddr {
                        statusLine(label: "Listening", value: listen)
                    }

                    if let stagePort = viewModel.status?.stagePort,
                       let expertPort = viewModel.status?.expertPort {
                        statusLine(label: "Ports", value: "Stage \(stagePort) / EP \(expertPort)")
                    } else if let stagePort = viewModel.status?.stagePort {
                        statusLine(label: "Stage Port", value: "\(stagePort)")
                    } else if let expertPort = viewModel.status?.expertPort {
                        statusLine(label: "Expert Port", value: "\(expertPort)")
                    }

                    if let footprint = standbyFootprintBytes {
                        statusLine(
                            label: "Footprint",
                            value: WorkerViewModel.formatBytes(footprint)
                        )
                    }

                    if viewModel.metalWorkingSetBytes > 0 {
                        statusLine(
                            label: "Metal Ceiling",
                            value: WorkerViewModel.formatBytes(viewModel.metalWorkingSetBytes)
                        )
                    }

                    if let safeBudget = standbySafeBudgetBytes {
                        statusLine(
                            label: "Safe Budget",
                            value: WorkerViewModel.formatBytes(safeBudget)
                        )
                    }

                    let hostCount = viewModel.status?.pairedHosts.count ?? 0
                    statusLine(label: "Paired Hosts", value: "\(hostCount)")
                }
                .padding(.top, 4)

                Text(
                    viewModel.isServingMetalEP
                        ? "Keep Accord in the foreground while serving Metal experts.\nTip: Enable iOS Guided Access (triple-click side button) to prevent accidental lock."
                        : "Keep Accord in the foreground while serving distributed inference.\nTip: Enable iOS Guided Access (triple-click side button) to prevent accidental lock."
                )
                .font(.caption)
                .multilineTextAlignment(.center)
                .foregroundStyle(Color.white.opacity(0.26))
                .padding(.horizontal, 32)
                .padding(.top, 12)

                Spacer()

                Button {
                    viewModel.isStandbyMode = false
                } label: {
                    Text("Exit Low-Power Standby")
                        .font(.subheadline.weight(.medium))
                        .foregroundStyle(Color.white.opacity(0.55))
                        .padding(.horizontal, 20)
                        .padding(.vertical, 10)
                        .overlay(
                            RoundedRectangle(cornerRadius: 10)
                                .stroke(Color.white.opacity(0.22), lineWidth: 1)
                        )
                }
                .padding(.bottom, 36)
            }
            .contentShape(Rectangle())
            .onTapGesture {
                viewModel.isStandbyMode = false
            }
        }
        .onAppear {
            standbyFootprintBytes = viewModel.currentFootprintBytes
            standbySafeBudgetBytes = viewModel.memoryDiag?.safeBudgetBytes
        }
        .statusBarHidden(true)
        .persistentSystemOverlays(.hidden)
    }

    private func statusLine(label: String, value: String) -> some View {
        HStack(spacing: 8) {
            Text(label + ":")
                .foregroundStyle(Color.white.opacity(0.32))
            Text(value)
                .foregroundStyle(Color.white.opacity(0.55))
                .monospacedDigit()
        }
        .font(.system(.subheadline, design: .monospaced))
    }
}
