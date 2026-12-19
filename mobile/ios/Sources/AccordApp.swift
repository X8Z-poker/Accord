// AccordApp.swift
//
// MIT License. SwiftUI application entry point for Accord on iOS / iPadOS 17.0+.
// Monitors foreground `scenePhase` and keeps `UIApplication.shared.isIdleTimerDisabled`
// enabled while the in-process Accord agent or Engine Self-Test is running.

import SwiftUI
import UIKit

@main
struct AccordApp: App {
    @State private var viewModel = WorkerViewModel()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            ContentView(viewModel: viewModel)
                .onAppear {
                    viewModel.bootstrapIfNeeded()
                    updateIdleTimer(running: viewModel.keepsScreenAwake)
                }
                .onChange(of: viewModel.keepsScreenAwake) { _, running in
                    updateIdleTimer(running: running)
                }
                .onChange(of: scenePhase) { _, newPhase in
                    viewModel.handleScenePhaseChange(newPhase)
                    if newPhase == .active {
                        updateIdleTimer(running: viewModel.keepsScreenAwake)
                    } else if newPhase == .background {
                        updateIdleTimer(running: false)
                    }
                }
        }
    }

    @MainActor
    private func updateIdleTimer(running: Bool) {
        UIApplication.shared.isIdleTimerDisabled = running
    }
}
