// StderrCapture.swift
//
// MIT License. Deadlock-free POSIX pipe capture for `STDERR_FILENO` so C/C++
// `fprintf(stderr, ...)` output (including `--selftest` output and
// Metal diagnostics) appears in the in-app log console on sideloaded
// iOS / iPadOS devices without Xcode attached.

import Darwin
import Dispatch
import Foundation

final class StderrPipeCapture: @unchecked Sendable {
    /// Per-session state owned exclusively by `queue` so stopping and restarting
    /// capture can never race with an older source's event or cancel handlers.
    private final class CaptureSession: @unchecked Sendable {
        private static let flushThrottleMs = 250
        private static let immediateFlushThreshold = 128

        private let readFd: Int32
        private let maxLineBytes: Int
        private let queue: DispatchQueue
        private var chunk = [UInt8](repeating: 0, count: 4096)
        private var lineBuffer: [UInt8] = []
        private var pendingLines: [String] = []
        private var flushScheduled = false
        private var onLines: (@Sendable ([String]) -> Void)?

        init(
            readFd: Int32,
            maxLineBytes: Int,
            queue: DispatchQueue,
            onLines: @escaping @Sendable ([String]) -> Void
        ) {
            self.readFd = readFd
            self.maxLineBytes = maxLineBytes
            self.queue = queue
            self.onLines = onLines
            self.lineBuffer.reserveCapacity(1024)
            self.pendingLines.reserveCapacity(32)
        }

        func drainAvailableBytes(source: DispatchSourceRead?) {
            var sawEOF = false

            while true {
                let fd = readFd
                let bytesRead: Int = chunk.withUnsafeMutableBytes { rawBuf in
                    guard let base = rawBuf.baseAddress else { return -1 }
                    return Darwin.read(fd, base, rawBuf.count)
                }
                if bytesRead > 0 {
                    appendChunkBytes(count: bytesRead)
                } else if bytesRead == 0 {
                    sawEOF = true
                    break
                } else {
                    let err = errno
                    if err == EINTR {
                        continue
                    }
                    if err == EAGAIN || err == EWOULDBLOCK {
                        break
                    }
                    break
                }
            }

            if sawEOF && !lineBuffer.isEmpty {
                flushLineBuffer()
            }

            if sawEOF || pendingLines.count >= Self.immediateFlushThreshold {
                deliverPendingLinesNow()
            } else if !pendingLines.isEmpty {
                scheduleThrottledFlush()
            }

            if sawEOF {
                source?.cancel()
            }
        }

        func cancelAndClose() {
            deliverPendingLinesNow()
            onLines = nil
            flushScheduled = false
            pendingLines.removeAll(keepingCapacity: false)
            lineBuffer.removeAll(keepingCapacity: false)
            Darwin.close(readFd)
        }

        private func scheduleThrottledFlush() {
            guard !flushScheduled else { return }
            flushScheduled = true
            queue.asyncAfter(deadline: .now() + .milliseconds(Self.flushThrottleMs)) { [weak self] in
                self?.deliverPendingLinesNow()
            }
        }

        private func deliverPendingLinesNow() {
            flushScheduled = false
            guard !pendingLines.isEmpty, let handler = onLines else {
                pendingLines.removeAll(keepingCapacity: true)
                return
            }
            let batch = pendingLines
            pendingLines.removeAll(keepingCapacity: true)
            handler(batch)
        }

        private func appendChunkBytes(count: Int) {
            var pos = 0
            while pos < count {
                if let nlIdx = chunk[pos..<count].firstIndex(of: 0x0A) { // '\n'
                    let segLen = nlIdx - pos
                    if segLen > 0 {
                        appendSliceToLineBuffer(start: pos, length: segLen)
                    }
                    flushLineBuffer()
                    pos = nlIdx + 1
                } else {
                    appendSliceToLineBuffer(start: pos, length: count - pos)
                    break
                }
            }
        }

        private func appendSliceToLineBuffer(start: Int, length: Int) {
            var offset = start
            var remaining = length
            while remaining > 0 {
                let space = maxLineBytes - lineBuffer.count
                if space <= 0 {
                    flushLineBuffer()
                    continue
                }
                let take = min(space, remaining)
                lineBuffer.append(contentsOf: chunk[offset..<(offset + take)])
                offset += take
                remaining -= take
                if lineBuffer.count >= maxLineBytes {
                    flushLineBuffer()
                }
            }
        }

        private static func isBenignSystemNoise(_ line: String) -> Bool {
            line.contains("CoreText note: Client requested name \".SFCompact\"")
                || line.contains("All system UI font access should be through proper APIs")
        }

        private func flushLineBuffer() {
            if lineBuffer.last == 0x0D { // '\r'
                lineBuffer.removeLast()
            }
            let line = String(decoding: lineBuffer, as: UTF8.self)
            lineBuffer.removeAll(keepingCapacity: true)
            if !line.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
               !Self.isBenignSystemNoise(line) {
                pendingLines.append(line)
            }
        }
    }

    private let queue = DispatchQueue(label: "com.pokanymous.accord.stderr-capture", qos: .utility)
    private let stateLock = NSLock()
    private let maxLineBytes = 8192

    private var isStarted = false
    private var savedStderrFd: Int32 = -1
    private var readSource: DispatchSourceRead?

    /// Redirects `STDERR_FILENO` into a non-blocking pipe and forwards complete
    /// UTF-8 lines to `handler` on a serial utility queue. Idempotent after first start.
    @discardableResult
    func startIfNeeded(onLines handler: @escaping @Sendable ([String]) -> Void) -> Bool {
        stateLock.lock()
        defer { stateLock.unlock() }

        if isStarted {
            return true
        }

        var pipeFds: [Int32] = [-1, -1]
        guard Darwin.pipe(&pipeFds) == 0 else {
            return false
        }
        let readFd = pipeFds[0]
        let writeFd = pipeFds[1]

        guard accord_ios_set_fd_nonblock(readFd) == 0 else {
            Darwin.close(readFd)
            Darwin.close(writeFd)
            return false
        }

        Darwin.fflush(Darwin.stderr)
        let savedFd = Darwin.dup(STDERR_FILENO)

        guard Darwin.dup2(writeFd, STDERR_FILENO) != -1 else {
            Darwin.close(readFd)
            Darwin.close(writeFd)
            if savedFd >= 0 {
                Darwin.close(savedFd)
            }
            return false
        }
        // Close duplicate write descriptor; STDERR_FILENO now holds the pipe write end.
        Darwin.close(writeFd)

        // Line-buffer stdio stderr so C/C++ log lines reach the pipe promptly.
        Darwin.setvbuf(Darwin.stderr, nil, _IOLBF, 0)

        let session = CaptureSession(readFd: readFd, maxLineBytes: maxLineBytes, queue: queue, onLines: handler)
        let source = DispatchSource.makeReadSource(fileDescriptor: readFd, queue: queue)
        self.savedStderrFd = savedFd
        self.readSource = source
        self.isStarted = true

        source.setEventHandler { [weak source] in
            session.drainAvailableBytes(source: source)
        }
        source.setCancelHandler {
            session.cancelAndClose()
        }
        source.resume()
        return true
    }

    func stop() {
        stateLock.lock()
        guard isStarted else {
            stateLock.unlock()
            return
        }
        isStarted = false
        let savedFd = savedStderrFd
        savedStderrFd = -1
        let source = readSource
        readSource = nil
        stateLock.unlock()

        Darwin.fflush(Darwin.stderr)
        if savedFd >= 0 {
            _ = Darwin.dup2(savedFd, STDERR_FILENO)
            Darwin.close(savedFd)
        }
        source?.cancel()
    }

    deinit {
        stop()
    }
}
