package com.pokanymous.accord

import android.content.Context
import android.system.Os
import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.io.FileOutputStream
import java.io.InputStreamReader
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.Socket
import java.nio.charset.StandardCharsets
import java.util.Locale
import java.util.concurrent.TimeUnit

data class NativeBinaryStatus(
    val accordBinary: File,
    val engineBinary: File,
    val accordPresent: Boolean,
    val enginePresent: Boolean,
    val pluginName: String,
    val pluginSymlink: File,
) {
    val allPresent: Boolean get() = accordPresent && enginePresent
}

data class ShortCommandResult(
    val exitCode: Int,
    val stdout: String,
    val stderr: String,
)

data class LibraryPaths(
    val ldLibraryPath: String,
    val adspLibraryPath: String,
)

class NativeBinaryManager(context: Context) {

    private val appContext = context.applicationContext

    val pluginName: String = BuildConfig.ACCORD_ENGINE_PLUGIN_NAME

    val nativeLibDir: File = File(appContext.applicationInfo.nativeLibraryDir)
    val accordBinary: File = File(nativeLibDir, "libaccord.so")
    val engineBinary: File = File(nativeLibDir, "libaccord_engine.so")

    val accordHomeDir: File = File(appContext.filesDir, "accord")
    val pluginsDir: File = File(accordHomeDir, "plugins")
    val runDir: File = File(accordHomeDir, "run")
    val stageCacheDir: File = File(accordHomeDir, "cache")
    val epCacheDir: File = File(accordHomeDir, "ep-cache")
    val tmpDir: File = appContext.cacheDir

    val localTomlFile: File = File(accordHomeDir, "local.toml")
    val pluginSymlink: File = File(pluginsDir, pluginName)
    val agentStateFile: File = File(runDir, "agent.json")

    fun ensureDirectories() {
        listOf(
            accordHomeDir,
            pluginsDir,
            runDir,
            stageCacheDir,
            epCacheDir,
            tmpDir,
        ).forEach { dir ->
            if (!dir.exists()) {
                dir.mkdirs()
            }
        }
        try {
            Os.chmod(runDir.absolutePath, 0x1C0) // 0700
        } catch (_: Exception) {
            // Best-effort hardening on the agent runtime directory.
        }
    }

    fun inspectBinaries(): NativeBinaryStatus {
        return NativeBinaryStatus(
            accordBinary = accordBinary,
            engineBinary = engineBinary,
            accordPresent = accordBinary.isFile && accordBinary.canExecute(),
            enginePresent = engineBinary.isFile && engineBinary.canExecute(),
            pluginName = pluginName,
            pluginSymlink = pluginSymlink,
        )
    }

    /**
     * Ensures `<filesDir>/accord/plugins/<ACCORD_ENGINE_PLUGIN_NAME>` symlinks to
     * `<nativeLibraryDir>/libaccord_engine.so` and removes any stale plugin links.
     */
    fun syncEnginePluginSymlink(): Result<File> {
        ensureDirectories()
        if (!engineBinary.isFile) {
            return Result.failure(
                IllegalStateException("Missing native engine binary: ${engineBinary.absolutePath}")
            )
        }

        val targetPath = engineBinary.absolutePath
        var symlinkAlreadyValid = false

        pluginsDir.listFiles()?.forEach { entry ->
            if (entry.name == pluginName && SystemDiagnostics.isSymlink(entry)) {
                val existingTarget = try {
                    Os.readlink(entry.absolutePath)
                } catch (_: Exception) {
                    null
                }
                if (existingTarget == targetPath) {
                    symlinkAlreadyValid = true
                    return@forEach
                }
            }
            entry.delete()
        }

        if (!symlinkAlreadyValid) {
            if (SystemDiagnostics.isSymlink(pluginSymlink) || pluginSymlink.exists()) {
                pluginSymlink.delete()
            }
            try {
                Os.symlink(targetPath, pluginSymlink.absolutePath)
            } catch (e: Exception) {
                return Result.failure(
                    IllegalStateException("Failed to create engine plugin symlink: ${e.message}", e)
                )
            }
        }

        return Result.success(pluginSymlink)
    }

    /**
     * Atomically writes `<filesDir>/accord/local.toml` so unified `accord link` / `accord up`
     * automatic EP launches honor the user's backend, thread count, and optional SSD cache settings.
     */
    fun syncLocalToml(config: WorkerConfig): File {
        ensureDirectories()
        val sb = StringBuilder()
        sb.append("# Managed by Accord Android app (<ACCORD_HOME>/local.toml)\n")
        sb.append("[local]\n")
        sb.append("backend = \"").append(escapeTomlString(WorkerConfig.normalizeBackend(config.backend))).append("\"\n")
        sb.append("expert_threads = ").append(config.epThreads.coerceIn(1, 128)).append("\n")
        if (config.epCacheEnabled) {
            sb.append("expert_cache_dir = \"")
                .append(escapeTomlString(epCacheDir.absolutePath))
                .append("\"\n")
            if (config.epCacheMaxGiB > 0.0) {
                sb.append("expert_cache_max_gib = ")
                    .append(WorkerConfig.formatTomlFloat(config.epCacheMaxGiB))
                    .append("\n")
            }
        }

        val tmpFile = File(accordHomeDir, "local.toml.tmp")
        val bytes = sb.toString().toByteArray(StandardCharsets.UTF_8)
        FileOutputStream(tmpFile, false).use { fos ->
            fos.write(bytes)
            fos.flush()
            fos.fd.sync()
        }
        Os.rename(tmpFile.absolutePath, localTomlFile.absolutePath)
        return localTomlFile
    }

    fun buildBaseEnvironment(
        config: WorkerConfig? = null,
        hexagonSupported: Boolean = false,
    ): Map<String, String> {
        // Keep nativeLibDir first for bundled shared libraries, and keep /system/lib64
        // strictly ahead of /vendor/lib64 so /system/lib64/liblog.so resolves first while
        // /vendor/lib64 remains discoverable for optional vendor OpenCL and FastRPC drivers.
        // Export ADSP_LIBRARY_PATH (semicolon-delimited) so Qualcomm FastRPC (cdsprpcd) can load
        // Hexagon DSP skeletons (libggml-htp-v*.so) from nativeLibDir.
        val libPaths = buildLibraryPaths(
            nativeLibPath = nativeLibDir.absolutePath,
            existingLd = System.getenv("LD_LIBRARY_PATH").orEmpty(),
            existingAdsp = System.getenv("ADSP_LIBRARY_PATH").orEmpty(),
        )
        val env = linkedMapOf(
            "ACCORD_HOME" to accordHomeDir.absolutePath,
            "TMPDIR" to tmpDir.absolutePath,
            "HOME" to accordHomeDir.absolutePath,
            "LD_LIBRARY_PATH" to libPaths.ldLibraryPath,
            "ADSP_LIBRARY_PATH" to libPaths.adspLibraryPath,
        )
        if (config != null) {
            env.putAll(buildWorkerEnvOverrides(config, hexagonSupported = hexagonSupported))
        }
        return env
    }

    fun createProcessBuilder(
        command: List<String>,
        mergeStderr: Boolean = true,
        config: WorkerConfig? = null,
        hexagonSupported: Boolean = false,
    ): ProcessBuilder {
        ensureDirectories()
        return ProcessBuilder(command).apply {
            directory(accordHomeDir)
            redirectErrorStream(mergeStderr)
            environment().putAll(buildBaseEnvironment(config, hexagonSupported = hexagonSupported))
        }
    }

    /**
     * Queries `<nativeLibraryDir>/libaccord_engine.so --accord-capabilities` with a bounded timeout
     * and returns normalized lowercase backend names reported by the engine (falling back to `["cpu"]`).
     */
    fun querySupportedBackends(timeoutSeconds: Long = CAPABILITIES_TIMEOUT_SECONDS): List<String> {
        if (!engineBinary.isFile) {
            return WorkerConfig.DEFAULT_SUPPORTED_BACKENDS
        }
        return try {
            val res = runShortCommand(
                command = listOf(engineBinary.absolutePath, "--accord-capabilities"),
                timeoutSeconds = timeoutSeconds,
            )
            if (res.exitCode != 0) {
                WorkerConfig.DEFAULT_SUPPORTED_BACKENDS
            } else {
                parseCapabilitiesBackends(res.stdout)
            }
        } catch (_: Exception) {
            WorkerConfig.DEFAULT_SUPPORTED_BACKENDS
        }
    }

    /**
     * Sends `STOP <control_token_hex>\n` to the loopback control socket in `run/agent.json`.
     */
    fun sendGracefulAgentStop(timeoutMs: Int = 1500): Boolean {
        if (!agentStateFile.isFile) return false
        return try {
            val json = JSONObject(agentStateFile.readText(StandardCharsets.UTF_8))
            val controlAddr = json.optString("control_addr", "").trim()
            val tokenHex = json.optString("control_token_hex", "").trim()
            if (controlAddr.isEmpty() || tokenHex.isEmpty()) return false

            val (host, port) = parseHostPort(controlAddr) ?: return false
            val inetAddr = InetAddress.getByName(host)
            if (!inetAddr.isLoopbackAddress) return false

            Socket().use { socket ->
                socket.connect(InetSocketAddress(inetAddr, port), timeoutMs)
                socket.soTimeout = timeoutMs
                val out = socket.getOutputStream()
                val cmdBytes = "STOP $tokenHex\n".toByteArray(StandardCharsets.UTF_8)
                try {
                    out.write(cmdBytes)
                    out.flush()
                } finally {
                    cmdBytes.fill(0)
                }
                val reply = BufferedReader(
                    InputStreamReader(socket.getInputStream(), StandardCharsets.UTF_8)
                ).readLine()?.trim().orEmpty()
                reply == "OK" || reply.startsWith("OK ")
            }
        } catch (_: Exception) {
            false
        }
    }

    fun terminateProcessGracefully(
        process: Process,
        tryAgentControlStop: Boolean,
        waitMillis: Long = 3000L,
    ) {
        if (tryAgentControlStop) {
            sendGracefulAgentStop()
        }
        try {
            if (process.waitFor(waitMillis, TimeUnit.MILLISECONDS)) {
                return
            }
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }

        try {
            process.destroy()
            if (process.waitFor(500L, TimeUnit.MILLISECONDS)) {
                return
            }
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        } catch (_: Exception) {
            // Fallback to forcible termination.
        }

        try {
            process.destroyForcibly()
            process.waitFor(500L, TimeUnit.MILLISECONDS)
        } catch (_: Exception) {
            // Best-effort cleanup.
        }
    }

    fun buildStandbyAgentCommand(config: WorkerConfig): List<String> {
        val args = mutableListOf(
            accordBinary.absolutePath,
            "link",
            "-b", "0.0.0.0:${config.bindPort}",
        )
        if (config.stagePort > 0) {
            args.add("--stage-port")
            args.add(config.stagePort.toString())
        }
        if (config.expertPort > 0) {
            args.add("--expert-port")
            args.add(config.expertPort.toString())
        }
        args.add("--non-interactive")
        return args
    }

    fun buildPairAndStandbyCommand(
        config: WorkerConfig,
        hostAddr: String,
        joinCode: String,
    ): List<String> {
        val args = mutableListOf(
            accordBinary.absolutePath,
            "link",
            "into",
            hostAddr.trim(),
            joinCode.trim(),
            "--island",
            WorkerConfig.sanitizeIslandName(config.islandName),
            "-b", "0.0.0.0:${config.bindPort}",
        )
        if (config.stagePort > 0) {
            args.add("--stage-port")
            args.add(config.stagePort.toString())
        }
        if (config.expertPort > 0) {
            args.add("--expert-port")
            args.add(config.expertPort.toString())
        }
        return args
    }

    fun buildLinkLsCommand(): List<String> =
        listOf(accordBinary.absolutePath, "link", "ls", "--json")

    fun buildLinkOutAllCommand(): List<String> =
        listOf(accordBinary.absolutePath, "link", "out", "--all", "--json")

    fun buildCacheLsCommand(): List<String> =
        listOf(accordBinary.absolutePath, "cache", "ls", "--json")

    fun buildCachePruneAllCommand(): List<String> =
        listOf(accordBinary.absolutePath, "cache", "prune", "--all", "--json")

    fun buildEngineSelftestCommand(
        config: WorkerConfig,
        supportedBackends: List<String> = WorkerConfig.DEFAULT_SUPPORTED_BACKENDS,
    ): List<String> {
        return listOf(
            engineBinary.absolutePath,
            "--accord-expert-worker",
            "--backend", WorkerConfig.selftestBackendArg(config.backend, supportedBackends),
            "--threads", config.epThreads.toString(),
            "--selftest",
        )
    }

    fun runShortCommand(command: List<String>, timeoutSeconds: Long = 15L): ShortCommandResult {
        ensureDirectories()
        val pb = createProcessBuilder(command, mergeStderr = false)
        val process = pb.start()

        val stdoutBuf = StringBuilder()
        val stderrBuf = StringBuilder()
        val outThread = Thread {
            BufferedReader(InputStreamReader(process.inputStream, StandardCharsets.UTF_8)).use { r ->
                r.lineSequence().forEach { line ->
                    if (stdoutBuf.isNotEmpty()) stdoutBuf.append('\n')
                    stdoutBuf.append(line)
                }
            }
        }
        val errThread = Thread {
            BufferedReader(InputStreamReader(process.errorStream, StandardCharsets.UTF_8)).use { r ->
                r.lineSequence().forEach { line ->
                    if (stderrBuf.isNotEmpty()) stderrBuf.append('\n')
                    stderrBuf.append(line)
                }
            }
        }
        outThread.start()
        errThread.start()

        val finished = process.waitFor(timeoutSeconds, TimeUnit.SECONDS)
        if (!finished) {
            process.destroyForcibly()
        }
        outThread.join(1000L)
        errThread.join(1000L)
        val exitCode = if (finished) process.exitValue() else -1
        return ShortCommandResult(exitCode, stdoutBuf.toString(), stderrBuf.toString())
    }

    private fun parseHostPort(addr: String): Pair<String, Int>? {
        val trimmed = addr.trim()
        if (trimmed.startsWith("[")) {
            val closeBracket = trimmed.indexOf(']')
            if (closeBracket < 0 || closeBracket + 2 > trimmed.length || trimmed[closeBracket + 1] != ':') {
                return null
            }
            val host = trimmed.substring(1, closeBracket)
            val port = trimmed.substring(closeBracket + 2).toIntOrNull() ?: return null
            return if (port in 1..65535) host to port else null
        }
        val colon = trimmed.lastIndexOf(':')
        if (colon <= 0 || colon == trimmed.lastIndex) return null
        val host = trimmed.substring(0, colon)
        val port = trimmed.substring(colon + 1).toIntOrNull() ?: return null
        return if (port in 1..65535) host to port else null
    }

    companion object {
        const val ENV_HEXAGON_TRANSCODE = "ACCORD_HEXAGON_TRANSCODE"
        const val CAPABILITIES_TIMEOUT_SECONDS = 5L

        fun buildWorkerEnvOverrides(
            config: WorkerConfig,
            hexagonSupported: Boolean = false,
        ): Map<String, String> =
            if (hexagonSupported) {
                linkedMapOf(ENV_HEXAGON_TRANSCODE to config.hexagonTranscode.cliValue)
            } else {
                emptyMap()
            }

        /**
         * Parses top-level `"backends": [...]` from `--accord-capabilities` JSON without depending
         * on `org.json` (which is stubbed in JVM unit tests). Falls back to `["cpu"]` on any error.
         */
        fun parseCapabilitiesBackends(rawJson: String?): List<String> {
            if (rawJson.isNullOrBlank()) return WorkerConfig.DEFAULT_SUPPORTED_BACKENDS
            val parser = MinimalJsonReader(rawJson)
            return parser.readTopLevelBackends() ?: WorkerConfig.DEFAULT_SUPPORTED_BACKENDS
        }

        private class MinimalJsonReader(private val input: String) {
            private var pos = 0

            fun readTopLevelBackends(): List<String>? {
                skipWhitespace()
                if (!consume('{')) return null
                skipWhitespace()
                if (peek() == '}') return null
                var found: List<String>? = null
                while (true) {
                    skipWhitespace()
                    val key = readString() ?: return null
                    skipWhitespace()
                    if (!consume(':')) return null
                    skipWhitespace()
                    if (key == "backends") {
                        val arr = readStringArray() ?: return null
                        found = WorkerConfig.normalizeSupportedBackends(arr)
                    } else if (!skipValue()) {
                        return null
                    }
                    skipWhitespace()
                    if (consume(',')) continue
                    if (consume('}')) break
                    return null
                }
                skipWhitespace()
                return if (pos == input.length) found else null
            }

            private fun readStringArray(): List<String>? {
                if (!consume('[')) return null
                skipWhitespace()
                val out = ArrayList<String>()
                if (consume(']')) return out
                while (true) {
                    skipWhitespace()
                    val value = readString() ?: return null
                    out.add(value)
                    skipWhitespace()
                    if (consume(',')) continue
                    if (consume(']')) return out
                    return null
                }
            }

            private fun readString(): String? {
                if (!consume('"')) return null
                val sb = StringBuilder()
                while (pos < input.length) {
                    val ch = input[pos++]
                    when {
                        ch == '"' -> return sb.toString()
                        ch == '\\' -> {
                            if (pos >= input.length) return null
                            when (val esc = input[pos++]) {
                                '"', '\\', '/' -> sb.append(esc)
                                'b' -> sb.append('\b')
                                'f' -> sb.append('\u000C')
                                'n' -> sb.append('\n')
                                'r' -> sb.append('\r')
                                't' -> sb.append('\t')
                                'u' -> {
                                    if (pos + 4 > input.length) return null
                                    val hex = input.substring(pos, pos + 4)
                                    val code = hex.toIntOrNull(16) ?: return null
                                    sb.append(code.toChar())
                                    pos += 4
                                }
                                else -> return null
                            }
                        }
                        ch.code < 0x20 -> return null
                        else -> sb.append(ch)
                    }
                }
                return null
            }

            private fun skipValue(): Boolean {
                skipWhitespace()
                return when (peek()) {
                    '"' -> readString() != null
                    '{' -> skipObject()
                    '[' -> skipArray()
                    't' -> consumeLiteral("true")
                    'f' -> consumeLiteral("false")
                    'n' -> consumeLiteral("null")
                    '-', in '0'..'9' -> skipNumber()
                    else -> false
                }
            }

            private fun skipObject(): Boolean {
                if (!consume('{')) return false
                skipWhitespace()
                if (consume('}')) return true
                while (true) {
                    skipWhitespace()
                    if (readString() == null) return false
                    skipWhitespace()
                    if (!consume(':')) return false
                    if (!skipValue()) return false
                    skipWhitespace()
                    if (consume(',')) continue
                    return consume('}')
                }
            }

            private fun skipArray(): Boolean {
                if (!consume('[')) return false
                skipWhitespace()
                if (consume(']')) return true
                while (true) {
                    if (!skipValue()) return false
                    skipWhitespace()
                    if (consume(',')) continue
                    return consume(']')
                }
            }

            private fun skipNumber(): Boolean {
                consume('-')
                if (pos >= input.length) return false
                if (consume('0')) {
                    // Valid leading zero.
                } else if (input[pos] in '1'..'9') {
                    while (pos < input.length && input[pos] in '0'..'9') pos++
                } else {
                    return false
                }
                if (consume('.')) {
                    val start = pos
                    while (pos < input.length && input[pos] in '0'..'9') pos++
                    if (pos == start) return false
                }
                if (pos < input.length && (input[pos] == 'e' || input[pos] == 'E')) {
                    pos++
                    if (pos < input.length && (input[pos] == '+' || input[pos] == '-')) pos++
                    val start = pos
                    while (pos < input.length && input[pos] in '0'..'9') pos++
                    if (pos == start) return false
                }
                return true
            }

            private fun consumeLiteral(literal: String): Boolean {
                if (!input.startsWith(literal, pos)) return false
                pos += literal.length
                return true
            }

            private fun skipWhitespace() {
                while (pos < input.length) {
                    when (input[pos]) {
                        ' ', '\t', '\r', '\n' -> pos++
                        else -> return
                    }
                }
            }

            private fun peek(): Char? = if (pos < input.length) input[pos] else null

            private fun consume(expected: Char): Boolean {
                if (pos < input.length && input[pos] == expected) {
                    pos++
                    return true
                }
                return false
            }
        }

        fun buildLibraryPaths(
            nativeLibPath: String,
            existingLd: String = "",
            existingAdsp: String = "",
        ): LibraryPaths {
            val trimmedNative = nativeLibPath.trim()
            val trimmedLd = existingLd.trim()
            val baseLd = if (trimmedNative.isNotEmpty()) {
                "$trimmedNative:/system/lib64:/vendor/lib64"
            } else {
                "/system/lib64:/vendor/lib64"
            }
            val ldLibraryPath = if (trimmedLd.isNotEmpty()) "$baseLd:$trimmedLd" else baseLd

            val trimmedAdsp = existingAdsp.trim()
            val baseAdsp = if (trimmedNative.isNotEmpty()) {
                "$trimmedNative;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp"
            } else {
                "/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp"
            }
            val adspLibraryPath = if (trimmedAdsp.isNotEmpty()) "$baseAdsp;$trimmedAdsp" else baseAdsp

            return LibraryPaths(
                ldLibraryPath = ldLibraryPath,
                adspLibraryPath = adspLibraryPath,
            )
        }

        fun escapeTomlString(raw: String): String {
            val out = StringBuilder(raw.length + 8)
            for (ch in raw) {
                when {
                    ch == '\\' -> out.append("\\\\")
                    ch == '"' -> out.append("\\\"")
                    ch == '\n' -> out.append("\\n")
                    ch == '\r' -> out.append("\\r")
                    ch == '\t' -> out.append("\\t")
                    ch.code < 0x20 || ch.code == 0x7F -> {
                        out.append(String.format(Locale.US, "\\u%04X", ch.code))
                    }
                    else -> out.append(ch)
                }
            }
            return out.toString()
        }
    }
}
