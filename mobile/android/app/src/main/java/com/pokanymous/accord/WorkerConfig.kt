package com.pokanymous.accord

import android.content.Context
import java.util.Locale

enum class HexagonTranscodeMode(val cliValue: String, val label: String) {
    OFF("off", "Off"),
    LOSSLESS("lossless", "Lossless"),
    APPROX("approx", "Approx");

    companion object {
        fun fromCli(value: String?): HexagonTranscodeMode =
            entries.firstOrNull { it.cliValue.equals(value?.trim(), ignoreCase = true) } ?: LOSSLESS
    }
}

data class WorkerConfig(
    val islandName: String = "android-worker",
    val bindPort: Int = DEFAULT_BIND_PORT,
    val stagePort: Int = DEFAULT_STAGE_PORT,
    val expertPort: Int = DEFAULT_EXPERT_PORT,
    val backend: String = DEFAULT_BACKEND,
    val hexagonTranscode: HexagonTranscodeMode = HexagonTranscodeMode.LOSSLESS,
    val epThreads: Int = DEFAULT_EP_THREADS,
    val epCacheEnabled: Boolean = false,
    val epCacheMaxGiB: Double = DEFAULT_EP_CACHE_MAX_GIB,
    val pairHostAddr: String = "",
    val thermalGuardEnabled: Boolean = true,
    val chargingGuardEnabled: Boolean = true,
    val lowBatteryPercent: Int = DEFAULT_LOW_BATTERY_PERCENT,
    val usbAoaAutoConnect: Boolean = true,
) {
    data class PortValidation(
        val bindPort: Int?,
        val stagePort: Int?,
        val expertPort: Int?,
        val bindError: String?,
        val stageError: String?,
        val expertError: String?,
    ) {
        val firstError: String?
            get() = bindError ?: stageError ?: expertError
        val isValid: Boolean
            get() = firstError == null && bindPort != null && stagePort != null && expertPort != null
    }

    companion object {
        const val DEFAULT_ISLAND_NAME = "android-worker"
        const val ISLAND_ID_MAX_LEN = 64
        const val ISLAND_ID_ALLOWED_PATTERN = "[A-Za-z0-9_-]{1,64}"
        const val DEFAULT_BIND_PORT = 30550
        const val DEFAULT_STAGE_PORT = 30551
        const val DEFAULT_EXPERT_PORT = 30552
        const val BACKEND_AUTO = "auto"
        const val DEFAULT_BACKEND = "cpu"
        val DEFAULT_SUPPORTED_BACKENDS: List<String> = listOf(DEFAULT_BACKEND)
        const val DEFAULT_EP_THREADS = 6
        const val DEFAULT_EP_CACHE_MAX_GIB = 8.0
        const val DEFAULT_LOW_BATTERY_PERCENT = 20
        private const val MIN_POSITIVE_GIB = 0.001

        private const val PREFS_NAME = "accord_config"
        private const val KEY_ISLAND_NAME = "island_name"
        private const val KEY_BIND_PORT = "bind_port"
        private const val KEY_STAGE_PORT = "stage_port"
        private const val KEY_EXPERT_PORT = "expert_port"
        private const val KEY_EP_BACKEND = "ep_backend"
        private const val KEY_HEXAGON_TRANSCODE = "hexagon_transcode"
        private const val KEY_EP_THREADS = "ep_threads"
        private const val KEY_EP_CACHE_ENABLED = "ep_cache_enabled"
        private const val KEY_EP_CACHE_MAX_GIB = "ep_cache_max_gib"
        private const val KEY_PAIR_HOST_ADDR = "pair_host_addr"
        private const val KEY_THERMAL_GUARD = "thermal_guard_enabled"
        private const val KEY_CHARGING_GUARD = "charging_guard_enabled"
        private const val KEY_LOW_BATTERY_PCT = "low_battery_percent"
        private const val KEY_USB_AOA_AUTO_CONNECT = "usb_aoa_auto_connect"

        private val BACKEND_TOKEN_REGEX = Regex("^[a-z0-9][a-z0-9_-]{0,31}$")

        fun normalizeBackend(raw: String?, fallback: String = DEFAULT_BACKEND): String {
            val cleaned = raw?.trim()?.lowercase(Locale.US).orEmpty()
            return if (BACKEND_TOKEN_REGEX.matches(cleaned)) cleaned else fallback
        }

        fun normalizeSupportedBackends(raw: Collection<String>?): List<String> {
            if (raw.isNullOrEmpty()) return DEFAULT_SUPPORTED_BACKENDS
            val seen = LinkedHashSet<String>()
            for (item in raw) {
                val cleaned = item.trim().lowercase(Locale.US)
                if (cleaned != BACKEND_AUTO && BACKEND_TOKEN_REGEX.matches(cleaned)) {
                    seen.add(cleaned)
                }
            }
            return if (seen.isEmpty()) DEFAULT_SUPPORTED_BACKENDS else seen.toList()
        }

        fun buildBackendChoices(supportedBackends: List<String>): List<String> =
            listOf(BACKEND_AUTO) + normalizeSupportedBackends(supportedBackends)

        fun resolveBackendSelection(selected: String?, supportedBackends: List<String>): String {
            val normalizedSupported = normalizeSupportedBackends(supportedBackends)
            val normalizedSelected = normalizeBackend(selected, fallback = DEFAULT_BACKEND)
            if (normalizedSelected == BACKEND_AUTO) return BACKEND_AUTO
            if (normalizedSelected in normalizedSupported) return normalizedSelected
            return BACKEND_AUTO
        }

        fun supportsHexagon(supportedBackends: List<String>): Boolean =
            supportedBackends.any { it.equals("hexagon", ignoreCase = true) }

        fun selftestBackendArg(selected: String?, supportedBackends: List<String>): String {
            val normalizedSupported = normalizeSupportedBackends(supportedBackends)
            val resolved = resolveBackendSelection(selected, normalizedSupported)
            if (resolved != BACKEND_AUTO) return resolved
            return if (DEFAULT_BACKEND in normalizedSupported) DEFAULT_BACKEND else normalizedSupported.first()
        }

        fun backendDisplayLabel(backend: String): String {
            return when (normalizeBackend(backend)) {
                "auto" -> "Auto"
                "cpu" -> "CPU"
                "hexagon" -> "Hexagon"
                "opencl" -> "OpenCL"
                "vulkan" -> "Vulkan"
                "cuda" -> "CUDA"
                "hip" -> "HIP"
                "rocm" -> "ROCm"
                "metal" -> "Metal"
                "sycl" -> "SYCL"
                "npu" -> "NPU"
                else -> normalizeBackend(backend).replaceFirstChar { it.titlecase(Locale.US) }
            }
        }

        /**
         * Parses a non-negative decimal string, normalizing decimal commas (`,`) to dots (`.`).
         */
        fun parseNonNegativeDecimal(raw: String?, fallback: Double = 0.0): Double {
            val normalized = raw?.trim()?.replace(',', '.') ?: return fallback
            if (normalized.isEmpty()) return 0.0
            val parsed = normalized.toDoubleOrNull() ?: return fallback
            if (!parsed.isFinite() || parsed < 0.0) return fallback
            return parsed
        }

        fun formatDecimal(value: Double): String {
            if (!value.isFinite() || value <= 0.0) return "0"
            val safe = value.coerceAtLeast(MIN_POSITIVE_GIB)
            return String.format(Locale.US, "%.3f", safe).trimEnd('0').trimEnd('.')
        }

        fun formatTomlFloat(value: Double): String {
            if (!value.isFinite() || value <= 0.0) return "0.0"
            val safe = value.coerceAtLeast(MIN_POSITIVE_GIB)
            val raw = String.format(Locale.US, "%.3f", safe).trimEnd('0')
            return if (raw.endsWith('.')) "${raw}0" else raw
        }

        fun parsePortOrNull(raw: String?, allowEmpty: Boolean, allowZero: Boolean): Int? {
            val trimmed = raw?.trim().orEmpty()
            if (trimmed.isEmpty()) {
                return if (allowEmpty) 0 else null
            }
            val value = trimmed.toIntOrNull() ?: return null
            val minPort = if (allowZero) 0 else 1
            return if (value in minPort..65535) value else null
        }

        fun validatePortsForSubmit(
            bindRaw: String?,
            stageRaw: String?,
            expertRaw: String?,
            requireFixedStageAndExpert: Boolean = false,
        ): PortValidation {
            val bindPort = parsePortOrNull(bindRaw, allowEmpty = false, allowZero = false)
            val stagePort = parsePortOrNull(
                stageRaw,
                allowEmpty = !requireFixedStageAndExpert,
                allowZero = !requireFixedStageAndExpert,
            )
            val expertPort = parsePortOrNull(
                expertRaw,
                allowEmpty = !requireFixedStageAndExpert,
                allowZero = !requireFixedStageAndExpert,
            )

            val bindError: String? = if (bindPort == null) {
                "Bind port must be an integer between 1 and 65535."
            } else {
                null
            }
            var stageError: String? = if (stagePort == null) {
                if (requireFixedStageAndExpert) {
                    "USB AOA requires a fixed Stage port between 1 and 65535 (0 / auto is not supported)."
                } else {
                    "Stage port must be empty, 0 (auto), or between 1 and 65535."
                }
            } else {
                null
            }
            var expertError: String? = if (expertPort == null) {
                if (requireFixedStageAndExpert) {
                    "USB AOA requires a fixed Expert port between 1 and 65535 (0 / auto is not supported)."
                } else {
                    "Expert port must be empty, 0 (auto), or between 1 and 65535."
                }
            } else {
                null
            }

            if (bindPort != null && stagePort != null && stagePort != 0 && stagePort == bindPort && stageError == null) {
                stageError = "Stage port must differ from Bind port."
            }
            if (bindPort != null && expertPort != null && expertPort != 0 && expertPort == bindPort && expertError == null) {
                expertError = "Expert port must differ from Bind port."
            }
            if (stagePort != null && expertPort != null && stagePort != 0 && expertPort != 0 && stagePort == expertPort && expertError == null) {
                expertError = "Expert port must differ from Stage port."
            }

            return PortValidation(
                bindPort = bindPort,
                stagePort = stagePort,
                expertPort = expertPort,
                bindError = bindError,
                stageError = stageError,
                expertError = expertError,
            )
        }

        fun parseThreads(raw: String?, fallback: Int = DEFAULT_EP_THREADS): Int {
            val value = raw?.trim()?.toIntOrNull() ?: return fallback
            return value.coerceIn(1, 128)
        }

        fun parseLowBatteryPercent(raw: String?, fallback: Int = DEFAULT_LOW_BATTERY_PERCENT): Int {
            val value = raw?.trim()?.toIntOrNull() ?: return fallback
            return value.coerceIn(5, 90)
        }

        private val ISLAND_ID_REGEX = Regex("^[A-Za-z0-9_-]{1,64}$")
        private val WHITESPACE_RUN_REGEX = Regex("\\s+")

        data class IslandIdValidation(
            val normalized: String,
            val error: String?,
        ) {
            val isValid: Boolean get() = error == null
        }

        fun isValidIslandId(raw: String?): Boolean =
            raw != null && ISLAND_ID_REGEX.matches(raw)

        /**
         * Trims outer whitespace and replaces internal whitespace runs with hyphens (`-`).
         */
        fun normalizeIslandSpaces(raw: String?): String {
            val trimmed = raw?.trim().orEmpty()
            if (trimmed.isEmpty()) return ""
            return WHITESPACE_RUN_REGEX.replace(trimmed, "-")
        }

        /**
         * Normalizes spaces to `-` and validates against `[A-Za-z0-9_-]{1,64}` before submission.
         * Empty input resolves cleanly to [fallbackIfEmpty].
         */
        fun validateIslandIdForSubmit(
            raw: String?,
            fallbackIfEmpty: String = DEFAULT_ISLAND_NAME,
        ): IslandIdValidation {
            val normalized = normalizeIslandSpaces(raw)
            if (normalized.isEmpty()) {
                return IslandIdValidation(fallbackIfEmpty, null)
            }
            if (normalized.length > ISLAND_ID_MAX_LEN) {
                return IslandIdValidation(
                    normalized = normalized,
                    error = "Island ID must be at most $ISLAND_ID_MAX_LEN characters ($ISLAND_ID_ALLOWED_PATTERN).",
                )
            }
            if (!ISLAND_ID_REGEX.matches(normalized)) {
                return IslandIdValidation(
                    normalized = normalized,
                    error = "Use only ASCII letters, digits, '_', or '-' ($ISLAND_ID_ALLOWED_PATTERN, no spaces).",
                )
            }
            return IslandIdValidation(normalized, null)
        }

        fun sanitizeIslandName(raw: String?): String {
            val withHyphens = normalizeIslandSpaces(raw)
            val filtered = buildString(withHyphens.length) {
                for (ch in withHyphens) {
                    if (ch in 'A'..'Z' || ch in 'a'..'z' || ch in '0'..'9' || ch == '_' || ch == '-') {
                        append(ch)
                    }
                }
            }.take(ISLAND_ID_MAX_LEN)
            return filtered.ifEmpty { DEFAULT_ISLAND_NAME }
        }

        fun load(context: Context): WorkerConfig {
            val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            return WorkerConfig(
                islandName = sanitizeIslandName(prefs.getString(KEY_ISLAND_NAME, "android-worker")),
                bindPort = prefs.getInt(KEY_BIND_PORT, DEFAULT_BIND_PORT).coerceIn(1, 65535),
                stagePort = prefs.getInt(KEY_STAGE_PORT, DEFAULT_STAGE_PORT).coerceIn(0, 65535),
                expertPort = prefs.getInt(KEY_EXPERT_PORT, DEFAULT_EXPERT_PORT).coerceIn(0, 65535),
                backend = normalizeBackend(prefs.getString(KEY_EP_BACKEND, null)),
                hexagonTranscode = HexagonTranscodeMode.fromCli(
                    prefs.getString(KEY_HEXAGON_TRANSCODE, null)
                ),
                epThreads = prefs.getInt(KEY_EP_THREADS, DEFAULT_EP_THREADS).coerceIn(1, 128),
                epCacheEnabled = prefs.getBoolean(KEY_EP_CACHE_ENABLED, false),
                epCacheMaxGiB = parseNonNegativeDecimal(
                    prefs.getString(KEY_EP_CACHE_MAX_GIB, "8.0"),
                    DEFAULT_EP_CACHE_MAX_GIB,
                ),
                pairHostAddr = prefs.getString(KEY_PAIR_HOST_ADDR, "").orEmpty().trim(),
                thermalGuardEnabled = prefs.getBoolean(KEY_THERMAL_GUARD, true),
                chargingGuardEnabled = prefs.getBoolean(KEY_CHARGING_GUARD, true),
                lowBatteryPercent = prefs.getInt(KEY_LOW_BATTERY_PCT, DEFAULT_LOW_BATTERY_PERCENT)
                    .coerceIn(5, 90),
                usbAoaAutoConnect = prefs.getBoolean(KEY_USB_AOA_AUTO_CONNECT, true),
            )
        }

        fun save(context: Context, config: WorkerConfig) {
            val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            prefs.edit()
                .putString(KEY_ISLAND_NAME, sanitizeIslandName(config.islandName))
                .putInt(KEY_BIND_PORT, config.bindPort.coerceIn(1, 65535))
                .putInt(KEY_STAGE_PORT, config.stagePort.coerceIn(0, 65535))
                .putInt(KEY_EXPERT_PORT, config.expertPort.coerceIn(0, 65535))
                .putString(KEY_EP_BACKEND, normalizeBackend(config.backend))
                .putString(KEY_HEXAGON_TRANSCODE, config.hexagonTranscode.cliValue)
                .putInt(KEY_EP_THREADS, config.epThreads.coerceIn(1, 128))
                .putBoolean(KEY_EP_CACHE_ENABLED, config.epCacheEnabled)
                .putString(KEY_EP_CACHE_MAX_GIB, formatTomlFloat(config.epCacheMaxGiB))
                .putString(KEY_PAIR_HOST_ADDR, config.pairHostAddr.trim())
                .putBoolean(KEY_THERMAL_GUARD, config.thermalGuardEnabled)
                .putBoolean(KEY_CHARGING_GUARD, config.chargingGuardEnabled)
                .putInt(KEY_LOW_BATTERY_PCT, config.lowBatteryPercent.coerceIn(5, 90))
                .putBoolean(KEY_USB_AOA_AUTO_CONNECT, config.usbAoaAutoConnect)
                .apply()
        }
    }
}
