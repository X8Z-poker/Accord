package com.pokanymous.accord

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.system.Os
import android.system.OsConstants
import java.io.File
import java.util.Locale

enum class ThermalLevel(val label: String, val isSevereOrWorse: Boolean, val isElevated: Boolean) {
    NONE("Nominal", false, false),
    LIGHT("Light", false, false),
    MODERATE("Moderate", false, true),
    SEVERE("Severe", true, true),
    CRITICAL("Critical", true, true),
    EMERGENCY("Emergency", true, true),
    SHUTDOWN("Shutdown", true, true),
    UNAVAILABLE("Unavailable (API < 29)", false, false),
}

data class SystemDiagnosticsSnapshot(
    val memTotalBytes: Long,
    val memAvailableBytes: Long,
    val safeRamBudgetBytes: Long,
    val thermalLevel: ThermalLevel,
    val batteryPercent: Int,
    val batteryTempC: Double?,
    val isCharging: Boolean,
) {
    val memTotalGiB: Double get() = memTotalBytes / BYTES_PER_GIB
    val memAvailableGiB: Double get() = memAvailableBytes / BYTES_PER_GIB
    val safeRamBudgetGiB: Double get() = safeRamBudgetBytes / BYTES_PER_GIB

    companion object {
        const val BYTES_PER_GIB = 1024.0 * 1024.0 * 1024.0
    }
}

object SystemDiagnostics {

    private val WHITESPACE_REGEX = Regex("\\s+")

    fun collect(context: Context): SystemDiagnosticsSnapshot {
        val (memTotal, memAvailable) = readProcMemInfo()
        val safeBudget = computeSafeRamBudget(memTotal, memAvailable)
        val thermal = readThermalLevel(context)
        val (batteryPct, tempC, charging) = readBatteryInfo(context)

        return SystemDiagnosticsSnapshot(
            memTotalBytes = memTotal,
            memAvailableBytes = memAvailable,
            safeRamBudgetBytes = safeBudget,
            thermalLevel = thermal,
            batteryPercent = batteryPct,
            batteryTempC = tempC,
            isCharging = charging,
        )
    }

    fun readProcMemInfo(): Pair<Long, Long> {
        var totalKb = 0L
        var availKb = 0L
        var freeKb = 0L
        try {
            File("/proc/meminfo").forEachLine { line ->
                when {
                    line.startsWith("MemTotal:") -> totalKb = parseMemInfoKb(line)
                    line.startsWith("MemAvailable:") -> availKb = parseMemInfoKb(line)
                    line.startsWith("MemFree:") -> freeKb = parseMemInfoKb(line)
                }
            }
        } catch (_: Exception) {
            return 0L to 0L
        }
        val effectiveAvailKb = if (availKb > 0L) availKb else freeKb
        return (totalKb * 1024L) to (effectiveAvailKb * 1024L)
    }

    private fun parseMemInfoKb(line: String): Long {
        val parts = line.trim().split(WHITESPACE_REGEX)
        return parts.getOrNull(1)?.toLongOrNull() ?: 0L
    }

    /**
     * Conservative node RAM budget to reduce Android Low Memory Killer (LMK) pressure:
     * 70% of currently available RAM, capped at 60% of total RAM.
     */
    fun computeSafeRamBudget(memTotalBytes: Long, memAvailableBytes: Long): Long {
        if (memTotalBytes <= 0L || memAvailableBytes <= 0L) return 0L
        val byAvailable = (memAvailableBytes * 0.70).toLong()
        val byTotalCap = (memTotalBytes * 0.60).toLong()
        return minOf(byAvailable, byTotalCap).coerceAtLeast(0L)
    }

    fun readThermalLevel(context: Context): ThermalLevel {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
            return ThermalLevel.UNAVAILABLE
        }
        val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
            ?: return ThermalLevel.UNAVAILABLE
        return when (pm.currentThermalStatus) {
            PowerManager.THERMAL_STATUS_NONE -> ThermalLevel.NONE
            PowerManager.THERMAL_STATUS_LIGHT -> ThermalLevel.LIGHT
            PowerManager.THERMAL_STATUS_MODERATE -> ThermalLevel.MODERATE
            PowerManager.THERMAL_STATUS_SEVERE -> ThermalLevel.SEVERE
            PowerManager.THERMAL_STATUS_CRITICAL -> ThermalLevel.CRITICAL
            PowerManager.THERMAL_STATUS_EMERGENCY -> ThermalLevel.EMERGENCY
            PowerManager.THERMAL_STATUS_SHUTDOWN -> ThermalLevel.SHUTDOWN
            else -> ThermalLevel.NONE
        }
    }

    private data class BatteryReading(val percent: Int, val tempC: Double?, val isCharging: Boolean)

    private fun readBatteryInfo(context: Context): BatteryReading {
        val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            ?: return BatteryReading(-1, null, false)
        val level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
        val scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, -1)
        val pct = if (level >= 0 && scale > 0) ((level * 100) / scale).coerceIn(0, 100) else -1
        val tempTenths = intent.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
        val tempC = if (tempTenths != Int.MIN_VALUE && tempTenths > -500) tempTenths / 10.0 else null
        val status = intent.getIntExtra(BatteryManager.EXTRA_STATUS, -1)
        val plugged = intent.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0)
        val charging = plugged != 0 ||
            status == BatteryManager.BATTERY_STATUS_CHARGING ||
            status == BatteryManager.BATTERY_STATUS_FULL
        return BatteryReading(pct, tempC, charging)
    }

    /**
     * Computes directory size recursively without following symlinks.
     */
    fun directorySizeBytes(dir: File): Long {
        if (!dir.exists() || isSymlink(dir)) return 0L
        val children = dir.listFiles() ?: return 0L
        var total = 0L
        for (child in children) {
            if (isSymlink(child)) continue
            total += if (child.isDirectory) {
                directorySizeBytes(child)
            } else {
                child.length().coerceAtLeast(0L)
            }
        }
        return total
    }

    /**
     * Deletes all regular files and subdirectories inside [dir] without following symlinks.
     */
    fun clearDirectoryContents(dir: File): Long {
        if (!dir.exists() || isSymlink(dir)) return 0L
        val before = directorySizeBytes(dir)
        val children = dir.listFiles() ?: return 0L
        for (child in children) {
            deleteTreeNoFollow(child)
        }
        dir.mkdirs()
        return before
    }

    private fun deleteTreeNoFollow(file: File) {
        if (isSymlink(file)) {
            file.delete()
            return
        }
        if (file.isDirectory) {
            file.listFiles()?.forEach { deleteTreeNoFollow(it) }
        }
        file.delete()
    }

    fun isSymlink(file: File): Boolean {
        return try {
            val st = Os.lstat(file.absolutePath)
            OsConstants.S_ISLNK(st.st_mode)
        } catch (_: Exception) {
            false
        }
    }

    fun formatBytes(bytes: Long): String {
        val b = bytes.coerceAtLeast(0L).toDouble()
        return when {
            b >= 1024.0 * 1024.0 * 1024.0 -> String.format(Locale.US, "%.2f GiB", b / (1024.0 * 1024.0 * 1024.0))
            b >= 1024.0 * 1024.0 -> String.format(Locale.US, "%.1f MiB", b / (1024.0 * 1024.0))
            b >= 1024.0 -> String.format(Locale.US, "%.1f KiB", b / 1024.0)
            else -> "${bytes.coerceAtLeast(0L)} B"
        }
    }
}
