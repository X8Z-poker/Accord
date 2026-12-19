package com.pokanymous.accord

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ConfigAndTomlTest {

    @Test
    fun positiveDecimalsNeverRoundDownToZero() {
        val tinyPositives = doubleArrayOf(1e-9, 0.0001, 0.0004, 0.001, 0.0049, 0.005, 0.01)
        for (v in tinyPositives) {
            val dec = WorkerConfig.formatDecimal(v)
            val toml = WorkerConfig.formatTomlFloat(v)
            assertNotEquals("formatDecimal($v) must not be 0", "0", dec)
            assertNotEquals("formatTomlFloat($v) must not be 0.0", "0.0", toml)
        }
        assertEquals("0.001", WorkerConfig.formatDecimal(0.001))
        assertEquals("0.001", WorkerConfig.formatTomlFloat(0.001))
        assertEquals("0.001", WorkerConfig.formatDecimal(0.0001))
        assertEquals("0.001", WorkerConfig.formatTomlFloat(0.0001))
        assertEquals("8", WorkerConfig.formatDecimal(8.0))
        assertEquals("8.0", WorkerConfig.formatTomlFloat(8.0))
        assertEquals("4.5", WorkerConfig.formatDecimal(4.5))
        assertEquals("4.5", WorkerConfig.formatTomlFloat(4.5))
        assertEquals("0", WorkerConfig.formatDecimal(0.0))
        assertEquals("0.0", WorkerConfig.formatTomlFloat(0.0))
        assertEquals("0", WorkerConfig.formatDecimal(-2.0))
        assertEquals("0.0", WorkerConfig.formatTomlFloat(Double.NaN))
    }

    @Test
    fun parseNonNegativeDecimalNormalizesCommas() {
        assertEquals(8.5, WorkerConfig.parseNonNegativeDecimal("8,5"), 1e-9)
        assertEquals(0.001, WorkerConfig.parseNonNegativeDecimal("0,001"), 1e-9)
        assertEquals(0.0, WorkerConfig.parseNonNegativeDecimal(""), 1e-9)
    }

    @Test
    fun escapeTomlStringEscapesControlCharsAndDel() {
        val input = "a\\b\"c\nd\re\tf\u0000g\u001Bh\u007Fi"
        assertEquals(
            "a\\\\b\\\"c\\nd\\re\\tf\\u0000g\\u001Bh\\u007Fi",
            NativeBinaryManager.escapeTomlString(input),
        )
    }

    @Test
    fun backendNormalizationChoicesSelectionAndLabels() {
        assertEquals("cpu", WorkerConfig.DEFAULT_BACKEND)
        assertEquals("cpu", WorkerConfig().backend)
        assertEquals("hexagon", WorkerConfig.normalizeBackend("  HEXAGON "))
        assertEquals("vulkan", WorkerConfig.normalizeBackend("Vulkan"))
        assertEquals("cpu", WorkerConfig.normalizeBackend(null))
        assertEquals("cpu", WorkerConfig.normalizeBackend("   "))
        assertEquals("cpu", WorkerConfig.normalizeBackend("bad backend!"))

        assertEquals(
            listOf("auto", "hexagon", "cpu"),
            WorkerConfig.buildBackendChoices(listOf("Hexagon", "cpu", "hexagon", "auto", "bad!")),
        )
        assertEquals(
            listOf("auto", "cpu"),
            WorkerConfig.buildBackendChoices(emptyList()),
        )

        assertEquals("auto", WorkerConfig.resolveBackendSelection("auto", listOf("cpu")))
        assertEquals("hexagon", WorkerConfig.resolveBackendSelection("hexagon", listOf("hexagon", "cpu")))
        assertEquals("auto", WorkerConfig.resolveBackendSelection("hexagon", listOf("cpu")))
        assertEquals("cpu", WorkerConfig.resolveBackendSelection("cpu", listOf("vulkan", "cpu")))
        assertEquals("auto", WorkerConfig.resolveBackendSelection("opencl", listOf("vulkan", "cpu")))

        assertTrue(WorkerConfig.supportsHexagon(listOf("hexagon", "cpu")))
        assertTrue(WorkerConfig.supportsHexagon(listOf("CPU", "Hexagon")))
        assertFalse(WorkerConfig.supportsHexagon(listOf("opencl", "cpu")))
        assertFalse(WorkerConfig.supportsHexagon(listOf("cpu")))

        assertEquals("cpu", WorkerConfig.selftestBackendArg("auto", listOf("hexagon", "cpu")))
        assertEquals("vulkan", WorkerConfig.selftestBackendArg("auto", listOf("vulkan")))
        assertEquals("hexagon", WorkerConfig.selftestBackendArg("hexagon", listOf("hexagon", "cpu")))
        assertEquals("cpu", WorkerConfig.selftestBackendArg("hexagon", listOf("cpu")))

        assertEquals("Auto", WorkerConfig.backendDisplayLabel("auto"))
        assertEquals("CPU", WorkerConfig.backendDisplayLabel("cpu"))
        assertEquals("Hexagon", WorkerConfig.backendDisplayLabel("hexagon"))
        assertEquals("OpenCL", WorkerConfig.backendDisplayLabel("opencl"))
        assertEquals("Vulkan", WorkerConfig.backendDisplayLabel("vulkan"))
        assertEquals("Metal", WorkerConfig.backendDisplayLabel("metal"))
        assertEquals("Custom_1", WorkerConfig.backendDisplayLabel("custom_1"))
    }

    @Test
    fun parseCapabilitiesBackendsHandlesValidNestedAndMalformedJson() {
        val fullJson = """
            {
              "plugin": "accord-engine-example",
              "protocol": "acrd-0.6",
              "backends": ["Hexagon", "cpu", "hexagon", "auto"],
              "multi_device_backends": ["cuda"],
              "nested": { "backends": ["ignored"] },
              "roles": ["head", "stage", "tail", "expert"],
              "virtual_slice": true,
              "max_verify_rows": 16,
              "score": -1.5e+2,
              "note": "ok \"quoted\" \\ \u0041"
            }
        """.trimIndent()
        assertEquals(
            listOf("hexagon", "cpu"),
            NativeBinaryManager.parseCapabilitiesBackends(fullJson),
        )

        val openclVulkan = """{"backends":["opencl","vulkan","cpu"]}"""
        assertEquals(
            listOf("opencl", "vulkan", "cpu"),
            NativeBinaryManager.parseCapabilitiesBackends(openclVulkan),
        )

        // Empty, missing, or malformed outputs fall back cleanly to ["cpu"].
        assertEquals(listOf("cpu"), NativeBinaryManager.parseCapabilitiesBackends(null))
        assertEquals(listOf("cpu"), NativeBinaryManager.parseCapabilitiesBackends(""))
        assertEquals(listOf("cpu"), NativeBinaryManager.parseCapabilitiesBackends("{}"))
        assertEquals(listOf("cpu"), NativeBinaryManager.parseCapabilitiesBackends("""{"backends":[]}"""))
        assertEquals(listOf("cpu"), NativeBinaryManager.parseCapabilitiesBackends("""{"backends":["auto"]}"""))
        assertEquals(listOf("cpu"), NativeBinaryManager.parseCapabilitiesBackends("""{"plugin":"x"}"""))
        assertEquals(listOf("cpu"), NativeBinaryManager.parseCapabilitiesBackends("""{"backends":[123]}"""))
        assertEquals(listOf("cpu"), NativeBinaryManager.parseCapabilitiesBackends("""{"backends":["cpu"]"""))
        assertEquals(listOf("cpu"), NativeBinaryManager.parseCapabilitiesBackends("not json at all"))
        assertEquals(listOf("cpu"), NativeBinaryManager.parseCapabilitiesBackends("""{"nested":{"backends":["vulkan"]}}"""))
    }

    @Test
    fun hexagonTranscodeParsesCaseInsensitiveTrimAndDefaultsToLossless() {
        assertEquals(HexagonTranscodeMode.OFF, HexagonTranscodeMode.fromCli("off"))
        assertEquals(HexagonTranscodeMode.OFF, HexagonTranscodeMode.fromCli("  OFF \t"))
        assertEquals(HexagonTranscodeMode.LOSSLESS, HexagonTranscodeMode.fromCli("lossless"))
        assertEquals(HexagonTranscodeMode.LOSSLESS, HexagonTranscodeMode.fromCli(" LossLess "))
        assertEquals(HexagonTranscodeMode.APPROX, HexagonTranscodeMode.fromCli("approx"))
        assertEquals(HexagonTranscodeMode.APPROX, HexagonTranscodeMode.fromCli("  APPROX\n"))

        assertEquals(HexagonTranscodeMode.LOSSLESS, HexagonTranscodeMode.fromCli(null))
        assertEquals(HexagonTranscodeMode.LOSSLESS, HexagonTranscodeMode.fromCli(""))
        assertEquals(HexagonTranscodeMode.LOSSLESS, HexagonTranscodeMode.fromCli("   "))
        assertEquals(HexagonTranscodeMode.LOSSLESS, HexagonTranscodeMode.fromCli("unknown"))

        assertEquals("off", HexagonTranscodeMode.OFF.cliValue)
        assertEquals("Off", HexagonTranscodeMode.OFF.label)
        assertEquals("lossless", HexagonTranscodeMode.LOSSLESS.cliValue)
        assertEquals("Lossless", HexagonTranscodeMode.LOSSLESS.label)
        assertEquals("approx", HexagonTranscodeMode.APPROX.cliValue)
        assertEquals("Approx", HexagonTranscodeMode.APPROX.label)

        assertEquals(HexagonTranscodeMode.LOSSLESS, WorkerConfig().hexagonTranscode)
    }

    @Test
    fun workerEnvOverridesExportAccordHexagonTranscodeOnlyWhenHexagonSupported() {
        assertEquals("ACCORD_HEXAGON_TRANSCODE", NativeBinaryManager.ENV_HEXAGON_TRANSCODE)

        // Hidden/omitted when the engine does not advertise hexagon.
        assertTrue(NativeBinaryManager.buildWorkerEnvOverrides(WorkerConfig()).isEmpty())
        assertTrue(
            NativeBinaryManager.buildWorkerEnvOverrides(
                WorkerConfig(hexagonTranscode = HexagonTranscodeMode.APPROX),
                hexagonSupported = false,
            ).isEmpty()
        )

        val defaultEnv = NativeBinaryManager.buildWorkerEnvOverrides(
            WorkerConfig(),
            hexagonSupported = true,
        )
        assertEquals("lossless", defaultEnv[NativeBinaryManager.ENV_HEXAGON_TRANSCODE])

        val offEnv = NativeBinaryManager.buildWorkerEnvOverrides(
            WorkerConfig(hexagonTranscode = HexagonTranscodeMode.OFF),
            hexagonSupported = true,
        )
        assertEquals("off", offEnv[NativeBinaryManager.ENV_HEXAGON_TRANSCODE])

        val approxEnv = NativeBinaryManager.buildWorkerEnvOverrides(
            WorkerConfig(hexagonTranscode = HexagonTranscodeMode.APPROX),
            hexagonSupported = true,
        )
        assertEquals("approx", approxEnv[NativeBinaryManager.ENV_HEXAGON_TRANSCODE])
    }

    @Test
    fun buildLibraryPathsOrdersNativeSystemVendorAndFormatsAdsp() {
        val nativeDir = "/data/app/com.pokanymous.accord/lib/arm64"
        val clean = NativeBinaryManager.buildLibraryPaths(
            nativeLibPath = nativeDir,
            existingLd = "",
            existingAdsp = "",
        )
        assertEquals("$nativeDir:/system/lib64:/vendor/lib64", clean.ldLibraryPath)
        val ldParts = clean.ldLibraryPath.split(':')
        assertEquals(nativeDir, ldParts[0])
        assertTrue(ldParts.indexOf("/system/lib64") < ldParts.indexOf("/vendor/lib64"))

        assertEquals(
            "$nativeDir;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp",
            clean.adspLibraryPath,
        )
        val adspParts = clean.adspLibraryPath.split(';')
        assertEquals(nativeDir, adspParts[0])
        assertTrue(adspParts.contains("/vendor/lib/rfsa/adsp"))
        assertTrue(adspParts.contains("/system/lib/rfsa/adsp"))
        assertTrue(adspParts.contains("/dsp"))

        val appended = NativeBinaryManager.buildLibraryPaths(
            nativeLibPath = nativeDir,
            existingLd = "/custom/ld",
            existingAdsp = "/custom/adsp",
        )
        assertEquals("$nativeDir:/system/lib64:/vendor/lib64:/custom/ld", appended.ldLibraryPath)
        assertEquals(
            "$nativeDir;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp;/custom/adsp",
            appended.adspLibraryPath,
        )
    }

    @Test
    fun islandIdValidationSanitizesSpacesAndEnforcesAllowedCharset() {
        assertTrue(WorkerConfig.isValidIslandId("android-worker"))
        assertTrue(WorkerConfig.isValidIslandId("Pixel_9_Pro-01"))
        assertTrue(WorkerConfig.isValidIslandId("a".repeat(64)))
        assertFalse(WorkerConfig.isValidIslandId(""))
        assertFalse(WorkerConfig.isValidIslandId("Pixel 9"))
        assertFalse(WorkerConfig.isValidIslandId("pixel.9"))
        assertFalse(WorkerConfig.isValidIslandId("a".repeat(65)))

        // Spaces are normalized to hyphens before submission.
        val spaced = WorkerConfig.validateIslandIdForSubmit("  Pixel 9   Pro  ")
        assertTrue(spaced.isValid)
        assertNull(spaced.error)
        assertEquals("Pixel-9-Pro", spaced.normalized)

        // Blank input resolves to default island name.
        val blank = WorkerConfig.validateIslandIdForSubmit("   ")
        assertTrue(blank.isValid)
        assertEquals(WorkerConfig.DEFAULT_ISLAND_NAME, blank.normalized)

        // Disallowed punctuation or non-ASCII fails before submission with explicit rule.
        for (bad in listOf("Pixel@9!", "phone.local", "端末-1", "bad/slash")) {
            val res = WorkerConfig.validateIslandIdForSubmit(bad)
            assertFalse("expected invalid for $bad", res.isValid)
            assertNotNull(res.error)
            assertTrue(
                "error should include allowed pattern: ${res.error}",
                res.error!!.contains("[A-Za-z0-9_-]{1,64}"),
            )
        }

        // Overlong (>64 chars) fails with explicit max-length & pattern message.
        val overlong = WorkerConfig.validateIslandIdForSubmit("x".repeat(65))
        assertFalse(overlong.isValid)
        assertTrue(overlong.error!!.contains("[A-Za-z0-9_-]{1,64}"))

        // sanitizeIslandName always produces a valid [A-Za-z0-9_-]{1,64} identifier.
        assertEquals("Pixel-9-Pro", WorkerConfig.sanitizeIslandName("  Pixel 9 Pro  "))
        assertEquals("Pixel9", WorkerConfig.sanitizeIslandName("Pixel@9!"))
        assertEquals(WorkerConfig.DEFAULT_ISLAND_NAME, WorkerConfig.sanitizeIslandName("!!!"))
        assertEquals(64, WorkerConfig.sanitizeIslandName("a".repeat(80)).length)
        assertTrue(WorkerConfig.isValidIslandId(WorkerConfig.sanitizeIslandName("  my phone @ home! ")))
    }

    @Test
    fun portValidationRejectsOutOfRangeAndCollisions() {
        assertNull(WorkerConfig.parsePortOrNull("", allowEmpty = false, allowZero = false))
        assertNull(WorkerConfig.parsePortOrNull("0", allowEmpty = false, allowZero = false))
        assertEquals(0, WorkerConfig.parsePortOrNull("", allowEmpty = true, allowZero = true))
        assertEquals(0, WorkerConfig.parsePortOrNull("0", allowEmpty = true, allowZero = true))
        assertNull(WorkerConfig.parsePortOrNull("65536", allowEmpty = true, allowZero = true))
        assertNull(WorkerConfig.parsePortOrNull("-1", allowEmpty = true, allowZero = true))
        assertNull(WorkerConfig.parsePortOrNull("abc", allowEmpty = false, allowZero = false))
        assertEquals(30550, WorkerConfig.parsePortOrNull(" 30550 ", allowEmpty = false, allowZero = false))

        val okDefaults = WorkerConfig.validatePortsForSubmit("30550", "30551", "30552")
        assertTrue(okDefaults.isValid)
        assertNull(okDefaults.firstError)

        val okBothAuto = WorkerConfig.validatePortsForSubmit("30550", "0", "")
        assertTrue(okBothAuto.isValid)
        assertEquals(0, okBothAuto.stagePort)
        assertEquals(0, okBothAuto.expertPort)

        val badBindZero = WorkerConfig.validatePortsForSubmit("0", "30551", "30552")
        assertFalse(badBindZero.isValid)
        assertNotNull(badBindZero.bindError)

        val badRange = WorkerConfig.validatePortsForSubmit("30550", "70000", "30552")
        assertFalse(badRange.isValid)
        assertNotNull(badRange.stageError)

        val collideBindStage = WorkerConfig.validatePortsForSubmit("30550", "30550", "30552")
        assertFalse(collideBindStage.isValid)
        assertNotNull(collideBindStage.stageError)

        val collideBindExpert = WorkerConfig.validatePortsForSubmit("30550", "30551", "30550")
        assertFalse(collideBindExpert.isValid)
        assertNotNull(collideBindExpert.expertError)

        val collideStageExpert = WorkerConfig.validatePortsForSubmit("30550", "30551", "30551")
        assertFalse(collideStageExpert.isValid)
        assertNotNull(collideStageExpert.expertError)

        // USB AOA requires fixed non-zero Stage and Expert ports (0 / blank rejected).
        val usbZeroStage = WorkerConfig.validatePortsForSubmit(
            "30550", "0", "30552",
            requireFixedStageAndExpert = true,
        )
        assertFalse(usbZeroStage.isValid)
        assertNotNull(usbZeroStage.stageError)
        assertNull(usbZeroStage.expertError)

        val usbBlankExpert = WorkerConfig.validatePortsForSubmit(
            "30550", "30551", "",
            requireFixedStageAndExpert = true,
        )
        assertFalse(usbBlankExpert.isValid)
        assertNull(usbBlankExpert.stageError)
        assertNotNull(usbBlankExpert.expertError)

        val usbFixedOk = WorkerConfig.validatePortsForSubmit(
            "30550", "30551", "30552",
            requireFixedStageAndExpert = true,
        )
        assertTrue(usbFixedOk.isValid)
        assertNull(usbFixedOk.firstError)
    }

    @Test
    fun usbResolveLocalPortDoesNotFallbackWhenStageOrExpertPortIsZero() {
        val autoPortsConfig = WorkerConfig(bindPort = 30550, stagePort = 0, expertPort = 0)
        assertEquals(30550, UsbAccessoryBridge.resolveLocalPortForConfig(UsbTunnelProtocol.CHANNEL_AGENT, autoPortsConfig))
        assertEquals(0, UsbAccessoryBridge.resolveLocalPortForConfig(UsbTunnelProtocol.CHANNEL_STAGE, autoPortsConfig))
        assertEquals(0, UsbAccessoryBridge.resolveLocalPortForConfig(UsbTunnelProtocol.CHANNEL_EP, autoPortsConfig))
        assertEquals(0, UsbAccessoryBridge.resolveLocalPortForConfig(UsbTunnelProtocol.CHANNEL_CONTROL, autoPortsConfig))

        val fixedPortsConfig = WorkerConfig(bindPort = 31000, stagePort = 31001, expertPort = 31002)
        assertEquals(31000, UsbAccessoryBridge.resolveLocalPortForConfig(UsbTunnelProtocol.CHANNEL_AGENT, fixedPortsConfig))
        assertEquals(31001, UsbAccessoryBridge.resolveLocalPortForConfig(UsbTunnelProtocol.CHANNEL_STAGE, fixedPortsConfig))
        assertEquals(31002, UsbAccessoryBridge.resolveLocalPortForConfig(UsbTunnelProtocol.CHANNEL_EP, fixedPortsConfig))
    }
}
