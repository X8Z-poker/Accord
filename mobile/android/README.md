# Accord for Android

An MIT-licensed, engine-neutral Android app (`com.pokanymous.accord`) that turns an `arm64-v8a` phone or tablet (Android 9 / API 28 and newer) into an Accord distributed inference node.

For Host-side pairing, USB AOA port matching, and `cluster.toml` setup, see [docs/AI_SETUP.md](../../docs/AI_SETUP.md).

## How Native Packaging Works

Android blocks executing binaries placed inside writable app data directories on modern OS versions, while allowing execution of extracted binaries inside `applicationInfo.nativeLibraryDir`.

This APK uses `android:extractNativeLibs="true"` (and legacy `jniLibs` packaging) to bundle two `arm64-v8a` executables:

- `jniLibs/arm64-v8a/libaccord.so`: the `accord` CLI binary (`aarch64-linux-android`).
- `jniLibs/arm64-v8a/libaccord_engine.so`: any ACRD-compatible inference engine binary.

For Hexagon DSP or dynamically linked builds, additional `.so` files built with the Qualcomm Hexagon SDK (such as `libggml-hexagon.so`, `libggml-htp-v*.so`, and any runtime dependencies) must be staged into `app/src/main/jniLibs/arm64-v8a/` via `-ExtraLibsDir <dir>` in `build-android-apk.ps1` or `--extra-libs-dir <dir>` in `build-android-apk.sh` (Gradle keeps debug symbols on `**/libggml-htp-*.so` so 32-bit `EM_QDSP6` DSP skeletons are not stripped by ARM64 `llvm-strip`).

At runtime the app:

1. Maintains a symlink at `<filesDir>/accord/plugins/<ACCORD_ENGINE_PLUGIN_NAME>` pointing to `<nativeLibraryDir>/libaccord_engine.so`, removing any stale symlinks in that directory. The plugin name is configured at build time via `-PaccordEngineName=<name>` (Gradle fallback: `accord-engine-worker`; APK build scripts and CI default: `accord-engine-llamacpp`).
2. Queries `libaccord_engine.so --accord-capabilities` (with a 5-second timeout and the same `LD_LIBRARY_PATH` / `ADSP_LIBRARY_PATH` environment) to populate the backend selector dynamically with `Auto` plus the backends reported by the engine (falling back to `CPU` if unavailable).
3. Syncs `<filesDir>/accord/local.toml` atomically before starting standby so `accord up` honors your selected backend, thread count, and optional local SSD expert cache. Exports `ACCORD_HEXAGON_TRANSCODE` (`off` / `lossless` / `approx`) only when the bundled engine reports `"hexagon"` in its capabilities.
4. Launches child processes with:
   - `ACCORD_HOME=<filesDir>/accord`
   - `HOME=<filesDir>/accord`
   - `TMPDIR=<cacheDir>`
   - `LD_LIBRARY_PATH=<nativeLibraryDir>:/system/lib64:/vendor/lib64` (preserving `<nativeLibraryDir>` first for bundled shared libraries and `/system/lib64` ahead of `/vendor/lib64` so system libraries resolve cleanly while optional vendor OpenCL and FastRPC drivers remain loadable)
   - `ADSP_LIBRARY_PATH=<nativeLibraryDir>;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp` (so Qualcomm FastRPC can load Hexagon DSP skeletons from `<nativeLibraryDir>`)
   - `ACCORD_HEXAGON_TRANSCODE=<off|lossless|approx>` (only when the engine reports `"hexagon"`; defaults to `lossless`)

The `app/src/main/jniLibs/` directory is gitignored so large native binaries are never committed to the repository.

## Prerequisites

- JDK 17+
- Android SDK (`platforms;android-36`, `build-tools;36.0.0` or compatible)
- Gradle 8.11 or newer
- Prebuilt `arm64-v8a` `accord` CLI binary and an ACRD-compatible engine binary

## Building Locally

### Windows (PowerShell)

```powershell
.\mobile\android\build-android-apk.ps1 `
    -AccordBin path\to\arm64\accord `
    -EngineBin path\to\arm64\engine-worker `
    -EngineName accord-engine-llamacpp `
    -BuildType debug `
    -OutputApk .\dist\accord-debug.apk
```

Optional PowerShell flags:

- `-AndroidSdkRoot <dir>`: sets `ANDROID_HOME` and `ANDROID_SDK_ROOT` for Gradle.
- `-ExtraLibsDir <dir>`: stages extra `.so` files (for example Qualcomm Hexagon SDK libraries) into `app/src/main/jniLibs/arm64-v8a/`.
- `-ExcludeExtraLibs <names>`: excludes specific `.so` filenames when staging from `-ExtraLibsDir`.

### Linux / macOS (Bash)

```bash
./mobile/android/build-android-apk.sh \
    --accord-bin path/to/arm64/accord \
    --engine-bin path/to/arm64/engine-worker \
    --engine-name accord-engine-llamacpp \
    --build-type debug \
    --output-apk ./dist/accord-debug.apk
```

Optional Bash flags:

- `--android-sdk-root <dir>`: sets `ANDROID_HOME` and `ANDROID_SDK_ROOT` for Gradle.
- `--extra-libs-dir <dir>`: stages extra `.so` files (for example Qualcomm Hexagon SDK libraries) into `app/src/main/jniLibs/arm64-v8a/`.
- `--exclude-extra-libs <name>`: excludes a specific `.so` filename when staging from `--extra-libs-dir` (repeatable).

Optional Gradle properties:

- `-PaccordEngineName=<name>`: sets `BuildConfig.ACCORD_ENGINE_PLUGIN_NAME` (Gradle fallback `accord-engine-worker`; APK build scripts default `accord-engine-llamacpp`; must match `^accord-engine-[A-Za-z0-9._-]+$` and not end with `.so`, `.dll`, `.dylib`, `.pdb`, or `.d`).
- `-PaccordAppId=<id>`: overrides the Android `applicationId` (default `com.pokanymous.accord`).

For GitHub Actions (`Build Accord Android APK` manual workflow in `.github/workflows/build-android.yml`), pass your engine repository URL via `engine_repo`, an optional Git branch/tag/commit via `engine_ref` (default `main`), an optional plugin symlink name via `engine_name` (default `accord-engine-llamacpp`), optional extra engine CMake flags via `engine_cmake_args` (space-separated `-D...` flags), and an optional build target name via `engine_target`. The GitHub Actions workflow (`build-android.yml`) does not include the Qualcomm Hexagon SDK; build Hexagon-enabled APKs locally with `-ExtraLibsDir` or `--extra-libs-dir`.

## Installing via ADB

```bash
adb install -r ./dist/accord-debug.apk
```

## App Architecture & Controls

### 1. Unified Standby Flow (Main Screen)

Tap **Start** to run `libaccord.so link` inside a foreground service so a paired host can dispatch both Stage and EP workloads automatically via `accord up`.

- **Pair Host…**: stops any active standby agent, runs `link into <hostAddr> <joinCode> --island <islandName>` using the host's 8-character join code (`XXXX-XXXX`; hyphens, spaces, and letter case are ignored on input), and stays in standby after pairing completes. Example host address format: `192.0.2.10:30551`.
- **Graceful Stop**: sends `STOP <control_token_hex>` to the loopback `control_addr` stored in `<ACCORD_HOME>/run/agent.json`, falling back to process termination after 3 seconds.
- **Low-Power Standby**: toggles a pure-black full-screen dim overlay to reduce OLED power draw during long sessions. Tap anywhere to wake.

### 2. USB AOA Direct Bridge

Connect your Android device over USB directly to an Accord host running the USB AOA bridge without requiring ADB or USB debugging.

- **Accessory Identity**: matches Android Open Accessory (`manufacturer="Accord"`, `model="AccordWorker"`, `version="1.0"`) via `app/src/main/res/xml/accessory_filter.xml`.
- **Auto-Connect & Standalone Support**: when `Auto-connect USB AOA` is enabled (default ON), attaching the USB accessory opens the bridge inside the foreground service automatically. The bridge can run alongside Standby or standalone (for USB ping/throughput benchmarking).
- **Channel Routing**: multiplexes 16 KiB raw bulk tunnel frames onto local loopback TCP sockets using the app's configured non-zero ports (`0x01` -> Agent `bindPort`, default `30550`; `0x02` -> Stage `stagePort`, default `30551`; `0x03` -> EP `expertPort`, default `30552`; `0xFE` -> control ping/pong/sink). USB AOA requires fixed non-zero Stage and Expert ports (`1`–`65535`); `0` (auto) is not supported over USB AOA.

### 3. Advanced Settings (Collapsed by Default)

- **Identity & Ports**: `Island ID`, `Agent Bind Port` (`30550`), `Stage Port (0 = auto)` (default `30551`), `Expert Port (0 = auto)` (default `30552`). For USB AOA routing, keep non-zero fixed ports matching the ports passed to `accord-usb-bridge serve` on the host (defaults `30550`, `30551`, and `30552`).
- **Local Engine & EP Settings**: Backend (`Auto` plus the backends reported by `libaccord_engine.so --accord-capabilities`, falling back to `CPU`; default `CPU`), conditional Hexagon Transcode (`Off` / `Lossless` / `Approx`, default `Lossless`, shown only when the engine reports `"hexagon"`), CPU Threads (default `6`), and optional Local SSD Expert Cache (default **OFF**, avoids flash writes from the EP weight cache; configurable `Max Cache (GiB)` cap, default `8.0`). Settings are synced atomically to `<filesDir>/accord/local.toml` before starting Standby (with `ACCORD_HEXAGON_TRANSCODE` passed in the worker environment only when `"hexagon"` is supported).
- **Cache & Pairing Maintenance**: inspect/clear Stage Slice Cache (`cache ls` / `cache prune --all`), EP Cache, or `Unlink All Hosts` (`link out --all`).
- **Engine Self-Test**: `Test Engine` verifies the bundled engine binary and selected backend/thread count (`--selftest`).

## Security & Device Protection

- **Cloud Backup Disabled**: `android:allowBackup="false"` prevents Android backup services from uploading local caches or keys.
- **Foreground Service & Locks**: Keeps the node and USB bridge alive with a `specialUse` foreground service notification (with a quick `Stop` action), `PARTIAL_WAKE_LOCK`, and low-latency Wi-Fi lock.
- **Thermal & Charging Guards**: Monitors `PowerManager.currentThermalStatus` (API 29+) and battery state every 5 seconds. Automatically stops the worker cleanly if thermal status reaches `Severe` (when Thermal Guard is enabled) or if battery drops below your configured threshold while unplugged (when Charging Guard is enabled).

## Build & Runtime Notes

- **16 KB ELF page alignment**: Link `arm64-v8a` binaries with `-Wl,-z,max-page-size=16384` for Android 15 / 16 compatibility.
- **Avoid `-march=armv9-a`**: On SoCs without userspace SVE enabled, avoid passing `-march=armv9-a` directly.
- **CPU thread headroom**: When using `--backend cpu`, leave some CPU cores free for OS and I/O threads rather than pinning 100% of cores.
