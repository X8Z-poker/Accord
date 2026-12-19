# Accord for iOS / iPadOS (17.0+)

`Accord` (`com.pokanymous.accord`) is an engine-neutral SwiftUI app (`Accord/mobile/ios/`) that embeds the Accord managed agent (`libaccord_ios_agent.a`) together with any compatible statically linked Metal inference engine (`libaccord_ios_engine.a`) in a single iOS / iPadOS process. One unified mode serves both distributed pipeline stages and automatic Metal Expert Parallelism (`accord up`), with port, cache, and engine self-test settings tucked under **Advanced Settings**.

## Engine-Neutral Link Contract

`Sources/` does not depend on engine-specific headers or identifiers. Any compatible iOS static engine library only needs to export these four C symbols:

- `const char* accord_ios_engine_plugin_name(void)`
- `int accord_ios_engine_capabilities_json(void* ctx, char* out_buf, size_t out_cap, size_t* out_len)`
- `int accord_ios_engine_probe_json(void* ctx, char* out_buf, size_t out_cap, size_t* out_len)`
- `int accord_ios_engine_run_worker(void* ctx, int argc, const char* const* argv, const char* edge_secret_hex, const volatile uint8_t* stop_flag, char* err_buf, size_t err_cap)`

## Requirements

- **OS**: iOS / iPadOS 17.0 or later (`arm64` device).
- **Safe memory budget by RAM size**:
  - `16 GB RAM`: `~11–13.5 GiB` (unverified estimate).
  - `12 GB RAM` (iPhone): `~6.0 GiB` reported iOS cap (unverified reference).
  - `8 GB RAM` (iPad): up to `4.71 GiB` safe weight/slab budget (`5.33 GiB` Metal working-set ceiling minus `640 MiB` headroom; maintainer-verified).
  - `6 GB RAM`: `~1.5–2.2 GiB` (unverified estimate).
  - `4 GB RAM or less`: not supported due to Jetsam limits.

## Installing / Sideloading (`Accord-ios-unsigned.ipa`)

The IPA is distributed without a Developer signature (ad-hoc signed with **only** `com.apple.developer.kernel.increased-memory-limit`) so it can be re-signed with a **free Apple ID** (no paid Developer Program required).

Choose one of these installation methods:

1. **AltStore Classic 2.2+ (Recommended for free Apple ID; only method verified by the maintainer)**:
   - Install AltServer on macOS or Windows and AltStore Classic 2.2+ on your iPad/iPhone.
   - Import `Accord-ios-unsigned.ipa` in AltStore Classic. AltStore 2.2+ preserves `com.apple.developer.kernel.increased-memory-limit` during re-signing.
2. **Sideloadly (unverified by the maintainer)**:
   - Load `Accord-ios-unsigned.ipa` and sign with your Apple ID. Verify the in-app **Memory Diagnostics** card after launch to confirm `increased-memory-limit` remained active.
3. **Xcode Personal Team (Direct build from macOS; unverified by the maintainer)**:
   - Run `./mobile/ios/build-ios-ipa.sh --engine-dir /path/to/accord-engine-llamacpp` once to compile `libaccord_ios_agent.a` and `libaccord_ios_engine.a`. When `--build-dir` is omitted (or inside this repository), `build-ios-ipa.sh` automatically copies both static libraries into `mobile/ios/build/libs/`.
   - If you instead pass an out-of-repo `--build-dir` (such as `/tmp/accord-ios-build`), the script leaves the libraries in `<build-dir>/libs/` instead of modifying the repository tree; either omit `--build-dir`, copy `libaccord_ios_agent.a` and `libaccord_ios_engine.a` into `mobile/ios/build/libs/`, or override `ACCORD_IOS_LIB_DIR=/tmp/accord-ios-build/libs` in Xcode / `xcodebuild`.
   - Run `cd mobile/ios && xcodegen generate`, open `Accord.xcodeproj`, select your Personal Team under Signing & Capabilities, and build to your device.

> **Warning ([SideStore/SideStore#1616](https://github.com/SideStore/SideStore/issues/1616))**: Standard SideStore 0.7 strips `com.apple.developer.kernel.increased-memory-limit` when re-signing with a free Apple ID, cutting usable Metal memory roughly in half (~3.0–3.3 GiB even on 8 GB / 12 GB devices). If the app shows the red **Increased Memory Limit Missing** banner on launch, re-sign with **AltStore Classic 2.2+** or **Xcode** instead.

## Quick Start (Unified Stage & Metal EP Mode)

For Host-side USB setup (`usbmuxd` / `iproxy`, CDC-NCM) and `cluster.toml` configuration, see [docs/AI_SETUP.md](../../docs/AI_SETUP.md).

1. On your Host machine (Windows, Linux, or macOS), open a temporary pairing window:
   ```bash
   accord link open
   ```
   Note the Host LAN address (for example, `192.0.2.10:30551`) and the 8-character join code printed by the command.
2. Launch **Accord** on your iPad or iPhone and tap **Allow** when iOS prompts for Local Network access.
3. Tap **Pair Host…**, enter the Host IP:Port and 8-character join code (hyphens, spaces, and letter case are ignored on input), and tap **Pair & Start**. Accord pairs with the host and enters **Standby** automatically (stopping any active standby node first if needed).
4. Or tap **Start** to enter **Standby** without re-pairing. The status pill transitions from **Idle** to **Standby**, and automatically updates to **Running Stage** or **Running Metal EP** when your Host runs `accord up`.

## Advanced Settings

Expand **Advanced Settings** (collapsed by default) to configure:

- **Identity & Ports**:
  - **Island ID** (default `ipad-worker`).
  - **Bind Port** (default `30550`): control channel for `accord up`.
  - **Stage Port** (default `30551`, `0` or blank = `bind+1`): fixed data port for pipeline stages.
  - **Expert Port** (default `30552`, `0` or blank = auto): fixed data port for automatic Expert Parallelism. Keeping `30550` / `30551` / `30552` fixed allows deterministic port forwarding over USB-C (`usbmuxd` / `iproxy`).
- **EP Local SSD Cache**:
  - Disabled by default (no persistent weight cache).
  - Toggle **Enable Local SSD Cache** and set **Max Cache (GiB)** (default `8.0`; `0` or blank = unlimited) to persist verified expert weights under `<Application Support>/Accord/ep-cache` (marked `isExcludedFromBackup = true` so iCloud backups do not grow).
  - Cache settings are automatically synced to `<Application Support>/Accord/local.toml` (`[local]` `backend = "metal"`, plus `expert_cache_dir` and, when non-zero, `expert_cache_max_gib` when enabled; omitted when disabled).
  - Use **Clear EP Cache** while stopped to reclaim storage.
- **Cache & Pairing Maintenance**: view/clear the Stage Slice Cache and unlink all paired Hosts.
- **Diagnostics**:
  - Tap **Test Engine** (**Engine Self-Test**, `--backend metal --selftest`) to verify Metal compute parity and loopback health with a live PASS/FAIL badge.

## Diagnostics, Persistence, and Logs

- **Memory Diagnostics**: displays Physical RAM, Jetsam Available (`os_proc_available_memory()`), Current Footprint (`phys_footprint`), Metal Working Set (`MTLDevice.recommendedMaxWorkingSetSize`), and Safe Budget. Managed Metal EP workers also use backup-excluded read-only mmap slabs under `<Application Support>/Accord/ep-mmap-slabs` automatically.
- **Settings Persistence**: UI settings are saved automatically in `UserDefaults`; Host pairing credentials are managed by the Accord agent under `<Application Support>/Accord`.
- **Recent Logs**: retains up to 2,000 lines with `All` / `Errors` filtering, an auto-scroll toggle, clipboard copy, and native iOS **Share** export as a UTF-8 `.txt` file.

## Keeping Metal Active in the Foreground

iOS and iPadOS pause Metal GPU execution as soon as an app leaves the foreground.

- Accord automatically keeps the screen awake (`isIdleTimerDisabled = true`) while the agent or Engine Self-Test is running.
- Tap **Enter Low-Power Standby** (or the moon icon in the toolbar) to switch to a pure-black dimmed display showing essential status (active role, listening ports, current footprint, Metal working set ceiling, and safe budget).
- For long unattended runs on an iPad, enable iOS **Guided Access** (Settings -> Accessibility -> Guided Access, then triple-click the side/top button while in Low-Power Standby) to prevent accidental screen locks or app switches.

## Building the Unsigned IPA

### Local macOS Build

Prerequisites: Xcode, Rust (`rustup target add aarch64-apple-ios`), CMake, Ninja, and XcodeGen (`brew install cmake ninja xcodegen`).

```bash
./mobile/ios/build-ios-ipa.sh \
  --engine-dir /path/to/accord-engine-llamacpp \
  --build-dir /tmp/accord-ios-build \
  --out-dir /tmp/accord-ios-out
```

Optional overrides:
- `--bundle-id <id>` (or `ACCORD_IOS_BUNDLE_ID=<id>`): override the default bundle identifier (`com.pokanymous.accord`).
- `--engine-lib /path/to/libaccord_ios_engine.a`: link a prebuilt combined engine archive directly.

Outputs:
- `/tmp/accord-ios-out/Accord-ios-unsigned.ipa`
- `/tmp/accord-ios-out/Accord-ios-unsigned.ipa.sha256`
- `/tmp/accord-ios-build/libs/libaccord_ios_agent.a` and `libaccord_ios_engine.a` (with an out-of-repo `--build-dir`, static libraries stay under `<build-dir>/libs/` rather than being copied into `mobile/ios/build/libs/`; omit `--build-dir` or pass `ACCORD_IOS_LIB_DIR=/tmp/accord-ios-build/libs` when building directly in Xcode)

### GitHub Actions CI (`build-ios.yml`)

Run the **Build Accord iOS IPA** workflow (`.github/workflows/build-ios.yml`) via `workflow_dispatch`:

- `engine_repo`: compatible Accord engine repository in `owner/repo` format (defaults to `<current-owner>/accord-engine-llamacpp` when left empty).
- `engine_ref`: engine branch, tag, or commit SHA (default `main`).
- `engine_target`: optional CMake static worker target name (auto-detected when left empty).
- `bundle_id`: optional iOS bundle identifier override (default `com.pokanymous.accord`).
