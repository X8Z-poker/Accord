#!/usr/bin/env bash
# build-ios-ipa.sh
#
# MIT License. Reproducible macOS build script for the Accord iOS / iPadOS 17.0+
# unsigned IPA (`Accord-ios-unsigned.ipa`).
#
# Usage:
#   ./mobile/ios/build-ios-ipa.sh \
#     --engine-dir /path/to/accord-engine-repo \
#     [--accord-dir /path/to/Accord] \
#     [--engine-target accord_<name>_worker] \
#     [--engine-lib /path/to/prebuilt/libaccord_ios_engine.a] \
#     [--bundle-id com.pokanymous.accord] \
#     [--build-dir /tmp/accord-ios-build] \
#     [--out-dir /tmp/accord-ios-out]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ACCORD_DIR="${ACCORD_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
ENGINE_DIR="${ENGINE_DIR:-}"
ENGINE_TARGET="${ENGINE_TARGET:-}"
ENGINE_LIB="${ENGINE_LIB:-}"
BUILD_DIR="${BUILD_DIR:-${TMPDIR:-/tmp}/accord-ios-build}"
BUILD_DIR_SPECIFIED=0
OUT_DIR="${OUT_DIR:-${BUILD_DIR}/dist}"
ACCORD_IOS_BUNDLE_ID="${ACCORD_IOS_BUNDLE_ID:-com.pokanymous.accord}"
IOS_DEPLOYMENT_TARGET="${IOS_DEPLOYMENT_TARGET:-17.0}"
JOBS="${JOBS:-$(sysctl -n hw.logicalcpu 2>/dev/null || echo 4)}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --accord-dir)
            ACCORD_DIR="$2"
            shift 2
            ;;
        --engine-dir)
            ENGINE_DIR="$2"
            shift 2
            ;;
        --engine-target)
            ENGINE_TARGET="$2"
            shift 2
            ;;
        --engine-lib)
            ENGINE_LIB="$2"
            shift 2
            ;;
        --bundle-id)
            ACCORD_IOS_BUNDLE_ID="$2"
            shift 2
            ;;
        --build-dir)
            BUILD_DIR="$2"
            BUILD_DIR_SPECIFIED=1
            shift 2
            ;;
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --jobs)
            JOBS="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '2,16p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "Error: unknown argument '$1'" >&2
            exit 1
            ;;
    esac
done

require_cmd() {
    local tool="$1"
    local hint="$2"
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "Error: required tool '${tool}' not found. ${hint}" >&2
        exit 1
    fi
}

require_cmd cargo "Install Rust with: rustup target add aarch64-apple-ios"
require_cmd xcodegen "Install with: brew install xcodegen"
require_cmd xcodebuild "Install Xcode and run: sudo xcode-select -s /Applications/Xcode.app"
require_cmd xcrun "Install Xcode Command Line Tools"
require_cmd codesign "Requires macOS with Xcode"
require_cmd nm "Requires macOS Xcode Command Line Tools"
require_cmd zip "Install zip"
require_cmd shasum "Requires macOS shasum"

if [[ -z "${ENGINE_LIB}" ]]; then
    require_cmd cmake "Install with: brew install cmake"
    require_cmd ninja "Install with: brew install ninja"
fi

if [[ ! -f "${ACCORD_DIR}/Cargo.toml" ]]; then
    echo "Error: Accord repository not found at '${ACCORD_DIR}' (pass --accord-dir <path>)." >&2
    exit 1
fi

if [[ -z "${ENGINE_LIB}" && -z "${ENGINE_DIR}" ]]; then
    echo "Error: specify a compatible engine repository via --engine-dir <path> (or ENGINE_DIR=<path>), or a prebuilt static archive via --engine-lib <path>." >&2
    exit 1
fi

if [[ -n "${ENGINE_DIR}" ]]; then
    if [[ ! -d "${ENGINE_DIR}" ]]; then
        echo "Error: engine directory not found at '${ENGINE_DIR}'." >&2
        exit 1
    fi
    ENGINE_DIR="$(cd "${ENGINE_DIR}" && pwd)"
fi

if [[ -n "${ENGINE_LIB}" && ! -f "${ENGINE_LIB}" ]]; then
    echo "Error: prebuilt engine static library not found at '${ENGINE_LIB}'." >&2
    exit 1
fi

ACCORD_DIR="$(cd "${ACCORD_DIR}" && pwd)"
mkdir -p "${BUILD_DIR}" "${OUT_DIR}"
BUILD_DIR="$(cd "${BUILD_DIR}" && pwd)"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

ACCORD_WIRE_C_INCLUDE="${ACCORD_DIR}/crates/accord-wire-c/include"
ACCORD_IOS_AGENT_INCLUDE="${ACCORD_DIR}/crates/accord-ios-agent/include"
if [[ ! -f "${ACCORD_WIRE_C_INCLUDE}/accord_wire.h" ]]; then
    echo "Error: missing ${ACCORD_WIRE_C_INCLUDE}/accord_wire.h" >&2
    exit 1
fi
if [[ ! -f "${ACCORD_IOS_AGENT_INCLUDE}/accord_ios_agent.h" ]]; then
    echo "Error: missing ${ACCORD_IOS_AGENT_INCLUDE}/accord_ios_agent.h" >&2
    exit 1
fi

IPHONEOS_SDK="$(xcrun --sdk iphoneos --show-sdk-path)"
echo "==> Using iPhoneOS SDK: ${IPHONEOS_SDK} (deployment target ${IOS_DEPLOYMENT_TARGET})"
echo "==> Accord repo:        ${ACCORD_DIR}"
if [[ -n "${ENGINE_LIB}" ]]; then
    echo "==> Engine staticlib:   ${ENGINE_LIB}"
else
    echo "==> Engine repo:        ${ENGINE_DIR}"
fi
echo "==> Build directory:    ${BUILD_DIR}"
echo "==> Output directory:   ${OUT_DIR}"
echo "==> Bundle ID:          ${ACCORD_IOS_BUNDLE_ID}"

# ---------------------------------------------------------------------------
# 1. Build single Rust staticlib: libaccord_ios_agent.a (aarch64-apple-ios)
# ---------------------------------------------------------------------------
echo "==> [1/5] Building libaccord_ios_agent.a (aarch64-apple-ios)..."
CARGO_TARGET_DIR="${BUILD_DIR}/cargo-target"
# Do NOT export global SDKROOT=iPhoneOS.sdk here: host build scripts (proc-macro/build.rs)
# compile for macOS and fail to link if SDKROOT overrides the macOS host SDK.
IPHONEOS_DEPLOYMENT_TARGET="${IOS_DEPLOYMENT_TARGET}" \
    cargo build \
        --locked \
        --manifest-path "${ACCORD_DIR}/Cargo.toml" \
        --release \
        --target aarch64-apple-ios \
        --target-dir "${CARGO_TARGET_DIR}" \
        -p accord-ios-agent

RUST_STATICLIB="${CARGO_TARGET_DIR}/aarch64-apple-ios/release/libaccord_ios_agent.a"
if [[ ! -f "${RUST_STATICLIB}" ]]; then
    echo "Error: expected Rust staticlib not found at ${RUST_STATICLIB}" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# 2. Build (or import) engine static libraries for iOS arm64
# ---------------------------------------------------------------------------
LIB_STAGE_DIR="${BUILD_DIR}/libs"
rm -rf "${LIB_STAGE_DIR}"
mkdir -p "${LIB_STAGE_DIR}"
cp "${RUST_STATICLIB}" "${LIB_STAGE_DIR}/libaccord_ios_agent.a"

if [[ -n "${ENGINE_LIB}" ]]; then
    echo "==> [2/5] Using prebuilt engine static library..."
    cp "${ENGINE_LIB}" "${LIB_STAGE_DIR}/libaccord_ios_engine.a"
else
    if [[ -z "${ENGINE_TARGET}" && -f "${ENGINE_DIR}/tools/accord-worker/CMakeLists.txt" ]]; then
        ENGINE_TARGET="$(sed -nE 's/^[[:space:]]*set\(TARGET[[:space:]]+(accord_[A-Za-z0-9_]+_worker)\)[[:space:]]*$/\1/p' "${ENGINE_DIR}/tools/accord-worker/CMakeLists.txt" | head -n 1 || true)"
    fi
    ENGINE_TARGET="${ENGINE_TARGET:-accord_ios_engine}"

    echo "==> [2/5] Building engine static worker target '${ENGINE_TARGET}' for iOS arm64..."
    CMAKE_BUILD_DIR="${BUILD_DIR}/cmake-ios"
    cmake -S "${ENGINE_DIR}" -B "${CMAKE_BUILD_DIR}" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_SYSTEM_NAME=iOS \
        -DCMAKE_OSX_SYSROOT="${IPHONEOS_SDK}" \
        -DCMAKE_OSX_ARCHITECTURES=arm64 \
        -DCMAKE_OSX_DEPLOYMENT_TARGET="${IOS_DEPLOYMENT_TARGET}" \
        -DBUILD_SHARED_LIBS=OFF \
        -DGGML_BACKEND_DL=OFF \
        -DGGML_NATIVE=OFF \
        -DGGML_OPENMP=OFF \
        -DGGML_METAL=ON \
        -DGGML_METAL_EMBED_LIBRARY=ON \
        -DGGML_METAL_TARGET_OS=ios \
        -DGGML_BLAS=ON \
        -DGGML_BLAS_VENDOR=Apple \
        -DLLAMA_BUILD_COMMON=ON \
        -DLLAMA_BUILD_TOOLS=ON \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_SERVER=OFF \
        -DLLAMA_BUILD_APP=OFF \
        -DLLAMA_OPENSSL=OFF \
        -DLLAMA_SUBPROCESS=OFF \
        -DMTMD_VIDEO=OFF \
        -DLLAMA_BUILD_ACCORD_WORKER=ON \
        -DLLAMA_ACCORD_IOS_STATIC=ON \
        -DACCORD_WIRE_C_INCLUDE_DIR="${ACCORD_WIRE_C_INCLUDE}"

    cmake --build "${CMAKE_BUILD_DIR}" --target "${ENGINE_TARGET}" -j "${JOBS}"

    # -----------------------------------------------------------------------
    # 3. Collect and combine engine static libraries into libaccord_ios_engine.a
    # -----------------------------------------------------------------------
    echo "==> [3/5] Staging and merging engine static libraries..."
    WORKER_ARCHIVE="$(find "${CMAKE_BUILD_DIR}" -type f \( -name "lib${ENGINE_TARGET}.a" -o -name 'libaccord_*_worker.a' \) ! -path '*/CMakeFiles/*' | head -n 1 || true)"
    if [[ -z "${WORKER_ARCHIVE}" ]]; then
        echo "Error: built worker static library (lib${ENGINE_TARGET}.a / libaccord_*_worker.a) not found under ${CMAKE_BUILD_DIR}" >&2
        exit 1
    fi

    ENGINE_ARCHIVES=()
    while IFS= read -r archive_path; do
        ENGINE_ARCHIVES+=("${archive_path}")
    done < <(find "${CMAKE_BUILD_DIR}" -name '*.a' -type f ! -path '*/CMakeFiles/*' | sort)

    if [[ "${#ENGINE_ARCHIVES[@]}" -eq 0 ]]; then
        echo "Error: no static archives (.a) found under ${CMAKE_BUILD_DIR}" >&2
        exit 1
    fi

    echo "    Merging ${#ENGINE_ARCHIVES[@]} archives into libaccord_ios_engine.a:"
    for a in "${ENGINE_ARCHIVES[@]}"; do
        echo "      - ${a}"
    done
    xcrun libtool -static -o "${LIB_STAGE_DIR}/libaccord_ios_engine.a" "${ENGINE_ARCHIVES[@]}"
fi

if [[ -n "${ENGINE_LIB}" ]]; then
    echo "==> [3/5] Verifying staged static libraries..."
fi

REQUIRED_SYMBOLS=(
    _accord_ios_engine_plugin_name
    _accord_ios_engine_capabilities_json
    _accord_ios_engine_probe_json
    _accord_ios_engine_run_worker
)
DEFINED_SYMS="$(nm -gU "${LIB_STAGE_DIR}/libaccord_ios_engine.a" 2>/dev/null || true)"
for sym in "${REQUIRED_SYMBOLS[@]}"; do
    if ! grep -Eq "(^|[[:space:]])${sym}$" <<< "${DEFINED_SYMS}"; then
        echo "Error: libaccord_ios_engine.a is missing required engine-neutral C symbol '${sym}'." >&2
        exit 1
    fi
done

ls -lh "${LIB_STAGE_DIR}"

STAGE_REPO_LIBS=1
if [[ "${BUILD_DIR_SPECIFIED}" -eq 1 && "${BUILD_DIR}" != "${ACCORD_DIR}" && "${BUILD_DIR}" != "${ACCORD_DIR}/"* ]]; then
    STAGE_REPO_LIBS=0
fi

if [[ "${STAGE_REPO_LIBS}" -eq 1 ]]; then
    REPO_LIB_DIR="${SCRIPT_DIR}/build/libs"
    mkdir -p "${REPO_LIB_DIR}"
    for lib_name in libaccord_ios_agent.a libaccord_ios_engine.a; do
        src_lib="${LIB_STAGE_DIR}/${lib_name}"
        dst_lib="${REPO_LIB_DIR}/${lib_name}"
        if [[ ! "${src_lib}" -ef "${dst_lib}" ]]; then
            cp "${src_lib}" "${dst_lib}"
        fi
    done
    DISPLAY_LIB_DIR="${REPO_LIB_DIR}"
else
    DISPLAY_LIB_DIR="${LIB_STAGE_DIR}"
fi

# ---------------------------------------------------------------------------
# 4. Generate Xcode project out-of-tree and compile Accord.app
# ---------------------------------------------------------------------------
echo "==> [4/5] Generating Xcode project and compiling Accord.app..."
APP_STAGE_DIR="${BUILD_DIR}/app-stage"
DERIVED_DATA_DIR="${BUILD_DIR}/derived-data"
rm -rf "${APP_STAGE_DIR}" "${DERIVED_DATA_DIR}"
mkdir -p "${APP_STAGE_DIR}"

cp "${SCRIPT_DIR}/project.yml" "${APP_STAGE_DIR}/project.yml"
cp -R "${SCRIPT_DIR}/Sources" "${APP_STAGE_DIR}/Sources"
cp -R "${SCRIPT_DIR}/Resources" "${APP_STAGE_DIR}/Resources"

(cd "${APP_STAGE_DIR}" && xcodegen generate --spec project.yml)

xcodebuild \
    -project "${APP_STAGE_DIR}/Accord.xcodeproj" \
    -scheme Accord \
    -configuration Release \
    -sdk iphoneos \
    -arch arm64 \
    -derivedDataPath "${DERIVED_DATA_DIR}" \
    ACCORD_REPO_ROOT="${ACCORD_DIR}" \
    ACCORD_IOS_LIB_DIR="${LIB_STAGE_DIR}" \
    ACCORD_IOS_BUNDLE_ID="${ACCORD_IOS_BUNDLE_ID}" \
    CODE_SIGNING_ALLOWED=NO \
    CODE_SIGNING_REQUIRED=NO \
    CODE_SIGN_IDENTITY="" \
    DEVELOPMENT_TEAM="" \
    build

APP_BUNDLE="${DERIVED_DATA_DIR}/Build/Products/Release-iphoneos/Accord.app"
if [[ ! -d "${APP_BUNDLE}" ]]; then
    echo "Error: built app bundle not found at ${APP_BUNDLE}" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# 5. Ad-hoc sign preserving increased-memory-limit entitlement & package IPA
# ---------------------------------------------------------------------------
echo "==> [5/5] Ad-hoc signing with Accord.entitlements and packaging IPA..."
ENTITLEMENTS_SRC="${APP_STAGE_DIR}/Resources/Accord.entitlements"
ENTITLEMENTS_FILE="${BUILD_DIR}/Accord.entitlements"
# Normalize to strict Apple LF XML1 plist (AMFIUnserializeXML rejects CRLF line endings).
plutil -convert xml1 -o "${ENTITLEMENTS_FILE}" "${ENTITLEMENTS_SRC}"
plutil -lint "${ENTITLEMENTS_FILE}"
codesign --force --sign - --entitlements "${ENTITLEMENTS_FILE}" --generate-entitlement-der --timestamp=none --verbose=2 "${APP_BUNDLE}"

ENTITLEMENTS_DUMP="${BUILD_DIR}/signed-entitlements.xml"
codesign --display --entitlements - --xml "${APP_BUNDLE}" > "${ENTITLEMENTS_DUMP}"
echo "==> Verified embedded entitlements:"
cat "${ENTITLEMENTS_DUMP}"

if ! grep -q "com.apple.developer.kernel.increased-memory-limit" "${ENTITLEMENTS_DUMP}"; then
    echo "Error: signed app bundle is missing com.apple.developer.kernel.increased-memory-limit entitlement" >&2
    exit 1
fi
if grep -q "extended-virtual-addressing" "${ENTITLEMENTS_DUMP}"; then
    echo "Error: extended-virtual-addressing must NOT be present in free-account entitlements" >&2
    exit 1
fi

IPA_STAGE_DIR="${BUILD_DIR}/ipa-stage"
rm -rf "${IPA_STAGE_DIR}"
mkdir -p "${IPA_STAGE_DIR}/Payload"
cp -R "${APP_BUNDLE}" "${IPA_STAGE_DIR}/Payload/Accord.app"

OUT_IPA="${OUT_DIR}/Accord-ios-unsigned.ipa"
rm -f "${OUT_IPA}" "${OUT_IPA}.sha256"
(cd "${IPA_STAGE_DIR}" && zip -qry "${OUT_IPA}" Payload)
(cd "${OUT_DIR}" && shasum -a 256 "$(basename "${OUT_IPA}")" > "${OUT_IPA}.sha256")

echo "==> Done!"
echo "    Libs:   ${DISPLAY_LIB_DIR}"
echo "    IPA:    ${OUT_IPA}"
echo "    SHA256: $(cat "${OUT_IPA}.sha256")"
