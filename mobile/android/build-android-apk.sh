#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ACCORD_BIN=""
ENGINE_BIN=""
ENGINE_NAME="accord-engine-llamacpp"
APP_ID="com.pokanymous.accord"
BUILD_TYPE="debug"
OUTPUT_APK=""
GRADLE_CMD=""
ANDROID_SDK_ROOT_ARG=""
EXTRA_LIBS_DIR=""
EXCLUDE_EXTRA_LIBS=()

usage() {
    cat <<EOF
Usage: $(basename "$0") --accord-bin <path> --engine-bin <path> [options]

Options:
  --accord-bin <path>          Path to arm64-v8a accord CLI binary (required)
  --engine-bin <path>          Path to arm64-v8a ACRD engine binary (required)
  --engine-name <name>         Plugin symlink name (default: accord-engine-llamacpp)
  --app-id <id>                Android applicationId (default: com.pokanymous.accord)
  --build-type <type>          debug | release (default: debug)
  --output-apk <path>          Copy built APK to this destination path
  --gradle <cmd>               Gradle executable (default: ./gradlew or gradle on PATH)
  --android-sdk-root <dir>     Android SDK root (sets ANDROID_HOME and ANDROID_SDK_ROOT)
  --extra-libs-dir <dir>       Stage extra *.so files into app/src/main/jniLibs/arm64-v8a/
  --exclude-extra-libs <name>  Basename to skip when staging --extra-libs-dir (repeatable)
  -h, --help                   Show this help
EOF
}

require_arg() {
    if [[ "$1" -lt 2 ]]; then
        echo "Error: missing value for $2" >&2
        usage
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --accord-bin)   require_arg $# "$1"; ACCORD_BIN="$2"; shift 2 ;;
        --engine-bin)   require_arg $# "$1"; ENGINE_BIN="$2"; shift 2 ;;
        --engine-name)  require_arg $# "$1"; ENGINE_NAME="$2"; shift 2 ;;
        --app-id)       require_arg $# "$1"; APP_ID="$2"; shift 2 ;;
        --build-type)   require_arg $# "$1"; BUILD_TYPE="$2"; shift 2 ;;
        --output-apk)         require_arg $# "$1"; OUTPUT_APK="$2"; shift 2 ;;
        --gradle)             require_arg $# "$1"; GRADLE_CMD="$2"; shift 2 ;;
        --android-sdk-root)   require_arg $# "$1"; ANDROID_SDK_ROOT_ARG="$2"; shift 2 ;;
        --extra-libs-dir)     require_arg $# "$1"; EXTRA_LIBS_DIR="$2"; shift 2 ;;
        --exclude-extra-libs) require_arg $# "$1"; EXCLUDE_EXTRA_LIBS+=("$2"); shift 2 ;;
        -h|--help)            usage; exit 0 ;;
        *)              echo "Unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ -z "${ACCORD_BIN}" || ! -f "${ACCORD_BIN}" ]]; then
    echo "Error: --accord-bin file not found: ${ACCORD_BIN}" >&2
    exit 1
fi
if [[ -z "${ENGINE_BIN}" || ! -f "${ENGINE_BIN}" ]]; then
    echo "Error: --engine-bin file not found: ${ENGINE_BIN}" >&2
    exit 1
fi
ENGINE_NAME_LOWER="$(printf '%s' "${ENGINE_NAME}" | tr '[:upper:]' '[:lower:]')"
if [[ ! "${ENGINE_NAME}" =~ ^accord-engine-[A-Za-z0-9._-]+$ ]] || \
   [[ "${ENGINE_NAME_LOWER}" == *.so ]] || \
   [[ "${ENGINE_NAME_LOWER}" == *.dll ]] || \
   [[ "${ENGINE_NAME_LOWER}" == *.dylib ]] || \
   [[ "${ENGINE_NAME_LOWER}" == *.pdb ]] || \
   [[ "${ENGINE_NAME_LOWER}" == *.d ]]; then
    echo "Error: invalid --engine-name '${ENGINE_NAME}' (must match ^accord-engine-[A-Za-z0-9._-]+$ and not end with .so/.dll/.dylib/.pdb/.d)" >&2
    exit 1
fi
if [[ "${BUILD_TYPE}" != "debug" && "${BUILD_TYPE}" != "release" ]]; then
    echo "Error: --build-type must be 'debug' or 'release'" >&2
    exit 1
fi
if [[ -n "${ANDROID_SDK_ROOT_ARG}" ]]; then
    if [[ ! -d "${ANDROID_SDK_ROOT_ARG}" ]]; then
        echo "Error: --android-sdk-root directory not found: ${ANDROID_SDK_ROOT_ARG}" >&2
        exit 1
    fi
    ANDROID_SDK_ROOT_RESOLVED="$(cd "${ANDROID_SDK_ROOT_ARG}" && pwd)"
    export ANDROID_HOME="${ANDROID_SDK_ROOT_RESOLVED}"
    export ANDROID_SDK_ROOT="${ANDROID_SDK_ROOT_RESOLVED}"
fi
if [[ -n "${EXTRA_LIBS_DIR}" && ! -d "${EXTRA_LIBS_DIR}" ]]; then
    echo "Error: --extra-libs-dir directory not found: ${EXTRA_LIBS_DIR}" >&2
    exit 1
fi

to_lower() {
    printf '%s' "$1" | tr '[:upper:]' '[:lower:]'
}

JNI_DIR="${SCRIPT_DIR}/app/src/main/jniLibs/arm64-v8a"
mkdir -p "${JNI_DIR}"

shopt -s nullglob
# Remove stale .so files before staging so switching between static and dynamic builds never leaks libraries.
for existing_so in "${JNI_DIR}"/*.so; do
    if [[ -f "${existing_so}" ]]; then
        rm -f "${existing_so}"
    fi
done

cp -f "${ACCORD_BIN}" "${JNI_DIR}/libaccord.so"
cp -f "${ENGINE_BIN}" "${JNI_DIR}/libaccord_engine.so"
chmod 755 "${JNI_DIR}/libaccord.so" "${JNI_DIR}/libaccord_engine.so"

echo "[stage] ${JNI_DIR}/libaccord.so ($(wc -c < "${JNI_DIR}/libaccord.so") bytes)"
echo "[stage] ${JNI_DIR}/libaccord_engine.so ($(wc -c < "${JNI_DIR}/libaccord_engine.so") bytes)"

if [[ -n "${EXTRA_LIBS_DIR}" ]]; then
    EXCLUDED_LOWER=("libaccord.so" "libaccord_engine.so")
    if [[ ${#EXCLUDE_EXTRA_LIBS[@]} -gt 0 ]]; then
        for entry in "${EXCLUDE_EXTRA_LIBS[@]}"; do
            trimmed="${entry#"${entry%%[![:space:]]*}"}"
            trimmed="${trimmed%"${trimmed##*[![:space:]]}"}"
            if [[ -n "${trimmed}" ]]; then
                base_name="$(basename "${trimmed}")"
                EXCLUDED_LOWER+=("$(to_lower "${base_name}")")
            fi
        done
    fi

    EXTRA_SO_FILES=("${EXTRA_LIBS_DIR}"/*.so)
    if [[ ${#EXTRA_SO_FILES[@]} -gt 0 ]]; then
        while IFS= read -r so_path; do
            [[ -f "${so_path}" ]] || continue
            so_name="$(basename "${so_path}")"
            so_name_lower="$(to_lower "${so_name}")"
            skip_so=0
            for excl in "${EXCLUDED_LOWER[@]}"; do
                if [[ "${so_name_lower}" == "${excl}" ]]; then
                    skip_so=1
                    break
                fi
            done
            if [[ "${skip_so}" -eq 1 ]]; then
                continue
            fi
            dst="${JNI_DIR}/${so_name}"
            cp -f "${so_path}" "${dst}"
            chmod 755 "${dst}"
            echo "[stage] ${dst} ($(wc -c < "${dst}") bytes)"
        done < <(printf '%s\n' "${EXTRA_SO_FILES[@]}" | LC_ALL=C sort)
    fi
fi
shopt -u nullglob

if [[ -z "${GRADLE_CMD}" ]]; then
    if [[ -x "${SCRIPT_DIR}/gradlew" ]]; then
        GRADLE_CMD="${SCRIPT_DIR}/gradlew"
    elif command -v gradle >/dev/null 2>&1; then
        GRADLE_CMD="$(command -v gradle)"
    else
        echo "Error: gradle not found. Install Gradle 8.11+ or pass --gradle <path>." >&2
        exit 1
    fi
fi

if [[ "${BUILD_TYPE}" == "release" ]]; then
    GRADLE_TASK=":app:assembleRelease"
else
    GRADLE_TASK=":app:assembleDebug"
fi

# Remove prior APK output for this build type so AGP zipflinger does not retain
# dead padding when swapping to a smaller native engine binary.
APK_DIR="${SCRIPT_DIR}/app/build/outputs/apk/${BUILD_TYPE}"
rm -rf "${APK_DIR}"

echo "[gradle] ${GRADLE_CMD} ${GRADLE_TASK} -PaccordEngineName=${ENGINE_NAME} -PaccordAppId=${APP_ID} --no-daemon"
(
    cd "${SCRIPT_DIR}"
    "${GRADLE_CMD}" "${GRADLE_TASK}" \
        "-PaccordEngineName=${ENGINE_NAME}" \
        "-PaccordAppId=${APP_ID}" \
        --no-daemon
)

APK_DIR="${SCRIPT_DIR}/app/build/outputs/apk/${BUILD_TYPE}"
BUILT_APK="$(ls -1t "${APK_DIR}"/*.apk 2>/dev/null | head -n 1 || true)"
if [[ -z "${BUILT_APK}" || ! -f "${BUILT_APK}" ]]; then
    echo "Error: no APK found in ${APK_DIR}" >&2
    exit 1
fi

if [[ -n "${OUTPUT_APK}" ]]; then
    mkdir -p "$(dirname "${OUTPUT_APK}")"
    cp -f "${BUILT_APK}" "${OUTPUT_APK}"
    echo "[ok] APK copied to ${OUTPUT_APK} ($(wc -c < "${OUTPUT_APK}") bytes)"
else
    echo "[ok] APK built at ${BUILT_APK} ($(wc -c < "${BUILT_APK}") bytes)"
fi
