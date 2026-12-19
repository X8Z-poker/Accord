#!/usr/bin/env bash
# One-command build & optional plugin bootstrap for Accord (Linux / macOS).
#
# By default, builds only Accord (`accord`, MIT license) into `./dist/`.
# Pass `--plugin <llamacpp|strata>`, `--plugin-repo <url>`, or `--plugin-dir <path>`
# to also fetch or build an external ACRD engine plugin.
#
# If `cargo` is missing, offers to install an isolated temporary Rust toolchain
# into `./.accord-toolchain/` (`--no-modify-path`, zero OS PATH changes).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PLUGIN_CHOICE=""
PLUGIN_NAME=""
PLUGIN_REPO="${ACCORD_PLUGIN_REPO:-}"
PLUGIN_REF="${ACCORD_PLUGIN_REF:-}"
PLUGIN_DIR=""
OUT_DIR="${REPO_ROOT}/dist"
TOOLCHAIN_DIR="${REPO_ROOT}/.accord-toolchain"

ACCORD_ONLY=0
INSTALL_RUST=0
CLEAN_TOOLCHAIN=0
ASSUME_YES=0

usage() {
  cat <<'EOF'
Usage: ./scripts/bootstrap.sh [options]

By default, builds only Accord (`accord`, MIT license) into ./dist/.
Pass --plugin <name>, --plugin-repo <url>, or --plugin-dir <path> to fetch or
build an external ACRD engine plugin as well.

Options:
  --plugin <name>        Explicit MIT plugin preset: llamacpp | strata
                           llamacpp -> https://github.com/X8Z-poker/accord-engine-llamacpp.git
                           strata   -> https://github.com/X8Z-poker/accord-engine-strata.git
  --plugin-repo <url>    External plugin Git URL (or env ACCORD_PLUGIN_REPO)
  --plugin-ref <ref>     Optional branch/tag/commit for the plugin repo
  --plugin-dir <path>    Use an existing local plugin checkout (offline)
  --out-dir <path>       Output directory (default: ./dist)
  --accord-only          Build only Accord (`accord`), skip external plugin (default)
  --install-rust         Download isolated Rust into ./.accord-toolchain without prompting
  --clean-toolchain      Remove ./.accord-toolchain after build finishes
  --yes                  Accept prompts non-interactively
  -h, --help             Show this help
EOF
}

require_arg() {
  if [[ "$2" -lt 2 ]]; then
    echo "Missing value for $1" >&2
    usage >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --plugin) require_arg "$1" $#; PLUGIN_CHOICE="$(printf '%s' "$2" | tr '[:upper:]' '[:lower:]')"; shift 2 ;;
    --plugin-repo) require_arg "$1" $#; PLUGIN_REPO="$2"; shift 2 ;;
    --plugin-ref) require_arg "$1" $#; PLUGIN_REF="$2"; shift 2 ;;
    --plugin-dir) require_arg "$1" $#; PLUGIN_DIR="$2"; shift 2 ;;
    --out-dir) require_arg "$1" $#; OUT_DIR="$2"; shift 2 ;;
    --accord-only) ACCORD_ONLY=1; shift ;;
    --install-rust) INSTALL_RUST=1; shift ;;
    --clean-toolchain) CLEAN_TOOLCHAIN=1; shift ;;
    --yes|--accept-plugin-license) ASSUME_YES=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -n "$PLUGIN_CHOICE" ]]; then
  case "$PLUGIN_CHOICE" in
    llamacpp)
      PLUGIN_REPO="https://github.com/X8Z-poker/accord-engine-llamacpp.git"
      PLUGIN_NAME="accord-engine-llamacpp"
      ;;
    strata)
      PLUGIN_REPO="https://github.com/X8Z-poker/accord-engine-strata.git"
      PLUGIN_NAME="accord-engine-strata"
      ;;
    *)
      echo "Unknown --plugin preset '${PLUGIN_CHOICE}' (expected: llamacpp, strata)" >&2
      exit 2
      ;;
  esac
fi

BUILD_PLUGIN=0
if [[ "$ACCORD_ONLY" -ne 1 && ( -n "$PLUGIN_REPO" || -n "$PLUGIN_DIR" ) ]]; then
  BUILD_PLUGIN=1
fi

confirm() {
  local prompt="$1"
  if [[ "$ASSUME_YES" -eq 1 ]]; then
    return 0
  fi
  local ans=""
  read -r -p "${prompt} [y/N] " ans
  [[ "$ans" =~ ^[Yy]([Ee][Ss])?$ ]]
}

ensure_cargo() {
  if command -v cargo >/dev/null 2>&1; then
    return 0
  fi
  if [[ -x "${TOOLCHAIN_DIR}/cargo/bin/cargo" ]]; then
    export RUSTUP_HOME="${TOOLCHAIN_DIR}/rustup"
    export CARGO_HOME="${TOOLCHAIN_DIR}/cargo"
    export PATH="${TOOLCHAIN_DIR}/cargo/bin:${PATH}"
    return 0
  fi
  if [[ -x "${HOME}/.cargo/bin/cargo" ]]; then
    export PATH="${HOME}/.cargo/bin:${PATH}"
    return 0
  fi

  echo ""
  echo "Rust (cargo) was not found on PATH."
  echo "An isolated temporary toolchain can be installed into: ${TOOLCHAIN_DIR}"
  echo "It will NOT modify your shell profile or PATH, and you can delete the folder anytime."
  if [[ "$INSTALL_RUST" -ne 1 ]]; then
    if ! confirm "Download isolated Rust toolchain via official https://sh.rustup.rs ?"; then
      echo "Rust toolchain is required to build from source (https://rustup.rs/)." >&2
      exit 1
    fi
  fi

  mkdir -p "${TOOLCHAIN_DIR}"
  export RUSTUP_HOME="${TOOLCHAIN_DIR}/rustup"
  export CARGO_HOME="${TOOLCHAIN_DIR}/cargo"
  if command -v curl >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain stable
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain stable
  else
    echo "Neither curl nor wget was found to download rustup." >&2
    exit 1
  fi
  export PATH="${TOOLCHAIN_DIR}/cargo/bin:${PATH}"
}

ensure_cargo
echo "Using cargo: $(cargo --version)"

# Avoid inherited sccache wrappers breaking local builds
export RUSTC_WRAPPER=""

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

TOTAL_STEPS=1
if [[ "$BUILD_PLUGIN" -eq 1 ]]; then
  TOTAL_STEPS=2
fi

resolve_cargo_target_dir() {
  local workdir="$1"
  local raw="${CARGO_TARGET_DIR:-}"
  if [[ -z "$raw" ]]; then
    printf '%s/target\n' "${workdir}"
  elif [[ "$raw" == /* || "$raw" =~ ^[A-Za-z]:[/\\] ]]; then
    printf '%s\n' "${raw}"
  else
    printf '%s/%s\n' "${workdir}" "${raw}"
  fi
}

echo ""
echo "==> [1/${TOTAL_STEPS}] Building Accord (accord, MIT)..."
(
  cd "${REPO_ROOT}"
  cargo build --release --locked --bin accord
  TARGET_DIR="$(resolve_cargo_target_dir "${REPO_ROOT}")"
  cp -f "${TARGET_DIR}/release/accord" "${OUT_DIR}/accord"
)

if [[ "$BUILD_PLUGIN" -eq 1 ]]; then
  if [[ -n "$PLUGIN_DIR" ]]; then
    SOURCE_LABEL="$(cd "$PLUGIN_DIR" && pwd)"
  else
    SOURCE_LABEL="${PLUGIN_REPO}"
  fi
  if [[ -z "$PLUGIN_NAME" ]]; then
    LEAF="$(basename "${SOURCE_LABEL%/}")"
    PLUGIN_NAME="${LEAF%.git}"
  fi
  if [[ -z "$PLUGIN_NAME" || ! "$PLUGIN_NAME" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "Could not derive a safe plugin name from '${SOURCE_LABEL}'." >&2
    exit 1
  fi
  PLUGIN_SRC_DIR="${REPO_ROOT}/plugins_src/${PLUGIN_NAME}"

  echo ""
  echo "==> [2/2] External Engine Plugin (${PLUGIN_NAME})"
  echo "  Source  : ${SOURCE_LABEL}"
  echo "  License : Separate repository (review its LICENSE before distributing)"

  if confirm "Fetch/prepare this external plugin into ${PLUGIN_SRC_DIR}?"; then
    BUILD_DIR=""
    if [[ -n "$PLUGIN_DIR" ]]; then
      BUILD_DIR="$(cd "$PLUGIN_DIR" && pwd)"
    else
      if [[ "$PLUGIN_REPO" == *"/OWNER/"* ]]; then
        echo "Plugin repo URL is still a placeholder. Pass --plugin <llamacpp|strata> or --plugin-repo <git-url>." >&2
        exit 1
      fi
      if ! command -v git >/dev/null 2>&1; then
        echo "git was not found on PATH. Install git or pass --plugin-dir <local-path>." >&2
        exit 1
      fi
      if [[ -d "${PLUGIN_SRC_DIR}/.git" ]]; then
        echo "Updating existing checkout in ${PLUGIN_SRC_DIR}..."
        if [[ -n "$PLUGIN_REF" ]]; then
          git -C "${PLUGIN_SRC_DIR}" fetch --depth 1 origin "${PLUGIN_REF}" || git -C "${PLUGIN_SRC_DIR}" fetch origin
          git -C "${PLUGIN_SRC_DIR}" checkout --detach "${PLUGIN_REF}"
        else
          git -C "${PLUGIN_SRC_DIR}" fetch --depth 1 origin
          git -C "${PLUGIN_SRC_DIR}" pull --ff-only
        fi
      else
        mkdir -p "$(dirname "${PLUGIN_SRC_DIR}")"
        if [[ -n "$PLUGIN_REF" ]]; then
          if ! git clone --depth 1 --branch "${PLUGIN_REF}" "${PLUGIN_REPO}" "${PLUGIN_SRC_DIR}"; then
            rm -rf "${PLUGIN_SRC_DIR}"
            git clone "${PLUGIN_REPO}" "${PLUGIN_SRC_DIR}"
            git -C "${PLUGIN_SRC_DIR}" checkout --detach "${PLUGIN_REF}"
          fi
        else
          git clone --depth 1 "${PLUGIN_REPO}" "${PLUGIN_SRC_DIR}"
        fi
      fi
      BUILD_DIR="${PLUGIN_SRC_DIR}"
    fi

    if [[ -f "${BUILD_DIR}/Cargo.toml" ]]; then
      # Run cargo from inside the plugin repo so its `.cargo/config.toml` applies.
      (
        cd "${BUILD_DIR}"
        cargo build --release --locked --bin "${PLUGIN_NAME}"
        TARGET_DIR="$(resolve_cargo_target_dir "${BUILD_DIR}")"
        cp -f "${TARGET_DIR}/release/${PLUGIN_NAME}" "${OUT_DIR}/${PLUGIN_NAME}"
        for doc in LICENSE LICENSE.md NOTICE ACCORD_PLUGIN_README.md ACCORD_PLUGIN_README.ja.md; do
          if [[ -f "${BUILD_DIR}/${doc}" ]]; then
            cp -f "${BUILD_DIR}/${doc}" "${OUT_DIR}/${PLUGIN_NAME}_${doc}"
          fi
        done
      )
    else
      echo "Plugin repository is ready at: ${BUILD_DIR}"
      echo "This plugin does not use Cargo. Follow its build instructions (e.g. ACCORD_PLUGIN_README.md or README.md) and register the built binary with:"
      echo "  ${OUT_DIR}/accord plugin add <path-to-${PLUGIN_NAME}>"
    fi
  else
    echo "Skipped external plugin step."
  fi
fi

if [[ "$CLEAN_TOOLCHAIN" -eq 1 && -d "${TOOLCHAIN_DIR}" ]]; then
  echo "Removing temporary toolchain ${TOOLCHAIN_DIR}..."
  rm -rf "${TOOLCHAIN_DIR}"
fi

echo ""
echo "==> Verification"
"${OUT_DIR}/accord" --version
"${OUT_DIR}/accord" doctor || true

echo ""
echo "Ready! Accord binary is in: ${OUT_DIR}"
if [[ "$BUILD_PLUGIN" -ne 1 ]]; then
  echo "To add an MIT-licensed inference engine plugin, install a release or pass --plugin:"
  echo "  - accord-engine-llamacpp : https://github.com/X8Z-poker/accord-engine-llamacpp"
  echo "  - accord-engine-strata   : https://github.com/X8Z-poker/accord-engine-strata"
  echo "Then register it with: ${OUT_DIR}/accord plugin add <path-to-plugin>"
fi
echo "Next steps: ${OUT_DIR}/accord setup   # GPU Host: ${OUT_DIR}/accord link open | CPU worker: ${OUT_DIR}/accord link into <HOST_IP>:30551 <PAIRCODE>"
