#!/usr/bin/env bash
set -euo pipefail

# Build the standalone ImmersiveVR OpenXR Android APK (arm64-v8a) for Quest / PICO / Android XR.
# Usage:
#   ./scripts/build_android_apk.sh [debug|release]
# On NixOS:
#   nix develop .#android -c ./scripts/build_android_apk.sh release

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROFILE="${1:-release}"

if [ "$PROFILE" = "debug" ]; then
    CARGO_FLAGS=()
    GRADLE_TASK="assembleDebug"
    APK_OUT="$ROOT/android/app/build/outputs/apk/debug/app-debug.apk"
else
    CARGO_FLAGS=(--release)
    GRADLE_TASK="assembleRelease"
    APK_OUT="$ROOT/android/app/build/outputs/apk/release/app-release.apk"
fi

echo "==> [1/2] Building libivr_android.so (arm64-v8a, $PROFILE) via cargo-ndk..."
cd "$ROOT"
# If the repo's pinned rust-toolchain lacks aarch64-linux-android, fall back to a toolchain that has it.
if command -v rustup >/dev/null 2>&1; then
    if ! rustup target list --installed 2>/dev/null | grep -q '^aarch64-linux-android$'; then
        if rustup target list --toolchain stable --installed 2>/dev/null | grep -q '^aarch64-linux-android$'; then
            export RUSTUP_TOOLCHAIN=stable
        fi
    fi
fi
mkdir -p "$ROOT/android/app/src/main/jniLibs"
cargo ndk \
    -t arm64-v8a \
    --platform 29 \
    -o "$ROOT/android/app/src/main/jniLibs" \
    build -p ivr-android "${CARGO_FLAGS[@]}"

echo "==> [2/2] Packaging APK via Gradle ($GRADLE_TASK)..."
cd "$ROOT/android"
./gradlew "$GRADLE_TASK"

echo ""
echo "==> Done! APK built at:"
echo "    $APK_OUT"
echo "    Install with: adb install -r \"$APK_OUT\""
