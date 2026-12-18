#!/usr/bin/env bash
# Fetches the pinned ONNX Runtime (Linux x64) and WebGPU plugin EP into DEST
# (default: this repo's root). Keep the list in sync with yojin_build::LINUX_LIBRARIES.
# Each component's license and third-party notices go to DEST/runtime-licenses/<library>/.
set -euo pipefail

DEST="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
ORT_VERSION="1.24.4"
WEBGPU_EP_VERSION="0.5.0"

mkdir -p "$DEST"
ROOT="$(cd "$DEST" && pwd)"
LICENSES="$ROOT/runtime-licenses"
rm -rf "$LICENSES"
mkdir -p "$LICENSES"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "ONNX Runtime (Linux x64) $ORT_VERSION"
ORT_TGZ="$TMP/ort.tgz"
curl -fsSL -o "$ORT_TGZ" "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz"
tar -xzf "$ORT_TGZ" -C "$TMP"
ORT_DIR="$TMP/onnxruntime-linux-x64-${ORT_VERSION}"
cp -f "$ORT_DIR/lib/libonnxruntime.so.${ORT_VERSION}" "$ROOT/libonnxruntime.so"
mkdir -p "$LICENSES/onnxruntime"
cp -f "$ORT_DIR/LICENSE" "$ORT_DIR/ThirdPartyNotices.txt" "$LICENSES/onnxruntime/"

echo "ONNX Runtime WebGPU EP $WEBGPU_EP_VERSION"
WHEEL_URL="$(python3 - <<PY
import json, urllib.request
data = json.load(urllib.request.urlopen("https://pypi.org/pypi/onnxruntime-ep-webgpu/${WEBGPU_EP_VERSION}/json"))
for u in data["urls"]:
    if "manylinux" in u["filename"] and "x86_64" in u["filename"] and u["filename"].endswith(".whl"):
        print(u["url"])
        break
PY
)"
if [ -z "$WHEEL_URL" ]; then
    echo "no manylinux x86_64 wheel for onnxruntime-ep-webgpu $WEBGPU_EP_VERSION" >&2
    exit 1
fi
WHEEL="$TMP/webgpu.whl"
curl -fsSL -o "$WHEEL" "$WHEEL_URL"
python3 -m zipfile -e "$WHEEL" "$TMP/webgpu"
cp -f "$TMP/webgpu/onnxruntime_ep_webgpu/libonnxruntime_providers_webgpu.so" "$ROOT/libonnxruntime_providers_webgpu.so"
mkdir -p "$LICENSES/onnxruntime_providers_webgpu"
cp -f "$TMP"/webgpu/onnxruntime_ep_webgpu-*.dist-info/licenses/* "$LICENSES/onnxruntime_providers_webgpu/"

echo "Done: libonnxruntime.so, libonnxruntime_providers_webgpu.so; licenses in $LICENSES"
