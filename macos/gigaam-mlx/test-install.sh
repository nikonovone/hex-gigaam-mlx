#!/bin/bash
# Smoke test the signed bundle without touching any installed Hex profile.
set -euo pipefail
app=$(cd "${1:?Pass the path to Hex.app}" && pwd)
cli="$app/Contents/MacOS/hex"
codesign --verify --deep --strict "$app"
test -x "$app/Contents/MacOS/scrawl-helper"
plist="$app/Contents/Info.plist"
test "$(plutil -extract CFBundleDisplayName raw "$plist")" = Hex
test "$(plutil -extract CFBundleIdentifier raw "$plist")" = io.github.nikonovone.hex
test "$(plutil -extract CFBundleURLTypes.0.CFBundleURLSchemes.0 raw "$plist")" = hex-mlx
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export HEX_APPLICATION_SUPPORT_DIR="$tmp/profile"
"$cli" setup-gigaam
cd "$HEX_APPLICATION_SUPPORT_DIR"
test -f onboarding-pending
test ! -f onboarding-complete
echo "058bf20a7e3ad2184b25178aa4ec00fcaf6f7622d4563641521d0e98f6b7448b  models/custom/058bf20a7e3ad218.gguf" | shasum -a 256 -c -
echo "0d871a800c420fdd5d1b17a3aea4296d1c39608f0ff4a9295eb76457eb1c88e6  models/silero-vad-v6.2-F32.gguf" | shasum -a 256 -c -
python3 - <<'PY'
import json
from pathlib import Path
path = Path("settings.json")
s = json.loads(path.read_text())
assert s["transcription"] == {"language": "ru", "model": "custom-058bf20a7e3ad218"}
assert s["labs"]["gigaam_mlx"] is True
assert s["dictation_hotkey"]["keys"] == [{"modifier": "command", "side": "right"}]
s["labs"]["gigaam_mlx"] = False
path.write_text(json.dumps(s))
PY
cp settings.json "$tmp/before"
"$cli" setup-gigaam
cmp settings.json "$tmp/before"
echo "Verified clean install and preserved preferences"
