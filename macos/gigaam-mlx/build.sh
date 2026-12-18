#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(uname -m) == arm64 && $(uname) == Darwin ]] || { echo "Use a native Apple Silicon shell."; exit 1; }
bash prepare.sh "$@"
python3 package_gguf.py
unzip -qo out/mlx-0.32.5-mac15.whl -d out/mac15
mlx="$PWD/out/mac15/mlx"
clang++ -mmacosx-version-min=15.0 -std=c++20 -O3 -DNDEBUG -dynamiclib -I"$mlx/include" giga.cpp rnnt.cpp -L"$mlx/lib" -lmlx -Wl,-rpath,@loader_path -framework Accelerate -install_name @rpath/libGigaMLX.dylib -o out/libGigaMLX.dylib
clang++ -mmacosx-version-min=15.0 -std=c++20 check.cpp -Lout -lGigaMLX -Wl,-rpath,@executable_path -Wl,-rpath,"$mlx/lib" -o out/check
dd if=/dev/zero of=out/silence.bin bs=64000 count=1
out/check out/silence.bin
native=$PWD
cd ../..
unset HEX_TEST_BUILD HEX_BUILD_CHANNEL
export HEX_GIGAAM_BUILD=1 HEX_LOCAL_BUILD=1 HEX_CLT_BUILD=1 HEX_VERSION=3.8.1-mlx.1
export LIBRARY_PATH="$(xcode-select -p)/usr/lib/swift/macosx:${LIBRARY_PATH:-}"
export CARGO_TARGET_DIR="$PWD/target"
export MACOSX_DEPLOYMENT_TARGET=15.0
export SCRAWL_HELPER_PLIST="$PWD/packaging/macos/scrawl-helper-Info.plist"
cargo build --release --locked --bin hex
work=$(mktemp -d "$CARGO_TARGET_DIR/hex-package.XXXXXX")
trap 'rm -rf "$work"' EXIT
stage="$work/image"
app="$stage/Hex.app"

contents="$app/Contents"
mkdir -p "$contents/MacOS" "$contents/Resources"
cp target/release/hex "$contents/MacOS/hex"
cp target/release/scrawl-helper "$contents/MacOS/"
codesign --force -s - --identifier io.github.nikonovone.hex.scrawl-helper "$contents/MacOS/scrawl-helper"
cp LICENSE THIRD_PARTY_NOTICES.md "$contents/Resources/"
cp app/Info.plist "$contents/Info.plist"
plist="$contents/Info.plist"
plutil -replace CFBundleName -string 'Hex' "$plist"
plutil -replace CFBundleDisplayName -string 'Hex' "$plist"
plutil -replace CFBundleIdentifier -string io.github.nikonovone.hex "$plist"
plutil -replace CFBundleShortVersionString -string 3.8.1 "$plist"
plutil -replace CFBundleVersion -string 30803 "$plist"
plutil -replace NSCameraUsageDescription -string "Hex mirrors and records a cabled iPhone's screen for a capture." "$plist"
plutil -replace CFBundleURLTypes.0.CFBundleURLName -string io.github.nikonovone.hex "$plist"
plutil -replace CFBundleURLTypes.0.CFBundleURLSchemes.0 -string hex-mlx "$plist"
frameworks="$app/Contents/Frameworks"
resources="$app/Contents/Resources"
lib="$mlx/lib"
mkdir -p "$frameworks"
cp "$native/out/libGigaMLX.dylib" "$lib/libmlx.dylib" "$frameworks/"
if [[ -f "$lib/libjaccl.dylib" ]]; then cp "$lib/libjaccl.dylib" "$frameworks/"; fi
cp "$lib/mlx.metallib" "$resources/mlx.metallib"
ln -sf ../Resources/mlx.metallib "$frameworks/mlx.metallib"
cp "$native/GigaAM.q8" "$native/out/GigaAM.delta" "$native/out/silero-vad-v6.2-F32.gguf" "$resources/"
# Build the icon from the repository artwork with Command Line Tools alone.
icons="$work/AppIcon.iconset"
mkdir "$icons"
for n in 16 32 128 256 512; do
    for scale in 1 2; do
        suffix=""
        if [[ $scale == 2 ]]; then suffix=@2x; fi
        size=$((n * scale))
        sips -z "$size" "$size" site/scripts/og/hex-icon.png --out "$icons/icon_${n}x${n}${suffix}.png" >/dev/null
    done
done
iconutil -c icns "$icons" -o "$resources/AppIcon.icns"
plutil -remove CFBundleIconName "$plist"
cp "$mlx"/../mlx_metal-0.32.5.dist-info/licenses/LICENSE "$resources/MLX-LICENSE"
cp -R "$native/licenses" "$resources/"
for f in "$frameworks/"*.dylib; do codesign --force -s - "$f"; done
codesign --force --sign - --entitlements .github/release/hex.entitlements "$app"
bash "$native/test-install.sh" "$app"
ln -s /Applications "$stage/Applications"
cp packaging/macos/dmg/background.tiff "$stage/.background.tiff"
cp packaging/macos/dmg/DS_Store "$stage/.DS_Store"
# Finder resolves the background alias using the original volume name.
dmg="Hex-${HEX_VERSION}-arm64.dmg"
hdiutil create -quiet -fs APFS -format UDZO -volname Hex -srcfolder "$stage" "$work/$dmg"
hdiutil verify -quiet "$work/$dmg"
mv "$work/$dmg" "target/$dmg"
(cd target && shasum -a 256 "$dmg" > "$dmg.sha256")
echo "$PWD/target/$dmg"
