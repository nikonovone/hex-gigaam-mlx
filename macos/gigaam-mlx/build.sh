#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(uname -m) == arm64 && $(uname) == Darwin ]] || { echo "Use a native Apple Silicon shell."; exit 1; }
bash prepare.sh "$@"
mkdir -p out
mlx=$(python3 -c 'from pathlib import Path; import mlx.core as m; print(Path(m.__file__).parent)')
clang++ -std=c++20 -O3 -DNDEBUG -dynamiclib -I"$mlx/include" giga.cpp rnnt.cpp -L"$mlx/lib" -lmlx -Wl,-rpath,@loader_path -framework Accelerate -install_name @rpath/libGigaMLX.dylib -o out/libGigaMLX.dylib
clang++ -std=c++20 check.cpp -Lout -lGigaMLX -Wl,-rpath,@executable_path -Wl,-rpath,"$mlx/lib" -o out/check
dd if=/dev/zero of=out/silence.bin bs=64000 count=1
out/check out/silence.bin
native=$PWD
cd ../..
export HEX_TEST_BUILD=1 HEX_CLT_BUILD=1
export LIBRARY_PATH="$(xcode-select -p)/usr/lib/swift/macosx:${LIBRARY_PATH:-}"
export CARGO_TARGET_DIR="$PWD/target"
cargo build --release --locked --bin hex
app="$PWD/target/Hex Test.app"

contents="$app/Contents"
mkdir -p "$contents/MacOS" "$contents/Resources"
cp target/release/hex "$contents/MacOS/hex"
if test -x target/release/scrawl-helper; then
    cp target/release/scrawl-helper "$contents/MacOS/"
    codesign --force -s - --identifier anomaly.hex.test.scrawl-helper "$contents/MacOS/scrawl-helper"
fi
cp LICENSE THIRD_PARTY_NOTICES.md "$contents/Resources/"
cp app/Info.plist "$contents/Info.plist"
plist="$contents/Info.plist"
plutil -replace CFBundleName -string 'Hex Test' "$plist"
plutil -replace CFBundleDisplayName -string 'Hex Test' "$plist"
plutil -replace CFBundleIdentifier -string anomaly.hex.test "$plist"
plutil -replace CFBundleShortVersionString -string 3.8.1 "$plist"
plutil -replace CFBundleVersion -string 30801 "$plist"
plutil -replace CFBundleURLTypes.0.CFBundleURLName -string anomaly.hex.test "$plist"
plutil -replace CFBundleURLTypes.0.CFBundleURLSchemes.0 -string hex-test "$plist"
frameworks="$app/Contents/Frameworks"
resources="$app/Contents/Resources"
lib="$mlx/lib"
mkdir -p "$frameworks"
cp "$native/out/libGigaMLX.dylib" "$lib/libmlx.dylib" "$frameworks/"
if [[ -f "$lib/libjaccl.dylib" ]]; then cp "$lib/libjaccl.dylib" "$frameworks/"; fi
cp "$lib/mlx.metallib" "$resources/mlx.metallib"
ln -sf ../Resources/mlx.metallib "$frameworks/mlx.metallib"
cp "$native/GigaAM.q8" "$resources/"
cp "$mlx"/../mlx-0.32.5.dist-info/licenses/LICENSE "$resources/MLX-LICENSE"
cp -R "$native/licenses" "$resources/"
for f in "$frameworks/"*.dylib; do codesign --force -s - "$f"; done
codesign --force --sign - --entitlements .github/release/hex.entitlements "$app"
codesign --verify --deep --strict "$app"
echo "$app"
