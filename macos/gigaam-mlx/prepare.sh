#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source_file=GigaAM-Dev-Q8_0.gguf
source_hash=058bf20a7e3ad2184b25178aa4ec00fcaf6f7622d4563641521d0e98f6b7448b
packed_hash=b37b8e21ee58f1747dd537c8e4dcf8f94571797eee091bae769e6fa2752c5b94
fetch() {
    local file="$1" digest="$2" url="$3"
    if [[ ! -f "$file" ]]; then
        curl --fail --location --retry 2 --output "$file.part" "$url" || return 1
        echo "$digest  $file.part" | shasum -a 256 -c - || return 1
        mv "$file.part" "$file"
    fi
    echo "$digest  $file" | shasum -a 256 -c -
}
mkdir -p out
fetch out/mlx-0.32.5-mac15.whl 4d1803083d1d04092ebb0fdbc1e204bbc6c4c1ddce3732a2409b33ff3b04e26c \
    "https://files.pythonhosted.org/packages/28/1a/7c90ef75e831b9cc8ce01b8461d04b05ce9579318c77723131e1097ddfc6/mlx_metal-0.32.5-py3-none-macosx_15_0_arm64.whl"
fetch out/silero-vad-v6.2-F32.gguf 0d871a800c420fdd5d1b17a3aea4296d1c39608f0ff4a9295eb76457eb1c88e6 \
    "https://huggingface.co/handy-computer/silero-vad-v6.2-gguf/resolve/a9b2d61c20ae4ddf3644edb34969e8185a485448/silero-vad-v6.2-F32.gguf"
fetch "$source_file" "$source_hash" "https://huggingface.co/alesha-pro/GigaAM-Dev-GGUF/resolve/102584fc3d286fb9bbfdffdec223141fe8000a2f/$source_file"
if [[ "${1:-}" != --convert ]] && fetch GigaAM.q8 "$packed_hash" "https://huggingface.co/nikonovone/GigaAM-Dev-MLX-Q8/resolve/c38bb575a5b911adc4ed66717cabef9155d9f68c/GigaAM.q8"; then
    exit 0
fi
echo "Converting the verified upstream GGUF locally."
mkdir -p out/conversion
cp q8.metal out/conversion/
ln -sf "$PWD/$source_file" "out/conversion/$source_file"
dir=$PWD
(
    cd out/conversion
    for script in convert make_half pack_metal pack; do
        python3 "$dir/$script.py"
    done
    cmp weights.inc "$dir/weights.inc"
)
cp out/conversion/GigaAM.q8 GigaAM.q8.tmp
mv GigaAM.q8.tmp GigaAM.q8
