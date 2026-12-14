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
fetch "$source_file" "$source_hash" "https://huggingface.co/alesha-pro/GigaAM-Dev-GGUF/resolve/102584fc3d286fb9bbfdffdec223141fe8000a2f/$source_file"
if [[ "${1:-}" != --convert ]] && fetch GigaAM.q8 "$packed_hash" "https://huggingface.co/nikonovone/GigaAM-Dev-MLX-Q8/resolve/main/GigaAM.q8"; then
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
