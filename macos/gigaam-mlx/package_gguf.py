"""Store only the GGUF bytes not already in GigaAM.q8. See src/gigaam_setup.rs."""

import re
import struct
from pathlib import Path

import gguf

source = Path("GigaAM-Dev-Q8_0.gguf")
offsets = {
    name: int(offset)
    for name, offset in re.findall(r'\{"([^"]+)",(\d+),', Path("weights.inc").read_text())
}
matrices = sorted(
    (
        t
        for t in gguf.GGUFReader(source).tensors
        if t.tensor_type.name == "Q8_0" and t.name.startswith("enc.stages.")
    ),
    key=lambda t: t.data_offset,
)
if len(matrices) != 133:
    raise ValueError("Unexpected GigaAM model layout")

with source.open("rb") as src, Path("out/GigaAM.delta").open("wb") as out:
    for t in matrices:
        # Little endian u32 fields, then the gap since the last Q8 matrix.
        columns, rows = map(int, t.shape)
        name = t.name.removesuffix("weight")
        gap = int(t.data_offset) - src.tell()
        fields = gap, rows, columns // 32, offsets[name + "q8"], offsets[name + "scale"]
        out.write(struct.pack("<5I", *fields))
        out.write(src.read(gap))
        src.seek(int(t.n_bytes), 1)
    out.write(src.read())
