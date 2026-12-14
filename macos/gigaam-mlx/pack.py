"""Generate aligned, read-only MLX views and matching C++ metadata."""

from pathlib import Path
import numpy as np
import mlx.core as mx
import json

base = Path.cwd()
cfg = json.loads((base / "MLX/config.json").read_text())
w = mx.load(str(base / "MLX/metal.safetensors"))
mx.eval(w)
inputs = np.asarray(w.pop("pred.embed.weight")) @ np.asarray(w.pop("pred.lstm.0.Wx")).T
inputs[-1] = 0
inputs += np.asarray(w.pop("pred.lstm.0.bias"))
w["pred.inputs"] = inputs
rows = []
with (base / "GigaAM.q8.tmp").open("wb") as f:
    for name in sorted(w):
        a = np.ascontiguousarray(w[name])
        f.write(bytes(-f.tell() % 64))
        dt = {"float32": "float32", "float16": "float16", "int8": "int8"}[str(a.dtype)]
        shape = ",".join(map(str, a.shape))
        rows.append(f'{{"{name}",{f.tell()},{a.nbytes},mx::{dt},{{{shape}}}}},')
        f.write(a.tobytes())
    f.write(bytes(-f.tell() % 16384))
    size = f.tell()
(base / "GigaAM.q8.tmp").replace(base / "GigaAM.q8")
with (base / "weights.inc").open("w") as f:
    print("constexpr int bytes=", size, ";", file=f)
    print("const Entry metadata[]={", *rows, "};", sep="\n", file=f)
    print("const char* tokens[] = {", file=f)
    for t in cfg["tokenizer.ggml.tokens"]:
        print(json.dumps(t.replace("▁", " "), ensure_ascii=False) + ",", file=f)
    print("};", file=f)
    c = "stt.gigaam.encoder."
    print("const float scales[][12]={", file=f)
    for i in range(3):
        print(
            "{"
            + ",".join(str(v) + "f" for v in cfg[c + f"stage_{i}.residual_scales"])
            + "},",
            file=f,
        )
    print("};", file=f)
    print(
        "const float factors[]={"
        + ",".join(str(v) + "f" for v in cfg[c + "stage_input_scales"])
        + "};",
        file=f,
    )
    print(
        "constexpr float epsilon=",
        cfg[c + "out_norm.eps"],
        "f, norm_scale=",
        cfg[c + "out_norm.scale"],
        "f;",
        sep="",
        file=f,
    )
    print(
        'const char* shader=R"MSL(' + (base / "q8.metal").read_text() + ')MSL";', file=f
    )
print(len(rows), size)
