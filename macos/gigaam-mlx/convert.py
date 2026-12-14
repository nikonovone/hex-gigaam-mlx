from pathlib import Path
import json, gguf, mlx.core as mx, numpy as np

src = Path("GigaAM-Dev-Q8_0.gguf")
r = gguf.GGUFReader(src)
out = Path("MLX")
out.mkdir(exist_ok=True)
weights = {}
for t in r.tensors:
    a = gguf.dequantize(t.data, t.tensor_type)
    if a.ndim == 4:
        a = a.transpose(0, 2, 3, 1)
    if a.ndim == 3 and "conv" in t.name:
        a = a.transpose(0, 2, 1)
    weights[t.name] = mx.array(np.ascontiguousarray(a))
config = {k: v.contents() for k, v in r.fields.items()}
config["layout"] = (
    "MLX convolution weights O(H)WI. Original tensor names. Q8_0 dequantized to float32."
)
(out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))
mx.save_safetensors(str(out / "model.safetensors"), weights)
loaded = mx.load(str(out / "model.safetensors"))
assert weights.keys() == loaded.keys()
assert all(mx.array_equal(x, loaded[k]).item() for k, x in weights.items())
print(mx.default_device(), len(loaded), sum(t.size for t in loaded.values()))
