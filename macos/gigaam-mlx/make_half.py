import mlx.core as m
from pathlib import Path

w = m.load("MLX/model.safetensors")
for k, v in w.items():
    if k.startswith("enc.stages."):
        w[k] = v.astype(m.float16)
m.save_safetensors("MLX/half.safetensors", w)
