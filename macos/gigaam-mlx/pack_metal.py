"""Reorder GGUF Q8_0 blocks without rounding or requantization."""

import gguf
import mlx.core as m
import numpy as np
from pathlib import Path

root = Path.cwd()


def pack(t):
    n, k = map(int, t.shape[::-1])
    blocks = t.data.reshape(n, k // 32, 34)
    s = blocks[:, :, :2].copy().view("<f2").reshape(n, -1).T.copy()
    # [K block, N tile, K lane, N pair, K subtile, paired output]
    v = blocks[:, :, 2:].view("i1").reshape(n // 8, 4, 2, k // 32, 4, 8)
    q = v.transpose(3, 0, 5, 1, 4, 2).copy().reshape(k // 32, n // 8, 32, 8)
    restored = (
        q.reshape(k // 32, n // 8, 8, 4, 4, 2)
        .transpose(1, 3, 5, 0, 4, 2)
        .reshape(n, k // 32, 32)
    )
    assert np.array_equal(restored, blocks[:, :, 2:].view("i1"))
    return m.array(q), m.array(s)


if __name__ == "__main__":
    weights = m.load(str(root / "MLX/half.safetensors"))
    count = 0
    for t in gguf.GGUFReader(root / "GigaAM-Dev-Q8_0.gguf").tensors:
        if t.tensor_type.name == "Q8_0" and t.name.startswith("enc.stages."):
            prefix = t.name.removesuffix("weight")
            q, s = pack(t)
            assert np.array_equal(
                gguf.dequantize(t.data, t.tensor_type).astype("f2"),
                np.asarray(weights.pop(t.name)),
            )
            weights[prefix + "q8"] = q
            weights[prefix + "scale"] = s
            if prefix + "bias" not in weights:
                weights[prefix + "bias"] = m.zeros((s.shape[1],), dtype=m.float16)
            count += 1
    print(count)
    m.save_safetensors(str(root / "MLX/metal.safetensors"), weights)
