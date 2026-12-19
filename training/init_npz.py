"""10/12 r2 train init: msoup05 as the starting point of a rank-16 LoRA run (train_v4.py needs an npz with the v3 keys).
With A2_CKPT = msoup05/0 (v3+v4 soup already merged into the weights), the init npz must add nothing: lora_b = 0 (so
A@B = 0), lora_a = v3's (any non-zero start), every other array = the msoup05 value = 0.5*v3 + 0.5*v4.
usage: python init_npz.py <v3.npz> <v4.npz> <out.npz>"""
import sys

import numpy as np

a, b, out = np.load(sys.argv[1]), np.load(sys.argv[2]), sys.argv[3]
assert sorted(a.files) == sorted(b.files)
res = {}
for k in a.files:
    if k.endswith("lora_b"):
        res[k] = np.zeros_like(a[k])
    elif k.endswith("lora_a"):
        res[k] = a[k]
    else:
        res[k] = 0.5 * a[k] + 0.5 * b[k]
assert any(k.endswith("lora_b") for k in res) and all(not res[k].any() for k in res if k.endswith("lora_b"))
np.savez(out, **res)
print("init npz", len(res), "arrays ->", out, flush=True)
