# v4: train_a2.py continued from v3 (trainable_5999.npz = LoRA LLM + full action expert, i.e. mb21 at alpha 1) instead of
# from the base. Every array in A2_INIT_NPZ replaces the matching parameter after the base checkpoint is loaded; any
# missing key or shape/dtype mismatch stops the run before step 0. Everything else is train_a2.py unchanged.
# usage: A2_INIT_NPZ=/data/v3/trainable_5999.npz A2_EXPERT=full A2_SAVE_EVERY=1000 A2_PEAK_LR=2e-5 \
#        python train_v4.py mix_v4.json v4 4000 32       (other env as train_a2.py)
import os
import numpy as np
import openpi.training.weight_loaders as W
import train_a2

NPZ = os.environ["A2_INIT_NPZ"]
_load = W.CheckpointWeightLoader.load


def load_with_v3(self, params):
    out = _load(self, params)
    init = np.load(NPZ)
    n = 0
    for key in init.files:
        *path, leaf = key.split("/")
        d = out
        for x in path:
            d = d[x] if x in d else d[int(x)]
        want = params
        for x in path + [leaf]:
            want = want[x] if x in want else want[int(x)]
        v = init[key]
        assert v.shape == tuple(want.shape), (key, v.shape, want.shape)
        d[leaf] = v.astype(want.dtype)
        n += 1
    assert n == len(init.files) and n > 0, "v3 init: no arrays applied"
    print(f"V3_INIT applied {n} arrays from {NPZ}", flush=True)
    return out


W.CheckpointWeightLoader.load = load_with_v3
assert os.environ.get("A2_EXPERT") == "full", "v3 trained the whole action expert: A2_EXPERT=full is required"

if __name__ == "__main__":
    train_a2.run()
