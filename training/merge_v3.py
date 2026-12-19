"""2/12 merge_v3 (copy of merge_save.py for the v3 full-expert npz: no LoRA pairs, every array is base -> trained by alpha).
Bakes the LoRA into a standalone pi05_droid_jointpos checkpoint (bf16 params + the base assets), so a
submission image serves it with positronic's stock openpi path (no merge at runtime, same GPU footprint as the base).
Same merge rule as serve_lora.py: W = base + alpha * (A @ B) for LoRA pairs; other trained arrays base -> trained by alpha.
usage (openpi venv, CPU only): JAX_PLATFORMS=cpu python merge_save.py <base_dir> <npz> <alpha> <out_dir> [--check]
  --check: merge in RAM and verify, write nothing."""
import pathlib, shutil, sys
import jax.numpy as jnp, numpy as np, orbax.checkpoint as ocp
from openpi.models import model as _model

base, npz, alpha, out = pathlib.Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]), pathlib.Path(sys.argv[4])
params = _model.restore_params(base / "params", restore_type=np.ndarray, dtype=jnp.bfloat16)
trained = np.load(npz)
n_lora = n_other = 0
for key in trained.files:
    *path, leaf = key.split("/")
    d = params
    for x in path:
        d = d[x]
    if leaf.endswith("lora_b"):
        continue
    if leaf.endswith("lora_a"):
        w = "w" if leaf == "lora_a" else leaf[: -len("_lora_a")]
        A = trained[key].astype(np.float32); B = trained[key[:-1] + "b"].astype(np.float32)
        delta = np.matmul(A, B)
        assert d[w].shape == delta.shape, (key, d[w].shape, delta.shape)
        d[w] = (d[w].astype(np.float32) + alpha * delta).astype(d[w].dtype); n_lora += 1
    else:
        assert d[leaf].shape == trained[key].shape, (key, d[leaf].shape, trained[key].shape)
        d[leaf] = ((1 - alpha) * d[leaf].astype(np.float32) + alpha * trained[key].astype(np.float32)).astype(d[leaf].dtype)
        n_other += 1
assert 2 * n_lora + n_other == len(trained.files) and n_other > 0, (n_lora, n_other, len(trained.files))  # v3 npz 3000: 5 LoRA pairs + 19 full arrays, every key used
print(f"merged alpha={alpha}: {n_lora} LoRA pairs, {n_other} interpolated arrays", flush=True)
if "--check" in sys.argv:
    sys.exit(0)
free = shutil.disk_usage(out.parent).free / 2**30
need = float(__import__("os").environ.get("A2_MERGE_MIN_FREE", "21"))  # 6.2 GB + 15 reserve
assert free >= need, f"only {free:.1f} GB free (need {need})"
out.mkdir(parents=True)
with ocp.PyTreeCheckpointer() as ck:
    ck.save((out / "params").resolve(), {"params": params})
shutil.copytree(base / "assets", out / "assets", symlinks=False)
back = _model.restore_params(out / "params", restore_type=np.ndarray)
for k in [k for k in trained.files if not k.endswith(("lora_a", "lora_b"))][:3]:  # lora arrays are folded into w, not saved
    *path, leaf = k.split("/"); a = params; b = back
    for x in path: a, b = a[x], b[x]
    assert np.array_equal(np.asarray(a[leaf]), np.asarray(b[leaf])), ("round trip mismatch", k)
print("saved", out, flush=True)
