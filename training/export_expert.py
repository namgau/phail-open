# Turns an unsharded fine-tune checkpoint into what molmobot_server.py loads, and checks that only the action expert changed.
# usage: python export_expert.py <base_dir with config.yaml+model.pt> <tuned_unsharded_dir> <out_dir>
# out_dir/full_bf16/{config.yaml (the BASE config: same model + normalization), model.pt (bf16)}  -> SynthManipMolmoInferenceWrapper
# out_dir/expert_bf16.pt   only the changed tensors (molmobot_server.py --expert)
# out_dir/meta.json        changed keys, max diff of every unchanged key (must be 0), sizes
import json, os, shutil, sys

import torch

base_dir, tuned_dir, out = sys.argv[1:4]
base = torch.load(os.path.join(base_dir, "model.pt"), map_location="cpu", weights_only=True, mmap=True)
tuned = torch.load(os.path.join(tuned_dir, "model.pt"), map_location="cpu", weights_only=True, mmap=True)
if set(base) != set(tuned):
    raise SystemExit(f"key sets differ: only base {sorted(set(base) - set(tuned))[:5]}, only tuned {sorted(set(tuned) - set(base))[:5]}")
changed, bad = [], []
for k, v in base.items():
    t = tuned[k]
    if t.shape != v.shape:
        raise SystemExit(f"shape differs for {k}: {v.shape} vs {t.shape}")
    if not torch.equal(t.to(v.dtype), v):
        changed.append(k)
        if not k.startswith("action_expert"):
            bad.append(k)
# the trainer freezes llm/vit/connector (ft_llm/vit/connector False); anything else changing means a wrong run
if bad:
    raise SystemExit(f"non-expert tensors changed ({len(bad)}), e.g. {bad[:5]}")
if not changed:
    raise SystemExit("nothing changed: did training run?")
os.makedirs(os.path.join(out, "full_bf16"), exist_ok=True)
bf = lambda v: v.to(torch.bfloat16) if v.is_floating_point() else v  # noqa: E731  as the served base weights
torch.save({k: bf(v) for k, v in tuned.items()}, os.path.join(out, "full_bf16", "model.pt"))
shutil.copyfile(os.path.join(base_dir, "config.yaml"), os.path.join(out, "full_bf16", "config.yaml"))
torch.save({k: bf(tuned[k]) for k in changed}, os.path.join(out, "expert_bf16.pt"))
if os.path.exists(os.path.join(tuned_dir, "config.yaml")):
    shutil.copyfile(os.path.join(tuned_dir, "config.yaml"), os.path.join(out, "train_config.yaml"))
meta = {"changed_keys": len(changed), "changed_params": int(sum(tuned[k].numel() for k in changed)),
        "total_keys": len(base), "prefixes": sorted({k.split(".")[0] for k in changed})}
json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
print("EXPORT_OK", json.dumps(meta))
