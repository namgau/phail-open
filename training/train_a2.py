# LoRA fine-tune of pi0.5-DROID-jointpos (LoRA LLM + LoRA action expert,
# frozen SigLIP, DROID norm stats of the base checkpoint, delta joints / absolute grip), paths from the environment.
# usage: train_a2.py <repo_id | mix.json> <exp_name> <steps> [batch=32]   (mix.json: weighted datasets, see mix_data.py)
# env: A2_CKPT (base checkpoint dir with params/ and assets/), A2_OUT (run dir), HF_LEROBOT_HOME, A2_SAVE_EVERY,
#      A2_PEAK_LR (default 5e-5), A2_EXPERT=full (train the whole action expert, LoRA rank unchanged), SKIP_SAVE=1 for smoke runs.
import dataclasses, os, sys, time
sys.path.insert(0, "/openpi/scripts")
import flax.nnx as nnx
import train  # openpi/scripts/train.py
import openpi.training.config as C
import openpi.training.optimizer as O
import openpi.training.weight_loaders as W
import openpi.transforms as T
from openpi.models import pi0_config
from openpi.shared import nnx_utils
from droid_split import check_repo
from mix_data import Mix, load_mix

CKPT = os.environ["A2_CKPT"]
OUT = os.environ["A2_OUT"]


@dataclasses.dataclass(frozen=True)
class JointPosDROIDData(C.LeRobotDROIDDataConfig):
    """LeRobot DROID layout with absolute joint-position actions: train on deltas, as pi05_droid_jointpos serves."""

    def create(self, assets_dirs, model_config):
        cfg = super().create(assets_dirs, model_config)
        mask = T.make_bool_mask(7, -1)  # 7 joints as deltas, gripper absolute
        dt = cfg.data_transforms.push(inputs=[T.DeltaActions(mask)], outputs=[T.AbsoluteActions(mask)])
        keys = ["exterior_image_1_left", "wrist_image_left", "joint_position", "gripper_position"]
        repack = T.Group(inputs=[T.RepackTransform(  # one shoulder camera, as served (droid_obs)
            {**{f"observation/{k}": k for k in keys}, "actions": "actions", "prompt": "prompt"})])
        return dataclasses.replace(cfg, data_transforms=dt, repack_transforms=repack)


def use_mix(path):
    """Make openpi build the weighted mix instead of one dataset; each repo keeps its own task-to-prompt table."""
    groups, one = load_mix(path), train._data_loader.create_torch_dataset

    def create(data_config, action_horizon, model_config):
        ds = [[one(dataclasses.replace(data_config, repo_id=r), action_horizon, model_config) for r in g["repos"]] for g in groups]
        mix = Mix(ds, [g["weight"] for g in groups])
        for g, size, slots in zip(groups, mix.sizes, mix.slots):
            print(f"mix {g['name']}: {size} frames, weight {g['weight']:.3f}, share {slots / len(mix):.3f}, repeat {slots / size:.2f}x per epoch of {len(mix)}", flush=True)
        return mix

    train._data_loader.create_torch_dataset = create


def run():
    repo, exp, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
    bs = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    for r in [r for g in load_mix(repo) for r in g["repos"]] if repo.endswith(".json") else [repo]:
        n = check_repo(os.environ["HF_LEROBOT_HOME"], r)  # stops here if any drift-check DROID episode is in the data
        if n: print(f"{r}: {n} DROID episodes, same dataset version as the drift set, none reserved for it", flush=True)
    if repo.endswith(".json"):
        use_mix(repo); repo = "a2/mix"  # a label only: the repos come from the json, the norm stats from CKPT
    m = pi0_config.Pi0Config(pi05=True, action_horizon=15, paligemma_variant="gemma_2b_lora",
                             action_expert_variant="gemma_300m" if os.environ.get("A2_EXPERT") == "full" else "gemma_300m_lora")
    ff = nnx.Any(m.get_freeze_filter(), nnx_utils.PathRegex(".*img.*"))  # LoRA (and the whole action expert with A2_EXPERT=full) + frozen SigLIP
    lr = float(os.environ.get("A2_PEAK_LR", "5e-5"))
    cfg = C.TrainConfig(
        name="a2_pi05_lora", exp_name=exp, model=m,
        data=JointPosDROIDData(repo_id=repo, base_config=C.DataConfig(prompt_from_task=True),
                               assets=C.AssetsConfig(assets_dir=f"{CKPT}/assets", asset_id="droid")),
        weight_loader=W.CheckpointWeightLoader(f"{CKPT}/params"), freeze_filter=ff, ema_decay=None,
        lr_schedule=O.CosineDecaySchedule(warmup_steps=min(200, steps // 10), peak_lr=lr, decay_steps=steps, decay_lr=lr / 10),
        batch_size=bs, num_train_steps=steps, fsdp_devices=int(os.environ.get("A2_FSDP", "1")), save_interval=int(os.environ.get("A2_SAVE_EVERY", max(500, steps // 4))),
        keep_period=None, log_interval=10, wandb_enabled=False, overwrite=True, num_workers=int(os.environ.get("A2_NUM_WORKERS", "8")),
        checkpoint_base_dir=f"{OUT}/ckpt", assets_base_dir=f"{OUT}/assets")
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    if os.environ.get("SKIP_SAVE"):
        train._checkpoints.save_state = lambda *a, **k: print(f"save_state skipped at {time.time() - t0:.0f}s", flush=True)
    else:  # only the trained (non-frozen) weights, ~100s of MB instead of a full checkpoint
        def save_trainable(_mgr, state, _loader, step):
            import jax, numpy as np
            from flax import traverse_util
            sub = jax.device_get(state.params.filter(cfg.trainable_filter).to_pure_dict())
            flat = {"/".join(map(str, k)): np.asarray(v) for k, v in traverse_util.flatten_dict(sub).items()}
            np.savez(f"{OUT}/trainable_{step}.npz", **flat)
            print(f"saved {len(flat)} trainable arrays at step {step} ({time.time() - t0:.0f}s)", flush=True)

        train._checkpoints.save_state = save_trainable
    train.main(cfg)
    import jax
    mem = [d.memory_stats() or {} for d in jax.local_devices()]
    print("DEVICE MEMORY peak/limit GB", [(round(m.get("peak_bytes_in_use", 0) / 2**30, 2), round(m.get("bytes_limit", 0) / 2**30, 2)) for m in mem], flush=True)
    print(f"TRAIN DONE {steps} steps in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":  # dataloader workers spawn and re-import this file
    run()
