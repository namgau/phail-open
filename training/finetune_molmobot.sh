#!/usr/bin/env bash
# MolmoBot-Img-DROID expert-only fine-tune v1 (teacher demos + MolmoBot-Data replay) on ONE fresh Vast GPU.
# Image: pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel  (CUDA 12.8 = sm_120 OK; host driver >= 570). Disk >= 150 GB, RAM >= 64 GB.
# Launch (token only as an env var at launch, never in a file):
#   MODE=smoke DATA_REPO=<user>/mbv1-teacher OUT_REPO=<user>/mbv1-ft HF_TOKEN=... bash vast_train.sh 2>&1 | tee run.log
#   MODE=full  (same vars)  -> 1500 steps, checkpoints every 500, export + upload each
# Env knobs: STEPS (full 1500), GBS 64, DBS 16, SAVE_EVERY 500, TEACHER_SHARE 0.6, PRICE_PER_H (for the cost line), NUM_WORKERS 8
set -euo pipefail
set +x  # never trace: HF_TOKEN must not reach the log
MODE=${MODE:-smoke}
: "${HF_TOKEN:?set HF_TOKEN at launch}" "${DATA_REPO:?}" "${OUT_REPO:?}"
if [ "$MODE" = smoke ]; then STEPS=${STEPS:-20}; SAVE_EVERY=${SAVE_EVERY:-10}; else STEPS=${STEPS:-1500}; SAVE_EVERY=${SAVE_EVERY:-500}; fi
GBS=${GBS:-64}; DBS=${DBS:-16}; export TEACHER_SHARE=${TEACHER_SHARE:-0.6}; PRICE_PER_H=${PRICE_PER_H:-1.4}; NUM_WORKERS=${NUM_WORKERS:-8}
MB_COMMIT=33c0ca77bf6062a23d60ffd4a6859334c4a46d30   # the commit the served code uses too
W=${W:-/workspace/mbv1}; MB=$W/MolmoBot/MolmoBot; PY=$W/venv/bin/python
export HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUTF8=1 WANDB_MODE=disabled WANDB_PROJECT=mbv1 WANDB_ENTITY=mbv1 \
       LOG_FILTER_TYPE=rank0_only TEACHER_SHARE OLMO_SHARED_FS=1 OMP_NUM_THREADS=8 HF_HUB_ENABLE_HF_TRANSFER=0
T0=$(date +%s); t() { echo "[$(date +%T) +$(( $(date +%s) - T0 ))s] $*"; }
mkdir -p $W && cd $W

t "0/7 checks"
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader
df -h $W | tail -1; free -g | head -2; nproc
# fail in minute 1, not after training: the token must read DATA_REPO and write a PRIVATE OUT_REPO
pip install -q huggingface_hub && python3 - <<EOF
import os
from huggingface_hub import HfApi
a = HfApi(token=os.environ["HF_TOKEN"]); a.dataset_info("$DATA_REPO")
a.create_repo("$OUT_REPO", private=True, exist_ok=True)
assert a.model_info("$OUT_REPO").private, "output repo is not private: stop"
print("HF access OK (read data, write private output)")
EOF

t "1/7 system packages + MolmoBot env"
if ! command -v ffmpeg >/dev/null; then apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git ffmpeg libgl1 libglib2.0-0 >/dev/null; fi
command -v uv >/dev/null || pip install -q uv
[ -d $W/MolmoBot ] || { git clone -q https://github.com/allenai/MolmoBot.git $W/MolmoBot && git -C $W/MolmoBot checkout -q $MB_COMMIT; }
(cd $MB && UV_PROJECT_ENVIRONMENT=$W/venv uv sync -q --frozen --extra train --python 3.11)
uv pip install -q --python $PY --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1+cu128 torchvision==0.22.1+cu128
uv pip install -q --python $PY datasets zstandard tqdm huggingface_hub
$PY - <<'EOF'
import torch; assert torch.version.cuda.startswith("12.8"), torch.version.cuda
cap = torch.cuda.get_device_capability(); x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16); (x @ x).sum().item()
print("torch", torch.__version__, "cuda", torch.version.cuda, "sm", cap, "arch list", torch.cuda.get_arch_list()[-3:])
EOF

t "2/7 teacher data + guard from the private HF dataset"
$PY - <<EOF
import os
from huggingface_hub import snapshot_download
snapshot_download("$DATA_REPO", repo_type="dataset", local_dir="$W/pkg", token=os.environ["HF_TOKEN"])
EOF
# pin every package our serving environment also has to the same version (torch/nvidia/triton stay cu128 above; local packages skipped)
$PY - "$W/pkg/serving_freeze.txt" > $W/pins.txt <<'EOF'
import sys, importlib.metadata as md
have = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in md.distributions()}
skip = ("torch", "torchvision", "triton", "nvidia-", "molmo", "mujoco")
for line in open(sys.argv[1]):
    n, v = line.strip().split("==", 1); k = n.lower().replace("_", "-")
    if k in have and have[k] != v and not k.startswith(skip): print(f"{n}=={v}")
EOF
echo "pins differing from serving: $(wc -l < $W/pins.txt)"; cat $W/pins.txt | head -40
[ -s $W/pins.txt ] && uv pip install -q --python $PY --no-deps -r $W/pins.txt
mkdir -p $W/data && for f in $W/pkg/teacher_*.tar; do tar xf $f -C $W/data; done

t "3/7 replay data from allenai/molmobot-data (1 shard per part; the guard checks each file's sha256)"
$PY -c "from huggingface_hub import hf_hub_download as d; d('allenai/molmobot-data','bulk_download.py',repo_type='dataset',local_dir='$W')"
for c in FrankaPickAndPlaceOmniCamConfig FrankaPickOmniCamConfig; do
  $PY $W/bulk_download.py --config $c --split train --max_part_shards 1 -y $W/data 2>&1 | grep -v "%|" | tail -3
done

t "4/7 base checkpoint allenai/MolmoBot-Img-DROID + its normalization stats"
$PY - <<EOF
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
for f in ("config.yaml", "model.pt"):
    hf_hub_download("allenai/MolmoBot-Img-DROID", f, local_dir="$W/base")
OmegaConf.save(OmegaConf.load("$W/base/config.yaml").model.robot_preprocessor, "$W/base_stats.yaml")
EOF
ls -la $W/base

t "5/7 guard: stage exactly the manifest's files (benchmark/held-out houses stop the run)"
rm -rf $W/stage
$PY - "$W" <<'EOF' > $W/data_args.txt
import json, sys
W = sys.argv[1]; sys.path.insert(0, f"{W}/pkg/guard")
import mb_guard
m = json.load(open(f"{W}/pkg/guard/train_manifest.json"))
held2 = set(json.load(open(f"{W}/pkg/guard/heldout_nextto_draw_0212.json"))["houses"])
assert not [r for r in m["train"] if r["house"] in held2], "held-out NextTo (2/12) house in the training list"
paths = mb_guard.data_paths(f"{W}/data", f"{W}/stage")   # copies + sha256 + index, stops on anything off-manifest
eps = {}
for r in m["train"]:
    eps[r["path"].split("/train/")[0]] = eps.get(r["path"].split("/train/")[0], 0) + len(r["trajs"])
share = float(__import__("os").environ.get("TEACHER_SHARE", "0.6"))
teach = {k: v for k, v in eps.items() if k.startswith("t3/")}; rep = {k: v for k, v in eps.items() if k not in teach}
rate = {**{k: share * v / sum(teach.values()) for k, v in teach.items()}, **{k: (1 - share) * v / sum(rep.values()) for k, v in rep.items()}}
roots = [p[len(f"{W}/stage/"):] for p in paths]
print(" ".join(paths)); print(" ".join(f"{rate[r]:.4f}" for r in roots))
print("MIX", json.dumps({r: [eps[r], round(rate[r], 4)] for r in roots}), file=sys.stderr)
EOF
DATA_PATHS=$(sed -n 1p $W/data_args.txt); RATES=$(sed -n 2p $W/data_args.txt)
du -sh $W/stage

t "6/7 train: expert only (ft_llm/vit/connector False = trainer defaults), bf16 amp, $STEPS steps, gbs $GBS, dbs $DBS"
cd $MB
set +e  # keep the trainer exit code (pipefail + set -e would exit silently)
$PY -m torch.distributed.run --nnodes=1 --nproc-per-node=1 --master_port=29401 launch_scripts/train_molmobot.py \
  $W/base --stats_path=$W/base_stats.yaml --action_preset franka_joint --camera_preset franka_one_random_then_wrist \
  --seq_len=512 --max_duration=$STEPS --device_batch_size=$DBS --global_batch_size=$GBS --log_interval=5 \
  --num_workers=$NUM_WORKERS --save_folder=$W/run_$MODE --save_interval=$SAVE_EVERY --save_num_checkpoints_to_keep=10 \
  --save_final_unsharded_checkpoint=True --save_final_optim=False --no_val \
  --model.mm_preprocessor.image.crop_mode=resize --model.mm_preprocessor.max_frames=1 \
  --model.mm_preprocessor.use_frame_special_tokens=True --model.same_noise_per_time=False \
  --weighted_sampling --randomize_prompts --ft_embedding=ae --img_aug \
  --model.mm_preprocessor.image.max_images=2 --model.num_flow_timestamps=8 --furthest_camera_prob=0.5 \
  --ft_llm=False --reset_trainer_state --reset_optimizer_state \
  --data_paths $DATA_PATHS --dataset_sample_rates $RATES 2>&1 | tee $W/train.log | \
  while IFS= read -r l; do
    echo "$l" | grep -E "step=|flow_loss=|train/loss|batches_per_second|Peak GPU|Error|Traceback|out of memory|Saving|saved" || true
    if [[ "$l" =~ \[step=([0-9]+)/ ]]; then
      s=${BASH_REMATCH[1]}; now=$(date +%s); [ -z "${S1:-}" ] && { S1=$s; N1=$now; }
      if [ "$s" -gt "${S1}" ]; then sps=$(awk "BEGIN{print ($now-$N1)/($s-$S1)}")
        echo "[timing] step $s: $sps s/step since step $S1 -> 100 steps $(awk "BEGIN{printf \"%.1f\", $sps*100/60}") min; $STEPS steps $(awk "BEGIN{printf \"%.2f\", $sps*$STEPS/3600}") h = \$$(awk "BEGIN{printf \"%.2f\", $sps*$STEPS/3600*$PRICE_PER_H}") at \$$PRICE_PER_H/h"; fi
    fi
  done
rc=${PIPESTATUS[0]}; set -e
[ "$rc" = 0 ] || { t "TRAINING FAILED rc=$rc (see $W/train.log)"; tail -40 $W/train.log; exit 1; }
cd $W

t "7/7 export (unsharded -> bf16 full + expert-only) and upload to the PRIVATE model repo"
$PY - <<EOF
import os
from huggingface_hub import HfApi
a = HfApi(token=os.environ["HF_TOKEN"]); a.create_repo("$OUT_REPO", private=True, exist_ok=True)
assert a.model_info("$OUT_REPO").private, "output repo is not private: stop"
EOF
for ck in $(ls -d $W/run_$MODE/step*/ 2>/dev/null | grep -v unsharded | sed 's#/$##'); do
  n=$(basename $ck); [ -d $W/run_$MODE/$n-unsharded ] || (cd $MB && $PY launch_scripts/convert_to_unsharded.py $ck $W/run_$MODE/$n-unsharded)
done
for u in $(ls -d $W/run_$MODE/step*-unsharded | sort -V); do
  n=$(basename $u -unsharded); o=$W/export_$MODE/$n
  [ -f $o/meta.json ] || $PY $W/pkg/export_expert.py $W/base $u $o
  last=$(ls -d $W/run_$MODE/step*-unsharded | sort -V | tail -1)
  [ "$u" = "$last" ] || rm -rf $o/full_bf16   # keep the 10 GB full copy only for the last step; others: expert-only
  $PY - <<EOF
import os
from huggingface_hub import HfApi
HfApi(token=os.environ["HF_TOKEN"]).upload_folder(repo_id="$OUT_REPO", folder_path="$o", path_in_repo="$MODE/$n",
    commit_message="$MODE $n")
EOF
  t "uploaded $MODE/$n"
done
mkdir -p $W/export_$MODE && cp $W/train.log $W/export_$MODE/train_$MODE.log && $PY -c "
import os; from huggingface_hub import HfApi
HfApi(token=os.environ['HF_TOKEN']).upload_file(path_or_fileobj='$W/export_$MODE/train_$MODE.log', path_in_repo='$MODE/train.log', repo_id='$OUT_REPO')"
t "DONE ($MODE). Wall $(( ($(date +%s) - T0) / 60 )) min. Destroy the instance now (disk is billed while stopped)."
