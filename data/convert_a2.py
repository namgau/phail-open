# One LeRobot dataset (pi0.5-DROID-jointpos layout) from
#  (a) successful RoboLab rollouts of OUR generated tasks (positronic episode dirs: static.json, robot_state.q, grip,
#      robot_command.joints, target_grip, image.exterior/.wrist mp4 + frames parquet), and
#  (b) MolmoBot-Data planner demos (Ai2, ODC-BY; attribution in the notes), train-split houses only, every house id of
#      any cached MolmoSpaces benchmark skipped (bench_houses.json, 8,983 ids).
# Per frame: exterior + wrist 224x224 (resize_with_pad), joint_position 7, gripper_position 1, actions 8
# (next commanded absolute joints + grip). Episodes from generated task names starting with "A2" only.
# r2 copy (9/12): --partial adds partial_seg.py segments of failed multi-object rollouts.
# usage: convert_a2.py <repo> [--partial] [--rl DIR ...] [--mbd N] [--mbd-start K] [--mbd-cfg CFG] [--seed S] [--max-rl N]
import argparse, glob, io, json, os, random, re, shutil, tarfile, time
import av, numpy as np, pyarrow.parquet as pq
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
from openpi.shared import image_tools
from droid_split import DRIFT_N, DRIFT_SEED, DRIFT_SET, N_EPISODES, RESERVED, check_rows
from grip_fill import fill_gripper
import partial_seg

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("--rl", nargs="*", default=[]); ap.add_argument("--mbd", type=int, default=0)
ap.add_argument("--mbd-start", type=int, default=0)  # first package of the seeded shuffle: same seed + disjoint ranges = disjoint chunks
ap.add_argument("--mbd-cfg", default="FrankaPickOmniCamConfig"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-rl", type=int, default=100000); ap.add_argument("--droid", type=int, default=0)
ap.add_argument("--droid-train", action="store_true")  # DROID for training: never an episode reserved for the drift check
ap.add_argument("--partial", action="store_true")  # r2: also single-object segments of failed multi-object rollouts
ap.add_argument("--rl-fail", nargs="*", default=[])  # 10/12: rollout dirs used for their failed episodes only (with --partial)
args = ap.parse_args()
if args.droid and not args.droid_train and (args.droid > DRIFT_N or args.seed != DRIFT_SEED):
    raise SystemExit("--droid without --droid-train makes the drift set: N <= 30 and --seed 0 only, or RESERVED misses some")


def resize(frames):
    return [np.asarray(image_tools.resize_with_pad(f[None], 224, 224)[0]) for f in frames]


def decode(path_or_bytes, small=False):
    """small: resize each frame to 224 as it is decoded (10/12: full-res frames of long rollouts took ~27 GB RAM)"""
    c = av.open(io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes)
    return [resize([f.to_ndarray(format="rgb24")])[0] if small else f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


out = HF_LEROBOT_HOME / args.repo
shutil.rmtree(out, ignore_errors=True)
ds = LeRobotDataset.create(repo_id=args.repo, robot_type="franka", fps=15, use_videos=False, image_writer_threads=8, features={
    "exterior_image_1_left": {"dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
    "wrist_image_left": {"dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channel"]},
    "joint_position": {"dtype": "float32", "shape": (7,), "names": ["joint_position"]},
    "gripper_position": {"dtype": "float32", "shape": (1,), "names": ["gripper_position"]},
    "actions": {"dtype": "float32", "shape": (8,), "names": ["actions"]},
})


def save_episode():
    ds.save_episode()
    # LeRobot appends every saved episode, images included, to this in-memory table. The episode is on disk: drop it.
    ds.hf_dataset = ds.create_hf_dataset()


log = open(out.parent / f"{args.repo.replace('/', '_')}_sources.jsonl", "w")
stats = {"rl_eps": 0, "rl_frames": 0, "rl_skipped": 0, "mbd_eps": 0, "mbd_frames": 0}

# (a) RoboLab rollouts of generated tasks
col = lambda d, n, c="value": pq.read_table(f"{d}/{n}.parquet").to_pydict()
eps = sorted(e for r in args.rl + args.rl_fail for e in glob.glob(f"{r}/**/static.json", recursive=True))
fail_only = tuple(r.rstrip("/") + "/" for r in args.rl_fail)
random.Random(args.seed).shuffle(eps)
for s in eps:
    if stats["rl_eps"] >= args.max_rl: break
    st, d = json.load(open(s)), os.path.dirname(s)
    if not str(st.get("eval.task", "")).startswith("A2"):
        stats["rl_skipped"] += 1; continue
    if "BlackCrate" in str(st.get("eval.task", "")):  # box_a11 has a closed lid (30/11 labels): its "successes" are suspect
        stats["rl_skipped_crate"] = stats.get("rl_skipped_crate", 0) + 1; continue
    # r2: a failed multi-object episode can still give single-object segments (partial_seg.py): [(t0, t1, instruction)]
    jobs = [(None, None, st["task"])]
    if str(st.get("eval.success")) == "True" and s.startswith(fail_only):
        stats["rl_skipped_success"] = stats.get("rl_skipped_success", 0) + 1; continue
    if str(st.get("eval.success")) != "True":
        jobs = partial_seg.segments(d, st) if args.partial else []
        if not jobs: stats["rl_skipped"] += 1; continue
    elif not partial_seg.success_ok(d, st):  # container flipped / shoved: sim glitch or sloppy demo
        stats["rl_unstable"] = stats.get("rl_unstable", 0) + 1; continue
    q, g = col(d, "robot_state.q"), col(d, "grip")
    expert = os.path.exists(f"{d}/gt_state.a2expert.joints.parquet")
    if expert:  # robolab_env_x.py drove the arm: its record at frame i+1 is the command applied after frame i
        cmd, tg = col(d, "gt_state.a2expert.joints"), col(d, "gt_state.a2expert.grip")
        stats["rl_expert_eps"] = stats.get("rl_expert_eps", 0) + 1
    else:  # the stub-driven expert episodes (12/12) have no robot_command.joints at all
        cmd, tg = col(d, "robot_command.joints"), col(d, "target_grip")
    fe, fw = col(d, "image.exterior.frames"), col(d, "image.wrist.frames")
    ext, wr = decode(f"{d}/image.exterior.mp4", small=True), decode(f"{d}/image.wrist.mp4", small=True)
    te, tq, tc = np.array(fe["ts.emitted.world"]), np.array(q["ts.emitted.world"]), np.array(cmd["ts.emitted.world"])
    tw = np.array(fw["ts.emitted.world"])
    assert len(ext) == len(te) and len(wr) == len(tw), (d, len(ext), len(te), len(wr), len(tw))
    for t0, t1, task in jobs:
        n = 0
        for i, t in enumerate(te):
            if t0 is not None and not t0 < t <= t1: continue
            j = np.searchsorted(tc, t, side="right")  # the first command issued after this frame
            if j >= len(tc): break
            k = max(0, np.searchsorted(tq, t, side="right") - 1)  # the latest state at the frame
            w = min(len(wr) - 1, max(0, np.searchsorted(tw, t, side="right") - 1))
            e_img, w_img = ext[i], wr[w]  # already 224 (decode small=True)
            ds.add_frame({"exterior_image_1_left": e_img, "wrist_image_left": w_img,
                          "joint_position": np.float32(q["value"][k]), "gripper_position": np.float32([g["value"][k]]),
                          "actions": np.float32(list(cmd["value"][j]) + [tg["value"][j]]), "task": task})
            n += 1
        if n >= 10:
            save_episode(); stats["rl_eps"] += 1; stats["rl_frames"] += n
            part = {"partial": task, "t0": t0, "t1": t1} if t0 is not None else {}
            if part: stats["rl_partial_eps"] = stats.get("rl_partial_eps", 0) + 1; stats["rl_partial_frames"] = stats.get("rl_partial_frames", 0) + n
            log.write(json.dumps({"src": "robolab_expert" if expert else "robolab_a2", "dir": d, "task": st["eval.task"], "frames": n, **part}) + "\n")
        elif hasattr(ds, "clear_episode_buffer"):
            ds._wait_image_writer(); ds.clear_episode_buffer()  # 9/12: wait for the async image writer, else rmtree races it
        else:
            ds.episode_buffer = ds.create_episode_buffer()
print("robolab:", stats, flush=True)

# (b) MolmoBot-Data, train split, benchmark houses skipped
if args.mbd:
    import h5py, requests, urllib3, zstandard as zstd
    from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
    R = "allenai/molmobot-data"; EXT, WRIST = "droid_shoulder_light_randomization", "wrist_camera_zed_mini"
    skip = set(json.load(open(os.path.join(os.path.dirname(__file__), "bench_houses.json"))))
    files = sorted(f for f in HfApi().list_repo_files(R, repo_type="dataset") if f.startswith(f"{args.mbd_cfg}/train_pkgs"))
    idx = [r for f in files for r in pq.read_table(hf_hub_download(R, f, repo_type="dataset")).to_pylist()]
    house = lambda r: (re.search(r"house_(\d+)", r["path"]) or [None, None])[1]
    idx = [r for r in idx if house(r) is not None and house(r) not in skip and r["size"] < 40 * 2**20]
    random.Random(args.seed).shuffle(idx)
    print("mbd candidate packages:", len(idx), flush=True)
    dec = lambda x: json.loads(x.tobytes().decode().rstrip("\x00"))
    def reject(e, tk, why, detail=""):
        stats.setdefault("rejected", {}); stats["rejected"][why] = stats["rejected"].get(why, 0) + 1
        print("reject", e["path"], tk, why, detail, flush=True)

    for e in idx[args.mbd_start:args.mbd_start + args.mbd]:
        url = hf_hub_url(R, f"{args.mbd_cfg}/train_shards/{e['shard_id']:05d}.tar", repo_type="dataset")
        for attempt in range(4):  # a dropped connection must not lose the whole chunk
            mem = {}
            try:
                r = requests.get(url, headers={"Range": f"bytes={e['offset']}-{e['offset'] + e['size'] - 1}"}, stream=True, timeout=120)
                r.raise_for_status()
                with zstd.ZstdDecompressor().stream_reader(r.raw) as rd, tarfile.open(fileobj=io.BufferedReader(rd), mode="r|") as tar:
                    for m in tar:
                        if m.isfile() and (m.name.endswith(".h5") or EXT in m.name or (WRIST in m.name and "depth" not in m.name)):
                            mem[m.name] = tar.extractfile(m).read()
                break
            except (requests.RequestException, urllib3.exceptions.HTTPError, EOFError, OSError, zstd.ZstdError, tarfile.TarError) as ex:
                print("download failed", e["path"], attempt, type(ex).__name__, flush=True); time.sleep(10 * (attempt + 1))
        else:
            stats["mbd_dlfail"] = stats.get("mbd_dlfail", 0) + 1; continue
        for h5n in [k for k in mem if k.endswith(".h5")]:
            hs, batch = h5n.split("/")[0], h5n.split("_batch_")[1][:-3]
            with h5py.File(io.BytesIO(mem[h5n])) as f:
                for tk in sorted(k for k in f if k.startswith("traj_")):
                    t, eid = f[tk], int(tk[5:])
                    if not t["success"][()].any(): continue
                    vid = lambda cam: mem.get(f"{hs}/episode_{eid:08d}_{cam}_batch_{batch}.mp4")
                    if vid(EXT) is None or vid(WRIST) is None: continue
                    ext, wr = resize(decode(vid(EXT))), resize(decode(vid(WRIST)))
                    acts = [dec(a) for a in t["actions"]["commanded_action"][()]]
                    qpos = [dec(x) for x in t["obs"]["agent"]["qpos"][()]]
                    task = json.loads(t["obs_scene"][()].decode())["task_description"]
                    n = min(len(ext), len(wr), len(qpos), len(acts) - 1)
                    if n < 10: continue
                    filled, why = fill_gripper(acts, qpos)
                    if why: reject(e, tk, why); continue
                    if not all(isinstance(x, dict) and "arm" in x and "gripper" in x for x in acts[1:n + 1] + qpos[:n]):
                        reject(e, tk, "missing_keys", sorted({",".join(sorted(x)) if isinstance(x, dict) else type(x).__name__ for x in acts[1:n + 1] + qpos[:n]})); continue
                    for i in range(n):
                        a = acts[i + 1]  # the target issued after observing step i
                        ds.add_frame({"exterior_image_1_left": ext[i], "wrist_image_left": wr[i],
                                      "joint_position": np.float32(qpos[i]["arm"]),
                                      "gripper_position": np.float32([min(1.0, max(0.0, qpos[i]["gripper"][0] / 0.824033))]),
                                      "actions": np.float32(list(a["arm"]) + [a["gripper"][0] / 255.0]), "task": task})
                    save_episode(); stats["mbd_eps"] += 1; stats["mbd_frames"] += n
                    log.write(json.dumps({"src": "molmobot-data", "cfg": args.mbd_cfg, "pkg": e["path"], "traj": tk, "task": task, "frames": n, "filled": filled}) + "\n")
        print(f"pkg {e['path']} -> {stats}", flush=True)
# (c) real DROID (cadene/droid_1.0.1, LeRobot v2.1), successful episodes with a language instruction: only for the
# drift proxy (loss of base vs LoRA on DROID-distribution frames), or with --droid-train for training (see droid_split.py).
if args.droid:
    from huggingface_hub import hf_hub_download
    R, REV = DRIFT_SET["dataset"], DRIFT_SET["revision"]  # pinned: episode numbers hold only within one version
    rng = random.Random(args.seed + 1)
    tried, used, droid_rows = 0, set(), []
    while stats.get("droid_eps", 0) < args.droid and tried < args.droid * 6:
        ep = rng.randrange(N_EPISODES); tried += 1
        if args.droid_train and (ep in RESERVED or ep in used): continue
        ch = ep // 1000
        try:
            t = pq.read_table(hf_hub_download(R, f"data/chunk-{ch:03d}/episode_{ep:06d}.parquet", repo_type="dataset", revision=REV)).to_pydict()
        except Exception as e:
            print("skip", ep, str(e)[:80]); continue
        lang = (t["language_instruction"][0] or "").strip()
        if not lang or not t["is_episode_successful"][0]:
            continue
        try:
            ext = resize(decode(hf_hub_download(R, f"videos/chunk-{ch:03d}/observation.images.exterior_1_left/episode_{ep:06d}.mp4", repo_type="dataset", revision=REV)))
            wr = resize(decode(hf_hub_download(R, f"videos/chunk-{ch:03d}/observation.images.wrist_left/episode_{ep:06d}.mp4", repo_type="dataset", revision=REV)))
        except Exception as e:
            print("skip video", ep, str(e)[:80]); continue
        n = min(len(ext), len(wr), len(t["observation.state.joint_position"]))
        if n < 10:
            continue
        for i in range(n):
            ds.add_frame({"exterior_image_1_left": ext[i], "wrist_image_left": wr[i],
                          "joint_position": np.float32(t["observation.state.joint_position"][i]),
                          "gripper_position": np.float32(t["observation.state.gripper_position"][i]).reshape(1),
                          "actions": np.float32(list(t["action.joint_position"][i]) + list(np.atleast_1d(t["action.gripper_position"][i]))),
                          "task": lang})
        save_episode(); used.add(ep); stats["droid_eps"] = stats.get("droid_eps", 0) + 1; stats["droid_frames"] = stats.get("droid_frames", 0) + n
        droid_rows.append({"src": "droid_1.0.1", "dataset": R, "revision": REV, "episode": ep})
        log.write(json.dumps({**droid_rows[-1], "task": lang, "frames": n}) + "\n")
    if args.droid_train: check_rows(droid_rows, args.repo)
    print("droid:", stats, flush=True)
print("DONE", stats, "at", out, flush=True)
