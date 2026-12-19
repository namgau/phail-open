# Data scripts

They run against RoboLab 0.2.0 as installed by positronic. Set `ROBOLAB_SRC` to RoboLab's source folder and `PHAIL_ROOT`
to a folder that holds a `positronic/` checkout and an `a2_lora/` folder for the generated files.

1. `rl_gen5.py <out_dir> <seed> [n]` writes tasks, scenes and metadata.
2. `make_env.py` writes a copy of positronic's RoboLab environment that also loads those tasks (`A2_TASK_META`).
3. Collect episodes in one of two ways:
   - **self-play**: `build_chain2.py` makes step-by-step hints, `serve_chain2.py` serves pi0.5 with them. The hints go to
     the policy only; the recording keeps the original instruction.
   - **scripted teacher**: run `robolab_env_x.py` in place of `robolab_env.py`. It ignores the policy and solves the task
     from simulator state. `python expert_core.py` is its self-check.
4. `convert_a2.py <repo> --partial --rl <episode dirs>` writes one LeRobot dataset. `--partial` also adds the parts that
   `partial_seg.py` cuts out of failed episodes.
