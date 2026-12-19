"""Same request, same noise: the released MolmoBot server against the module that ran in the submitted image.

usage (MolmoBot environment, GPU): python parity_molmobot.py <submitted shim .py> <checkpoint> <expert .pt>
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.update(MB_SHIFT='0', MB_BLEND='0', MB_TSCALE='1.2', MB_EXPERT_OVERRIDE=sys.argv[3])  # the image's settings
sys.path[:0] = [str(Path(__file__).parents[1] / 'serving'), str(Path(sys.argv[1]).parent)]
import torch  # noqa: E402

old_module = __import__(Path(sys.argv[1]).stem)
import molmobot_server as new_module  # noqa: E402

old = old_module.ChunkPolicy(sys.argv[2], 3)
old.prepare_model()
new = new_module.Policy(sys.argv[2], sys.argv[3], flow_steps=3, speed=1.2, max_step=0.2)
new._agent = old.agent  # one set of weights: two do not fit next to each other

clock = [1000.0]
time.monotonic = lambda: clock[0]
rng = np.random.default_rng(0)
worst = 0.0
for n, task in enumerate(['pick up the mug', 'Pick up the fork and place it in or on the bowl.', 'close the drawer']):
    q = np.array([0.1, 0.3, 0.2, -1.9, 0.3, 2.2, 0.6], np.float32)
    for call in range(8):
        still = call >= 3  # from here on the arm stands still long enough for the pick-only rule
        q = q if still else q + rng.normal(0, 0.05, 7).astype(np.float32)
        obs = {new_module.EXTERIOR: rng.integers(0, 255, (360, 640, 3), np.uint8), new_module.WRIST: rng.integers(0, 255, (360, 640, 3), np.uint8),
               'observation/joint_position': q, 'observation/gripper_position': np.array([0.0], np.float32),
               'prompt': task, 'session_id': f's{n}', 'descriptor': 'remote.molmo_spaces.droid'}
        out = []
        for policy in (old, new):
            torch.manual_seed(call)
            out.append(policy.get_action(dict(obs))['actions'])
        assert out[0].shape == out[1].shape, (out[0].shape, out[1].shape)
        worst = max(worst, float(np.abs(out[0] - out[1]).max()))
        clock[0] += 0.9
print(f'parity: {8 * 3} calls, largest difference {worst:.2e}')
assert worst < 1e-4
