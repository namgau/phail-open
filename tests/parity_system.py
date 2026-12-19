"""Random episodes through the submitted server code and through this one: routing, codecs and rules must agree.

Both get the same two stand-in models, which answer from a hash of their request, so any difference in what a model is
asked, or in what is done with its answer, shows up. No GPU. tests/parity_molmobot.py covers MolmoBot's own server.

usage (positronic environment): python parity_system.py <dir with the submitted hover.py, stallpush.py, route_v5.py, rtc_splice.py>
"""

import importlib.util
import os
import sys
import zlib
from pathlib import Path

import numpy as np

os.environ.update(SP_STEP_M='0.0035', SP_AFTER='3', MB_IMAGE_BOUND='640,360')  # the submitted image's settings
sys.path[:0] = [sys.argv[1], str(Path(__file__).parents[1] / 'serving')]
import dual_policy as new  # noqa: E402
import hover  # noqa: E402
import positronic.vendors.openpi as vendor  # noqa: E402
import stallpush  # noqa: E402
from positronic import keys  # noqa: E402
from positronic.offboard.spec import Model  # noqa: E402
from positronic.policy.codecs import ACTION  # noqa: E402
from positronic.vendors.openpi import codecs  # noqa: E402

for name in ('rtc_splice', 'route_v5'):
    spec = importlib.util.spec_from_file_location(f'{vendor.__name__}.{name}', f'{sys.argv[1]}/{name}.py')
    module = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    setattr(vendor, name, module)
    spec.loader.exec_module(module)
old = vendor.route_v5
stallpush.patch(old, vendor, ACTION)
hover.flange = stallpush.flange
hover.patch(old, vendor, 'on')


class StandIn(Model):
    """Random joint targets, seeded by everything in the request that a model reads."""

    def __init__(self, length):
        self.length = length

    def __call__(self, obs, *, session_id):
        parts = [vendor.EXTERIOR_IMAGE_LEFT, vendor.WRIST_IMAGE_LEFT, vendor.JOINT_POSITION, vendor.GRIPPER_POSITION]
        seed = zlib.crc32(b''.join(np.asarray(obs[k]).tobytes() for k in parts) + obs[vendor.PROMPT].encode())
        return [{ACTION: a} for a in np.random.default_rng(seed).uniform(0, 1, (self.length, 8)).astype(np.float32)]


def numbers(x):
    """Every number in a command, in a fixed order."""
    if isinstance(x, dict):
        x = [x[k] for k in sorted(x, key=str)]
    if isinstance(x, (list, tuple)):
        return np.concatenate([numbers(v) for v in x] or [np.zeros(0)])
    if isinstance(x, (np.ndarray, np.number, int, float)):
        return np.asarray(x, float).reshape(-1)
    return numbers(vars(x)) if hasattr(x, '__dict__') else np.zeros(0)


molmobot, pi05 = StandIn(13), StandIn(15)
old_model, old_codec = old.RouteModel(molmobot, pi05), old.RouteCodec(old.mb_codec.instantiate(), codecs.droid_jointpos.instantiate())
views = {vendor.WRIST_IMAGE_LEFT: (keys.WRIST_IMAGE, new.IMAGE), vendor.EXTERIOR_IMAGE_LEFT: (keys.EXTERIOR_IMAGE, new.IMAGE)}
new_model = new.DualPolicy(
    new.Engine('molmobot', molmobot, codecs.droid_jointpos.override(obs=codecs.droid_obs.override(images=views)).instantiate()),
    new.Engine('pi05', pi05, codecs.droid_jointpos.instantiate()),
)
tasks = ['pick up the mug', 'close the drawer.', 'Close the cabinet', 'open the fridge', 'pick up the fork and place it in or on the bowl',
         'Put the banana in the bowl', 'place the red mug on the shelf.', 'Move the cup next to the plate', 'Stack the blue block on the red block',
         'Put the apple and the pear in the bin', 'pick up the mug and the bowl']
starts = [np.array([0.1, 0.3, 0.2, -1.9, 0.3, 2.2, 0.6]), new.LAB_START, new.ROBOLAB_START]
rng, calls, worst, used = np.random.default_rng(0), 0, 0.0, {}
for n in range(300):
    task, q = tasks[n % len(tasks)], starts[rng.integers(3)].copy()
    descriptor = ['', 'remote.molmo_spaces.droid', 'remote.robolab.droid'][rng.integers(3)]
    play = old_codec.wrap(lambda request, sid=f'{n}': old_model(request, session_id=sid))
    step, shut = rng.choice([0.0, 0.004, 0.05]), rng.choice([0.0, 0.2])  # how much the arm moves, how often the gripper shuts
    for _ in range(25):
        obs = {keys.JOINTS: q.astype(np.float32), keys.GRIP: np.array([0.6 * (rng.random() < shut)], np.float32), keys.TASK: task,
               keys.DESCRIPTOR: descriptor, **{k: rng.integers(0, 255, (360, 640, 3), np.uint8) for k in (keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2, keys.WRIST_IMAGE)}}
        a, b = numbers(play(dict(obs))), numbers(new_model(dict(obs), session_id=f'{n}'))
        assert a.shape == b.shape and a.size > 13 * 7, (task, a.shape, b.shape)
        worst, calls = max(worst, float(np.abs(a - b).max())), calls + 1
        q = q + rng.normal(0, 1, 7) * step
    rule = new_model._episodes[f'{n}']._rule
    used[type(rule).__name__] = used.get(type(rule).__name__, 0) + (rule._tries if rule else 0)
    old_model.end_session(f'{n}'), new_model.end_session(f'{n}')
print(f'parity: {calls} calls, largest difference {worst:.2e}; rules fired {used}')
assert worst < 1e-6 and used['ClosePush'] and used['Regrasp']
