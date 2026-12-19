"""MolmoBot-DROID behind the openpi websocket protocol. Runs in MolmoBot's own Python environment.

Request: openpi DROID observation (two camera views, 7 joints, gripper in [0, 1], prompt) plus "session_id".
Reply: {"actions": (n, 8)}, absolute joint targets and a binary gripper at 15 Hz.

On top of the model: the older of the two input frames is chosen by time, each chunk plays `--speed` times faster, joint
steps are limited, and an arm that stands still with an open gripper gets only the "pick up" half of its task.
"""

import argparse
import logging
import re
import time
from collections import OrderedDict, deque
from functools import partial
from types import SimpleNamespace

import msgpack
import numpy as np

EXTERIOR, WRIST = 'observation/exterior_image_1_left', 'observation/wrist_image_left'
FINGER_CLOSED = 0.824033  # MolmoSpaces finger joint at full closure; the request's gripper value is a fraction of it
FRAME_GAP, FRAME_MIN = 8 / 15, 0.2  # MolmoBot was trained on two frames 8 steps apart; ignore frames newer than 0.2 s
STILL_SEC, STILL_RAD = 2.5, 0.02
PICK_AND_PLACE = re.compile(r'\s*pick up the (.+?) and place it ', re.IGNORECASE)  # the only such wording MolmoBot saw


def speed_up(arm: np.ndarray, grip: np.ndarray, factor: float):
    """The same path in fewer steps: joints interpolated, gripper from the step before, so it never closes early."""
    if factor <= 1:
        return arm, grip
    at = np.arange(0, len(arm) - 1 + 1e-9, factor)
    steps = np.arange(len(arm))
    return np.stack([np.interp(at, steps, j) for j in arm.T], axis=1).astype(arm.dtype), grip[at.astype(int)]


def limit_steps(arm: np.ndarray, q: np.ndarray, most: float) -> np.ndarray:
    """Shorten every joint step to at most `most` rad, starting at the observed joints and keeping its direction."""
    out, here = np.empty_like(arm), q.astype(arm.dtype)
    for i, target in enumerate(arm):
        step = target - here
        here = out[i] = here + step / max(1.0, np.abs(step).max() / most)
    return out


class Episode:
    def __init__(self):
        self.frames = deque(maxlen=8)  # (time, exterior, wrist)
        self.joints = deque()  # (time, q)
        self.pick_only = False

    def older_frame(self, now: float):
        old = [f for f in self.frames if now - f[0] >= FRAME_MIN]
        return min(old, key=lambda f: abs(now - f[0] - FRAME_GAP), default=None)

    def task(self, task: str, q: np.ndarray, grip: float, now: float) -> str:
        self.joints.append((now, q))
        while len(self.joints) > 2 and self.joints[1][0] <= now - STILL_SEC:
            self.joints.popleft()
        if grip >= 0.5:
            self.pick_only = False
        elif now - self.joints[0][0] >= STILL_SEC and np.ptp([j for _, j in self.joints], axis=0).max() <= STILL_RAD:
            self.pick_only = True
        pick = PICK_AND_PLACE.match(task) if self.pick_only else None
        return f'pick up the {pick[1]}.' if pick else task


class Policy:
    """The object MolmoBot's websocket server calls."""

    def __init__(self, checkpoint: str, expert: str | None, flow_steps: int, speed: float, max_step: float, episodes=64):
        self._checkpoint, self._expert, self._flow_steps = checkpoint, expert, flow_steps
        self._speed, self._max_step, self._most_episodes = speed, max_step, episodes
        self._episodes: OrderedDict[str, Episode] = OrderedDict()
        self._agent = None

    def prepare_model(self):
        if self._agent is not None:
            return
        import torch
        from olmo.models.molmobot.inference_wrapper import SynthManipMolmoInferenceWrapper

        # AllenAI's MolmoSpaces evaluation also runs the checkpoint with states_mode="cross_attn"
        self._agent = SynthManipMolmoInferenceWrapper(
            checkpoint_path=self._checkpoint, num_flow_steps=self._flow_steps, states_mode='cross_attn'
        )
        if self._expert:  # our fine-tuned action expert over the released weights; the backbone stays as released
            weights = torch.load(self._expert, map_location='cpu', weights_only=True)
            assert weights and all(k.startswith('action_expert') for k in weights), 'not an action expert checkpoint'
            unexpected = self._agent.model.load_state_dict(weights, strict=False).unexpected_keys
            assert not unexpected, unexpected
            logging.info('loaded %d action expert tensors from %s', len(weights), self._expert)

    def reset(self):  # called per connection; episodes are told apart by session_id instead
        pass

    def get_action(self, obs: dict) -> dict:
        now = time.monotonic()
        sid = str(obs.get('session_id', ''))
        episode = self._episodes.setdefault(sid, Episode())
        self._episodes.move_to_end(sid)
        while len(self._episodes) > self._most_episodes:
            self._episodes.popitem(last=False)

        exterior, wrist = np.asarray(obs[EXTERIOR]), np.asarray(obs[WRIST])
        q = np.asarray(obs['observation/joint_position'], np.float32).reshape(-1)[:7]
        grip = float(np.asarray(obs['observation/gripper_position']).reshape(-1)[0])
        old = episode.older_frame(now) if self._agent.n_obs_steps > 1 else None
        chunk = self._agent.get_action_chunk(
            images=[old[1], exterior, old[2], wrist] if old else [exterior, wrist],
            task_description=episode.task(str(obs.get('prompt', '')), q, grip, now),
            state=np.append(q, grip * FINGER_CLOSED).astype(np.float32),
        )
        episode.frames.append((now, exterior, wrist))
        closed = (chunk[:, 7:8] > 128).astype(np.float32)  # MolmoSpaces commands the gripper in 0..255
        arm, closed = speed_up(chunk[:, :7].astype(np.float32), closed, self._speed)
        return {'actions': np.concatenate([limit_steps(arm, q, self._max_step), closed], axis=1)}


def _pack(o):
    """numpy in msgpack the way openpi_client writes it; the PyPI msgpack-numpy format is different."""
    if isinstance(o, np.ndarray):
        return {b'__ndarray__': True, b'data': o.tobytes(), b'dtype': o.dtype.str, b'shape': o.shape}
    if isinstance(o, np.generic):
        return {b'__npgeneric__': True, b'data': o.item(), b'dtype': o.dtype.str}
    return o


def _unpack(o):
    if b'__ndarray__' in o:
        return np.ndarray(buffer=o[b'data'], dtype=np.dtype(o[b'dtype']), shape=o[b'shape'])
    if b'__npgeneric__' in o:
        return np.dtype(o[b'dtype']).type(o[b'data'])
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--expert', help='fine-tuned action expert (.pt) loaded over the checkpoint')
    ap.add_argument('--port', type=int, default=8001)
    ap.add_argument('--flow-steps', type=int, default=3)
    ap.add_argument('--speed', type=float, default=1.2)
    ap.add_argument('--max-step', type=float, default=0.2, help='largest joint step per action, rad')
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    import olmo.eval.websocket_server as ws

    ws.msgpack_numpy = SimpleNamespace(
        Packer=partial(msgpack.Packer, default=_pack), unpackb=partial(msgpack.unpackb, object_hook=_unpack)
    )
    policy = Policy(a.ckpt, a.expert, a.flow_steps, a.speed, a.max_step)
    ws.WebsocketPolicyServer([policy], 'molmobot', host='127.0.0.1', port=a.port).serve_forever()


if __name__ == '__main__':
    main()
