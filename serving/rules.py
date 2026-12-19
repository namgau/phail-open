"""Two hand-written rules around the models, each a small state machine per episode.

ClosePush: on "close the ..." tasks MolmoBot often reaches the door and stops. When the hand has been still for a few
calls, two chunks are replaced by a straight push with the gripper shut.
Regrasp: on "put the X in the Y" tasks pi0.5 sometimes hovers over X with the gripper open. The prompt then becomes
"pick up the X" for a few calls, until the gripper closes.

Both count model calls, not seconds, so a slow machine cannot trigger them. `kinematics(q)` returns the 4x4 flange pose
and the 6x7 Jacobian. Run `python rules.py` for the self-test (numpy only).
"""

import re
from collections import deque

import numpy as np


def _spread(points) -> float:
    return float(np.ptp(np.stack(points), axis=0).max())


class ClosePush:
    APPLIES = re.compile(r'\s*close the ', re.IGNORECASE)
    AFTER, WINDOW, STILL_M = 3, 4, 0.04  # calls before the first push, calls looked at, largest move that counts as still
    PUSH, REST, TRIES = 2, 4, 3  # chunks pushed, chunks given back to the model, pushes per episode
    STEP_M = 0.0035  # flange travel per action at 15 Hz

    def __init__(self, kinematics):
        self._fk = kinematics
        self._calls = self._push = self._rest = self._tries = 0
        self._seen = deque(maxlen=self.WINDOW)
        self._direction = None

    def direction(self, q) -> np.ndarray | None:
        """The push direction for this call, or None when the model acts."""
        self._calls += 1
        pose, _ = self._fk(q)
        self._seen.append(pose[:3, 3])
        if self._push:
            self._push -= 1
            return self._direction
        if self._rest:
            self._rest -= 1
            return None
        still = len(self._seen) == self.WINDOW and _spread(self._seen) < self.STILL_M
        if self._calls <= self.AFTER or self._tries >= self.TRIES or not still:
            return None
        self._direction = self._candidates(pose[:3, 2])[self._tries]
        self._tries += 1
        self._push, self._rest = self.PUSH - 1, self.REST
        self._seen.clear()
        return self._direction

    @staticmethod
    def _candidates(approach):
        """Along the hand, then the same direction level with the floor, then tilted down."""
        level = approach * [1, 1, 0]
        down = approach - [0, 0, 0.5]
        return [approach, level / max(np.linalg.norm(level), 1e-6), down / np.linalg.norm(down)]

    def path(self, q, direction, n: int) -> list[np.ndarray]:
        """n joint targets that move the flange STEP_M each and hold its orientation (damped least squares)."""
        q, out = np.array(q, dtype=float), []
        twist = np.r_[np.asarray(direction) * self.STEP_M, 0, 0, 0]
        for _ in range(n):
            _, jac = self._fk(q)
            q = q + np.clip(jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), twist), -0.1, 0.1)
            out.append(q)
        return out


class Regrasp:
    _PUT = re.compile(r'\s*(?:put|place|move)\s+the\s+(.+?)\s+(?:in or on|next to|inside|into|onto|in|on)\s+the\s+\S', re.IGNORECASE)
    AFTER, WINDOW, BOX_M = 3, 5, 0.05  # calls before the first try, calls looked at, box the flange must stay in
    OPEN = 0.05  # a gripper reading below this is fully open (a held object reads 0.15 to 0.64)
    HOLD, TRIES = 6, 2  # calls per try, tries per episode

    def __init__(self, kinematics, pick: str):
        self._fk, self._pick = kinematics, pick
        self._calls = self._left = self._tries = 0
        self._seen = deque(maxlen=self.WINDOW)

    @classmethod
    def pick_prompt(cls, prompt: str) -> str | None:
        m = cls._PUT.match(prompt)
        return f'pick up the {m[1]}' if m and ' and ' not in m[1].lower() else None  # one object only

    def prompt(self, q, grip: float, prompt: str) -> str:
        self._calls += 1
        self._seen.append(self._fk(q)[0][:3, 3])
        closed = grip >= self.OPEN
        if self._left:
            self._left = 0 if closed else self._left - 1
            if not self._left:
                self._seen.clear()
            return self._pick if self._left else prompt
        ready = self._calls > self.AFTER and self._tries < self.TRIES and len(self._seen) == self.WINDOW
        if closed or not ready or _spread(self._seen) >= self.BOX_M:
            return prompt
        self._tries += 1
        self._left = self.HOLD
        self._seen.clear()
        return self._pick


def _selftest():
    def fk(q):  # a toy arm whose flange position is its first three joints
        pose, jac = np.eye(4), np.zeros((6, 7))
        pose[:3, 3] = np.asarray(q)[:3]
        jac[:3, :3] = np.eye(3)
        jac[3:, 3:6] = np.eye(3)
        return pose, jac

    still = np.zeros(7)
    push = ClosePush(fk)
    fired = [push.direction(still) is not None for _ in range(30)]
    assert fired.index(True) == ClosePush.AFTER and sum(fired) == ClosePush.PUSH * ClosePush.TRIES, fired
    push = ClosePush(fk)
    assert not any(push.direction(still + 0.05 * i) is not None for i in range(30))
    end = ClosePush(fk).path(still, [0, 0, 1], 10)[-1]
    assert np.allclose(end[:3], [0, 0, 10 * ClosePush.STEP_M], atol=1e-3), end

    p = Regrasp.pick_prompt
    assert p('Put the can of mushrooms in or on the bowl') == 'pick up the can of mushrooms'
    assert p('place the red mug on the shelf.') == 'pick up the red mug'
    assert not any(map(p, ['Pick up the apple', 'Put the apple and the pear in the bin', 'close the drawer', '']))
    r = Regrasp(fk, 'pick')
    used = [r.prompt(still, 0.0, 'full') == 'pick' for _ in range(40)]
    assert used.index(True) == 4 and sum(used) == Regrasp.TRIES * Regrasp.HOLD, used
    r = Regrasp(fk, 'pick')
    assert not any(r.prompt(still, 0.24, 'full') == 'pick' for _ in range(40))  # holding something
    r = Regrasp(fk, 'pick')
    assert not any(r.prompt(still + 0.03 * i, 0.0, 'full') == 'pick' for i in range(40))  # moving
    print('rules: OK')


if __name__ == '__main__':
    _selftest()
