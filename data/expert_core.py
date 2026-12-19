"""The scripted pick-and-place expert of robolab_env_x.py, numpy only (self-check: python expert_core.py)."""
import json, math, os, re

import numpy as np

_CATF = os.path.join(os.environ.get('ROBOLAB_SRC', ''), 'assets/objects/object_catalog.json')
CAT = {o['name']: o for o in json.load(open(_CATF))} if os.path.exists(_CATF) else {}
# object=["a"] (2-object kinds) or object=['a'] / ['a', 'b'] (put / any: a python list repr)
PNP_C = re.compile(r'pick_and_place\(object=\[([^\]]*)\], container="([^"]+)"')
NAMES = re.compile(r"""['"]([^'"]+)['"]""")
REL_DIR = {'left_of': (0, 1), 'right_of': (0, -1), 'behind': (1, 0), 'in_front_of': (-1, 0)}  # robot frame: +x away, +y left
X_RANGE, Y_MAX = (0.32, 0.62), 0.32  # 11/12: below x 0.62 the straight-down grasp still reaches the table (9/12 log)
DOWN = np.array([0.0, -1.0, 0.0, 0.0])  # wxyz
V_FREE, V_CARRY, V_SLOW, NEAR, YAW_RATE = 0.25, 0.10, 0.08, 0.02, 1.2  # m/s, m/s, m/s, m, rad/s


def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# The expert plans at positronic's GRIPPER_SITE (where the recorded ee_pose it was calibrated on lives); the env's IK
# drives RoboLab's eef_frame = GRIPPER_SITE * ROBOLAB_EE_FRAME (positronic drivers/roboarm/models.py): -136.8 mm along
# the approach axis (z) and +90 deg about it.
EE_T, QZ90 = np.array([0.0, 0.0, -0.13682597739]), np.array([math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)])


def to_env(p, q):
    return np.asarray(p, float) + rot(q) @ EE_T, qmul(q, QZ90)


def from_env(p, q):
    qg = qmul(q, QZ90 * [1, -1, -1, -1])  # q * Rz(-90)
    return np.asarray(p, float) - rot(qg) @ EE_T, qg


def plan_task(meta_path, task_name):
    """[(object, kind, dest)] kind: 'in' (into/onto container or plate), 'on' (on an object), 'lift'"""
    e = next((m for m in json.load(open(meta_path)) if m['task_name'] == task_name), None)
    if e is None: return []
    src = open(e['filename']).read()
    term = src.split('class Terminations')[1].split('@dataclass')[0]
    subs = src.split('subtasks =')[-1]
    if 'object_picked_up' in term:
        return [(re.search(r'"object": "([^"]+)"', term).group(1), 'lift', None)]
    pnp = [(o, c) for objs, c in PNP_C.findall(subs) for o in NAMES.findall(objs)]
    if pnp:
        if '"logical": "any"' in term: pnp = pnp[:1]
        return [(o, 'in', c) for o, c in pnp]
    m = re.search(r'func=object_on_top, params=\{"object": "([^"]+)", "reference_object": "([^"]+)"', term)
    if m: return [(m.group(1), 'on', m.group(2))]
    m = re.search(r'func=object_(left_of|right_of|behind|in_front_of), params=\{"object": "([^"]+)", "reference_object": "([^"]+)"', term)
    if m: return [(m.group(2), m.group(1), m.group(3))]
    m = re.search(r'func=object_outside_of_and_on_surface, params=\{"object": \[\s*[\'"]([^\'"]+)[\'"]\s*\], "container": "([^"]+)"', term)
    if m: return [(m.group(1), 'out', m.group(2))]
    return []


def extents(name, quat):
    """full extents (x, y, z) along the world axes of the object's catalog box under its pose"""
    d = np.array(CAT[name]['dims']) if name in CAT else np.array([0.06, 0.06, 0.08])
    return np.abs(rot(quat)) @ d


def grasp_yaw(name, quat):
    """yaw (rad, |yaw| <= pi/2) that puts the eef y axis (finger closing axis) along the object's narrow horizontal side"""
    if name not in CAT: return 0.0
    d, R = np.array(CAT[name]['dims']), rot(quat)
    horiz = [i for i in range(3) if abs(R[2, i]) < 0.7]
    if len(horiz) < 2 or max(d[horiz]) / max(min(d[horiz]), 1e-3) < 1.2: return 0.0
    s = R[:, min(horiz, key=lambda i: d[i])]
    yaw = math.atan2(s[0], -s[1])  # eef y axis = Rz(yaw) (0, -1, 0) = (sin yaw, -cos yaw, 0)
    while yaw > math.pi / 2: yaw -= math.pi
    while yaw < -math.pi / 2: yaw += math.pi
    return yaw


class Expert:
    """One slot's pick-and-place state machine, planned at GRIPPER_SITE; step(poses, measured env eef pos) ->
    (target eef_frame pos env-local, quat wxyz, grip 0/1) for the env's IK."""

    def __init__(self, plan, start_pos, dt):
        """start_pos: the GRIPPER_SITE position (from_env of the measured eef pose)"""
        self.down = DOWN
        self.plan, self.dt, self.i, self.retries, self.log, self.zh = list(plan), dt, 0, 0, None, []
        self.cmd = np.array(start_pos, float); self.phase, self.t = 'pre', 0.0
        self.yaw, self.cy, self.grip, self.gz, self.z0 = 0.0, 0.0, 0.0, 0.035, None  # yaw: wanted, cy: commanded

    def _goal(self, poses):
        obj, kind, dest = self.plan[self.i]
        op, oq = poses[obj]
        h = extents(obj, oq)[2]
        if self.phase in ('pre', 'down'):
            self.yaw = grasp_yaw(obj, oq)
            # GRIPPER_SITE height for the grasp (the table top is z ~ 0, so the top is h): policy grasps sit 0-3.5 cm below
            # the top; below ~3.5 cm the fingertips hit the table (9/12 xtest2: a 2 cm box was never reached)
            self.gz = float(max(0.035, min(h - 0.02, 0.5 * h + 0.01))) - 0.01 * min(self.retries, 2)  # retry: 1 cm deeper
            if self.retries % 2: self.yaw = self.yaw - math.pi / 2 if self.yaw > 0 else self.yaw + math.pi / 2  # retry: other axis
        if self.phase == 'pre': return np.array([op[0], op[1], h + 0.12])
        if self.phase == 'down': return np.array([op[0], op[1], self.gz])
        if self.phase in ('close', 'open'): return self.cmd
        lift_z = 0.22
        if kind == 'lift': return np.array([self.cmd[0], self.cmd[1], lift_z])
        dp, dq = poses[dest]
        top = extents(dest, dq)[2]
        rel_z = top + (0.04 if kind == 'in' else 0.03) + self.gz
        k = sum(1 for o, kk, d in self.plan[:self.i] if d == dest and kk == kind)
        if kind in ('in', 'on') and len([1 for _, kk, d in self.plan if d == dest and kk == kind]) > 1:
            # 11/12 xtest6: every can dropped on the bin centre landed on the one before, so spread them over the footprint
            off = [(0.25, 0.25), (-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25)][k % 4]
            ed = extents(dest, dq)
            dp = np.array([dp[0] + off[0] * ed[0], dp[1] + off[1] * ed[1], dp[2]])
        if kind in REL_DIR or kind == 'out':
            dp = self.place_xy(poses, obj, kind, dest); rel_z = self.gz + 0.02  # set it down on the table
        carry_z = max(lift_z, rel_z + 0.06)
        if self.phase == 'lift': return np.array([self.cmd[0], self.cmd[1], carry_z])
        if self.phase == 'carry': return np.array([dp[0], dp[1], carry_z])
        if self.phase == 'lower': return np.array([dp[0], dp[1], rel_z])
        if self.phase == 'up': return np.array([self.cmd[0], self.cmd[1], carry_z])
        return self.cmd

    def reachable(self, poses):
        obj, _, dest = self.plan[self.i]
        return all(0.25 < poses[n][0][0] < 0.75 and abs(poses[n][0][1]) < 0.42 and -0.05 < poses[n][0][2] < 0.3
                   for n in (obj, dest) if n)

    def place_xy(self, poses, obj, kind, dest):
        """table spot for rel (beside the reference, toward the asked side) and out (beside the container, toward the robot centre)"""
        dp = np.array(poses[dest][0], float); ed, eo = extents(dest, poses[dest][1]), extents(obj, poses[obj][1])
        if kind == 'out':
            d = np.array([0.0, -1.0 if dp[1] > 0 else 1.0])
        else:
            d = np.array(REL_DIR[kind], float)
        gap = 0.5 * (abs(d[0]) * (ed[0] + eo[0]) + abs(d[1]) * (ed[1] + eo[1])) + 0.05
        xy = dp[:2] + d * gap
        return np.array([np.clip(xy[0], *X_RANGE), np.clip(xy[1], -Y_MAX, Y_MAX), 0.0])

    def step(self, poses, eef_pos):
        if self.i >= len(self.plan): return (*to_env(self.cmd, self.quat()), 0.0)
        self.t += self.dt
        if self.phase == 'pre' and not self.reachable(poses):  # 11/12: a bin off the table (z -0.63) threw the arm and hung the sim
            if self.log: self.log(f'skip {self.plan[self.i]}: out of reach')
            self.i += 1; self.retries = 0
            return self.step(poses, eef_pos) if self.i < len(self.plan) else (*to_env(self.cmd, self.quat()), 0.0)
        obj, kind, _ = self.plan[self.i]
        if self.phase in ('carry', 'lower') and np.linalg.norm(np.asarray(poses[obj][0][:2]) - self.cmd[:2]) > 0.08:
            # 11/12 s67: objects slipped out on the way and the arm went on empty; pick it up again
            if self.log: self.log(f'dropped {obj} in {self.phase} (retry {self.retries})')
            self.grip, self.t, self.zh = 0.0, 0.0, []
            if self.retries < 3: self.retries += 1; self.phase = 'pre'
            else: self.phase = 'up'
        goal = self._goal(poses)
        v = V_SLOW if self.phase in ('down', 'lower') else V_CARRY if self.phase in ('lift', 'carry') else V_FREE
        dy = self.yaw - self.cy  # turn the wrist gradually (9/12 xtest2: a 90 deg jump threw the arm and the scene)
        self.cy += float(np.clip(dy, -YAW_RATE * self.dt, YAW_RATE * self.dt))
        d = goal - self.cmd; n = np.linalg.norm(d)
        self.cmd = goal.copy() if n <= v * self.dt else self.cmd + d / n * v * self.dt
        reached = (np.linalg.norm(to_env(goal, self.quat())[0] - eef_pos) < NEAR and np.allclose(self.cmd, goal)  # eef_pos: env frame
                   and abs(self.yaw - self.cy) < 0.05)
        obj, kind, _ = self.plan[self.i]
        nxt = {'pre': 'down', 'down': 'close', 'close': 'lift', 'lift': 'carry', 'carry': 'lower', 'lower': 'open',
               'open': 'up', 'up': 'next'}
        if self.phase == 'close': self.grip = 1.0
        if self.phase == 'open': self.grip = 0.0
        timed = self.phase in ('close', 'open') and self.t >= 0.8
        if self.phase not in ('close', 'open'):  # 11/12 xtest5: the IK sags 1-1.5 cm, so NEAR alone waited 6 s every phase;
            k = max(2, int(0.4 / self.dt))       # the eef standing still 0.4 s at the final command counts as arrived
            self.zh = (self.zh + [np.array(eef_pos, float)])[-k:]
            timed = np.allclose(self.cmd, goal) and len(self.zh) >= k and np.linalg.norm(self.zh[0] - self.zh[-1]) < 0.002
        if reached or timed or self.t > 4.0:
            if self.phase == 'close': self.z0 = float(poses[obj][0][2])
            if self.phase == 'lift' and kind != 'lift' and float(poses[obj][0][2]) - self.z0 < 0.03 and self.retries < 3:
                self.retries += 1; self.phase, self.grip = 'pre', 0.0  # the grasp missed: open and try again
            elif self.phase == 'lift' and kind == 'lift':
                self.phase = 'hold'
            elif self.phase in nxt:
                self.phase = nxt[self.phase]
                if self.phase == 'next' and self.log:
                    self.log(f'placed {obj} at {np.round(poses[obj][0], 3)} dest {kind} {np.round(poses[self.plan[self.i][2]][0], 3) if self.plan[self.i][2] else None}')
            if self.phase == 'next':
                self.i += 1; self.phase, self.retries = 'pre', 0
            self.t, self.zh = 0.0, []
        return (*to_env(self.cmd, self.quat()), self.grip)

    def quat(self):
        return qmul([math.cos(self.cy / 2), 0, 0, math.sin(self.cy / 2)], self.down)


if __name__ == '__main__':  # fake world: the eef reaches its command at once; a closed gripper near the object carries it
    CAT.update({'box': {'dims': [0.04, 0.10, 0.06]}, 'bin': {'dims': [0.30, 0.14, 0.13]}})
    assert abs(abs(grasp_yaw('box', np.array([1.0, 0, 0, 0]))) - math.pi / 2) < 1e-6  # narrow side along x: fingers (eef y) need yaw +-90
    poses = {'box': (np.array([0.5, 0.1, 0.0]), np.array([1.0, 0, 0, 0])), 'bin': (np.array([0.55, -0.2, 0.0]), np.array([1.0, 0, 0, 0]))}
    x = Expert([('box', 'in', 'bin')], [0.36, 0.0, 0.335], 1 / 15)
    eef, held, phases = to_env([0.36, 0.0, 0.335], DOWN)[0], False, []
    pe, qe = to_env([0.36, 0.0, 0.335], DOWN); assert np.allclose(from_env(pe, qe)[0], [0.36, 0.0, 0.335]) and np.allclose(abs(qmul(from_env(pe, qe)[1], DOWN * [1, -1, -1, -1])[0]), 1)
    for _ in range(1500):
        p, q, g = x.step(poses, eef); eef = p.copy(); tip = from_env(p, q)[0]
        assert np.allclose(tip, x.cmd, atol=1e-9) and eef[2] > tip[2] + 0.13  # env eef sits 13.7 cm above the grip point
        if g > 0.5 and np.linalg.norm(tip[:2] - poses['box'][0][:2]) < 0.02 and tip[2] < 0.06: held = True
        if g < 0.5 and held: held = False; poses['box'] = (np.array([tip[0], tip[1], 0.0 if abs(tip[1] + 0.2) > 0.07 else 0.13]), poses['box'][1])
        if held: poses['box'] = (tip - [0, 0, x.gz], poses['box'][1])
        if not phases or phases[-1] != x.phase: phases.append(x.phase)
    assert x.i == 1 and np.linalg.norm(poses['box'][0][:2] - poses['bin'][0][:2]) < 0.01, (x.i, poses['box'], phases)
    assert phases[:9] == ['pre', 'down', 'close', 'lift', 'carry', 'lower', 'open', 'up', 'pre'], phases
    import tempfile
    cases = [  # (subtasks, terminations) as rl_gen2/rl_gen3 write them -> plan
        ("[pick_and_place(object=['red_block'], container=\"bowl\", logical=\"all\", score=1.0)]",
         "func=object_in_container, params={\"object\": ['red_block'], \"container\": \"bowl\"}", [('red_block', 'in', 'bowl')]),
        ("[pick_and_place(object=[\"a\"], container=\"b1\", score=1.0), pick_and_place(object=[\"c\"], container=\"b2\", score=1.0)]",
         "func=object_in_container", [('a', 'in', 'b1'), ('c', 'in', 'b2')]),
        ("[pick_and_place(object=['a', 'c'], container=\"bin\", logical=\"any\", score=1.0)]", "\"logical\": \"any\"", [('a', 'in', 'bin')]),
        ("[Subtask(name=\"pick\", conditions=[partial(object_grabbed, object=\"a\")], logical=\"all\", score=1.0)]",
         "func=object_on_top, params={\"object\": \"a\", \"reference_object\": \"b\", \"require_gripper_detached\": True}", [('a', 'on', 'b')]),
        ("[]", "func=object_picked_up, params={\"object\": \"a\", \"surface\": \"table\"}", [('a', 'lift', None)]),
        ("[]", "func=object_left_of, params={\"object\": \"a\", \"reference_object\": \"b\", \"frame_of_reference\": \"robot\"}", [('a', 'left_of', 'b')]),
        ("[]", "func=object_outside_of_and_on_surface, params={\"object\": ['a'], \"container\": \"bin\", \"surface\": \"table\"}", [('a', 'out', 'bin')])]
    xr = Expert([('box', 'left_of', 'bin')], [0.36, 0.0, 0.335], 1 / 15)
    far = dict(poses, bin=(np.array([0.9, 0.1, -0.63]), np.array([1.0, 0, 0, 0])))
    assert not xr.reachable(far) and xr.reachable(poses)
    assert xr.place_xy(poses, 'box', 'left_of', 'bin')[1] > poses['bin'][0][1] + 0.1  # beside the bin, on its +y side
    assert xr.place_xy(poses, 'box', 'out', 'bin')[1] > poses['bin'][0][1] + 0.1  # bin at -y: out toward +y
    with tempfile.TemporaryDirectory() as t:
        for i, (subs, term, _) in enumerate(cases):
            open(f'{t}/T{i}.py', 'w').write(f'class Terminations:\n    success = DoneTerm({term})\n\n\n@dataclass\nclass T{i}(Task):\n    subtasks = {subs}\n')
        json.dump([{'task_name': f'T{i}', 'filename': f'{t}/T{i}.py'} for i in range(len(cases))], open(f'{t}/m.json', 'w'))
        for i, (_, _, want) in enumerate(cases):
            assert plan_task(f'{t}/m.json', f'T{i}') == want, (i, plan_task(f'{t}/m.json', f'T{i}'))
    print('EXPERT_OK', phases)
