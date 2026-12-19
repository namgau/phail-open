"""robolab_env.py (written by make_env.py), unchanged, plus a scripted
pick-and-place expert that drives the arm from the sim's ground truth. The policy's commands are ignored; each control
step the expert moves a Cartesian target (top-down grasp, fingers across the object's narrow side) and solves it with
the env's own pose IK. The joint targets and grip it applied are recorded in the gt_state as
gt_state.a2expert.{joints,grip} (the value recorded at frame i+1 is the command applied after frame i), so the
converter takes them as the action labels. Success is RoboLab's own verdict on the ORIGINAL instruction.
Tasks: pick (lift), and every pick_and_place list (put / on / put2 / order / group / colour / seq3 / split; "any" =
its first object); stack (object on an object). Others (tower, takeout, takeplace) are left to the policy.
Calibrated 9/12 from 219 policy grasps: eef down = quat wxyz (0, -1, 0, 0); the fingers close along the eef y axis;
the table top is z ~ 0 env-local; grasps sit ~2-5 cm below the object's top.
Run exactly like robolab_env.py (same launcher, same args); A2_TASK_META must point at the set's metadata."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import robolab_env as RE  # noqa: E402  (its module body parses the args and starts the sim app)
import torch  # noqa: E402

from expert_core import Expert, from_env, plan_task  # noqa: E402


class ExpertEnv(RE.RobolabEnv):
    def reset(self, token, slots=None):
        out = super().reset(token, slots)
        plan = plan_task(os.environ['A2_TASK_META'], self._meta['task_name'])
        pos, quat = self._eef_pose()
        self._x = [Expert(plan, from_env(pos[s].cpu().numpy(), quat[s].cpu().numpy())[0], self._control_dt) if plan else None
                   for s in range(self._num_envs)]
        self._xphase = [None] * self._num_envs
        for x in self._x:
            if x: x.log = lambda m: print(f'a2expert: {m}', file=sys.stderr, flush=True)
        print(f'a2expert: {self._meta["task_name"]} plan {plan} home grip site {from_env(pos[0].cpu().numpy(), quat[0].cpu().numpy())[0].round(3)} eef {pos[0].cpu().numpy().round(3)} '
              f'quat {quat[0].cpu().numpy().round(3)}', file=sys.stderr, flush=True)
        return out

    def _joint_targets(self, commands):
        targets = super()._joint_targets(commands)
        xs = getattr(self, '_x', None)
        if not xs or not any(xs): return targets
        pos, quat = self._eef_pose()
        tp, tq, slots = pos.clone(), quat.clone(), []
        poses = {}
        for name in self._objects:
            p, q = self._world.get_pose(name, is_relative=True)
            poses[name] = (p.cpu().numpy(), q.cpu().numpy())
        for s, x in enumerate(xs):
            if x is None: continue
            p, q, g = x.step({n: (v[0][s], v[1][s]) for n, v in poses.items()}, pos[s].cpu().numpy())
            tp[s] = torch.as_tensor(p, dtype=tp.dtype, device=tp.device)
            tq[s] = torch.as_tensor(q, dtype=tq.dtype, device=tq.device)
            self._grip[s] = g; slots.append(s)
            if (x.i, x.phase) != self._xphase[s]:
                self._xphase[s] = (x.i, x.phase)
                print(f'a2expert: slot {s} obj {x.i} {x.phase} cmd {np.round(p, 3)} eef {pos[s].cpu().numpy().round(3)} '
                      f'yaw {x.yaw:.2f}', file=sys.stderr, flush=True)
        targets[slots] = self._solve_ik(tp, tq, slots)
        self._xcmd = (targets.cpu().numpy(), self._grip.cpu().numpy().copy())
        return targets

    def _gt_state(self, *, reset):
        states = super()._gt_state(reset=reset)
        if reset or getattr(self, '_xcmd', None) is None:  # every frame carries the keys; a reset frame: no command yet
            self._xcmd = (self._measured_q().cpu().numpy(), np.zeros(self._num_envs, np.float32))
        for s, st in enumerate(states):
            st['.a2expert.joints'] = np.asarray(self._xcmd[0][s], np.float32)
            st['.a2expert.grip'] = float(self._xcmd[1][s])
        return states


RE.RobolabEnv = ExpertEnv

if __name__ == '__main__':
    RE.main()
