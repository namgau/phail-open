"""Fill the gripper key MolmoBot place demos leave out while the arm retreats after the release, only where that is safe.

Every run of steps with an arm command but no gripper command must have an OPEN command on both sides, and the measured
gripper must be open from the observation before the run to its end. Then the last command is carried forward.
Anything else returns a reason, and the episode is rejected. self-check: python grip_fill.py
"""
CLOSED_CMD, CLOSED_QPOS, TOL = 255.0, 0.824033, 0.05  # Robotiq command / joint when closed; open = within 5% of 0


def fill_gripper(acts, qpos):
    """Fills acts in place. Returns (number of filled steps, None) or (0, reason)."""
    miss = lambda i: isinstance(acts[i], dict) and "arm" in acts[i] and "gripper" not in acts[i]
    cmd = lambda i: acts[i]["gripper"][0] if 0 <= i < len(acts) and isinstance(acts[i], dict) and "gripper" in acts[i] else None
    runs, i = [], 0
    while i < len(acts):
        if miss(i):
            a = i
            while i + 1 < len(acts) and miss(i + 1): i += 1
            runs.append((a, i))
        i += 1
    for a, b in runs:
        before, after = cmd(a - 1), cmd(b + 1)
        if before is None or after is None: return 0, "gap_no_command_on_one_side"
        if max(abs(before), abs(after)) > TOL * CLOSED_CMD: return 0, "gap_command_not_open"
        obs = qpos[a - 1:b + 1]
        if len(obs) != b - a + 2 or not all(isinstance(q, dict) and "gripper" in q for q in obs): return 0, "gap_no_measured_gripper"
        if max(abs(q["gripper"][0]) for q in obs) > TOL * CLOSED_QPOS: return 0, "gap_gripper_not_open"
    for a, b in runs:
        for k in range(a, b + 1): acts[k]["gripper"] = list(acts[a - 1]["gripper"])
    return sum(b - a + 1 for a, b in runs), None


if __name__ == "__main__":
    def ep(before=0.0, after=0.0, obs=0.0, spike=None, n=12, gap=(5, 8), tail=True):
        A = [{}] + [{"arm": [0.0] * 7, "gripper": [255.0 if i < 3 else before]} for i in range(1, n)]
        for k in range(gap[0], gap[1] + 1): del A[k]["gripper"]
        for k in range(gap[1] + 1, n): A[k]["gripper"] = [after]
        Q = [{"arm": [0.0] * 7, "gripper": [0.8 if i < 4 else obs]} for i in range(n)]
        if spike is not None: Q[spike]["gripper"] = [0.3]
        return (A, Q) if tail else (A[:gap[1] + 1], Q[:gap[1] + 1])
    A, Q = ep(); assert fill_gripper(A, Q) == (4, None) and all("gripper" in a for a in A[1:]) and A[6]["gripper"] == [0.0]
    for kw, why in (({"before": 255.0}, "gap_command_not_open"), ({"after": 255.0}, "gap_command_not_open"),
                    ({"obs": 0.3}, "gap_gripper_not_open"), ({"spike": 7}, "gap_gripper_not_open"), ({"spike": 8}, "gap_gripper_not_open"),
                    ({"spike": 4}, "gap_gripper_not_open"), ({"tail": False}, "gap_no_command_on_one_side"),
                    ({"gap": (1, 2)}, "gap_no_command_on_one_side")):
        A, Q = ep(**kw); n_missing = sum("gripper" not in a for a in A)
        assert fill_gripper(A, Q) == (0, why), (kw, fill_gripper(A, Q))
        assert sum("gripper" not in a for a in A) == n_missing  # a rejected episode is left untouched
    A, Q = ep(); del Q[6]["gripper"]; assert fill_gripper(A, Q) == (0, "gap_no_measured_gripper")
    A = [{}, {"arm": [0], "gripper": [255.0]}]; assert fill_gripper(A, [{}, {}]) == (0, None)  # nothing to fill
    print("GRIP_FILL_OK")
