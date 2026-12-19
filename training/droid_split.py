"""DROID episodes reserved for the drift check. Training data must not contain any of them: every check here fails hard.

The drift set (a2/droid_drift) was made with `convert_a2.py --droid 30 --seed 0`, which tries at most 30 * 6 episode
numbers from random.Random(0 + 1) and keeps the first 30 usable ones. Which tries were usable is only known on the
volume, so all 180 are reserved. Episode numbers mean the same thing only within one dataset version, so every DROID row
must also name the drift set's dataset and revision. Scenes and sessions are not compared. self-check: python droid_split.py
"""
import json, os, random

DRIFT_SET = {"dataset": "cadene/droid_1.0.1",
             # Not logged when the drift set was made (27/11/2026, from `main`). Inferred: the Hub history shows no commit after
             # 2025-03-20, and main and tag v2.1 both point here (checked 29/11/2026).
             "revision": "56b622ac23335c2bb5909e1e3c72416033c65acf", "episodes": 30, "seed": 0}
N_EPISODES, DRIFT_N, DRIFT_SEED = 95600, DRIFT_SET["episodes"], DRIFT_SET["seed"]
NOT_DROID = {"molmobot-data", "robolab_a2", "robolab_expert"}  # any other source counts as DROID and must prove its version


def draws(n, seed):
    rng = random.Random(seed + 1)
    return [rng.randrange(N_EPISODES) for _ in range(n * 6)]


RESERVED = frozenset(draws(DRIFT_N, DRIFT_SEED))


def check_rows(rows, what):
    """Fails on a DROID row without the drift set's exact dataset and revision, or with a reserved episode. Returns their number."""
    for k in ("dataset", "revision"):
        if not DRIFT_SET.get(k): raise SystemExit(f"DROID OVERLAP CHECK: the drift set has no {k} recorded")
    rows = [r for r in rows if r.get("src") not in NOT_DROID]
    for r in rows:
        for k in ("dataset", "revision"):
            if r.get(k) != DRIFT_SET[k]:
                raise SystemExit(f"DROID OVERLAP CHECK: {what}: episode {r.get('episode')} has {k} {r.get(k)!r}, the drift set has {DRIFT_SET[k]!r}")
        if type(r.get("episode")) is not int: raise SystemExit(f"DROID OVERLAP CHECK: {what}: a DROID row has no episode number")
    bad = sorted({r["episode"] for r in rows} & RESERVED)
    if bad: raise SystemExit(f"DROID OVERLAP: {what} has {len(bad)} drift-check episodes: {bad[:10]}")
    return len(rows)


def check_repo(home, repo):
    """check_rows on the repo's source log, which must exist and not be empty."""
    path = os.path.join(home, os.path.dirname(repo), f"{repo.replace('/', '_')}_sources.jsonl")
    if not os.path.exists(path): raise SystemExit(f"DROID OVERLAP CHECK: no source log for {repo} ({path})")
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not rows: raise SystemExit(f"DROID OVERLAP CHECK: empty source log for {repo} ({path})")
    return check_rows(rows, repo)


if __name__ == "__main__":
    import tempfile

    def fails(f, *a):
        try: f(*a)
        except SystemExit as e: return str(e.code).startswith("DROID OVERLAP")
        return False

    some, free = min(RESERVED), next(e for e in range(N_EPISODES) if e not in RESERVED)
    row = lambda ep, **kw: {"src": "droid_1.0.1", "dataset": DRIFT_SET["dataset"], "revision": DRIFT_SET["revision"], "episode": ep, **kw}
    assert 170 < len(RESERVED) <= 180 and set(draws(5, 0)) <= RESERVED  # smaller drift sets are a prefix of the same draws
    assert check_rows([row(free), {"src": "molmobot-data"}, {"src": "robolab_a2"}], "ok") == 1
    bad = {"reserved": row(some), "other revision": row(free, revision="abc"), "other dataset": row(free, dataset="x/droid"),
           "no revision": {k: v for k, v in row(free).items() if k != "revision"}, "no dataset": {k: v for k, v in row(free).items() if k != "dataset"},
           "renamed source": {"src": "droid_100", "episode": free}, "no source": {"episode": free}, "no episode": row(None), "text episode": row(str(some))}
    for why, r in bad.items(): assert fails(check_rows, [row(free), r], why), why
    for k in ("dataset", "revision"):  # an unrecorded drift version fails too, even against a row that has none either
        old, DRIFT_SET[k] = DRIFT_SET[k], None
        assert fails(check_rows, [row(free)], k) and fails(check_rows, [], k), k
        DRIFT_SET[k] = old
    with tempfile.TemporaryDirectory() as home:
        os.makedirs(f"{home}/a2")
        def write(name, rows):
            with open(f"{home}/a2/a2_{name}_sources.jsonl", "w") as f: f.writelines(json.dumps(r) + "\n" for r in rows)
        write("clean", [row(free), {"src": "molmobot-data", "frames": 3}]); write("leak", [row(free), row(some)]); write("empty", [])
        assert check_repo(home, "a2/clean") == 1
        assert all(fails(check_repo, home, r) for r in ("a2/leak", "a2/empty", "a2/missing"))
    print("DROID_SPLIT_OK", len(RESERVED), "reserved,", DRIFT_SET["dataset"], DRIFT_SET["revision"][:10])
