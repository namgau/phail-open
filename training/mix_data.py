"""Weighted mix of LeRobot datasets for train_a2.py: each group gets its `weight` share of the samples, whatever its size.

mix.json: [{"name": "pick", "weight": 0.3, "repos": ["a2/v2_..._0", ...]}, ...]; weights must sum to 1. Within a group,
sampling is uniform over frames. self-check: python mix_data.py
"""
import bisect, json, math


def load_mix(path):
    groups = json.load(open(path))
    repos = [r for g in groups for r in g["repos"]]
    assert all(g["weight"] > 0 and g["repos"] for g in groups), "every group needs a positive weight and at least one repo"
    assert abs(sum(g["weight"] for g in groups) - 1) < 1e-6, "weights must sum to 1"
    assert len(repos) == len(set(repos)), "a repo is listed twice"
    return groups


class Mix:
    """Map-style dataset for a shuffling loader. One virtual epoch gives each group slots in proportion to its weight
    and is just long enough for every frame to appear; the groups that run out of frames repeat them."""

    def __init__(self, groups, weights):  # groups: one list of datasets per group
        self.parts = [d for g in groups for d in g]
        sizes = [sum(len(d) for d in g) for g in groups]
        assert min(sizes) > 0, sizes
        epoch = max(n / w for n, w in zip(sizes, weights))
        self.slots = [max(n, math.ceil(epoch * w - 1e-9)) for n, w in zip(sizes, weights)]
        self.sizes, self.starts, self.frames, k = sizes, [], [], 0
        for n in self.slots: self.starts.append(k); k += n
        self.total, k = k, 0
        self.group_frames = []
        for g in groups:
            self.group_frames.append(k)
            for d in g: self.frames.append(k); k += len(d)

    def __len__(self): return self.total

    def group(self, i): return bisect.bisect_right(self.starts, i) - 1

    def locate(self, i):
        i = i.__index__()
        if not 0 <= i < self.total: raise IndexError(i)
        g = self.group(i)
        f = self.group_frames[g] + (i - self.starts[g]) % self.sizes[g]
        p = bisect.bisect_right(self.frames, f) - 1
        return p, f - self.frames[p]

    def __getitem__(self, i):
        p, j = self.locate(i)
        return self.parts[p][j]


if __name__ == "__main__":
    import collections, random
    class D:
        def __init__(self, name, n): self.name, self.n = name, n
        def __len__(self): return self.n
        def __getitem__(self, j): assert 0 <= j < self.n; return self.name, j
    groups = [[D("pick0", 300), D("pick1", 370)], [D("place0", 5100), D("place1", 4900)], [D("droid", 900)]]
    for weights in ([0.3, 0.5, 0.2], [0.1, 0.1, 0.8], [0.6, 0.3, 0.1]):
        m = Mix(groups, weights)
        seen = {m[i] for i in range(len(m))}
        assert len(seen) == sum(len(d) for g in groups for d in g)  # every frame of every dataset appears
        share = [n / len(m) for n in m.slots]
        assert all(abs(a - b) < 1e-3 for a, b in zip(share, weights)), (share, weights)
        idx = random.Random(0).sample(range(len(m)), 6000)  # what a shuffling loader draws
        c = collections.Counter(m.group(i) for i in idx)
        assert all(abs(c[g] / 6000 - w) < 0.025 for g, w in enumerate(weights)), (c, weights)
        names = collections.Counter(m[i][0] for i in idx)
        assert abs(names["place0"] / (names["place0"] + names["place1"]) - 0.51) < 0.06, names  # frame-uniform inside a group
    try: m[len(m)]; raise SystemExit("no IndexError")
    except IndexError: pass
    print("MIX_OK")
