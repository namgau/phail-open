"""10/12 r2 train mix: the replay v4 chunks on disk (v4 group weights rescaled to 1 - SELF_W) + a2/r2_roll at SELF_W.
usage: python mix_r2.py <mix_lab.json> <lerobot home> <out.json> <self_w>"""
import json, os, re, sys

w = {g["name"]: g["weight"] for g in json.load(open(sys.argv[1]))}
home, out, sw = sys.argv[2], sys.argv[3], float(sys.argv[4])
grp = {"droid": "droid_real_v4", "pick": "pick", "pnp": "pnp", "nextto": "nextto", "color": "color"}
have = lambda n: os.path.isfile(os.path.join(home, "a2", n, "meta", "info.json"))
names = sorted(n for n in os.listdir(os.path.join(home, "a2")) if re.match(r"v4_[a-z]+_\d+$", n) and have(n))
g = {}
for n in names: g.setdefault(grp[re.match(r"v4_([a-z]+)_\d+$", n).group(1)], []).append("a2/" + n)
tot = sum(w[k] for k in g)
mix = [{"name": k, "weight": round((1 - sw) * w[k] / tot, 6), "repos": v} for k, v in g.items()]
assert have("r2_roll"), "no a2/r2_roll"
mix.append({"name": "r2_roll", "weight": round(1 - sum(x["weight"] for x in mix), 6), "repos": ["a2/r2_roll"]})
assert abs(sum(x["weight"] for x in mix) - 1) < 1e-6 and abs(mix[-1]["weight"] - sw) < 0.01 and len(mix) >= 3, mix
json.dump(mix, open(out, "w"), indent=1)
print({x["name"]: (x["weight"], len(x["repos"])) for x in mix}, flush=True)
