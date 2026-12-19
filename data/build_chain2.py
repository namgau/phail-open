"""11/12 r3: A2_CHAIN map for serve_chain2.py: instruction -> [[pick hint, place hint], ...] for every task of the given
sets that has pick_and_place subtasks (put / on / mug / put2 / group / colour / ...; "any" = its first object) or a spatial
success term (rel: "Put the X down to the left of the Y"). Hints are shown to the policy only; the rollout records the
original instruction. Names: partial_seg tables (rl_gen*.py + rl_gen5.py), the phrase the original instruction used.
usage: python3 build_chain2.py <out.json> <set_dir> ...     (run in ft/r2p/src, next to partial_seg.py)"""
import json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partial_seg as ps

PNP = re.compile(r"""pick_and_place\(object=\[([^\]]*)\], container="([^"]+)"(.*?)\)""")
REL = re.compile(r'func=object_(left_of|right_of|in_front_of|behind), params=\{"object": "([^"]+)", "reference_object": "([^"]+)"')
WORD = {'left_of': 'to the left of', 'right_of': 'to the right of', 'in_front_of': 'in front of', 'behind': 'behind'}


def name(table, key, orig, pick=lambda v: v):
    vs = sorted(table.get(key, ()), key=lambda v: -len(pick(v)))
    used = [v for v in vs if f' {ps.norm(pick(v))} ' in f' {ps.norm(orig)} ']
    return (used or vs or [None])[0]


def steps(src, orig):
    term = src.split('class Terminations')[1].split('@dataclass')[0]
    m = REL.search(term)
    if m:
        rel, o, r = m.groups(); x = name(ps.OBJ_NAMES, o, orig); c = name(ps.OBJ_NAMES, r, orig) or (name(ps.CONT_NAMES, r, orig, lambda v: v[1]) or (0, None))[1]
        return [[f'Pick up the {x}', f'Put the {x} down {WORD[rel]} the {c}']] if x and c else None
    out = []
    for objs, cont, rest in PNP.findall(src.split('subtasks =')[-1]):
        os_ = re.findall(r"""['"]([^'"]+)['"]""", objs)
        if '"any"' in rest: os_ = os_[:1]
        pc = name(ps.CONT_NAMES, cont, orig, lambda v: v[1])
        for o in os_:
            x = name(ps.OBJ_NAMES, o, orig)
            if not x or not pc: return None
            out.append([f'Pick up the {x}', f'Put the {x} {pc[0]} the {pc[1]}'])
    return out or None


if __name__ == '__main__':
    out, skipped = {}, 0
    for sd in sys.argv[2:]:
        for e in json.load(open(f'{sd}/_metadata/task_metadata.json')):
            s = steps(open(e['filename']).read(), e['instruction'])
            if s: out[e['instruction']] = s
            else: skipped += 1
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
    kinds = {}
    for sd in sys.argv[2:]:
        for e in json.load(open(f'{sd}/_metadata/task_metadata.json')):
            k = e.get('kind'); kinds.setdefault(k, [0, 0]); kinds[k][1] += 1; kinds[k][0] += e['instruction'] in out
    print(len(out), 'hinted,', skipped, 'without hints; per kind (hinted, all):', kinds)
    for k, v in list(out.items())[:8]: print(' ', k, '->', v)
