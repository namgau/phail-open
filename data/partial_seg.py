# Single-object demos cut from FAILED multi-object RoboLab rollouts of our generated tasks.
# RoboLab's subtask tracker checks pick_and_place subtasks one at a time, in task order: group g's progress file
# gt_state.progress.<g>.<obj>.<k>.<pred>.parquet ends True once <obj> is in its container with the gripper detached.
# Segment g = from the end of segment g-1 (or the episode start) to that moment, relabelled
# "Put the <obj> in/on the <container>", kept only if the gripper touched no other graspable object in the window and
# the container stays upright and in place up to 1 s after, the object stays put for that 1 s, the segment lasts >= 2 s (an object resting in the container from the start is no demo) and
# the new instruction is no benchmark / G3 instruction (same banned set as rl_gen2.py).
# usage (dry run / self-check): partial_seg.py <eval_dir> ...
import ast, glob, json, os, re, sys
import numpy as np, pyarrow.parquet as pq

P = os.environ['PHAIL_ROOT']
A = f'{P}/a2_lora'
SRC = os.environ['ROBOLAB_SRC']
# rl_gen5.py reads sys.argv at import: take its name tables literally.
def _tables(f):
    return {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(open(f).read()).body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ('G', 'IN', 'ON', 'MUG')}
OBJ_NAMES, CONT_NAMES = {}, {}
_T = _tables(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rl_gen5.py'))
for k, v in _T['G'].items(): OBJ_NAMES.setdefault(k, set()).add(v[0])
for k, v in list(_T['IN'].items()) + list(_T['MUG'].items()): CONT_NAMES.setdefault(k, set()).add(('in', v))
for k, v in _T['ON'].items(): CONT_NAMES.setdefault(k, set()).add(('on', v))
# objects of older generator versions, named as their own pick tasks name them
for k, v in {'milkjug_a01': 'milk jug', 'naturalbostonroundbottle_a01': 'small round bottle', 'soup_can': 'soup can',
             'whitepackerbottle_a01': 'small white bottle', 'whitepackerbottle_a03': 'large white bottle',
             'smartphone': 'phone', 'lemon_02': 'small lemon'}.items(): OBJ_NAMES.setdefault(k, set()).add(v)

norm = lambda s: ' '.join(re.findall(r'[a-z0-9]+', s.lower()))
_bench = json.load(open(f'{SRC}/robolab/tasks/_metadata/task_metadata.json'))
BANNED = {norm(v) for m in _bench for v in list((m.get('instruction_variants') or {}).values()) + [m['instruction']]}
_heldout = f'{A}/robolab_v2/_metadata/task_metadata.json'  # our held-out test set, when there is one
if os.path.exists(_heldout): BANNED |= {norm(m['instruction']) for m in json.load(open(_heldout))}
# The second held-out test set too: its instructions, and its single-object (object, container) pairs are never made
G3B_PAIRS = set()
if os.path.exists(f'{A}/robolab_g3b/_metadata/task_metadata.json'):
    for m in json.load(open(f'{A}/robolab_g3b/_metadata/task_metadata.json')):
        BANNED.add(norm(m['instruction']))
        pr = re.findall(r"pick_and_place\(object=\[([^\]]*)\], container=\"([^\"]+)\"", open(m['filename']).read().split('subtasks =')[-1])
        if len(pr) == 1 and len(re.findall(r"['\"]([^'\"]+)['\"]", pr[0][0])) == 1:
            G3B_PAIRS.add((re.findall(r"['\"]([^'\"]+)['\"]", pr[0][0])[0], pr[0][1]))
PNP = re.compile(r'pick_and_place\(object=\["([^"]+)"\], container="([^"]+)"')


def _ts_true_from(path):
    """emitted world ts where the final run of True starts, or None if the file does not end True."""
    t = pq.read_table(path, columns=['ts.emitted.world', 'value']).to_pydict()
    v, ts = t['value'], t['ts.emitted.world']
    if not v or not v[-1]: return None
    i = len(v) - 1
    while i > 0 and v[i - 1]: i -= 1
    return ts[i]


def _touched(d, obj, t0, t1):
    f = f'{d}/gt_state.objects.{obj}.gripper_contact.parquet'
    if not os.path.exists(f): return False
    t = pq.read_table(f, columns=['ts.emitted.world', 'value']).to_pydict()
    ts, v = np.array(t['ts.emitted.world']), np.array([bool(np.any(x)) for x in t['value']])
    return bool(v[(ts > t0) & (ts <= t1)].any())


def _pose(d, o):
    f = f'{d}/gt_state.objects.{o}.pose.parquet'
    if not os.path.exists(f): return None, None
    t = pq.read_table(f, columns=['ts.emitted.world', 'value']).to_pydict()
    return np.array(t['ts.emitted.world']), np.array(t['value'])  # value: x y z qw qx qy qz


def stable(d, cont, ta, tb, max_tilt=35, max_xy=0.08):
    """container upright (tilt <= max_tilt deg) and not shoved (xy <= max_xy m) over (ta, tb]. 9/12: the sim can flip a
    bowl when an object drops on its rim, and object_in_container is True for that instant (s19 ep 19)."""
    ts, v = _pose(d, cont)
    if v is None: return False
    v = v[(ts > ta) & (ts <= tb)]
    if not len(v): return False
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (v[:, 4] ** 2 + v[:, 5] ** 2), -1, 1)))
    return bool(tilt.max() <= max_tilt and np.linalg.norm(v[:, :2] - v[0, :2], axis=1).max() <= max_xy)


def settled(d, obj, t1, hold=1e9, max_move=0.06):
    """the object moves <= max_move sideways for `hold` ns after t1 (and the episode lasts that long); it may still drop
    10-17 cm into the container (released above it), so z is not checked"""
    ts, v = _pose(d, obj)
    if v is None or ts[-1] < t1 + hold: return False
    i, j = np.searchsorted(ts, t1), np.searchsorted(ts, t1 + hold)
    return bool(np.linalg.norm(v[i:j + 1, :2] - v[i, :2], axis=1).max() <= max_move)


def success_ok(d, st):
    """a success whose containers / reference objects stayed upright and in place all episode"""
    m = re.search(r'(robolab_r1_s\d+)', d)
    tf = m and f'{A}/{m.group(1)}/tasks/{st.get("eval.task")}.py'
    if not tf or not os.path.exists(tf): return True  # older sets (robolab_s1..3): no task file to read, keep as before
    term = open(tf).read().split('class Terminations')[1].split('@dataclass')[0]
    return all(stable(d, c, -1, float('inf')) for c in re.findall(r'"(?:container|reference_object)": "([^"]+)"', term))


def instruction(obj, cont, orig):
    """new instruction using the phrases the original instruction `orig` used; None if unknown or banned"""
    if (obj, cont) in G3B_PAIRS: return None  # a G3b single-object test task
    o = norm(orig)
    xs = [x for x in OBJ_NAMES.get(obj, ()) if f' {norm(x)} ' in f' {o} '] or sorted(OBJ_NAMES.get(obj, ()))  # group tasks name no object
    cs = [pc for pc in CONT_NAMES.get(cont, ()) if f' {norm(pc[1])} ' in f' {o} '] or sorted(CONT_NAMES.get(cont, ()))
    if not xs or not cs: return None
    x = max(xs, key=len); prep, c = max(cs, key=lambda pc: len(pc[1]))
    for s in (f'Put the {x} {prep} the {c}', f'Place the {x} {prep} the {c}',
              f'Move the {x} {"into" if prep == "in" else "onto"} the {c}'):
        if norm(s) not in BANNED: return s
    return None


def segments(d, st):
    """[(t0, t1, instruction)] for a failed episode dir d (static.json dict st); t0 exclusive, t1 inclusive, world ts.
    RoboLab's own tracker first (multi-object tasks); else hindsight placements (any task kind)."""
    return tracked(d, st) or hindsight(d, st)


def _cat():
    global CAT
    if 'CAT' not in globals():
        CAT = {o['name']: o for o in json.load(open(f'{SRC}/assets/objects/object_catalog.json'))}
    return CAT


def _inside(p, c, dims):
    """object position p within the middle 80% of container c's footprint and not far above / below it"""
    return np.linalg.norm(p[:2] - c[:2]) < 0.4 * min(dims[0], dims[1]) and -0.03 < p[2] - c[2] < dims[2] + 0.06


def _at(ts, v, t):
    return v[max(0, np.searchsorted(ts, t, side='right') - 1)]


def hindsight(d, st):
    """10/12: hindsight relabel. Any graspable object X that the gripper last released at t1, that then stays put 1 s
    inside container Y's footprint (Y upright and in place all along up to t1 + 1 s) and was not inside Y at the start ->
    segment "Put the X in/on the Y" from the previous release (or the episode start) to t1, with the same filters as
    tracked(): >= 2 s, no other graspable object touched in the window, instruction not banned."""
    m = re.search(r'(robolab_r1_s\d+)', d)
    if not m or not str(st.get('eval.task', '')).startswith('A2') or str(st.get('eval.success')) == 'True': return []
    cat = _cat()
    objs = {os.path.basename(f).split('.')[2] for f in glob.glob(f'{d}/gt_state.objects.*.pose.parquet')}
    conts = [c for c in objs if c in CONT_NAMES and c in cat]
    graspable = {os.path.basename(f).split('.')[2] for f in glob.glob(f'{d}/gt_state.objects.*.gripper_contact.parquet')} & set(OBJ_NAMES)
    rel = []
    for o in graspable - set(conts):
        t = pq.read_table(f'{d}/gt_state.objects.{o}.gripper_contact.parquet', columns=['ts.emitted.world', 'value']).to_pydict()
        v = np.array([bool(np.any(x)) for x in t['value']])
        if v.any(): rel.append((t['ts.emitted.world'][int(np.where(v)[0][-1])], o))
    t0 = pq.read_table(f'{d}/image.exterior.frames.parquet', columns=['ts.emitted.world']).column(0)[0].as_py() - 1
    out = []
    for t1, o in sorted(rel):
        if t1 - t0 >= 2e9 and settled(d, o, t1) and not any(_touched(d, x, t0, t1) for x in graspable - {o}):
            tp, pv = _pose(d, o)
            for c in conts:
                tc, cv = _pose(d, c)
                dims = cat[c]['dims']
                if _inside(_at(tp, pv, t1 + 1e9)[:3], _at(tc, cv, t1 + 1e9)[:3], dims) and \
                        not _inside(pv[0][:3], cv[0][:3], dims) and stable(d, c, -1, t1 + 1e9):
                    ins = instruction(o, c, st['task'])
                    if ins: out.append((t0, t1, ins)); break
        t0 = max(t0, t1)
    return out


def tracked(d, st):
    m = re.search(r'(robolab_r1_s\d+)', d)
    task = str(st.get('eval.task', ''))
    if not m or not task.startswith('A2') or str(st.get('eval.success')) == 'True': return []
    tf = f'{A}/{m.group(1)}/tasks/{task}.py'
    if not os.path.exists(tf): return []
    subs = PNP.findall(open(tf).read().split('subtasks =')[-1])
    if len(subs) < 2: return []
    graspable = {os.path.basename(f).split('.')[2] for f in glob.glob(f'{d}/gt_state.objects.*.gripper_contact.parquet')} & set(OBJ_NAMES)
    t0 = pq.read_table(f'{d}/image.exterior.frames.parquet', columns=['ts.emitted.world']).column(0)[0].as_py() - 1
    out = []
    for g, (obj, cont) in enumerate(subs):
        fs = sorted(glob.glob(f'{d}/gt_state.progress.{g}.{obj}.*.parquet'))
        if not fs or not fs[-1].endswith('object_in_container.parquet'): break
        t1 = _ts_true_from(fs[-1])
        if t1 is None: break
        ins = instruction(obj, cont, st['task'])
        if ins and t1 - t0 >= 2e9 and stable(d, cont, t0, t1 + 1e9) and settled(d, obj, t1) and                 not any(_touched(d, o, t0, t1) for o in graspable - {obj}):
            out.append((t0, t1, ins))
        t0 = t1
    return out


if __name__ == '__main__':
    assert instruction('mustard_bottle', 'wooden_bowl', 'Put the mustard bottle in the wooden bowl and the blue block in the bowl') == 'Put the mustard bottle in the wooden bowl'
    assert instruction('canned_tuna', 'bin_a03', 'Put the can of tuna and the lemon in the metal bin') == 'Put the can of tuna in the metal bin'
    assert instruction('canned_tuna', 'bin_a03', 'Put the lemon in the bowl').endswith(' bin')  # 10/12: unnamed object / container fall back to catalog names (hindsight)
    assert instruction('green_block', 'plate_large', 'Move all the blocks to the large plate') == 'Put the green block on the large plate'
    n_ep = n_seg = 0
    for s in sorted(e for r in sys.argv[1:] for e in glob.glob(f'{r}/**/static.json', recursive=True)):
        st, d = json.load(open(s)), os.path.dirname(s)
        segs = segments(d, st); n_ep += 1; n_seg += len(segs)
        tr = tracked(d, st); hs = hindsight(d, st)  # agreement: tracker segments that hindsight misses / adds
        if tr: print('AGREE' if {x[2] for x in tr} <= {x[2] for x in hs} else 'HIND_MISSES', [x[2] for x in tr], [x[2] for x in hs])
        for t0, t1, ins in segs:
            print(d.split('evals/')[-1], f'{(t1 - t0) / 1e9:.1f}s', ins, '| was:', st['task'])
        if str(st.get('eval.success')) == 'True' and not success_ok(d, st): print('UNSTABLE success', d.split('evals/')[-1], st['task'])
    print('episodes', n_ep, 'segments', n_seg)
