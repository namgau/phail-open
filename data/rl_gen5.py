#!/usr/bin/env python3
"""Generates RoboLab-style training tasks for pi0.5 self-play: our own scenes (empty table + sampled poses) and our own
instructions, built from objects in RoboLab's catalog. Kinds: pick, put (in), on (plate), put2, order (A then B), any
(A or B), group (all the <category/colour> + distractors), stack (A on B), tower (3 blocks), takeout (out of a
container), rel (left of / right of / in front of / behind), mug (thin object into a mug). Success = RoboLab's own
predicates. Never used: benchmark tasks, benchmark scenes or layouts, the DROID-lab scene. A task is dropped when its
instruction is one of the benchmark's phrasings or its target asset set equals a benchmark task's.
usage: rl_gen5.py <out_dir> <seed> [n_tasks=30]    writes tasks/, scenes/, _metadata/task_metadata.json, OVERLAP_PROOF.json
env: PHAIL_ROOT, ROBOLAB_SRC, A2_KINDS (restrict the kinds), A2_BAN_META (more task_metadata.json to stay away from)
"""
import glob, json, math, os, random, re, sys

SRC = os.environ['ROBOLAB_SRC']
A = f"{os.environ['PHAIL_ROOT']}/a2_lora"
OUT = os.path.abspath(sys.argv[1]); SEED = int(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 30
OBJ = f'{SRC}/assets/objects'

# name: (phrase, category, colour). Graspable: second-smallest side <= ~8.5 cm (Robotiq 2F-85) or a benchmark pick object.
G = {
    'avocado01': ('avocado', 'fruit', 'green'), 'banana': ('banana', 'fruit', 'yellow'),
    'lemon_01': ('lemon', 'fruit', 'yellow'), 'lime01': ('lime', 'fruit', 'green'), 'orange_01': ('orange', 'fruit', 'orange'),
    'pumpkinsmall': ('small pumpkin', 'vegetable', 'orange'), 'red_onion': ('red onion', 'vegetable', 'red'),
    'blue_block': ('blue block', 'block', 'blue'), 'green_block': ('green block', 'block', 'green'),
    'red_block': ('red block', 'block', 'red'), 'yellow_block': ('yellow block', 'block', 'yellow'),
    'rubiks_cube': ('rubiks cube', 'toy', None), 'crabbypenholder': ('crab toy', 'toy', 'red'),
    'bbq_sauce_bottle': ('bbq sauce bottle', 'condiment', 'red'), 'mayonnaise_bottle': ('mayonnaise bottle', 'condiment', 'white'),
    'mustard_bottle': ('mustard bottle', 'condiment', 'yellow'), 'ranch_dressing': ('ranch dressing bottle', 'condiment', 'white'),
    'ketchup_bottle': ('ketchup bottle', 'condiment', 'red'),
    'canned_tuna': ('can of tuna', 'can', None), 'tomato_sauce_can': ('can of tomato sauce', 'can', 'red'),
    'tomato_soup_can': ('can of tomato soup', 'can', 'red'), 'spam_can': ('can of spam', 'can', 'blue'),
    'yogurt_cup': ('yogurt cup', 'food', 'red'), 'butter': ('butter box', 'box', 'yellow'),
    'frozen_vegetable_block': ('frozen vegetable block', 'box', 'green'), 'raisin_box': ('raisin box', 'box', 'red'),
    'milk_carton': ('milk carton', 'carton', None), 'orange_juice_carton': ('orange juice carton', 'carton', 'orange'),
    'computer_mouse': ('computer mouse', 'electronics', 'black'), 'remote_control': ('remote control', 'electronics', 'black'),
    'dry_erase_marker': ('marker', 'stationery', 'black'), 'whitepackerbottle_a02': ('white plastic bottle', 'bottle', 'white'),
    'spoon_big': ('metal spoon', 'utensil', None), 'fork_small': ('fork', 'utensil', 'white'),
    # v1's unused objects (rl_gen.py)
    'chocolate_pudding_mix': ('pudding box', 'box', None), 'corn_can': ('can of corn', 'can', None),
    'cream_cheese': ('cream cheese', 'food', None), 'green_beans_can': ('can of green beans', 'can', 'green'),
    'jello': ('jello box', 'box', None), 'parmesan_cheese_canister': ('parmesan canister', 'food', None),
    'peas_and_carrots': ('can of peas and carrots', 'can', None), 'pineapple_slices_can': ('can of pineapple', 'can', None),
    'pitted_cherries': ('can of cherries', 'can', None), 'popcorn_box': ('popcorn box', 'box', None),
    'canned_peaches': ('can of peaches', 'can', None), 'canned_mushrooms': ('can of mushrooms', 'can', None),
    'measuring_spoon': ('yellow measuring spoon', 'utensil', 'yellow'),
    # 8/12 evening: more catalog objects; each passed ft/usdcheck (RigidBodyAPI on the root prim, colliders, mass <= 1 kg,
    # second side <= 8.5 cm), the check that flags all 7 known-bad objects (apple, red_bell_pepper, snickers_bar, ...)
    'lemon_02': ('small lemon', 'fruit', 'yellow'), 'soup_can': ('soup can', 'can', None),
    'naturalbostonroundbottle_a01': ('small round bottle', 'bottle', None), 'naturalbostonroundbottle_a02': ('large round bottle', 'bottle', None),
    'whitepackerbottle_a01': ('small white bottle', 'bottle', 'white'), 'whitepackerbottle_a03': ('large white bottle', 'bottle', 'white'),
    'milkjug_a01': ('milk jug', 'carton', 'white'), 'frozen_waffles': ('waffle box', 'box', None), 'spaghetti': ('spaghetti box', 'box', None),
    'smartphone': ('phone', 'electronics', 'black'), 'foam_roller': ('foam roller', 'toy', None),
    'measuring_cups': ('measuring cups', 'utensil', None), 'spoon_small': ('small spoon', 'utensil', None),
    'fork_big': ('large fork', 'utensil', 'white'), 'spatula_05': ('wooden spatula', 'utensil', None),
    # rl_gen5: exam objects (ft/usdcheck: RigidBodyAPI on root, colliders, mass set)
    'hammer_1': ('hammer', 'hammer', 'yellow'), 'hammer_3': ('red hammer', 'hammer', 'red'), 'hammer_6': ('blue hammer', 'hammer', 'blue'),
    'hammer_2': ('wooden hammer', 'hammer', None), 'keyboard': ('keyboard', 'electronics', 'black'),
    'lizard_figurine': ('lizard figurine', 'toy', 'green'), 'cheez_it': ('cheez-it box', 'snack', 'red'),
    'chocolate_pudding': ('chocolate pudding', 'snack', None), 'sugar_box': ('sugar box', 'box', None),
    'glasses': ('glasses', 'accessory', 'black'), 'cordless_drill': ('cordless drill', 'tool', 'yellow'),
    'spring_clamp': ('spring clamp', 'tool', None), 'ladle': ('ladle', 'utensil', None), 'spoon_1': ('spoon', 'utensil', None),
    'wooden_spoons': ('wooden spoons', 'utensil', None), 'pomegranate01': ('pomegranate', 'fruit', 'red'),
    'coffee_can': ('coffee can', 'can', None), 'bagel_00': ('bagel', 'food', None),
}
IN = {'bowl': 'bowl', 'serving_bowl': 'metal bowl', 'wooden_bowl': 'wooden bowl', 'blackandbrassbowl_large': 'large black bowl',
      'blackandbrassbowl_small': 'black bowl', 'plasticpail_a02': 'green pail', 'plasticpail_a01': 'plastic pail',
      'bin_b03': 'small metal bin', 'bin_a03': 'metal bin', 'bin_a04': 'long metal bin', 'grey_bin': 'grey bin'}
FIX = {'grey_bin': ('assets/fixtures/grey_bin.usd', [0.245, 0.245, 0.10], 0.007, 0.05)}  # fixture: usd, dims, scale, z (as the exam scenes)
MUG = {'mug': 'mug', 'ceramic_mug': 'ceramic mug'}  # receptacles only for kind mug
THIN = ['dry_erase_marker', 'spoon_big', 'spoon_small', 'fork_small', 'fork_big', 'spatula_05', 'measuring_spoon', 'spoon_1', 'wooden_spoons', 'ladle']
# rl_gen4: apple_01 dropped (ft/usdcheck flags apple; roll_r2 EXCL=apple)
REL = {'left_of': ['to the left of', 'on the left side of'], 'right_of': ['to the right of', 'on the right side of'],
       'in_front_of': ['in front of'], 'behind': ['behind']}
ON = {'plate_small': 'plate', 'plate_large': 'large plate', 'clay_plates': 'clay plate'}
GROUP = {'fruit': 'fruit', 'block': 'blocks', 'condiment': 'sauce bottles', 'can': 'canned food', 'box': 'boxed food',
         'electronics': 'electronic devices', 'carton': 'cartons', 'bottle': 'bottles', 'utensil': 'utensils', 'vegetable': 'vegetables',
         'hammer': 'hammers', 'snack': 'snacks', 'toy': 'toys', 'tool': 'tools'}
KINDS = ['pick'] * 3 + ['put'] * 6 + ['on'] * 3 + ['put2'] * 3 + ['order'] * 2 + ['any'] * 2 + ['group'] * 4 + \
        ['colour'] * 2 + ['stack'] * 2 + ['tower'] + ['takeout'] * 2 + ['seq3'] * 2 + ['split'] * 2 + ['takeplace'] * 2
# rl_gen3 (9/12 r2): A2_KINDS="put2:4,order:3,..." overrides the kind weights (r2: hard-but-not-zero kinds first)
if os.environ.get('A2_KINDS'):
    KINDS = [k for kv in os.environ['A2_KINDS'].split(',') for k in [kv.split(':')[0]] * int(kv.split(':')[1])]
    assert set(KINDS) <= set(['rel', 'mug', 'pick', 'put', 'on', 'put2', 'order', 'any', 'group', 'colour', 'stack', 'tower', 'takeout', 'seq3', 'split', 'takeplace']), KINDS
X, Y = (0.40, 0.66), (-0.26, 0.26)
norm = lambda s: ' '.join(re.findall(r'[a-z0-9]+', s.lower()))


def rel_holds(o, r, rel, xy, cone_deg=45):
    """RoboLab spatial_condition_check_vector_based in the robot frame (robot at the origin facing +x): left_of = +y,
    behind = +x (away from the robot), within a 45 deg cone."""
    vx, vy = xy[o][0] - xy[r][0], xy[o][1] - xy[r][1]; n = math.hypot(vx, vy); c = math.cos(math.radians(cone_deg))
    if n < 1e-6: return False
    return {'left_of': vy / n >= c, 'right_of': -vy / n >= c, 'behind': vx / n >= c, 'in_front_of': -vx / n >= c}[rel]


assert rel_holds('a', 'b', 'left_of', {'a': (0.5, 0.2), 'b': (0.5, 0.0)}) and not rel_holds('a', 'b', 'right_of', {'a': (0.5, 0.2), 'b': (0.5, 0.0)})
assert rel_holds('a', 'b', 'in_front_of', {'a': (0.4, 0.0), 'b': (0.6, 0.05)}) and not rel_holds('a', 'b', 'behind', {'a': (0.4, 0.0), 'b': (0.6, 0.05)})


def main():
    rng = random.Random(SEED)
    cat = {o['name']: o for o in json.load(open(f'{OBJ}/object_catalog.json'))}
    for n, (u, d, _sc, _z) in FIX.items(): cat[n] = {'name': n, 'usd_path': u, 'dims': d}
    missing = [n for n in list(G) + list(IN) + list(ON) + list(MUG) if n not in cat]
    assert not missing, f'not in catalog: {missing}'
    bench = json.load(open(f'{SRC}/robolab/tasks/_metadata/task_metadata.json'))
    banned = {norm(v) for m in bench for v in list((m.get('instruction_variants') or {}).values()) + [m['instruction']]}
    held = f'{A}/robolab_v2/_metadata/task_metadata.json'  # our held-out test set, when there is one
    g3 = json.load(open(held)) if os.path.exists(held) else []
    banned |= {norm(m['instruction']) for m in g3}
    if os.environ.get('A2_BAN_META'): banned |= {norm(m['instruction']) for m in json.load(open(os.environ['A2_BAN_META']))}
    # exam / G3 / test-set success terms as sets of target ASSETS (scene prim -> payload file); a task is a copy only if its
    # target asset set is exactly one of these
    def prim_assets(scene_text):
        return {n: os.path.splitext(os.path.basename(u))[0] for n, u in
                re.findall(r'def (?:Xform )?"([a-z0-9_]+)"\s*\(\s*(?:prepend )?(?:payload|references) = @([^@]+)@', scene_text)}
    tdirs = [f'{SRC}/robolab/tasks/benchmark', f'{A}/robolab_v2/tasks'] + \
            ([os.path.dirname(os.path.dirname(os.path.abspath(os.environ['A2_BAN_META']))) + '/tasks'] if os.environ.get('A2_BAN_META') else [])
    sc_dir = {os.path.basename(f): f for f in glob.glob(f'{SRC}/assets/scenes/**/*.usda', recursive=True)}
    bsets = []
    for f in [f for d in tdirs for f in glob.glob(f'{d}/*.py')]:
        t = open(f).read(); i = t.find('DoneTerm', t.find('success'))
        if t.find('success') < 0 or i < 0: continue
        j, d = t.index('(', i), 0
        for k in range(j, len(t)):  # the whole DoneTerm(...) call, over several lines
            d += {'(': 1, ')': -1}.get(t[k], 0)
            if d == 0: break
        m = re.search(r'import_scene\(\s*"([^"]+)"', t); sf = m and (m.group(1) if os.path.isabs(m.group(1)) else sc_dir.get(m.group(1)))
        pa = prim_assets(open(sf).read()) if sf and os.path.exists(sf) else {}
        names = set(re.findall(r'["\']([a-z0-9_]+)["\']', t[j:k + 1])) & (set(pa) | set(cat))
        if names: bsets.append(frozenset(pa.get(n, n) for n in names - {'table'}))
    assert len(bsets) >= 140, len(bsets)
    asset = lambda n: os.path.splitext(os.path.basename(cat[n]['usd_path']))[0]
    def bench_like(targets):  # exact copy of an exam / G3 / test task's target asset set
        return frozenset(asset(t) for t in targets) in set(bsets)
    scenes = {os.path.basename(s) for s in glob.glob(f'{SRC}/assets/scenes/**/*.usda', recursive=True)}
    base = open(f'{SRC}/assets/scenes/base_empty.usda').read()
    base = base.replace('@../fixtures/', f'@{SRC}/assets/fixtures/').replace('./base_empty.usda', './a2.usda')
    for d in ('tasks', 'scenes', '_metadata'): os.makedirs(f'{OUT}/{d}', exist_ok=True)
    dims = lambda n: cat[n]['dims']
    P = lambda n: G[n][0] if n in G else IN.get(n) or MUG.get(n) or ON[n]

    def place(names, inside=None):
        """Axis-aligned footprints, 2.5 cm gaps; receptacles near yaw 0/90; `inside` = (object, container): the object is
        dropped onto the container's centre instead."""
        out = []
        for n in names:
            d = dims(n); big = n in IN or n in ON or n in MUG
            if inside and n == inside[0]:
                cx, cy = [(x, y) for m, (x, y, *_r) in zip(names, out) if m == inside[1]][0]
                out.append((cx, cy, 0, 0, rng.uniform(-math.pi, math.pi), dims(inside[1])[2] + d[2] / 2 + 0.02)); continue
            for _ in range(500):
                if big:
                    yaw = rng.choice([0.0, math.pi / 2]) + rng.uniform(-0.15, 0.15)
                    hx, hy = (d[0] / 2, d[1] / 2) if abs(math.sin(yaw)) < 0.5 else (d[1] / 2, d[0] / 2)
                    x, y = rng.uniform(0.46, 0.64), rng.uniform(-0.24, 0.24)
                    if x + hx > 0.82 or abs(y) + hy > 0.42: continue
                else:
                    yaw = rng.uniform(-math.pi, math.pi); hx = hy = max(d[0], d[1]) / 2
                    if X[1] - X[0] < 2 * hx or Y[1] - Y[0] < 2 * hy: return None
                    x, y = rng.uniform(X[0] + hx, X[1] - hx), rng.uniform(Y[0] + hy, Y[1] - hy)
                if all(abs(x - a) > hx + ax + 0.025 or abs(y - b) > hy + ay + 0.025 for a, b, ax, ay, *_r in out if ax): break
            else: return None
            out.append((x, y, hx, hy, yaw, FIX[n][3] if n in FIX else d[2] / 2 + 0.01))
        return [(n, x, y, t, z) for n, (x, y, _, _, t, z) in zip(names, out)]

    def pick_instr(options):
        options = [o for o in options if norm(o) not in banned]
        return rng.choice(options) if options else None

    gl, il, ol = sorted(G), sorted(IN), sorted(ON)
    entries, proof, tries = [], [], 0
    while len(entries) < N and tries < 50 * N:
        tries += 1
        kind = rng.choice(KINDS); relp = None; rec = 'grey_bin' if rng.random() < float(os.environ.get('A2_GREY', 0.4)) else rng.choice(il); objs = []; inside = None; dist_n = rng.randint(2, 5)
        if kind == 'rel':
            rel = rng.choice(sorted(REL)); ep = 45
            objs = [rng.choice(['rubiks_cube', 'banana', 'lemon_01', 'orange_01', 'lime01', 'yellow_block']) if rng.random() < 0.6 else rng.choice(gl)]
            bw = [n for n in il if 'bowl' in n] + ol
            rec = rng.choice(bw) if rng.random() < 0.7 else rng.choice([g for g in gl if g != objs[0]])
            x, c = P(objs[0]), P(rec)
            instr = pick_instr([f'{v} the {x} {w} the {c}' for v in ('Put', 'Place', 'Move') for w in REL[rel]])
            term = (f'func=object_{rel}, params={{"object": "{objs[0]}", "reference_object": "{rec}", "frame_of_reference": "robot", '
                    f'"mirrored": False, "require_gripper_detached": True}}')
            subs = f'[Subtask(name="pick", conditions=[partial(object_grabbed, object="{objs[0]}")], logical="all", score=1.0)]'
            relp = (objs[0], rec, rel)
            if rec in G: objs = objs + [rec]; rec = None  # reference object is placed like an object
        elif kind == 'mug':
            objs = [rng.choice(THIN)]; rec = rng.choice(sorted(MUG)); ep = 45; x, c = P(objs[0]), P(rec)
            instr = pick_instr([f'Put the {x} in the {c}', f'Place the {x} into the {c}', f'Drop the {x} into the {c}'])
            term = f'func=object_in_container, params={{"object": {objs}, "container": "{rec}", "logical": "all", "require_gripper_detached": True}}'
            subs = f'[pick_and_place(object={objs}, container="{rec}", logical="all", score=1.0)]'
        elif kind == 'pick':
            objs = [rng.choice(gl)]; rec = None; ep = 30
            instr = pick_instr([f'Pick up the {P(objs[0])}', f'Grab the {P(objs[0])}', f'Lift the {P(objs[0])} off the table'])
            term = f'func=object_picked_up, params={{"object": "{objs[0]}", "surface": "table", "distance": 0.05}}'
            subs = f'[Subtask(name="pick", conditions=[partial(object_grabbed, object="{objs[0]}")], logical="all", score=1.0)]'
        elif kind in ('put', 'on'):
            objs = [rng.choice(gl)]; rec = (rec if kind == 'put' else rng.choice(ol)); ep = 45; x, c = P(objs[0]), P(rec)
            prep = 'in' if kind == 'put' else 'on'
            instr = pick_instr([f'Put the {x} {prep} the {c}', f'Place the {x} {prep} the {c}', f'Pick up the {x} and put it {prep} the {c}',
                                f'Move the {x} {"into" if kind == "put" else "onto"} the {c}'])
            term = (f'func=object_in_container, params={{"object": {objs}, "container": "{rec}", "logical": "all", "require_gripper_detached": True}}'
                    if kind == 'put' else
                    f'func=object_on_top, params={{"object": {objs}, "reference_object": "{rec}", "logical": "all", "require_gripper_detached": True}}')
            subs = f'[pick_and_place(object={objs}, container="{rec}", logical="all", score=1.0)]'
        elif kind in ('put2', 'order', 'any'):
            objs = rng.sample(gl, 2); a, b = P(objs[0]), P(objs[1])
            if kind != 'put2' or rng.random() < 0.6: rec = rng.choice(il)
            else: rec = rng.choice(ol)
            c = P(rec); prep = 'on' if rec in ON else 'in'
            if kind == 'put2':
                ep = 75; instr = pick_instr([f'Put the {a} and the {b} {prep} the {c}', f'Put the {a} and {b} {prep} the {c}'])
                term = (f'func=object_in_container, params={{"object": {objs}, "container": "{rec}", "logical": "all", "require_gripper_detached": True}}'
                        if rec in IN else
                        f'func=object_on_top, params={{"object": {objs}, "reference_object": "{rec}", "logical": "all", "require_gripper_detached": True}}')
                subs = f'[pick_and_place(object=["{objs[0]}"], container="{rec}", score=1.0), pick_and_place(object=["{objs[1]}"], container="{rec}", score=1.0)]'
            elif kind == 'order':
                ep = 75; instr = pick_instr([f'Put the {a} then the {b} in the {c}', f'First put the {a} in the {c}, then the {b}'])
                term = (f'func=objects_placed_in_container_in_order, params={{"objects": {objs}, "container": "{rec}", "tolerance": 0.0, '
                        f'"require_contact_with": True, "require_gripper_detached": True}}')
                subs = f'[pick_and_place(object=["{objs[0]}"], container="{rec}", score=1.0), pick_and_place(object=["{objs[1]}"], container="{rec}", score=1.0)]'
            else:
                ep = 45; instr = pick_instr([f'Put the {a} or the {b} in the {c}', f'Move the {a} or the {b} to the {c}'])
                term = f'func=object_in_container, params={{"object": {objs}, "container": "{rec}", "logical": "any", "require_gripper_detached": True}}'
                subs = f'[pick_and_place(object={objs}, container="{rec}", logical="any", score=1.0)]'
        elif kind in ('group', 'colour'):
            if kind == 'group':
                key = rng.choice(sorted(GROUP)); members = [n for n in gl if G[n][1] == key]; word = GROUP[key]
                others = [n for n in gl if G[n][1] != key]
            else:
                key = rng.choice(['red', 'yellow', 'green', 'white', 'black']); members = [n for n in gl if G[n][2] == key]
                word = f'{key} objects'; others = [n for n in gl if G[n][2] != key]
            if len(members) < 2: continue
            objs = rng.sample(members, min(len(members), rng.randint(2, 4))); dist_n = 0
            distract = rng.sample(others, rng.randint(2, 3))
            rec = rec if rng.random() < 0.7 else rng.choice(ol); c = P(rec); prep = 'on' if rec in ON else 'in'; ep = 50 + 30 * len(objs)
            instr = pick_instr([f'Put all the {word} {prep} the {c}', f'Put the {word} {prep} the {c}', f'Move all the {word} to the {c}']
                               + ([f'Pack the {word} into the {c}'] if prep == 'in' else []))
            term = (f'func=object_in_container, params={{"object": {objs}, "container": "{rec}", "logical": "all", "require_gripper_detached": True}}'
                    if rec in IN else
                    f'func=object_on_top, params={{"object": {objs}, "reference_object": "{rec}", "logical": "all", "require_gripper_detached": True}}')
            subs = '[' + ', '.join(f'pick_and_place(object=["{o}"], container="{rec}", score=1.0)' for o in objs) + ']'
        elif kind == 'stack':
            pool = [n for n in gl if G[n][1] in ('block',) or n in ('rubiks_cube', 'butter', 'raisin_box', 'spam_can', 'canned_tuna')]
            objs = rng.sample(pool, 2); rec = None; ep = 50
            instr = pick_instr([f'Stack the {P(objs[0])} on the {P(objs[1])}', f'Put the {P(objs[0])} on top of the {P(objs[1])}',
                                f'Place the {P(objs[0])} on the {P(objs[1])}'])
            term = f'func=object_on_top, params={{"object": "{objs[0]}", "reference_object": "{objs[1]}", "require_gripper_detached": True}}'
            subs = f'[Subtask(name="pick", conditions=[partial(object_grabbed, object="{objs[0]}")], logical="all", score=1.0)]'
        elif kind == 'tower':
            objs = rng.sample([n for n in gl if G[n][1] == 'block'], 3); rec = None; ep = 80
            instr = pick_instr(['Stack the blocks on top of each other', f'Build a tower with the {P(objs[0])}, the {P(objs[1])} and the {P(objs[2])}',
                                'Make a tower out of the blocks'])
            term = f'func=stacked, params={{"objects": {objs}, "order": "None"}}'
            subs = '[]'
        elif kind == 'seq3':
            objs = rng.sample(gl, 3); rec = rng.choice(il); ep = 110; a, b, c3, c = P(objs[0]), P(objs[1]), P(objs[2]), P(rec)
            instr = pick_instr([f'Put the {a}, then the {b}, then the {c3} in the {c}', f'First put the {a} in the {c}, then the {b}, and last the {c3}'])
            term = (f'func=objects_placed_in_container_in_order, params={{"objects": {objs}, "container": "{rec}", "tolerance": 0.0, '
                    f'"require_contact_with": True, "require_gripper_detached": True}}')
            subs = '[' + ', '.join(f'pick_and_place(object=["{o}"], container="{rec}", score=1.0)' for o in objs) + ']'
        elif kind == 'split':
            objs = rng.sample(gl, 2); r1, r2 = rng.sample(il, 2); rec = r1; ep = 90; dist_n = rng.randint(1, 3)
            instr = pick_instr([f'Put the {P(objs[0])} in the {P(r1)} and the {P(objs[1])} in the {P(r2)}'])
            term = (f'func=object_groups_in_containers, params={{"groups": [{{"object": ["{objs[0]}"], "container": "{r1}", "logical": "all", '
                    f'"require_gripper_detached": True}}, {{"object": ["{objs[1]}"], "container": "{r2}", "logical": "all", "require_gripper_detached": True}}]}}')
            subs = f'[pick_and_place(object=["{objs[0]}"], container="{r1}", score=1.0), pick_and_place(object=["{objs[1]}"], container="{r2}", score=1.0)]'
            objs = objs + [r2]  # second receptacle is placed like an object below, but as a receptacle
        elif kind == 'takeplace':
            objs = [rng.choice(gl)]; rec = rng.choice([n for n in il if min(dims(n)[:2]) > 0.15]); plate = rng.choice(ol); ep = 60
            inside = (objs[0], rec); x, c, p_ = P(objs[0]), P(rec), P(plate)
            instr = pick_instr([f'Take the {x} out of the {c} and put it on the {p_}', f'Move the {x} from the {c} to the {p_}'])
            term = f'func=object_on_top, params={{"object": {objs}, "reference_object": "{plate}", "logical": "all", "require_gripper_detached": True}}'
            subs = f'[Subtask(name="pick", conditions=[partial(object_grabbed, object="{objs[0]}")], logical="all", score=1.0)]'
            objs = objs + [plate]
        else:  # takeout
            objs = [rng.choice(gl)]; rec = rng.choice([n for n in il if min(dims(n)[:2]) > 0.15]); ep = 50
            inside = (objs[0], rec); x, c = P(objs[0]), P(rec)
            instr = pick_instr([f'Take the {x} out of the {c}', f'Take the {x} out of the {c} and put it on the table',
                                f'Remove the {x} from the {c}'])
            term = (f'func=object_outside_of_and_on_surface, params={{"object": {objs}, "container": "{rec}", "surface": "table", '
                    f'"logical": "all", "require_gripper_detached": True}}')
            subs = f'[Subtask(name="pick", conditions=[partial(object_grabbed, object="{objs[0]}")], logical="all", score=1.0)]'
        if not instr: continue
        if bench_like([o for o in objs if o in G or o in MUG] + ([rec] if rec else [])): continue
        if kind not in ('group', 'colour'):
            pool = [g for g in gl if g not in objs and g != rec]
            same = [g for g in pool if objs and objs[0] in G and G[g][1] == G[objs[0]][1]]  # look-alike distractor (lemon vs lime)
            distract = ([rng.choice(same)] if same and rng.random() < 0.7 else [])
            distract += rng.sample([g for g in pool if g not in distract], max(0, dist_n - len(distract)))
        recs = ([rec] if rec else []) + [o for o in objs if o not in G]  # every receptacle first (split / takeplace add one)
        names = recs + [o for o in objs if o in G] + distract  # receptacles first: placed first, objects for takeout go inside them
        names = list(dict.fromkeys(names))
        poses = None
        for _ in range(20):
            poses = place(names, inside)
            if poses: break
        if not poses: continue
        if relp and rel_holds(*relp, {n: (x, y) for n, x, y, _t, _z in poses}): continue  # already true at t=0

        i = len(entries); cls = f'A2G{SEED}{kind.capitalize()}{i:02d}Task'
        scene = f'{OUT}/scenes/{cls}.usda'
        prims = ''.join(
            f'\n    def "{n}" (\n        prepend payload = @{SRC}/{cat[n]["usd_path"]}@\n    )\n    {{\n'
            f'        quatf xformOp:orient = ({math.cos(t / 2):.6f}, 0, 0, {math.sin(t / 2):.6f})\n'
            f'        float3 xformOp:scale = ({FIX[n][2] if n in FIX else 1}, {FIX[n][2] if n in FIX else 1}, {FIX[n][2] if n in FIX else 1})\n        double3 xformOp:translate = ({x:.4f}, {y:.4f}, {z:.4f})\n'
            f'        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]\n    }}\n'
            for n, x, y, t, z in poses)
        open(scene, 'w').write(base.rstrip()[:-1].rstrip() + '\n' + prims + '}\n')
        contact = ['table'] + names
        open(f'{OUT}/tasks/{cls}.py', 'w').write(f'''# rl_gen5.py seed {SEED} ({kind}): generated training task, not a RoboLab benchmark task; see OVERLAP_PROOF.json.
from dataclasses import dataclass
from functools import partial

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.conditionals import (object_behind, object_grabbed, object_groups_in_containers, object_in_container,
                                            object_in_front_of, object_left_of, object_on_top, object_outside_of_and_on_surface,
                                            object_picked_up, object_right_of, objects_placed_in_container_in_order,
                                            pick_and_place, stacked)
from robolab.core.task.subtask import Subtask
from robolab.core.task.task import Task


@configclass
class Terminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm({term})


@dataclass
class {cls}(Task):
    contact_object_list = {contact}
    scene = import_scene("{scene}", contact_object_list)
    terminations = Terminations
    instruction = {{"default": "{instr}", "vague": "{instr}", "specific": "{instr}"}}
    episode_length_s: int = {ep}
    attributes = ['a2_generated', 'gen2', '{kind}']
    subtasks = {subs}
''')
        compile(open(f'{OUT}/tasks/{cls}.py').read(), cls, 'exec')
        assert norm(instr) not in banned and os.path.basename(scene) not in scenes
        proof.append({'task': cls, 'kind': kind, 'instruction': instr, 'objects': names, 'scene_is_new_file': True,
                      'instruction_equals_benchmark_or_g3': False})
        entries.append({'task_name': cls, 'instruction': instr, 'instruction_variants': {'default': instr, 'vague': instr, 'specific': instr},
                        'episode_s': str(ep), 'scene': scene, 'filename': f'{OUT}/tasks/{cls}.py',
                        'contact_objects': ', '.join(contact), 'attributes': 'a2_generated', 'kind': kind})
    json.dump(entries, open(f'{OUT}/_metadata/task_metadata.json', 'w'), indent=1)
    json.dump(proof, open(f'{OUT}/OVERLAP_PROOF.json', 'w'), indent=1)
    print(len(entries), 'tasks:', {k: sum(e['kind'] == k for e in entries) for k in dict.fromkeys(KINDS)})
    for e in entries[:12]: print(' ', e['task_name'], '|', e['instruction'], '|', e['contact_objects'])


if __name__ == '__main__':
    main()
