"""positronic's openpi policy server with step-by-step hints for data collection. A2_CHAIN maps an
instruction to a list of steps; a step is either one instruction or [pick, place]: the policy sees
"Pick up the X" until the gripper has been closed for >= A2_CHAIN_HOLD calls (a real grasp), then "Put the X ..." until
it opens again, then the next step. The env scores and the rollout records the ORIGINAL instruction, so a success is a
demo of the original task. Run with the positronic venv and the arguments of `-m positronic.vendors.openpi.server`. Self-check: --selftest."""
import json, os, re, sys

import numpy as np

norm = lambda s: ' '.join(re.findall(r'[a-z0-9]+', s.lower()))
HOLD = int(os.environ.get('A2_CHAIN_HOLD', '4'))
_state: dict[str, dict] = {}


def step_prompt(subs, st, g, log=lambda *a: None):
    """subs: the steps; st: the session state {'i', 'phase', 'held'}; g: gripper position (0 open .. 1 closed).
    pick -> place after HOLD closed calls (a real grasp); place -> next step's pick when the gripper opens."""
    if g > 0.3:
        st['held'] += 1
        if st['phase'] == 'pick' and st['held'] >= HOLD: st['phase'] = 'place'; log('place', st)
    elif g < 0.1:
        if st['phase'] == 'place' and st['i'] < len(subs) - 1: st['i'] += 1; st['phase'] = 'pick'; log('next', st)
        st['held'] = 0
    s = subs[st['i']]
    return s if isinstance(s, str) else s[0] if st['phase'] == 'pick' else s[1]


if __name__ == '__main__' and '--selftest' in sys.argv:
    subs = [['Pick up the a', 'Put the a in the bin'], ['Pick up the b', 'Put the b in the bin']]
    st = {'i': 0, 'phase': 'pick', 'held': 0}
    seq = [0.0] * 3 + [1.0] * 2 + [0.0] + [1.0] * 6 + [0.0] * 2 + [1.0] * 5 + [0.0]
    out = [step_prompt(subs, st, g) for g in seq]
    assert out[:6] == ['Pick up the a'] * 6, out                      # a short closure (2 calls) is no grasp
    assert out[6:9] == ['Pick up the a'] * 3 and out[9] == 'Put the a in the bin', out   # 4th closed call -> place
    assert out[12] == 'Pick up the b' and out[-2] == 'Put the b in the bin', out
    assert step_prompt(subs, st, 0.0) == 'Put the b in the bin'      # the last step stays
    print('SELFTEST OK'); sys.exit(0)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pos3  # noqa: E402
from positronic.vendors.openpi import ensure_paligemma_tokenizer  # noqa: E402
from positronic.vendors.openpi import server as S  # noqa: E402

CHAIN = {norm(k): v for k, v in json.load(open(os.environ['A2_CHAIN'])).items()} if os.environ.get('A2_CHAIN') else {}
_prev = S.OpenpiModel.__call__


def chain_prompt(obs, session_id):
    subs = CHAIN.get(norm(str(obs.get('prompt', ''))))
    if not subs: return obs
    st = _state.setdefault(session_id, {'i': 0, 'phase': 'pick', 'held': 0})
    g = float(np.asarray(obs[next(k for k in obs if k.endswith('gripper_position'))]).reshape(-1)[0])
    p = step_prompt(subs, st, g, lambda what, s: S.logger.info('a2 chain2: session %s %s step %d/%d', session_id, what, s['i'] + 1, len(subs)))
    return {**obs, 'prompt': p}


def _call(self, obs, *, session_id):
    return _prev(self, chain_prompt(obs, session_id), session_id=session_id)


S.OpenpiModel.__call__ = _call

if __name__ == '__main__':
    S.logger.info('a2 chain2: %d hinted instructions, hold %d calls', len(CHAIN), HOLD)
    S.init_logging()
    ensure_paligemma_tokenizer()
    with pos3.mirror():
        S.cfn.cli(S.COMMANDS)
