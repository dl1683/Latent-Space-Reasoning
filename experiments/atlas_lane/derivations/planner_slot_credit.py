"""Planner-only map intervention receipts (development, offline teacher only).

One ordinary slot changes; the writer sees only exact opened evidence, not a
map. This is a sibling of map_learning_credit.py, not a change to its v1
contract. The collector must independently verify payloads, source spans,
randomized order, split lineage and blind adjudication; this module only
validates receipt consistency. Never train from untrusted receipts.

fixed: task/source/protocol/rubric/planner/writer/feature_basis pins, split,
ordered candidate_ids, mandatory_ids, slot, and caps (map_tokens, calls,
search_calls, opens, source_tokens, writer_tokens). Each episode: unique episode_id,
ordered planner_slots [(region_id, serialized_block_sha256)], map-free
writer_map_ids=[], planner_sha256, writer_sha256, answer_sha256, reads
[(exact occurrence key, span_sha256, delivered token count)], usage dict
with the cap keys, features for the substituted region, grade (0..10), and
independently adjudicated needs (bool or None). Collector attests that reads
are the exact delivered writer evidence and that the fixed pins bind all
other inputs/settings; this schema does not authenticate those assertions.
"""
from math import isfinite
import re

CAPS = ('map_tokens', 'calls', 'search_calls', 'opens', 'source_tokens', 'writer_tokens')
PINS = ('task_id', 'source_pin', 'protocol_pin', 'rubric_pin',
        'planner_pin', 'writer_pin', 'feature_basis_pin')


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _id(x):
    return isinstance(x, str) and bool(x.strip())


def _sha(x):
    return isinstance(x, str) and re.fullmatch(r'[0-9a-f]{64}', x) is not None


def _number(x):
    return type(x) in (int, float) and isfinite(x)


def planner_credit(a, b):
    """Return one signed within-task contrast, not two independent samples."""
    f = a['fixed']
    _require(f == b['fixed'] and f['split'] == 'development', 'fixed context')
    _require(all(_id(f[k]) for k in PINS), 'missing pin')
    caps = f['caps']
    _require(set(caps) == set(CAPS) and all(type(v) is int and v >= 0
             for v in caps.values()), 'caps')
    candidates, mandatory = f['candidate_ids'], f['mandatory_ids']
    _require(all(_id(v) for v in candidates + mandatory) and
             len(set(candidates)) == len(candidates) and
             len(set(mandatory)) == len(mandatory) and
             set(mandatory) <= set(candidates), 'candidate roster')
    slot = f['slot']
    _require(type(slot) is int and slot >= 0, 'slot')
    for x in (a, b):
        _require(_id(x['episode_id']) and all(_sha(x[k]) for k in
                 ('planner_sha256', 'writer_sha256', 'answer_sha256')), 'episode')
        rows = x['planner_slots']
        _require(slot < len(rows) and all(len(row) == 2 and _id(row[0])
                 and _sha(row[1]) for row in rows), 'map blocks')
        ids = [row[0] for row in rows]
        _require(len(set(ids)) == len(ids) and set(ids) <= set(candidates)
                 and set(mandatory) <= set(ids) and ids[slot] not in mandatory,
                 'map roster or mandatory slot')
        _require(x['writer_map_ids'] == [], 'writer saw map')
        u = x['usage']
        _require(set(u) == set(CAPS) and all(type(u[k]) is int and
                 0 <= u[k] <= caps[k] for k in CAPS), 'budget')
        _require(u['map_tokens'] > 0, 'empty map')
        reads = x['reads']
        _require(all(len(row) == 3 and _id(row[0]) and _sha(row[1]) and
                 type(row[2]) is int and row[2] > 0 for row in reads), 'read receipt')
        _require(len(reads) == u['opens'] and sum(row[2] for row in reads)
                 == u['source_tokens'] and u['calls'] >= u['search_calls'], 'read meter')
        _require(_number(x['grade']) and 0 <= x['grade'] <= 10, 'grade')
        _require(all(_id(k) and (v is None or type(v) is bool)
                     for k, v in x['needs'].items()), 'needs')
    _require(a['episode_id'] != b['episode_id'] and
             a['planner_sha256'] != b['planner_sha256'], 'no distinct intervention')
    ar, br = a['planner_slots'], b['planner_slots']
    _require(len(ar) == len(br) and ar[slot][0] != br[slot][0] and
             ar[slot][1] != br[slot][1] and
             ar[:slot] == br[:slot] and ar[slot+1:] == br[slot+1:], 'not one slot')
    _require(a['needs'].keys() == b['needs'].keys(), 'need roster')
    u, v = a['features'], b['features']
    _require(bool(u) and len(u) == len(v) and all(_number(z) for z in u+v), 'features')
    dx = [float(x)-float(y) for x, y in zip(u, v)]
    _require(all(isfinite(z) for z in dx), 'feature contrast')
    grade = (a['grade'] - b['grade']) / 10
    known = {k: int(x)-int(b['needs'][k]) for k, x in a['needs'].items()
             if x is not None and b['needs'][k] is not None}
    return dict(task_id=f['task_id'], feature_delta=dx, grade_delta=grade,
                preference=(grade > 0)-(grade < 0), weight=abs(grade),
                need_delta=known, unknown_needs=sorted(a['needs'].keys()-known.keys()),
                usage_delta={k: a['usage'][k]-b['usage'][k] for k in CAPS})


def _self_test():
    from copy import deepcopy
    h = lambda x: x*64
    fixed = dict.fromkeys(PINS, 'p')
    fixed.update(split='development', candidate_ids=['M','A','B','C'],
                 mandatory_ids=['M'], slot=1, caps=dict.fromkeys(CAPS, 100))
    a = dict(fixed=fixed, episode_id='a', planner_slots=[['M',h('0')],['A',h('1')]],
             planner_sha256=h('a'), writer_sha256=h('b'), answer_sha256=h('c'),
             writer_map_ids=[], reads=[['span',h('d'),10]],
             usage=dict(map_tokens=20,calls=2,search_calls=1,opens=1,source_tokens=10,writer_tokens=30),
             features=[1.,2.], grade=8, needs={'n':True,'u':None})
    b = deepcopy(a)
    b.update(episode_id='b', planner_sha256=h('e'), grade=6, features=[0.,2.],
             needs={'n':False,'u':True}, planner_slots=[['M',h('0')],['B',h('2')]])
    r = planner_credit(a,b)
    assert r['grade_delta']==.2 and r['feature_delta']==[1.,0.] and r['need_delta']=={'n':1}
    assert r['unknown_needs']==['u'] and r['preference']==1 and r['weight']==.2
    assert planner_credit(b,a)['grade_delta']==-.2
    tie=deepcopy(b); tie['grade']=8
    assert planner_credit(a,tie)['weight']==0
    mutations = [lambda x:x['fixed'].update(split='held'),
                 lambda x:x['fixed'].update(source_pin='other'),
                 lambda x:x.update(writer_map_ids=['B']),
                 lambda x:x.update(episode_id='a'),
                 lambda x:x.update(planner_sha256=h('a')),
                 lambda x:x['planner_slots'][0].__setitem__(1,h('3')),
                 lambda x:x['planner_slots'][1].__setitem__(0,'M'),
                 lambda x:x['planner_slots'][1].__setitem__(0,'Z'),
                 lambda x:x['planner_slots'][1].__setitem__(1,h('1')),
                 lambda x:x['usage'].update(calls=101),
                 lambda x:x['usage'].update(search_calls=3),
                 lambda x:x['usage'].update(opens=0),
                 lambda x:x['usage'].update(source_tokens=11),
                 lambda x:x['reads'][0].__setitem__(1,'bad'),
                 lambda x:x.update(grade=float('nan')),
                 lambda x:x['needs'].update(n=1),
                 lambda x:x['needs'].update(extra=True),
                 lambda x:x.update(features=[float('inf'),0.])]
    for mutate in mutations:
        bad=deepcopy(b); mutate(bad)
        try: planner_credit(a,bad)
        except ValueError: continue
        raise AssertionError('invalid receipt admitted')
    print('3 valid contrasts; 18 rejected malformed receipts')


if __name__ == '__main__':
    _self_test()
