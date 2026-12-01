"""Development-only paired map-slot credit, not a trainer or a live runner.

Use two independently executed episodes with one predeclared ordinary map slot
swapped. Keep authority witnesses mandatory and unchanged. A trusted collector
must attest the actual serialized planner/writer payloads, exact source support,
blind grades, randomized execution order, and development split. This module
checks the resulting receipt's internal consistency; it cannot authenticate it.
No inference, source access, checkpoint access, or held-panel execution occurs.
"""
from math import isfinite


def paired_credit(left, right):
    """Return one task-cluster contrast; missing need labels stay unknown.

    Each input has an identical `fixed` dict, with task_id, source_pin,
    split='development', protocol_pin, rubric_pin, candidate_slate_pin,
    common_map_pin, reader_pin, search_cap, map_cap and slot. Each has a
    different region_id, a finite list of pre-map features in one common basis,
    planner_region_ids and writer_region_ids (from actual sent payloads),
    map_tokens, grade (0..10), and needs (need ID -> true/false/null from
    independent evidence grading, never from citation frequency).
    `common_map_pin` excludes only the ordinary substituted slot; its content
    includes the unchanged authority witnesses. The collector must verify
    that definition and the other pins; strings alone are not proofs.
    """
    a, b = left['fixed'], right['fixed']
    required = {'task_id', 'source_pin', 'split', 'protocol_pin', 'rubric_pin',
                'candidate_slate_pin', 'common_map_pin', 'reader_pin',
                'search_cap', 'map_cap', 'slot'}
    if a != b or not required <= a.keys() or a['split'] != 'development':
        raise ValueError('unmatched context or non-development split')
    if any(a[k] is None or a[k] == '' for k in required):
        raise ValueError('missing fixed field')
    if type(a['map_cap']) is not int or a['map_cap'] <= 0:
        raise ValueError('invalid map cap')
    if left['region_id'] == right['region_id']:
        raise ValueError('no intervention')
    for x in (left, right):
        region = x['region_id']
        if not region or region not in x['planner_region_ids'] or region not in x['writer_region_ids']:
            raise ValueError('substituted region not exposed to both stages')
        if type(x['map_tokens']) is not int or not 0 < x['map_tokens'] <= a['map_cap']:
            raise ValueError('map cap violation')
        if type(x['grade']) not in (int, float) or not isfinite(x['grade']) or not 0 <= x['grade'] <= 10:
            raise ValueError('invalid grade')
        if any(v is not None and type(v) is not bool for v in x['needs'].values()):
            raise ValueError('invalid need label')
    if set(left['needs']) != set(right['needs']):
        raise ValueError('rubric roster changed')
    u, v = left['features'], right['features']
    if not u or len(u) != len(v) or any(type(z) not in (int, float) or not isfinite(z) for z in [*u, *v]):
        raise ValueError('invalid feature pair')
    delta = [float(x) - float(y) for x, y in zip(u, v)]
    if not all(isfinite(x) for x in delta):
        raise ValueError('nonfinite feature contrast')
    known, unknown = {}, []
    for k in sorted(left['needs']):
        x, y = left['needs'][k], right['needs'][k]
        if x is None or y is None:
            unknown.append(k)
        else:
            known[k] = int(x) - int(y)
    return {'task_id': a['task_id'], 'feature_delta': delta,
            'grade_delta': left['grade'] - right['grade'],
            'need_delta': known, 'unknown_needs': unknown,
            'map_token_delta': left['map_tokens'] - right['map_tokens']}


def _self_test():
    from copy import deepcopy
    fixed = dict(task_id='dev1', source_pin='s', split='development',
                 protocol_pin='p', rubric_pin='r', candidate_slate_pin='c',
                 common_map_pin='m', reader_pin='v', search_cap=2048,
                 map_cap=200, slot=2)
    a = dict(fixed=fixed, region_id='A', features=[.5, 1.],
             planner_region_ids=['A'], writer_region_ids=['A'], map_tokens=150,
             grade=8, needs={'n1': True, 'n2': None, 'n3': False})
    b = dict(fixed=fixed, region_id='B', features=[.25, 0.],
             planner_region_ids=['B'], writer_region_ids=['B'], map_tokens=160,
             grade=6, needs={'n1': False, 'n2': False, 'n3': False})
    z = paired_credit(a, b)
    assert z['feature_delta'] == [.25, 1.] and z['grade_delta'] == 2
    assert z['need_delta'] == {'n1': 1, 'n3': 0} and z['unknown_needs'] == ['n2']
    assert z['map_token_delta'] == -10
    rev = paired_credit(b, a)
    assert rev['feature_delta'] == [-.25, -1.] and rev['grade_delta'] == -2
    assert rev['need_delta'] == {'n1': -1, 'n3': 0}
    for mutate in (
        lambda x: x['fixed'].update(source_pin='other'),
        lambda x: x['fixed'].update(split='held'),
        lambda x: x.update(region_id='A'),
        lambda x: x.update(writer_region_ids=[]),
        lambda x: x.update(planner_region_ids=[]),
        lambda x: x.update(map_tokens=201),
        lambda x: x.update(grade=float('nan')),
        lambda x: x.update(features=[float('inf'), 0.]),
        lambda x: x['needs'].update(n4=False),
        lambda x: x['needs'].update(n1=1),
    ):
        bad = deepcopy(b)
        mutate(bad)
        try:
            paired_credit(a, bad)
        except ValueError:
            continue
        raise AssertionError('invalid receipt was admitted')
    print('2 valid contrasts; 10 rejected malformed receipt cases')


if __name__ == '__main__':
    _self_test()
