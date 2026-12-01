"""Real-text canary seam: matched native-row controls, not an extractor.

Run `python real_canary.py` for mechanical tests. Input is the trusted output
of ResidentRelations.infer() on a NEW authorized dev fixture. For expanded
admission use propose/score_proposed_pairs and the SAME native calibration.
Do not pass gold entities, gold predicates, or the synthetic canary's FIT
calibration. Each source must be one predeclared evidence-opening unit.
"""
import hashlib
import json
import math
import unittest


def seal(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def weight(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 <= x <= 1:
        raise ValueError('Invalid compatibility')
    return float(x)


def prepare(readout, expected_world_pin, *, proposal=None, delta=None, calibrate=None):
    """Create one immutable-by-content experimental inventory; no accepted world write.

    calibrate(logits) must return the native calibrated score vector for one
    ordered pair, with schema order unchanged. Never infer sigmoid parameters.
    """
    if not expected_world_pin or readout['world_pin'] != expected_world_pin:
        raise ValueError('Wrong world')
    schema = list(readout['schema'])
    if not schema or len(set(schema)) != len(schema):
        raise ValueError('Invalid schema')
    candidates = [dict(c) for c in readout['candidates']]
    rows = [dict(r, admission='native') for r in readout['relations']]
    if proposal is not None or delta is not None:
        if proposal is None or delta is None or not callable(calibrate):
            raise ValueError('Expanded admission needs proposal, delta and native calibration')
        if any(x['parent_world_pin'] != expected_world_pin for x in (proposal, delta)):
            raise ValueError('Stale proposal')
        if proposal['original_count'] != len(candidates):
            raise ValueError('Wrong base roster')
        old_ids = {c['id'] for c in candidates}
        new = [dict(c, world_pin=expected_world_pin) for c in proposal['candidates']]
        new_ids = {c['id'] for c in new}
        if old_ids & new_ids or len(new_ids) != len(new) or len(candidates)+len(new) > proposal['candidate_budget']:
            raise ValueError('Invalid expanded roster')
        candidates += new
        by_id = {c['id']: c for c in candidates}
        expected = {(h,t) for h in by_id for t in by_id if h != t and
                    (h in new_ids or t in new_ids) and by_id[h]['source_id'] == by_id[t]['source_id']}
        pairs = [tuple(p) for p in delta['pairs']]
        if len(pairs) != len(expected) or set(pairs) != expected or len(pairs) != len(delta['logits']):
            raise ValueError('Incomplete proposal pair inventory')
        for (h,t), logits in zip(pairs, delta['logits']):
            if len(logits) != len(schema) or not all(math.isfinite(x) for x in logits):
                raise ValueError('Invalid proposal logits')
            scores = list(calibrate(logits))
            if len(scores) != len(schema):
                raise ValueError('Calibration changed schema width')
            for p,logit,s in zip(schema,logits,scores):
                row = dict(head_id=h, tail_id=t, relation=p, admission='proposal', logit=logit, score=weight(s))
                rows.append(dict(row, id=seal(dict(parent=expected_world_pin, h=h, t=t, predicate=p))))
    by_id = {}
    unit_hashes = {}
    for c in candidates:
        locator = {k:c[k] for k in ('source_id','start','end','source_sha256')}
        if (c['world_pin'] != expected_world_pin or c['id'] != seal(locator) or c['id'] in by_id or
                not 0 <= c['start'] < c['end'] or not c['identity_sha256']):
            raise ValueError('Invalid candidate locator')
        if unit_hashes.setdefault(c['source_id'],c['source_sha256']) != c['source_sha256']:
            raise ValueError('Mixed source editions')
        by_id[c['id']] = c
    ids = set()
    for r in rows:
        if r['id'] in ids or r['relation'] not in schema or not math.isfinite(r['logit']):
            raise ValueError('Invalid relation row')
        h,t = by_id[r['head_id']],by_id[r['tail_id']]
        if h['source_id'] != t['source_id']:
            raise ValueError('Missing single-unit witness')
        weight(r['score'])
        ids.add(r['id'])
    body = dict(world_pin=expected_world_pin, model_pin=readout['model_pin'], schema=schema,
                candidates=by_id, rows=rows, unit_hashes=unit_hashes)
    return dict(body, index_pin=seal(body))


def paths(index, seed_scores, predicates, *, mode, edge_floor, path_floor, compatibility=None,
          max_visits=200000, max_paths=100):
    """Return all surviving witness alternatives up to a declared limit.

    weighted-key: exact normalized identity with native weights; key-graph:
    same admitted predicted rows, binary edges; bound: supplied independently
    qualified K; unbound: same K lifted through co-location. No oracle rows.
    Seed scores are identical in all arms. Same-occurrence bridges are retained.
    """
    if index['index_pin'] != seal({k:v for k,v in index.items() if k != 'index_pin'}):
        raise ValueError('Changed index')
    if mode not in ('weighted-key','key-graph','bound','unbound') or len(predicates) != 2 or any(p not in index['schema'] for p in predicates):
        raise ValueError('Invalid arm or path')
    if mode in ('bound','unbound') and not callable(compatibility):
        raise ValueError('Independent identity K required')
    edge_floor,path_floor = weight(edge_floor),weight(path_floor)
    if not path_floor or type(max_visits) is not int or max_visits < 1 or type(max_paths) is not int or max_paths < 1:
        raise ValueError('Invalid limits')
    c = index['candidates']
    if set(seed_scores)-set(c):
        raise ValueError('Unknown seed occurrence')
    seeds = {o:weight(v) for o,v in seed_scores.items()}
    rows = [[r for r in index['rows'] if r['relation']==p and r['score']>=edge_floor] for p in predicates]
    visits, found = 0, []
    def finish(status):
        found.sort(key=lambda r:(-r['score'],r['relation_ids'],r['target']))
        if status == 'scanned' and len(found)>max_paths:
            status='path_limit'
        return dict(index_pin=index['index_pin'], status=status, visits=visits, paths=found[:max_paths])
    for a in rows[0]:
        first = seeds.get(a['head_id'],0)
        if not first:
            continue
        for b in rows[1]:
            x,y=a['tail_id'],b['head_id']
            if mode in ('weighted-key','key-graph'):
                targets=[y]
            elif mode=='bound':
                targets=[y]
            else:
                targets=[o for o in c if c[o]['source_id']==c[y]['source_id']]
            k=0.
            for target in targets:
                if visits>=max_visits:
                    return finish('work_limit')
                visits+=1
                q=float(c[x]['identity_sha256']==c[target]['identity_sha256']) if mode in ('weighted-key','key-graph') else weight(compatibility(x,target))
                k=max(k,q)
            score=first*k*(1. if mode=='key-graph' else a['score']*b['score'])
            if score>=path_floor:
                found.append(dict(relation_ids=[a['id'],b['id']], endpoints=[a['head_id'],x,y,b['tail_id']], target=b['tail_id'], score=score,
                                  units=list(dict.fromkeys([c[a['head_id']]['source_id'],c[b['head_id']]['source_id']]))))
    return finish('scanned')


def open_unit(index, index_pin, source_id, text):
    """External evidence opener; the caller meters bytes/tokens and grades claims.

    Reopening a source verifies the whole predeclared unit, not just mentions.
    Hash consistency is not semantic verification or authority selection.
    """
    if index_pin != index['index_pin'] or index_pin != seal({k:v for k,v in index.items() if k!='index_pin'}):
        raise ValueError('Stale index')
    if hashlib.sha256(text.encode()).hexdigest()!=index['unit_hashes'][source_id]:
        raise ValueError('Wrong source version')
    if any(c['end']>len(text) for c in index['candidates'].values() if c['source_id']==source_id):
        raise ValueError('Locator outside source')
    return text


class Tests(unittest.TestCase):
    def setUp(self):
        self.text={'a':'A B','b':'B C D','c':'B C'}
        def loc(unit,start,key):
            v=dict(source_id=unit,start=start,end=start+1,source_sha256=hashlib.sha256(self.text[unit].encode()).hexdigest())
            return dict(v,id=seal(v),world_pin='w',identity_sha256=key)
        self.a,self.b,self.b2,self.c,self.d,self.b3,self.c3=[loc(*x) for x in [('a',0,'A'),('a',2,'B'),('b',0,'B'),('b',2,'C'),('b',4,'D'),('c',0,'B'),('c',2,'C')]]
        def row(i,h,t,p,s):
            return dict(id=i,head_id=h['id'],tail_id=t['id'],relation=p,score=s,logit=0.)
        self.readout=dict(world_pin='w',model_pin='m',schema=['p','q'],candidates=[self.a,self.b,self.b2,self.c,self.d,self.b3,self.c3],relations=[row('1',self.a,self.b,'p',.9),row('2',self.b2,self.c,'q',.8),row('3',self.d,self.c,'q',.95),row('4',self.b3,self.c3,'q',.7)])
        self.index=prepare(self.readout,'w')
    def query(self,mode,**kw):
        return paths(self.index,{self.a['id']:1},['p','q'],mode=mode,edge_floor=.5,path_floor=.25,compatibility=lambda x,y:float(self.index['candidates'][x]['identity_sha256']==self.index['candidates'][y]['identity_sha256']),**kw)
    def test_matched_arms(self):
        self.assertEqual([p['relation_ids'] for p in self.query('bound')['paths']],[['1','2'],['1','4']])
        self.assertEqual(self.query('bound'),self.query('weighted-key'))
        self.assertEqual(self.query('unbound')['paths'][0]['relation_ids'],['1','3'])
        self.assertEqual(len(self.query('key-graph')['paths']),2)
    def test_limits(self):
        self.assertEqual(self.query('bound',max_paths=1)['status'],'path_limit')
        self.assertEqual(self.query('bound',max_visits=1)['status'],'work_limit')
    def test_pin_and_audit(self):
        self.assertEqual(open_unit(self.index,self.index['index_pin'],'b',self.text['b']),self.text['b'])
        with self.assertRaises(ValueError): open_unit(self.index,self.index['index_pin'],'b','B X D')
        self.index['rows'][0]['score']=.1
        with self.assertRaises(ValueError): self.query('bound')
    def test_same_occurrence(self):
        r=dict(self.readout['relations'][1],id='5',head_id=self.b['id'],tail_id=self.a['id'])
        self.readout['relations'].append(r)
        self.index=prepare(self.readout,'w')
        self.assertIn(['1','5'],[p['relation_ids'] for p in self.query('bound')['paths']])
    def test_proposal(self):
        new=dict(self.c); new.update(start=3,end=4,identity_sha256='new'); new['id']=seal({k:new[k] for k in ('source_id','start','end','source_sha256')})
        proposal=dict(parent_world_pin='w',original_count=7,candidate_budget=8,candidates=[new])
        pairs=[p for o in (self.b2,self.c,self.d) for p in ((new['id'],o['id']),(o['id'],new['id']))]
        delta=dict(parent_world_pin='w',pairs=pairs,logits=[[0.,1.]]*6)
        out=prepare(self.readout,'w',proposal=proposal,delta=delta,calibrate=lambda _: [.4,.6])
        self.assertEqual(len(out['rows']),16)
        self.assertEqual(out['rows'][:4],self.index['rows'])
        delta['pairs']=pairs[:-1]
        with self.assertRaises(ValueError): prepare(self.readout,'w',proposal=proposal,delta=delta,calibrate=lambda _: [.4,.6])
    def test_competing_predicates(self):
        r=dict(self.readout['relations'][1],id='6',relation='p',score=.99)
        self.readout['relations'].append(r)
        self.index=prepare(self.readout,'w')
        self.assertEqual(len(self.index['rows']),5)
        self.assertEqual(self.query('bound')['paths'][0]['relation_ids'],['1','2'])


if __name__=='__main__':
    unittest.main()
