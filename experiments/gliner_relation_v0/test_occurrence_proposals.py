import re
import json
from pathlib import Path
import unittest
import numpy as np
import torch
from types import SimpleNamespace
from occurrence_proposals import canonical, digest, identity, propose, score_spans, score_proposed_pairs


ROOT = Path(__file__).resolve().parent


def fixture():
    documents = json.loads((ROOT/'corpus.json').read_text())['documents']
    receipt = json.loads((ROOT/'results/cpu_relex.json').read_text())
    joined = '\n\n'.join(d['text'] for d in documents)
    # Diagnostic reconstruction from the pinned upstream splitter. Production
    # propose() consumes actual native offsets from a verified full anchor.
    tokens = list(re.finditer(r'\w+(?:[-_]\w+)*|\S', joined))
    starts, ends = [m.start() for m in tokens], [m.end() for m in tokens]
    assert len(starts) == receipt['build']['words']
    sources, pos = [], 0
    for d in documents:
        assert digest(d['text'].encode()) == d['sha256']
        sources.append(dict(source_id=d['source_id'],char_start=pos,char_end=pos+len(d['text']),source_sha256=d['sha256']))
        pos += len(d['text'])+2
    candidates = []
    for e in receipt['ordinary_public_native_decoded'][0][0]:
        a,b = e['start'],e['end']
        assert joined[a:b] == e['text']
        s = next(s for s in sources if s['char_start']<=a<b<=s['char_end'])
        loc = dict(source_id=s['source_id'],start=a-s['char_start'],end=b-s['char_start'],source_sha256=s['source_sha256'])
        candidates.append(dict(loc,id=digest(canonical(loc)),word_start=starts.index(a),word_end=ends.index(b)+1,identity_sha256=identity(joined[a:b])))
    return dict(world_pin=receipt['world_pin'],sources=sources,word_starts=starts,word_ends=ends,candidates=candidates),documents


class Tests(unittest.TestCase):
    def test_real_receipt(self):
        m,d=fixture();p=propose(m,d)
        self.assertEqual(len(m['word_starts']),337)
        self.assertEqual(len(p['candidates']),3)
        self.assertEqual([(x['source_id'],x['start'],x['end']) for x in p['candidates']],[(d[1]['source_id'],0,10),(d[1]['source_id'],251,256),(d[3]['source_id'],148,157)])
    def test_pair_eligibility_and_oracle_diagnostic(self):
        m,d=fixture();p=propose(m,d)
        receipt=json.loads((ROOT/'results/cpu_relex.json').read_text())
        gold=receipt['edge_diagnostics']['gold_diagnostics']
        def eligible(rows):
            locs={(r['source_id'],r['start'],r['end']) for r in rows}
            return sum(all((g['gold']['source_id'],g['gold'][f'{side}_start'],g['gold'][f'{side}_end']) in locs for side in ('head','tail')) for g in gold)
        self.assertEqual(eligible(m['candidates']),12)
        self.assertEqual(eligible(m['candidates']+p['candidates']),18)
        # Not inference: delete all non-gold paths and give missing gold edges
        # probability 1, while holding the existing true scores fixed.
        tasks=json.loads((ROOT/'tasks.json').read_text())['tasks']
        possible=[]
        for q in tasks:
            if not q['primary']:continue
            state={q['seed']:1.0}
            for rel in q['path']:
                following={}
                for r in gold:
                    g=r['gold']
                    if g['relation']!=rel or g['head'] not in state:continue
                    v=state[g['head']]*(r['max_probability'] if r['directed_pair_admitted'] else 1.0)
                    following[g['tail']]=max(following.get(g['tail'],0),v)
                state=following
            if {k for k,v in state.items() if v>=0.25}==set(q['expected_answers']):possible.append(q['id'])
        self.assertEqual(possible,['q01','q02','q03','q04','q08','q11','q12','q13'])
    def test_budget(self):
        m,d=fixture()
        with self.assertRaises(ValueError): propose(m,d,max_candidates=15)
    def test_corrupt(self):
        m,d=fixture();d[0]['text']+='!'
        with self.assertRaises(ValueError):propose(m,d)
    def test_duplicate(self):
        m,d=fixture();m['candidates'].append(m['candidates'][0])
        with self.assertRaises(ValueError):propose(m,d)
    def test_idempotent(self):
        m,d=fixture();m['candidates']+=propose(m,d)['candidates']
        self.assertEqual(propose(m,d)['candidates'],[])
    def test_native_shape_seam(self):
        class Span(torch.nn.Module):
            def forward(self,w,i):return w[:,i[0,:,0]]+w[:,i[0,:,1]]
        model=SimpleNamespace(training=False,config=SimpleNamespace(span_mode='token_level'),model=SimpleNamespace(training=False,span_rep_layer=Span().eval()))
        a=dict(word_states=np.arange(24,dtype=np.float32).reshape(1,6,4),word_mask=np.ones((1,6),dtype=bool))
        s=score_spans(model,a,[(0,1),(1,4)])
        np.testing.assert_array_equal(s[0],[a['word_states'][0,0]*2,a['word_states'][0,1]+a['word_states'][0,3]])
        with self.assertRaises(ValueError):score_spans(model,a,[(0,7)])

    def test_pair_delta_and_fail_closed(self):
        m,d=fixture();m['model_pin']='test';m['relations']=['r1','r2']
        class Span(torch.nn.Module):
            def forward(self,w,i):return w[:,i[0,:,0]]+w[:,i[0,:,1]]
        model=SimpleNamespace(training=False,_resident_model_pin='test',config=SimpleNamespace(span_mode='token_level',relations_layer='none',triples_layer=None),model=SimpleNamespace(training=False,span_rep_layer=Span().eval(),pair_rep_layer=torch.nn.Linear(8,4,bias=False).eval()))
        torch.manual_seed(7)
        with torch.no_grad():model.model.pair_rep_layer.weight.copy_(torch.rand(4,8))
        a=dict(word_states=np.arange(337*4,dtype=np.float32).reshape(1,337,4)/1000,word_mask=np.ones((1,337),dtype=bool))
        spans=[(c['word_start'],c['word_end']) for c in m['candidates']]
        a['endpoint_vectors']=score_spans(model,a,spans);a['entity_spans']=np.array([[(h,t-1) for h,t in spans]]);a['entity_mask']=np.ones((1,13),dtype=bool)
        pairs=[(h,t) for h in range(13) for t in range(13) if h!=t]
        a['pair_indices']=np.array([pairs]);a['pair_mask']=np.ones((1,len(pairs)),dtype=bool)
        a['pair_inputs']=np.array([[np.concatenate((a['endpoint_vectors'][0,h],a['endpoint_vectors'][0,t])) for h,t in pairs]])
        a['relation_states']=np.ones((1,2,4),dtype=np.float32)
        p=propose(m,d);delta=score_proposed_pairs(model,m,a,p)
        self.assertEqual(len(delta['pairs']),14);self.assertEqual(np.asarray(delta['logits']).shape,(14,2));self.assertEqual(delta['old_endpoint_max_error'],0)
        self.assertTrue(all(h!=t for h,t in delta['pairs']))
        a['pair_inputs'][0,0,0]+=1
        with self.assertRaises(ValueError):score_proposed_pairs(model,m,a,p)
        a['pair_inputs'][0,0,0]-=1
        a['endpoint_vectors'][0,0,0]+=1
        with self.assertRaises(ValueError):score_proposed_pairs(model,m,a,p)

if __name__=='__main__':unittest.main()
