from latent_operator import AtlasTransport
import numpy as np,tempfile,pathlib

def main():
    rng=np.random.default_rng(17); z=rng.normal(size=(101,16));q=rng.normal(size=(3,16));ids=[str(i) for i in range(101)]
    a=AtlasTransport.fit(ids,z,'demo',block=11);b=AtlasTransport.fit(ids,z,'demo',block=101)
    np.testing.assert_allclose(a.K,b.K,atol=1e-12)
    o=np.linalg.qr(rng.normal(size=(16,16)))[0];c=AtlasTransport.fit(ids,z@o,'demo',block=19)
    np.testing.assert_allclose(a.scores(q),c.scores(q@o),atol=1e-12)
    assert not np.allclose(a.scores(q),a.scores(q,False))
    def names(r):return [(x['need'],x['id']) for x in r['reads']]
    with tempfile.TemporaryDirectory() as d:
        p=pathlib.Path(d)/'w.npz';a.save(p);loaded=AtlasTransport.load(p);p.unlink()
        for prop in [False,True]:
            for n in range(32):
                full=names(a.query(q,n,'demo',propagate=prop));seen=[];cursor=0;out=[]
                for step in range(n):
                    r=loaded.query(q,1,'demo',seen,cursor,prop);out+=names(r);seen.append(r['reads'][0]['id']);cursor=r['next_need']
                assert out==full and len(set(seen))==n
            assert names(a.query(q,1000,'demo',ids[:3],propagate=prop))==names(loaded.query(q,1000,'demo',ids[:3],propagate=prop))
        for f in [lambda:loaded.query(q,5,'wrong'),lambda:loaded.query(q,-1,'demo'),lambda:loaded.query(q,2,'demo',['unknown']),lambda:loaded.query(np.zeros((1,16)),2,'demo'),lambda:loaded.query(q,2,'demo',next_need=3)]:
            try:f()
            except ValueError:pass
            else:raise AssertionError('must reject')
    print('64 split-budget parity cases, 2 exhaustive reload comparisons, 5 rejection cases; block and orthogonal-coordinate parity passed')
if __name__=='__main__':main()
