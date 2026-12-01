"""Encoder-agnostic atlas component: persistent latent transport and need-wise read budget.
No source text, gold links, or document-coordinate transition graph is kept in the world.
"""
import numpy as np


def unit(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError('expected finite matrix')
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm<=1e-12):
        raise ValueError('zero or invalid vector')
    return x/norm


class AtlasTransport:
    def __init__(self, ids, codes, transition, pin):
        self.ids=tuple(str(i) for i in ids)
        self.codes=unit(codes)
        self.K=np.asarray(transition,dtype=np.float64).copy()
        self.pin=str(pin)
        n,d=self.codes.shape
        if n!=len(self.ids) or len(set(self.ids))!=n or not all(self.ids):
            raise ValueError('invalid document IDs')
        if self.K.shape!=(d,d) or not np.isfinite(self.K).all() or not self.pin:
            raise ValueError('invalid operator or pin')
        self.codes.flags.writeable=False; self.K.flags.writeable=False

    @classmethod
    def fit(cls, ids, codes, pin, neighbors=12, ridge=0.0005, block=128):
        """Learn a shared latent transition from the entire encoded corpus.
        Blocked exact neighbor construction, O(n*n*d) work, O(block*n+block*neighbors*d+n*d+d*d) memory.
        A local positive-similarity barycenter is the source-only training target.
        The neighbor lists and target matrix are discarded; only Z and K persist.
        """
        z=unit(codes); n,d=z.shape
        if not 1<=neighbors<n or not 1<=block or not np.isfinite(ridge) or ridge<=0:
            raise ValueError('invalid fit parameters')
        cross=np.zeros((d,d))
        for lo in range(0,n,block):
            zz=z[lo:lo+block]; s=zz@z.T; rows=np.arange(len(zz));s[rows,lo+rows]=-np.inf
            ix=np.argsort(-s,axis=1,kind='stable')[:,:neighbors]
            w=np.maximum(np.take_along_axis(s,ix,axis=1),0)**3
            denom=w.sum(1,keepdims=True); y=np.einsum('ij,ijd->id',w,z[ix])/np.maximum(denom,1e-15)
            y[denom[:,0]<=1e-15]=zz[denom[:,0]<=1e-15]
            cross+=zz.T@y
        K=np.linalg.solve(z.T@z/n+ridge*np.eye(d),cross/n)
        return cls(ids,z,K,pin)

    def directions(self, needs, propagate=True):
        """Two recurrent latent steps; anchor the final readout to each original need."""
        q=unit(needs)
        if q.shape[1]!=self.codes.shape[1] or not len(q):raise ValueError('need dimension')
        if not propagate:return q
        def step(x):
            y=x@self.K; norm=np.linalg.norm(y,axis=1,keepdims=True)
            return np.where(norm>1e-12,y/np.maximum(norm,1e-12),x)
        a=step(q);b=step(a)
        return .6*q+.3*a+.1*b

    def scores(self, needs, propagate=True):
        return self.directions(needs,propagate)@self.codes.T

    def query(self, needs, budget, pin, seen=(), next_need=0, propagate=True):
        """One final document readout, then equal need-wise scheduling.
        'seen' are prior exact-read IDs, not presumed relevant; cursor prevents starvation.
        """
        if pin!=self.pin:raise ValueError('wrong world pin')
        if type(budget) is not int or budget<0:raise ValueError('invalid budget')
        s=self.scores(needs,propagate);m,n=s.shape
        if type(next_need) is not int or not 0<=next_need<m:raise ValueError('invalid need cursor')
        known=set(self.ids); used=set(seen)
        if not used<=known:raise ValueError('unknown seen ID')
        order=np.argsort(-s,axis=1,kind='stable');p=[0]*m;out=[];cursor=next_need
        for _ in range(min(budget,n-len(used))):
            i=cursor
            while self.ids[order[i,p[i]]] in used:p[i]+=1
            j=int(order[i,p[i]]);p[i]+=1;used.add(self.ids[j]);out.append({'need':i,'id':self.ids[j],'score':float(s[i,j])})
            cursor=(cursor+1)%m
        return {'pin':self.pin,'reads':out,'next_need':cursor,'propagated':bool(propagate)}

    def save(self, path):
        with open(path,'xb') as f:
            np.savez_compressed(f,ids=np.asarray(self.ids),codes=self.codes,K=self.K,pin=np.asarray(self.pin),schema=np.asarray(1))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if f['schema'].item()!=1:raise ValueError('unsupported world schema')
            return cls(f['ids'].tolist(),f['codes'],f['K'],f['pin'].item())
