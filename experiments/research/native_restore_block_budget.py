import numpy as np
import tracemalloc
from hashlib import sha256
L=127

def reservation(s,d,w,k,b,shared):
    if min(s,d)<0 or min(w,k,b)<1 or d>s or w*L*L+L//2>2**63-1:
        raise ValueError('invalid geometry')
    r=s*(8*w+k)+16*d*w
    o=s*w+d*(w+k)
    return (2 if shared else 1)*r+2*o+16*b*(w+k)+b*max(w,k)

def old(a,v,m):
    p=np.rint(L*a).astype(np.int64)@m
    return (np.sign(p)*np.minimum((np.abs(p)+L//2)//L,L)).astype(np.int8),np.rint(L*v).astype(np.int8)

def convert(a,v,m,b,cap):
    if a.ndim!=2 or v.shape!=a.shape or m.ndim!=2 or m.shape[0]!=a.shape[1] or m.shape[1]<1:
        raise ValueError('shape/map')
    d,w=a.shape;k=m.shape[1]
    if m.dtype!=np.int64 or not m.flags.c_contiguous:raise ValueError('shape/map')
    if m.min() < -L or m.max() > L:raise ValueError('map range')
    if reservation(d,d,w,k,b,False)>cap:raise MemoryError('preflight')
    f=np.empty((b,w),np.float64);q=np.empty((b,w),np.int64)
    p=np.empty((b,k),np.int64);t=np.empty((b,k),np.int64)
    mask=np.empty((b,max(w,k)),bool)
    keys=np.empty((d,k),np.int8);vals=np.empty((d,w),np.int8)
    for i in range(0,d,b):
        j=min(d,i+b);n=j-i
        F,Q,P,T,B=f[:n],q[:n],p[:n],t[:n],mask[:n,:w]
        for x,dst in ((a[i:j],Q),(v[i:j],vals[i:j])):
            np.isfinite(x,out=B)
            if not B.all():raise ValueError('nonfinite')
            np.greater(x,1,out=B)
            if B.any():raise ValueError('range')
            np.less(x,-1,out=B)
            if B.any():raise ValueError('range')
            np.multiply(x,L,out=F);np.rint(F,out=F);np.copyto(dst,F,casting='unsafe')
        np.matmul(Q,m,out=P)
        np.abs(P,out=T);np.add(T,L//2,out=T);np.floor_divide(T,L,out=T);np.minimum(T,L,out=T)
        np.sign(P,out=P);np.multiply(P,T,out=P);np.copyto(keys[i:j],P,casting='unsafe')
    return np.frombuffer(keys.tobytes(),np.int8).reshape(keys.shape),np.frombuffer(vals.tobytes(),np.int8).reshape(vals.shape)

if __name__=='__main__':
    rng=np.random.default_rng(42);checks=0
    for d in (0,1,7,31,65):
      for w,k in ((1,1),(3,17),(17,3),(16,256),(32,32)):
        m=rng.integers(-127,128,(w,k),dtype=np.int64)
        av=rng.choice(np.r_[np.linspace(-1,1,257), (np.arange(-126,127)+.5)/127],(d,2,w)).astype('<f8')
        a,v=av[:,0],av[:,1];exp=old(a,v,m)
        for b in (1,4,16,64):
          cap=reservation(d,d,w,k,b,False)
          try:convert(a,v,m,b,cap-1);raise AssertionError('accepted')
          except MemoryError:pass
          got=convert(a,v,m,b,cap)
          assert all(np.array_equal(x,y) and not x.flags.writeable for x,y in zip(got,exp));checks+=1
    print('parity and cap checks',checks)
    d,w,k=512,16,256
    av=rng.uniform(-1,1,(d,2,w)).astype('<f8');a,v=av[:,0],av[:,1];m=rng.integers(-127,128,(w,k),dtype=np.int64)
    for b in (8,32,128,512):
      cap=reservation(d,d,w,k,b,False)
      tracemalloc.start();x=convert(a,v,m,b,cap);peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
      assert all(np.array_equal(u,z) for u,z in zip(x,old(a,v,m)))
      print('block',b,'traced',peak,'explicit work arrays',16*b*(w+k)+b*max(w,k),'reservation',cap)
    print('numpy',np.__version__)
