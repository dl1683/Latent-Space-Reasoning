"""Isolated NumPy replay of the pinned projection formula, no model or held data."""
import numpy as np
import tracemalloc
from itertools import product
_LEVELS=127

def _project_quantized_keys(addresses, key_map):
    projected = addresses @ key_map
    magnitude = (np.abs(projected) + _LEVELS // 2) // _LEVELS
    return np.sign(projected) * np.minimum(magnitude, _LEVELS)

def main():
    n,w=512,16
    for k in (16,64,128,256,512):
        # One source span per retained continuation (minimum legal inventory).
        # bytes for source f64 coordinates + source i8 keys + 2 f64 continuation vectors.
        raw=n*(24*w+k)
        addresses=np.full((n,w),2,dtype=np.int64)
        key_map=np.ones((w,k),dtype=np.int64)
        tracemalloc.start(); start=tracemalloc.get_traced_memory()[0]
        projected=_project_quantized_keys(addresses,key_map)
        peak=tracemalloc.get_traced_memory()[1]-start; tracemalloc.stop()
        assert projected.shape==(n,k) and np.all(projected==0)
        lower=24*n*k # three simultaneous int64 n*k arrays at np.sign/magnitude/minimum expression
        print(f'{n=} {w=} {k=} {raw=} flat={4*raw} shared={5*raw} analytic_lower={lower} traced_peak={peak}')
        if k>=256:
            assert lower>5*raw and peak>5*raw
    # Check shape-based lower bound for all integer aspect ratios in a finite range.
    for w,k in product(range(1,65),range(1,513)):
        assert (24*k>5*(24*w+k)) == (19*k>120*w)
    print('32768 algebra cases verified; projected values verified at all five shapes')
if __name__=='__main__': main()
