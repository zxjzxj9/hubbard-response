"""Exact diagonalization in a fixed spin sector. Energies in hopping units."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from itertools import combinations
from multiprocessing import Pool
from threadpoolctl import threadpool_limits

L=6
U=4.
SIZES=[32,64,128,256,512,1024]
SEEDS=list(range(5))
TEST=512
def make_h(l,u):
    configs=np.array([np.isin(np.arange(l),sl) for sl in combinations(range(l),l//2)],int)
    m=len(configs)
    # For open boundary conditions all nearest-neighbor hops within one spin
    # sector have matrix element -t in site order.
    h=np.zeros((m,m))
    for i,z in enumerate(configs):
        for j,y in enumerate(configs):
            d=np.flatnonzero(z!=y)
            if len(d)==2 and d[1]==d[0]+1: h[i,j]=-1.
    eye=sp.eye(m)
    kin=sp.kron(h,eye)+sp.kron(eye,h)
    double=(configs@configs.T).ravel()
    occ=(configs[:,None,:]+configs[None,:,:]).reshape(m*m,l)
    return (kin+sp.diags(u*double)).tocsr(),occ
