import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
import ctypes as ct,time,sys
from multiprocessing import Pool
from reference import make_h
from pathlib import Path
from threadpoolctl import threadpool_limits
lib=ct.CDLL('./ground.so')
i32=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
d64=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.ground.argtypes=[ct.c_int,i32,i32]+[d64]*5
lib.ground.restype=ct.c_int
def init(l,u):
    global A,O,start,diag,L
    L=l
    H,o=make_h(l,float(u))
    m=round(len(o)**.5)
    # symmetric combinations of |up,down> and |down,up>
    i,j=np.triu_indices(m); k=np.arange(len(i))
    a=np.where(i==j,.5,np.sqrt(.5))
    P=sp.csr_matrix((np.r_[a,a],(np.r_[k,k],np.r_[i*m+j,j*m+i])),shape=(len(i),m*m))
    Z=(P@H@P.T).tocsr()
    diag=Z.diagonal()
    O=np.ascontiguousarray(o[i*m+j],float)
    _,p=eigsh(Z,k=1,which='SA',tol=1.e-13,v0=np.ones(len(i)))
    start=np.ascontiguousarray(abs(p[:,0]))
    A=Z.copy(); A.setdiag(0);A.eliminate_zeros();A.sort_indices()
def solve(v):
    pv=O@v
    d=diag+pv
    x=np.empty_like(d); info=np.zeros(2)
    it=lib.ground(len(d),A.indptr,A.indices,A.data,d,start,x,info)
    if it<0:
        _,q=eigsh(A+sp.diags(d),k=1,which='SA',v0=start,tol=1e-13)
        x=np.abs(q[:,0])
    x/=np.linalg.norm(x)
    n=(x*x)@O
    h=A@x+diag*x
    F=x@h
    h+=pv*x
    E=x@h
    res=np.linalg.norm(h-E*x)
    assert res<1e-8 and abs(E-F-v@n)<1e-10 and x.min()>-1e-7
    return np.r_[v,n,E,F,res,it]
def potentials(l,s,N,amp=2):
    x=np.random.default_rng(s).uniform(-amp,amp,(N,l))
    return x-x.mean(1,keepdims=True)
