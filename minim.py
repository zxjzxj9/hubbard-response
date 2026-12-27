import ctypes as ct
import numpy as np, pandas as pd
import model
from model import predict,params,center,K

from threadpoolctl import threadpool_limits
from multiprocessing import Pool
from pathlib import Path
import sys,time
vec=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
libs={l:ct.CDLL(f'./opt{l}.so') for l in [6,8,10]}
for lib in libs.values():
    lib.solve_many.argtypes=[vec,ct.c_int,ct.c_int,vec,vec,ct.c_int,ct.c_double,vec]
    lib.solve_many.restype=None
def minimize_many(p,linear,isF,radius,nstarts=3):
    L=linear.shape[1]
    c,w,b,a=params(p)
    W=np.c_[w.T,b,a/4]
    weights=np.r_[c,W.ravel(),W[:,list(range(L))[::-1]+[L,L+1]].ravel()]
    rng=np.random.default_rng(717)
    starts=rng.uniform(-1,1,(nstarts,len(linear),L))*(3 if isF else radius)
    starts[0]=0
    opt=np.empty((nstarts,len(linear),L+3))
    libs[L].solve_many(weights,2*K,len(linear)*nstarts,np.ascontiguousarray(np.tile(linear,(nstarts,1))),starts,int(isF),float(radius),opt)
    res=opt[opt[:,:,L].argmin(0),np.arange(len(linear))]
    x=res[:,:L]
    assert np.abs(x.sum(1)).max()<1e-7
    assert (np.abs(x).max()<=4+1e-9 if isF else np.ptp(x,axis=1).max()<=radius*2+1e-8)
    err=np.abs(predict(p,x)[0]+(linear*x).sum(1)-res[:,L])
    assert err.max()<1e-8
    return x,res[:,L],res[:,L+1],opt[0,:,L]-res[:,L],opt[0,:,:L]
