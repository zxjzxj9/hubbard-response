import ctypes as ct
import time,sys,os
import numpy as np
from multiprocessing import Pool
from pathlib import Path
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
import model
from model import K,mirror,loss,predict
lib=ct.CDLL('./loss.so')
arr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.compute.argtypes=[ct.c_int,ct.c_int,arr,arr,arr,arr,ct.c_double,arr]
lib.compute.restype=ct.c_double
def loss_c(p,x,y,g,beta,wd=1e-7):
    grad=np.empty_like(p)
    val=lib.compute(x.shape[1],len(y),p,x,y,g,beta,grad)
    grad[1:]+=2*wd*p[1:]
    return val+wd*(p[1:]@p[1:]),grad
def check():
    rng=np.random.default_rng(595)
    for L in (6,8,10):
        model.L=L
        p=rng.normal(size=1+(L+2)*K)
        x=rng.normal(size=(64,L));y=rng.normal(size=64);g=rng.normal(size=x.shape)
        for b in (0.,.5):
            a,h=loss(p,mirror(x),y,g,b)
            v,z=loss_c(p,x,y,g,b)
            print('loss/reference check',L,b,abs(v-a),abs(h-z).max())
            assert abs(v-a)<1e-10 and abs(h-z).max()<1e-10
