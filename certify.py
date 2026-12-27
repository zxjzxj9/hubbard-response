"""Upper bound on optimization error using the support function."""
import balanced as nn
import numpy as np,pandas as pd
from design import *
def work(t):
    s,m,k=t
    job=(10,12,2,s,m,k)
    test=np.load(file(10,12,2))['test']
    v,n=test[:,:10],test[:,10:20]
    pred=nn.infer(job,test,2)
    p=np.load(nn.wt(job))['p']
    assert p[-nn.K:].min()>=0.
    if k in 'GH':
        x=4*(pred['n']-1)
        g=nn.predict(p,x)[1]+v/4
        h=4*np.abs(g-np.median(g,axis=1,keepdims=True)).sum(1)
    else:
        x=pred['v']
        g=nn.predict(p,x)[1]+n-1
        h=2*np.abs(g-g.mean(1,keepdims=True)).sum(1)
    gap=h+np.sum(x*g,1)
    assert min(gap)>-1e-10
    return pd.DataFrame(dict(seed=s,m=m,method=k,i=np.arange(len(test)),fw=gap))
if __name__=='__main__':
    with threadpool_limits(1),Pool(5) as pool:
        a=pd.concat(pool.map(work,[(s,m,k) for s in range(12) for m in [32,1024] for k in 'CGHJ']))
    a.to_csv('results/certificate.csv.gz',index=False)
    print(a.groupby(['m','method']).fw.agg(['mean','median','max']))
