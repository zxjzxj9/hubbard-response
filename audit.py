"""Sensitivity of all flagged neural density optimizations to SLSQP refinement."""
from design import *
import neural,balanced,extra,model
import pandas as pd
from scipy.optimize import minimize
def refine(r):
    name=r['name']
    net={'extra':extra,'neural':neural,'balanced':balanced}[name]
    l,u,w,k,m,s,testw=(r[x] for x in ('L','U','W','method','m','seed','testW'))
    job=(l,u,w,s,m,k)
    test=np.load('data/extra.npz' if name=='extra' else file(l,u,testw))['test']
    res=net.infer(job,test,testw)
    p=np.load(net.wt(job))['p']
    ids=np.where(res['kkt']>1e-6)[0]
    z=[]
    for i in ids:
        v=test[i,:l]
        def obj(x):
            val,g=model.predict(p,x[None,:])
            return val[0]+v@x/4,g[0]+v/4
        x0=4*(res['n'][i]-1)
        sol=minimize(obj,x0,jac=True,method='SLSQP',bounds=[(-4.,4.)]*l,constraints=dict(type='eq',fun=lambda x:x.sum(),jac=lambda x:np.ones(l)),options=dict(ftol=1e-13,maxiter=2000))
        x=sol.x
        assert abs(x.sum())<1e-7
        val,g=obj(x)
        fw=g@x+4*np.abs(g-np.median(g)).sum()
        before=res['E'][i];after=min(val,before)
        z.append(dict(name=name,L=l,U=u,W=w,testW=testw,method=k,m=m,seed=s,i=i,success=sol.success,fw=fw,decrease=before-after,MAEchange=(abs(after-test[i,-3])-abs(before-test[i,-3]))/len(test)))
    return z
if __name__=='__main__':
    rows=[]
    for name in ['neural','balanced','extra']:
        t=pd.read_csv('results/'+name+'.csv')
        for r in t[t.method.str[0].isin(list('FGDH')) & (t.kkt_bad>0)].to_dict('records'):
            rows.append(dict(name=name,**r))
    with threadpool_limits(1),Pool(6) as pool:
        z=pd.DataFrame([x for part in pool.map(refine,rows) for x in part])
    z.to_csv('results/refine.csv',index=False)
    print(z.groupby(['name','method']).agg(dict(success=['mean','size'],fw='max',decrease='max',MAEchange='sum')))
    print(z.query("L==10 and U==12 and W==2 and W==testW").groupby(['name','method','m']).MAEchange.sum()*1e6/12)
