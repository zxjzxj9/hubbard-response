from design import *
from train import loss_c,check,model,predict,K
from minim import minimize_many
from scipy.optimize import minimize
import pandas as pd
def jobs():
    return [(l,u,w,s,m,k) for l in [6,8,10] for u in [12,8,4] for w in [2,1,3] for s in range(seeds(l,u,w)) for m in budgets(l,u,w) for k in 'FEC']
def wt(job):
    l,u,w,s,m,k=job
    return Path('weights')/f'{tag(l,u,w)}_{s}_{m}_{k}.npz'
def arrays(data,l,k):
    v,n,E,F=data[:,:l],data[:,l:2*l],data[:,-3],data[:,-2]
    if k=='F':return (n-1)*4,F,-v/4
    return v,-E,1-n
def fit(job):
    l,u,w,s,m,k=job
    model.L=l
    if wt(job).exists():return
    x,y,g=arrays(np.load(file(l,u,w))[f'train{s}'][:m],l,k)
    scale,mu,sd=x.std(),y.mean(),y.std()
    x,y,g=map(np.ascontiguousarray,(x/scale,(y-mu)/sd,g*scale/sd))
    rng=np.random.default_rng(95700+s)
    p=np.r_[0.,rng.normal(0,.48,(l,K)).ravel(),rng.uniform(0,2.5,K),np.full(K,.14)]
    p[0]=np.mean(y-predict(p,x)[0])
    bounds=[(None,None)]*(len(p)-K)+[(0,None)]*K if k=='C' else None
    nit=0
    for repeat in range(16):
        sol=minimize(loss_c,p,args=(x,y,g,.5),jac=True,method='L-BFGS-B',bounds=bounds,
            options=dict(maxiter=800-nit,ftol=1e-14 if repeat==0 else 1e-15,gtol=1e-10,maxcor=25 if repeat==0 else 12,maxls=60))
        p=sol.x.copy();nit+=sol.nit
        if nit>=800 or sol.nit<2:break
    p[0]=p[0]*sd+mu;p[1:1+l*K]/=scale;p[-K:]*=sd
    np.savez(wt(job),p=p,nit=nit,loss=sol.fun)
def infer(job,data,radius):
    l,u,w,s,m,k=job
    model.L=l
    saved=np.load(wt(job));p=saved['p']
    x,y,g=arrays(data,l,k)
    val,grad,H=predict(p,x,True)
    z,fn,kkt,improve,z0=minimize_many(p,-g,k=='F',radius)
    gap=val-(x*g).sum(1)-fn
    if k=='F':
        F,E,n,v=val,fn,1+z/4,-4*grad
        E0=E+improve
    else:
        F,E,n,v=-fn,-val,1-grad,z
        E0=E
    return dict(E=E,F=F,n=n,v=v,H=H,grad=grad,gap=gap,kkt=kkt,improve=improve,E0=E0,curv=np.linalg.eigvalsh(H)[:,0],boundary=np.max(abs(z),1)>=3.99999 if k=='F' else np.ptp(z,axis=1)>=2*radius-1e-5)
def metrics(job,data,pr,testw):
    l,u,w,s,m,k=job
    v,n,E,F=data[:,:l],data[:,l:2*l],data[:,-3],data[:,-2]
    a,b,c,d=np.abs(pr['E']-E),np.abs(pr['F']-F),np.abs(pr['n']-n).mean(1),np.abs(pr['v']-v).mean(1)
    prof=np.stack([a,b,c,d],1)
    row=dict(L=l,U=u,W=w,testW=testw,seed=s,m=m,method=k,E=a.mean(),F=b.mean(),n=c.mean(),v=d.mean(),
             E0=np.abs(pr['E0']-E).mean(),E95=np.quantile(a,.95),F95=np.quantile(b,.95),
             wrong=(pr['curv']< -1e-7).mean(),kkt_bad=(pr['kkt']>1e-6).mean(),
             missed=(pr['gap']< -1e-7).mean(),boundary=pr['boundary'].mean(),
             n_bad=((pr['n']<0)|(pr['n']>2)).any(1).mean())
    return row,prof
def run(job):
    l,u,w,s,m,k=job
    fit(job)
    rows=[]
    for testw in ([w,3] if w==2 and m==512 else [w]):
        data=np.load(file(l,u,testw))['test']
        pred=infer(job,data,testw)
        row,profile=metrics(job,data,pred,testw)
        rows.append((row,profile))
    return rows
def saveout(prefix,records):
    records=sorted(records,key=lambda a:tuple(a[0][k] for k in ['L','U','W','testW','m','method','seed']))
    pd.DataFrame([r[0] for r in records]).to_csv('results/'+prefix+'.csv',index=False)
    np.savez_compressed('results/'+prefix+'_errors.npz',errors=np.stack([r[1] for r in records]))
if __name__=='__main__':
    with threadpool_limits(1),Pool(int(sys.argv[1])) as pool:
        check();records=[];t=time.time()
        for l in [6,8,10]:
            for u in [12,8,4]:
                while not file(l,u,3).exists():time.sleep(1)
                todo=[j for j in jobs() if j[0]==l and j[1]==u]
                for batch in pool.imap_unordered(run,todo):
                    records.extend(batch)
                print(l,u,len(records),time.time()-t,flush=True)
                saveout('neural',records)
