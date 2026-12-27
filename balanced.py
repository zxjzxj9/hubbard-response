from neural import *
from response import spin
from functools import lru_cache
@lru_cache(None)
def matrices(l,k):
    if k=='G':return np.eye(l),np.eye(l)
    lam,Z=np.linalg.eigh(spin(l))
    a=.5 if k in 'TJ' else -.5
    return tuple((Z[:,1:]*lam[1:]**exp)@Z[:,1:].T for exp in (a,-a))
def fit(job):
    l,u,w,s,m,k=job
    model.L=l
    if wt(job).exists():return
    x,y,g=arrays(np.load(file(l,u,w))[f'train{s}'][:m],l,'F' if k in 'GDH' else 'E')
    M,R=matrices(l,k)
    x,g=x@M,g@R
    scale,mu,sd=x.std(),y.mean(),y.std()
    x,y,g=map(np.ascontiguousarray,(x/scale,(y-mu)/sd,g*scale/sd))
    rng=np.random.default_rng(95700+s)
    p=np.r_[0.,rng.normal(0,.48,(l,K)).ravel(),rng.uniform(0,2.5,K),np.full(K,.14)]
    p[0]=np.mean(y-predict(p,x)[0])
    bounds=[(None,None)]*(len(p)-K)+[(0,None)]*K if k in 'GHJ' else None
    nit=0
    for repeat in range(16):
        sol=minimize(loss_c,p,args=(x,y,g,.5),jac=True,method='L-BFGS-B',bounds=bounds,
            options=dict(maxiter=800-nit,ftol=1e-14 if repeat==0 else 1e-15,gtol=1e-10,maxcor=25 if repeat==0 else 12,maxls=60))
        p=sol.x.copy();nit+=sol.nit
        if nit>=800 or sol.nit<2:break
    p[0]=p[0]*sd+mu;p[1:1+l*K]=(M@p[1:1+l*K].reshape(l,K)).ravel()/scale;p[-K:]*=sd
    np.savez(wt(job),p=p,nit=nit,loss=sol.fun)
def infer(job,data,radius):
    l,u,w,s,m,k=job
    model.L=l
    saved=np.load(wt(job));k='F' if k in 'GDH' else 'E';p=saved['p']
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
if __name__=='__main__':
    with threadpool_limits(1),Pool(int(sys.argv[1])) as pool:
        check();records=[];t=time.time()
        for l in [6,8,10]:
            for u in [12,8,4]:
                while not file(l,u,3).exists():time.sleep(1)
                todo=[(*j[:-1],k) for j in jobs() if j[0]==l and j[1]==u and j[-1]=='F' for k in 'GDHTJ']
                for batch in pool.imap_unordered(run,todo):
                    records.extend(batch)
                print(l,u,len(records),time.time()-t,flush=True)
                saveout('balanced',records)
