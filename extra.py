from balanced import *
import bond
def wt(job):
    l,u,w,s,m,k=job
    return Path('weights')/f'holdout_{s}_{m}_{k}.npz'
def fit(job):
    l,u,w,s,m,k=job
    model.L=l
    cap=1600 if k.endswith('2') else 800
    k=k[0]
    if wt(job).exists():return
    x,y,g=arrays(np.load('data/extra.npz')[f'train{s}'][:m],l,'F' if k in 'FGDH' else 'E')
    M,R=matrices(l,k if k in 'DHTJ' else 'G')
    x,g=x@M,g@R
    scale,mu,sd=x.std(),y.mean(),y.std()
    x,y,g=map(np.ascontiguousarray,(x/scale,(y-mu)/sd,g*scale/sd))
    rng=np.random.default_rng(84800+s)
    p=np.r_[0.,rng.normal(0,.48,(l,K)).ravel(),rng.uniform(0,2.5,K),np.full(K,.14)]
    p[0]=np.mean(y-predict(p,x)[0])
    bounds=[(None,None)]*(len(p)-K)+[(0,None)]*K if k in 'GHJCY' else None
    nit=0
    for repeat in range(16):
        sol=minimize(loss_c,p,args=(x,y,g,0. if k in 'XY' else .5),jac=True,method='L-BFGS-B',bounds=bounds,
            options=dict(maxiter=cap-nit,ftol=1e-14 if repeat==0 else 1e-15,gtol=1e-10,maxcor=25 if repeat==0 else 12,maxls=60))
        p=sol.x.copy();nit+=sol.nit
        if nit>=cap or sol.nit<2:break
    p[0]=p[0]*sd+mu;p[1:1+l*K]=(M@p[1:1+l*K].reshape(l,K)).ravel()/scale;p[-K:]*=sd
    np.savez(wt(job),p=p,nit=nit,loss=sol.fun)
def infer(job,data,radius):
    l,u,w,s,m,k=job
    model.L=l
    cap=1600 if k.endswith('2') else 800
    k=k[0]
    saved=np.load(wt(job));k='F' if k in 'FGDH' else 'E';p=saved['p']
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
    db=np.load('data/extra.npz')
    data=db['test']
    if k in 'BV':
        params,_,_=bond.coeff(db[f'train{s}'][:m],l,w,k)
        pred=bond.infer(params,data,w,1)
    else:
        fit(job)
        pred=infer(job,data,w)
    return metrics(job,data,pred,w)
if __name__=='__main__':
    with threadpool_limits(1),Pool(int(sys.argv[1])) as pool:
        while not Path('data/extra.npz').exists():time.sleep(2)
        todo=[(10,12,2,s,m,k) for s in range(12) for m in [1024,32,128,512] for k in (list('ECXYBV')+ (list('FGHDJT')+[x+'2' for x in 'FECGDHTJ'] if m==1024 else []))]
        t=time.time()
        out=[]
        for i,batch in enumerate(pool.imap_unordered(run,todo)):
            out.append(batch)
            if i%24==0:print(i,time.time()-t,flush=True)
        saveout('extra',out)
