"""B=convex bond polynomial, A=unconstrained, Q=quadratic, V=value-only B."""
from design import *
from minim import libs
from neural import jobs,metrics,saveout
from scipy.optimize import lsq_linear
from scipy.linalg import helmert
import pandas as pd
def coeff(data,l,w,k):
    v,n,e=data[:,:l],data[:,l:2*l],data[:,-3]
    D=np.diff(np.eye(l),axis=0)
    # Independent edge pairs including non-neighbors form the full
    # reflection-even quadratic on the mean-zero potential space.
    pairs=[];cols=[]
    R=2*w
    for p in [2,4,6,8]:
        if p>2 and k=='Q':break
        for i in range(l):
            for j in range(i+1,l):
                if i+j>l-1 or (p>2 and j!=i+1):continue
                pairs.append((p,i,j))
                pairs_mirror=sorted({(i,j),(l-1-j,l-1-i)})
                col=np.zeros((len(v),l+1))
                for r,s in pairs_mirror:
                    d=(v[:,s]-v[:,r])/R
                    col[:,0]+=d**p
                    col[:,s+1]+=p*d**(p-1)/R
                    col[:,r+1]-=p*d**(p-1)/R
                cols.append(col)
    design=np.stack(cols,axis=2)
    M=design[:,0,:]
    A=M-M.mean(0)
    b=-e+e.mean()
    if k!='V':
        fac=v.std()*np.sqrt(.5)
        A=np.vstack([A,fac*design[:,1:].reshape(-1,len(cols))])
        b=np.r_[b,fac*(1-n).ravel()]
    low=np.array([-np.inf if p==2 or k=='A' else 0. for p,i,j in pairs])
    ridge=1.e-10
    A=np.vstack([A,np.sqrt(len(e)*ridge)*np.eye(len(cols))])
    b=np.r_[b,np.zeros(len(cols))]
    sol=lsq_linear(A,b,bounds=(low,np.inf),method='bvls',tol=1.e-13,max_iter=500)
    assert sol.success
    Q=np.zeros((l,l));c=np.zeros((l-1,3))
    for (p,i,j),a in zip(pairs,sol.x):
        for r,s in {(i,j),(l-1-j,l-1-i)}:
            if p==2:
                z=np.eye(l)[r]-np.eye(l)[s]
                Q+=2*a*np.outer(z,z)/R**2
            else:c[r,p//2-2]=a/R**p
    B=helmert(l);lam,T=np.linalg.eigh(B@Q@B.T)
    if k!='A':Q=B.T@((T*np.maximum(lam,0))@T.T)@B
    const=-e.mean()-evaluate((0,Q,c),v,False)[0].mean()
    return (const,Q,c),lam.min(),len(cols)+1
def evaluate(params,v,hessian=True):
    a,Q,c=params
    l=Q.shape[0];D=np.diff(np.eye(l),axis=0)
    z=v@D.T
    y=a+.5*((v@Q)*v).sum(1)
    grad=v@Q
    diag=np.zeros_like(z)
    for i,p in enumerate((4,6,8)):
        y+=z**p@c[:,i]
        grad+=((p*c[:,i])*z**(p-1))@D
        if hessian:diag+=(p*(p-1)*c[:,i])*z**(p-2)
    H=Q+(D.T*diag[:,None,:])@D if hessian else None
    return y,grad,H
def infer(params,data,radius,nstarts):
    a,Q,c=params;l=len(Q)
    v,n=data[:,:l],data[:,l:2*l];lin=n-1
    y,grad,H=evaluate(params,v)
    weights=np.r_[a,Q.ravel(),c.ravel()]
    rng=np.random.default_rng(717)
    starts=rng.uniform(-1,1,(nstarts,len(v),l))*radius;starts[0]=0
    opt=np.empty((nstarts,len(v),l+3))
    libs[l].solve_many(weights,-1,len(v)*nstarts,np.tile(lin,(nstarts,1)),starts,0,radius,opt)
    res=opt[opt[:,:,l].argmin(0),np.arange(len(v))]
    x=res[:,:l];fn=res[:,l]
    assert np.max(abs(evaluate(params,x,False)[0]+(x*lin).sum(1)-fn))<1e-8
    gap=y+(lin*v).sum(1)-fn
    return dict(E=-y,F=-fn,n=1-grad,v=x,H=H,grad=grad,gap=gap,kkt=res[:,l+1],E0=-y,curv=np.linalg.eigvalsh(H)[:,0],boundary=np.ptp(x,axis=1)>=2*radius-1e-5)
def run(base):
    l,u,w,s,m=base
    train=np.load(file(l,u,w))[f'train{s}'][:m]
    rows=[]
    for k in 'QABV':
        params,lo,num=coeff(train,l,w,k)
        for testw in ([w,3] if w==2 and m==512 else [w]):
            data=np.load(file(l,u,testw))['test']
            row,profile=metrics((*base,k),data,infer(params,data,testw,3 if k=='A' else 1),testw)
            row.update(lmin=lo,parameters=num)
            rows.append((row,profile))
    return rows
if __name__=='__main__':
    with threadpool_limits(1),Pool(int(sys.argv[1])) as pool:
        t=time.time();out=[]
        for l in (6,8,10):
            for u in (12,8,4):
                while not file(l,u,3).exists():time.sleep(1)
                todo=[j[:-1] for j in jobs() if j[:2]==(l,u) and j[-1]=='F']
                for batch in pool.imap_unordered(run,todo):out.extend(batch)
                print(l,u,len(out),time.time()-t,flush=True)
                saveout('poly',out)
