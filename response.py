"""Gauge-projected static susceptibility from independent Sternheimer solves."""
from design import *
import pandas as pd
from scipy.sparse.linalg import cg,LinearOperator,eigsh
from scipy.linalg import helmert
from reference import make_h
from itertools import combinations
def spin(l):
    # singlet projectors on neighboring singly occupied sites, in Sz=0 basis
    a=list(combinations(range(l),l//2)); index={v:i for i,v in enumerate(a)}
    P=np.zeros((l-1,len(a),len(a)))
    for r,S in enumerate(a):
        for i in range(l-1):
            if (i in S)==(i+1 in S):continue
            s=index[tuple(sorted(set(S)^{i,i+1}))]
            P[i,r,r]=.5;P[i,r,s]=-.5
    _,V=np.linalg.eigh(-P.sum(axis=0))
    b=np.einsum('i,aij,j->a',V[:,0],P,V[:,0])
    D=np.diff(np.eye(l),axis=0)
    return 8*(D.T*b)@D
def chi(v):
    l=len(v)
    x=np.empty_like(ed.start); info=np.zeros(2)
    d=ed.diag+ed.O@v
    it=ed.lib.ground(len(d),ed.A.indptr,ed.A.indices,ed.A.data,d,ed.start,x,info)
    if it<0:
        x=abs(eigsh(ed.A+ed.sp.diags(d),k=1,which='SA',tol=1e-13,v0=ed.start)[1][:,0])
    x/=np.linalg.norm(x)
    e=x@(ed.A@x+d*x)
    D=d-e
    B=helmert(l)
    R=x[:,None]*((ed.O-(x*x)@ed.O)@B.T)
    A=LinearOperator((len(d),len(d)),matvec=lambda y:ed.A@y+D*y+x*(x@y),dtype=float)
    M=LinearOperator(A.shape,matvec=lambda y:y/D,dtype=float)
    X=np.empty_like(R);err=0
    for j,b in enumerate(R.T):
        y,code=cg(A,b,rtol=2e-10,atol=0,M=M,maxiter=1500)
        assert code==0
        X[:,j]=y; err=max(err,np.linalg.norm(A@y-b)/np.linalg.norm(b))
    S=2*R.T@X
    asym=np.max(abs(S-S.T))
    S=(S+S.T)*.5
    assert np.linalg.eigvalsh(S).min()>0
    return S,err,asym,e
def work(l,u):
    ed.init(l,float(u))
    B=helmert(l);K=spin(l)
    c0,r0,a0,e=chi(np.zeros(l))
    ev=np.linalg.eigvalsh(c0)
    ref=B@K@B.T
    row=dict(L=l,U=u,lo=ev[0],hi=ev[-1],trace=ev.sum(),cond=ev[-1]/ev[0],E=e,
             rel_spin=np.linalg.norm(c0*u**3-ref)/np.linalg.norm(ref),spintrace=ref.trace(),res=r0)
    details=[]
    if u<=12:
        out={}
        for w in (1,2,3):
            while not file(l,u,w).exists():time.sleep(2)
            test=np.load(file(l,u,w))['test'][:48]
            with Pool(int(sys.argv[1])) as pool:
                collection=pool.map(chi,test[:,:l],chunksize=1)
            out[f'W{w}']=np.array([a[0] for a in collection])
            for i,(S,res,asym,energy) in enumerate(collection):
                lam=np.linalg.eigvalsh(S)
                assert abs(test[i,-3]-energy)<1e-8
                details.append(dict(L=l,U=u,W=w,i=i,lo=lam[0],hi=lam[-1],cond=lam[-1]/lam[0],trace=lam.sum(),
                  rel0=np.linalg.norm(S-c0)/np.linalg.norm(c0),res=res,asym=asym))
            # Check one nonuniform random mode per cell by central ED differences
            v=test[0,:l]
            b=np.random.default_rng(71).normal(size=l-1);b/=np.linalg.norm(b)
            h=2.e-4
            dn=ed.solve(v+h*(b@B))[l:2*l]-ed.solve(v-h*(b@B))[l:2*l]
            target=-B@dn/(2*h)
            row[f'fd{w}']=np.linalg.norm(out[f'W{w}'][0]@b-target)/np.linalg.norm(target)
        np.savez_compressed('results/'+f'response_L{l}U{u}.npz',S0=c0,spin=ref,B=B,**out)
    return row,details
if __name__=='__main__':
    t=time.time()
    with threadpool_limits(1):
        rows=[];sens=[]
        for l in (6,8,10):
            for u in [16,24,32,48,64,4,8,12]:
                r,z=work(l,u)
                rows.append(r);sens+=z
                pd.DataFrame(rows).to_csv('results/zero.csv',index=False)
                pd.DataFrame(sens).to_csv('results/response.csv',index=False)
                print(l,u,r['rel_spin'],time.time()-t,flush=True)
