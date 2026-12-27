from reference import make_h, np, sp, eigsh
from generate import potentials
from response import spin
import pandas as pd
out=[]
for l in [2,6,8,10]:
    H,O=make_h(l,0.)
    for i,v in enumerate(potentials(l,41984,4,3)):
        h=np.diag(v)-np.eye(l,k=1)-np.eye(l,k=-1)
        lam,z=np.linalg.eigh(h)
        n=2*(z[:,:l//2]**2).sum(1)
        E=2*sum(lam[:l//2])
        e,x=eigsh(H+sp.diags(O@v),k=1,which='SA',v0=np.ones(len(O)),tol=1e-13)
        out.append(dict(L=l,U=0,i=i,dE=abs(e[0]-E),dn=max(abs(x[:,0]**2@O-n))))
for u in [4.,8.,12.,64.]:
    H,O=make_h(2,u)
    E=(u-np.hypot(u,4))/2
    e,x=np.linalg.eigh(H.toarray())
    out.append(dict(L=2,U=u,i=0,dE=abs(E-e[0]),dn=max(abs(x[:,0]**2@O-1))))
df=pd.DataFrame(out)
df.to_csv('results/limits.csv',index=False)
print(df.max())
assert max(df.dE.max(),df.dn.max())<1e-9
