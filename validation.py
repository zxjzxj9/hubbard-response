from design import *
from reference import make_h, sp, eigsh
import pandas as pd
out=[]
for l,u,w in cells():
    H,O=make_h(l,float(u))
    dataset=np.load(file(l,u,w))
    data=np.vstack([dataset[key] for key in dataset.files])
    v=data[0,:l];n=data[0,l:2*l]
    h=H+sp.diags(O@v)
    e,x=eigsh(h,k=1,which='SA',tol=1e-12,v0=np.ones(len(O)))
    f=np.sum((H@x)*x)
    out.append(dict(L=l,U=u,W=w,N=len(data),dE=abs(e[0]-data[0,-3]),dn=max(abs((x[:,0]**2)@O-n)),dF=abs(f-data[0,-2]),res=data[:,-1].max(),count=max(abs(data[:,l:2*l].sum(1)-l)),gauge=max(abs(data[:,:l].sum(1)))))
    assert np.isfinite(data).all()
df=pd.DataFrame(out)
print(df.max(),df.N.sum())
assert df.iloc[:,4:].max().max()<1e-8
df.to_csv('results/validation.csv',index=False)
