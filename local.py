from neural import *
import bond
from scipy.stats import spearmanr
def analyze(t):
    l,u,w,s,k=t
    mats=np.load(f'results/response_L{l}U{u}.npz')
    B,S,S0=(mats[i] for i in ('B',f'W{w}','S0'))
    db=np.load(file(l,u,w));d=db['test'][:48]
    v,n=d[:,:l],d[:,l:2*l]
    if k=='B':p=bond.infer(bond.coeff(db[f'train{s}'][:512],l,w,k)[0],d,w,1)
    else:p=infer((l,u,w,s,512,k),d,w)
    r=(p['v']-v)@B.T;step=(p['n']-n)@B.T
    if k!='F':r,step=step,r
    M=S if k=='F' else np.linalg.inv(S)
    M0=S0 if k=='F' else np.linalg.inv(S0)
    ev,T=np.linalg.eigh(M)
    root=(T*np.sqrt(ev[:,None,:]))@T.transpose(0,2,1)
    H=(B@p['H']@B.T)*(16 if k=='F' else 1)
    pred=(M@r[:,:,None])[:,:,0]
    iso=M.trace(axis1=1,axis2=2)[:,None]/(l-1)*r
    gap=p['gap']
    a=pd.DataFrame(dict(L=l,U=u,W=w,seed=s,method=k,i=np.arange(48),gap=gap,
        ok=(gap>1.e-12)&(~p['boundary'])&(p['kkt']<1.e-6),
        q=(pred*r).sum(1)/2,qiso=(iso*r).sum(1)/2,q0=((r@M0)*r).sum(1)/2,
        step=np.linalg.norm(step,axis=1),stepdiff=np.linalg.norm(step-pred,axis=1),
        curvature=np.linalg.norm(root@H@root-np.eye(l-1),axis=(1,2))/np.sqrt(l-1)))
    return a
if __name__=='__main__':
    with threadpool_limits(1),Pool(3) as pool:
        a=pd.concat(pool.map(analyze,[(*c,s,k) for c in cells() for s in range(6) for k in 'FECB']))
    a.to_csv('results/local.csv.gz',index=False)
    for c in ['q','qiso','q0']:
        a['err'+c]=abs(np.log2(a[c]/a.gap.clip(lower=1e-14)))
    a['rel']=a.stepdiff/a.step
    out=[]
    for key,d in a.groupby(['L','U','W','method']):
        b=d[d.ok]
        out.append(dict(zip(['L','U','W','method'],key),frac=d.ok.mean(),N=len(b),rho=spearmanr(b.gap,b.q).statistic,**b[['errq','errqiso','errq0','rel','curvature']].median().to_dict()))
    df=pd.DataFrame(out)
    df.to_csv('results/local_summary.csv',index=False)
    print(df.groupby(['U','method']).median().round(3).to_string())
