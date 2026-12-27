import pandas as pd, numpy as np
def file(l,u,w):return f"data/L{l}U{u}W{w}.npz"
names=['neural','poly','balanced']
t=pd.concat([pd.read_csv('results/'+s+'.csv') for s in names],ignore_index=True)
a=np.concatenate([np.load('results/'+s+'_errors.npz')['errors'] for s in names])
col=['L','U','method']
out=[]
for (l,u,k),d in t.query('W==2 and testW==3 and seed<6').groupby(col):
    x=np.load(file(l,u,3))['test'][:,:l]
    mask=np.ptp(x,axis=1)>4.
    b=a[d.index][:,mask,:]
    out.append(dict(L=l,U=u,method=k,N=int(mask.sum()),**dict(zip('EFnv',b.mean((0,1)))),E95=np.quantile(b[:,:,0],.95)))
o=pd.DataFrame(out);o.to_csv('results/outside.csv',index=False)
print((o.pivot(index=['L','U','N'],columns='method',values='E')*1e6).round(1).to_string())
df=t.query('seed<6 and W==testW').groupby(['m','method'])[['wrong','kkt_bad','boundary','n_bad','missed']].mean()
df.to_csv('results/diagnostics.csv')
print(df.loc[[32,512]].round(6).to_string())
t=pd.read_csv('results/extra.csv');a=np.load('results/extra_errors.npz')['errors']
assert np.allclose(a.mean(1),t[list('EFnv')])
t.groupby(['m','method']).mean(numeric_only=True).reset_index().to_csv('results/holdout.csv',index=False)
print((t.groupby(['m','method'])[list('EFnv')].mean()*1e6).round(2).to_string())
rng=np.random.default_rng(71809)
out=[]
for m,d in t.groupby('m'):
    ix=rng.multinomial(12,np.ones(12)/12,size=5000)/12
    iy=rng.multinomial(512,np.ones(512)/512,size=5000)/512
    for pair in 'E-F C-E C-F C-G H-G D-F D-T H-J D-E H-E T-E J-C Y-C X-E Y-X B-V E2-F2 C2-E2 C2-F2 C2-G2 D2-F2 D2-T2 H2-J2 H2-G2 H2-E2 D2-E2'.split():
        if not set(pair.split('-'))<=set(d.method):continue
        p,q=(a[d[d.method==k].sort_values('seed').index] for k in pair.split('-'))
        for j,metric in enumerate('EFnv'):
            z=p[:,:,j]-q[:,:,j]
            delta=((ix@z)*iy).sum(1)
            lo,hi=np.quantile(delta,[.025,.975])
            out.append(dict(m=m,pair=pair,metric=metric,mean=z.mean(),lo=lo,hi=hi,wins=(z.mean(1)<0).sum()))
df=pd.DataFrame(out)
df.to_csv('results/holdout_paired.csv',index=False)
print((df.query("m==1024 and metric=='E'").set_index('pair')[['mean','lo','hi']]*1e6).round(2).to_string())
