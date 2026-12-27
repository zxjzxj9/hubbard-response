import numpy as np,pandas as pd,sys
names=['neural','poly']+([] if 'partial' in sys.argv else ['balanced'])
t=pd.concat([pd.read_csv('results/'+s+'.csv') for s in names],ignore_index=True)
a=np.concatenate([np.load('results/'+s+'_errors.npz')['errors'] for s in names])
metrics=list('EFnv')
assert np.allclose(a.mean(1),t[metrics]) and np.isfinite(a).all()
pref='partial' if len(names)==2 else 'results/'
b=t.query('seed<6')
col=['L','U','W','testW','m','method']
summary=b.groupby(col).mean(numeric_only=True).reset_index()
summary.to_csv(pref+'grid.csv',index=False)
h=t.query('L==10 and U==12 and W==2 and testW==2')
h.groupby(['m','method']).mean(numeric_only=True).reset_index().to_csv(pref+'anchor.csv',index=False)
rng=np.random.default_rng(7071)
R=5000
# Multinomial weights for paired crossed bootstrap of mean MAE differences.
out=[]
for m,d in h.groupby('m'):
    ix=rng.multinomial(12,np.ones(12)/12,size=R)/12
    iy=rng.multinomial(384,np.ones(384)/384,size=R)/384
    for pair in 'EF CF CE BC BE VF VE GE GF GC DF HG TJ JE JC HD TH TD HJ HE'.split():
        if not set(pair)<=set(d.method):continue
        p,q=(a[d[d.method==k].sort_values('seed').index] for k in pair)
        for j,metric in enumerate(metrics):
            z=p[:,:,j]-q[:,:,j]
            delta=((ix@z)*iy).sum(1)
            lo,hi=np.quantile(delta,[.025,.975])
            out.append(dict(m=m,pair=pair,metric=metric,mean=z.mean(),lo=lo,hi=hi,wins=(z.mean(1)<0).sum()))
df=pd.DataFrame(out)
df.to_csv(pref+'paired.csv',index=False)
print(df.query('m==1024 and metric=="E" or (m==32 and metric=="E" and pair in ["BC","CE","BE","VE"])').to_string(index=False))
print((h.query('m in [32,1024]').groupby(['m','method'])[metrics].mean()*1e6).round(2).to_string())
for m in [32,128,512]:
    x=summary.query('W==testW and m==@m').pivot(index=['L','U','W'],columns='method',values='E')
    print(m,x.idxmin(axis=1).value_counts().to_dict())
    print('wins',[(p,int((x[p[0]]<x[p[1]]).sum())) for p in 'EF CF CE BC BE BF GC GE HD DF HE TE JE HJ TD'.split() if set(p)<=set(x.columns)])
    if m==512:
        print((x*1e6).round(1).to_string())
        print((x.E/x.F).unstack().round(3))
x=summary.query('W!=testW').pivot(index=['L','U'],columns='method',values='E')
print('wider', (x*1e6).round(1).to_string())
print(t.groupby('method')[['wrong','boundary','n_bad','missed','kkt_bad']].mean().to_string())
