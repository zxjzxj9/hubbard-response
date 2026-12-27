"""Cross-check data, error tensors and the reported main contrasts."""
import pandas as pd
import numpy as np
from pathlib import Path
def read(key):return pd.read_csv(f'results/{key}.csv')
def main():
    count=0
    for f in Path('data').glob('*.npz'):
        z=np.load(f)
        arr=np.vstack([z[k] for k in z.files]);count+=len(arr)
        l=(arr.shape[1]-3)//2
        v,n=arr[:,:l],arr[:,l:2*l]
        assert np.max(abs(v.sum(1)))<1e-10
        assert np.max(abs(n.sum(1)-l))<1e-10
        assert np.all((n>0)&(n<2))
        assert np.max(abs(arr[:,-3]-arr[:,-2]-(v*n).sum(1)))<1e-9
        assert np.max(arr[:,-1])<1e-8
    assert count==115328
    for f,r,t in [('neural',1728,384),('poly',2304,384),('balanced',2880,384),('extra',456,512)]:
        d=read(f)
        err=np.load('results/'+f+'_errors.npz')['errors']
        assert err.shape==(r,t,4) and np.allclose(err.mean(1),d[list('EFnv')],atol=1e-13)
    assert len(read('response'))==1296 and len(read('zero'))==24
    assert read('response').lo.min()>0
    assert len(read('local_summary'))==108
    assert len(read('grid'))==1092
    for name,keys in [('anchor','FECH'),('holdout','F2 E2 C2 G2 H2 J2 Y')]:
        d=read(name).query("m==1024").set_index('method')
        print(name,'E MAE x1e6', (d.loc[keys.split() if ' ' in keys else list(keys),'E']*1e6).round(3).to_dict())
    print('Checked',count,'stored examples and all error profiles.')
if __name__=='__main__':main()
