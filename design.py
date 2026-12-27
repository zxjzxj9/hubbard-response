"""Independent controlled replication. All random streams differ from pilot."""
import generate as ed
from pathlib import Path
import numpy as np,os,sys,time
from multiprocessing import Pool
from threadpoolctl import threadpool_limits
def cells():
    return [(l,u,w) for l in (6,8,10) for u in (4,8,12) for w in (1,2,3)]
def seeds(l,u,w):
    return 12 if l==10 and u==12 and w==2 else 6
def budgets(l,u,w):
    return [32,128,512,1024] if seeds(l,u,w)>6 else [32,128,512]
def tag(l,u,w):
    return f'L{l}U{u}W{w}'
def sample(l,u,w):
    out={'test':ed.potentials(l,890123,384,w)}
    for s in range(seeds(l,u,w)):
        out[f'train{s}']=ed.potentials(l,314150+s,max(budgets(l,u,w)),w)
    return out
def file(l,u,w):return Path('data')/(tag(l,u,w)+'.npz')
if __name__=='__main__':
    with threadpool_limits(1):
        t=time.time()
        for l in (6,8,10):
            for u in (12,8,4):
                ed.init(l,u)
                with Pool(int(sys.argv[1])) as pool:
                    for w in (2,1,3):
                        if file(l,u,w).exists():continue
                        d=sample(l,u,w)
                        a=np.array(pool.map(ed.solve,np.vstack(list(d.values())),chunksize=12))
                        assert len(np.unique(a[:,:l],axis=0))==len(a)
                        z=0
                        for k,V in d.items():
                            d[k]=a[z:z+len(V),:-1];z+=len(V)
                        np.savez_compressed('data/tmp.npz',**d)
                        os.replace('data/tmp.npz',file(l,u,w))
                        print(tag(l,u,w),len(a),a[:,-2].max(),(a[:,-1]<0).sum(),round(time.time()-t,2),flush=True)
