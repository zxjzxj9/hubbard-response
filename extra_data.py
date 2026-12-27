from design import *
if __name__=='__main__':
    ed.init(10,12.)
    t=time.time()
    with threadpool_limits(1),Pool(int(sys.argv[1])) as pool:
        a={}
        for i in range(-1,12):
            v=ed.potentials(10,814950+i,512 if i==-1 else 1024,2)
            a['test' if i==-1 else f'train{i}']=np.array(pool.map(ed.solve,v,chunksize=8))[:,:-1]
            print(i,time.time()-t,flush=True)
        z=np.vstack(list(a.values())); assert len(np.unique(z[:,:10],axis=0))==len(z)
        print(z.shape,z[:,-1].max(),flush=True)
        np.savez_compressed('data/extra.npz',**a)
