"""One hidden layer smooth network, weights trained with analytic derivatives."""
import numpy as np
from scipy.optimize import minimize
L=6
K=48
def center(X): return X-X.mean(-1,keepdims=True)
def mirror(x):return np.concatenate([x,x[:,::-1]])
def params(p):
    u=p[1:].reshape(L+2,K)
    return p[0],center(u[:L].T).T,u[L],u[L+1]/np.sqrt(K)
def feats(x,w,b):
    z=x@w
    z1,z2=z+b,z-b
    s1,s2=np.sqrt(1+z1*z1),np.sqrt(1+z2*z2)
    return (s1+s2)*.5,(z1/s1+z2/s2)*.5,(z1,s1,z2,s2)
def predict(p,X,hess=False):
    c,w,b,a=params(p)
    # Particle-hole and reflection orbits. Fold reflection into the weights.
    w=np.hstack([w,w[::-1]])
    b=np.tile(b,2)
    a=np.tile(a,2)*.5
    f,df,(_,s1,_,s2)=feats(X,w,b)
    y=c+f@a
    grad=(df*a)@w.T
    if hess:
        H=(((s1**-3+s2**-3)*(.5*a))[:,None,:]*w[None,:,:])@w.T
        return y,grad,H
    return y,grad
def loss(p,xx,y,g,beta,wd=1.e-7):
    c,w,b,a=params(p)
    m=len(y)
    f,df,(z1,s1,z2,s2)=feats(xx,w,b)
    e=f@a
    r=(e[:m]+e[m:])*.5+c-y
    val=r@r
    r2=np.tile(r,2)
    ga=r2@f
    dz=(r2[:,None]*df)*a
    db=(r2[:,None]*((z1/s1-z2/s2)*.5))*a
    gw=np.zeros_like(w)
    if beta:
        J=(df*a)@w.T
        d=(J[:m]+J[m:,::-1])*.5-g
        val+=beta*np.sum(d*d)
        d=mirror(d)*beta
        gw=d.T@(df*a)
        tmp=d@w
        ga+=(tmp*df).sum(0)
        tmp*=.5*a
        h1=1/s1**3
        h2=1/s2**3
        dz+=tmp*(h1+h2)
        db+=tmp*(h1-h2)
    gw+=xx.T@dz
    der=np.concatenate([np.array([2*r.sum()]),center(gw.T).T.ravel(),db.sum(0),ga/np.sqrt(K)])/m
    der[1:]+=2*wd*p[1:]
    return val/m+wd*(p[1:]@p[1:]),der
